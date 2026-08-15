#!/usr/bin/env python3
"""Replay a GPU cluster workload through three scheduling policies and compare them.

The daemon in this repository can only ever be measured on hardware you own.
This replays a workload trace through the *same* scheduling algorithm at a
scale nobody in a university lab has access to, which is how the claim
"reservations stop large jobs starving" gets evidence behind it.

Four policies, chosen so the tradeoff is visible rather than asserted:

  fifo            submission order; the head of the queue blocks everything
                  behind it. The naive baseline.
  greedy          fair-share order, but a job that does not fit is skipped and
                  the next one runs. Keeps the cluster busy and starves large
                  jobs indefinitely — the failure mode reservations exist for.
  fairshare       fair-share order with strict head-of-queue blocking. No
                  starvation, but GPUs sit idle waiting for a gang to assemble.
  fairshare+easy  what Muster actually does: fair share, gang scheduling, and
                  EASY backfill with a reservation for the head-of-queue job.
                  Should get greedy's utilization and fairshare's fairness.

The scheduling logic here deliberately mirrors src/sched/sched.cpp. If you
change one, change the other — tests/test_sched.cpp pins the C++ side.

Usage:
  python3 sim/replay.py                        # synthetic trace, 512 GPUs
  python3 sim/replay.py --trace philly.csv     # a real trace
  python3 sim/replay.py --gpus 128 --jobs 5000 --plot

Trace CSV columns: submit_seconds,user,gpus,duration_seconds
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

USAGE_SCALE = 3600.0  # one GPU-hour of recent usage halves a user's priority
HALF_LIFE = 24 * 3600.0


@dataclass
class Job:
    jid: int
    user: str
    gpus: int
    duration: float
    submit: float
    start: float | None = None
    end: float | None = None

    @property
    def wait(self) -> float:
        return (self.start - self.submit) if self.start is not None else float("nan")


@dataclass
class Result:
    policy: str
    jobs: list[Job]
    makespan: float
    busy_gpu_seconds: float
    total_gpu_seconds: float

    @property
    def utilization(self) -> float:
        return self.busy_gpu_seconds / self.total_gpu_seconds if self.total_gpu_seconds else 0.0

    def waits(self, predicate=lambda j: True) -> list[float]:
        return [j.wait for j in self.jobs if j.start is not None and predicate(j)]

    def user_gpu_hours(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for j in self.jobs:
            if j.start is None:
                continue
            out[j.user] = out.get(j.user, 0.0) + j.gpus * j.duration / 3600.0
        return out


# --------------------------------------------------------------------------- trace


def synthetic_trace(n_jobs: int, n_gpus: int, seed: int = 7) -> list[Job]:
    """A trace shaped like published DNN-training cluster workloads.

    The characteristics that matter for scheduling are the heavy skew toward
    single-GPU jobs, the long tail of durations, and a small number of users
    submitting a disproportionate share. Sizes are powers of two because that
    is what distributed training actually asks for.
    """
    rng = random.Random(seed)
    users = [f"user{i:02d}" for i in range(24)]
    # A few heavy users, a long tail of light ones: roughly Zipfian.
    weights = [1.0 / (i + 1) for i in range(len(users))]

    # Sizes reach a meaningful fraction of the cluster on purpose. A 16-GPU job
    # on 512 cards is never hard to place; a gang worth a quarter of the
    # partition is where scheduling policy starts to matter, and it is what
    # real training jobs ask for.
    quarter = max(n_gpus // 4, 1)
    sizes = [s for s in (1, 2, 4, 8, 16, 32, 64) if s <= quarter] or [1]
    size_weights = [0.55, 0.16, 0.11, 0.08, 0.05, 0.03, 0.02][: len(sizes)]

    # Offered load slightly above capacity so the queue is a real queue.
    mean_duration = 40 * 60.0
    mean_gpus = sum(s * w for s, w in zip(sizes, size_weights)) / sum(size_weights)
    arrival_gap = (mean_gpus * mean_duration) / (n_gpus * 1.15)

    jobs, t = [], 0.0
    for jid in range(1, n_jobs + 1):
        t += rng.expovariate(1.0 / arrival_gap)
        gpus = rng.choices(sizes, weights=size_weights)[0]
        # Log-normal durations: many short jobs, a few that run for days.
        duration = min(rng.lognormvariate(math.log(mean_duration), 1.1), 12 * 3600.0)
        jobs.append(
            Job(
                jid=jid,
                user=rng.choices(users, weights=weights)[0],
                gpus=gpus,
                duration=max(duration, 30.0),
                submit=t,
            )
        )
    return jobs


def load_trace(path: Path) -> list[Job]:
    jobs = []
    with path.open() as f:
        for i, row in enumerate(csv.DictReader(f), start=1):
            jobs.append(
                Job(
                    jid=i,
                    user=row.get("user", "unknown"),
                    gpus=int(float(row["gpus"])),
                    duration=float(row["duration_seconds"]),
                    submit=float(row["submit_seconds"]),
                )
            )
    jobs.sort(key=lambda j: j.submit)
    return jobs


# ------------------------------------------------------------------------ policies


class Usage:
    """Per-user decayed GPU-second accounting, matching store.cpp."""

    def __init__(self) -> None:
        self.value: dict[str, float] = {}
        self.updated: dict[str, float] = {}

    def get(self, user: str, now: float) -> float:
        v = self.value.get(user, 0.0)
        if v == 0.0:
            return 0.0
        elapsed = now - self.updated.get(user, now)
        return v * (0.5 ** (elapsed / HALF_LIFE)) if elapsed > 0 else v

    def add(self, user: str, gpu_seconds: float, now: float) -> None:
        self.value[user] = self.get(user, now) + gpu_seconds
        self.updated[user] = now


def priority(usage: float) -> float:
    return 1.0 / (1.0 + max(usage, 0.0) / USAGE_SCALE)


def simulate(jobs_in: list[Job], n_gpus: int, policy: str) -> Result:
    """Event-driven replay. Jobs are gang-scheduled; devices are interchangeable.

    Placement topology is ignored here on purpose: it changes how fast a job
    runs, not whether it gets scheduled, and mixing the two would muddy what
    this is measuring.
    """
    jobs = [Job(j.jid, j.user, j.gpus, j.duration, j.submit) for j in jobs_in]
    pending = sorted(jobs, key=lambda j: j.submit)
    queue: list[Job] = []
    running: list[Job] = []
    free = n_gpus
    usage = Usage()
    now = 0.0
    busy_gpu_seconds = 0.0
    last_event = 0.0

    def order(now: float) -> list[Job]:
        if policy == "fifo":
            return sorted(queue, key=lambda j: (j.submit, j.jid))
        return sorted(queue, key=lambda j: (-priority(usage.get(j.user, now)), j.submit, j.jid))

    while pending or queue or running:
        # Advance to the next interesting instant.
        next_arrival = pending[0].submit if pending else math.inf
        next_finish = min((j.end for j in running), default=math.inf)
        if not queue and not running and pending:
            now = max(now, next_arrival)
        elif running and (next_finish <= next_arrival or not pending):
            now = max(now, next_finish)
        elif pending:
            now = max(now, next_arrival)

        # Account utilization over the interval just skipped.
        busy_gpu_seconds += (n_gpus - free) * (now - last_event)
        last_event = now

        # Retire finished jobs.
        for j in [j for j in running if j.end <= now]:
            running.remove(j)
            free += j.gpus
            usage.add(j.user, j.gpus * j.duration, now)

        # Admit arrivals.
        while pending and pending[0].submit <= now:
            queue.append(pending.pop(0))

        # Schedule.
        def launch(j: Job) -> None:
            nonlocal free
            j.start, j.end = now, now + j.duration
            queue.remove(j)
            running.append(j)
            free -= j.gpus

        # Phase 1: walk the queue in priority order.
        #
        # "greedy" skips a job that does not fit and keeps going, which is what
        # fills every gap and starves anything large. Every other policy stops
        # at the first job that does not fit, so the head of the queue holds
        # its place.
        blocked: Job | None = None
        for j in order(now):
            if j.gpus > n_gpus:
                continue  # impossible request; never schedulable
            if j.gpus <= free:
                launch(j)
                continue
            if policy == "greedy":
                continue
            blocked = j
            break

        # Phases 2 and 3 are EASY backfill, and only the full policy does them.
        if policy == "fairshare+easy" and blocked is not None:
            # Reserve: the earliest instant enough GPUs are simultaneously free,
            # assuming every running job runs to its full duration.
            avail = free
            shadow, extra = None, 0
            for end, gpus in sorted((j.end, j.gpus) for j in running):
                avail += gpus
                if avail >= blocked.gpus:
                    shadow, extra = end, avail - blocked.gpus
                    break

            if shadow is not None:
                # Backfill: run ahead of the reservation only if it provably
                # cannot be delayed by doing so.
                for j in order(now):
                    if j is blocked or j.start is not None or j.gpus > free:
                        continue
                    ends_before = now + j.duration <= shadow
                    if not ends_before and j.gpus > extra:
                        continue
                    launch(j)
                    if not ends_before:
                        extra -= j.gpus

    makespan = max((j.end for j in jobs if j.end is not None), default=0.0)
    return Result(policy, jobs, makespan, busy_gpu_seconds, n_gpus * makespan)


# ------------------------------------------------------------------------- report


def heavy_light_ratio(result: "Result") -> float:
    """How much longer the cluster's heaviest users wait than its lightest.

    This is the metric that shows fair share doing its job. A value near 1.0
    means consumption has no bearing on queue position — which is precisely
    the complaint fair share exists to answer. Above 1.0 means users who have
    recently taken a lot are yielding to users who have not.
    """
    hours = result.user_gpu_hours()
    if len(hours) < 4:
        return float("nan")
    ranked = sorted(hours, key=lambda u: hours[u], reverse=True)
    cut = max(len(ranked) // 4, 1)
    heavy, light = set(ranked[:cut]), set(ranked[-cut:])

    hw = result.waits(lambda j: j.user in heavy)
    lw = result.waits(lambda j: j.user in light)
    if not hw or not lw or statistics.mean(lw) <= 0:
        return float("nan")
    return statistics.mean(hw) / statistics.mean(lw)


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    k = min(int(round(p / 100.0 * (len(xs) - 1))), len(xs) - 1)
    return xs[k]


def report(results: list[Result], n_gpus: int) -> None:
    def h(seconds: float) -> str:
        return f"{seconds / 3600.0:8.2f}h"

    print(f"\n{'':<16}{'makespan':>11}{'util':>8}{'wait p50':>11}{'wait p95':>11}{'heavy:light':>13}")
    print("-" * 71)
    for r in results:
        w = r.waits()
        print(
            f"{r.policy:<16}{h(r.makespan):>11}{r.utilization * 100:>7.1f}%"
            f"{h(pct(w, 50)):>11}{h(pct(w, 95)):>11}{heavy_light_ratio(r):>12.2f}x"
        )
    print(
        "\nheavy:light is how much longer the top quartile of consumers waits than\n"
        "the bottom quartile. Near 1.0 means usage does not affect queue position."
    )

    print(f"\nmean queue wait by job size (GPUs), {n_gpus}-GPU cluster")
    sizes = sorted({j.gpus for j in results[0].jobs})
    header = "".join(f"{s:>10}" for s in sizes)
    print(f"{'':<16}{header}")
    print("-" * (16 + 10 * len(sizes)))
    for r in results:
        row = ""
        for s in sizes:
            w = r.waits(lambda j, s=s: j.gpus == s)
            row += f"{statistics.mean(w) / 3600.0:>9.2f}h" if w else f"{'—':>10}"
        print(f"{r.policy:<16}{row}")

    by = {r.policy: r for r in results}
    big = max(sizes)

    def mean_big(policy: str) -> float:
        w = by[policy].waits(lambda j: j.gpus >= big)
        return statistics.mean(w) if w else float("nan")

    if {"greedy", "fairshare", "fairshare+easy"} <= by.keys():
        g, f, e = mean_big("greedy"), mean_big("fairshare"), mean_big("fairshare+easy")
        print(f"\nthe tradeoff, for {big}-GPU jobs on {n_gpus} GPUs:")
        print(
            f"  greedy          {g / 3600:6.2f}h wait   "
            f"{by['greedy'].utilization * 100:5.1f}% util   "
            "keeps the cluster busy by starving them"
        )
        print(
            f"  fairshare       {f / 3600:6.2f}h wait   "
            f"{by['fairshare'].utilization * 100:5.1f}% util   "
            "protects them by idling GPUs"
        )
        print(
            f"  fairshare+easy  {e / 3600:6.2f}h wait   "
            f"{by['fairshare+easy'].utilization * 100:5.1f}% util   "
            "reservation protects, backfill fills"
        )
        if g == g and e == e and g > 0:
            print(
                f"\nreservations cut the wait for {big}-GPU jobs by "
                f"{(g - e) / g * 100:.0f}% versus greedy, while backfill recovers "
                f"{(by['fairshare+easy'].utilization - by['fairshare'].utilization) * 100:.1f} "
                "points of the utilization that strict blocking gives up."
            )


def plot(results: list[Result], out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping plots", file=sys.stderr)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    ink, accent, good = "#171B21", "#A9680A", "#0E6F62"
    colors = {"fifo": "#C3CAD3", "greedy": "#8A94A1", "fairshare": good,
              "fairshare+easy": accent}

    sizes = sorted({j.gpus for j in results[0].jobs})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    width = 0.2
    for i, r in enumerate(results):
        means = []
        for s in sizes:
            w = r.waits(lambda j, s=s: j.gpus == s)
            means.append(statistics.mean(w) / 3600.0 if w else 0.0)
        xs = [x + (i - 1.5) * width for x in range(len(sizes))]
        ax1.bar(xs, means, width, label=r.policy, color=colors.get(r.policy, ink))
    ax1.set_xticks(range(len(sizes)))
    ax1.set_xticklabels([str(s) for s in sizes])
    ax1.set_xlabel("job size (GPUs)")
    ax1.set_ylabel("mean queue wait (hours)")
    ax1.set_title("Large jobs starve without reservations", fontsize=11, color=ink)
    ax1.legend(frameon=False, fontsize=9)
    ax1.spines[["top", "right"]].set_visible(False)

    for r in results:
        w = sorted(x / 3600.0 for x in r.waits())
        if not w:
            continue
        ys = [i / len(w) for i in range(len(w))]
        ax2.plot(w, ys, label=r.policy, color=colors.get(r.policy, ink), linewidth=1.8)
    ax2.set_xlabel("queue wait (hours)")
    ax2.set_ylabel("fraction of jobs")
    ax2.set_title("Wait time distribution", fontsize=11, color=ink)
    ax2.legend(frameon=False, fontsize=9)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    path = out_dir / "scheduling.png"
    fig.savefig(path, dpi=150)
    print(f"\nwrote {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trace", type=Path, help="CSV trace; omit to generate one")
    ap.add_argument("--gpus", type=int, default=512, help="cluster size")
    ap.add_argument("--jobs", type=int, default=4000, help="jobs in a generated trace")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--plot", action="store_true", help="write figures to docs/")
    args = ap.parse_args()

    if args.trace:
        jobs = load_trace(args.trace)
        print(f"replaying {len(jobs)} jobs from {args.trace} on {args.gpus} GPUs")
    else:
        jobs = synthetic_trace(args.jobs, args.gpus, args.seed)
        print(
            f"replaying {len(jobs)} synthetic jobs on {args.gpus} GPUs "
            f"(seed {args.seed}; pass --trace for a real one)"
        )

    results = [simulate(jobs, args.gpus, p) for p in ("fifo", "greedy", "fairshare", "fairshare+easy")]
    report(results, args.gpus)
    if args.plot:
        plot(results, Path(__file__).resolve().parent.parent / "docs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
