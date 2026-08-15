# Muster

**A queue for the GPUs your lab already owns.** So four people stop stomping on
each other's VRAM, and the card someone forgot about at 2am goes back into
circulation.

One binary. No daemon of its own to babysit, no database, no config file, no
dependencies — the whole thing links against libc and nothing else.

```console
$ gq run --gpus 2 python train.py
queued · job 118 · position 2 · est. start 14m
started · gpu 4,5 · limit 8h 00m · ctrl-] to detach
Epoch 1/40  loss 4.021  ...
```

---

## The problem

Every lab with more than two people and fewer than twenty GPUs runs on the
honour system, and the honour system leaks badly. Two people pick GPU 0 at the
same time and both OOM twenty minutes in. Somebody's Jupyter kernel has held
four cards since Tuesday and they're at a conference. A run crashed at 3am and
nobody noticed until noon.

Slurm solves this — for a supercomputer. For three machines it wants `munge`,
`slurmctld`, `slurmdbd` with a MySQL instance behind it, a per-node `slurmd`,
and a config file enumerating hardware you'll re-image next month. Then it asks
your labmates to stop working interactively and start writing batch scripts.
They won't, and the tool gets bypassed within a week.

There is no good answer between "shared spreadsheet" and "install a
supercomputer scheduler." This is an attempt at one.

## The design constraint everything else follows from

**It has to feel like not using a scheduler.**

Researchers run a script, watch the loss print, hit Ctrl-C, edit, run again.
Any tool that replaces that with *submit a batch file and wait for an email*
gets routed around, and a scheduler nobody uses schedules nothing.

So `gq run python train.py` behaves exactly like `python train.py`: stdout
streams live, Ctrl-C interrupts the job, the exit code propagates. The only
differences are that it might wait for a free GPU first, and that it can't be
killed by your Wi-Fi dropping.

Two things fall out of that, and both are load-bearing:

- **The daemon owns the process, not your shell.** Jobs survive SSH
  disconnects, which replaces the `tmux`-plus-`nohup` ritual everyone performs
  badly. `gq attach <id>` reconnects; Ctrl-] detaches.
- **Waiting is visible.** Queue position and an estimated start time print
  immediately. Silence during a wait is what makes people kill the command and
  go grab a GPU by hand.

## Quickstart

```bash
cmake -S . -B build && cmake --build build -j
sudo install -m755 build/gq /usr/local/bin/gq     # or just use ./build/gq

gq daemon &                     # once per machine
gq run -- python train.py       # from anywhere
```

No NVIDIA driver on this box? It still runs — the daemon falls back to a mock
8-GPU node with a realistic NVLink topology, which is also how the interesting
multi-GPU scheduling cases get exercised without owning the hardware:

```bash
gq daemon --backend mock --mock-gpus 8
```

## What it does

```console
$ gq status
GPU  USER        JOB   MEM         UTIL   RUNTIME    STATE
  0  priya       1     40/80G      92%    6.5s       running
  1  priya       1     40/80G      92%    6.5s       running
  2  priya       2     40/80G      92%    6.5s       running
  3  priya       2     40/80G      92%    6.5s       running
  4  priya       3     40/80G      92%    6.5s       running
  5  priya       3     40/80G      92%    6.5s       running
  6  sana        5     40/80G      92%    2.5s       running
  7  —           —     0/80G       0%     —          free

QUEUE
#   JOB   USER        GPU  WAITING    STARTS IN   COMMAND
1   4     amit        4    4.0s       1h 59m      sleep 45

reserved: job 4 (amit) needs 4 GPUs and starts in 1h 59m — smaller jobs may run
ahead only if they finish first
```

That transcript is the scheduler doing three things at once. Priya holds six
cards. Amit's four-GPU job cannot fit, so it holds a **reservation** rather
than being skipped forever. Sana's job had a 20-second limit, so it **backfilled**
onto GPU 6 — it provably finishes before amit's reserved start. GPU 7 stays
free because nothing else could take it without pushing that reservation back.

### Reclaiming idle GPUs

Contention is the visible problem. Idle allocation is the expensive one.

```console
$ gq status
  0  forgetful   1     0/80G       0%     4.0s       idle — reclaim in 5.8s

# and in the owner's terminal:
gq: This job looks idle. It will be reclaimed in 6.0s unless it resumes.
    Run `gq keep 1` to stop that.
```

**The trust constraint governs this whole subsystem.** Kill one person's
three-day training run by mistake and adoption is over — not degraded, over.
So the ladder is deliberately slow and loud:

```
active ──5 min──> suspected ──> user notified ──15 min──> reclaimed
                     ↑                              (SIGTERM, then kill)
   any GPU activity, or `gq keep <id>`, returns to active at any rung
```

Detection is multi-signal, because utilization alone produces false positives:
a training loop stalled on its dataloader looks idle for minutes at a time. A
job with no memory allocated on any device is judged on a *shorter* window,
since that usually means a crashed run or a typo'd command holding a card. A
multi-GPU job counts as working if **any** of its devices is busy — pipeline
parallelism leaves ranks idle for long stretches.

### The dashboard

`gq daemon` serves a live dashboard on `http://127.0.0.1:7010` — GPU tiles with
utilization, the queue in priority order with each job's position and estimated
start, the current reservation, per-user fair-share bars, and reclamation
countdowns. It updates over server-sent events, no polling and no JavaScript
framework.

Loopback by default: this is job control for everyone on the node, so exposing
it needs `--bind 0.0.0.0` as a deliberate act.

```
gq daemon --port 7010 --bind 127.0.0.1
```

## Commands

```
gq run [-g N] [--limit 8h] <cmd>...   queue a job, then run it as if you hadn't
gq status | top | queue               what's running, what's waiting
gq attach <id>                        reattach to a running job
gq kill <id>                          stop a job, or cancel a queued one
gq keep <id>                          protect a job from idle reclamation
gq share                              who has used what, and current priority
gq topo                               the interconnect map placement uses
gq daemon                             run the scheduler
```

## How the scheduler works

Three ideas stack, in order of how much trouble their absence causes.

**Fair share.** Priority falls as a user's recent GPU-seconds rise, and that
usage decays with a 24-hour half-life — so yesterday's hog yields today, and by
tomorrow yesterday barely counts. `gq share` prints everyone's decayed usage,
because people accept a queue when they can see it is fair, not when they are
told it is.

**Gang scheduling.** A 4-GPU job needs four cards at one instant, not four
cards eventually.

**EASY backfill.** Gang scheduling on a busy node starves large jobs forever:
single-GPU jobs keep slipping into every gap that opens. So the head-of-queue
job gets a *reservation* — a start time computed from when running jobs must
finish — and smaller jobs may run ahead of it only if they provably cannot
delay it: either they finish before the reserved start, or they fit in the
GPUs that will still be spare at that moment.

**Topology-aware placement.** A two-GPU job on an NVLink pair and the same job
split across sockets are not the same job. Placement searches for the most
tightly coupled set the fabric offers (exhaustively when the candidate space is
small, greedily above that), reading the interconnect matrix from NVML.

## Evidence

The daemon can only ever be measured on hardware you own. `sim/replay.py`
replays a workload trace through the *same* algorithm at a scale no university
lab has, which is how the starvation claim gets evidence behind it:

```console
$ python3 sim/replay.py --gpus 64 --jobs 1500 --plot

                   makespan    util   wait p50   wait p95  heavy:light
-----------------------------------------------------------------------
fifo                103.55h   85.3%     29.89h     48.98h        1.04x
greedy               92.74h   95.2%      0.15h     47.74h        4.35x
fairshare           103.96h   84.9%     23.53h     57.47h       48.96x
fairshare+easy      100.04h   88.2%     10.22h     53.18h       65.52x

mean queue wait by job size (GPUs), 64-GPU cluster
                         1         2         4         8        16
------------------------------------------------------------------
greedy               0.50h     2.72h    10.43h    28.81h    54.57h
fairshare+easy      16.53h    21.28h    21.46h    24.03h    29.44h
```

That `greedy` row is starvation, quantified: single-GPU jobs wait half an hour,
16-GPU jobs wait two and a half days on the same cluster. Reservations cut the
16-GPU wait by **46%**, and backfill recovers 3.3 points of the utilization
that strict head-of-queue blocking gives up.

![scheduling comparison](docs/scheduling.png)

The trace is synthetic but shaped like published DNN-cluster workloads (heavy
skew to single-GPU jobs, log-normal durations, Zipfian users). Point it at a
real one with `--trace philly.csv` — columns are
`submit_seconds,user,gpus,duration_seconds`.

## The parts that were actually hard

- **Allocation that can't be politely ignored.** Every GPU scheduler assigns
  work by setting `CUDA_VISIBLE_DEVICES`, which is *advisory* — anyone can
  override it and take a card that isn't theirs. Real enforcement is a cgroup
  v2 device filter, and since cgroup v2 removed v1's `devices.deny`, that means
  eBPF. Muster creates its cgroups under the delegated systemd user slice, so
  none of it needs root, and falls back to process-group signalling where
  cgroup v2 isn't available.
- **VRAM quotas, honestly.** NVIDIA offers no general per-process memory cap
  outside MPS and MIG. So device *visibility* is enforced in the kernel and
  memory is enforced by *policy* — monitor, warn, then kill. Claiming otherwise
  would be a lie.
- **A pid is not an identity.** Children are reparented to init when the daemon
  dies, so they keep running and a restart re-adopts them. But a pid may have
  been recycled onto an unrelated process, so every pid is recorded with its
  start time from `/proc/<pid>/stat` field 22 and verified before it is ever
  claimed or signalled.
- **Killing the whole tree.** One cgroup per job, torn down with `cgroup.kill`
  (Linux 5.14+), which is what finally solves a killed PyTorch job leaving
  eight dataloader workers pinning GPU memory.
- **Durability without a database.** A write-ahead log of JSON records, fsynced
  before any acknowledgement, with periodic snapshots. Recovery replays the log
  over the last snapshot and discards the torn final record a crash leaves
  behind, truncating to a clean boundary so appends resume safely.
- **Not reaching for Raft.** Multi-node belongs to a controller plus thin
  agents recovering from the WAL. At three machines, a consensus protocol is a
  self-inflicted wound.

## Tests

```console
$ cmake --build build -j && ./build/muster_tests
90 passed, 0 failed
```

No gtest — a test framework would undercut the no-dependencies promise, and the
harness this needs is sixty lines. The tests worth reading:

| test | what it pins down |
|---|---|
| `sched.a_big_job_is_not_starved_by_a_stream_of_small_ones` | ten long single-GPU jobs cannot take the last card from a waiting 4-GPU job |
| `sched.backfill_never_pushes_the_reservation_back` | simulates forward to the reserved instant and asserts the GPUs are genuinely free |
| `reclaim.a_job_pausing_between_epochs_is_never_reclaimed` | 20 cycles of four idle minutes and ten busy seconds never trigger a notification |
| `store.discards_a_torn_final_record` | a half-written record is dropped, and the log stays appendable |
| `daemon.restart_readopts_a_job_whose_process_survived` | kill the daemon, restart, the job is still running and flagged `adopted` |
| `daemon.restart_marks_a_job_failed_when_its_process_is_gone` | a forged pid start time is caught, not trusted |
| `runner.killing_the_process_group_takes_the_children_with_it` | no orphaned dataloader workers |
| `place.two_gpu_job_prefers_an_nvlink_pair` | and falls back to the next pair, not across a switch |

## Deliberately not doing

The failure mode for a project like this is drifting into a worse Kubernetes,
so these are decided in advance:

- Containers or image management — users bring their own conda environment.
- Hostile multi-tenancy. This is a trusted lab. Isolation prevents accidents,
  not attacks, and pretending otherwise would be worse than saying so.
- Distributed consensus. One controller, one WAL, recover on restart.
- Preemption with checkpoint/restore. CRIU plus `cuda-checkpoint` is
  fascinating and it is a v2 problem; wall-clock limits plus requeue get most
  of the benefit for a fraction of the work.
- Cloud bursting, billing, LDAP.

## Status

Working single-node scheduler: fair share, gang scheduling, EASY backfill,
topology-aware placement, idle reclamation, crash recovery, live dashboard.
Multi-node is not implemented — see the non-goals above for the shape it should
take when it is.

Built by [@FardeenCODEIIEST](https://github.com/FardeenCODEIIEST).
