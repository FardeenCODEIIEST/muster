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

## Prerequisites

**To build, you need three things, and nothing else:** Linux, a C++20 compiler
(g++ 11+ or clang 14+), and CMake 3.20+. There are no third-party libraries to
install — no package manager step, no vendored submodules. The finished binary
links against libc, libstdc++, libm and libgcc_s, and that is the complete list:

```console
$ ldd build/gq
	libstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6
	libm.so.6 => /lib/x86_64-linux-gnu/libm.so.6
	libgcc_s.so.1 => /lib/x86_64-linux-gnu/libgcc_s.so.1
	libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6
```

Notably, **the NVIDIA driver is not a build dependency.** NVML is loaded with
`dlopen("libnvidia-ml.so.1")` at startup rather than linked, so the binary
compiles and runs on a laptop with no GPU at all. That is deliberate: a
scheduler you can only build on the machine you're scheduling is a scheduler
nobody contributes to.

**Linux is not optional.** This is not portable code and isn't trying to be —
it is built directly on cgroup v2, `signalfd`, `epoll`, `/dev/ptmx`, `pipe2`,
`accept4` and `/proc`. It will not build on macOS or Windows (WSL2 is fine).

### What it needs at runtime, and what happens when that's missing

This is the part that decides whether it works on *your* machine. Every one of
these degrades rather than fails — the daemon starts and schedules jobs in all
of them, it just loses a capability and says so in the log.

| Needs | If it's missing | You lose |
|---|---|---|
| `libnvidia-ml.so.1` on the loader path (any NVIDIA driver) | falls back to the mock backend | real GPU data — utilization, memory and topology become simulated |
| cgroup v2 mounted at `/sys/fs/cgroup`, delegated via `user@$UID.service` | falls back to signalling the process group | reliable teardown; a job that calls `setsid()` can escape the kill |
| Linux 5.14+ (for `cgroup.kill`) | falls back to signalling each pid in the cgroup | atomic teardown — a process forking as we walk the list can survive |
| A writable state directory | daemon exits | everything; this one is fatal |
| Socket path under ~100 bytes | daemon exits with `socket path too long` | everything; see the note below |

Two specific traps, both of which cost me time:

- **`sudo gq daemon` is usually wrong.** The cgroup path targets *your*
  delegated user slice, so running as root puts jobs somewhere else entirely.
  Run it as the user who owns the work. Nothing here needs root.
- **The unix socket path has a hard 108-byte limit** (`sun_path`), and the
  socket lives inside the state directory. A deeply nested `MUSTER_STATE_DIR`
  fails at bind time with a clear error, but if you've never hit this before the
  cause is not obvious.

You don't have to guess which of these applied. The daemon reports both on the
first two lines it prints — this is a machine with a driver and working
delegation:

```console
$ gq daemon
info  muster daemon ready: 1 gpu(s) via nvml, socket /home/you/.local/state/muster/gqd.sock
info  containment: cgroup v2 under /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/muster.slice
```

`via mock` means NVML didn't load, and a `containment:` warning instead of an
info line means teardown is on the weaker fallback. `gq topo` prints the live
backend too, on its first line.

### What this was developed and tested on

Everything below is what I ran it on. Anything close to this works; the table
above is the authority on what "close" means.

| | |
|---|---|
| OS / kernel | Ubuntu 24.04, Linux 7.0.0-28 (cgroup v2, `cgroup.kill` present) |
| Toolchain | g++ 13.3.0, CMake 3.28.3 |
| GPU | NVIDIA GeForce GTX 1650, driver 580.173.02 |
| Multi-GPU behaviour | exercised on the mock 8-GPU backend, not on real silicon |

That last row is the honest caveat: I own one card. Gang scheduling,
reservations, backfill and topology-aware placement are all verified against
the mock backend and the simulator, not against eight real GPUs. The scheduling
logic is backend-agnostic — it consumes a device list and a topology matrix and
does not care where they came from — but "runs correctly on a real 8-GPU node"
is a claim I have not earned and am not making.

### Running it for a whole lab

The default is a **single-user daemon**: the RPC socket is `0600` and state
lives under `$HOME`, so each user who runs `gq daemon` gets a private scheduler
that believes every GPU is free — which defeats the entire point the moment two
people do it. Pick one:

**One shared daemon (what a lab actually wants).** One person runs the daemon;
everyone else points at it through a group-readable socket:

```bash
sudo groupadd muster
sudo usermod -aG muster alice bob                      # log out and back in
sudo install -d -o "$(whoami)" -g muster -m 2710 /var/lib/muster

gq daemon --state /var/lib/muster --socket-mode 0660   # not as root

# every user, in their shell profile:
export MUSTER_STATE_DIR=/var/lib/muster
```

The setgid bit (`2710`) is what makes the socket inherit the `muster` group;
`--x` on the directory is all a client needs, so nobody but the daemon's owner
can read the state log. **The caveat you must know before doing this: every job
runs as the daemon's user, not as the person who submitted it.** Output files
land with the wrong owner and `$HOME` is wrong. For a trusted lab sharing a
project directory that is often acceptable; if it isn't, use the next option.
Per-submitter identity needs a privileged helper that `setuid`s to the
submitter, and that isn't built.

The first thing this bites you with: a job inherits the submitter's working
directory, but runs as the daemon's user. Default home permissions are `0750`,
so a job submitted from `/home/alice` cannot enter it and dies before it
starts. Submit from somewhere both users can read — a shared project directory,
or `--dir /tmp` — or make the homes traversable with `chmod 0711`. The failure
says so explicitly rather than blaming your command:

```console
$ gq run -- python train.py
gq: job 5 done — cannot enter working directory /home/alice: Permission denied
    (the daemon runs as fardeen; use --dir to pick a directory it can read)
```

**Separate state dirs per user.** Everyone keeps their own daemon and their own
socket, and you agree out-of-band on who owns which GPUs — the spreadsheet, but
with working queues and reclamation inside each person's slice. Worse
scheduling, no shared-identity problem.

## Quickstart

```bash
cmake -S . -B build && cmake --build build -j
./build/muster_tests                              # 90 passed, 0 failed
sudo install -m755 build/gq /usr/local/bin/gq     # or just use ./build/gq

gq daemon &                     # once per machine
gq run -- python train.py       # from anywhere
```

**The dashboard is at <http://127.0.0.1:7010> as soon as the daemon is up** —
that's the default port, and the daemon prints the exact URL on startup. Change
it with `--port`, or `--port 0` to turn the web server off entirely.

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

`gq daemon` serves a live dashboard on **<http://127.0.0.1:7010>** — port
**7010** by default, printed on startup as `dashboard: http://127.0.0.1:7010`.
It shows GPU tiles with utilization, the queue in priority order with each job's
position and estimated start, the current reservation, per-user fair-share bars,
and reclamation countdowns. It updates over server-sent events, no polling and
no JavaScript framework.

Three endpoints, no build step and no bundler — the page is a single HTML file
compiled into the binary, so there is nothing to serve from disk and nothing to
install:

| path | what it is |
|---|---|
| `/` | the dashboard itself |
| `/api/state` | the whole state as JSON, the same blob `gq status` renders |
| `/api/events` | server-sent events, one message per tick |

Loopback by default: this is job control for everyone on the node, so exposing
it needs `--bind 0.0.0.0` as a deliberate act. `--port 0` disables the web
server; `--port -1` picks an ephemeral port.

```bash
gq daemon --port 7010 --bind 127.0.0.1     # the defaults, spelled out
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
  override it and take a card that isn't theirs. Muster puts each job in its
  own cgroup under the delegated systemd user slice (so none of it needs root),
  which buys reliable containment and teardown of the process tree, and falls
  back to process-group signalling where cgroup v2 isn't available. It does
  **not** yet enforce device visibility in the kernel: cgroup v2 removed v1's
  `devices.deny`, so that requires attaching an eBPF `cgroup/dev` program, and
  that isn't implemented. Allocation is still advisory; the cgroup is what makes
  *kill* honest, not what makes *assignment* honest.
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
- Preemption. CRIU plus `cuda-checkpoint` is fascinating and it is a v2
  problem. This has a real consequence worth stating plainly: **fair share
  orders the queue, it cannot take a GPU back.** A user who starts a job before
  their priority drops keeps that card until they finish or hit their limit, no
  matter how far their share falls in the meantime. Fair share decides who goes
  *next*, not who is running *now*. The wall-clock limit is the only thing that
  bounds a running job, which is why the default is 8h rather than infinity.
- Cloud bursting, billing, LDAP.

## Status

Working single-node scheduler: fair share, gang scheduling, EASY backfill,
topology-aware placement, idle reclamation, crash recovery, live dashboard.
Multi-node is not implemented — see the non-goals above for the shape it should
take when it is.

Built by [@FardeenCODEIIEST](https://github.com/FardeenCODEIIEST).

---

## Techniques learned

Kept as notes-to-self, because the point of building this was the parts I
didn't know beforehand. Each one names where in the tree to look.

### Process supervision

**A PTY is what makes a scheduler feel like no scheduler.** A pipe makes
programs buffer 4KB at a time and turns off their colour and progress bars,
because `isatty()` says no. Allocating a pseudo-terminal instead — open
`/dev/ptmx`, `grantpt`, `unlockpt`, `ptsname`, then `TIOCSCTTY` in the child to
make it the controlling terminal — is what makes `tqdm` render live and Ctrl-C
reach the process through the terminal line discipline rather than being
faked by the client. `src/runner/pty.cpp`.

**How to know whether `exec` failed.** After `fork`, the child is past the
point where it can return an error to you. The trick is a pipe with
`FD_CLOEXEC` set: the child writes `errno` into it only if `execvp` fails, so a
successful exec closes it silently and the parent reads EOF. Zero bytes means
success, four bytes means a real error to report. Pair it with a second
handshake pipe so the child blocks until the parent has finished putting it in
its cgroup. `src/runner/proc.cpp`.

**A pid is not an identity.** Pids get recycled, so a stored pid can point at
an unrelated process by the time you signal it — a genuinely dangerous bug,
since the fallback path signals a whole process group. Recording the process
start time from field 22 of `/proc/<pid>/stat` and re-checking it before
trusting the pid makes the identity stable. Field 22 is also a lesson in
parsing `/proc`: the comm field is in parentheses and can contain spaces and
brackets, so you must scan from the *last* `)`, not split on whitespace.

**cgroup v2 without root.** systemd delegates `user@$UID.service` to the
logged-in user, so you can create cgroups underneath it with no privileges at
all — which is what makes this installable by someone who doesn't own the
machine. `cgroup.kill` (Linux 5.14+) then terminates an entire subtree
atomically, closing the race where a process forks while you're walking
`cgroup.procs`. This is the thing that actually solves killed PyTorch jobs
leaving dataloader workers pinning VRAM. `src/runner/cgroup.cpp`.

### Event-driven servers

**Signals as file descriptors.** Signal handlers can only touch
`volatile sig_atomic_t` and async-signal-safe functions, which makes reaping
children from one genuinely painful. `signalfd` turns SIGCHLD and SIGTERM into
readable fds that sit in the same `epoll` set as every socket, so the whole
daemon is one loop with no handler-to-loop communication and no self-pipe
trick. `src/daemon/loop.cpp`.

**Never write directly to a socket from application code.** A blocking `write`
to a client that has stopped reading stalls the entire daemon. Every write goes
into a per-connection buffer, `EPOLLOUT` is enabled only while that buffer is
non-empty, and short writes are normal rather than exceptional. The bug this
causes if you get it wrong is subtle: I set `close_after_flush` *after* calling
the write helper, which had already flushed synchronously, so the connection
never closed and the client hung forever.

**Mutating a container you're iterating.** Broadcasting output to attached
clients while a failed write closes one of them invalidates the iterator
mid-loop. Collect the target fds into a vector first, then act. Obvious in
hindsight, invisible while writing it. `src/daemon/daemon.cpp`.

### Durability

**Write-ahead logging is smaller than it sounds.** Append a JSON record per
state change, `fsync` before acknowledging anything, and snapshot periodically
so replay stays bounded. The subtle half is crash recovery: a crash mid-append
leaves a torn final record, so recovery must discard it *and truncate the file
back to the last clean boundary*, or the next append produces a permanently
corrupt log. Compaction is snapshot-then-`rename`, which is atomic on POSIX.
`src/store/store.cpp`, and `store.discards_a_torn_final_record`.

### Scheduling theory

**Gang scheduling starves large jobs, and it's worse than intuition suggests.**
Single-GPU jobs keep slipping into every gap that opens, so a 16-GPU job can
wait days on a cluster that never looks full. The simulator quantifies it:
0.5h wait for 1-GPU jobs against 54.57h for 16-GPU jobs under a greedy policy.

**EASY backfill is the fix, and its correctness condition is precise.** Give
the head-of-queue job a reservation, then let a smaller job run ahead *only* if
it provably cannot delay that reservation — either it finishes before the
reserved start, or it fits in GPUs that will still be spare at that instant.
Getting the second clause wrong silently reintroduces starvation while still
looking like it works, which is why the test simulates forward to the reserved
instant and asserts the GPUs are genuinely free rather than checking the
decision. `src/sched/sched.cpp`.

**Fair share wants exponential decay, not a running total.** Priority falls as
recent usage rises, with a 24-hour half-life, so yesterday's hog yields today
but isn't punished all week. Decay-on-read (scale by `0.5^(Δt/half_life)` when
touched) avoids sweeping every user on a timer. `decay_usage` in
`src/store/store.cpp`.

### Judgement, mostly learned the hard way

**Test the mechanism, not the mock.** My mock GPU backend derived utilization
from whether the job was in its `Active` idle-phase — which is *computed from
utilization*. The loop was circular, so jobs could never go idle and the
reclamation tests passed while proving nothing. Rewriting it to read real CPU
tick deltas from `/proc` made it a genuine independent signal.

**A too-clever default can disable a feature entirely.** A 15-minute grace
period is right in production and swallows the whole window in a 30-second
demo, so the ladder jumped straight from active to reclaimed with no visible
warning state. Clamping the grace to `window/2` keeps every rung observable at
any timescale. Defaults that are correct only at production scale are a real
class of bug.

**`string_view` will happily outlive its string.** `s = trim(s)` where `s` is a
`string_view` parameter and `trim` returns a `std::string` binds to a temporary
that dies at the end of the statement. It didn't crash — it silently made
`--limit 2h` fail to parse. The fix is one word (`const std::string s =`), the
lesson is that a view parameter reassigned from a value-returning function is
always a bug.

**Terminal alignment is a display-width problem, not a byte-count problem.**
Padding with `s.size()` misaligns every row containing a multi-byte character:
`—` is three bytes and one column. Counting UTF-8 lead bytes (`(c & 0xC0) !=
0x80`) fixes the common case. `src/cli/format.cpp`.

**`pkill -f` matches your own command line.** `pkill -f 'gq daemon'` killed the
shell that ran it, because the pattern matched that shell's own arguments. The
process died, the stale binary stayed, and I debugged the wrong build for a
while. `pkill -x gq` is the correct tool.

**Choose the language for the reader, not the sunk cost.** This existed as
~1000 lines of working Go before being rewritten in C++, because the person who
has to defend it in an interview knows C++ and not Go. Throwing away working
code was correct; the alternative was a project I couldn't discuss.
