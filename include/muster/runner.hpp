// Launching and supervising job processes.
//
// Three things here are load-bearing and easy to get subtly wrong:
//
//   - The daemon owns the process, not the user's shell. Jobs therefore
//     survive SSH disconnects, which is the feature that makes people install
//     this voluntarily instead of running tmux and nohup by hand.
//
//   - Each job gets its own cgroup, so killing it kills the whole tree. This
//     is what finally solves a killed PyTorch job leaving eight dataloader
//     workers pinning GPU memory.
//
//   - The pid alone is not an identity. A daemon restart may find that pid
//     recycled onto somebody else's process, so every pid is recorded with its
//     start time from /proc and verified before it is ever signalled.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace muster::runner {

// A pseudo-terminal pair. Jobs run on a PTY rather than pipes so that
// progress bars, colour, and anything else that calls isatty() behave the way
// they would in a plain shell.
struct Pty {
  int master = -1;
  int slave = -1;
  bool ok() const { return master >= 0 && slave >= 0; }
  void close_all();
};

bool open_pty(Pty* out, std::string* err);
void set_winsize(int fd, int rows, int cols);

// A cgroup v2 directory holding one job's process tree.
class Cgroup {
 public:
  // Creates a cgroup for the job. Returns nullopt when cgroup v2 is not
  // available or not delegated to this user, in which case the caller falls
  // back to process-group signalling.
  static std::optional<Cgroup> create(int64_t job_id);

  const std::string& path() const { return path_; }
  bool add_pid(int pid) const;
  // Writes cgroup.kill (Linux 5.14+), which terminates the entire tree
  // atomically. Falls back to signalling every pid listed in cgroup.procs.
  bool kill_all() const;
  bool remove() const;

  // Whether a usable, writable cgroup v2 hierarchy was found.
  static bool available();
  // The delegated parent directory Muster creates job cgroups under.
  static std::string root();

 private:
  explicit Cgroup(std::string path) : path_(std::move(path)) {}
  std::string path_;
};

struct LaunchSpec {
  int64_t job_id = 0;
  std::vector<std::string> argv;
  std::string dir;
  std::vector<int> gpus;      // becomes CUDA_VISIBLE_DEVICES
  std::string cgroup_path;    // empty to skip cgroup placement
  int rows = 24;
  int cols = 80;
};

struct Launched {
  int pid = -1;
  int master_fd = -1;   // read the job's output from here
  uint64_t pid_start = 0;
};

// Forks and execs the job. On failure returns false and fills err with the
// child's errno, recovered through a close-on-exec pipe so an exec that never
// happened is reported as an error rather than a job that instantly exits.
bool launch(const LaunchSpec& spec, Launched* out, std::string* err);

// Field 22 of /proc/<pid>/stat: the process start time in clock ticks since
// boot. Zero when the process does not exist.
uint64_t read_pid_start(int pid);

// True only if pid exists AND was started at the recorded moment. Same pid,
// different start time means the pid was recycled and the job is gone.
bool pid_alive(int pid, uint64_t expect_start);

// Total CPU time (utime + stime) a process has consumed, in clock ticks.
// Zero when the process is gone.
//
// This is used only to drive the mock GPU backend: a job burning CPU is
// treated as one using its GPUs. It is a demo convenience, never a scheduling
// input — with real hardware, utilization comes from NVML.
uint64_t read_pid_cpu_ticks(int pid);

// Signals a process group, used when no cgroup is available.
bool kill_process_group(int pid, int sig);

}  // namespace muster::runner
