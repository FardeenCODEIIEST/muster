#include <fcntl.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "muster/runner.hpp"
#include "muster/util.hpp"

namespace muster::runner {
namespace {

// Writes a byte and ignores EINTR. Used for the tiny handshake pipes.
void write_byte(int fd, char c) {
  while (::write(fd, &c, 1) < 0 && errno == EINTR) {
  }
}

// Which step of the child's setup failed. Sent alongside errno so the parent
// can name the real cause: reporting a failed chdir as though the *command*
// were unrunnable sends you hunting through file modes on the wrong file. In a
// shared lab that is the common case — the daemon runs as one user and cannot
// enter the submitter's home, which is where they submitted from.
enum class ChildStage : int { Setsid = 1, Tty, Dup2, Chdir, Exec };

struct ChildError {
  int stage;
  int err;
};

[[noreturn]] void child_fail(int err_fd, ChildStage stage, int err) {
  // The parent is waiting on this pipe; hand it the errno so it can report
  // "no such file" instead of a job that mysteriously exited.
  const ChildError ce{static_cast<int>(stage), err};
  ssize_t ignored = ::write(err_fd, &ce, sizeof(ce));
  (void)ignored;
  _exit(127);
}

// Describes the failure in terms of what was being attempted.
std::string describe(const ChildError& ce, const std::string& cmd, const std::string& dir) {
  const std::string reason = std::strerror(ce.err);
  switch (static_cast<ChildStage>(ce.stage)) {
    case ChildStage::Chdir:
      return "cannot enter working directory " + dir + ": " + reason +
             (ce.err == EACCES ? " (the daemon runs as " + current_user() +
                                 "; use --dir to pick a directory it can read)"
                               : "");
    case ChildStage::Setsid:
    case ChildStage::Tty:
    case ChildStage::Dup2:
      return "could not set up the job's terminal: " + reason;
    case ChildStage::Exec:
    default:
      return cmd + ": " + reason;
  }
}

std::string join_gpus(const std::vector<int>& gpus) {
  std::string s;
  for (std::size_t i = 0; i < gpus.size(); ++i) {
    if (i) s += ',';
    s += std::to_string(gpus[i]);
  }
  return s;
}

}  // namespace

bool launch(const LaunchSpec& spec, Launched* out, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  if (spec.argv.empty()) return fail("empty command");

  Pty pty;
  std::string pty_err;
  if (!open_pty(&pty, &pty_err)) return fail(pty_err);
  set_winsize(pty.master, spec.rows, spec.cols);

  // go[]: parent tells the child when its cgroup membership is established, so
  // the child cannot exec and spawn helpers before it has been contained.
  // errp[]: close-on-exec, so a successful exec closes it and the parent reads
  // EOF; a failed exec writes errno through it instead.
  int go[2] = {-1, -1};
  int errp[2] = {-1, -1};
  if (pipe2(go, O_CLOEXEC) != 0) {
    pty.close_all();
    return fail(std::string("pipe: ") + std::strerror(errno));
  }
  if (pipe2(errp, O_CLOEXEC) != 0) {
    ::close(go[0]);
    ::close(go[1]);
    pty.close_all();
    return fail(std::string("pipe: ") + std::strerror(errno));
  }

  // Build argv and the environment additions before forking: nothing after
  // fork() in the child may allocate, because only the forking thread survives
  // and the allocator's locks may be held by a thread that no longer exists.
  std::vector<char*> argv;
  argv.reserve(spec.argv.size() + 1);
  for (const auto& a : spec.argv) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);

  const std::string cuda_env = join_gpus(spec.gpus);
  const std::string job_env = std::to_string(spec.job_id);
  const std::string dir = spec.dir;

  const pid_t pid = fork();
  if (pid < 0) {
    ::close(go[0]);
    ::close(go[1]);
    ::close(errp[0]);
    ::close(errp[1]);
    pty.close_all();
    return fail(std::string("fork: ") + std::strerror(errno));
  }

  if (pid == 0) {
    // ---- child ----
    ::close(go[1]);
    ::close(errp[0]);
    ::close(pty.master);

    // Wait for the parent to finish cgroup placement.
    char ready = 0;
    while (::read(go[0], &ready, 1) < 0 && errno == EINTR) {
    }
    ::close(go[0]);

    // New session, and adopt the PTY as the controlling terminal so job
    // control and isatty() behave as they would under a real shell.
    if (setsid() < 0) child_fail(errp[1], ChildStage::Setsid, errno);
    if (ioctl(pty.slave, TIOCSCTTY, 0) < 0) child_fail(errp[1], ChildStage::Tty, errno);

    if (dup2(pty.slave, STDIN_FILENO) < 0) child_fail(errp[1], ChildStage::Dup2, errno);
    if (dup2(pty.slave, STDOUT_FILENO) < 0) child_fail(errp[1], ChildStage::Dup2, errno);
    if (dup2(pty.slave, STDERR_FILENO) < 0) child_fail(errp[1], ChildStage::Dup2, errno);
    if (pty.slave > STDERR_FILENO) ::close(pty.slave);

    if (!dir.empty() && chdir(dir.c_str()) != 0) child_fail(errp[1], ChildStage::Chdir, errno);

    setenv("CUDA_VISIBLE_DEVICES", cuda_env.c_str(), 1);
    setenv("MUSTER_JOB_ID", job_env.c_str(), 1);
    // Lets a script detect it is running under the scheduler.
    setenv("MUSTER", "1", 1);

    // Hand the job a clean signal environment. Two things leak across exec and
    // both are load-bearing here:
    //
    //   - The blocked mask. signalfd requires the daemon to block SIGINT and
    //     SIGTERM, and a blocked mask survives fork *and* exec. Inheriting it
    //     leaves every job unable to receive the exact signals used to stop
    //     it: Ctrl-C through the PTY does nothing, and the SIGTERM in
    //     "graceful stop, then kill" is silently discarded, so every job dies
    //     by SIGKILL with no chance to checkpoint or clean up.
    //   - Dispositions set to SIG_IGN, which also survive exec. The CLI
    //     ignores SIGPIPE for its own sake; a job that inherits that sees
    //     write errors where it expected to die quietly at the end of a pipe.
    //
    // Handlers reset to default on exec by themselves, so only these two need
    // undoing.
    sigset_t empty;
    sigemptyset(&empty);
    sigprocmask(SIG_SETMASK, &empty, nullptr);
    signal(SIGPIPE, SIG_DFL);

    execvp(argv[0], argv.data());
    child_fail(errp[1], ChildStage::Exec, errno);
  }

  // ---- parent ----
  ::close(go[0]);
  ::close(errp[1]);
  ::close(pty.slave);
  pty.slave = -1;

  // Record identity before releasing the child: pid plus start time, so a
  // later restart can tell this process from a recycled pid.
  const uint64_t pid_start = read_pid_start(pid);

  if (!spec.cgroup_path.empty()) {
    if (!write_file(spec.cgroup_path + "/cgroup.procs", std::to_string(pid))) {
      log_warn("runner: could not place job " + std::to_string(spec.job_id) +
               " in cgroup; falling back to process-group signalling");
    }
  }

  write_byte(go[1], 'g');
  ::close(go[1]);

  // A successful exec closes errp[1], giving EOF. Anything read is the stage
  // and errno of whichever setup step failed.
  ChildError ce{};
  ssize_t n;
  do {
    n = ::read(errp[0], &ce, sizeof(ce));
  } while (n < 0 && errno == EINTR);
  ::close(errp[0]);

  if (n == static_cast<ssize_t>(sizeof(ce))) {
    int status = 0;
    waitpid(pid, &status, 0);
    ::close(pty.master);
    return fail(describe(ce, spec.argv[0], dir));
  }

  out->pid = pid;
  out->master_fd = pty.master;
  out->pid_start = pid_start;
  return true;
}

uint64_t read_pid_start(int pid) {
  auto text = read_file("/proc/" + std::to_string(pid) + "/stat");
  if (!text) return 0;
  // The comm field is parenthesised and may itself contain spaces and
  // parentheses, so parsing starts after the LAST ')'.
  const std::size_t close_paren = text->rfind(')');
  if (close_paren == std::string::npos) return 0;

  std::istringstream ss(text->substr(close_paren + 1));
  // Fields after ')' begin at field 3 (state), so starttime (field 22) is the
  // 20th token here.
  std::string tok;
  for (int i = 0; i < 20; ++i) {
    if (!(ss >> tok)) return 0;
  }
  return std::strtoull(tok.c_str(), nullptr, 10);
}

uint64_t read_pid_cpu_ticks(int pid) {
  auto text = read_file("/proc/" + std::to_string(pid) + "/stat");
  if (!text) return 0;
  const std::size_t close_paren = text->rfind(')');
  if (close_paren == std::string::npos) return 0;

  std::istringstream ss(text->substr(close_paren + 1));
  std::string tok;
  uint64_t utime = 0, stime = 0;
  // Fields after ')' start at field 3, so utime (14) is token 11 and
  // stime (15) is token 12.
  for (int i = 0; i <= 12; ++i) {
    if (!(ss >> tok)) return 0;
    if (i == 11) utime = std::strtoull(tok.c_str(), nullptr, 10);
    if (i == 12) stime = std::strtoull(tok.c_str(), nullptr, 10);
  }
  return utime + stime;
}

bool pid_alive(int pid, uint64_t expect_start) {
  if (pid <= 0 || expect_start == 0) return false;
  return read_pid_start(pid) == expect_start;
}

bool kill_process_group(int pid, int sig) {
  if (pid <= 0) return false;
  // Negative pid signals the whole process group, which is why launch() calls
  // setsid(): the job's group id equals its pid.
  return ::kill(-pid, sig) == 0;
}

}  // namespace muster::runner
