#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <string>

#include "harness.hpp"
#include "muster/runner.hpp"
#include "muster/util.hpp"

using namespace muster;
using namespace muster::runner;

namespace {

// Reads from a PTY master until the child exits and the fd reports EOF/EIO.
std::string drain(int fd, int timeout_ms = 4000) {
  std::string out;
  struct pollfd p {
    fd, POLLIN, 0
  };
  while (true) {
    const int n = poll(&p, 1, timeout_ms);
    if (n <= 0) break;
    char buf[4096];
    const ssize_t got = ::read(fd, buf, sizeof(buf));
    if (got > 0) {
      out.append(buf, static_cast<std::size_t>(got));
      continue;
    }
    break;  // 0 or EIO: the slave side is gone
  }
  return out;
}

bool contains(const std::string& hay, const std::string& needle) {
  return hay.find(needle) != std::string::npos;
}

}  // namespace

TEST(runner, launches_a_command_and_captures_its_output) {
  LaunchSpec spec;
  spec.job_id = 1;
  spec.argv = {"/bin/echo", "hello", "muster"};
  spec.gpus = {0, 1};

  Launched out;
  std::string err;
  REQUIRE(launch(spec, &out, &err));
  CHECK(out.pid > 0);
  CHECK(out.master_fd >= 0);
  CHECK(out.pid_start > 0);

  const std::string text = drain(out.master_fd);
  CHECK(contains(text, "hello muster"));

  int status = 0;
  waitpid(out.pid, &status, 0);
  CHECK(WIFEXITED(status));
  CHECK_EQ(WEXITSTATUS(status), 0);
  ::close(out.master_fd);
}

TEST(runner, the_pty_master_is_non_blocking) {
  // The daemon is single-threaded and drains this fd in a loop until EAGAIN.
  // On a blocking fd that loop parks inside read() as soon as the buffer
  // empties, so the whole event loop — scheduling, RPC, the dashboard — stalls
  // between a job's output lines. Any job that printed anything froze the
  // daemon, and it looked like a dead webpage rather than a hung read.
  //
  // Asserted on the flag rather than by timing a read: a test that reproduces
  // the stall would hang instead of failing.
  LaunchSpec spec;
  spec.job_id = 1;
  spec.argv = {"/bin/sh", "-c", "echo one; sleep 5"};
  spec.gpus = {0};

  Launched out;
  std::string err;
  REQUIRE(launch(spec, &out, &err));
  REQUIRE(out.master_fd >= 0);

  const int flags = fcntl(out.master_fd, F_GETFL);
  REQUIRE(flags >= 0);
  CHECK((flags & O_NONBLOCK) != 0);

  kill_process_group(out.pid, SIGKILL);
  waitpid(out.pid, nullptr, 0);
  ::close(out.master_fd);
}

TEST(runner, sets_cuda_visible_devices_for_the_child) {
  LaunchSpec spec;
  spec.job_id = 2;
  spec.argv = {"/bin/sh", "-c", "echo DEV=$CUDA_VISIBLE_DEVICES JOB=$MUSTER_JOB_ID"};
  spec.gpus = {4, 5};

  Launched out;
  std::string err;
  REQUIRE(launch(spec, &out, &err));
  const std::string text = drain(out.master_fd);
  CHECK(contains(text, "DEV=4,5"));
  CHECK(contains(text, "JOB=2"));

  int status = 0;
  waitpid(out.pid, &status, 0);
  ::close(out.master_fd);
}

TEST(runner, reports_exec_failure_instead_of_a_job_that_vanishes) {
  // Without the close-on-exec error pipe this would look like a job that
  // started fine and immediately exited 127, which is a miserable thing to
  // debug at 2am.
  LaunchSpec spec;
  spec.job_id = 3;
  spec.argv = {"/nonexistent/definitely-not-here"};

  Launched out;
  std::string err;
  CHECK(!launch(spec, &out, &err));
  CHECK(!err.empty());
  CHECK(contains(err, "definitely-not-here"));
}

TEST(runner, rejects_an_empty_command) {
  LaunchSpec spec;
  Launched out;
  std::string err;
  CHECK(!launch(spec, &out, &err));
}

TEST(runner, the_child_runs_in_its_own_working_directory) {
  LaunchSpec spec;
  spec.job_id = 4;
  spec.argv = {"/bin/sh", "-c", "pwd"};
  spec.dir = "/tmp";

  Launched out;
  std::string err;
  REQUIRE(launch(spec, &out, &err));
  const std::string text = drain(out.master_fd);
  CHECK(contains(text, "/tmp"));
  int status = 0;
  waitpid(out.pid, &status, 0);
  ::close(out.master_fd);
}

TEST(runner, the_child_gets_a_real_tty) {
  // Jobs run on a PTY rather than pipes so progress bars and colour behave the
  // way they would in a plain shell.
  LaunchSpec spec;
  spec.job_id = 5;
  spec.argv = {"/bin/sh", "-c", "test -t 1 && echo IS_TTY || echo NOT_TTY"};

  Launched out;
  std::string err;
  REQUIRE(launch(spec, &out, &err));
  const std::string text = drain(out.master_fd);
  CHECK(contains(text, "IS_TTY"));
  int status = 0;
  waitpid(out.pid, &status, 0);
  ::close(out.master_fd);
}

TEST(runner, pid_identity_survives_and_then_does_not) {
  LaunchSpec spec;
  spec.job_id = 6;
  spec.argv = {"/bin/sleep", "30"};

  Launched out;
  std::string err;
  REQUIRE(launch(spec, &out, &err));
  CHECK(pid_alive(out.pid, out.pid_start));

  // A pid recorded with the wrong start time must never be believed: that is
  // exactly the recycled-pid case a daemon restart has to survive.
  CHECK(!pid_alive(out.pid, out.pid_start + 1));
  CHECK(!pid_alive(out.pid, 0));

  kill_process_group(out.pid, SIGKILL);
  int status = 0;
  waitpid(out.pid, &status, 0);
  CHECK(!pid_alive(out.pid, out.pid_start));
  ::close(out.master_fd);
}

TEST(runner, killing_the_process_group_takes_the_children_with_it) {
  // The everyday case this fixes: a killed PyTorch job leaving dataloader
  // workers behind, still pinning GPU memory.
  LaunchSpec spec;
  spec.job_id = 7;
  spec.argv = {"/bin/sh", "-c", "sleep 30 & sleep 30 & echo CHILDREN_UP; wait"};

  Launched out;
  std::string err;
  REQUIRE(launch(spec, &out, &err));

  // Wait until the shell has actually forked its children.
  struct pollfd p { out.master_fd, POLLIN, 0 };
  std::string seen;
  for (int i = 0; i < 40 && seen.find("CHILDREN_UP") == std::string::npos; ++i) {
    if (poll(&p, 1, 100) <= 0) continue;
    char buf[512];
    const ssize_t n = ::read(out.master_fd, buf, sizeof(buf));
    if (n > 0) seen.append(buf, static_cast<std::size_t>(n));
  }
  REQUIRE(contains(seen, "CHILDREN_UP"));

  CHECK(kill_process_group(out.pid, SIGKILL));
  int status = 0;
  waitpid(out.pid, &status, 0);
  CHECK(WIFSIGNALED(status));
  ::close(out.master_fd);
}

TEST(runner, cgroup_creation_either_works_or_declines_cleanly) {
  // cgroup v2 delegation is not available everywhere — containers, non-systemd
  // hosts, cgroup v1. The contract is that create() returns nullopt rather
  // than half-succeeding, so the caller can fall back to process groups.
  auto cg = Cgroup::create(9999);
  if (!cg) {
    CHECK(!Cgroup::available());
    return;
  }
  CHECK(Cgroup::available());
  CHECK(path_exists(cg->path()));
  CHECK(path_exists(cg->path() + "/cgroup.procs"));
  CHECK(cg->remove());
  CHECK(!path_exists(cg->path()));
}

TEST(runner, a_job_placed_in_a_cgroup_is_killed_by_the_cgroup) {
  auto cg = Cgroup::create(9998);
  if (!cg) return;  // no delegated cgroup v2 here; covered by the test above

  LaunchSpec spec;
  spec.job_id = 9998;
  spec.argv = {"/bin/sh", "-c", "sleep 30 & echo UP; wait"};
  spec.cgroup_path = cg->path();

  Launched out;
  std::string err;
  REQUIRE(launch(spec, &out, &err));

  struct pollfd p { out.master_fd, POLLIN, 0 };
  std::string seen;
  for (int i = 0; i < 40 && seen.find("UP") == std::string::npos; ++i) {
    if (poll(&p, 1, 100) <= 0) continue;
    char buf[512];
    const ssize_t n = ::read(out.master_fd, buf, sizeof(buf));
    if (n > 0) seen.append(buf, static_cast<std::size_t>(n));
  }
  REQUIRE(contains(seen, "UP"));

  CHECK(cg->kill_all());
  int status = 0;
  waitpid(out.pid, &status, 0);
  CHECK(!pid_alive(out.pid, out.pid_start));

  // The cgroup only becomes removable once every member is gone, so a
  // successful rmdir is itself the proof the whole tree died.
  bool removed = false;
  for (int i = 0; i < 50 && !removed; ++i) {
    removed = cg->remove();
    if (!removed) usleep(20000);
  }
  CHECK(removed);
  ::close(out.master_fd);
}
