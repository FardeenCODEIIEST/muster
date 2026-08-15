// cgroup v2 placement for job process trees.
//
// Muster creates its cgroups under the systemd user slice, which is delegated
// to the logged-in user, so none of this needs root. Where that is
// unavailable — a container, a non-systemd host, cgroup v1 — create() returns
// nullopt and the caller falls back to signalling the process group. That
// fallback is weaker (a process that calls setsid() escapes it), which is
// exactly why the cgroup path is preferred when it exists.
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "muster/runner.hpp"
#include "muster/util.hpp"

namespace muster::runner {
namespace {

constexpr const char* kCgroupMount = "/sys/fs/cgroup";

// The delegated directory for this user's session, e.g.
// /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service
std::string user_delegated_dir() {
  const uid_t uid = geteuid();
  char buf[256];
  std::snprintf(buf, sizeof(buf), "%s/user.slice/user-%u.slice/user@%u.service",
                kCgroupMount, static_cast<unsigned>(uid), static_cast<unsigned>(uid));
  return buf;
}

bool write_to(const std::string& path, const std::string& data) {
  std::ofstream f(path);
  if (!f) return false;
  f << data;
  f.flush();
  return static_cast<bool>(f);
}

}  // namespace

std::string Cgroup::root() {
  if (const char* override_dir = std::getenv("MUSTER_CGROUP_ROOT"); override_dir && *override_dir) {
    return override_dir;
  }
  return user_delegated_dir() + "/muster.slice";
}

bool Cgroup::available() {
  // cgroup v2 exposes cgroup.controllers at the mount root; v1 does not.
  if (!path_exists(std::string(kCgroupMount) + "/cgroup.controllers")) return false;
  const std::string r = root();
  if (mkdir(r.c_str(), 0755) != 0 && errno != EEXIST) return false;
  return access(r.c_str(), W_OK) == 0;
}

std::optional<Cgroup> Cgroup::create(int64_t job_id) {
  if (!available()) return std::nullopt;
  const std::string path = root() + "/job-" + std::to_string(job_id);
  if (mkdir(path.c_str(), 0755) != 0 && errno != EEXIST) {
    log_debug("cgroup: mkdir " + path + " failed: " + std::strerror(errno));
    return std::nullopt;
  }
  return Cgroup(path);
}

bool Cgroup::add_pid(int pid) const {
  return write_to(path_ + "/cgroup.procs", std::to_string(pid));
}

bool Cgroup::kill_all() const {
  // cgroup.kill (Linux 5.14+) terminates the entire subtree atomically, with
  // no window for a process to fork away from the signal.
  if (write_to(path_ + "/cgroup.kill", "1")) return true;

  // Older kernels: signal every member. Racy by construction — a process
  // forking while we read the list can survive — but better than nothing.
  auto text = read_file(path_ + "/cgroup.procs");
  if (!text) return false;
  bool any = false;
  for (const auto& line : split(*text, '\n')) {
    const std::string t = trim(line);
    if (t.empty()) continue;
    const int pid = std::atoi(t.c_str());
    if (pid > 0 && ::kill(pid, SIGKILL) == 0) any = true;
  }
  return any;
}

bool Cgroup::remove() const {
  // rmdir only succeeds once the cgroup is empty, which is the desired
  // behaviour: a failure here means processes are still alive.
  return rmdir(path_.c_str()) == 0;
}

}  // namespace muster::runner
