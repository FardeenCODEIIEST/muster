#include "muster/core.hpp"

#include <cstdio>
#include <sstream>

#include "muster/util.hpp"

namespace muster {

FakeClock::FakeClock() {
  // A fixed, readable instant so test failures print recognisable times.
  t_ = from_millis(1772348400000);  // 2026-03-01T09:00:00Z
}

bool is_terminal(JobState s) {
  switch (s) {
    case JobState::Done:
    case JobState::Failed:
    case JobState::Killed:
    case JobState::Reclaimed:
      return true;
    default:
      return false;
  }
}

const char* to_string(JobState s) {
  switch (s) {
    case JobState::Queued: return "queued";
    case JobState::Running: return "running";
    case JobState::Done: return "done";
    case JobState::Failed: return "failed";
    case JobState::Killed: return "killed";
    case JobState::Reclaimed: return "reclaimed";
  }
  return "unknown";
}

JobState job_state_from(const std::string& s) {
  if (s == "running") return JobState::Running;
  if (s == "done") return JobState::Done;
  if (s == "failed") return JobState::Failed;
  if (s == "killed") return JobState::Killed;
  if (s == "reclaimed") return JobState::Reclaimed;
  return JobState::Queued;
}

const char* to_string(IdlePhase p) {
  switch (p) {
    case IdlePhase::Active: return "active";
    case IdlePhase::Suspected: return "suspected";
    case IdlePhase::Notified: return "notified";
  }
  return "active";
}

IdlePhase idle_phase_from(const std::string& s) {
  if (s == "suspected") return IdlePhase::Suspected;
  if (s == "notified") return IdlePhase::Notified;
  return IdlePhase::Active;
}

TimePoint Job::deadline() const {
  if (started.time_since_epoch().count() == 0 || limit.count() <= 0) return TimePoint{};
  return started + limit;
}

Duration Job::runtime(TimePoint now) const {
  if (started.time_since_epoch().count() == 0) return Duration{0};
  TimePoint end = finished.time_since_epoch().count() != 0 ? finished : now;
  if (end < started) return Duration{0};
  return std::chrono::duration_cast<Duration>(end - started);
}

double Job::gpu_seconds(TimePoint now) const {
  return static_cast<double>(runtime(now).count()) / 1000.0 * static_cast<double>(gpus);
}

json::Value Job::to_json() const {
  json::Value v = json::Value::object();
  v.set("id", json::Value(id));
  v.set("user", json::Value(user));

  json::Value c = json::Value::array();
  for (const auto& a : cmd) c.push(json::Value(a));
  v.set("cmd", c);
  v.set("dir", json::Value(dir));
  v.set("gpus", json::Value(gpus));

  json::Value as = json::Value::array();
  for (int g : assigned) as.push(json::Value(g));
  v.set("assigned", as);

  v.set("state", json::Value(std::string(to_string(state))));
  if (!reason.empty()) v.set("reason", json::Value(reason));
  v.set("submitted", json::Value(to_millis(submitted)));
  v.set("started", json::Value(to_millis(started)));
  v.set("finished", json::Value(to_millis(finished)));
  v.set("limit_ms", json::Value(static_cast<int64_t>(limit.count())));
  v.set("pid", json::Value(pid));
  v.set("pid_start", json::Value(static_cast<int64_t>(pid_start)));
  v.set("exit_code", json::Value(exit_code));
  if (!cgroup.empty()) v.set("cgroup", json::Value(cgroup));
  v.set("idle", json::Value(std::string(to_string(idle))));
  v.set("idle_since", json::Value(to_millis(idle_since)));
  v.set("notified_at", json::Value(to_millis(notified_at)));
  v.set("keep_until", json::Value(to_millis(keep_until)));
  return v;
}

Job Job::from_json(const json::Value& v) {
  Job j;
  j.id = v["id"].as_int();
  j.user = v["user"].as_string();
  if (const auto* arr = v["cmd"].as_array()) {
    for (const auto& a : *arr) j.cmd.push_back(a.as_string());
  }
  j.dir = v["dir"].as_string();
  j.gpus = static_cast<int>(v["gpus"].as_int(1));
  if (const auto* arr = v["assigned"].as_array()) {
    for (const auto& a : *arr) j.assigned.push_back(static_cast<int>(a.as_int()));
  }
  j.state = job_state_from(v["state"].as_string("queued"));
  j.reason = v["reason"].as_string();
  j.submitted = from_millis(v["submitted"].as_int());
  j.started = from_millis(v["started"].as_int());
  j.finished = from_millis(v["finished"].as_int());
  j.limit = Duration(v["limit_ms"].as_int());
  j.pid = static_cast<int>(v["pid"].as_int());
  j.pid_start = static_cast<uint64_t>(v["pid_start"].as_int());
  j.exit_code = static_cast<int>(v["exit_code"].as_int());
  j.cgroup = v["cgroup"].as_string();
  j.idle = idle_phase_from(v["idle"].as_string("active"));
  j.idle_since = from_millis(v["idle_since"].as_int());
  j.notified_at = from_millis(v["notified_at"].as_int());
  j.keep_until = from_millis(v["keep_until"].as_int());
  return j;
}

json::Value Device::to_json() const {
  json::Value v = json::Value::object();
  v.set("index", json::Value(index));
  v.set("name", json::Value(name));
  v.set("uuid", json::Value(uuid));
  v.set("mem_total_mb", json::Value(mem_total_mb));
  v.set("mem_used_mb", json::Value(mem_used_mb));
  v.set("util_pct", json::Value(util_pct));
  return v;
}

Topology Topology::flat(int n) {
  Topology t;
  t.n = n;
  t.dist.assign(static_cast<std::size_t>(n), std::vector<int>(static_cast<std::size_t>(n), kLinkPHB));
  for (int i = 0; i < n; ++i) t.dist[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = kLinkSelf;
  return t;
}

int Topology::cost(const std::vector<int>& set) const {
  int total = 0;
  for (std::size_t i = 0; i < set.size(); ++i) {
    for (std::size_t k = i + 1; k < set.size(); ++k) {
      int a = set[i], b = set[k];
      if (a >= 0 && a < n && b >= 0 && b < n) {
        total += dist[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
      }
    }
  }
  return total;
}

std::string Topology::describe() const {
  auto name = [](int d) -> const char* {
    switch (d) {
      case kLinkSelf: return "X";
      case kLinkNVLink: return "NV";
      case kLinkPIX: return "PIX";
      case kLinkPHB: return "PHB";
      case kLinkSYS: return "SYS";
      default: return "?";
    }
  };
  std::ostringstream out;
  out << "     ";
  for (int i = 0; i < n; ++i) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%5s", ("GPU" + std::to_string(i)).c_str());
    out << buf;
  }
  out << "\n";
  for (int i = 0; i < n; ++i) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "GPU%-2d", i);
    out << buf;
    for (int k = 0; k < n; ++k) {
      std::snprintf(buf, sizeof(buf), "%5s", name(dist[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)]));
      out << buf;
    }
    out << "\n";
  }
  return out.str();
}

}  // namespace muster
