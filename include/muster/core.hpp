// Domain model shared by every layer: jobs, GPU devices, interconnect
// topology, and the clock abstraction that lets the scheduler and the
// reclamation ladder be tested without sleeping.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "muster/json.hpp"

namespace muster {

using SysClock = std::chrono::system_clock;
using TimePoint = SysClock::time_point;
using Duration = std::chrono::milliseconds;

// ClockSource exists so scheduling and reclamation decisions can be driven
// deterministically in tests instead of by wall-clock sleeps.
class ClockSource {
 public:
  virtual ~ClockSource() = default;
  virtual TimePoint now() const = 0;
};

class RealClock final : public ClockSource {
 public:
  TimePoint now() const override { return SysClock::now(); }
};

class FakeClock final : public ClockSource {
 public:
  FakeClock();
  TimePoint now() const override { return t_; }
  void advance(Duration d) { t_ += d; }
  void set(TimePoint t) { t_ = t; }

 private:
  TimePoint t_;
};

// Lifecycle state. Exactly one is current at any moment.
enum class JobState { Queued, Running, Done, Failed, Killed, Reclaimed };

bool is_terminal(JobState s);
const char* to_string(JobState s);
JobState job_state_from(const std::string& s);

// Position on the reclamation ladder.
//
// active -> suspected -> notified -> reclaimed, with a grace period at every
// rung. Twenty minutes of grace costs the lab almost nothing; one wrongly
// killed three-day training run costs every user.
enum class IdlePhase { Active, Suspected, Notified };

const char* to_string(IdlePhase p);
IdlePhase idle_phase_from(const std::string& s);

// Job is one unit of work and the only thing the store persists.
struct Job {
  int64_t id = 0;
  std::string user;
  std::vector<std::string> cmd;
  std::string dir;

  int gpus = 1;                  // how many were requested
  std::vector<int> assigned;     // which device indices were granted

  JobState state = JobState::Queued;
  std::string reason;            // why it left the running state

  TimePoint submitted{};
  TimePoint started{};
  TimePoint finished{};
  Duration limit{0};             // wall-clock limit, used by backfill

  int pid = 0;
  uint64_t pid_start = 0;        // /proc/<pid>/stat field 22, for reuse detection
  int exit_code = 0;
  std::string cgroup;

  IdlePhase idle = IdlePhase::Active;
  TimePoint idle_since{};
  TimePoint notified_at{};
  TimePoint keep_until{};        // set by `gq keep`, suppresses reclamation

  // When the wall-clock limit expires. Epoch if not running or unlimited.
  TimePoint deadline() const;
  Duration runtime(TimePoint now) const;
  // GPUs held multiplied by seconds held: the fair-share charge.
  double gpu_seconds(TimePoint now) const;

  json::Value to_json() const;
  static Job from_json(const json::Value& v);
};

// Device is one GPU as reported by an inventory backend.
struct Device {
  int index = 0;
  std::string name;
  std::string uuid;
  int mem_total_mb = 0;
  int mem_used_mb = 0;
  int util_pct = 0;

  json::Value to_json() const;
};

// Interconnect distance classes, mirroring what `nvidia-smi topo -m` reports.
enum LinkDistance {
  kLinkSelf = 0,
  kLinkNVLink = 1,
  kLinkPIX = 2,   // same PCIe switch
  kLinkPHB = 3,   // same host bridge
  kLinkSYS = 4,   // crosses the CPU interconnect
};

// Topology is a symmetric distance matrix over device indices. Lower means
// more tightly coupled. A two-GPU job on an NVLink pair and the same job
// split across sockets are not the same job, which is why placement looks.
struct Topology {
  int n = 0;
  std::vector<std::vector<int>> dist;

  static Topology flat(int n);
  // Sum of pairwise distances across a candidate placement. Lower is better.
  int cost(const std::vector<int>& set) const;
  std::string describe() const;
};

// Choose which of the free devices to give a job asking for n GPUs, preferring
// the most tightly coupled set the fabric offers. Returns empty if it does not
// fit.
std::vector<int> place(const std::vector<int>& free, int n, const Topology& topo);

}  // namespace muster
