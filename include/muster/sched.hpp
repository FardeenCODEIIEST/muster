// The scheduler decides what runs next.
//
// Three ideas stack here, in order of how much trouble their absence causes:
//
//   - Fair share, so the person who checks nvidia-smi most obsessively stops
//     winning. Priority falls as a user's recent GPU-seconds rise, and that
//     usage decays, so yesterday stops mattering by tomorrow.
//
//   - Gang scheduling, because a 4-GPU job needs four cards at one instant,
//     not four cards eventually.
//
//   - EASY backfill, because gang scheduling on a busy node starves large jobs
//     forever: single-GPU jobs keep slipping into every gap that opens. The
//     head-of-queue job gets a reservation — a start time computed from when
//     running jobs must finish — and smaller jobs may run ahead of it only if
//     they provably cannot delay it.
//
// plan() is a pure function of its arguments. That is what makes the
// starvation and backfill-safety properties testable without a daemon.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "muster/core.hpp"

namespace muster::sched {

// Reports a user's decayed fair-share usage in GPU-seconds.
using UsageFn = std::function<double(const std::string&)>;

// One job the scheduler wants started, and on which devices.
struct Decision {
  Job job;
  std::vector<int> assigned;
  // True when this job was started ahead of a higher-priority job waiting on a
  // reservation. Surfaced so the dashboard can explain the overtake.
  bool backfill = false;
};

// The guaranteed start the head-of-queue job holds while it waits.
struct Reservation {
  int64_t job_id = 0;
  std::string user;
  int gpus = 0;
  TimePoint at{};
};

struct Plan {
  std::vector<Decision> start;
  std::optional<Reservation> reservation;
};

// Scheduling weight for a user with the given decayed usage. Strictly
// decreasing in usage, bounded in (0, 1]. One GPU-hour of recent usage halves
// a user's priority.
double priority(double usage);

// Sorts queued jobs into the order the scheduler considers them: highest
// priority first, then oldest submission, then lowest id. The tie-breaks make
// the order total, and therefore reproducible.
std::vector<Job> order(const std::vector<Job>& queued, const UsageFn& usage);

class Scheduler {
 public:
  Scheduler(const ClockSource* clock, Topology topo, int ngpu);

  // Computes which queued jobs should start now. Neither input is mutated.
  Plan plan(const std::vector<Job>& running, const std::vector<Job>& queued,
            const UsageFn& usage) const;

  // When a queued job is expected to begin, for display. Reuses the same
  // shadow calculation the scheduler reasons with, so the number the user sees
  // is not an independent guess.
  TimePoint estimate_start(const Job& job, const std::vector<Job>& running,
                           const std::vector<Job>& queued, const UsageFn& usage) const;

  int ngpu() const { return ngpu_; }
  const Topology& topology() const { return topo_; }
  void set_topology(Topology t, int ngpu);

 private:
  // Earliest instant at which `need` GPUs are simultaneously free, assuming
  // every running job runs to its full limit. Returns false when no
  // combination of projected finishes ever satisfies the request.
  bool shadow(const std::vector<Job>& running, const std::vector<Decision>& starting,
              const std::vector<int>& free, int need, TimePoint now,
              TimePoint* at, int* extra) const;

  std::vector<int> free_devices(const std::vector<Job>& running) const;

  const ClockSource* clock_;
  Topology topo_;
  int ngpu_;
};

}  // namespace muster::sched
