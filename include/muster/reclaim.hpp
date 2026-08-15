// Idle-allocation reclamation.
//
// Contention is the visible problem; idle allocation is the expensive one. A
// card held by an abandoned notebook, a crashed run whose shell is still
// alive, or someone who went to lunch on Friday is worth exactly zero, and in
// most labs that loss is larger than queueing inefficiency by a wide margin.
//
// The trust constraint governs this entire design. Kill one person's
// three-day training run by mistake and adoption is over — not degraded,
// over. So the ladder is deliberately slow and loud, every rung is visible in
// `gq top`, and the user can always win by touching the GPU or running
// `gq keep`.
#pragma once

#include <map>
#include <vector>

#include "muster/core.hpp"

namespace muster::daemon {

struct ReclaimConfig {
  // How long utilization must stay low before the job is considered idle.
  Duration window = std::chrono::minutes(5);
  // How long after notifying the user before the GPUs are taken back.
  Duration grace = std::chrono::minutes(15);
  // Utilization at or above this counts as working.
  int util_threshold_pct = 5;
  // How recently a job must have been working to count as plainly active.
  // Below this it shows as "suspected" and starts a visible countdown, which
  // is what keeps a training loop pausing between epochs from ever alarming
  // anyone.
  Duration active_grace = std::chrono::seconds(60);
  // A job holding less than this on every assigned device never really
  // started: no CUDA context, no allocations. That is a stronger idle signal
  // than low utilization alone, so it is judged on a shorter window.
  int mem_floor_mb = 100;
  // How long `gq keep` protects a job from the ladder.
  Duration keep_duration = std::chrono::hours(2);
};

enum class ReclaimAction {
  None,           // no transition
  ClearIdle,      // job is working again; back to active
  MarkSuspected,  // below threshold, but the window has not elapsed yet
  Notify,         // window elapsed; tell the user and start the grace timer
  Reclaim,        // grace elapsed; take the GPUs back
};

const char* to_string(ReclaimAction a);

// What the poller has observed about one running job.
struct IdleObservation {
  // Last moment any assigned device was at or above the utilization threshold.
  TimePoint last_active{};
  // Whether any assigned device holds more than mem_floor_mb.
  bool memory_allocated = false;
};

// The decision itself, as a pure function of the job, what was observed, and
// the time. Being pure is what makes the false-positive resistance testable:
// a job that spikes briefly between epochs must never reach Notify.
ReclaimAction evaluate(const Job& j, const IdleObservation& obs, TimePoint now,
                       const ReclaimConfig& cfg);

// How long until this job would be reclaimed, for display. Zero when it is not
// on the ladder.
Duration time_until_reclaim(const Job& j, const IdleObservation& obs, TimePoint now,
                            const ReclaimConfig& cfg);

// Accumulates observations across polls.
class ReclaimTracker {
 public:
  explicit ReclaimTracker(ReclaimConfig cfg) : cfg_(cfg) {}

  // Feeds one poll of device state. Jobs whose devices are working have their
  // last_active stamped forward.
  void observe(const std::vector<Job>& running, const std::vector<Device>& devices,
               TimePoint now);

  ReclaimAction decide(const Job& j, TimePoint now) const;
  const IdleObservation* observation(int64_t job_id) const;
  void forget(int64_t job_id) { obs_.erase(job_id); }

  const ReclaimConfig& config() const { return cfg_; }

 private:
  ReclaimConfig cfg_;
  std::map<int64_t, IdleObservation> obs_;
};

}  // namespace muster::daemon
