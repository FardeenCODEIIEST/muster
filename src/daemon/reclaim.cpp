#include "muster/reclaim.hpp"

#include <algorithm>

namespace muster::daemon {
namespace {

// A job with no allocations anywhere is judged on a shorter window: it is far
// more likely to be a crashed run or a typo than a training loop pausing
// between epochs.
Duration effective_window(const IdleObservation& obs, const ReclaimConfig& cfg) {
  return obs.memory_allocated ? cfg.window : cfg.window / 2;
}

// The moment from which idleness is measured. Before the first working sample
// is seen, that is the job's start — otherwise a job would be judged idle for
// however long the daemon had been up before it launched.
TimePoint idle_baseline(const Job& j, const IdleObservation& obs) {
  if (obs.last_active.time_since_epoch().count() != 0) return obs.last_active;
  if (j.started.time_since_epoch().count() != 0) return j.started;
  return TimePoint{};
}

}  // namespace

const char* to_string(ReclaimAction a) {
  switch (a) {
    case ReclaimAction::None: return "none";
    case ReclaimAction::ClearIdle: return "clear";
    case ReclaimAction::MarkSuspected: return "suspected";
    case ReclaimAction::Notify: return "notify";
    case ReclaimAction::Reclaim: return "reclaim";
  }
  return "none";
}

ReclaimAction evaluate(const Job& j, const IdleObservation& obs, TimePoint now,
                       const ReclaimConfig& cfg) {
  if (j.state != JobState::Running) return ReclaimAction::None;

  // `gq keep` wins outright, and also resets anything already in flight.
  if (j.keep_until.time_since_epoch().count() != 0 && now < j.keep_until) {
    return j.idle == IdlePhase::Active ? ReclaimAction::None : ReclaimAction::ClearIdle;
  }

  const TimePoint baseline = idle_baseline(j, obs);
  if (baseline.time_since_epoch().count() == 0) return ReclaimAction::None;
  if (now <= baseline) {
    return j.idle == IdlePhase::Active ? ReclaimAction::None : ReclaimAction::ClearIdle;
  }

  const Duration idle_for = std::chrono::duration_cast<Duration>(now - baseline);
  const Duration window = effective_window(obs, cfg);
  // The grace can never swallow the window, or a short window (tests, demos,
  // an impatient operator) would skip the visible "suspected" band entirely
  // and jump straight from active to notified.
  const Duration grace = std::min(cfg.active_grace, std::chrono::duration_cast<Duration>(window / 2));

  // Working again: any sample at or above threshold resets the whole ladder.
  // This is the property that makes a job spiking between epochs safe.
  if (idle_for < grace) {
    return j.idle == IdlePhase::Active ? ReclaimAction::None : ReclaimAction::ClearIdle;
  }

  if (idle_for < window) {
    // Below threshold, but not for long enough to act on. Visible in `gq top`
    // as a countdown so nothing the daemon does is a surprise.
    return j.idle == IdlePhase::Suspected ? ReclaimAction::None : ReclaimAction::MarkSuspected;
  }

  if (j.idle != IdlePhase::Notified) return ReclaimAction::Notify;

  const TimePoint notified = j.notified_at.time_since_epoch().count() != 0 ? j.notified_at : now;
  if (now - notified >= cfg.grace) return ReclaimAction::Reclaim;
  return ReclaimAction::None;
}

Duration time_until_reclaim(const Job& j, const IdleObservation& obs, TimePoint now,
                            const ReclaimConfig& cfg) {
  if (j.state != JobState::Running) return Duration{0};
  if (j.keep_until.time_since_epoch().count() != 0 && now < j.keep_until) return Duration{0};

  if (j.idle == IdlePhase::Notified && j.notified_at.time_since_epoch().count() != 0) {
    const auto elapsed = std::chrono::duration_cast<Duration>(now - j.notified_at);
    return elapsed >= cfg.grace ? Duration{0} : Duration{cfg.grace - elapsed};
  }
  const TimePoint baseline = idle_baseline(j, obs);
  if (baseline.time_since_epoch().count() == 0 || now <= baseline) return Duration{0};

  const Duration idle_for = std::chrono::duration_cast<Duration>(now - baseline);
  const Duration window = effective_window(obs, cfg);
  if (idle_for >= window) return cfg.grace;
  return Duration{window - idle_for} + cfg.grace;
}

void ReclaimTracker::observe(const std::vector<Job>& running,
                             const std::vector<Device>& devices, TimePoint now) {
  for (const auto& j : running) {
    if (j.state != JobState::Running) continue;
    auto& obs = obs_[j.id];

    bool working = false;
    bool allocated = false;
    for (int idx : j.assigned) {
      auto it = std::find_if(devices.begin(), devices.end(),
                             [idx](const Device& d) { return d.index == idx; });
      if (it == devices.end()) continue;
      if (it->util_pct >= cfg_.util_threshold_pct) working = true;
      if (it->mem_used_mb >= cfg_.mem_floor_mb) allocated = true;
    }
    obs.memory_allocated = allocated;
    if (working) {
      obs.last_active = now;
    } else if (obs.last_active.time_since_epoch().count() == 0) {
      // First sample, and it is not working. Baseline at the job's start so a
      // long-running daemon does not declare a freshly launched job idle.
      obs.last_active = j.started.time_since_epoch().count() != 0 ? j.started : now;
    }
  }
}

ReclaimAction ReclaimTracker::decide(const Job& j, TimePoint now) const {
  auto it = obs_.find(j.id);
  static const IdleObservation kEmpty;
  return evaluate(j, it == obs_.end() ? kEmpty : it->second, now, cfg_);
}

const IdleObservation* ReclaimTracker::observation(int64_t job_id) const {
  auto it = obs_.find(job_id);
  return it == obs_.end() ? nullptr : &it->second;
}

}  // namespace muster::daemon
