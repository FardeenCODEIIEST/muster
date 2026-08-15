#include <vector>

#include "harness.hpp"
#include "muster/reclaim.hpp"

using namespace muster;
using namespace muster::daemon;

namespace {

ReclaimConfig test_config() {
  ReclaimConfig cfg;
  cfg.window = std::chrono::minutes(5);
  cfg.grace = std::chrono::minutes(15);
  cfg.util_threshold_pct = 5;
  cfg.mem_floor_mb = 100;
  cfg.active_grace = std::chrono::seconds(60);
  cfg.keep_duration = std::chrono::hours(2);
  return cfg;
}

Job running_job(TimePoint started) {
  Job j;
  j.id = 1;
  j.user = "priya";
  j.gpus = 1;
  j.assigned = {0};
  j.state = JobState::Running;
  j.started = started;
  return j;
}

Device device(int util, int mem_mb) {
  Device d;
  d.index = 0;
  d.mem_total_mb = 81920;
  d.mem_used_mb = mem_mb;
  d.util_pct = util;
  return d;
}

// Drives the tracker and the job's phase together the way the daemon does, so
// tests exercise the real state machine rather than a single call.
struct Harness {
  ReclaimConfig cfg = test_config();
  ReclaimTracker tracker{cfg};
  // Declared before `job` because the constructor reads the clock to seed it.
  FakeClock clock;
  Job job;
  bool reclaimed = false;

  Harness() : job(running_job(clock.now())) {}

  // Advances by step and feeds one sample.
  ReclaimAction step(Duration step_by, int util, int mem_mb) {
    clock.advance(step_by);
    const std::vector<Job> running = {job};
    const std::vector<Device> devs = {device(util, mem_mb)};
    tracker.observe(running, devs, clock.now());
    const ReclaimAction a = tracker.decide(job, clock.now());
    switch (a) {
      case ReclaimAction::ClearIdle:
        job.idle = IdlePhase::Active;
        job.idle_since = TimePoint{};
        job.notified_at = TimePoint{};
        break;
      case ReclaimAction::MarkSuspected:
        job.idle = IdlePhase::Suspected;
        break;
      case ReclaimAction::Notify:
        job.idle = IdlePhase::Notified;
        job.notified_at = clock.now();
        break;
      case ReclaimAction::Reclaim:
        reclaimed = true;
        break;
      case ReclaimAction::None:
        break;
    }
    return a;
  }
};

}  // namespace

TEST(reclaim, a_busy_job_never_leaves_active) {
  Harness h;
  for (int i = 0; i < 200; ++i) {
    h.step(std::chrono::seconds(10), 94, 41000);
  }
  CHECK(h.job.idle == IdlePhase::Active);
  CHECK(!h.reclaimed);
}

TEST(reclaim, a_job_pausing_between_epochs_is_never_reclaimed) {
  // This is the false positive that would end adoption: a training loop that
  // stalls on the dataloader for a few minutes, spikes, and stalls again.
  // Utilization alone looks idle for long stretches.
  Harness h;
  for (int cycle = 0; cycle < 20; ++cycle) {
    // Four minutes below threshold — longer than most people would guess.
    for (int i = 0; i < 24; ++i) h.step(std::chrono::seconds(10), 0, 41000);
    // Then ten seconds of real work.
    h.step(std::chrono::seconds(10), 78, 41000);
  }
  CHECK(!h.reclaimed);
  // It may show as suspected mid-pause, which is fine and visible — but it
  // must never have been notified, because notification starts the kill timer.
  CHECK(h.job.notified_at.time_since_epoch().count() == 0);
}

TEST(reclaim, sustained_idle_walks_the_whole_ladder) {
  Harness h;
  // Establish that it was working, so the baseline is real.
  h.step(std::chrono::seconds(10), 90, 41000);
  CHECK(h.job.idle == IdlePhase::Active);

  // Past the active grace but inside the window: visible, not acted on.
  h.step(std::chrono::seconds(90), 0, 41000);
  CHECK(h.job.idle == IdlePhase::Suspected);
  CHECK(!h.reclaimed);

  // Past the window: the user is told and the grace timer starts.
  h.step(std::chrono::minutes(5), 0, 41000);
  CHECK(h.job.idle == IdlePhase::Notified);
  CHECK(h.job.notified_at.time_since_epoch().count() != 0);
  CHECK(!h.reclaimed);

  // Still inside the grace period: nothing happens yet.
  h.step(std::chrono::minutes(10), 0, 41000);
  CHECK(!h.reclaimed);

  // Grace elapsed.
  h.step(std::chrono::minutes(6), 0, 41000);
  CHECK(h.reclaimed);
}

TEST(reclaim, resuming_work_resets_the_ladder_even_after_notification) {
  Harness h;
  h.step(std::chrono::seconds(10), 90, 41000);
  // Inside the window: suspected, counting down, nobody told yet.
  h.step(std::chrono::seconds(90), 0, 41000);
  CHECK(h.job.idle == IdlePhase::Suspected);
  // Past the window: notified, and the grace timer is now running.
  h.step(std::chrono::minutes(5), 0, 41000);
  CHECK(h.job.idle == IdlePhase::Notified);

  // The user comes back from lunch and the job starts working again.
  h.step(std::chrono::seconds(10), 85, 41000);
  CHECK(h.job.idle == IdlePhase::Active);
  CHECK(h.job.notified_at.time_since_epoch().count() == 0);

  // And the grace timer is genuinely gone, not merely hidden.
  h.step(std::chrono::minutes(30), 88, 41000);
  CHECK(!h.reclaimed);
}

TEST(reclaim, keep_protects_a_job_that_is_genuinely_idle) {
  Harness h;
  h.step(std::chrono::seconds(10), 90, 41000);
  h.job.keep_until = h.clock.now() + std::chrono::hours(2);

  for (int i = 0; i < 100; ++i) h.step(std::chrono::minutes(1), 0, 41000);
  CHECK(!h.reclaimed);
  CHECK(h.job.idle == IdlePhase::Active);
}

TEST(reclaim, protection_expires_and_the_ladder_resumes) {
  Harness h;
  h.step(std::chrono::seconds(10), 90, 41000);
  h.job.keep_until = h.clock.now() + std::chrono::minutes(30);

  for (int i = 0; i < 29; ++i) h.step(std::chrono::minutes(1), 0, 41000);
  CHECK(!h.reclaimed);

  for (int i = 0; i < 60; ++i) h.step(std::chrono::minutes(1), 0, 41000);
  CHECK(h.reclaimed);
}

TEST(reclaim, a_job_that_allocated_nothing_is_judged_on_a_shorter_window) {
  // No CUDA context and no allocations after minutes of runtime is a far
  // stronger signal than low utilization: it is usually a crashed run or a
  // typo'd command holding a card.
  Harness h;
  h.step(std::chrono::seconds(10), 0, 0);
  // Half the normal window (2m30s) plus a margin, still under the full window.
  h.step(std::chrono::seconds(170), 0, 0);
  CHECK(h.job.idle == IdlePhase::Notified);

  // A job that did allocate is still merely suspected at the same point.
  Harness g;
  g.step(std::chrono::seconds(10), 0, 41000);
  g.step(std::chrono::seconds(170), 0, 41000);
  CHECK(g.job.idle == IdlePhase::Suspected);
}

TEST(reclaim, countdown_shrinks_as_the_deadline_approaches) {
  Harness h;
  h.step(std::chrono::seconds(10), 90, 41000);
  h.step(std::chrono::minutes(2), 0, 41000);

  const IdleObservation* obs = h.tracker.observation(h.job.id);
  REQUIRE(obs != nullptr);
  const Duration first = time_until_reclaim(h.job, *obs, h.clock.now(), h.cfg);
  CHECK(first.count() > 0);

  h.step(std::chrono::minutes(2), 0, 41000);
  const IdleObservation* obs2 = h.tracker.observation(h.job.id);
  REQUIRE(obs2 != nullptr);
  const Duration second = time_until_reclaim(h.job, *obs2, h.clock.now(), h.cfg);
  CHECK(second < first);
}

TEST(reclaim, a_window_shorter_than_the_active_grace_still_walks_the_ladder) {
  // Operators shorten the window for demos and impatient debugging. If the
  // active grace were allowed to exceed it, the job would skip the visible
  // "suspected" band and jump straight to notified — or, worse, never move.
  Harness h;
  h.cfg.window = std::chrono::seconds(4);
  h.cfg.grace = std::chrono::seconds(5);
  h.cfg.active_grace = std::chrono::seconds(60);  // deliberately incoherent
  h.tracker = ReclaimTracker(h.cfg);

  h.step(std::chrono::seconds(1), 90, 41000);
  h.step(std::chrono::seconds(3), 0, 41000);
  CHECK(h.job.idle == IdlePhase::Suspected);
  h.step(std::chrono::seconds(3), 0, 41000);
  CHECK(h.job.idle == IdlePhase::Notified);
  h.step(std::chrono::seconds(6), 0, 41000);
  CHECK(h.reclaimed);
}

TEST(reclaim, only_running_jobs_are_evaluated) {
  Harness h;
  h.job.state = JobState::Queued;
  const IdleObservation obs;
  CHECK(evaluate(h.job, obs, h.clock.now() + std::chrono::hours(5), h.cfg) == ReclaimAction::None);
}

TEST(reclaim, a_multi_gpu_job_counts_as_working_if_any_device_is_busy) {
  // Pipeline-parallel and MoE workloads leave some ranks idle for long
  // stretches; judging per-device would reclaim a perfectly healthy job.
  ReclaimConfig cfg = test_config();
  ReclaimTracker tracker(cfg);
  FakeClock clock;

  Job j = running_job(clock.now());
  j.gpus = 4;
  j.assigned = {0, 1, 2, 3};

  std::vector<Device> devs;
  for (int i = 0; i < 4; ++i) {
    Device d = device(0, 41000);
    d.index = i;
    if (i == 2) d.util_pct = 88;  // only rank 2 is doing anything
    devs.push_back(d);
  }

  for (int i = 0; i < 60; ++i) {
    clock.advance(std::chrono::seconds(30));
    tracker.observe({j}, devs, clock.now());
  }
  CHECK(tracker.decide(j, clock.now()) == ReclaimAction::None);
}
