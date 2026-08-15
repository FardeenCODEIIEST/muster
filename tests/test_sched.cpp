#include <algorithm>
#include <map>
#include <string>

#include "harness.hpp"
#include "muster/gpu.hpp"
#include "muster/sched.hpp"

using namespace muster;
using namespace muster::sched;

namespace {

int64_t g_next_id = 1;

Job queued(const std::string& user, int gpus, Duration limit, TimePoint submitted) {
  Job j;
  j.id = g_next_id++;
  j.user = user;
  j.gpus = gpus;
  j.limit = limit;
  j.submitted = submitted;
  j.state = JobState::Queued;
  j.cmd = {"train"};
  return j;
}

Job running(const std::string& user, std::vector<int> devices, Duration limit, TimePoint started) {
  Job j;
  j.id = g_next_id++;
  j.user = user;
  j.gpus = static_cast<int>(devices.size());
  j.assigned = std::move(devices);
  j.limit = limit;
  j.started = started;
  j.state = JobState::Running;
  j.cmd = {"train"};
  return j;
}

UsageFn flat_usage() {
  return [](const std::string&) { return 0.0; };
}

UsageFn usage_map(std::map<std::string, double> m) {
  return [m](const std::string& u) {
    auto it = m.find(u);
    return it == m.end() ? 0.0 : it->second;
  };
}

Topology mock_topo(int n) { return gpu::open_mock(n)->topology(); }

bool started_in(const Plan& p, int64_t id) {
  return std::any_of(p.start.begin(), p.start.end(),
                     [id](const Decision& d) { return d.job.id == id; });
}

const Decision* decision_for(const Plan& p, int64_t id) {
  for (const auto& d : p.start) {
    if (d.job.id == id) return &d;
  }
  return nullptr;
}

// The property EASY backfill exists to guarantee: once the plan is applied,
// the reserved job really can start at its reserved time. Counts how many
// devices are still occupied at that instant by jobs that run past it.
int devices_busy_at(const std::vector<Job>& running_jobs, const Plan& plan, TimePoint at,
                    TimePoint now) {
  int busy = 0;
  for (const auto& j : running_jobs) {
    if (j.started + j.limit > at) busy += static_cast<int>(j.assigned.size());
  }
  for (const auto& d : plan.start) {
    if (now + d.job.limit > at) busy += static_cast<int>(d.assigned.size());
  }
  return busy;
}

}  // namespace

TEST(sched, priority_falls_as_usage_rises) {
  CHECK(priority(0) > priority(3600));
  CHECK(priority(3600) > priority(36000));
  CHECK_EQ(priority(0), 1.0);
  // One GPU-hour of recent usage halves priority.
  CHECK(priority(3600) > 0.49 && priority(3600) < 0.51);
  // Negative or absurd inputs must not produce a negative priority.
  CHECK(priority(-5) <= 1.0 && priority(-5) > 0.0);
}

TEST(sched, fair_share_puts_the_heavy_user_last) {
  FakeClock clock;
  const TimePoint t0 = clock.now();
  // amit submitted first, but has burned four GPU-hours today.
  std::vector<Job> q = {
      queued("amit", 1, std::chrono::hours(1), t0),
      queued("priya", 1, std::chrono::hours(1), t0 + std::chrono::seconds(10)),
  };
  const auto ordered = order(q, usage_map({{"amit", 4 * 3600.0}, {"priya", 0.0}}));
  REQUIRE(ordered.size() == 2);
  CHECK_EQ(ordered[0].user, std::string("priya"));
  CHECK_EQ(ordered[1].user, std::string("amit"));
}

TEST(sched, equal_usage_falls_back_to_submission_order) {
  FakeClock clock;
  const TimePoint t0 = clock.now();
  std::vector<Job> q = {
      queued("b", 1, std::chrono::hours(1), t0 + std::chrono::seconds(20)),
      queued("a", 1, std::chrono::hours(1), t0),
  };
  const auto ordered = order(q, flat_usage());
  REQUIRE(ordered.size() == 2);
  CHECK_EQ(ordered[0].user, std::string("a"));
}

TEST(sched, gang_scheduling_holds_a_job_until_all_its_gpus_are_free) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(4), 4);
  const TimePoint now = clock.now();

  std::vector<Job> run = {running("amit", {0}, std::chrono::hours(1), now)};
  std::vector<Job> q = {queued("priya", 4, std::chrono::minutes(30), now)};

  const Plan p = s.plan(run, q, flat_usage());
  CHECK(p.start.empty());  // 3 free is not 4
  REQUIRE(p.reservation.has_value());
  CHECK_EQ(p.reservation->gpus, 4);
}

TEST(sched, the_blocked_head_job_gets_a_reservation_at_the_right_time) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(4), 4);
  const TimePoint now = clock.now();

  std::vector<Job> run = {
      running("a", {0}, std::chrono::minutes(20), now),
      running("b", {1}, std::chrono::minutes(40), now),
      running("c", {2}, std::chrono::minutes(60), now),
  };
  std::vector<Job> q = {queued("priya", 4, std::chrono::minutes(30), now)};

  const Plan p = s.plan(run, q, flat_usage());
  REQUIRE(p.reservation.has_value());
  // Needs all four, so it waits for the last of the three to finish.
  CHECK(p.reservation->at == now + std::chrono::minutes(60));
}

TEST(sched, backfill_admits_a_short_job_and_refuses_a_long_one) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(4), 4);
  const TimePoint now = clock.now();

  // Three cards busy for an hour, one free.
  std::vector<Job> run = {
      running("a", {0}, std::chrono::minutes(60), now),
      running("b", {1}, std::chrono::minutes(60), now),
      running("c", {2}, std::chrono::minutes(60), now),
  };
  Job big = queued("priya", 4, std::chrono::minutes(30), now);
  Job small_short = queued("sana", 1, std::chrono::minutes(10), now + std::chrono::seconds(1));
  Job small_long = queued("raj", 1, std::chrono::minutes(120), now + std::chrono::seconds(2));
  std::vector<Job> q = {big, small_short, small_long};

  const Plan p = s.plan(run, q, flat_usage());
  REQUIRE(p.reservation.has_value());
  CHECK_EQ(p.reservation->job_id, big.id);

  // The short job finishes well before the reservation, so it is free money.
  CHECK(started_in(p, small_short.id));
  const Decision* d = decision_for(p, small_short.id);
  REQUIRE(d != nullptr);
  CHECK(d->backfill);

  // The long one would still be holding a card when the big job is due.
  CHECK(!started_in(p, small_long.id));

  // And the guarantee itself: four cards really are free at the reserved time.
  const int busy = devices_busy_at(run, p, p.reservation->at, now);
  CHECK(4 - busy >= big.gpus);
}

TEST(sched, a_big_job_is_not_starved_by_a_stream_of_small_ones) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(4), 4);
  const TimePoint now = clock.now();

  std::vector<Job> run = {
      running("a", {0}, std::chrono::minutes(30), now),
      running("b", {1}, std::chrono::minutes(30), now),
      running("c", {2}, std::chrono::minutes(30), now),
  };
  Job big = queued("priya", 4, std::chrono::hours(2), now);

  // A steady stream of long-running single-GPU jobs, exactly the workload that
  // starves a big job under naive priority scheduling.
  std::vector<Job> q = {big};
  for (int i = 0; i < 10; ++i) {
    q.push_back(queued("flood", 1, std::chrono::hours(4), now + std::chrono::seconds(i + 1)));
  }

  const Plan p = s.plan(run, q, flat_usage());
  REQUIRE(p.reservation.has_value());
  CHECK_EQ(p.reservation->job_id, big.id);
  // None of the flood may take the last card: they would all outlive the
  // reservation. This is the entire point of the reservation.
  CHECK(p.start.empty());

  // Once the running jobs are gone, the big job runs.
  clock.advance(std::chrono::minutes(31));
  const Plan p2 = s.plan({}, q, flat_usage());
  CHECK(started_in(p2, big.id));
  const Decision* d = decision_for(p2, big.id);
  REQUIRE(d != nullptr);
  CHECK_EQ(d->assigned.size(), std::size_t(4));
  CHECK(!d->backfill);
}

TEST(sched, backfill_never_pushes_the_reservation_back) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(8), 8);
  const TimePoint now = clock.now();

  std::vector<Job> run = {
      running("a", {0, 1}, std::chrono::minutes(45), now),
      running("b", {2}, std::chrono::minutes(15), now),
      running("c", {3}, std::chrono::minutes(90), now),
  };
  Job big = queued("priya", 6, std::chrono::hours(1), now);
  std::vector<Job> q = {big};
  // A mixed bag of durations; the scheduler must sort out which are safe.
  const int mins[] = {5, 200, 12, 400, 30, 8};
  for (int i = 0; i < 6; ++i) {
    q.push_back(queued("mix", 1, std::chrono::minutes(mins[i]), now + std::chrono::seconds(i + 1)));
  }

  const Plan p = s.plan(run, q, flat_usage());
  REQUIRE(p.reservation.has_value());
  CHECK_EQ(p.reservation->job_id, big.id);

  const int busy = devices_busy_at(run, p, p.reservation->at, now);
  CHECK(8 - busy >= big.gpus);
}

TEST(sched, an_empty_queue_produces_no_reservation) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(4), 4);
  const Plan p = s.plan({}, {}, flat_usage());
  CHECK(p.start.empty());
  CHECK(!p.reservation.has_value());
}

TEST(sched, everything_that_fits_starts_immediately_on_an_idle_node) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(8), 8);
  const TimePoint now = clock.now();
  std::vector<Job> q = {
      queued("a", 2, std::chrono::hours(1), now),
      queued("b", 2, std::chrono::hours(1), now + std::chrono::seconds(1)),
      queued("c", 4, std::chrono::hours(1), now + std::chrono::seconds(2)),
  };
  const Plan p = s.plan({}, q, flat_usage());
  CHECK_EQ(p.start.size(), std::size_t(3));
  CHECK(!p.reservation.has_value());
  // Nothing was flagged as a backfill: none of them jumped anyone.
  for (const auto& d : p.start) CHECK(!d.backfill);
}

TEST(sched, assignments_from_a_plan_never_overlap) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(8), 8);
  const TimePoint now = clock.now();
  std::vector<Job> run = {running("x", {0}, std::chrono::hours(1), now)};
  std::vector<Job> q = {
      queued("a", 2, std::chrono::hours(1), now),
      queued("b", 2, std::chrono::hours(1), now + std::chrono::seconds(1)),
      queued("c", 2, std::chrono::hours(1), now + std::chrono::seconds(2)),
  };
  const Plan p = s.plan(run, q, flat_usage());

  std::vector<bool> seen(8, false);
  seen[0] = true;  // held by the running job
  for (const auto& d : p.start) {
    for (int g : d.assigned) {
      REQUIRE(g >= 0 && g < 8);
      CHECK(!seen[static_cast<std::size_t>(g)]);
      seen[static_cast<std::size_t>(g)] = true;
    }
  }
}

TEST(sched, placement_through_the_scheduler_prefers_nvlink_pairs) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(8), 8);
  const TimePoint now = clock.now();
  std::vector<Job> q = {queued("a", 2, std::chrono::hours(1), now)};
  const Plan p = s.plan({}, q, flat_usage());
  REQUIRE(p.start.size() == 1);
  const auto& set = p.start[0].assigned;
  REQUIRE(set.size() == 2);
  CHECK_EQ(s.topology().cost(set), int(kLinkNVLink));
}

TEST(sched, a_job_larger_than_the_node_is_skipped_not_deadlocked) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(4), 4);
  const TimePoint now = clock.now();
  // The daemon rejects these at submit time, but the scheduler must not wedge
  // if one ever reaches it.
  std::vector<Job> q = {
      queued("greedy", 16, std::chrono::hours(1), now),
      queued("normal", 1, std::chrono::hours(1), now + std::chrono::seconds(1)),
  };
  const Plan p = s.plan({}, q, flat_usage());
  CHECK_EQ(p.start.size(), std::size_t(1));
  CHECK_EQ(p.start[0].job.user, std::string("normal"));
}

TEST(sched, estimate_start_is_now_for_a_job_that_can_run) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(4), 4);
  const TimePoint now = clock.now();
  std::vector<Job> q = {queued("a", 1, std::chrono::hours(1), now)};
  CHECK(s.estimate_start(q[0], {}, q, flat_usage()) == now);
}

TEST(sched, estimate_start_matches_the_reservation_for_the_head_job) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(4), 4);
  const TimePoint now = clock.now();
  std::vector<Job> run = {
      running("a", {0}, std::chrono::minutes(20), now),
      running("b", {1}, std::chrono::minutes(40), now),
      running("c", {2}, std::chrono::minutes(50), now),
  };
  std::vector<Job> q = {queued("priya", 4, std::chrono::minutes(30), now)};
  const Plan p = s.plan(run, q, flat_usage());
  REQUIRE(p.reservation.has_value());
  CHECK(s.estimate_start(q[0], run, q, flat_usage()) == p.reservation->at);
}

TEST(sched, a_job_behind_the_reservation_is_estimated_later_than_it) {
  FakeClock clock;
  Scheduler s(&clock, mock_topo(4), 4);
  const TimePoint now = clock.now();
  std::vector<Job> run = {
      running("a", {0, 1, 2, 3}, std::chrono::minutes(30), now),
  };
  Job first = queued("p", 4, std::chrono::minutes(60), now);
  Job second = queued("q", 4, std::chrono::minutes(60), now + std::chrono::seconds(1));
  std::vector<Job> q = {first, second};

  const TimePoint e1 = s.estimate_start(first, run, q, flat_usage());
  const TimePoint e2 = s.estimate_start(second, run, q, flat_usage());
  CHECK(e1 == now + std::chrono::minutes(30));
  CHECK(e2 >= e1);
}
