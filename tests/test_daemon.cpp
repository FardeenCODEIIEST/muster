#include <signal.h>
#include <unistd.h>

#include <cstdlib>
#include <string>

#include "harness.hpp"
#include "muster/daemon.hpp"
#include "muster/util.hpp"

using namespace muster;
using namespace muster::daemon;

namespace {

struct TempDir {
  std::string path;
  TempDir() {
    char tmpl[] = "/tmp/muster-daemon-XXXXXX";
    path = mkdtemp(tmpl);
  }
  ~TempDir() {
    for (const char* f : {"state.log", "state.snap", "state.snap.tmp", "gqd.sock"}) {
      ::unlink((path + "/" + f).c_str());
    }
    ::rmdir(path.c_str());
  }
};

Options test_options(const std::string& dir, int gpus) {
  Options o;
  o.state_dir = dir;
  o.gpu_backend = "mock";
  o.mock_gpus = gpus;
  o.http_port = 0;  // no dashboard in tests; ports are shared state
  o.default_limit = std::chrono::hours(1);
  o.simulate_util = false;  // tests drive utilization themselves
  return o;
}

json::Value submit(Daemon& d, const std::string& user, int gpus,
                   std::vector<std::string> cmd = {"/bin/sleep", "30"}) {
  json::Value req = json::Value::object();
  req.set("op", json::Value("submit"));
  req.set("user", json::Value(user));
  req.set("gpus", json::Value(gpus));
  json::Value arr = json::Value::array();
  for (const auto& c : cmd) arr.push(json::Value(c));
  req.set("cmd", arr);
  return d.handle_request(req, -1);
}

// Waits for a predicate over daemon state, ticking as it goes. Jobs are real
// processes, so a few passes are needed for exec and exit to land.
template <typename Pred>
bool settle(Daemon& d, Pred pred, int max_ticks = 200) {
  for (int i = 0; i < max_ticks; ++i) {
    d.tick();
    if (pred()) return true;
    usleep(10000);
  }
  return false;
}

int count_state(Daemon& d, JobState want) {
  int n = 0;
  for (const auto& j : d.store().jobs()) {
    if (j.state == want) ++n;
  }
  return n;
}

}  // namespace

TEST(daemon, starts_with_a_mock_backend_and_reports_devices) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 8), &clock);
  REQUIRE(d != nullptr);
  CHECK_EQ(d->devices().size(), std::size_t(8));

  const auto st = d->state_json();
  CHECK_EQ(st["ngpu"].as_int(), 8);
  CHECK_EQ(st["devices"].size(), std::size_t(8));
  CHECK_EQ(st["running"].size(), std::size_t(0));
}

TEST(daemon, submitting_queues_a_job_and_ticking_starts_it) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 4), &clock);
  REQUIRE(d != nullptr);

  const auto reply = submit(*d, "priya", 1);
  CHECK_EQ(reply["t"].as_string(), std::string("ok"));
  const int64_t id = reply["job"].as_int();
  CHECK(id > 0);

  auto j = d->store().job(id);
  REQUIRE(j.has_value());
  CHECK(j->state == JobState::Queued);

  REQUIRE(settle(*d, [&] { return d->store().job(id)->state == JobState::Running; }));
  j = d->store().job(id);
  CHECK_EQ(j->assigned.size(), std::size_t(1));
  CHECK(j->pid > 0);
  CHECK(j->pid_start > 0);
}

TEST(daemon, rejects_a_job_bigger_than_the_node) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d != nullptr);

  const auto reply = submit(*d, "priya", 8);
  CHECK_EQ(reply["t"].as_string(), std::string("err"));
  CHECK_EQ(count_state(*d, JobState::Queued), 0);
}

TEST(daemon, a_finished_job_reaches_done_and_frees_its_gpus) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d != nullptr);

  const int64_t id = submit(*d, "priya", 1, {"/bin/true"})["job"].as_int();
  REQUIRE(settle(*d, [&] { return is_terminal(d->store().job(id)->state); }));

  const auto j = d->store().job(id);
  CHECK(j->state == JobState::Done);
  CHECK_EQ(j->exit_code, 0);
  CHECK_EQ(d->state_json()["running"].size(), std::size_t(0));
}

TEST(daemon, a_failing_job_is_recorded_as_failed_with_its_exit_code) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d != nullptr);

  const int64_t id = submit(*d, "priya", 1, {"/bin/sh", "-c", "exit 42"})["job"].as_int();
  REQUIRE(settle(*d, [&] { return is_terminal(d->store().job(id)->state); }));

  const auto j = d->store().job(id);
  CHECK(j->state == JobState::Failed);
  CHECK_EQ(j->exit_code, 42);
}

TEST(daemon, a_job_that_cannot_exec_fails_loudly_rather_than_silently) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d != nullptr);

  const int64_t id = submit(*d, "priya", 1, {"/nope/not-a-real-binary"})["job"].as_int();
  REQUIRE(settle(*d, [&] { return is_terminal(d->store().job(id)->state); }));

  const auto j = d->store().job(id);
  CHECK(j->state == JobState::Failed);
  CHECK(!j->reason.empty());
}

TEST(daemon, gang_scheduling_and_backfill_are_visible_end_to_end) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 4), &clock);
  REQUIRE(d != nullptr);

  // Fill three of four cards with long jobs.
  for (int i = 0; i < 3; ++i) submit(*d, "hog", 1);
  REQUIRE(settle(*d, [&] { return count_state(*d, JobState::Running) == 3; }));

  // A four-GPU job cannot run, and must hold a reservation.
  const int64_t big = submit(*d, "priya", 4)["job"].as_int();
  d->tick();
  const auto st = d->state_json();
  REQUIRE(!st["reservation"].is_null());
  CHECK_EQ(st["reservation"]["job_id"].as_int(), big);
  CHECK(d->store().job(big)->state == JobState::Queued);
  CHECK_EQ(st["queued"].size(), std::size_t(1));
}

TEST(daemon, killing_a_queued_job_cancels_it_without_running_anything) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 1), &clock);
  REQUIRE(d != nullptr);

  submit(*d, "first", 1);
  REQUIRE(settle(*d, [&] { return count_state(*d, JobState::Running) == 1; }));
  const int64_t waiting = submit(*d, "second", 1)["job"].as_int();
  d->tick();
  REQUIRE(d->store().job(waiting)->state == JobState::Queued);

  json::Value req = json::Value::object();
  req.set("op", json::Value("kill"));
  req.set("id", json::Value(waiting));
  req.set("user", json::Value("second"));
  const auto reply = d->handle_request(req, -1);
  CHECK_EQ(reply["t"].as_string(), std::string("ok"));

  const auto j = d->store().job(waiting);
  CHECK(j->state == JobState::Killed);
  CHECK_EQ(j->pid, 0);  // it never ran
}

TEST(daemon, killing_a_running_job_terminates_it) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d != nullptr);

  const int64_t id = submit(*d, "priya", 1)["job"].as_int();
  REQUIRE(settle(*d, [&] { return d->store().job(id)->state == JobState::Running; }));
  const int pid = d->store().job(id)->pid;

  json::Value req = json::Value::object();
  req.set("op", json::Value("kill"));
  req.set("id", json::Value(id));
  d->handle_request(req, -1);

  REQUIRE(settle(*d, [&] { return is_terminal(d->store().job(id)->state); }));
  CHECK(d->store().job(id)->state == JobState::Killed);
  CHECK(!runner::pid_alive(pid, d->store().job(id)->pid_start));
}

TEST(daemon, keep_marks_a_job_protected) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d != nullptr);

  const int64_t id = submit(*d, "priya", 1)["job"].as_int();
  REQUIRE(settle(*d, [&] { return d->store().job(id)->state == JobState::Running; }));

  json::Value req = json::Value::object();
  req.set("op", json::Value("keep"));
  req.set("id", json::Value(id));
  const auto reply = d->handle_request(req, -1);
  CHECK_EQ(reply["t"].as_string(), std::string("ok"));
  CHECK(d->store().job(id)->keep_until > clock.now());
}

TEST(daemon, fair_share_reorders_the_queue_after_usage_accrues) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 1), &clock);
  REQUIRE(d != nullptr);

  // Charge one user several GPU-hours of history.
  d->store().add_usage("hog", 8 * 3600.0);

  submit(*d, "blocker", 1);
  REQUIRE(settle(*d, [&] { return count_state(*d, JobState::Running) == 1; }));

  const int64_t hog_job = submit(*d, "hog", 1)["job"].as_int();
  const int64_t fresh_job = submit(*d, "newcomer", 1)["job"].as_int();
  d->tick();

  const auto st = d->state_json();
  REQUIRE(st["queued"].size() == 2);
  // The newcomer is ahead despite submitting second.
  CHECK_EQ(st["queued"].at(0)["id"].as_int(), fresh_job);
  CHECK_EQ(st["queued"].at(1)["id"].as_int(), hog_job);
}

TEST(daemon, usage_is_charged_when_a_job_finishes) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d != nullptr);

  const int64_t id = submit(*d, "priya", 2, {"/bin/true"})["job"].as_int();
  REQUIRE(settle(*d, [&] { return d->store().job(id)->state == JobState::Running; }));

  // Advance the fake clock so the job accrues measurable runtime.
  clock.advance(std::chrono::minutes(10));
  REQUIRE(settle(*d, [&] { return is_terminal(d->store().job(id)->state); }));

  // Ten minutes on two cards is 1200 GPU-seconds.
  const double usage = d->store().usage_for("priya");
  CHECK(usage > 1100.0 && usage < 1300.0);
}

TEST(daemon, wall_clock_limits_are_enforced) {
  TempDir dir;
  FakeClock clock;
  Options o = test_options(dir.path, 2);
  o.default_limit = std::chrono::minutes(5);
  auto d = Daemon::create(std::move(o), &clock);
  REQUIRE(d != nullptr);

  const int64_t id = submit(*d, "priya", 1)["job"].as_int();
  REQUIRE(settle(*d, [&] { return d->store().job(id)->state == JobState::Running; }));

  clock.advance(std::chrono::minutes(6));
  REQUIRE(settle(*d, [&] { return is_terminal(d->store().job(id)->state); }));

  const auto j = d->store().job(id);
  CHECK(j->state == JobState::Killed);
  CHECK(j->reason.find("limit") != std::string::npos);
}

TEST(daemon, restart_readopts_a_job_whose_process_survived) {
  TempDir dir;
  FakeClock clock;
  int pid = 0;
  int64_t id = 0;
  {
    auto d = Daemon::create(test_options(dir.path, 2), &clock);
    REQUIRE(d != nullptr);
    id = submit(*d, "priya", 1)["job"].as_int();
    REQUIRE(settle(*d, [&] { return d->store().job(id)->state == JobState::Running; }));
    pid = d->store().job(id)->pid;
  }  // daemon gone; the child is reparented to init and keeps running

  CHECK(runner::pid_alive(pid, runner::read_pid_start(pid)));

  auto d2 = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d2 != nullptr);
  const auto j = d2->store().job(id);
  REQUIRE(j.has_value());
  CHECK(j->state == JobState::Running);  // re-adopted, not killed
  CHECK_EQ(j->pid, pid);

  // The dashboard flags it, because its output stream did not survive.
  const auto st = d2->state_json();
  REQUIRE(st["running"].size() == 1);
  CHECK(st["running"].at(0)["adopted"].as_bool());

  runner::kill_process_group(pid, SIGKILL);
}

TEST(daemon, kill_gives_the_job_a_chance_to_shut_down_cleanly) {
  // `gq kill` used to send SIGTERM and then SIGKILL the cgroup on the very
  // next line, so the grace period existed only in the comments and no job
  // ever ran its handler. Two things had to be true for this to work: the
  // child must not inherit the daemon's blocked signal mask (signalfd blocks
  // SIGTERM, and the mask survives exec), and the SIGKILL must be deferred.
  //
  // A job that traps SIGTERM and exits 3 proves both: exit code 3 can only
  // come from the handler running to completion.
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d != nullptr);

  // Running means exec succeeded, which is strictly earlier than bash having
  // parsed and installed the trap. Killing inside that window kills a shell
  // with no handler yet and proves nothing, so the job touches a file once the
  // trap is armed and the test waits for it.
  const std::string armed = dir.path + "/armed";
  const std::string cleaned = dir.path + "/cleaned";
  const int64_t id =
      submit(*d, "priya", 1,
             {"/bin/bash", "-c", "trap 'touch " + cleaned + "; exit 3' TERM; touch " + armed +
                                     "; while :; do sleep 0.1; done"})["job"].as_int();
  REQUIRE(settle(*d, [&] { return d->store().job(id)->state == JobState::Running; }));
  REQUIRE(settle(*d, [&] { return path_exists(armed); }));

  json::Value req = json::Value::object();
  req.set("op", json::Value("kill"));
  req.set("id", json::Value(id));
  req.set("user", json::Value("priya"));
  d->handle_request(req, -1);

  // The handler running at all is the claim: it can only do so if SIGTERM was
  // deliverable and the SIGKILL did not arrive in the same breath.
  CHECK(settle(*d, [&] { return path_exists(cleaned); }));
  ::unlink(armed.c_str());
  ::unlink(cleaned.c_str());
}

TEST(daemon, a_job_finishing_normally_is_never_flagged_as_adopted) {
  // The flag used to be inferred from "has no PTY", but a job loses its PTY
  // twice: on a daemon restart, and — ordinarily — the moment its output ends.
  // So every job briefly claimed to have survived a restart as it exited,
  // which is alarming in `gq status` and simply untrue.
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d != nullptr);

  const int64_t id = submit(*d, "priya", 1, {"/bin/true"})["job"].as_int();
  REQUIRE(settle(*d, [&] { return d->store().job(id)->state == JobState::Running; }));

  // Tick through the window where output has drained but the child has not
  // been reaped, and assert the flag never lights up.
  for (int i = 0; i < 200 && !is_terminal(d->store().job(id)->state); ++i) {
    const auto st = d->state_json();
    if (const auto* running = st["running"].as_array()) {
      for (const auto& rj : *running) {
        if (rj["id"].as_int() == id) CHECK(!rj["adopted"].as_bool());
      }
    }
    d->tick();
  }
  REQUIRE(is_terminal(d->store().job(id)->state));
}

TEST(daemon, restart_marks_a_job_failed_when_its_process_is_gone) {
  TempDir dir;
  FakeClock clock;
  int64_t id = 0;
  {
    auto d = Daemon::create(test_options(dir.path, 2), &clock);
    REQUIRE(d != nullptr);
    id = submit(*d, "priya", 1, {"/bin/sleep", "30"})["job"].as_int();
    REQUIRE(settle(*d, [&] { return d->store().job(id)->state == JobState::Running; }));

    // Kill the process behind the daemon's back and forge a stale pid_start,
    // which is what a recycled pid would look like after a reboot.
    Job j = *d->store().job(id);
    runner::kill_process_group(j.pid, SIGKILL);
    j.pid_start = 1;  // certainly not the real start time
    d->store().put_job(j);
  }

  auto d2 = Daemon::create(test_options(dir.path, 2), &clock);
  REQUIRE(d2 != nullptr);
  const auto j = d2->store().job(id);
  REQUIRE(j.has_value());
  CHECK(j->state == JobState::Failed);
  CHECK(j->reason.find("disappeared") != std::string::npos);
}

TEST(daemon, refuses_to_start_when_another_daemon_holds_the_socket) {
  TempDir dir;
  FakeClock clock;
  auto first = Daemon::create(test_options(dir.path, 1), &clock);
  REQUIRE(first != nullptr);
  auto second = Daemon::create(test_options(dir.path, 1), &clock);
  CHECK(second == nullptr);
}

TEST(daemon, unknown_operations_are_rejected) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 1), &clock);
  REQUIRE(d != nullptr);

  json::Value req = json::Value::object();
  req.set("op", json::Value("drop-tables"));
  const auto reply = d->handle_request(req, -1);
  CHECK_EQ(reply["t"].as_string(), std::string("err"));
}

TEST(daemon, state_json_carries_everything_the_dashboard_renders) {
  TempDir dir;
  FakeClock clock;
  auto d = Daemon::create(test_options(dir.path, 4), &clock);
  REQUIRE(d != nullptr);
  submit(*d, "priya", 2);
  REQUIRE(settle(*d, [&] { return count_state(*d, JobState::Running) == 1; }));
  submit(*d, "amit", 4);  // cannot fit; will queue and reserve
  d->tick();

  const auto st = d->state_json();
  for (const char* key : {"now", "backend", "ngpu", "devices", "running", "queued", "recent",
                          "usage", "reclaim"}) {
    CHECK(st.contains(key));
  }
  CHECK_EQ(st["reclaim"]["threshold_pct"].as_int(), 5);
  // Devices carry their owner so the dashboard can colour them.
  bool found_owner = false;
  for (std::size_t i = 0; i < st["devices"].size(); ++i) {
    if (!st["devices"].at(i)["job"].is_null()) {
      found_owner = true;
      CHECK_EQ(st["devices"].at(i)["job"]["user"].as_string(), std::string("priya"));
    }
  }
  CHECK(found_owner);
}
