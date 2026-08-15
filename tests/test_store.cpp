#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "harness.hpp"
#include "muster/store.hpp"
#include "muster/util.hpp"

using namespace muster;

namespace {

// A scratch directory that cleans itself up.
struct TempDir {
  std::string path;
  TempDir() {
    char tmpl[] = "/tmp/muster-store-XXXXXX";
    path = mkdtemp(tmpl);
  }
  ~TempDir() {
    // Best effort: the tests only ever create a handful of known files.
    for (const char* f : {"state.log", "state.snap", "state.snap.tmp"}) {
      ::unlink((path + "/" + f).c_str());
    }
    ::rmdir(path.c_str());
  }
};

Job make_job(const std::string& user, int gpus) {
  Job j;
  j.user = user;
  j.gpus = gpus;
  j.cmd = {"python", "train.py"};
  j.limit = std::chrono::hours(1);
  return j;
}

}  // namespace

TEST(store, assigns_ids_and_reads_back) {
  TempDir dir;
  FakeClock clock;
  auto s = Store::open(dir.path, &clock);
  REQUIRE(s != nullptr);

  Job a = make_job("priya", 2);
  Job b = make_job("amit", 1);
  REQUIRE(s->create_job(a));
  REQUIRE(s->create_job(b));
  CHECK_EQ(a.id, 1);
  CHECK_EQ(b.id, 2);

  auto got = s->job(1);
  REQUIRE(got.has_value());
  CHECK_EQ(got->user, std::string("priya"));
  CHECK_EQ(got->gpus, 2);
  CHECK_EQ(s->jobs().size(), std::size_t(2));
}

TEST(store, survives_reopen) {
  TempDir dir;
  FakeClock clock;
  {
    auto s = Store::open(dir.path, &clock);
    REQUIRE(s != nullptr);
    Job j = make_job("priya", 4);
    REQUIRE(s->create_job(j));
    j.state = JobState::Running;
    j.assigned = {0, 1, 2, 3};
    REQUIRE(s->put_job(j));
  }
  auto s2 = Store::open(dir.path, &clock);
  REQUIRE(s2 != nullptr);
  auto j = s2->job(1);
  REQUIRE(j.has_value());
  CHECK(j->state == JobState::Running);
  CHECK_EQ(j->assigned.size(), std::size_t(4));
  // Ids must not be reused after a restart.
  CHECK_EQ(s2->next_id(), 2);
}

TEST(store, discards_a_torn_final_record) {
  TempDir dir;
  FakeClock clock;
  {
    auto s = Store::open(dir.path, &clock);
    REQUIRE(s != nullptr);
    Job a = make_job("priya", 1);
    REQUIRE(s->create_job(a));
  }
  // Simulate a crash midway through an append: a partial line with no newline.
  {
    std::ofstream f(dir.path + "/state.log", std::ios::app);
    f << R"({"op":"put","job":{"id":2,"user":"amit)";
  }

  auto s2 = Store::open(dir.path, &clock);
  REQUIRE(s2 != nullptr);
  // The intact record survived; the torn one is gone.
  CHECK_EQ(s2->jobs().size(), std::size_t(1));
  CHECK(s2->job(2) == std::nullopt);

  // And the log must still be appendable, at a clean record boundary.
  Job c = make_job("sana", 1);
  REQUIRE(s2->create_job(c));
  CHECK_EQ(c.id, 2);

  auto s3 = Store::open(dir.path, &clock);
  REQUIRE(s3 != nullptr);
  CHECK_EQ(s3->jobs().size(), std::size_t(2));
  const auto reloaded = s3->job(2);
  REQUIRE(reloaded.has_value());
  CHECK_EQ(reloaded->user, std::string("sana"));
}

TEST(store, compaction_preserves_state_and_truncates_the_log) {
  TempDir dir;
  FakeClock clock;
  auto s = Store::open(dir.path, &clock);
  REQUIRE(s != nullptr);
  for (int i = 0; i < 20; ++i) {
    Job j = make_job("priya", 1);
    REQUIRE(s->create_job(j));
  }
  REQUIRE(s->add_usage("priya", 600));
  REQUIRE(s->compact());

  struct stat_helper {
    static long size(const std::string& p) {
      std::ifstream f(p, std::ios::binary | std::ios::ate);
      return f ? static_cast<long>(f.tellg()) : -1;
    }
  };
  CHECK_EQ(stat_helper::size(dir.path + "/state.log"), 0L);
  CHECK(stat_helper::size(dir.path + "/state.snap") > 0);

  auto s2 = Store::open(dir.path, &clock);
  REQUIRE(s2 != nullptr);
  CHECK_EQ(s2->jobs().size(), std::size_t(20));
  CHECK_EQ(s2->next_id(), 21);
  CHECK(s2->usage_for("priya") > 599.0);
}

TEST(store, usage_decays_with_the_half_life) {
  TempDir dir;
  FakeClock clock;
  auto s = Store::open(dir.path, &clock);
  REQUIRE(s != nullptr);
  s->set_half_life(std::chrono::hours(24));

  REQUIRE(s->add_usage("priya", 3600));  // one GPU-hour
  CHECK(s->usage_for("priya") > 3599.0);

  clock.advance(std::chrono::hours(24));
  const double after_one = s->usage_for("priya");
  CHECK(after_one > 1790.0 && after_one < 1810.0);  // half

  clock.advance(std::chrono::hours(24));
  const double after_two = s->usage_for("priya");
  CHECK(after_two > 890.0 && after_two < 910.0);  // a quarter

  // A user who never ran anything owes nothing.
  CHECK_EQ(s->usage_for("nobody"), 0.0);
}

TEST(store, adding_usage_decays_the_existing_balance_first) {
  TempDir dir;
  FakeClock clock;
  auto s = Store::open(dir.path, &clock);
  REQUIRE(s != nullptr);
  s->set_half_life(std::chrono::hours(1));

  REQUIRE(s->add_usage("priya", 1000));
  clock.advance(std::chrono::hours(1));
  REQUIRE(s->add_usage("priya", 1000));
  // 1000 decayed to 500, plus the new 1000.
  const double v = s->usage_for("priya");
  CHECK(v > 1490.0 && v < 1510.0);
}

TEST(store, prune_drops_only_old_terminal_jobs) {
  TempDir dir;
  FakeClock clock;
  auto s = Store::open(dir.path, &clock);
  REQUIRE(s != nullptr);

  Job old_done = make_job("priya", 1);
  REQUIRE(s->create_job(old_done));
  old_done.state = JobState::Done;
  old_done.finished = clock.now();
  REQUIRE(s->put_job(old_done));

  Job running = make_job("amit", 1);
  REQUIRE(s->create_job(running));
  running.state = JobState::Running;
  REQUIRE(s->put_job(running));

  clock.advance(std::chrono::hours(100));

  Job fresh_done = make_job("sana", 1);
  REQUIRE(s->create_job(fresh_done));
  fresh_done.state = JobState::Done;
  fresh_done.finished = clock.now();
  REQUIRE(s->put_job(fresh_done));

  CHECK_EQ(s->prune(std::chrono::hours(72)), 1);
  CHECK(s->job(1) == std::nullopt);   // old and finished
  CHECK(s->job(2).has_value());       // still running, never pruned
  CHECK(s->job(3).has_value());       // finished, but recent
}

TEST(store, active_excludes_finished_jobs) {
  TempDir dir;
  FakeClock clock;
  auto s = Store::open(dir.path, &clock);
  REQUIRE(s != nullptr);

  Job q = make_job("a", 1);
  REQUIRE(s->create_job(q));
  Job r = make_job("b", 1);
  REQUIRE(s->create_job(r));
  r.state = JobState::Running;
  REQUIRE(s->put_job(r));
  Job d = make_job("c", 1);
  REQUIRE(s->create_job(d));
  d.state = JobState::Reclaimed;
  REQUIRE(s->put_job(d));

  CHECK_EQ(s->active().size(), std::size_t(2));
}
