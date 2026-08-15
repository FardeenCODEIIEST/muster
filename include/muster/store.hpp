// Crash-safe state for the daemon.
//
// There is no SQLite here on purpose: the whole pitch against Slurm is that
// this is one binary with nothing behind it. Durability is a write-ahead log
// of JSON records plus periodic snapshots. Every mutation is appended and
// fsynced before it is acknowledged, and recovery replays the log over the
// last snapshot, discarding the torn final record a crash leaves behind.
#pragma once

#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "muster/core.hpp"

namespace muster {

// How fast fair-share usage decays. A user who monopolised the cluster
// yesterday yields today; by tomorrow yesterday barely counts.
inline constexpr Duration kDefaultHalfLife = std::chrono::hours(24);

// One user's decayed fair-share consumption, in GPU-seconds.
struct Usage {
  std::string user;
  double value = 0;
  TimePoint updated{};
};

class Store {
 public:
  // Opens (or creates) a store rooted at dir, replaying any existing state.
  // Returns nullptr if the directory or log cannot be opened.
  static std::unique_ptr<Store> open(const std::string& dir, const ClockSource* clock);
  ~Store();

  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;

  // Assigns an id and persists the job. Returns false if the append failed,
  // in which case the caller must not report success to the user.
  bool create_job(Job& j);
  bool put_job(const Job& j);

  std::optional<Job> job(int64_t id) const;
  std::vector<Job> jobs() const;          // every job, ordered by id
  std::vector<Job> active() const;        // queued or running only

  // Charges a user for GPU-seconds consumed, decaying their accumulated usage
  // to the present first.
  bool add_usage(const std::string& user, double gpu_seconds);
  double usage_for(const std::string& user) const;
  std::vector<Usage> all_usage() const;

  void set_half_life(Duration d) { half_life_ = d; }

  // Writes a snapshot and truncates the log.
  bool compact();
  // Drops terminal jobs that finished longer ago than keep.
  int prune(Duration keep);

  int64_t next_id() const { return next_id_; }

 private:
  Store() = default;

  bool append(const json::Value& rec);
  void apply(const json::Value& rec);
  bool load_snapshot();
  bool replay_log();
  bool compact_locked();

  std::string dir_;
  std::string log_path_;
  std::string snap_path_;
  std::FILE* log_ = nullptr;
  int written_ = 0;
  int64_t next_id_ = 1;
  std::map<int64_t, Job> jobs_;
  std::map<std::string, Usage> usage_;
  const ClockSource* clock_ = nullptr;
  Duration half_life_ = kDefaultHalfLife;
};

// Exponential decay of a usage value between two instants. Exposed for tests.
double decay_usage(double value, TimePoint from, TimePoint to, Duration half_life);

}  // namespace muster
