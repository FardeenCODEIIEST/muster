#include "muster/store.hpp"

#include <unistd.h>

#include <cmath>
#include <cstring>

#include "muster/util.hpp"

namespace muster {
namespace {

// How many log records accumulate before a snapshot is taken.
constexpr int kCompactThreshold = 2000;

}  // namespace

double decay_usage(double value, TimePoint from, TimePoint to, Duration half_life) {
  if (from.time_since_epoch().count() == 0) return value;
  if (to <= from) return value;
  if (half_life.count() <= 0) return value;
  const double elapsed = static_cast<double>(
      std::chrono::duration_cast<Duration>(to - from).count());
  return value * std::pow(0.5, elapsed / static_cast<double>(half_life.count()));
}

std::unique_ptr<Store> Store::open(const std::string& dir, const ClockSource* clock) {
  static const RealClock kFallback;
  auto s = std::unique_ptr<Store>(new Store());
  s->dir_ = dir;
  s->log_path_ = dir + "/state.log";
  s->snap_path_ = dir + "/state.snap";
  s->clock_ = clock ? clock : &kFallback;

  if (!make_dirs(dir)) {
    log_error("store: cannot create state dir " + dir);
    return nullptr;
  }
  s->load_snapshot();
  s->replay_log();

  s->log_ = std::fopen(s->log_path_.c_str(), "ae");  // append, close-on-exec
  if (!s->log_) {
    log_error("store: cannot open " + s->log_path_ + ": " + std::strerror(errno));
    return nullptr;
  }
  return s;
}

Store::~Store() {
  if (log_) {
    std::fflush(log_);
    std::fclose(log_);
    log_ = nullptr;
  }
}

bool Store::load_snapshot() {
  auto text = read_file(snap_path_);
  if (!text) return false;
  auto v = json::parse(*text);
  if (!v) {
    // A corrupt snapshot is survivable: the log alone can rebuild state, so
    // ignore it rather than refusing to start.
    log_warn("store: snapshot unreadable, rebuilding from log");
    return false;
  }
  if (auto id = (*v)["next_id"].as_int(); id > next_id_) next_id_ = id;
  if (const auto* arr = (*v)["jobs"].as_array()) {
    for (const auto& jv : *arr) {
      Job j = Job::from_json(jv);
      jobs_[j.id] = j;
    }
  }
  if (const auto* arr = (*v)["usage"].as_array()) {
    for (const auto& uv : *arr) {
      Usage u;
      u.user = uv["user"].as_string();
      u.value = uv["value"].as_double();
      u.updated = from_millis(uv["updated"].as_int());
      if (!u.user.empty()) usage_[u.user] = u;
    }
  }
  return true;
}

// Applies every intact record. The first record that fails to parse is treated
// as the end of the log — that is the torn write from a crash — and the file
// is truncated there so the next append starts on a record boundary.
bool Store::replay_log() {
  std::FILE* f = std::fopen(log_path_.c_str(), "re");
  if (!f) return false;

  long good = 0;
  std::string line;
  int c;
  bool torn = false;
  while ((c = std::fgetc(f)) != EOF) {
    if (c != '\n') {
      line.push_back(static_cast<char>(c));
      continue;
    }
    auto v = json::parse(line);
    if (!v) {
      torn = true;
      break;
    }
    apply(*v);
    good += static_cast<long>(line.size()) + 1;
    ++written_;
    line.clear();
  }
  // Bytes after the last newline are an interrupted write.
  if (!line.empty()) torn = true;
  std::fclose(f);

  if (torn) {
    log_warn("store: discarding torn tail of " + log_path_);
    if (truncate(log_path_.c_str(), good) != 0) {
      log_error("store: truncate failed: " + std::string(std::strerror(errno)));
    }
  }
  return true;
}

void Store::apply(const json::Value& rec) {
  const std::string op = rec["op"].as_string();
  if (op == "put") {
    Job j = Job::from_json(rec["job"]);
    jobs_[j.id] = j;
    if (j.id >= next_id_) next_id_ = j.id + 1;
  } else if (op == "usage") {
    Usage u;
    u.user = rec["user"].as_string();
    u.value = rec["usage"].as_double();
    u.updated = from_millis(rec["at"].as_int());
    if (!u.user.empty()) usage_[u.user] = u;
  }
  if (auto id = rec["next_id"].as_int(); id > next_id_) next_id_ = id;
}

bool Store::append(const json::Value& rec) {
  if (!log_) return false;
  std::string line = rec.dump();
  line.push_back('\n');
  if (std::fwrite(line.data(), 1, line.size(), log_) != line.size()) {
    log_error("store: append failed: " + std::string(std::strerror(errno)));
    return false;
  }
  if (std::fflush(log_) != 0) return false;
  // fsync before acknowledging. This is the durability boundary: a job the
  // caller has been told exists must survive power loss.
  if (fsync(fileno(log_)) != 0) {
    log_error("store: fsync failed: " + std::string(std::strerror(errno)));
    return false;
  }
  if (++written_ >= kCompactThreshold) compact_locked();
  return true;
}

bool Store::create_job(Job& j) {
  j.id = next_id_++;
  jobs_[j.id] = j;
  json::Value rec = json::Value::object();
  rec.set("op", json::Value("put"));
  rec.set("job", j.to_json());
  rec.set("next_id", json::Value(next_id_));
  return append(rec);
}

bool Store::put_job(const Job& j) {
  jobs_[j.id] = j;
  json::Value rec = json::Value::object();
  rec.set("op", json::Value("put"));
  rec.set("job", j.to_json());
  return append(rec);
}

std::optional<Job> Store::job(int64_t id) const {
  auto it = jobs_.find(id);
  if (it == jobs_.end()) return std::nullopt;
  return it->second;
}

std::vector<Job> Store::jobs() const {
  std::vector<Job> out;
  out.reserve(jobs_.size());
  for (const auto& [id, j] : jobs_) out.push_back(j);  // std::map keeps id order
  return out;
}

std::vector<Job> Store::active() const {
  std::vector<Job> out;
  for (const auto& [id, j] : jobs_) {
    if (!is_terminal(j.state)) out.push_back(j);
  }
  return out;
}

bool Store::add_usage(const std::string& user, double gpu_seconds) {
  const TimePoint now = clock_->now();
  auto& u = usage_[user];
  if (u.user.empty()) {
    u.user = user;
    u.updated = now;
  }
  u.value = decay_usage(u.value, u.updated, now, half_life_) + gpu_seconds;
  u.updated = now;

  json::Value rec = json::Value::object();
  rec.set("op", json::Value("usage"));
  rec.set("user", json::Value(user));
  rec.set("usage", json::Value(u.value));
  rec.set("at", json::Value(to_millis(now)));
  return append(rec);
}

double Store::usage_for(const std::string& user) const {
  auto it = usage_.find(user);
  if (it == usage_.end()) return 0;
  return decay_usage(it->second.value, it->second.updated, clock_->now(), half_life_);
}

std::vector<Usage> Store::all_usage() const {
  const TimePoint now = clock_->now();
  std::vector<Usage> out;
  out.reserve(usage_.size());
  for (const auto& [name, u] : usage_) {
    out.push_back(Usage{u.user, decay_usage(u.value, u.updated, now, half_life_), u.updated});
  }
  return out;
}

bool Store::compact() { return compact_locked(); }

// Snapshots to a temp file, fsyncs, renames over the old snapshot, and only
// then truncates the log. Crashing at any point leaves either the old snapshot
// plus the full log, or the new snapshot plus a log that is a superset of it.
// Both replay to the same state.
bool Store::compact_locked() {
  json::Value snap = json::Value::object();
  snap.set("next_id", json::Value(next_id_));

  json::Value jarr = json::Value::array();
  for (const auto& [id, j] : jobs_) jarr.push(j.to_json());
  snap.set("jobs", jarr);

  json::Value uarr = json::Value::array();
  for (const auto& [name, u] : usage_) {
    json::Value uv = json::Value::object();
    uv.set("user", json::Value(u.user));
    uv.set("value", json::Value(u.value));
    uv.set("updated", json::Value(to_millis(u.updated)));
    uarr.push(uv);
  }
  snap.set("usage", uarr);

  const std::string tmp = snap_path_ + ".tmp";
  std::FILE* f = std::fopen(tmp.c_str(), "we");
  if (!f) return false;
  const std::string text = snap.dump();
  bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
  ok = ok && std::fflush(f) == 0;
  ok = ok && fsync(fileno(f)) == 0;
  std::fclose(f);
  if (!ok) {
    ::unlink(tmp.c_str());
    return false;
  }
  if (std::rename(tmp.c_str(), snap_path_.c_str()) != 0) return false;

  if (log_) {
    std::fflush(log_);
    if (ftruncate(fileno(log_), 0) != 0) return false;
    std::rewind(log_);
    fsync(fileno(log_));
  }
  written_ = 0;
  return true;
}

int Store::prune(Duration keep) {
  const TimePoint cutoff = clock_->now() - keep;
  int removed = 0;
  for (auto it = jobs_.begin(); it != jobs_.end();) {
    const Job& j = it->second;
    const bool finished = j.finished.time_since_epoch().count() != 0;
    if (is_terminal(j.state) && finished && j.finished < cutoff) {
      it = jobs_.erase(it);
      ++removed;
    } else {
      ++it;
    }
  }
  if (removed > 0) compact_locked();
  return removed;
}

}  // namespace muster
