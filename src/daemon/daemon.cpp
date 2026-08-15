#include "muster/daemon.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/epoll.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

#include "muster/util.hpp"

namespace muster::daemon {
namespace {

// How much recent output is kept per job so `gq attach` can replay context.
constexpr std::size_t kScrollbackBytes = 256 * 1024;

// How many finished jobs the dashboard shows.
constexpr std::size_t kRecentJobs = 12;

}  // namespace

std::unique_ptr<Daemon> Daemon::create(Options opts, const ClockSource* clock) {
  auto d = std::unique_ptr<Daemon>(new Daemon());
  if (!d->init(std::move(opts), clock)) return nullptr;
  return d;
}

Daemon::~Daemon() {
  if (rpc_listen_fd_ >= 0) {
    ::close(rpc_listen_fd_);
    ::unlink((opts_.state_dir + "/gqd.sock").c_str());
  }
  if (http_listen_fd_ >= 0) ::close(http_listen_fd_);
  for (auto& [id, lj] : live_) {
    if (lj.master_fd >= 0) ::close(lj.master_fd);
  }
  for (auto& [fd, c] : clients_) ::close(fd);
  for (auto& [fd, c] : http_) ::close(fd);
}

bool Daemon::init(Options opts, const ClockSource* clock) {
  static const RealClock kFallback;
  opts_ = std::move(opts);
  clock_ = clock ? clock : &kFallback;
  reclaim_ = ReclaimTracker(opts_.reclaim);

  if (opts_.state_dir.empty()) opts_.state_dir = state_dir();
  if (!make_dirs(opts_.state_dir)) {
    log_error("daemon: cannot create " + opts_.state_dir);
    return false;
  }

  store_ = Store::open(opts_.state_dir, clock_);
  if (!store_) return false;

  inv_ = gpu::open(opts_.gpu_backend, opts_.mock_gpus);
  if (!inv_) return false;

  poll_devices();
  sched_ = std::make_unique<sched::Scheduler>(clock_, inv_->topology(),
                                              static_cast<int>(devices_.size()));

  recover();

  if (!listen_rpc()) return false;
  if (opts_.http_port > 0 && !listen_http()) {
    log_warn("daemon: dashboard disabled (could not bind port)");
  }

  loop_.on_shutdown([] {});
  loop_.every(opts_.poll_interval, [this] { tick(); });
  return true;
}

int Daemon::run() {
  if (!loop_.valid()) return 1;
  log_info("muster daemon ready: " + std::to_string(devices_.size()) + " gpu(s) via " +
           inv_->name() + ", socket " + opts_.state_dir + "/gqd.sock");
  if (http_port_actual_ > 0) {
    log_info("dashboard: http://127.0.0.1:" + std::to_string(http_port_actual_));
  }
  // Say this out loud at startup. Whether job teardown is reliable is the first
  // thing you want to know on an unfamiliar machine, and discovering it from a
  // job that escaped its kill is the expensive way to find out.
  if (runner::Cgroup::available()) {
    log_info("containment: cgroup v2 under " + runner::Cgroup::root());
  } else {
    log_warn("containment: no delegated cgroup v2; falling back to process-group "
             "signalling (a job calling setsid() can escape teardown)");
  }
  loop_.run();

  // Leave running jobs alone on shutdown: they are in their own cgroups and
  // survive, and a restart re-adopts them. Killing a labmate's training run
  // because the daemon was upgraded would be the fastest way to lose every
  // user this thing has.
  log_info("daemon stopped; " + std::to_string(live_.size()) + " job(s) left running");
  return 0;
}

void Daemon::poll_devices() {
  std::vector<Device> devs;
  if (inv_->devices(&devs)) {
    devices_ = std::move(devs);
  }
  // On a failed poll the previous readings are kept: a wedged driver must not
  // make every running job look idle and get it reclaimed.
}

// Makes a mock backend report what jobs are actually doing, so an eight-GPU
// node can be demonstrated on a laptop with one card or none.
//
// "Doing something" is measured as CPU consumed since the last poll. That is
// not what a GPU does, obviously — but it means a compute loop looks busy and
// an abandoned `sleep` looks idle, which is precisely the distinction the
// reclamation ladder has to get right. Deriving it from the job's own idle
// phase instead would be circular: the job would be busy because it was not
// idle, and never idle because it was busy.
void Daemon::simulate_mock_util() {
  if (!opts_.simulate_util || !inv_->simulated()) return;

  std::vector<bool> busy(devices_.size(), false);
  for (const auto& j : running_jobs()) {
    const uint64_t ticks = j.pid > 0 ? runner::read_pid_cpu_ticks(j.pid) : 0;
    uint64_t& previous = last_cpu_ticks_[j.id];
    const bool working = ticks > previous;
    previous = ticks;
    if (!working) continue;
    for (int g : j.assigned) {
      if (g >= 0 && g < static_cast<int>(busy.size())) busy[static_cast<std::size_t>(g)] = true;
    }
  }
  for (std::size_t i = 0; i < devices_.size(); ++i) {
    const bool b = busy[i];
    inv_->set_util(static_cast<int>(i), b ? 92 : 0, b ? 41000 : 0);
  }
}

std::vector<Job> Daemon::running_jobs() const {
  std::vector<Job> out;
  for (const auto& j : store_->active()) {
    if (j.state == JobState::Running) out.push_back(j);
  }
  return out;
}

std::vector<Job> Daemon::queued_jobs() const {
  std::vector<Job> out;
  for (const auto& j : store_->active()) {
    if (j.state == JobState::Queued) out.push_back(j);
  }
  return out;
}

sched::UsageFn Daemon::usage_fn() const {
  return [this](const std::string& user) { return store_->usage_for(user); };
}

void Daemon::tick() {
  poll_devices();
  simulate_mock_util();
  if (opts_.simulate_util && inv_->simulated()) poll_devices();

  const TimePoint now = clock_->now();
  const std::vector<Job> running = running_jobs();
  reclaim_.observe(running, devices_, now);

  reap_children();
  enforce_kill_deadlines();
  enforce_limits();
  apply_reclaim();
  schedule_pass();
  push_sse();
}

void Daemon::begin_terminate(int64_t job_id) {
  auto it = live_.find(job_id);
  if (it == live_.end() || it->second.pid <= 0) return;
  if (it->second.terminating) return;  // already counting down

  // The process group, so a shell wrapper passes it on to the real work.
  runner::kill_process_group(it->second.pid, SIGTERM);
  it->second.terminating = true;
  it->second.kill_at = clock_->now() + opts_.kill_grace;
}

void Daemon::enforce_kill_deadlines() {
  const TimePoint now = clock_->now();
  for (auto& [id, lj] : live_) {
    if (!lj.terminating || now < lj.kill_at) continue;
    // The grace is spent. cgroup.kill takes the whole subtree at once; the
    // process-group fallback is racier but is all that is available without
    // cgroup v2.
    if (lj.cgroup) {
      lj.cgroup->kill_all();
    } else if (lj.pid > 0) {
      runner::kill_process_group(lj.pid, SIGKILL);
    }
    lj.terminating = false;  // escalated; reaping finishes the job off
  }
}

void Daemon::schedule_pass() {
  const auto running = running_jobs();
  const auto queued = queued_jobs();
  if (queued.empty()) {
    reservation_.reset();
    return;
  }
  const sched::Plan plan = sched_->plan(running, queued, usage_fn());
  reservation_ = plan.reservation;

  for (const auto& d : plan.start) {
    auto stored = store_->job(d.job.id);
    if (!stored || stored->state != JobState::Queued) continue;
    Job j = *stored;
    if (!start_job(j, d.assigned)) continue;
    if (d.backfill) {
      log_info("job " + std::to_string(j.id) + " backfilled ahead of reservation");
    }
  }
}

bool Daemon::start_job(Job& j, const std::vector<int>& gpus) {
  const TimePoint now = clock_->now();

  auto cg = runner::Cgroup::create(j.id);
  runner::LaunchSpec spec;
  spec.job_id = j.id;
  spec.argv = j.cmd;
  spec.dir = j.dir;
  spec.gpus = gpus;
  if (cg) spec.cgroup_path = cg->path();

  runner::Launched launched;
  std::string err;
  if (!runner::launch(spec, &launched, &err)) {
    j.state = JobState::Failed;
    j.reason = err;
    j.started = now;
    j.finished = now;
    j.exit_code = 127;
    store_->put_job(j);
    json::Value ev = json::Value::object();
    ev.set("t", json::Value("exit"));
    ev.set("job", json::Value(j.id));
    ev.set("code", json::Value(127));
    ev.set("reason", json::Value(err));
    notify_attached(j.id, ev, true);
    log_warn("job " + std::to_string(j.id) + " failed to start: " + err);
    return false;
  }

  j.state = JobState::Running;
  j.started = now;
  j.assigned = gpus;
  j.pid = launched.pid;
  j.pid_start = launched.pid_start;
  j.idle = IdlePhase::Active;
  j.idle_since = TimePoint{};
  j.notified_at = TimePoint{};
  if (cg) j.cgroup = cg->path();
  store_->put_job(j);

  LiveJob lj;
  lj.id = j.id;
  lj.pid = launched.pid;
  lj.master_fd = launched.master_fd;
  lj.cgroup = cg;
  live_[j.id] = std::move(lj);

  fd_to_job_[launched.master_fd] = j.id;
  const int64_t jid = j.id;
  loop_.add(launched.master_fd, EPOLLIN, [this, jid](int fd, uint32_t) { on_job_output(jid, fd); });

  std::string gpustr;
  for (std::size_t i = 0; i < gpus.size(); ++i) {
    if (i) gpustr += ",";
    gpustr += std::to_string(gpus[i]);
  }
  log_info("job " + std::to_string(j.id) + " (" + j.user + ") started on gpu " + gpustr +
           " pid " + std::to_string(j.pid));

  json::Value ev = json::Value::object();
  ev.set("t", json::Value("started"));
  ev.set("job", json::Value(j.id));
  json::Value garr = json::Value::array();
  for (int g : gpus) garr.push(json::Value(g));
  ev.set("gpus", garr);
  ev.set("limit_ms", json::Value(static_cast<int64_t>(j.limit.count())));
  notify_attached(j.id, ev, false);
  return true;
}

void Daemon::on_job_output(int64_t job_id, int fd) {
  auto it = live_.find(job_id);
  if (it == live_.end()) return;
  LiveJob& lj = it->second;

  char buf[8192];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n > 0) {
      std::string_view chunk(buf, static_cast<std::size_t>(n));
      lj.scrollback.append(chunk);
      if (lj.scrollback.size() > kScrollbackBytes) {
        lj.scrollback.erase(0, lj.scrollback.size() - kScrollbackBytes);
      }
      broadcast_output(lj, chunk);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
    // n == 0, or EIO: on Linux a PTY master returns EIO once the last slave
    // is closed, which is how a finished job announces itself here.
    break;
  }

  loop_.remove(fd);
  ::close(fd);
  fd_to_job_.erase(fd);
  lj.master_fd = -1;
  lj.exited = true;
}

void Daemon::broadcast_output(LiveJob& lj, std::string_view chunk) {
  json::Value ev = json::Value::object();
  ev.set("t", json::Value("out"));
  ev.set("b64", json::Value(base64_encode(chunk)));
  const std::string line = ev.dump() + "\n";
  // Collect first: queue_write can close a client whose socket has errored,
  // which would invalidate an iterator we were still walking.
  std::vector<int> targets;
  for (const auto& [fd, c] : clients_) {
    if (c.streaming_job == lj.id) targets.push_back(fd);
  }
  for (int fd : targets) queue_write(fd, line, false);
}

void Daemon::notify_attached(int64_t job_id, const json::Value& event, bool close_after) {
  const std::string line = event.dump() + "\n";
  std::vector<int> targets;
  for (const auto& [fd, c] : clients_) {
    if (c.streaming_job == job_id) targets.push_back(fd);
  }
  for (int fd : targets) {
    auto it = clients_.find(fd);
    if (it == clients_.end()) continue;
    // Mark before writing, not after: queue_write flushes synchronously, so a
    // flag set afterwards would never be seen and the client would hang
    // waiting for a close that never comes.
    if (close_after) {
      it->second.close_after_flush = true;
      it->second.streaming_job = 0;
    }
    queue_write(fd, line, false);
  }
}

void Daemon::reap_children() {
  while (true) {
    int status = 0;
    const pid_t pid = waitpid(-1, &status, WNOHANG);
    if (pid <= 0) break;

    int64_t job_id = 0;
    for (const auto& [id, lj] : live_) {
      if (lj.pid == pid) {
        job_id = id;
        break;
      }
    }
    if (job_id == 0) continue;

    // Drain whatever the job wrote just before exiting, so the last lines of
    // a stack trace are not lost to the race between exit and read.
    auto lit = live_.find(job_id);
    if (lit != live_.end() && lit->second.master_fd >= 0) {
      on_job_output(job_id, lit->second.master_fd);
    }

    auto stored = store_->job(job_id);
    if (!stored) continue;
    Job j = *stored;

    int code = 0;
    std::string reason;
    if (WIFEXITED(status)) {
      code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
      code = 128 + WTERMSIG(status);
      reason = std::string("terminated by signal ") + strsignal(WTERMSIG(status));
    }

    // A job already marked killed or reclaimed keeps that state: how it ended
    // matters more to the user than the exit code it happened to produce.
    JobState final_state = j.state;
    if (j.state == JobState::Running) {
      final_state = code == 0 ? JobState::Done : JobState::Failed;
    }
    finalize_job(j, final_state, j.reason.empty() ? reason : j.reason, code);
  }
}

void Daemon::finalize_job(Job& j, JobState state, const std::string& reason, int exit_code) {
  const TimePoint now = clock_->now();

  // Charge fair-share usage before clearing the timestamps.
  const double gpu_seconds = j.gpu_seconds(now);
  if (gpu_seconds > 0) store_->add_usage(j.user, gpu_seconds);

  j.state = state;
  j.reason = reason;
  j.exit_code = exit_code;
  j.finished = now;
  store_->put_job(j);

  auto it = live_.find(j.id);
  if (it != live_.end()) {
    LiveJob& lj = it->second;
    if (lj.master_fd >= 0) {
      loop_.remove(lj.master_fd);
      ::close(lj.master_fd);
      fd_to_job_.erase(lj.master_fd);
    }
    if (lj.cgroup) lj.cgroup->remove();
    live_.erase(it);
  }
  reclaim_.forget(j.id);
  last_cpu_ticks_.erase(j.id);

  json::Value ev = json::Value::object();
  ev.set("t", json::Value("exit"));
  ev.set("job", json::Value(j.id));
  ev.set("code", json::Value(exit_code));
  ev.set("state", json::Value(std::string(to_string(state))));
  ev.set("reason", json::Value(reason));
  notify_attached(j.id, ev, true);

  log_info("job " + std::to_string(j.id) + " " + to_string(state) + " (exit " +
           std::to_string(exit_code) + ")" + (reason.empty() ? "" : ": " + reason));
}

void Daemon::enforce_limits() {
  const TimePoint now = clock_->now();
  for (auto& j : running_jobs()) {
    if (j.limit.count() <= 0) continue;
    const TimePoint deadline = j.deadline();
    if (deadline.time_since_epoch().count() == 0 || now < deadline) continue;

    log_info("job " + std::to_string(j.id) + " hit its " + format_duration(j.limit) + " limit");
    // SIGTERM and a grace, exactly as for `gq kill` and reclamation. This is
    // the case where the courtesy matters most: an eight-hour training run
    // reaching its deadline is precisely the job you want given a chance to
    // write a checkpoint before it dies.
    auto it = live_.find(j.id);
    if (it != live_.end()) {
      begin_terminate(j.id);
    } else if (j.pid > 0 && runner::pid_alive(j.pid, j.pid_start)) {
      runner::kill_process_group(j.pid, SIGKILL);
    }
    Job updated = j;
    updated.state = JobState::Killed;
    updated.reason = "wall-clock limit reached (" + format_duration(j.limit) + ")";
    store_->put_job(updated);
    // The exit itself is finalized by reap_children once the process is gone.
  }
}

void Daemon::apply_reclaim() {
  const TimePoint now = clock_->now();
  for (auto& j : running_jobs()) {
    const ReclaimAction action = reclaim_.decide(j, now);
    if (action == ReclaimAction::None) continue;

    Job updated = j;
    switch (action) {
      case ReclaimAction::ClearIdle:
        updated.idle = IdlePhase::Active;
        updated.idle_since = TimePoint{};
        updated.notified_at = TimePoint{};
        store_->put_job(updated);
        break;

      case ReclaimAction::MarkSuspected:
        updated.idle = IdlePhase::Suspected;
        if (const auto* obs = reclaim_.observation(j.id)) updated.idle_since = obs->last_active;
        store_->put_job(updated);
        break;

      case ReclaimAction::Notify:
        updated.idle = IdlePhase::Notified;
        updated.notified_at = now;
        if (const auto* obs = reclaim_.observation(j.id)) updated.idle_since = obs->last_active;
        store_->put_job(updated);
        log_warn("job " + std::to_string(j.id) + " (" + j.user + ") looks idle; reclaiming in " +
                 format_duration(opts_.reclaim.grace) + " unless it resumes or `gq keep " +
                 std::to_string(j.id) + "` is run");
        {
          json::Value ev = json::Value::object();
          ev.set("t", json::Value("notice"));
          ev.set("msg", json::Value("This job looks idle. It will be reclaimed in " +
                                    format_duration(opts_.reclaim.grace) +
                                    " unless it resumes. Run `gq keep " + std::to_string(j.id) +
                                    "` to stop that."));
          notify_attached(j.id, ev, false);
        }
        break;

      case ReclaimAction::Reclaim: {
        log_warn("job " + std::to_string(j.id) + " (" + j.user + ") reclaimed after " +
                 format_duration(opts_.reclaim.window) + " idle");
        // SIGTERM first, and then genuinely wait: a training loop given the
        // chance will checkpoint. SIGKILL follows on a later tick.
        auto it = live_.find(j.id);
        if (it != live_.end()) {
          begin_terminate(j.id);
        } else if (j.pid > 0) {
          runner::kill_process_group(j.pid, SIGKILL);
        }
        updated.state = JobState::Reclaimed;
        updated.reason = "reclaimed after " + format_duration(opts_.reclaim.window) +
                         " with GPU utilization below " +
                         std::to_string(opts_.reclaim.util_threshold_pct) + "%";
        store_->put_job(updated);
        break;
      }

      case ReclaimAction::None:
        break;
    }
  }
}

// Re-adopts jobs that outlived a previous daemon.
//
// Children are reparented to init when the daemon dies, so they keep running.
// The pid alone cannot be trusted after a restart — it may have been recycled
// onto an unrelated process — so each is verified against the start time
// recorded in the WAL before it is claimed or signalled.
void Daemon::recover() {
  const TimePoint now = clock_->now();
  int adopted = 0, lost = 0;

  for (auto& j : store_->active()) {
    if (j.state != JobState::Running) continue;

    if (runner::pid_alive(j.pid, j.pid_start)) {
      LiveJob lj;
      lj.id = j.id;
      lj.pid = j.pid;
      lj.master_fd = -1;  // the PTY died with the previous daemon
      lj.adopted = true;
      if (!j.cgroup.empty() && path_exists(j.cgroup)) {
        // Reattach to the existing cgroup so kill and reclaim still work.
        if (auto cg = runner::Cgroup::create(j.id)) lj.cgroup = cg;
      }
      live_[j.id] = std::move(lj);
      ++adopted;
      continue;
    }

    // The process is gone and nobody recorded how it ended.
    Job updated = j;
    const double gpu_seconds = j.gpu_seconds(now);
    if (gpu_seconds > 0) store_->add_usage(j.user, gpu_seconds);
    updated.state = JobState::Failed;
    updated.reason = "process disappeared while the daemon was down";
    updated.finished = now;
    store_->put_job(updated);
    ++lost;
  }

  if (adopted || lost) {
    log_info("recovery: re-adopted " + std::to_string(adopted) + " running job(s), " +
             std::to_string(lost) + " did not survive");
  }
  store_->prune(opts_.job_retention);
}

json::Value Daemon::state_json() const {
  const TimePoint now = clock_->now();
  json::Value root = json::Value::object();
  root.set("now", json::Value(to_millis(now)));
  root.set("backend", json::Value(inv_->name()));
  root.set("ngpu", json::Value(static_cast<int64_t>(devices_.size())));

  const auto running = running_jobs();
  const auto queued = queued_jobs();

  // Which job holds which device.
  std::map<int, const Job*> owner;
  for (const auto& j : running) {
    for (int g : j.assigned) owner[g] = &j;
  }

  json::Value devs = json::Value::array();
  for (const auto& d : devices_) {
    json::Value dv = d.to_json();
    auto it = owner.find(d.index);
    if (it != owner.end()) {
      json::Value o = json::Value::object();
      o.set("id", json::Value(it->second->id));
      o.set("user", json::Value(it->second->user));
      o.set("idle", json::Value(std::string(to_string(it->second->idle))));
      dv.set("job", o);
    }
    devs.push(dv);
  }
  root.set("devices", devs);

  auto job_view = [&](const Job& j, int position) {
    json::Value v = j.to_json();
    v.set("runtime_ms", json::Value(static_cast<int64_t>(j.runtime(now).count())));
    if (position > 0) v.set("position", json::Value(position));
    if (j.state == JobState::Queued) {
      const TimePoint eta = sched_->estimate_start(j, running, queued, usage_fn());
      if (eta.time_since_epoch().count() != 0) {
        v.set("eta_ms", json::Value(static_cast<int64_t>(
                            std::max<int64_t>(0, to_millis(eta) - to_millis(now)))));
      }
    }
    if (j.state == JobState::Running) {
      const IdleObservation* obs = reclaim_.observation(j.id);
      static const IdleObservation kEmpty;
      const Duration until =
          time_until_reclaim(j, obs ? *obs : kEmpty, now, reclaim_.config());
      if (j.idle != IdlePhase::Active && until.count() > 0) {
        v.set("reclaim_in_ms", json::Value(static_cast<int64_t>(until.count())));
      }
      const TimePoint dl = j.deadline();
      if (dl.time_since_epoch().count() != 0) {
        v.set("limit_left_ms", json::Value(static_cast<int64_t>(
                                   std::max<int64_t>(0, to_millis(dl) - to_millis(now)))));
      }
      v.set("adopted", json::Value(live_.count(j.id) && live_.at(j.id).adopted));
    }
    return v;
  };

  json::Value rjobs = json::Value::array();
  for (const auto& j : running) rjobs.push(job_view(j, 0));
  root.set("running", rjobs);

  json::Value qjobs = json::Value::array();
  const auto ordered = sched::order(queued, usage_fn());
  for (std::size_t i = 0; i < ordered.size(); ++i) {
    qjobs.push(job_view(ordered[i], static_cast<int>(i) + 1));
  }
  root.set("queued", qjobs);

  json::Value recent = json::Value::array();
  {
    auto all = store_->jobs();
    std::vector<Job> done;
    for (const auto& j : all) {
      if (is_terminal(j.state)) done.push_back(j);
    }
    std::sort(done.begin(), done.end(),
              [](const Job& a, const Job& b) { return a.finished > b.finished; });
    for (std::size_t i = 0; i < done.size() && i < kRecentJobs; ++i) {
      recent.push(job_view(done[i], 0));
    }
  }
  root.set("recent", recent);

  if (reservation_) {
    json::Value r = json::Value::object();
    r.set("job_id", json::Value(reservation_->job_id));
    r.set("user", json::Value(reservation_->user));
    r.set("gpus", json::Value(reservation_->gpus));
    r.set("at_ms", json::Value(to_millis(reservation_->at)));
    r.set("in_ms", json::Value(static_cast<int64_t>(
                       std::max<int64_t>(0, to_millis(reservation_->at) - to_millis(now)))));
    root.set("reservation", r);
  }

  json::Value usage = json::Value::array();
  for (const auto& u : store_->all_usage()) {
    json::Value uv = json::Value::object();
    uv.set("user", json::Value(u.user));
    uv.set("gpu_seconds", json::Value(u.value));
    uv.set("priority", json::Value(sched::priority(u.value)));
    usage.push(uv);
  }
  root.set("usage", usage);

  json::Value rc = json::Value::object();
  rc.set("window_ms", json::Value(static_cast<int64_t>(opts_.reclaim.window.count())));
  rc.set("grace_ms", json::Value(static_cast<int64_t>(opts_.reclaim.grace.count())));
  rc.set("threshold_pct", json::Value(opts_.reclaim.util_threshold_pct));
  root.set("reclaim", rc);

  return root;
}

}  // namespace muster::daemon
