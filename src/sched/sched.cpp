#include "muster/sched.hpp"

#include <algorithm>
#include <map>

#include "muster/util.hpp"

namespace muster::sched {
namespace {

// Converts decayed GPU-seconds into the priority curve's units: one GPU-hour
// of recent usage halves a user's priority.
constexpr double kUsageScale = 3600.0;

// Stands in for the projected end of a job with no wall-clock limit.
TimePoint far_future() { return from_millis(32503680000000LL); }  // 2999-01-01

Duration limit_of(const Job& j) { return j.limit.count() > 0 ? j.limit : Duration{0}; }

// When a job finishes if it uses its full limit.
TimePoint projected_end(const Job& j, TimePoint now) {
  const Duration lim = limit_of(j);
  if (lim.count() <= 0) return far_future();
  if (j.started.time_since_epoch().count() != 0) return j.started + lim;
  return now + lim;
}

// free minus set, order preserved.
std::vector<int> remove_devices(const std::vector<int>& free, const std::vector<int>& set) {
  std::vector<int> out;
  out.reserve(free.size());
  for (int f : free) {
    if (std::find(set.begin(), set.end(), f) == set.end()) out.push_back(f);
  }
  return out;
}

}  // namespace

double priority(double usage) {
  if (usage < 0) usage = 0;
  return 1.0 / (1.0 + usage / kUsageScale);
}

std::vector<Job> order(const std::vector<Job>& queued, const UsageFn& usage) {
  std::vector<Job> out = queued;
  std::map<int64_t, double> prio;
  for (const auto& j : out) prio[j.id] = priority(usage(j.user));

  std::stable_sort(out.begin(), out.end(), [&](const Job& a, const Job& b) {
    const double pa = prio[a.id], pb = prio[b.id];
    if (pa != pb) return pa > pb;
    if (a.submitted != b.submitted) return a.submitted < b.submitted;
    return a.id < b.id;
  });
  return out;
}

Scheduler::Scheduler(const ClockSource* clock, Topology topo, int ngpu)
    : clock_(clock), topo_(std::move(topo)), ngpu_(ngpu) {}

void Scheduler::set_topology(Topology t, int ngpu) {
  topo_ = std::move(t);
  ngpu_ = ngpu;
}

std::vector<int> Scheduler::free_devices(const std::vector<Job>& running) const {
  std::vector<bool> held(static_cast<std::size_t>(std::max(ngpu_, 0)), false);
  for (const auto& j : running) {
    for (int g : j.assigned) {
      if (g >= 0 && g < ngpu_) held[static_cast<std::size_t>(g)] = true;
    }
  }
  std::vector<int> free;
  for (int i = 0; i < ngpu_; ++i) {
    if (!held[static_cast<std::size_t>(i)]) free.push_back(i);
  }
  return free;
}

bool Scheduler::shadow(const std::vector<Job>& running, const std::vector<Decision>& starting,
                       const std::vector<int>& free, int need, TimePoint now,
                       TimePoint* at, int* extra) const {
  int avail = static_cast<int>(free.size());
  if (avail >= need) {
    *at = now;
    *extra = avail - need;
    return true;
  }

  struct Ending {
    TimePoint at;
    int gpus;
  };
  std::vector<Ending> ends;
  ends.reserve(running.size() + starting.size());
  for (const auto& j : running) {
    ends.push_back(Ending{projected_end(j, now), static_cast<int>(j.assigned.size())});
  }
  // Jobs this same pass is about to start also occupy GPUs, and release them
  // at their own limits.
  for (const auto& d : starting) {
    const Duration lim = limit_of(d.job);
    ends.push_back(Ending{lim.count() > 0 ? now + lim : far_future(),
                          static_cast<int>(d.assigned.size())});
  }
  std::sort(ends.begin(), ends.end(),
            [](const Ending& a, const Ending& b) { return a.at < b.at; });

  for (const auto& e : ends) {
    avail += e.gpus;
    if (avail >= need) {
      *at = e.at;
      *extra = avail - need;
      return true;
    }
  }
  return false;
}

Plan Scheduler::plan(const std::vector<Job>& running, const std::vector<Job>& queued,
                     const UsageFn& usage) const {
  const TimePoint now = clock_->now();
  std::vector<int> free = free_devices(running);
  const std::vector<Job> ordered = order(queued, usage);

  Plan out;

  // Phase 1: start everything at the front of the queue that simply fits.
  std::size_t i = 0;
  for (; i < ordered.size(); ++i) {
    const Job& j = ordered[i];
    if (j.gpus > ngpu_) continue;  // impossible request; rejected at submit
    std::vector<int> set = place(free, j.gpus, topo_);
    if (set.empty()) break;        // head of queue does not fit: reserve for it
    free = remove_devices(free, set);
    out.start.push_back(Decision{j, std::move(set), false});
  }
  if (i >= ordered.size()) return out;  // queue drained; nothing to reserve

  // Phase 2: the blocked job gets a reservation.
  const Job& head = ordered[i];
  TimePoint shadow_at{};
  int extra = 0;
  if (!shadow(running, out.start, free, head.gpus, now, &shadow_at, &extra)) {
    // No projected combination of finishes ever frees enough GPUs, so the
    // reservation is unsatisfiable and enforcing it would idle the node
    // forever. Let whatever fits run instead.
    for (std::size_t k = i + 1; k < ordered.size(); ++k) {
      std::vector<int> set = place(free, ordered[k].gpus, topo_);
      if (set.empty()) continue;
      free = remove_devices(free, set);
      out.start.push_back(Decision{ordered[k], std::move(set), true});
    }
    return out;
  }
  out.reservation = Reservation{head.id, head.user, head.gpus, shadow_at};

  // Phase 3: backfill. A job may run ahead of the reservation only if it
  // finishes before the reserved start, or fits in the GPUs that will still be
  // spare at that moment.
  for (std::size_t k = i + 1; k < ordered.size(); ++k) {
    const Job& j = ordered[k];
    if (j.gpus > ngpu_) continue;
    std::vector<int> set = place(free, j.gpus, topo_);
    if (set.empty()) continue;

    const bool ends_before_shadow = projected_end(j, now) <= shadow_at;
    if (!ends_before_shadow && j.gpus > extra) continue;  // would push the reservation back

    free = remove_devices(free, set);
    out.start.push_back(Decision{j, std::move(set), true});
    if (!ends_before_shadow) extra -= j.gpus;
  }
  return out;
}

TimePoint Scheduler::estimate_start(const Job& job, const std::vector<Job>& running,
                                    const std::vector<Job>& queued, const UsageFn& usage) const {
  const TimePoint now = clock_->now();
  const Plan p = plan(running, queued, usage);
  for (const auto& d : p.start) {
    if (d.job.id == job.id) return now;
  }
  if (p.reservation && p.reservation->job_id == job.id) return p.reservation->at;

  // Everything ahead of it must clear first, so project from the set of jobs
  // that would be running once this pass is applied.
  std::vector<Job> sim = running;
  for (const auto& d : p.start) {
    Job c = d.job;
    c.started = now;
    c.assigned = d.assigned;
    sim.push_back(c);
  }
  TimePoint at{};
  int extra = 0;
  if (!shadow(sim, {}, free_devices(sim), job.gpus, now, &at, &extra)) return TimePoint{};
  return at;
}

}  // namespace muster::sched
