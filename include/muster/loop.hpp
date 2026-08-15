// A small epoll event loop.
//
// The daemon is single-threaded on purpose. Everything it does — accepting RPC
// connections, draining job PTYs, serving the dashboard, polling GPUs, running
// a scheduling pass — is either I/O-bound or microseconds of arithmetic, so a
// second thread would buy nothing and cost every data race it introduced.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <vector>

#include "muster/core.hpp"

namespace muster::daemon {

// Called when an fd becomes ready. events is the epoll mask.
using FdHandler = std::function<void(int fd, uint32_t events)>;
using TimerHandler = std::function<void()>;

class Loop {
 public:
  Loop();
  ~Loop();

  Loop(const Loop&) = delete;
  Loop& operator=(const Loop&) = delete;

  bool valid() const { return epfd_ >= 0; }

  bool add(int fd, uint32_t events, FdHandler h);
  bool modify(int fd, uint32_t events);
  void remove(int fd);

  // Runs fn every period. Timers are coarse: the loop wakes at the earliest
  // due timer, so a period is a floor, not a guarantee.
  void every(Duration period, TimerHandler fn);

  // Installs a handler for SIGINT and SIGTERM via signalfd, so shutdown is
  // delivered as a normal loop event rather than an async signal handler.
  bool on_shutdown(TimerHandler fn);

  void run();
  void stop() { running_ = false; }

 private:
  struct Timer {
    Duration period;
    TimePoint next;
    TimerHandler fn;
  };

  int next_timeout_ms(TimePoint now) const;
  void fire_due_timers(TimePoint now);

  int epfd_ = -1;
  int sigfd_ = -1;
  bool running_ = false;
  std::map<int, FdHandler> handlers_;
  std::vector<Timer> timers_;
  TimerHandler on_shutdown_;
};

}  // namespace muster::daemon
