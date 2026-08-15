#include "muster/loop.hpp"

#include <signal.h>
#include <sys/epoll.h>
#include <sys/signalfd.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

#include "muster/util.hpp"

namespace muster::daemon {

Loop::Loop() {
  epfd_ = epoll_create1(EPOLL_CLOEXEC);
  if (epfd_ < 0) log_error(std::string("loop: epoll_create1: ") + std::strerror(errno));
}

Loop::~Loop() {
  if (sigfd_ >= 0) ::close(sigfd_);
  if (epfd_ >= 0) ::close(epfd_);
}

bool Loop::add(int fd, uint32_t events, FdHandler h) {
  if (epfd_ < 0 || fd < 0) return false;
  struct epoll_event ev{};
  ev.events = events;
  ev.data.fd = fd;
  if (epoll_ctl(epfd_, EPOLL_CTL_ADD, fd, &ev) != 0) {
    log_error("loop: epoll add fd " + std::to_string(fd) + ": " + std::strerror(errno));
    return false;
  }
  handlers_[fd] = std::move(h);
  return true;
}

bool Loop::modify(int fd, uint32_t events) {
  if (epfd_ < 0) return false;
  struct epoll_event ev{};
  ev.events = events;
  ev.data.fd = fd;
  return epoll_ctl(epfd_, EPOLL_CTL_MOD, fd, &ev) == 0;
}

void Loop::remove(int fd) {
  if (epfd_ >= 0) epoll_ctl(epfd_, EPOLL_CTL_DEL, fd, nullptr);
  handlers_.erase(fd);
}

void Loop::every(Duration period, TimerHandler fn) {
  timers_.push_back(Timer{period, SysClock::now() + period, std::move(fn)});
}

bool Loop::on_shutdown(TimerHandler fn) {
  on_shutdown_ = std::move(fn);

  sigset_t mask;
  sigemptyset(&mask);
  sigaddset(&mask, SIGINT);
  sigaddset(&mask, SIGTERM);
  // Block them so they are delivered through the fd rather than interrupting
  // whatever the loop happens to be doing.
  if (sigprocmask(SIG_BLOCK, &mask, nullptr) != 0) return false;

  sigfd_ = signalfd(-1, &mask, SFD_CLOEXEC | SFD_NONBLOCK);
  if (sigfd_ < 0) {
    log_error(std::string("loop: signalfd: ") + std::strerror(errno));
    return false;
  }
  return add(sigfd_, EPOLLIN, [this](int fd, uint32_t) {
    struct signalfd_siginfo si{};
    while (::read(fd, &si, sizeof(si)) == sizeof(si)) {
      log_info("shutting down");
      if (on_shutdown_) on_shutdown_();
      running_ = false;
    }
  });
}

int Loop::next_timeout_ms(TimePoint now) const {
  if (timers_.empty()) return 1000;  // still wake regularly so stop() is prompt
  TimePoint earliest = timers_.front().next;
  for (const auto& t : timers_) earliest = std::min(earliest, t.next);
  if (earliest <= now) return 0;
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(earliest - now).count();
  return static_cast<int>(std::min<int64_t>(ms, 1000));
}

void Loop::fire_due_timers(TimePoint now) {
  for (auto& t : timers_) {
    if (t.next > now) continue;
    // Skip missed ticks rather than firing a burst to catch up: a scheduling
    // pass that ran late should run once, not eight times.
    t.next = now + t.period;
    t.fn();
  }
}

void Loop::run() {
  if (epfd_ < 0) return;
  running_ = true;
  constexpr int kMaxEvents = 64;
  struct epoll_event events[kMaxEvents];

  while (running_) {
    const TimePoint now = SysClock::now();
    const int timeout = next_timeout_ms(now);
    const int n = epoll_wait(epfd_, events, kMaxEvents, timeout);
    if (n < 0) {
      if (errno == EINTR) continue;
      log_error(std::string("loop: epoll_wait: ") + std::strerror(errno));
      break;
    }
    for (int i = 0; i < n; ++i) {
      const int fd = events[i].data.fd;
      auto it = handlers_.find(fd);
      // A handler may close and remove other fds, so re-check before calling.
      if (it == handlers_.end()) continue;
      FdHandler h = it->second;
      h(fd, events[i].events);
    }
    fire_due_timers(SysClock::now());
  }
}

}  // namespace muster::daemon
