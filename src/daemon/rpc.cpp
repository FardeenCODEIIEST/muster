// The unix-socket RPC surface.
//
// The wire format is newline-delimited JSON in both directions, which means
// the whole protocol can be driven from a shell with socat when something is
// behaving oddly. Most requests get one reply and the connection closes;
// `gq run` and `gq attach` instead leave it open and receive a stream of
// events until the job exits.
#include <fcntl.h>
#include <signal.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>

#include <cerrno>
#include <cstring>

#include "muster/daemon.hpp"
#include "muster/util.hpp"

namespace muster::daemon {
namespace {

// Refuse absurd requests rather than trying to buffer them.
constexpr std::size_t kMaxRequestBytes = 1 << 20;

json::Value err_reply(const std::string& msg) {
  json::Value v = json::Value::object();
  v.set("t", json::Value("err"));
  v.set("msg", json::Value(msg));
  return v;
}

json::Value ok_reply() {
  json::Value v = json::Value::object();
  v.set("t", json::Value("ok"));
  return v;
}

}  // namespace

bool Daemon::listen_rpc() {
  const std::string path = opts_.state_dir + "/gqd.sock";
  if (path.size() >= sizeof(sockaddr_un::sun_path)) {
    log_error("daemon: socket path too long: " + path);
    return false;
  }

  // A leftover socket file may be stale, or may belong to a daemon that is
  // still running. Connecting is the only way to tell the difference.
  if (path_exists(path)) {
    const int probe = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (probe >= 0) {
      sockaddr_un addr{};
      addr.sun_family = AF_UNIX;
      std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
      const bool live = ::connect(probe, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
      ::close(probe);
      if (live) {
        log_error("daemon: another gqd is already running on " + path);
        return false;
      }
    }
    ::unlink(path.c_str());
  }

  rpc_listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (rpc_listen_fd_ < 0) {
    log_error(std::string("daemon: socket: ") + std::strerror(errno));
    return false;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
  if (::bind(rpc_listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    log_error("daemon: bind " + path + ": " + std::strerror(errno));
    return false;
  }
  // The socket is the control plane for every job on the node. 0600 by
  // default; a shared lab runs one daemon with 0660 and a common group.
  if (::chmod(path.c_str(), static_cast<mode_t>(opts_.socket_mode)) != 0) {
    log_warn("daemon: could not set socket mode: " + std::string(std::strerror(errno)));
  }
  if (::listen(rpc_listen_fd_, 64) != 0) {
    log_error(std::string("daemon: listen: ") + std::strerror(errno));
    return false;
  }
  return loop_.add(rpc_listen_fd_, EPOLLIN, [this](int, uint32_t) { accept_rpc(); });
}

void Daemon::accept_rpc() {
  while (true) {
    const int fd = ::accept4(rpc_listen_fd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) return;
      if (errno == EINTR) continue;
      log_warn(std::string("daemon: accept: ") + std::strerror(errno));
      return;
    }
    Client c;
    c.fd = fd;
    clients_[fd] = std::move(c);
    loop_.add(fd, EPOLLIN, [this](int f, uint32_t events) {
      if (events & (EPOLLHUP | EPOLLERR)) {
        close_client(f);
        return;
      }
      if (events & EPOLLIN) on_rpc_readable(f);
      if (clients_.count(f) && (events & EPOLLOUT)) on_rpc_writable(f);
    });
  }
}

void Daemon::on_rpc_readable(int fd) {
  auto it = clients_.find(fd);
  if (it == clients_.end()) return;

  char buf[4096];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n > 0) {
      it->second.inbuf.append(buf, static_cast<std::size_t>(n));
      if (it->second.inbuf.size() > kMaxRequestBytes) {
        send_line(it->second, err_reply("request too large"));
        it->second.close_after_flush = true;
        return;
      }
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
    // Peer closed. A streaming client going away just detaches; the job runs on.
    close_client(fd);
    return;
  }

  // Process every complete line.
  while (true) {
    auto cit = clients_.find(fd);
    if (cit == clients_.end()) return;
    Client& c = cit->second;

    const std::size_t nl = c.inbuf.find('\n');
    if (nl == std::string::npos) return;
    const std::string line = c.inbuf.substr(0, nl);
    c.inbuf.erase(0, nl + 1);
    if (trim(line).empty()) continue;

    std::string parse_err;
    auto req = json::parse(line, &parse_err);
    if (!req) {
      send_line(c, err_reply("malformed request: " + parse_err));
      c.close_after_flush = true;
      return;
    }
    const json::Value reply = handle_request(*req, fd);

    // handle_request may have closed the client (e.g. attach to a dead job).
    auto after = clients_.find(fd);
    if (after == clients_.end()) return;
    if (!reply.is_null()) send_line(after->second, reply);
    // One-shot requests end the conversation; streaming ones do not.
    if (after->second.streaming_job == 0) after->second.close_after_flush = true;
  }
}

void Daemon::send_line(Client& c, const json::Value& v) {
  queue_write(c.fd, v.dump() + "\n", false);
}

void Daemon::queue_write(int fd, std::string data, bool is_http) {
  std::string* out = nullptr;
  if (is_http) {
    auto it = http_.find(fd);
    if (it == http_.end()) return;
    out = &it->second.outbuf;
  } else {
    auto it = clients_.find(fd);
    if (it == clients_.end()) return;
    out = &it->second.outbuf;
  }
  out->append(data);
  loop_.modify(fd, EPOLLIN | EPOLLOUT);
  if (is_http) {
    on_http_writable(fd);
  } else {
    on_rpc_writable(fd);
  }
}

void Daemon::on_rpc_writable(int fd) {
  auto it = clients_.find(fd);
  if (it == clients_.end()) return;
  Client& c = it->second;

  while (!c.outbuf.empty()) {
    const ssize_t n = ::write(fd, c.outbuf.data(), c.outbuf.size());
    if (n > 0) {
      c.outbuf.erase(0, static_cast<std::size_t>(n));
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;  // stay armed for EPOLLOUT
    close_client(fd);
    return;
  }
  if (c.close_after_flush) {
    close_client(fd);
    return;
  }
  loop_.modify(fd, EPOLLIN);
}

void Daemon::close_client(int fd) {
  auto it = clients_.find(fd);
  if (it == clients_.end()) return;
  clients_.erase(it);
  loop_.remove(fd);
  ::close(fd);
}

json::Value Daemon::handle_request(const json::Value& req, int client_fd) {
  const std::string op = req["op"].as_string();
  if (op == "ping") return ok_reply();
  if (op == "submit") return rpc_submit(req, client_fd);
  if (op == "status") return rpc_status();
  if (op == "kill") return rpc_kill(req);
  if (op == "keep") return rpc_keep(req);
  if (op == "attach") return rpc_attach(req, client_fd);
  if (op == "share") return rpc_share();
  if (op == "topo") return rpc_topo();
  if (op == "input") return rpc_input(req, client_fd);
  if (op == "resize") return rpc_resize(req, client_fd);
  return err_reply("unknown op '" + op + "'");
}

json::Value Daemon::rpc_input(const json::Value& req, int client_fd) {
  auto cit = clients_.find(client_fd);
  if (cit == clients_.end() || cit->second.streaming_job == 0) return json::Value{};

  auto lit = live_.find(cit->second.streaming_job);
  if (lit == live_.end() || lit->second.master_fd < 0) return json::Value{};

  const std::string data = base64_decode(req["b64"].as_string());
  std::size_t off = 0;
  while (off < data.size()) {
    const ssize_t n = ::write(lit->second.master_fd, data.data() + off, data.size() - off);
    if (n > 0) {
      off += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    break;  // PTY full or gone; dropping keystrokes beats blocking the loop
  }
  return json::Value{};
}

json::Value Daemon::rpc_resize(const json::Value& req, int client_fd) {
  auto cit = clients_.find(client_fd);
  if (cit == clients_.end() || cit->second.streaming_job == 0) return json::Value{};
  auto lit = live_.find(cit->second.streaming_job);
  if (lit == live_.end() || lit->second.master_fd < 0) return json::Value{};
  runner::set_winsize(lit->second.master_fd, static_cast<int>(req["rows"].as_int(24)),
                      static_cast<int>(req["cols"].as_int(80)));
  return json::Value{};
}

json::Value Daemon::rpc_submit(const json::Value& req, int client_fd) {
  Job j;
  j.user = req["user"].as_string(current_user());
  if (const auto* arr = req["cmd"].as_array()) {
    for (const auto& a : *arr) j.cmd.push_back(a.as_string());
  }
  if (j.cmd.empty()) return err_reply("no command given");

  j.dir = req["dir"].as_string();
  j.gpus = static_cast<int>(req["gpus"].as_int(1));
  if (j.gpus < 1) j.gpus = 1;

  const int ngpu = static_cast<int>(devices_.size());
  if (j.gpus > ngpu) {
    return err_reply("requested " + std::to_string(j.gpus) + " GPUs but this node has " +
                     std::to_string(ngpu));
  }

  const int64_t limit_ms = req["limit_ms"].as_int(0);
  j.limit = limit_ms > 0 ? Duration(limit_ms) : opts_.default_limit;
  j.submitted = clock_->now();
  j.state = JobState::Queued;

  if (!store_->create_job(j)) return err_reply("could not persist job");
  log_info("job " + std::to_string(j.id) + " queued by " + j.user + " (" +
           std::to_string(j.gpus) + " gpu, limit " + format_duration(j.limit) + "): " +
           join(j.cmd, " "));

  const bool attach = req["attach"].as_bool(false);
  if (!attach || client_fd < 0) {
    json::Value v = ok_reply();
    v.set("job", json::Value(j.id));
    return v;
  }

  auto it = clients_.find(client_fd);
  if (it != clients_.end()) it->second.streaming_job = j.id;

  // Tell the user where they are immediately. Silence during a wait is what
  // makes people kill the command and go grab a GPU by hand.
  const auto queued = queued_jobs();
  const auto ordered = sched::order(queued, usage_fn());
  int position = 0;
  for (std::size_t i = 0; i < ordered.size(); ++i) {
    if (ordered[i].id == j.id) {
      position = static_cast<int>(i) + 1;
      break;
    }
  }
  const TimePoint eta = sched_->estimate_start(j, running_jobs(), queued, usage_fn());

  json::Value v = json::Value::object();
  v.set("t", json::Value("queued"));
  v.set("job", json::Value(j.id));
  v.set("position", json::Value(position));
  if (eta.time_since_epoch().count() != 0) {
    v.set("eta_ms", json::Value(std::max<int64_t>(0, to_millis(eta) - to_millis(clock_->now()))));
  }
  if (it != clients_.end()) send_line(it->second, v);
  // Try to start it in this same pass so an idle node feels instant.
  schedule_pass();
  return json::Value{};  // already replied
}

json::Value Daemon::rpc_status() const {
  json::Value v = json::Value::object();
  v.set("t", json::Value("ok"));
  v.set("state", state_json());
  return v;
}

json::Value Daemon::rpc_kill(const json::Value& req) {
  const int64_t id = req["id"].as_int();
  auto stored = store_->job(id);
  if (!stored) return err_reply("no such job " + std::to_string(id));
  if (is_terminal(stored->state)) return err_reply("job " + std::to_string(id) + " already finished");

  const std::string by = req["user"].as_string(current_user());
  Job j = *stored;
  if (j.state == JobState::Queued) {
    j.state = JobState::Killed;
    j.reason = "cancelled by " + by;
    j.finished = clock_->now();
    store_->put_job(j);
    log_info("job " + std::to_string(id) + " cancelled by " + by);
    json::Value ev = json::Value::object();
    ev.set("t", json::Value("exit"));
    ev.set("job", json::Value(id));
    ev.set("code", json::Value(130));
    ev.set("state", json::Value("killed"));
    ev.set("reason", json::Value(j.reason));
    notify_attached(id, ev, true);
    return ok_reply();
  }

  // SIGTERM now, SIGKILL after the grace. Issuing both here would mean the
  // job never actually gets the chance to shut down cleanly.
  auto it = live_.find(id);
  if (it != live_.end() && it->second.pid > 0) {
    begin_terminate(id);
  } else if (j.pid > 0 && runner::pid_alive(j.pid, j.pid_start)) {
    runner::kill_process_group(j.pid, SIGKILL);
  }
  j.state = JobState::Killed;
  j.reason = "killed by " + by;
  store_->put_job(j);
  log_info("job " + std::to_string(id) + " killed by " + by);
  return ok_reply();
}

json::Value Daemon::rpc_keep(const json::Value& req) {
  const int64_t id = req["id"].as_int();
  auto stored = store_->job(id);
  if (!stored) return err_reply("no such job " + std::to_string(id));
  if (stored->state != JobState::Running) {
    return err_reply("job " + std::to_string(id) + " is not running");
  }
  Job j = *stored;
  j.keep_until = clock_->now() + opts_.reclaim.keep_duration;
  j.idle = IdlePhase::Active;
  j.idle_since = TimePoint{};
  j.notified_at = TimePoint{};
  store_->put_job(j);
  log_info("job " + std::to_string(id) + " protected from reclamation for " +
           format_duration(opts_.reclaim.keep_duration));

  json::Value v = ok_reply();
  v.set("until_ms", json::Value(to_millis(j.keep_until)));
  return v;
}

json::Value Daemon::rpc_attach(const json::Value& req, int client_fd) {
  const int64_t id = req["id"].as_int();
  auto stored = store_->job(id);
  if (!stored) return err_reply("no such job " + std::to_string(id));
  if (is_terminal(stored->state)) {
    json::Value v = json::Value::object();
    v.set("t", json::Value("exit"));
    v.set("job", json::Value(id));
    v.set("code", json::Value(stored->exit_code));
    v.set("state", json::Value(std::string(to_string(stored->state))));
    v.set("reason", json::Value(stored->reason));
    return v;
  }
  if (client_fd < 0) return err_reply("attach requires a connection");

  auto it = clients_.find(client_fd);
  if (it == clients_.end()) return err_reply("client is gone");
  it->second.streaming_job = id;

  // Replay recent output so attaching mid-run shows context rather than a
  // blank screen until the next line arrives.
  auto lit = live_.find(id);
  if (lit != live_.end() && !lit->second.scrollback.empty()) {
    json::Value ev = json::Value::object();
    ev.set("t", json::Value("out"));
    ev.set("b64", json::Value(base64_encode(lit->second.scrollback)));
    send_line(it->second, ev);
  } else if (lit != live_.end() && lit->second.master_fd < 0) {
    json::Value ev = json::Value::object();
    ev.set("t", json::Value("notice"));
    ev.set("msg", json::Value("This job was re-adopted after a daemon restart, so its "
                              "output stream is gone. It is still running."));
    send_line(it->second, ev);
  }
  return json::Value{};
}

json::Value Daemon::rpc_share() const {
  json::Value v = ok_reply();
  json::Value arr = json::Value::array();
  for (const auto& u : store_->all_usage()) {
    json::Value uv = json::Value::object();
    uv.set("user", json::Value(u.user));
    uv.set("gpu_seconds", json::Value(u.value));
    uv.set("priority", json::Value(sched::priority(u.value)));
    arr.push(uv);
  }
  v.set("usage", arr);
  v.set("half_life_ms", json::Value(static_cast<int64_t>(kDefaultHalfLife.count())));
  return v;
}

json::Value Daemon::rpc_topo() const {
  json::Value v = ok_reply();
  v.set("backend", json::Value(inv_->name()));
  v.set("text", json::Value(inv_->topology().describe()));
  return v;
}

}  // namespace muster::daemon
