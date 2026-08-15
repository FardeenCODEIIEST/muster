// The dashboard's HTTP server, running on the same epoll loop as everything
// else.
//
// It speaks just enough HTTP/1.1 to serve one embedded page, one JSON
// endpoint, and a server-sent events stream. There is no routing framework
// and no dependency, because the surface is three URLs and adding a web
// server to a scheduler binary would be a strange trade.
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include "muster/daemon.hpp"
#include "muster/dashboard_html.hpp"
#include "muster/util.hpp"

namespace muster::daemon {
namespace {

constexpr std::size_t kMaxHeaderBytes = 16 * 1024;

std::string http_response(const std::string& status, const std::string& content_type,
                          const std::string& body) {
  std::string out = "HTTP/1.1 " + status + "\r\n";
  out += "Content-Type: " + content_type + "\r\n";
  out += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  out += "Cache-Control: no-store\r\n";
  out += "Connection: close\r\n\r\n";
  out += body;
  return out;
}

}  // namespace

bool Daemon::listen_http() {
  http_listen_fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (http_listen_fd_ < 0) return false;

  int one = 1;
  ::setsockopt(http_listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(opts_.http_port < 0 ? 0 : opts_.http_port));
  if (::inet_pton(AF_INET, opts_.http_bind.c_str(), &addr.sin_addr) != 1) {
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  }
  if (::bind(http_listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    log_warn("dashboard: cannot bind " + opts_.http_bind + ":" +
             std::to_string(opts_.http_port) + ": " + std::strerror(errno));
    ::close(http_listen_fd_);
    http_listen_fd_ = -1;
    return false;
  }
  if (::listen(http_listen_fd_, 32) != 0) {
    ::close(http_listen_fd_);
    http_listen_fd_ = -1;
    return false;
  }

  // Read the port back so an ephemeral bind can be reported (and tested).
  sockaddr_in actual{};
  socklen_t len = sizeof(actual);
  if (::getsockname(http_listen_fd_, reinterpret_cast<sockaddr*>(&actual), &len) == 0) {
    http_port_actual_ = ntohs(actual.sin_port);
  }

  return loop_.add(http_listen_fd_, EPOLLIN, [this](int, uint32_t) { accept_http(); });
}

void Daemon::accept_http() {
  while (true) {
    const int fd = ::accept4(http_listen_fd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) return;
      if (errno == EINTR) continue;
      return;
    }
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    HttpConn c;
    c.fd = fd;
    http_[fd] = std::move(c);
    loop_.add(fd, EPOLLIN, [this](int f, uint32_t events) {
      if (events & (EPOLLHUP | EPOLLERR)) {
        close_http(f);
        return;
      }
      if (events & EPOLLIN) on_http_readable(f);
      if (http_.count(f) && (events & EPOLLOUT)) on_http_writable(f);
    });
  }
}

void Daemon::on_http_readable(int fd) {
  auto it = http_.find(fd);
  if (it == http_.end()) return;

  char buf[4096];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n > 0) {
      it->second.inbuf.append(buf, static_cast<std::size_t>(n));
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
    // An SSE client that navigates away closes here; that is routine.
    close_http(fd);
    return;
  }

  HttpConn& c = it->second;
  if (c.sse) return;  // request already handled; ignore anything further
  if (c.inbuf.size() > kMaxHeaderBytes) {
    queue_write(fd, http_response("431 Request Header Fields Too Large", "text/plain", "too large"), true);
    c.close_after_flush = true;
    return;
  }
  const std::size_t end = c.inbuf.find("\r\n\r\n");
  if (end == std::string::npos) return;  // headers incomplete

  const std::size_t eol = c.inbuf.find("\r\n");
  const std::string request_line = c.inbuf.substr(0, eol);
  const auto parts = split(request_line, ' ');
  if (parts.size() < 2) {
    queue_write(fd, http_response("400 Bad Request", "text/plain", "bad request"), true);
    c.close_after_flush = true;
    return;
  }
  std::string path = parts[1];
  if (const auto q = path.find('?'); q != std::string::npos) path = path.substr(0, q);
  serve_http(c, parts[0], path);
}

void Daemon::serve_http(HttpConn& c, const std::string& method, const std::string& path) {
  const int fd = c.fd;
  if (method != "GET") {
    queue_write(fd, http_response("405 Method Not Allowed", "text/plain", "GET only"), true);
    c.close_after_flush = true;
    return;
  }

  if (path == "/" || path == "/index.html") {
    queue_write(fd, http_response("200 OK", "text/html; charset=utf-8", web::kDashboardHTML), true);
    c.close_after_flush = true;
    return;
  }
  if (path == "/api/state") {
    queue_write(fd, http_response("200 OK", "application/json", state_json().dump()), true);
    c.close_after_flush = true;
    return;
  }
  if (path == "/api/events") {
    // Server-sent events: one long-lived response the daemon appends to on
    // every tick. Chosen over websockets because it is a handful of lines and
    // the traffic only ever flows one way.
    std::string head = "HTTP/1.1 200 OK\r\n";
    head += "Content-Type: text/event-stream\r\n";
    head += "Cache-Control: no-store\r\n";
    head += "Connection: keep-alive\r\n";
    head += "X-Accel-Buffering: no\r\n\r\n";
    c.sse = true;
    queue_write(fd, head, true);
    queue_write(fd, "data: " + state_json().dump() + "\n\n", true);
    return;
  }

  queue_write(fd, http_response("404 Not Found", "text/plain", "not found"), true);
  c.close_after_flush = true;
}

void Daemon::on_http_writable(int fd) {
  auto it = http_.find(fd);
  if (it == http_.end()) return;
  HttpConn& c = it->second;

  while (!c.outbuf.empty()) {
    const ssize_t n = ::write(fd, c.outbuf.data(), c.outbuf.size());
    if (n > 0) {
      c.outbuf.erase(0, static_cast<std::size_t>(n));
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
    close_http(fd);
    return;
  }
  if (c.close_after_flush) {
    close_http(fd);
    return;
  }
  loop_.modify(fd, EPOLLIN);
}

void Daemon::push_sse() {
  bool any = false;
  for (const auto& [fd, c] : http_) {
    if (c.sse) {
      any = true;
      break;
    }
  }
  if (!any) return;

  const std::string payload = "data: " + state_json().dump() + "\n\n";
  std::vector<int> targets;
  for (const auto& [fd, c] : http_) {
    if (c.sse) targets.push_back(fd);
  }
  for (int fd : targets) queue_write(fd, payload, true);
}

void Daemon::close_http(int fd) {
  auto it = http_.find(fd);
  if (it == http_.end()) return;
  http_.erase(it);
  loop_.remove(fd);
  ::close(fd);
}

}  // namespace muster::daemon
