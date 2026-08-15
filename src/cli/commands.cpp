#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <termios.h>
#include <unistd.h>

#include <cstring>
#include <iostream>

#include "cli.hpp"
#include "muster/daemon.hpp"
#include "muster/util.hpp"

namespace muster::cli {
namespace {

// Ctrl-] detaches from a running job, leaving it running. Ctrl-C is NOT used
// for this: it is forwarded into the job's PTY so it interrupts the job, the
// way it would in a plain shell.
constexpr char kDetachKey = 0x1d;

volatile sig_atomic_t g_winch = 0;
void on_winch(int) { g_winch = 1; }

struct TermGuard {
  bool active = false;
  struct termios saved {};

  void enter_raw() {
    if (!isatty(STDIN_FILENO)) return;
    if (tcgetattr(STDIN_FILENO, &saved) != 0) return;
    struct termios raw = saved;
    // Fully raw: the job's own PTY has a line discipline, so this side must
    // not also interpret signals, echo, or line editing.
    raw.c_lflag &= static_cast<tcflag_t>(~(ECHO | ICANON | ISIG | IEXTEN));
    raw.c_iflag &= static_cast<tcflag_t>(~(IXON | ICRNL | BRKINT | INPCK | ISTRIP));
    raw.c_oflag &= static_cast<tcflag_t>(~OPOST);
    raw.c_cc[VMIN] = 1;
    raw.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) == 0) active = true;
  }

  void restore() {
    if (!active) return;
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &saved);
    active = false;
  }

  ~TermGuard() { restore(); }
};

void winsize_now(int* rows, int* cols) {
  struct winsize ws {};
  *rows = 24;
  *cols = 80;
  if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
    *rows = ws.ws_row;
    *cols = ws.ws_col;
  }
}

std::string socket_for(const std::vector<std::string>& args) {
  for (std::size_t i = 0; i + 1 < args.size(); ++i) {
    if (args[i] == "--state") return args[i + 1] + "/gqd.sock";
  }
  return socket_path();
}

std::optional<Conn> connect_or_complain(const std::vector<std::string>& args) {
  std::string err;
  auto c = Conn::dial(socket_for(args), &err);
  if (!c) {
    std::cerr << "gq: no daemon at " << socket_for(args) << " (" << err << ")\n"
              << "    start one with:  gq daemon\n";
  }
  return c;
}

// Sends a one-shot request and returns the single reply.
std::optional<json::Value> request(const std::vector<std::string>& args, const json::Value& req) {
  auto conn = connect_or_complain(args);
  if (!conn) return std::nullopt;
  if (!conn->send(req)) {
    std::cerr << "gq: could not send request\n";
    return std::nullopt;
  }
  auto reply = conn->recv();
  if (!reply) {
    std::cerr << "gq: daemon closed the connection\n";
    return std::nullopt;
  }
  if ((*reply)["t"].as_string() == "err") {
    std::cerr << "gq: " << (*reply)["msg"].as_string() << "\n";
    return std::nullopt;
  }
  return reply;
}

std::string flag_value(const std::vector<std::string>& args, const std::string& name,
                       const std::string& fallback) {
  for (std::size_t i = 0; i + 1 < args.size(); ++i) {
    if (args[i] == name) return args[i + 1];
  }
  return fallback;
}

bool has_flag(const std::vector<std::string>& args, const std::string& name) {
  for (const auto& a : args) {
    if (a == name) return true;
  }
  return false;
}

int64_t id_arg(const std::vector<std::string>& args) {
  for (const auto& a : args) {
    if (!a.empty() && a[0] != '-' && std::isdigit(static_cast<unsigned char>(a[0]))) {
      return std::strtoll(a.c_str(), nullptr, 10);
    }
  }
  return 0;
}

}  // namespace

// ---------------------------------------------------------------- connection

std::optional<Conn> Conn::dial(const std::string& path, std::string* err) {
  if (path.size() >= sizeof(sockaddr_un::sun_path)) {
    if (err) *err = "socket path too long";
    return std::nullopt;
  }
  const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    if (err) *err = std::strerror(errno);
    return std::nullopt;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    if (err) *err = std::strerror(errno);
    ::close(fd);
    return std::nullopt;
  }
  Conn c;
  c.fd_ = fd;
  return c;
}

Conn::~Conn() {
  if (fd_ >= 0) ::close(fd_);
}

Conn::Conn(Conn&& other) noexcept : fd_(other.fd_), buf_(std::move(other.buf_)) {
  other.fd_ = -1;
}

Conn& Conn::operator=(Conn&& other) noexcept {
  if (this != &other) {
    if (fd_ >= 0) ::close(fd_);
    fd_ = other.fd_;
    buf_ = std::move(other.buf_);
    other.fd_ = -1;
  }
  return *this;
}

bool Conn::send(const json::Value& v) {
  const std::string line = v.dump() + "\n";
  std::size_t off = 0;
  while (off < line.size()) {
    const ssize_t n = ::write(fd_, line.data() + off, line.size() - off);
    if (n > 0) {
      off += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

std::optional<json::Value> Conn::recv() {
  while (true) {
    const std::size_t nl = buf_.find('\n');
    if (nl != std::string::npos) {
      const std::string line = buf_.substr(0, nl);
      buf_.erase(0, nl + 1);
      if (trim(line).empty()) continue;
      return json::parse(line);
    }
    char tmp[4096];
    const ssize_t n = ::read(fd_, tmp, sizeof(tmp));
    if (n > 0) {
      buf_.append(tmp, static_cast<std::size_t>(n));
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return std::nullopt;
  }
}

// ------------------------------------------------------------------ commands

int cmd_daemon(const std::vector<std::string>& args) {
  daemon::Options opts;
  opts.state_dir = flag_value(args, "--state", state_dir());
  opts.gpu_backend = flag_value(args, "--backend", "auto");
  opts.mock_gpus = std::atoi(flag_value(args, "--mock-gpus", "8").c_str());
  opts.http_port = std::atoi(flag_value(args, "--port", "7010").c_str());
  opts.http_bind = flag_value(args, "--bind", "127.0.0.1");
  // Octal, like chmod, because that is the only notation anyone writes
  // permission bits in. Refuse garbage rather than silently falling back to a
  // mode the operator did not ask for — this one decides who can submit jobs.
  {
    const std::string m = flag_value(args, "--socket-mode", "0600");
    char* end = nullptr;
    const long v = std::strtol(m.c_str(), &end, 8);
    if (m.empty() || *end != '\0' || v < 0 || v > 0777) {
      std::cerr << "gq: --socket-mode expects an octal mode like 0600 or 0660\n";
      return 2;
    }
    opts.socket_mode = static_cast<int>(v);
  }

  if (auto d = parse_duration(flag_value(args, "--limit", "8h"))) opts.default_limit = *d;
  if (auto d = parse_duration(flag_value(args, "--reclaim-window", "5m"))) opts.reclaim.window = *d;
  if (auto d = parse_duration(flag_value(args, "--reclaim-grace", "15m"))) opts.reclaim.grace = *d;
  if (auto d = parse_duration(flag_value(args, "--poll", "1s"))) opts.poll_interval = *d;
  opts.reclaim.util_threshold_pct = std::atoi(flag_value(args, "--idle-threshold", "5").c_str());
  if (has_flag(args, "--no-simulate")) opts.simulate_util = false;
  if (has_flag(args, "--verbose")) set_log_level(LogLevel::Debug);

  auto d = daemon::Daemon::create(std::move(opts), nullptr);
  if (!d) {
    std::cerr << "gq: daemon failed to start\n";
    return 1;
  }
  return d->run();
}

int cmd_run(const std::vector<std::string>& args) {
  // Everything after `--`, or after the last recognised flag, is the command.
  std::vector<std::string> cmd;
  int gpus = 1;
  std::string limit_str, dir;
  bool saw_sep = false;

  for (std::size_t i = 0; i < args.size(); ++i) {
    if (saw_sep) {
      cmd.push_back(args[i]);
      continue;
    }
    const std::string& a = args[i];
    if (a == "--") {
      saw_sep = true;
    } else if ((a == "--gpus" || a == "-g") && i + 1 < args.size()) {
      gpus = std::atoi(args[++i].c_str());
    } else if (a == "--limit" && i + 1 < args.size()) {
      limit_str = args[++i];
    } else if (a == "--dir" && i + 1 < args.size()) {
      dir = args[++i];
    } else if (a == "--state" && i + 1 < args.size()) {
      ++i;  // consumed by socket_for
    } else {
      saw_sep = true;
      cmd.push_back(a);
    }
  }
  if (cmd.empty()) {
    std::cerr << "usage: gq run [--gpus N] [--limit 8h] [--dir PATH] <command>...\n";
    return 2;
  }

  auto conn = connect_or_complain(args);
  if (!conn) return 1;

  if (dir.empty()) {
    char buf[4096];
    if (getcwd(buf, sizeof(buf))) dir = buf;
  }

  json::Value req = json::Value::object();
  req.set("op", json::Value("submit"));
  req.set("user", json::Value(current_user()));
  json::Value carr = json::Value::array();
  for (const auto& c : cmd) carr.push(json::Value(c));
  req.set("cmd", carr);
  req.set("gpus", json::Value(gpus));
  req.set("dir", json::Value(dir));
  // Keeps the connection open so this command streams the job instead of
  // returning a job id — the whole point of `gq run` over `gq submit`.
  req.set("attach", json::Value(true));
  if (!limit_str.empty()) {
    if (auto d = parse_duration(limit_str)) {
      req.set("limit_ms", json::Value(static_cast<int64_t>(d->count())));
    } else {
      std::cerr << "gq: cannot parse --limit " << limit_str << " (try 30m, 8h, 2d)\n";
      return 2;
    }
  }
  if (!conn->send(req)) {
    std::cerr << "gq: could not submit\n";
    return 1;
  }

  TermGuard term;
  signal(SIGWINCH, on_winch);

  int64_t job_id = 0;
  bool started = false;
  int exit_code = 0;
  std::string buf;

  struct pollfd fds[2];
  fds[0] = {conn->fd(), POLLIN, 0};
  fds[1] = {STDIN_FILENO, POLLIN, 0};

  auto emit = [&](const std::string& s) {
    ssize_t ignored = ::write(STDOUT_FILENO, s.data(), s.size());
    (void)ignored;
  };
  auto note = [&](const std::string& s) {
    // Notices go to stderr so piping a job's stdout stays clean.
    const std::string line = s + (term.active ? "\r\n" : "\n");
    ssize_t ignored = ::write(STDERR_FILENO, line.data(), line.size());
    (void)ignored;
  };

  while (true) {
    if (g_winch && started) {
      g_winch = 0;
      int rows, cols;
      winsize_now(&rows, &cols);
      json::Value rz = json::Value::object();
      rz.set("op", json::Value("resize"));
      rz.set("rows", json::Value(rows));
      rz.set("cols", json::Value(cols));
      conn->send(rz);
    }

    const int n = poll(fds, 2, 500);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) break;

    // --- job output and control events ---
    if (fds[0].revents & (POLLIN | POLLHUP)) {
      char tmp[8192];
      const ssize_t got = ::read(conn->fd(), tmp, sizeof(tmp));
      if (got <= 0) {
        note("gq: daemon closed the connection");
        term.restore();
        return 1;
      }
      buf.append(tmp, static_cast<std::size_t>(got));

      while (true) {
        const std::size_t nl = buf.find('\n');
        if (nl == std::string::npos) break;
        const std::string line = buf.substr(0, nl);
        buf.erase(0, nl + 1);
        auto ev = json::parse(line);
        if (!ev) continue;

        const std::string t = (*ev)["t"].as_string();
        if (t == "queued") {
          job_id = (*ev)["job"].as_int();
          std::string msg = "queued · job " + std::to_string(job_id) + " · position " +
                            std::to_string((*ev)["position"].as_int());
          if (ev->contains("eta_ms")) {
            msg += " · est. start " + human_duration((*ev)["eta_ms"].as_int());
          }
          note(msg);
        } else if (t == "started") {
          started = true;
          std::string gpustr;
          if (const auto* arr = (*ev)["gpus"].as_array()) {
            for (std::size_t i = 0; i < arr->size(); ++i) {
              if (i) gpustr += ",";
              gpustr += std::to_string((*arr)[i].as_int());
            }
          }
          note("started · gpu " + gpustr + " · limit " +
               human_duration((*ev)["limit_ms"].as_int()) + " · ctrl-] to detach");
          term.enter_raw();
          g_winch = 1;  // send the real size now that a PTY exists
        } else if (t == "out") {
          emit(base64_decode((*ev)["b64"].as_string()));
        } else if (t == "notice") {
          note("gq: " + (*ev)["msg"].as_string());
        } else if (t == "exit") {
          exit_code = static_cast<int>((*ev)["code"].as_int());
          const std::string state = (*ev)["state"].as_string("done");
          const std::string reason = (*ev)["reason"].as_string();
          term.restore();
          if (state != "done" || exit_code != 0) {
            std::cerr << "gq: job " << (*ev)["job"].as_int() << " " << state;
            if (!reason.empty()) std::cerr << " — " << reason;
            std::cerr << " (exit " << exit_code << ")\n";
          }
          return exit_code;
        } else if (t == "err") {
          term.restore();
          std::cerr << "gq: " << (*ev)["msg"].as_string() << "\n";
          return 1;
        }
      }
    }

    // --- keystrokes ---
    if (fds[1].fd >= 0 && (fds[1].revents & (POLLIN | POLLHUP))) {
      char tmp[1024];
      const ssize_t got = ::read(STDIN_FILENO, tmp, sizeof(tmp));
      if (got <= 0) {
        // stdin is closed or empty — a script, a pipe, CI. Stop watching it,
        // otherwise poll returns immediately forever and this spins a core.
        fds[1].fd = -1;
        continue;
      }
      std::string data(tmp, static_cast<std::size_t>(got));

      if (data.find(kDetachKey) != std::string::npos) {
        term.restore();
        std::cerr << "gq: detached; job " << job_id << " keeps running."
                  << " reattach with `gq attach " << job_id << "`\n";
        return 0;
      }
      if (!started) {
        // Nothing to type at yet. Ctrl-C here means "never mind".
        if (data.find('\x03') != std::string::npos) {
          json::Value k = json::Value::object();
          k.set("op", json::Value("kill"));
          k.set("id", json::Value(job_id));
          k.set("user", json::Value(current_user()));
          conn->send(k);
          term.restore();
          std::cerr << "gq: cancelled job " << job_id << " before it started\n";
          return 130;
        }
        continue;
      }
      json::Value in = json::Value::object();
      in.set("op", json::Value("input"));
      in.set("b64", json::Value(base64_encode(data)));
      conn->send(in);
    }
  }
  term.restore();
  return exit_code;
}

int cmd_attach(const std::vector<std::string>& args) {
  const int64_t id = id_arg(args);
  if (id <= 0) {
    std::cerr << "usage: gq attach <job-id>\n";
    return 2;
  }
  auto conn = connect_or_complain(args);
  if (!conn) return 1;

  json::Value req = json::Value::object();
  req.set("op", json::Value("attach"));
  req.set("id", json::Value(id));
  if (!conn->send(req)) return 1;

  TermGuard term;
  term.enter_raw();
  while (auto ev = conn->recv()) {
    const std::string t = (*ev)["t"].as_string();
    if (t == "out") {
      const std::string data = base64_decode((*ev)["b64"].as_string());
      ssize_t ignored = ::write(STDOUT_FILENO, data.data(), data.size());
      (void)ignored;
    } else if (t == "exit") {
      term.restore();
      return static_cast<int>((*ev)["code"].as_int());
    } else if (t == "err") {
      term.restore();
      std::cerr << "gq: " << (*ev)["msg"].as_string() << "\n";
      return 1;
    } else if (t == "notice") {
      const std::string m = "gq: " + (*ev)["msg"].as_string() + "\r\n";
      ssize_t ignored = ::write(STDERR_FILENO, m.data(), m.size());
      (void)ignored;
    }
  }
  term.restore();
  return 0;
}

int cmd_status(const std::vector<std::string>& args) {
  json::Value req = json::Value::object();
  req.set("op", json::Value("status"));
  auto reply = request(args, req);
  if (!reply) return 1;
  print_status((*reply)["state"], has_flag(args, "--all"));
  return 0;
}

int cmd_queue(const std::vector<std::string>& args) {
  json::Value req = json::Value::object();
  req.set("op", json::Value("status"));
  auto reply = request(args, req);
  if (!reply) return 1;
  print_queue((*reply)["state"]);
  return 0;
}

int cmd_top(const std::vector<std::string>& args) {
  const bool once = has_flag(args, "--once");
  while (true) {
    json::Value req = json::Value::object();
    req.set("op", json::Value("status"));
    auto reply = request(args, req);
    if (!reply) return 1;
    if (!once && stdout_is_tty()) std::cout << "\033[2J\033[H";
    print_status((*reply)["state"], true);
    if (once) return 0;
    std::cout.flush();
    usleep(1000 * 1000);
  }
}

int cmd_kill(const std::vector<std::string>& args) {
  const int64_t id = id_arg(args);
  if (id <= 0) {
    std::cerr << "usage: gq kill <job-id>\n";
    return 2;
  }
  json::Value req = json::Value::object();
  req.set("op", json::Value("kill"));
  req.set("id", json::Value(id));
  req.set("user", json::Value(current_user()));
  if (!request(args, req)) return 1;
  std::cout << "killed job " << id << "\n";
  return 0;
}

int cmd_keep(const std::vector<std::string>& args) {
  const int64_t id = id_arg(args);
  if (id <= 0) {
    std::cerr << "usage: gq keep <job-id>\n";
    return 2;
  }
  json::Value req = json::Value::object();
  req.set("op", json::Value("keep"));
  req.set("id", json::Value(id));
  auto reply = request(args, req);
  if (!reply) return 1;
  std::cout << "job " << id << " will not be reclaimed for the next while\n";
  return 0;
}

int cmd_share(const std::vector<std::string>& args) {
  json::Value req = json::Value::object();
  req.set("op", json::Value("share"));
  auto reply = request(args, req);
  if (!reply) return 1;
  print_share(*reply);
  return 0;
}

int cmd_topo(const std::vector<std::string>& args) {
  json::Value req = json::Value::object();
  req.set("op", json::Value("topo"));
  auto reply = request(args, req);
  if (!reply) return 1;
  std::cout << "backend: " << (*reply)["backend"].as_string() << "\n\n"
            << (*reply)["text"].as_string()
            << "\nX = self   NV = nvlink   PIX = pcie switch   PHB = host bridge   SYS = cross-socket\n"
            << "jobs are placed on the tightest set available, so a 2-GPU job prefers an NV pair.\n";
  return 0;
}

}  // namespace muster::cli
