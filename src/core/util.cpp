#include "muster/util.hpp"

#include <pwd.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>

namespace muster {
namespace {
LogLevel g_level = LogLevel::Info;
}

int64_t to_millis(TimePoint t) {
  if (t.time_since_epoch().count() == 0) return 0;
  return std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch()).count();
}

TimePoint from_millis(int64_t ms) {
  return TimePoint{} + std::chrono::milliseconds(ms);
}

std::string format_duration(Duration d) {
  // A negative duration means clock skew or an unset timestamp; showing
  // "-0.0s" would just look like a bug to whoever is reading `gq top`.
  if (d.count() < 0) d = Duration{0};
  const int64_t total = d.count() / 1000;
  char buf[64];
  if (total < 60) {
    std::snprintf(buf, sizeof(buf), "%.1fs", static_cast<double>(d.count()) / 1000.0);
  } else if (total < 3600) {
    std::snprintf(buf, sizeof(buf), "%lldm %02llds",
                  static_cast<long long>(total / 60), static_cast<long long>(total % 60));
  } else if (total < 86400) {
    std::snprintf(buf, sizeof(buf), "%lldh %02lldm",
                  static_cast<long long>(total / 3600), static_cast<long long>((total % 3600) / 60));
  } else {
    std::snprintf(buf, sizeof(buf), "%lldd %02lldh",
                  static_cast<long long>(total / 86400), static_cast<long long>((total % 86400) / 3600));
  }
  return buf;
}

std::optional<Duration> parse_duration(std::string_view raw) {
  // trim() returns by value, so the result must be held in a real string:
  // binding it to a string_view would leave a view into a dead temporary.
  const std::string s = trim(raw);
  if (s.empty()) return std::nullopt;
  int64_t total_ms = 0;
  std::size_t i = 0;
  bool any = false;
  while (i < s.size()) {
    std::size_t start = i;
    while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '.')) ++i;
    if (start == i) return std::nullopt;
    double value = std::strtod(std::string(s.substr(start, i - start)).c_str(), nullptr);
    if (i >= s.size()) return std::nullopt;  // a bare number is ambiguous; require a unit
    double mult;
    switch (s[i]) {
      case 's': mult = 1000.0; break;
      case 'm': mult = 60.0 * 1000.0; break;
      case 'h': mult = 3600.0 * 1000.0; break;
      case 'd': mult = 86400.0 * 1000.0; break;
      default: return std::nullopt;
    }
    ++i;
    total_ms += static_cast<int64_t>(value * mult);
    any = true;
  }
  if (!any) return std::nullopt;
  return Duration(total_ms);
}

std::string trim(std::string_view s) {
  std::size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

std::vector<std::string> split(std::string_view s, char sep) {
  std::vector<std::string> out;
  std::size_t start = 0;
  while (true) {
    std::size_t pos = s.find(sep, start);
    if (pos == std::string_view::npos) {
      out.emplace_back(s.substr(start));
      return out;
    }
    out.emplace_back(s.substr(start, pos - start));
    start = pos + 1;
  }
}

std::string join(const std::vector<std::string>& parts, std::string_view sep) {
  std::string out;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (i) out += sep;
    out += parts[i];
  }
  return out;
}

bool starts_with(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

std::string current_user() {
  if (const char* u = std::getenv("MUSTER_USER"); u && *u) return u;
  if (const struct passwd* pw = getpwuid(geteuid()); pw && pw->pw_name) return pw->pw_name;
  if (const char* u = std::getenv("USER"); u && *u) return u;
  return "unknown";
}

namespace {
constexpr const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
}  // namespace

std::string base64_encode(std::string_view data) {
  std::string out;
  out.reserve((data.size() + 2) / 3 * 4);
  std::size_t i = 0;
  for (; i + 2 < data.size(); i += 3) {
    const uint32_t n = (static_cast<unsigned char>(data[i]) << 16) |
                       (static_cast<unsigned char>(data[i + 1]) << 8) |
                       static_cast<unsigned char>(data[i + 2]);
    out += kB64[(n >> 18) & 63];
    out += kB64[(n >> 12) & 63];
    out += kB64[(n >> 6) & 63];
    out += kB64[n & 63];
  }
  if (i < data.size()) {
    uint32_t n = static_cast<uint32_t>(static_cast<unsigned char>(data[i])) << 16;
    const bool two = i + 1 < data.size();
    if (two) n |= static_cast<uint32_t>(static_cast<unsigned char>(data[i + 1])) << 8;
    out += kB64[(n >> 18) & 63];
    out += kB64[(n >> 12) & 63];
    out += two ? kB64[(n >> 6) & 63] : '=';
    out += '=';
  }
  return out;
}

std::string base64_decode(std::string_view data) {
  auto value = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  std::string out;
  uint32_t acc = 0;
  int bits = 0;
  for (char c : data) {
    const int v = value(c);
    if (v < 0) continue;  // skip padding and whitespace
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out += static_cast<char>((acc >> bits) & 0xFF);
    }
  }
  return out;
}

std::string state_dir() {
  if (const char* d = std::getenv("MUSTER_STATE_DIR"); d && *d) return d;
  if (const char* x = std::getenv("XDG_STATE_HOME"); x && *x) return std::string(x) + "/muster";
  if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/.local/state/muster";
  return "/tmp/muster";
}

std::string socket_path() { return state_dir() + "/gqd.sock"; }

std::optional<std::string> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return std::nullopt;
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

bool write_file(const std::string& path, std::string_view data) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;
  f.write(data.data(), static_cast<std::streamsize>(data.size()));
  return static_cast<bool>(f);
}

bool make_dirs(const std::string& path) {
  if (path.empty()) return false;
  std::string acc;
  for (const auto& part : split(path, '/')) {
    if (part.empty()) {
      if (acc.empty()) acc = "/";
      continue;
    }
    if (acc.empty()) {
      acc = part;
    } else if (acc == "/") {
      acc += part;
    } else {
      acc += "/" + part;
    }
    if (mkdir(acc.c_str(), 0755) != 0 && errno != EEXIST) return false;
  }
  return true;
}

bool path_exists(const std::string& path) {
  struct stat st{};
  return stat(path.c_str(), &st) == 0;
}

void set_log_level(LogLevel l) { g_level = l; }

void log_msg(LogLevel l, const std::string& msg) {
  if (l < g_level) return;
  const char* tag = "info";
  switch (l) {
    case LogLevel::Debug: tag = "debug"; break;
    case LogLevel::Info: tag = "info"; break;
    case LogLevel::Warn: tag = "warn"; break;
    case LogLevel::Error: tag = "error"; break;
  }
  std::time_t now = std::time(nullptr);
  std::tm tm{};
  localtime_r(&now, &tm);
  char ts[32];
  std::strftime(ts, sizeof(ts), "%H:%M:%S", &tm);
  std::fprintf(stderr, "%s %-5s %s\n", ts, tag, msg.c_str());
}

}  // namespace muster
