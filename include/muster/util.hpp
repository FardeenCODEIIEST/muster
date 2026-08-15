// Small shared helpers: time conversion, duration parsing and formatting,
// string utilities, filesystem paths, and logging.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "muster/core.hpp"

namespace muster {

// Times cross the WAL, the RPC, and the HTTP API as epoch milliseconds, which
// is unambiguous and survives a round trip through JSON's double.
int64_t to_millis(TimePoint t);
TimePoint from_millis(int64_t ms);

// "2d 04h", "41m", "3.2s" — the compact form used in `gq top`.
std::string format_duration(Duration d);
// Accepts "90s", "30m", "8h", "2d", and combinations like "1h30m".
std::optional<Duration> parse_duration(std::string_view s);

std::string trim(std::string_view s);
std::vector<std::string> split(std::string_view s, char sep);
std::string join(const std::vector<std::string>& parts, std::string_view sep);
bool starts_with(std::string_view s, std::string_view prefix);

std::string current_user();

// Job output is arbitrary bytes — a PTY emits escape sequences and can emit
// invalid UTF-8 — so it is base64'd rather than stuffed into a JSON string.
std::string base64_encode(std::string_view data);
std::string base64_decode(std::string_view data);

// Where the daemon keeps its WAL, socket, and cgroup root. Honours
// $MUSTER_STATE_DIR so tests get an isolated directory.
std::string state_dir();
std::string socket_path();

std::optional<std::string> read_file(const std::string& path);
bool write_file(const std::string& path, std::string_view data);
bool make_dirs(const std::string& path);
bool path_exists(const std::string& path);

enum class LogLevel { Debug, Info, Warn, Error };
void set_log_level(LogLevel l);
void log_msg(LogLevel l, const std::string& msg);

inline void log_debug(const std::string& m) { log_msg(LogLevel::Debug, m); }
inline void log_info(const std::string& m) { log_msg(LogLevel::Info, m); }
inline void log_warn(const std::string& m) { log_msg(LogLevel::Warn, m); }
inline void log_error(const std::string& m) { log_msg(LogLevel::Error, m); }

}  // namespace muster
