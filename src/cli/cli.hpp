// Shared plumbing for the gq command-line client.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "muster/json.hpp"

namespace muster::cli {

// A connection to the daemon's unix socket, speaking newline-delimited JSON.
class Conn {
 public:
  static std::optional<Conn> dial(const std::string& path, std::string* err);
  ~Conn();

  Conn(Conn&& other) noexcept;
  Conn& operator=(Conn&& other) noexcept;
  Conn(const Conn&) = delete;
  Conn& operator=(const Conn&) = delete;

  bool send(const json::Value& v);
  // Reads one complete JSON line, blocking. Returns nullopt on EOF or error.
  std::optional<json::Value> recv();
  int fd() const { return fd_; }

 private:
  Conn() = default;
  int fd_ = -1;
  std::string buf_;
};

// --- formatting (format.cpp) ---

bool stdout_is_tty();
std::string colorize(const std::string& s, const char* code);
std::string human_duration(int64_t ms);

void print_status(const json::Value& state, bool wide);
void print_queue(const json::Value& state);
void print_share(const json::Value& reply);

// --- commands (commands.cpp) ---

int cmd_daemon(const std::vector<std::string>& args);
int cmd_run(const std::vector<std::string>& args);
int cmd_status(const std::vector<std::string>& args);
int cmd_queue(const std::vector<std::string>& args);
int cmd_top(const std::vector<std::string>& args);
int cmd_kill(const std::vector<std::string>& args);
int cmd_keep(const std::vector<std::string>& args);
int cmd_share(const std::vector<std::string>& args);
int cmd_topo(const std::vector<std::string>& args);
int cmd_attach(const std::vector<std::string>& args);

}  // namespace muster::cli
