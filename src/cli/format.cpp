#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <sstream>

#include "cli.hpp"
#include "muster/util.hpp"

namespace muster::cli {
namespace {

const char* kReset = "\033[0m";
const char* kDim = "\033[2m";
const char* kBold = "\033[1m";
const char* kAmber = "\033[33m";
const char* kGreen = "\033[32m";
const char* kRed = "\033[31m";

// Display width in terminal columns, not bytes. The table uses "—" for empty
// cells, which is three bytes and one column; padding by byte count leaves
// every row with a free GPU visibly misaligned.
std::size_t display_width(const std::string& s) {
  std::size_t n = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0) != 0x80) ++n;  // count leads, skip UTF-8 continuation bytes
  }
  return n;
}

std::string pad(const std::string& s, std::size_t w, bool right = false) {
  const std::size_t width = display_width(s);
  if (width >= w) return s;
  const std::string fill(w - width, ' ');
  return right ? fill + s : s + fill;
}

std::string cmd_of(const json::Value& j, std::size_t max) {
  std::string out;
  if (const auto* arr = j["cmd"].as_array()) {
    for (std::size_t i = 0; i < arr->size(); ++i) {
      if (i) out += " ";
      out += (*arr)[i].as_string();
    }
  }
  if (out.size() > max) out = out.substr(0, max - 1) + "…";
  return out;
}

}  // namespace

bool stdout_is_tty() { return isatty(STDOUT_FILENO) == 1; }

std::string colorize(const std::string& s, const char* code) {
  if (!stdout_is_tty()) return s;
  return std::string(code) + s + kReset;
}

std::string human_duration(int64_t ms) { return format_duration(Duration(ms)); }

void print_status(const json::Value& state, bool wide) {
  const int64_t now = state["now"].as_int();

  std::cout << colorize(pad("GPU", 5) + pad("USER", 12) + pad("JOB", 6) + pad("MEM", 12) +
                            pad("UTIL", 7) + pad("RUNTIME", 11) + "STATE",
                        kDim)
            << "\n";

  const auto* devs = state["devices"].as_array();
  if (devs) {
    for (const auto& d : *devs) {
      const auto& job = d["job"];
      std::ostringstream mem;
      mem << (d["mem_used_mb"].as_int() / 1024) << "/" << (d["mem_total_mb"].as_int() / 1024) << "G";

      std::string user = "—", jobid = "—", runtime = "—", stateStr, util;
      util = std::to_string(d["util_pct"].as_int()) + "%";

      if (!job.is_null()) {
        user = job["user"].as_string();
        jobid = std::to_string(job["id"].as_int());
        // Find the running job entry for runtime and reclamation state.
        if (const auto* running = state["running"].as_array()) {
          for (const auto& rj : *running) {
            if (rj["id"].as_int() != job["id"].as_int()) continue;
            runtime = human_duration(rj["runtime_ms"].as_int());
            const std::string idle = rj["idle"].as_string("active");
            if (idle == "notified") {
              stateStr = colorize("idle — reclaim in " + human_duration(rj["reclaim_in_ms"].as_int()), kRed);
            } else if (idle == "suspected") {
              stateStr = colorize("idle " + human_duration(now - rj["idle_since"].as_int()), kAmber);
            } else {
              stateStr = colorize("running", kGreen);
            }
            if (rj["adopted"].as_bool()) stateStr += colorize(" (adopted)", kDim);
            break;
          }
        }
      } else {
        stateStr = colorize("free", kDim);
      }

      std::cout << pad(std::to_string(d["index"].as_int()), 3, true) << "  "
                << pad(user, 12) << pad(jobid, 6) << pad(mem.str(), 12) << pad(util, 7)
                << pad(runtime, 11) << stateStr << "\n";
    }
  }

  const auto* queued = state["queued"].as_array();
  if (queued && !queued->empty()) {
    std::cout << "\n" << colorize("QUEUE", kBold) << "\n";
    std::cout << colorize(pad("#", 4) + pad("JOB", 6) + pad("USER", 12) + pad("GPU", 5) +
                              pad("WAITING", 11) + pad("STARTS IN", 12) + "COMMAND",
                          kDim)
              << "\n";
    for (const auto& j : *queued) {
      const std::string eta =
          j.contains("eta_ms") ? human_duration(j["eta_ms"].as_int()) : "unknown";
      std::cout << pad(std::to_string(j["position"].as_int()), 4)
                << pad(std::to_string(j["id"].as_int()), 6) << pad(j["user"].as_string(), 12)
                << pad(std::to_string(j["gpus"].as_int()), 5)
                << pad(human_duration(now - j["submitted"].as_int()), 11) << pad(eta, 12)
                << colorize(cmd_of(j, wide ? 200 : 44), kDim) << "\n";
    }
  }

  const auto& res = state["reservation"];
  if (!res.is_null()) {
    std::cout << "\n"
              << colorize("reserved: ", kAmber) << "job " << res["job_id"].as_int() << " ("
              << res["user"].as_string() << ") needs " << res["gpus"].as_int()
              << " GPUs and starts in " << human_duration(res["in_ms"].as_int())
              << colorize(" — smaller jobs may run ahead only if they finish first", kDim) << "\n";
  }

  if (wide) {
    const auto* recent = state["recent"].as_array();
    if (recent && !recent->empty()) {
      std::cout << "\n" << colorize("RECENT", kBold) << "\n";
      for (const auto& j : *recent) {
        std::cout << pad(std::to_string(j["id"].as_int()), 6) << pad(j["user"].as_string(), 12)
                  << pad(human_duration(j["runtime_ms"].as_int()), 11)
                  << pad(j["state"].as_string(), 12) << colorize(j["reason"].as_string(), kDim)
                  << "\n";
      }
    }
  }
}

void print_queue(const json::Value& state) {
  const auto* queued = state["queued"].as_array();
  if (!queued || queued->empty()) {
    std::cout << "queue is empty\n";
    return;
  }
  const int64_t now = state["now"].as_int();
  std::cout << colorize(pad("#", 4) + pad("JOB", 6) + pad("USER", 12) + pad("GPU", 5) +
                            pad("WAITING", 11) + pad("STARTS IN", 12) + "COMMAND",
                        kDim)
            << "\n";
  for (const auto& j : *queued) {
    const std::string eta = j.contains("eta_ms") ? human_duration(j["eta_ms"].as_int()) : "unknown";
    std::cout << pad(std::to_string(j["position"].as_int()), 4)
              << pad(std::to_string(j["id"].as_int()), 6) << pad(j["user"].as_string(), 12)
              << pad(std::to_string(j["gpus"].as_int()), 5)
              << pad(human_duration(now - j["submitted"].as_int()), 11) << pad(eta, 12)
              << cmd_of(j, 60) << "\n";
  }
}

void print_share(const json::Value& reply) {
  const auto* usage = reply["usage"].as_array();
  if (!usage || usage->empty()) {
    std::cout << "no usage recorded yet\n";
    return;
  }
  std::vector<json::Value> rows(usage->begin(), usage->end());
  std::sort(rows.begin(), rows.end(), [](const json::Value& a, const json::Value& b) {
    return a["gpu_seconds"].as_double() > b["gpu_seconds"].as_double();
  });

  double max = 0;
  for (const auto& r : rows) max = std::max(max, r["gpu_seconds"].as_double());
  if (max <= 0) max = 1;

  std::cout << colorize(pad("USER", 14) + pad("GPU-HOURS", 12) + pad("PRIORITY", 10) + "SHARE", kDim)
            << "\n";
  for (const auto& r : rows) {
    const double hours = r["gpu_seconds"].as_double() / 3600.0;
    const int bar = static_cast<int>(r["gpu_seconds"].as_double() / max * 28.0);
    char hbuf[32], pbuf[32];
    std::snprintf(hbuf, sizeof(hbuf), "%.2f", hours);
    std::snprintf(pbuf, sizeof(pbuf), "%.2f", r["priority"].as_double());
    std::cout << pad(r["user"].as_string(), 14) << pad(hbuf, 12) << pad(pbuf, 10)
              << colorize(std::string(static_cast<std::size_t>(std::max(bar, 0)), '#'), kDim) << "\n";
  }
  std::cout << colorize("\nusage decays with a " +
                            human_duration(reply["half_life_ms"].as_int(86400000)) +
                            " half-life; lower usage means higher priority\n",
                        kDim);
}

}  // namespace muster::cli
