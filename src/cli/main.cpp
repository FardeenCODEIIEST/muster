// gq — the Muster client, and the daemon, in one binary.
#include <signal.h>

#include <iostream>
#include <string>
#include <vector>

#include "cli.hpp"
#include "muster/util.hpp"

namespace {

const char* kUsage = R"(gq — a queue for the GPUs your lab already owns

usage:
  gq run [options] <command>...   queue a job, then run it as if you had not
  gq status                       what is running and what is waiting
  gq top                          same, refreshing once a second
  gq queue                        just the queue
  gq attach <id>                  reattach to a running job
  gq kill <id>                    stop a job (or cancel a queued one)
  gq keep <id>                    protect a job from idle reclamation
  gq share                        who has used what, and current priority
  gq topo                         the interconnect map placement reasons about
  gq daemon [options]             run the scheduler

run options:
  -g, --gpus N        how many GPUs the job needs        (default 1)
      --limit D       wall-clock limit, e.g. 30m 8h 2d   (default 8h)
      --dir PATH      working directory                  (default: cwd)

daemon options:
      --backend K     auto | nvml | mock                 (default auto)
      --mock-gpus N   devices to fake when backend=mock  (default 8)
      --port P        dashboard port, 0 disables         (default 7010)
      --bind ADDR     dashboard bind address             (default 127.0.0.1)
      --socket-mode M octal mode on the RPC socket        (default 0600)
      --limit D       default job wall-clock limit       (default 8h)
      --reclaim-window D   idle time before notifying    (default 5m)
      --reclaim-grace D    grace after notifying         (default 15m)
      --idle-threshold N   percent utilization counted as working (default 5)
      --state DIR     state directory
      --verbose       debug logging

Inside `gq run`: ctrl-c interrupts the job, ctrl-] detaches and leaves it running.
)";

}  // namespace

int main(int argc, char** argv) {
  // A closed pipe (`gq top | head`) must not take the process down.
  signal(SIGPIPE, SIG_IGN);

  std::vector<std::string> args(argv + 1, argv + argc);
  if (args.empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help") {
    std::cout << kUsage;
    return args.empty() ? 2 : 0;
  }
  if (args[0] == "--version" || args[0] == "version") {
    std::cout << "muster 0.1.0\n";
    return 0;
  }

  const std::string cmd = args[0];
  const std::vector<std::string> rest(args.begin() + 1, args.end());

  using namespace muster::cli;
  if (cmd == "run") return cmd_run(rest);
  if (cmd == "daemon" || cmd == "gqd") return cmd_daemon(rest);
  if (cmd == "status" || cmd == "st") return cmd_status(rest);
  if (cmd == "queue" || cmd == "q") return cmd_queue(rest);
  if (cmd == "top") return cmd_top(rest);
  if (cmd == "attach") return cmd_attach(rest);
  if (cmd == "kill" || cmd == "cancel") return cmd_kill(rest);
  if (cmd == "keep") return cmd_keep(rest);
  if (cmd == "share") return cmd_share(rest);
  if (cmd == "topo") return cmd_topo(rest);

  std::cerr << "gq: unknown command '" << cmd << "'\n\n" << kUsage;
  return 2;
}
