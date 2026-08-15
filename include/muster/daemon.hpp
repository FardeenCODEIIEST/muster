// The daemon: owns state, GPUs, and every running job.
//
// It is deliberately single-node. Most labs have one or two fat boxes, that
// covers the large majority of the pain, and it means none of the distributed
// systems problems have to be solved to ship something useful. When multi-node
// arrives it should be a controller plus thin agents recovering from the WAL —
// not a consensus protocol. At this scale, reaching for Raft is a
// self-inflicted wound.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "muster/core.hpp"
#include "muster/gpu.hpp"
#include "muster/loop.hpp"
#include "muster/reclaim.hpp"
#include "muster/runner.hpp"
#include "muster/sched.hpp"
#include "muster/store.hpp"

namespace muster::daemon {

struct Options {
  std::string state_dir;
  std::string gpu_backend = "auto";
  int mock_gpus = 8;
  int http_port = 7010;  // 0 disables the dashboard; -1 picks an ephemeral port
  // Loopback by default. This dashboard is job control for everyone on the
  // node, so exposing it to the network has to be a deliberate act.
  std::string http_bind = "127.0.0.1";
  // Permission bits on the RPC socket. 0600 keeps the queue private to the
  // user running the daemon, which is right for a personal workstation and
  // wrong for a shared lab box — see "Running it for a whole lab" in the
  // README before widening it.
  int socket_mode = 0600;
  // How long a job gets between SIGTERM and SIGKILL. Long enough for a
  // training loop to write a checkpoint, short enough that `gq kill` still
  // feels immediate.
  Duration kill_grace = std::chrono::seconds(10);
  Duration default_limit = std::chrono::hours(8);
  Duration poll_interval = std::chrono::seconds(1);
  Duration job_retention = std::chrono::hours(72);
  ReclaimConfig reclaim;
  // Drive a mock backend's utilization from what jobs are doing, so a machine
  // with one card (or none) can still demonstrate an eight-GPU node.
  bool simulate_util = true;
};

// A job this daemon is currently supervising.
struct LiveJob {
  int64_t id = 0;
  int pid = 0;
  int master_fd = -1;  // PTY master; -1 for a job re-adopted after a restart
  std::optional<runner::Cgroup> cgroup;
  std::string scrollback;  // recent output, capped, replayed on attach
  bool exited = false;     // output drained; awaiting waitpid
  // Re-adopted from the WAL after a daemon restart. Recorded rather than
  // inferred from master_fd: that fd is also -1 for the ordinary window
  // between a job's output ending and its reaping, which made every finishing
  // job briefly claim it had survived a restart.
  bool adopted = false;
  // Set when SIGTERM has been sent and SIGKILL is pending. The two cannot be
  // issued back to back: a job needs real time to catch the signal and save
  // its work, so escalation happens on a later tick.
  bool terminating = false;
  TimePoint kill_at{};
};

// An RPC client connection.
struct Client {
  int fd = -1;
  std::string inbuf;
  std::string outbuf;
  int64_t streaming_job = 0;   // non-zero for `gq run` / `gq attach`
  bool close_after_flush = false;
};

// An HTTP connection. SSE connections stay open and are pushed to on each tick.
struct HttpConn {
  int fd = -1;
  std::string inbuf;
  std::string outbuf;
  bool sse = false;
  bool close_after_flush = false;
};

class Daemon {
 public:
  static std::unique_ptr<Daemon> create(Options opts, const ClockSource* clock);
  ~Daemon();

  Daemon(const Daemon&) = delete;
  Daemon& operator=(const Daemon&) = delete;

  // Runs until SIGINT/SIGTERM. Returns a process exit code.
  int run();

  // One scheduling/polling/reclamation pass. Exposed so tests can drive the
  // daemon deterministically with a fake clock instead of sleeping.
  void tick();

  Store& store() { return *store_; }
  const sched::Scheduler& scheduler() const { return *sched_; }
  const std::vector<Device>& devices() const { return devices_; }
  int http_port() const { return http_port_actual_; }

  // The full state blob the dashboard and `gq status` both render.
  json::Value state_json() const;

  // Handles one decoded RPC request. client_fd may be -1 for tests, in which
  // case streaming requests are answered without attaching.
  json::Value handle_request(const json::Value& req, int client_fd);

 private:
  Daemon() : reclaim_(ReclaimConfig{}) {}

  bool init(Options opts, const ClockSource* clock);
  bool listen_rpc();
  bool listen_http();

  // --- scheduling and job lifecycle ---
  void poll_devices();
  void schedule_pass();
  bool start_job(Job& j, const std::vector<int>& gpus);
  void enforce_limits();
  void apply_reclaim();
  // Sends SIGTERM and schedules the SIGKILL. Returns without waiting.
  void begin_terminate(int64_t job_id);
  // Escalates any job whose grace has run out.
  void enforce_kill_deadlines();
  void reap_children();
  void finalize_job(Job& j, JobState state, const std::string& reason, int exit_code);
  void recover();
  void simulate_mock_util();

  std::vector<Job> running_jobs() const;
  std::vector<Job> queued_jobs() const;
  sched::UsageFn usage_fn() const;

  // --- RPC ---
  void accept_rpc();
  void on_rpc_readable(int fd);
  void on_rpc_writable(int fd);
  void send_line(Client& c, const json::Value& v);
  void queue_write(int fd, std::string data, bool is_http);
  void close_client(int fd);

  json::Value rpc_submit(const json::Value& req, int client_fd);
  json::Value rpc_status() const;
  json::Value rpc_kill(const json::Value& req);
  json::Value rpc_keep(const json::Value& req);
  json::Value rpc_attach(const json::Value& req, int client_fd);
  json::Value rpc_share() const;
  json::Value rpc_topo() const;
  // Forwards the user's keystrokes into the job's PTY, which is what makes
  // Ctrl-C reach the job through the terminal line discipline instead of
  // being intercepted and translated by the client.
  json::Value rpc_input(const json::Value& req, int client_fd);
  json::Value rpc_resize(const json::Value& req, int client_fd);

  // --- job output plumbing ---
  void on_job_output(int64_t job_id, int fd);
  void broadcast_output(LiveJob& lj, std::string_view chunk);
  void notify_attached(int64_t job_id, const json::Value& event, bool close_after);

  // --- HTTP ---
  void accept_http();
  void on_http_readable(int fd);
  void on_http_writable(int fd);
  void serve_http(HttpConn& c, const std::string& method, const std::string& path);
  void push_sse();
  void close_http(int fd);

  Options opts_;
  const ClockSource* clock_ = nullptr;
  std::unique_ptr<Store> store_;
  std::unique_ptr<gpu::Inventory> inv_;
  std::unique_ptr<sched::Scheduler> sched_;
  ReclaimTracker reclaim_;
  Loop loop_;

  std::vector<Device> devices_;
  std::optional<sched::Reservation> reservation_;

  std::map<int64_t, LiveJob> live_;
  std::map<int, Client> clients_;
  std::map<int, HttpConn> http_;
  std::map<int, int64_t> fd_to_job_;  // PTY master fd -> job id
  // Last CPU-tick reading per job, used only to drive the mock backend.
  std::map<int64_t, uint64_t> last_cpu_ticks_;

  int rpc_listen_fd_ = -1;
  int http_listen_fd_ = -1;
  int http_port_actual_ = 0;
  std::string last_state_hash_;
};

}  // namespace muster::daemon
