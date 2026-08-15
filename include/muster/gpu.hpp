// GPU inventory backends behind one interface, so the scheduler can be
// developed and tested on a machine with no NVIDIA hardware — or with one
// card, when the interesting scheduling cases need eight.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "muster/core.hpp"

namespace muster::gpu {

class Inventory {
 public:
  virtual ~Inventory() = default;

  // Current per-device state. Called once a second by the daemon's poller, so
  // it must be cheap and must never block indefinitely.
  virtual bool devices(std::vector<Device>* out) = 0;
  // Interconnect distance matrix. Fixed for the lifetime of the backend.
  virtual const Topology& topology() const = 0;
  virtual std::string name() const = 0;

  // Non-null when this backend's readings can be driven directly. The daemon
  // uses it to make the mock reflect what jobs are actually doing, so a laptop
  // with one card can still demo an eight-GPU node.
  virtual void set_util(int index, int util_pct, int mem_used_mb) { (void)index; (void)util_pct; (void)mem_used_mb; }
  virtual bool simulated() const { return false; }
};

// Backend selection. "auto" prefers real hardware and falls back to a mock so
// the daemon always starts. Returns nullptr only for an unknown kind.
std::unique_ptr<Inventory> open(const std::string& kind, int mock_count);

// Builds n fake devices with a plausible multi-GPU fabric: adjacent even/odd
// pairs are NVLinked, groups of four share a PCIe switch, groups of eight
// share a host bridge, and anything wider crosses sockets.
std::unique_ptr<Inventory> open_mock(int n);

// Real hardware via NVML, loaded with dlopen. Returns nullptr when no driver
// is present.
std::unique_ptr<Inventory> open_nvml();

// Maps an NVML topology level onto our distance scale. Exposed for tests.
int link_distance_from_nvml_level(int level);

}  // namespace muster::gpu
