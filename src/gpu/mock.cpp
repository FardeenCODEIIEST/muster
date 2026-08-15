#include <mutex>

#include "muster/gpu.hpp"

namespace muster::gpu {
namespace {

Topology mock_topology(int n) {
  Topology t = Topology::flat(n);
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < n; ++k) {
      int d;
      if (i == k) {
        d = kLinkSelf;
      } else if ((i ^ 1) == k) {
        d = kLinkNVLink;
      } else if (i / 4 == k / 4) {
        d = kLinkPIX;
      } else if (i / 8 == k / 8) {
        d = kLinkPHB;
      } else {
        d = kLinkSYS;
      }
      t.dist[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] = d;
    }
  }
  return t;
}

// Mock is an in-memory inventory. It is what makes gang scheduling and
// topology-aware placement testable without owning the hardware they matter on.
class Mock final : public Inventory {
 public:
  explicit Mock(int n) : topo_(mock_topology(n)) {
    for (int i = 0; i < n; ++i) {
      Device d;
      d.index = i;
      d.name = "Mock GPU";
      d.uuid = "GPU-mock-" + std::to_string(i);
      d.mem_total_mb = 81920;
      devs_.push_back(d);
    }
  }

  bool devices(std::vector<Device>* out) override {
    std::lock_guard<std::mutex> lock(mu_);
    *out = devs_;
    return true;
  }

  const Topology& topology() const override { return topo_; }

  std::string name() const override {
    return "mock(" + std::to_string(devs_.size()) + ")";
  }

  void set_util(int index, int util_pct, int mem_used_mb) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (index < 0 || index >= static_cast<int>(devs_.size())) return;
    devs_[static_cast<std::size_t>(index)].util_pct = util_pct;
    devs_[static_cast<std::size_t>(index)].mem_used_mb = mem_used_mb;
  }

  bool simulated() const override { return true; }

 private:
  mutable std::mutex mu_;
  std::vector<Device> devs_;
  Topology topo_;
};

}  // namespace

std::unique_ptr<Inventory> open_mock(int n) {
  if (n < 1) n = 1;
  return std::make_unique<Mock>(n);
}

}  // namespace muster::gpu
