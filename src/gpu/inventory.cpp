#include "muster/gpu.hpp"
#include "muster/util.hpp"

namespace muster::gpu {

std::unique_ptr<Inventory> open(const std::string& kind, int mock_count) {
  if (kind.empty() || kind == "auto") {
    if (auto inv = open_nvml()) {
      log_info("gpu: using nvml, " + std::to_string(inv->topology().n) + " device(s)");
      return inv;
    }
    log_info("gpu: no NVIDIA driver found, using mock(" + std::to_string(mock_count) + ")");
    return open_mock(mock_count);
  }
  if (kind == "nvml" || kind == "nvidia") return open_nvml();
  if (kind == "mock") return open_mock(mock_count);
  log_error("gpu: unknown backend '" + kind + "' (want auto, nvml, or mock)");
  return nullptr;
}

}  // namespace muster::gpu
