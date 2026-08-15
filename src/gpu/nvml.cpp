// NVML backend, bound at runtime with dlopen.
//
// Linking against libnvidia-ml would make the binary refuse to start on any
// machine without an NVIDIA driver, including every CI runner and every
// laptop a labmate might try `gq` on. Loading it lazily keeps one binary
// working everywhere and costs about forty lines.
//
// Only functions with trivially stable signatures are used — ints, opaque
// handles, and two structs of fixed-width scalars — because getting a struct
// layout wrong across driver versions is a silent memory bug rather than a
// link error.
#include <dlfcn.h>

#include <cstring>
#include <mutex>

#include "muster/gpu.hpp"
#include "muster/util.hpp"

namespace muster::gpu {
namespace {

using nvmlDevice_t = void*;

struct nvmlMemory_t {
  unsigned long long total;
  unsigned long long free;
  unsigned long long used;
};

struct nvmlUtilization_t {
  unsigned int gpu;
  unsigned int memory;
};

// Values verified against /usr/include/nvml.h.
constexpr int kTopoInternal = 0;
constexpr int kTopoSingle = 10;
constexpr int kTopoMultiple = 20;
constexpr int kTopoHostbridge = 30;
constexpr int kTopoNode = 40;
constexpr int kTopoSystem = 50;

constexpr int kP2PCapsIndexNVLink = 2;
constexpr int kP2PStatusOK = 0;

constexpr int kNameBuf = 64;
constexpr int kUUIDBuf = 80;

struct Api {
  void* handle = nullptr;

  int (*init)() = nullptr;
  int (*shutdown)() = nullptr;
  int (*device_get_count)(unsigned int*) = nullptr;
  int (*device_get_handle)(unsigned int, nvmlDevice_t*) = nullptr;
  int (*device_get_name)(nvmlDevice_t, char*, unsigned int) = nullptr;
  int (*device_get_uuid)(nvmlDevice_t, char*, unsigned int) = nullptr;
  int (*device_get_memory)(nvmlDevice_t, nvmlMemory_t*) = nullptr;
  int (*device_get_util)(nvmlDevice_t, nvmlUtilization_t*) = nullptr;
  int (*device_get_topology)(nvmlDevice_t, nvmlDevice_t, int*) = nullptr;
  int (*device_get_p2p_status)(nvmlDevice_t, nvmlDevice_t, int, int*) = nullptr;
  const char* (*error_string)(int) = nullptr;

  // Tries the versioned symbol first, then the legacy name.
  template <typename F>
  void bind(F* fn, const char* v2, const char* v1) {
    *fn = reinterpret_cast<F>(dlsym(handle, v2));
    if (!*fn && v1) *fn = reinterpret_cast<F>(dlsym(handle, v1));
  }

  bool load() {
    // .so.1 is the versioned runtime name that is always installed; the bare
    // .so only exists with the developer package.
    for (const char* name : {"libnvidia-ml.so.1", "libnvidia-ml.so"}) {
      handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
      if (handle) break;
    }
    if (!handle) return false;

    bind(&init, "nvmlInit_v2", "nvmlInit");
    bind(&shutdown, "nvmlShutdown", nullptr);
    bind(&device_get_count, "nvmlDeviceGetCount_v2", "nvmlDeviceGetCount");
    bind(&device_get_handle, "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex");
    bind(&device_get_name, "nvmlDeviceGetName", nullptr);
    bind(&device_get_uuid, "nvmlDeviceGetUUID", nullptr);
    bind(&device_get_memory, "nvmlDeviceGetMemoryInfo", nullptr);
    bind(&device_get_util, "nvmlDeviceGetUtilizationRates", nullptr);
    bind(&device_get_topology, "nvmlDeviceGetTopologyCommonAncestor", nullptr);
    bind(&device_get_p2p_status, "nvmlDeviceGetP2PStatus", nullptr);
    bind(&error_string, "nvmlErrorString", nullptr);

    // Everything except the two topology probes is required.
    return init && shutdown && device_get_count && device_get_handle &&
           device_get_name && device_get_uuid && device_get_memory && device_get_util;
  }

  std::string strerr(int code) const {
    if (error_string) {
      if (const char* s = error_string(code)) return s;
    }
    return "nvml error " + std::to_string(code);
  }
};

class Nvml final : public Inventory {
 public:
  ~Nvml() override {
    if (api_.shutdown) api_.shutdown();
    if (api_.handle) dlclose(api_.handle);
  }

  bool start() {
    if (!api_.load()) return false;
    if (int rc = api_.init(); rc != 0) {
      log_debug("nvml: init failed: " + api_.strerr(rc));
      return false;
    }
    unsigned int count = 0;
    if (int rc = api_.device_get_count(&count); rc != 0 || count == 0) {
      log_debug("nvml: no devices");
      api_.shutdown();
      return false;
    }
    handles_.resize(count, nullptr);
    for (unsigned int i = 0; i < count; ++i) {
      if (int rc = api_.device_get_handle(i, &handles_[i]); rc != 0) {
        log_warn("nvml: cannot open device " + std::to_string(i) + ": " + api_.strerr(rc));
        api_.shutdown();
        return false;
      }
    }
    cache_static();
    probe_topology();
    return true;
  }

  bool devices(std::vector<Device>* out) override {
    std::vector<Device> devs = base_;
    for (std::size_t i = 0; i < handles_.size(); ++i) {
      nvmlMemory_t mem{};
      if (api_.device_get_memory(handles_[i], &mem) == 0) {
        devs[i].mem_total_mb = static_cast<int>(mem.total / (1024ULL * 1024ULL));
        devs[i].mem_used_mb = static_cast<int>(mem.used / (1024ULL * 1024ULL));
      }
      nvmlUtilization_t util{};
      if (api_.device_get_util(handles_[i], &util) == 0) {
        devs[i].util_pct = static_cast<int>(util.gpu);
      }
    }
    *out = std::move(devs);
    return true;
  }

  const Topology& topology() const override { return topo_; }
  std::string name() const override { return "nvml"; }

 private:
  // Name and UUID never change, so read them once rather than on every poll.
  void cache_static() {
    for (std::size_t i = 0; i < handles_.size(); ++i) {
      Device d;
      d.index = static_cast<int>(i);
      char buf[kUUIDBuf];
      std::memset(buf, 0, sizeof(buf));
      if (api_.device_get_name(handles_[i], buf, kNameBuf) == 0) d.name = buf;
      std::memset(buf, 0, sizeof(buf));
      if (api_.device_get_uuid(handles_[i], buf, kUUIDBuf) == 0) d.uuid = buf;
      base_.push_back(d);
    }
  }

  void probe_topology() {
    const int n = static_cast<int>(handles_.size());
    topo_ = Topology::flat(n);
    if (!api_.device_get_topology) {
      log_debug("nvml: topology probe unavailable, assuming flat fabric");
      return;
    }
    for (int i = 0; i < n; ++i) {
      topo_.dist[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = kLinkSelf;
      for (int k = i + 1; k < n; ++k) {
        int level = kTopoSystem;
        int d = kLinkSYS;
        if (api_.device_get_topology(handles_[static_cast<std::size_t>(i)],
                                     handles_[static_cast<std::size_t>(k)], &level) == 0) {
          d = link_distance_from_nvml_level(level);
        }
        // An NVLink peer beats whatever the PCIe tree says, because that is
        // the link the collective will actually run over.
        if (api_.device_get_p2p_status) {
          int status = -1;
          if (api_.device_get_p2p_status(handles_[static_cast<std::size_t>(i)],
                                         handles_[static_cast<std::size_t>(k)],
                                         kP2PCapsIndexNVLink, &status) == 0 &&
              status == kP2PStatusOK) {
            d = kLinkNVLink;
          }
        }
        topo_.dist[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] = d;
        topo_.dist[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] = d;
      }
    }
  }

  Api api_;
  std::vector<nvmlDevice_t> handles_;
  std::vector<Device> base_;
  Topology topo_;
};

}  // namespace

int link_distance_from_nvml_level(int level) {
  switch (level) {
    case kTopoInternal:
      return kLinkNVLink;  // same board: as close as it gets short of self
    case kTopoSingle:
    case kTopoMultiple:
      return kLinkPIX;
    case kTopoHostbridge:
    case kTopoNode:
      return kLinkPHB;
    case kTopoSystem:
      return kLinkSYS;
    default:
      return kLinkPHB;
  }
}

std::unique_ptr<Inventory> open_nvml() {
  auto inv = std::make_unique<Nvml>();
  if (!inv->start()) return nullptr;
  return inv;
}

}  // namespace muster::gpu
