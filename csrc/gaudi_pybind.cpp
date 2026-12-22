// SPDX-License-Identifier: Apache-2.0
// Thin pybind11 control surface for torch-gaudirt (device registry, shared grt_context_t*
// peer interop, memory/SRAM telemetry, MoE planner query, and GaudiGraph capture/replay).
#if TORCH_GAUDIRT_WITH_DEVICE
#include "gaudi_runtime.hpp"
#else
#include "gaudirt/c_api.h"
#include "gaudirt/c_ops.h"
#include <c10/core/impl/DeviceGuardImplInterface.h>
#endif

#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/record_function.h>
#include <c10/core/CPUAllocator.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

namespace torch_gaudirt {

#if TORCH_GAUDIRT_WITH_DEVICE
void register_comm_bindings(py::module_& m);
#endif
void register_codegen_bindings(py::module_& m);

namespace {

struct GrtStringGuard {
  char* ptr = nullptr;
  ~GrtStringGuard() { grt_profiler_free_string(ptr); }
};

std::string canonical_empty_profiler_json() {
  GrtStringGuard raw;
  if (grt_profiler_empty_report_json(&raw.ptr) != GRT_OK || !raw.ptr) {
    const char* msg = grt_last_error();
    throw std::runtime_error(
        std::string("grt_profiler_empty_report_json failed: ") + (msg ? msg : "unknown"));
  }
  return std::string(raw.ptr);
}

#if TORCH_GAUDIRT_WITH_DEVICE
int resolve_dev(int device_idx) {
  return (device_idx < 0) ? current_device() : device_idx;
}

struct ProfObserverCtx final : public at::ObserverContext {
  int dev = -1;
  uint64_t handle = 0;
};

bool skip_profiler_op_name(const char* name) noexcept {
  if (!name || name[0] == '\0') return true;
  // Filter zero-compute metadata/view ops to keep hardware timelines tight.
  if (std::strncmp(name, "aten::", 6) == 0) {
    const char* s = name + 6;
    if (std::strcmp(s, "empty") == 0 || std::strcmp(s, "empty_strided") == 0 ||
        std::strcmp(s, "view") == 0 || std::strcmp(s, "as_strided") == 0 ||
        std::strcmp(s, "_reshape_alias") == 0 || std::strcmp(s, "reshape") == 0 ||
        std::strcmp(s, "slice") == 0 || std::strcmp(s, "select") == 0 ||
        std::strcmp(s, "unsqueeze") == 0 || std::strcmp(s, "squeeze") == 0 ||
        std::strcmp(s, "narrow") == 0 || std::strcmp(s, "transpose") == 0 ||
        std::strcmp(s, "permute") == 0 || std::strcmp(s, "t") == 0 ||
        std::strcmp(s, "expand") == 0 || std::strcmp(s, "alias") == 0 ||
        std::strcmp(s, "detach") == 0 || std::strcmp(s, "resize_") == 0) {
      return true;
    }
  }
  return false;
}

// Lock order: `g_prof_cb_mu` -> `ContextLease` (`g_ctx_use_mu` shared -> `g_ctx_mu`).
// Thread-local callback registration without `.needsInputs(true)` avoids global process-wide
// `IValue` boxing on CPU threads and matches StreamProfiler's single-threaded owner contract.
std::mutex g_prof_cb_mu;
std::atomic<int> g_prof_enabled_devices{0};
thread_local at::CallbackHandle t_prof_cb_handle = 0;

void update_thread_local_profiler_callback(bool want_installed) {
  if (want_installed && t_prof_cb_handle == 0) {
    auto cb = at::RecordFunctionCallback(
                  [](const at::RecordFunction& fn) -> std::unique_ptr<at::ObserverContext> {
                    if (g_prof_enabled_devices.load(std::memory_order_acquire) <= 0) return nullptr;
                    if (fn.scope() != at::RecordScope::FUNCTION) return nullptr;
                    const char* nm = fn.name();
                    if (skip_profiler_op_name(nm)) return nullptr;
                    const int dev = current_device();
                    ContextLease lease = acquire_context_lease(dev);
                    if (!lease || grt_profiler_is_enabled(lease.get()) == 0) return nullptr;
                    const uint64_t h =
                        grt_profiler_scope_begin(lease.get(), nm, GRT_PROF_OTHER, 0u, 0u, 0u);
                    if (h == 0ull) return nullptr;
                    auto obs = std::make_unique<ProfObserverCtx>();
                    obs->dev = dev;
                    obs->handle = h;
                    return obs;
                  },
                  [](const at::RecordFunction&, at::ObserverContext* raw) {
                    if (!raw) return;
                    auto* obs = static_cast<ProfObserverCtx*>(raw);
                    if (obs->handle != 0ull && obs->dev >= 0) {
                      ContextLease lease = acquire_context_lease(obs->dev);
                      if (lease) {
                        grt_profiler_scope_end(lease.get(), obs->handle);
                      }
                    }
                  })
                  .scopes({at::RecordScope::FUNCTION});
    t_prof_cb_handle = at::addThreadLocalCallback(cb);
  } else if (!want_installed && t_prof_cb_handle != 0) {
    at::removeCallback(t_prof_cb_handle);
    t_prof_cb_handle = 0;
  }
}

void reconcile_profiler_callbacks_after_shutdown() noexcept {
  try {
    std::lock_guard<std::mutex> lk(g_prof_cb_mu);
    int cnt = 0;
    for (int i = 0; i < kMaxGaudiDevices; ++i) {
      ContextLease lease = acquire_context_lease(i);
      if (lease && grt_profiler_is_enabled(lease.get()) != 0) {
        ++cnt;
      }
    }
    g_prof_enabled_devices.store(cnt, std::memory_order_release);
    // Note: PyTorch TLS callback removal only applies to the calling thread; other threads
    // short-circuit immediately on `g_prof_enabled_devices <= 0`.
    update_thread_local_profiler_callback(cnt > 0);
  } catch (...) {
  }
}
#else
constexpr c10::DeviceType kHostGaudiDeviceType = c10::DeviceType::PrivateUse1;
constexpr int kHostMaxGaudiDevices = 8;
thread_local int g_host_current_dev = 0;
thread_local int g_host_forbid_sync_depth = 0;

void host_check_sync_allowed(const char* op_name) {
  if (g_host_forbid_sync_depth > 0) {
    throw std::runtime_error(
        std::string("torch.gaudi.forbid_sync: forbidden host-device synchronization in ") +
        (op_name ? op_name : "unknown"));
  }
}

[[noreturn]] void throw_no_device(const char* op) {
  throw std::runtime_error(std::string(op) +
                           ": torch-gaudirt built with TORCH_GAUDIRT_BUILD_DEVICE=OFF");
}

struct HostGaudiDeviceGuardImpl final : public c10::impl::DeviceGuardImplInterface {
  HostGaudiDeviceGuardImpl() = default;

  c10::DeviceType type() const override {
    return kHostGaudiDeviceType;
  }

  c10::Device exchangeDevice(c10::Device d) const override {
    TORCH_CHECK(d.type() == kHostGaudiDeviceType,
                "HostGaudiDeviceGuardImpl: unexpected device type");
    const int prev = g_host_current_dev;
    if (d.has_index()) {
      const int idx = static_cast<int>(d.index());
      TORCH_CHECK(idx >= 0 && idx < kHostMaxGaudiDevices,
                  "HostGaudiDeviceGuardImpl: device index out of [0, 8)");
      g_host_current_dev = idx;
    }
    return c10::Device(kHostGaudiDeviceType, static_cast<c10::DeviceIndex>(prev));
  }

  c10::Device getDevice() const override {
    return c10::Device(kHostGaudiDeviceType,
                       static_cast<c10::DeviceIndex>(g_host_current_dev));
  }

  void setDevice(c10::Device d) const override {
    TORCH_CHECK(d.type() == kHostGaudiDeviceType,
                "HostGaudiDeviceGuardImpl: unexpected device type");
    if (d.has_index()) {
      const int idx = static_cast<int>(d.index());
      TORCH_CHECK(idx >= 0 && idx < kHostMaxGaudiDevices,
                  "HostGaudiDeviceGuardImpl: device index out of [0, 8)");
      g_host_current_dev = idx;
    }
  }

  void uncheckedSetDevice(c10::Device d) const noexcept override {
    if (d.type() == kHostGaudiDeviceType && d.has_index()) {
      const int idx = static_cast<int>(d.index());
      if (idx >= 0 && idx < kHostMaxGaudiDevices) {
        g_host_current_dev = idx;
      }
    }
  }

  c10::Stream getStream(c10::Device d) const noexcept override {
    const c10::DeviceIndex idx =
        d.has_index() ? d.index() : static_cast<c10::DeviceIndex>(g_host_current_dev);
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(kHostGaudiDeviceType, idx));
  }

  c10::Stream getDefaultStream(c10::Device d) const override {
    return getStream(d);
  }

  c10::Stream getNewStream(c10::Device d, int /*priority*/ = 0) const override {
    return getStream(d);
  }

  c10::Stream exchangeStream(c10::Stream s) const noexcept override {
    return s;
  }

  bool queryStream(const c10::Stream& /*stream*/) const override {
    return true;
  }

  c10::DeviceIndex deviceCount() const noexcept override {
    return 0;
  }

  void synchronizeDevice(const c10::DeviceIndex /*device_index*/) const override {
    host_check_sync_allowed("synchronizeDevice");
  }

  void synchronizeStream(const c10::Stream& /*stream*/) const override {
    host_check_sync_allowed("synchronizeStream");
  }
};

C10_REGISTER_GUARD_IMPL(PrivateUse1, HostGaudiDeviceGuardImpl);
#endif

std::string lower_str(const std::string& s) {
  std::string out = s;
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

struct GaudiHooksInterface final : public at::PrivateUse1HooksInterface {
  bool isBuilt() const override {
#if TORCH_GAUDIRT_WITH_DEVICE
    return true;
#else
    return false;
#endif
  }

  bool isAvailable() const override {
#if TORCH_GAUDIRT_WITH_DEVICE
    return true;
#else
    return false;
#endif
  }

  bool hasPrimaryContext(c10::DeviceIndex device_index) const override {
#if TORCH_GAUDIRT_WITH_DEVICE
    return find_context(static_cast<int>(device_index)) != nullptr;
#else
    (void)device_index;
    return false;
#endif
  }

  void init() const override {}

  c10::DeviceIndex deviceCount() const override {
#if TORCH_GAUDIRT_WITH_DEVICE
    return static_cast<c10::DeviceIndex>(kMaxGaudiDevices);
#else
    return 0;
#endif
  }

  void setCurrentDevice(c10::DeviceIndex device) const override {
#if TORCH_GAUDIRT_WITH_DEVICE
    set_default_device(static_cast<int>(device));
#else
    if (device < 0 || device >= 8) {
      throw std::invalid_argument("device index out of [0, 8)");
    }
    g_host_current_dev = static_cast<int>(device);
#endif
  }

  c10::DeviceIndex getCurrentDevice() const override {
#if TORCH_GAUDIRT_WITH_DEVICE
    return static_cast<c10::DeviceIndex>(current_device());
#else
    return static_cast<c10::DeviceIndex>(g_host_current_dev);
#endif
  }

  c10::DeviceIndex exchangeDevice(c10::DeviceIndex device) const override {
    const c10::DeviceIndex prev = getCurrentDevice();
    if (device >= 0) setCurrentDevice(device);
    return prev;
  }

  c10::DeviceIndex maybeExchangeDevice(c10::DeviceIndex device) const override {
    return exchangeDevice(device);
  }

  bool isPinnedPtr(const void* data) const override {
#if TORCH_GAUDIRT_WITH_DEVICE
    return is_gaudi_pinned_ptr(data);
#else
    (void)data;
    return false;
#endif
  }

  c10::Allocator* getPinnedMemoryAllocator() const override {
#if TORCH_GAUDIRT_WITH_DEVICE
    return get_gaudi_pinned_allocator();
#else
    return c10::GetCPUAllocator();
#endif
  }
};

GaudiHooksInterface g_gaudi_hooks;

}  // namespace

PYBIND11_MODULE(_C, m) {
  if (!at::isPrivateUse1HooksRegistered()) {
    at::RegisterPrivateUse1HooksInterface(&g_gaudi_hooks);
  }
  m.doc() = "torch-gaudirt native PrivateUse1 ('gaudi') extension over GaudiRT L3a libgaudirt_c.so";

#if TORCH_GAUDIRT_WITH_DEVICE
  const uint32_t rt_abi = grt_c_api_version();
  const uint32_t built_abi = GRT_C_API_VERSION;
  if ((rt_abi / 10000u) != (built_abi / 10000u) || rt_abi < built_abi) {
    throw std::runtime_error(
        "torch_gaudirt: incompatible libgaudirt_c.so C-ABI version " +
        std::to_string(rt_abi) + " (extension requires major " +
        std::to_string(built_abi / 10000u) + ", version >= " +
        std::to_string(built_abi) + ")");
  }
  m.def("c_api_version", []() -> uint32_t { return grt_c_api_version(); });
  m.def("has_device_support", []() -> bool { return true; });
  m.def("device_count", []() -> int { return kMaxGaudiDevices; });
  m.def("current_device", &current_device);
  m.def("set_device", &set_default_device, py::arg("device"));
  m.def("init_device", [](int dev) { (void)get_context(resolve_dev(dev)); }, py::arg("device") = -1);
  m.def("synchronize", [](int dev) {
    const int d = resolve_dev(dev);
    check_sync_allowed("synchronize");
    try {
      py::gil_scoped_release nogil;
      synchronize_device(d);
    } catch (const c10::IndexError& e) {
      throw py::index_error(e.what());
    }
  }, py::arg("device") = -1);
  m.def("check_device_errors", [](int dev) {
    const int d = resolve_dev(dev);
    check_sync_allowed("check_device_errors");
    try {
      py::gil_scoped_release nogil;
      check_device_errors(d);
    } catch (const c10::IndexError& e) {
      throw py::index_error(e.what());
    }
  }, py::arg("device") = -1);
  m.def("_push_forbid_sync", &push_forbid_sync);
  m.def("_pop_forbid_sync", &pop_forbid_sync);
  m.def("is_sync_forbidden", &is_sync_forbidden);
  m.def("shutdown", []() {
    // Clear g_devices & drain in-flight ContextLeases BEFORE reconciling callbacks so a
    // concurrent profiler_set_enabled() cannot leak a stale enabled count across shutdown.
    shutdown_all_contexts();
    reconcile_profiler_callbacks_after_shutdown();
  });

  // Zero-copy peer frontend interop (share exact same grt_context_t* with FlashInferGaudi!)
  m.def("grt_context_handle", [](int dev) -> uint64_t {
    grt_context_t* ctx = get_context(resolve_dev(dev));
    return reinterpret_cast<uint64_t>(ctx);
  }, py::arg("device") = -1);

  m.def("borrow_grt_context", [](int dev, uint64_t raw_ptr) {
    borrow_context(resolve_dev(dev), reinterpret_cast<grt_context_t*>(raw_ptr));
    reconcile_profiler_callbacks_after_shutdown();
  }, py::arg("device"), py::arg("grt_handle"));

  m.def("context_id", [](int dev) -> uint64_t {
    grt_context_t* ctx = find_context(resolve_dev(dev));
    return ctx ? grt_context_id(ctx) : 0ull;
  }, py::arg("device") = -1);

  m.def("handle_count", [](int dev) -> uint32_t {
    grt_context_t* ctx = find_context(resolve_dev(dev));
    return ctx ? grt_context_handle_count(ctx) : 0u;
  }, py::arg("device") = -1);

  // Telemetry & submission sequence
  m.def("last_submit_seq", [](int dev) -> uint64_t {
    grt_context_t* ctx = find_context(resolve_dev(dev));
    return ctx ? grt_context_last_submit_seq(ctx) : 0ull;
  }, py::arg("device") = -1);

  m.def("sram_capacity", [](int dev) -> uint64_t {
    return grt_context_sram_capacity(get_context(resolve_dev(dev)));
  }, py::arg("device") = -1);

  m.def("sram_used", [](int dev) -> uint64_t {
    grt_context_t* ctx = find_context(resolve_dev(dev));
    return ctx ? grt_context_sram_used(ctx) : 0ull;
  }, py::arg("device") = -1);

  m.def("sram_code_pool_stats", [](int dev) -> py::dict {
    grt_sram_code_pool_stats_t st{};
    grt_context_t* ctx = find_context(resolve_dev(dev));
    if (ctx) {
      check_grt(grt_context_sram_code_pool_stats(ctx, &st), "grt_context_sram_code_pool_stats");
    }
    py::dict d;
    d["capacity_bytes"] = static_cast<uint64_t>(st.capacity_bytes);
    d["used_bytes"] = static_cast<uint64_t>(st.used_bytes);
    d["peak_bytes"] = static_cast<uint64_t>(st.peak_bytes);
    d["live_unique_kernels"] = static_cast<uint64_t>(st.live_unique_kernels);
    d["live_hbm_spill_count"] = static_cast<uint64_t>(st.live_hbm_spill_count);
    d["live_hbm_spill_bytes"] = static_cast<uint64_t>(st.live_hbm_spill_bytes);
    d["total_hbm_spill_count"] = static_cast<uint64_t>(st.total_hbm_spill_count);
    d["total_hbm_spill_bytes"] = static_cast<uint64_t>(st.total_hbm_spill_bytes);
    d["dedup_hits"] = static_cast<uint64_t>(st.dedup_hits);
    return d;
  }, py::arg("device") = -1);

  m.def("sram_mark", [](int dev) -> uint64_t {
    size_t mark = 0u;
    check_grt(grt_sram_mark(get_context(resolve_dev(dev)), &mark), "grt_sram_mark");
    return static_cast<uint64_t>(mark);
  }, py::arg("device") = -1);

  m.def("sram_restore", [](uint64_t mark, int dev) {
    check_grt(grt_sram_restore(get_context(resolve_dev(dev)), static_cast<size_t>(mark)),
              "grt_sram_restore");
  }, py::arg("mark"), py::arg("device") = -1);

  m.def("prefetch_to_sram", [](const at::Tensor& src, uint64_t alignment) -> at::Tensor {
    const int dev = require_gaudi_device(src, "prefetch_to_sram");
    TORCH_CHECK(src.is_contiguous(), "prefetch_to_sram: source tensor must be contiguous");
    grt_context_t* ctx = get_context(dev);
    const size_t nbytes = tensor_nbytes(src);
    const grt_addr_t src_addr = resolve_tensor_addr(dev, src);
    if (grt_context_is_capturing(ctx) == 1 && src_addr.patch_id == 0u && src_addr.addr != 0ull) {
      pin_addr_for_capture(dev, src_addr.addr);
    }
    uint64_t sram_addr = 0ull;
    {
      py::gil_scoped_release nogil;
      check_grt(
          grt_sram_prefetch(ctx, src_addr, nbytes, static_cast<size_t>(alignment), &sram_addr),
          "grt_sram_prefetch");
    }
    const c10::Device device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(dev));
    auto storage = c10::Storage(
        c10::Storage::use_byte_size_t(),
        nbytes,
        c10::DataPtr(reinterpret_cast<void*>(sram_addr),
                     reinterpret_cast<void*>(sram_addr),
                     [](void*) {},
                     device),
        /*allocator=*/nullptr,
        /*resizable=*/false);
    auto impl = c10::make_intrusive<c10::TensorImpl>(
        std::move(storage),
        c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
        src.dtype());
    impl->set_sizes_and_strides(src.sizes(), src.strides());
    return at::Tensor(std::move(impl));
  }, py::arg("tensor"), py::arg("alignment") = 256ull);

  m.def("memory_allocated", [](int dev) -> uint64_t {
    return memory_allocated(resolve_dev(dev));
  }, py::arg("device") = -1);

  m.def("max_memory_allocated", [](int dev) -> uint64_t {
    return max_memory_allocated(resolve_dev(dev));
  }, py::arg("device") = -1);

  m.def("memory_reserved", [](int dev) -> uint64_t {
    return memory_reserved(resolve_dev(dev));
  }, py::arg("device") = -1);

  m.def("max_memory_reserved", [](int dev) -> uint64_t {
    return max_memory_reserved(resolve_dev(dev));
  }, py::arg("device") = -1);

  m.def("reset_peak_memory_stats", [](int dev) {
    reset_peak_memory_stats(resolve_dev(dev));
  }, py::arg("device") = -1);

  m.def("empty_cache", [](int dev) {
    const int d = resolve_dev(dev);
    py::gil_scoped_release nogil;
    empty_cache(d);
  }, py::arg("device") = -1);

  m.def("mem_get_info", [](int dev) -> std::pair<uint64_t, uint64_t> {
    const int d = resolve_dev(dev);
    py::gil_scoped_release nogil;
    return mem_get_info(d);
  }, py::arg("device") = -1);

  m.def("is_initialized", [](int dev) -> bool {
    return is_device_initialized(dev);
  }, py::arg("device") = -1);

  m.def("is_capturing", [](int dev) -> bool {
    grt_context_t* ctx = find_context(resolve_dev(dev));
    return ctx ? (grt_context_is_capturing(ctx) == 1) : false;
  }, py::arg("device") = -1);

  // Native Host PMMU registration (zero-copy direct TPC PCIe & PDMA access)
  m.def("host_register", [](uint64_t host_ptr, uint64_t nbytes, int dev) -> uint64_t {
    const int d = resolve_dev(dev);
    py::gil_scoped_release nogil;
    return host_register_memory(d, static_cast<uintptr_t>(host_ptr), static_cast<size_t>(nbytes));
  }, py::arg("host_ptr"), py::arg("nbytes"), py::arg("device") = -1);

  m.def("host_unregister", [](uint64_t dev_addr, int dev) {
    const int d = resolve_dev(dev);
    py::gil_scoped_release nogil;
    host_unregister_memory(d, dev_addr);
  }, py::arg("dev_addr"), py::arg("device") = -1);

  m.def("host_mapping_is_hugepage", [](uint64_t dev_addr, int dev) -> bool {
    const int d = resolve_dev(dev);
    return host_mapping_is_hugepage(d, dev_addr);
  }, py::arg("dev_addr"), py::arg("device") = -1);
#else
  m.def("has_device_support", []() -> bool { return false; });
  m.def("device_count", []() -> int { return 0; });
  m.def("current_device", []() -> int { return g_host_current_dev; });
  m.def("set_device", [](int d) {
    if (d < 0 || d >= 8) throw std::invalid_argument("device index out of [0, 8)");
    g_host_current_dev = d;
  }, py::arg("device"));
  m.def("init_device", [](int) { throw_no_device("init_device"); }, py::arg("device") = -1);
  m.def("synchronize", [](int) { host_check_sync_allowed("synchronize"); }, py::arg("device") = -1);
  m.def("check_device_errors", [](int) { host_check_sync_allowed("check_device_errors"); }, py::arg("device") = -1);
  m.def("_push_forbid_sync", []() { ++g_host_forbid_sync_depth; });
  m.def("_pop_forbid_sync", []() { if (g_host_forbid_sync_depth > 0) --g_host_forbid_sync_depth; });
  m.def("is_sync_forbidden", []() -> bool { return g_host_forbid_sync_depth > 0; });
  m.def("shutdown", []() {});
  m.def("grt_context_handle", [](int) -> uint64_t { throw_no_device("grt_context_handle"); }, py::arg("device") = -1);
  m.def("borrow_grt_context", [](int, uint64_t) { throw_no_device("borrow_grt_context"); }, py::arg("device"), py::arg("grt_handle"));
  m.def("context_id", [](int) -> uint64_t { return 0ull; }, py::arg("device") = -1);
  m.def("handle_count", [](int) -> uint32_t { return 0u; }, py::arg("device") = -1);
  m.def("last_submit_seq", [](int) -> uint64_t { return 0ull; }, py::arg("device") = -1);
  m.def("sram_capacity", [](int) -> uint64_t { return grt_default_data_sram_capacity(); }, py::arg("device") = -1);
  m.def("sram_used", [](int) -> uint64_t { return 0ull; }, py::arg("device") = -1);
  m.def("sram_code_pool_stats", [](int) -> py::dict {
    py::dict d;
    d["capacity_bytes"] = 0ull;
    d["used_bytes"] = 0ull;
    d["peak_bytes"] = 0ull;
    d["live_unique_kernels"] = 0ull;
    d["live_hbm_spill_count"] = 0ull;
    d["live_hbm_spill_bytes"] = 0ull;
    d["total_hbm_spill_count"] = 0ull;
    d["total_hbm_spill_bytes"] = 0ull;
    d["dedup_hits"] = 0ull;
    return d;
  }, py::arg("device") = -1);
  m.def("sram_mark", [](int) -> uint64_t { throw_no_device("sram_mark"); }, py::arg("device") = -1);
  m.def("sram_restore", [](uint64_t, int) { throw_no_device("sram_restore"); },
        py::arg("mark"), py::arg("device") = -1);
  m.def("prefetch_to_sram", [](const at::Tensor&, uint64_t) -> at::Tensor {
    throw_no_device("prefetch_to_sram");
  }, py::arg("tensor"), py::arg("alignment") = 256ull);
  m.def("memory_allocated", [](int) -> uint64_t { return 0ull; }, py::arg("device") = -1);
  m.def("max_memory_allocated", [](int) -> uint64_t { return 0ull; }, py::arg("device") = -1);
  m.def("memory_reserved", [](int) -> uint64_t { return 0ull; }, py::arg("device") = -1);
  m.def("max_memory_reserved", [](int) -> uint64_t { return 0ull; }, py::arg("device") = -1);
  m.def("reset_peak_memory_stats", [](int) {}, py::arg("device") = -1);
  m.def("empty_cache", [](int) {}, py::arg("device") = -1);
  m.def("mem_get_info", [](int) -> std::pair<uint64_t, uint64_t> {
    throw_no_device("mem_get_info");
  }, py::arg("device") = -1);
  m.def("is_initialized", [](int) -> bool { return false; }, py::arg("device") = -1);
  m.def("is_capturing", [](int) -> bool { return false; }, py::arg("device") = -1);
  m.def("host_register", [](uint64_t, uint64_t, int) -> uint64_t {
    throw_no_device("host_register");
  }, py::arg("host_ptr"), py::arg("nbytes"), py::arg("device") = -1);
  m.def("host_unregister", [](uint64_t, int) {
    throw_no_device("host_unregister");
  }, py::arg("dev_addr"), py::arg("device") = -1);
  m.def("host_mapping_is_hugepage", [](uint64_t, int) -> bool {
    throw_no_device("host_mapping_is_hugepage");
  }, py::arg("dev_addr"), py::arg("device") = -1);
#endif

  // Pure-host MoE planner query (for caller HBM scratch sizing).
  // sram_capacity_bytes=None defaults to GaudiRT's single-source default data SRAM capacity;
  // explicit 0 means 0 SRAM (pure-HBM plan).
  m.def("moe_plan", [](int num_tokens, int hidden_dim, int inter_dim, int num_experts, int top_k,
                       int local_begin, int local_experts,
                       const std::string& quant_mode, const std::string& scoring_mode,
                       const std::string& act_mode, const std::string& exec_mode,
                       int mme_capacity, bool renormalize, double routed_scale, double clamp_limit,
                       std::optional<int64_t> sram_cap) -> py::dict {
    if (sram_cap.has_value() && *sram_cap < 0) {
      throw std::invalid_argument("moe_plan: sram_capacity_bytes must be >= 0 or None");
    }
    grt_moe_config_t cfg{};
    cfg.num_tokens = static_cast<uint32_t>(num_tokens);
    cfg.hidden_dim = static_cast<uint32_t>(hidden_dim);
    cfg.inter_dim = static_cast<uint32_t>(inter_dim);
    cfg.num_experts = static_cast<uint32_t>(num_experts);
    cfg.top_k = static_cast<uint32_t>(top_k);
    cfg.local_begin = static_cast<uint32_t>(local_begin);
    cfg.local_experts = static_cast<uint32_t>(local_experts);
    const std::string qk = lower_str(quant_mode);
    cfg.quant_mode = (qk == "mxfp4") ? GRT_MOE_QUANT_MXFP4
                                     : ((qk == "bf16" || qk == "bfloat16")
                                            ? GRT_MOE_QUANT_BF16
                                            : GRT_MOE_QUANT_BLOCKFP8_128);
    const std::string sk = lower_str(scoring_mode);
    cfg.scoring_mode = (sk == "sigmoid") ? GRT_MOE_SCORE_SIGMOID
                                         : ((sk == "sqrt_softplus" || sk == "sqrtsoftplus")
                                                ? GRT_MOE_SCORE_SQRT_SOFTPLUS
                                                : GRT_MOE_SCORE_SOFTMAX);
    const std::string ak = lower_str(act_mode);
    cfg.act_mode = (ak == "silu_oai") ? GRT_MOE_ACT_SILU_OAI
                                      : ((ak == "gelu_tanh") ? GRT_MOE_ACT_GELU_TANH
                                                             : GRT_MOE_ACT_SILU);
    const std::string ek = lower_str(exec_mode);
    cfg.exec_mode = (ek == "vpu" || ek == "vpu_streaming")
                        ? GRT_MOE_EXEC_VPU_STREAMING
                        : ((ek == "hybrid_mme" || ek == "mme")
                               ? GRT_MOE_EXEC_HYBRID_MME
                               : GRT_MOE_EXEC_AUTO);
    cfg.mme_capacity = static_cast<uint32_t>(mme_capacity);
    cfg.renormalize = renormalize ? 1u : 0u;
    cfg.routed_scale = static_cast<float>(routed_scale);
    cfg.clamp_limit = static_cast<float>(clamp_limit);
    cfg.out_dtype = GRT_DTYPE_BF16;
    const size_t cap = sram_cap.has_value()
                           ? static_cast<size_t>(*sram_cap)
                           : static_cast<size_t>(grt_default_data_sram_capacity());
    grt_moe_plan_info_t plan{};
    const int32_t rc = grt_moe_plan_compute(&cfg, cap, &plan);
    if (rc != GRT_OK) {
      const char* msg = grt_last_error();
      if (rc == GRT_ERR_INVALID_ARG) {
        throw std::invalid_argument(msg && msg[0] ? msg : "grt_moe_plan_compute: invalid arg");
      }
      throw std::runtime_error(msg && msg[0] ? msg : "grt_moe_plan_compute failed");
    }
    py::dict d;
    d["resolved_mode"] = (plan.resolved_mode == GRT_MOE_EXEC_HYBRID_MME)
                             ? "hybrid_mme" : "vpu_streaming";
    d["fits_in_sram"] = (plan.fits_in_sram != 0u);
    d["uses_split_sram"] = (plan.uses_split_sram != 0u);
    d["workspace_bytes"] = static_cast<uint64_t>(plan.workspace_bytes);
    d["sram_workspace_bytes"] = static_cast<uint64_t>(plan.sram_workspace_bytes);
    return d;
  },
  py::arg("num_tokens"), py::arg("hidden_dim"), py::arg("inter_dim"),
  py::arg("num_experts"), py::arg("top_k"),
  py::arg("local_begin") = 0, py::arg("local_experts") = 0,
  py::arg("quant_mode") = "bf16", py::arg("scoring_mode") = "softmax",
  py::arg("act_mode") = "silu", py::arg("exec_mode") = "auto",
  py::arg("mme_capacity") = 0, py::arg("renormalize") = true,
  py::arg("routed_scale") = 1.0, py::arg("clamp_limit") = 0.0,
  py::arg("sram_capacity_bytes") = py::none());

#if TORCH_GAUDIRT_WITH_DEVICE
  // Outer single-graph capture & replay over libgaudirt_c.so
  m.def("graph_pool_handle", []() -> uint64_t {
    return create_graph_pool_handle();
  });

  m.def("capture_begin", [](int dev, uint64_t pool_id) {
    const int d = resolve_dev(dev);
    clear_capture_params(d);
    check_grt(grt_capture_begin(get_context(d)), "grt_capture_begin");
    try {
      begin_capture_mem_pool(d, pool_id);
    } catch (...) {
      (void)grt_capture_abort(get_context(d));
      throw;
    }
  }, py::arg("device") = -1, py::arg("pool_id") = 0ull);

  m.def("capture_mark_param", [](int dev, const at::Tensor& proto) -> std::tuple<uint64_t, uint64_t, uint32_t, int64_t> {
    const int d = resolve_dev(dev);
    const grt_addr_t p = register_capture_param(d, proto);
    return {p.addr, p.graph_id, p.patch_id, p.patch_offset};
  }, py::arg("device"), py::arg("proto"));

  m.def("capture_param_srf", [](int dev, uint32_t initial_val) -> std::tuple<uint64_t, uint32_t> {
    const int d = resolve_dev(dev);
    grt_patch_slot_t slot{};
    check_grt(grt_capture_param_srf(get_context(d), initial_val, &slot), "grt_capture_param_srf");
    return {slot.graph_id, slot.patch_id};
  }, py::arg("device"), py::arg("initial_val") = 0u);

  m.def("capture_param_edma_bytes", [](int dev, size_t max_bytes) -> std::tuple<uint64_t, uint32_t> {
    const int d = resolve_dev(dev);
    grt_patch_slot_t slot{};
    check_grt(grt_capture_param_edma_bytes(get_context(d), max_bytes, &slot),
              "grt_capture_param_edma_bytes");
    return {slot.graph_id, slot.patch_id};
  }, py::arg("device"), py::arg("max_bytes"));

  m.def("capture_edma_copy_dynamic", [](int dev,
                                        const at::Tensor& dst,
                                        const at::Tensor& src,
                                        std::tuple<uint64_t, uint32_t> slot_tup,
                                        size_t max_bytes) {
    const int d = resolve_dev(dev);
    require_gaudi_device(dst, "capture_edma_copy_dynamic dst", d);
    require_gaudi_device(src, "capture_edma_copy_dynamic src", d);
    TORCH_CHECK(dst.is_contiguous() && src.is_contiguous(),
                "capture_edma_copy_dynamic: dst and src must be contiguous");
    TORCH_CHECK(tensor_nbytes(dst) >= max_bytes && tensor_nbytes(src) >= max_bytes,
                "capture_edma_copy_dynamic: tensor byte capacity < max_bytes");
    grt_context_t* ctx = get_context(d);
    const grt_addr_t da = resolve_tensor_addr(d, dst);
    const grt_addr_t sa = resolve_tensor_addr(d, src);
    if (grt_context_is_capturing(ctx) == 1) {
      if (da.patch_id == 0u) pin_addr_for_capture(d, da.addr);
      if (sa.patch_id == 0u) pin_addr_for_capture(d, sa.addr);
    }
    const grt_patch_slot_t slot{std::get<0>(slot_tup), std::get<1>(slot_tup), 0u};
    check_grt(grt_capture_edma_copy_dynamic(ctx, da, sa, slot, max_bytes),
              "grt_capture_edma_copy_dynamic");
  }, py::arg("device"), py::arg("dst"), py::arg("src"), py::arg("slot"), py::arg("max_bytes"));

  m.def("capture_param_comm_slices", [](int dev,
                                        uint32_t world_size,
                                        const std::vector<int64_t>& max_send_bytes,
                                        const std::optional<std::vector<int64_t>>& max_recv_bytes_opt)
        -> std::tuple<uint64_t, uint32_t> {
    const int d = resolve_dev(dev);
    TORCH_CHECK(world_size >= 2u && world_size <= 8u,
                "capture_param_comm_slices: world_size must be in [2, 8]");
    TORCH_CHECK(max_send_bytes.size() == static_cast<size_t>(world_size),
                "capture_param_comm_slices: max_send_bytes length != world_size");
    std::array<size_t, 8> ms{}, mr{};
    for (uint32_t r = 0u; r < world_size; ++r) {
      TORCH_CHECK(max_send_bytes[r] >= 0, "capture_param_comm_slices: negative max_send_bytes");
      ms[r] = static_cast<size_t>(max_send_bytes[r]);
    }
    const size_t* mr_ptr = nullptr;
    if (max_recv_bytes_opt.has_value()) {
      TORCH_CHECK(max_recv_bytes_opt->size() == static_cast<size_t>(world_size),
                  "capture_param_comm_slices: max_recv_bytes length != world_size");
      for (uint32_t r = 0u; r < world_size; ++r) {
        TORCH_CHECK((*max_recv_bytes_opt)[r] >= 0,
                    "capture_param_comm_slices: negative max_recv_bytes");
        mr[r] = static_cast<size_t>((*max_recv_bytes_opt)[r]);
      }
      mr_ptr = mr.data();
    }
    grt_patch_slot_t slot{};
    check_grt(grt_capture_param_comm_slices(get_context(d), world_size, ms.data(), mr_ptr, &slot),
              "grt_capture_param_comm_slices");
    return {slot.graph_id, slot.patch_id};
  }, py::arg("device"), py::arg("world_size"), py::arg("max_send_bytes"),
     py::arg("max_recv_bytes") = py::none());

  m.def("capture_end", [](int dev) -> uint64_t {
    const int d = resolve_dev(dev);
    flush_capture_ephemerals(d);
    end_capture_mem_pool(d);
    grt_graph_t* g = nullptr;
    const int32_t rc = grt_capture_end(get_context(d), &g);
    clear_capture_params(d);
    check_grt(rc, "grt_capture_end");
    return reinterpret_cast<uint64_t>(g);
  }, py::arg("device") = -1);

  m.def("capture_abort", [](int dev) {
    const int d = resolve_dev(dev);
    end_capture_mem_pool(d);
    clear_capture_params(d);
    if (grt_context_t* ctx = find_context(d)) {
      grt_capture_abort(ctx);
    }
  }, py::arg("device") = -1);

  m.def("graph_set_tensor", [](uint64_t g_ptr,
                               std::tuple<uint64_t, uint64_t, uint32_t, int64_t> param_tup,
                               const at::Tensor& tensor) {
    TORCH_CHECK(g_ptr != 0ull, "graph_set_tensor: null graph");
    TORCH_CHECK(tensor.device().type() == kGaudiDeviceType && tensor.is_contiguous(),
                "graph_set_tensor: tensor must be contiguous on 'gaudi' device");
    grt_addr_t p{std::get<0>(param_tup), std::get<1>(param_tup),
                 std::get<2>(param_tup), std::get<3>(param_tup)};
    const int dev = static_cast<int>(tensor.device().index());
    const uint64_t addr = reinterpret_cast<uint64_t>(tensor.data_ptr());
    void* pin_opaque = nullptr;
    grt_release_fn_t pin_release = nullptr;
    acquire_patch_pin(dev, addr, &pin_opaque, &pin_release);
    const int32_t rc = grt_graph_set_addr_checked_ctx(
        reinterpret_cast<grt_graph_t*>(g_ptr), get_context(dev), p, addr,
        tensor_nbytes(tensor), pin_opaque, pin_release);
    if (rc != GRT_OK && pin_release != nullptr) {
      pin_release(pin_opaque);
    }
    check_grt(rc, "grt_graph_set_addr_checked_ctx");
  });

  m.def("graph_set_srf", [](uint64_t g_ptr, std::tuple<uint64_t, uint32_t> slot_tup, uint32_t val) {
    TORCH_CHECK(g_ptr != 0ull, "graph_set_srf: null graph");
    const grt_patch_slot_t slot{std::get<0>(slot_tup), std::get<1>(slot_tup), 0u};
    check_grt(grt_graph_set_srf(reinterpret_cast<grt_graph_t*>(g_ptr), slot, val),
              "grt_graph_set_srf");
  }, py::arg("graph_handle"), py::arg("slot"), py::arg("value"));

  m.def("graph_set_edma_bytes", [](uint64_t g_ptr, std::tuple<uint64_t, uint32_t> slot_tup, size_t actual_bytes) {
    TORCH_CHECK(g_ptr != 0ull, "graph_set_edma_bytes: null graph");
    const grt_patch_slot_t slot{std::get<0>(slot_tup), std::get<1>(slot_tup), 0u};
    check_grt(grt_graph_set_edma_bytes(reinterpret_cast<grt_graph_t*>(g_ptr), slot, actual_bytes),
              "grt_graph_set_edma_bytes");
  }, py::arg("graph_handle"), py::arg("slot"), py::arg("actual_bytes"));

  m.def("graph_set_comm_slices", [](uint64_t g_ptr,
                                    std::tuple<uint64_t, uint32_t> slot_tup,
                                    const std::vector<int64_t>& send_bytes,
                                    const std::optional<std::vector<int64_t>>& recv_bytes_opt) {
    TORCH_CHECK(g_ptr != 0ull, "graph_set_comm_slices: null graph");
    TORCH_CHECK(send_bytes.size() >= 2u && send_bytes.size() <= 8u,
                "graph_set_comm_slices: send_bytes length must be in [2, 8]");
    std::array<size_t, 8> sb{}, rb{};
    for (size_t r = 0u; r < send_bytes.size(); ++r) {
      TORCH_CHECK(send_bytes[r] >= 0, "graph_set_comm_slices: negative send_bytes");
      sb[r] = static_cast<size_t>(send_bytes[r]);
    }
    const size_t* rb_ptr = nullptr;
    if (recv_bytes_opt.has_value()) {
      TORCH_CHECK(recv_bytes_opt->size() == send_bytes.size(),
                  "graph_set_comm_slices: recv_bytes length mismatch");
      for (size_t r = 0u; r < recv_bytes_opt->size(); ++r) {
        TORCH_CHECK((*recv_bytes_opt)[r] >= 0, "graph_set_comm_slices: negative recv_bytes");
        rb[r] = static_cast<size_t>((*recv_bytes_opt)[r]);
      }
      rb_ptr = rb.data();
    }
    const grt_patch_slot_t slot{std::get<0>(slot_tup), std::get<1>(slot_tup), 0u};
    check_grt(grt_graph_set_comm_slices(
                  reinterpret_cast<grt_graph_t*>(g_ptr), slot, sb.data(), rb_ptr),
              "grt_graph_set_comm_slices");
  }, py::arg("graph_handle"), py::arg("slot"), py::arg("send_bytes"),
     py::arg("recv_bytes") = py::none());

  m.def("graph_launch", [](int dev, uint64_t g_ptr) {
    TORCH_CHECK(g_ptr != 0ull, "graph_launch: null graph");
    grt_context_t* ctx = get_context(resolve_dev(dev));
    ScopedProfScope prof_guard(ctx, "graph::replay", GRT_PROF_GRAPH);
    check_grt(
        grt_graph_launch(ctx, reinterpret_cast<grt_graph_t*>(g_ptr)),
        "grt_graph_launch");
  }, py::arg("device"), py::arg("graph_handle"));

  m.def("graph_stats", [](uint64_t g_ptr) -> py::dict {
    TORCH_CHECK(g_ptr != 0ull, "graph_stats: null graph");
    grt_graph_stats_t st{};
    check_grt(grt_graph_stats(reinterpret_cast<grt_graph_t*>(g_ptr), &st), "grt_graph_stats");
    grt_graph_sram_promotion_stats_t ps{};
    check_grt(grt_graph_sram_promotion_stats(reinterpret_cast<grt_graph_t*>(g_ptr), &ps),
              "grt_graph_sram_promotion_stats");
    grt_graph_fusion_stats_t fs{};
    check_grt(grt_graph_fusion_stats(reinterpret_cast<grt_graph_t*>(g_ptr), &fs),
              "grt_graph_fusion_stats");
    py::dict d;
    d["num_mme_ops"] = st.num_mme_ops;
    d["num_tpc_ops"] = st.num_tpc_ops;
    d["num_edma_ops"] = st.num_edma_ops;
    d["num_virtual_sob_waits"] = st.num_virtual_sob_waits;
    d["immutable_blob_bytes"] = st.immutable_blob_bytes;
    d["patched_blob_bytes"] = st.patched_blob_bytes;
    d["peak_capture_sram_bytes"] = st.peak_capture_sram_bytes;
    d["promoted_ephemeral_count"] = ps.promoted_count;
    d["promoted_hbm_bytes_saved"] = ps.hbm_bytes_saved;
    d["promoted_peak_sram_bytes"] = ps.peak_sram_bytes;
    d["fused_tpc_clusters"] = fs.fused_tpc_clusters;
    d["fused_tpc_ops_eliminated"] = fs.fused_tpc_ops_eliminated;
    return d;
  });

  m.def("graph_destroy", [](uint64_t g_ptr) {
    if (g_ptr != 0ull) {
      grt_graph_destroy(reinterpret_cast<grt_graph_t*>(g_ptr));
    }
  });

  m.def("profiler_set_enabled", [](int dev, bool enabled) {
    const int d = resolve_dev(dev);
    int32_t rc = GRT_OK;
    {
      std::lock_guard<std::mutex> lk(g_prof_cb_mu);
      ContextLease lease = enabled ? acquire_or_create_context_lease(d) : acquire_context_lease(d);
      if (lease) {
        const bool was = (grt_profiler_is_enabled(lease.get()) != 0);
        rc = grt_profiler_set_enabled(lease.get(), enabled ? 1u : 0u);
        const bool now_on = (grt_profiler_is_enabled(lease.get()) != 0);
        if (now_on != was) {
          int cur = g_prof_enabled_devices.load(std::memory_order_relaxed) + (now_on ? 1 : -1);
          if (cur < 0) cur = 0;
          g_prof_enabled_devices.store(cur, std::memory_order_release);
        }
      }
      const bool any_on = (g_prof_enabled_devices.load(std::memory_order_acquire) > 0);
      update_thread_local_profiler_callback(any_on);
    }
    check_grt(rc, "grt_profiler_set_enabled");
  }, py::arg("device") = -1, py::arg("enabled") = true);

  m.def("profiler_any_enabled", []() -> bool {
    return g_prof_enabled_devices.load(std::memory_order_acquire) > 0;
  });

  m.def("profiler_is_enabled", [](int dev) -> bool {
    if (g_prof_enabled_devices.load(std::memory_order_acquire) <= 0) return false;
    const int d = resolve_dev(dev);
    ContextLease lease = acquire_context_lease(d);
    return lease && grt_profiler_is_enabled(lease.get()) != 0;
  }, py::arg("device") = -1);

  m.def("profiler_reset", [](int dev) {
    const int d = resolve_dev(dev);
    ContextLease lease = acquire_context_lease(d);
    if (lease) {
      check_grt(grt_profiler_reset(lease.get()), "grt_profiler_reset");
    }
  }, py::arg("device") = -1);

  m.def("profiler_scope_begin", [](int dev, const std::string& name, uint32_t category,
                                   uint64_t flops, uint64_t hbm_bytes, uint64_t comm_bytes) -> uint64_t {
    if (g_prof_enabled_devices.load(std::memory_order_acquire) <= 0) return 0ull;
    const int d = resolve_dev(dev);
    ContextLease lease = acquire_context_lease(d);
    if (!lease || grt_profiler_is_enabled(lease.get()) == 0) return 0ull;
    return grt_profiler_scope_begin(lease.get(), name.c_str(), category, flops, hbm_bytes, comm_bytes);
  }, py::arg("device") = -1, py::arg("name") = "", py::arg("category") = 0u,
     py::arg("flops") = 0ull, py::arg("hbm_bytes") = 0ull, py::arg("comm_bytes") = 0ull);

  m.def("profiler_scope_end", [](int dev, uint64_t handle) {
    if (handle == 0ull) return;
    const int d = resolve_dev(dev);
    ContextLease lease = acquire_context_lease(d);
    if (lease) {
      grt_profiler_scope_end(lease.get(), handle);
    }
  }, py::arg("device") = -1, py::arg("handle") = 0ull);

  m.def("profiler_export_json", [](int dev) -> std::string {
    const int d = resolve_dev(dev);
    ContextLease lease = acquire_context_lease(d);
    if (!lease) {
      return canonical_empty_profiler_json();
    }
    GrtStringGuard raw;
    check_grt(grt_profiler_export_json(lease.get(), &raw.ptr), "grt_profiler_export_json");
    return raw.ptr ? std::string(raw.ptr) : canonical_empty_profiler_json();
  }, py::arg("device") = -1);

  register_comm_bindings(m);
#else
  m.def("profiler_set_enabled", [](int, bool) { throw_no_device("profiler_set_enabled"); }, py::arg("device") = -1, py::arg("enabled") = true);
  m.def("profiler_any_enabled", []() -> bool { return false; });
  m.def("profiler_is_enabled", [](int) -> bool { return false; }, py::arg("device") = -1);
  m.def("profiler_reset", [](int) {}, py::arg("device") = -1);
  m.def("profiler_scope_begin", [](int, const std::string&, uint32_t, uint64_t, uint64_t, uint64_t) -> uint64_t { return 0ull; },
        py::arg("device") = -1, py::arg("name") = "", py::arg("category") = 0u,
        py::arg("flops") = 0ull, py::arg("hbm_bytes") = 0ull, py::arg("comm_bytes") = 0ull);
  m.def("profiler_scope_end", [](int, uint64_t) {}, py::arg("device") = -1, py::arg("handle") = 0ull);
  m.def("profiler_export_json", [](int) -> std::string { return canonical_empty_profiler_json(); }, py::arg("device") = -1);
  m.def("graph_pool_handle", []() -> uint64_t {
    static std::atomic<uint64_t> host_pool_id{1ull};
    return host_pool_id.fetch_add(1ull, std::memory_order_relaxed);
  });
  m.def("capture_begin", [](int, uint64_t) { throw_no_device("capture_begin"); }, py::arg("device") = -1, py::arg("pool_id") = 0ull);
  m.def("capture_mark_param", [](int, const at::Tensor&) -> std::tuple<uint64_t, uint64_t, uint32_t, int64_t> {
    throw_no_device("capture_mark_param");
  });
  m.def("capture_param_srf", [](int, uint32_t) -> std::tuple<uint64_t, uint32_t> {
    throw_no_device("capture_param_srf");
  }, py::arg("device"), py::arg("initial_val") = 0u);
  m.def("capture_param_edma_bytes", [](int, size_t) -> std::tuple<uint64_t, uint32_t> {
    throw_no_device("capture_param_edma_bytes");
  }, py::arg("device"), py::arg("max_bytes"));
  m.def("capture_edma_copy_dynamic", [](int, const at::Tensor&, const at::Tensor&,
                                        std::tuple<uint64_t, uint32_t>, size_t) {
    throw_no_device("capture_edma_copy_dynamic");
  });
  m.def("capture_param_comm_slices", [](int, uint32_t, const std::vector<int64_t>&,
                                        const std::optional<std::vector<int64_t>>&) -> std::tuple<uint64_t, uint32_t> {
    throw_no_device("capture_param_comm_slices");
  }, py::arg("device"), py::arg("world_size"), py::arg("max_send_counts"),
     py::arg("max_recv_counts") = py::none());
  m.def("capture_end", [](int) -> uint64_t { throw_no_device("capture_end"); }, py::arg("device") = -1);
  m.def("capture_abort", [](int) {}, py::arg("device") = -1);
  m.def("graph_set_tensor", [](uint64_t, std::tuple<uint64_t, uint64_t, uint32_t, int64_t>, const at::Tensor&) {
    throw_no_device("graph_set_tensor");
  });
  m.def("graph_set_srf", [](uint64_t, std::tuple<uint64_t, uint32_t>, uint32_t) {
    throw_no_device("graph_set_srf");
  });
  m.def("graph_set_edma_bytes", [](uint64_t, std::tuple<uint64_t, uint32_t>, size_t) {
    throw_no_device("graph_set_edma_bytes");
  });
  m.def("graph_set_comm_slices", [](uint64_t, std::tuple<uint64_t, uint32_t>,
                                    const std::vector<int64_t>&,
                                    const std::optional<std::vector<int64_t>>&) {
    throw_no_device("graph_set_comm_slices");
  }, py::arg("graph_handle"), py::arg("slot"), py::arg("send_counts"),
     py::arg("recv_counts") = py::none());
  m.def("graph_launch", [](int, uint64_t) { throw_no_device("graph_launch"); });
  m.def("graph_stats", [](uint64_t) -> py::dict { throw_no_device("graph_stats"); });
  m.def("graph_destroy", [](uint64_t) {});
  m.def("event_record_compute", [](int) -> uint64_t { throw_no_device("event_record_compute"); }, py::arg("device") = -1);
  m.def("stream_wait_event", [](int, uint64_t) { throw_no_device("stream_wait_event"); });
  m.def("event_sync", [](uint64_t) { throw_no_device("event_sync"); });
  m.def("event_query", [](uint64_t) -> bool { throw_no_device("event_query"); });
  m.def("event_destroy", [](uint64_t) {});
  m.def("comm_create", [](int, int, int, py::object) { throw_no_device("comm_create"); });
  m.def("create_process_group_gaudi",
        [](py::object, int, int, int) { throw_no_device("create_process_group_gaudi"); },
        py::arg("store"), py::arg("rank"), py::arg("size"), py::arg("device") = -1);
#endif
  register_codegen_bindings(m);
}

}  // namespace torch_gaudirt
