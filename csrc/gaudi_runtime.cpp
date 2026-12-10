// SPDX-License-Identifier: Apache-2.0
// Per-device shared GaudiRT L3a (`grt_context_t*`) registry, PrivateUse1 DeviceGuardImpl,
// and async-deferred HBM c10::Allocator.
#include "gaudi_runtime.hpp"

#include <cstdlib>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace torch_gaudirt {

namespace {

struct CaptureParamRange {
  uint64_t base_addr = 0;
  size_t size = 0;
  grt_addr_t param{};
};

struct DeviceSlot {
  grt_context_t* ctx = nullptr;
  std::vector<CaptureParamRange> capture_params;
};

std::mutex g_ctx_mu;
std::unordered_map<int, DeviceSlot> g_devices;
thread_local int g_current_device = []() {
  if (const char* env = std::getenv("TORCH_GAUDIRT_DEFAULT_DEVICE")) {
    const int v = std::atoi(env);
    if (v >= 0 && v < kMaxGaudiDevices) return v;
  }
  return 0;
}();

const char* env_or_empty(const char* name) noexcept {
  const char* v = std::getenv(name);
  return v ? v : "";
}

void gaudi_buffer_deleter(void* opaque) {
  if (opaque) {
    grt_buffer_free(static_cast<grt_buffer_t*>(opaque));
  }
}

class GaudiAllocator final : public c10::Allocator {
 public:
  c10::DataPtr allocate(size_t n) override {
    const int dev = current_device();
    const c10::Device device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(dev));
    if (n == 0u) {
      return c10::DataPtr(nullptr, nullptr, nullptr, device);
    }
    grt_context_t* ctx = get_context(dev);
    grt_buffer_t* buf = nullptr;
    check_grt(grt_buffer_alloc(ctx, n, &buf), "grt_buffer_alloc");
    void* ptr = reinterpret_cast<void*>(grt_buffer_addr(buf));
    return c10::DataPtr(ptr, buf, &gaudi_buffer_deleter, device);
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return &gaudi_buffer_deleter;
  }

  void copy_data(void* dest, const void* src, std::size_t count) const override {
    if (count == 0u || dest == src) return;
    grt_context_t* ctx = get_context(current_device());
    check_grt(
        grt_copy_d2d(ctx, reinterpret_cast<uint64_t>(dest),
                     reinterpret_cast<uint64_t>(src), count),
        "GaudiAllocator::copy_data");
  }
};

GaudiAllocator g_gaudi_allocator;

struct GaudiDeviceGuardImpl final : public c10::impl::DeviceGuardImplInterface {
  GaudiDeviceGuardImpl() = default;

  c10::DeviceType type() const override {
    return kGaudiDeviceType;
  }

  c10::Device exchangeDevice(c10::Device d) const override {
    TORCH_CHECK(d.type() == kGaudiDeviceType, "GaudiDeviceGuardImpl: unexpected device type");
    const int prev = current_device();
    if (d.has_index()) {
      set_current_device(static_cast<int>(d.index()));
    }
    return c10::Device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(prev));
  }

  c10::Device getDevice() const override {
    return c10::Device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(current_device()));
  }

  void setDevice(c10::Device d) const override {
    TORCH_CHECK(d.type() == kGaudiDeviceType, "GaudiDeviceGuardImpl: unexpected device type");
    if (d.has_index()) {
      set_current_device(static_cast<int>(d.index()));
    }
  }

  void uncheckedSetDevice(c10::Device d) const noexcept override {
    if (d.type() == kGaudiDeviceType && d.has_index()) {
      const int idx = static_cast<int>(d.index());
      if (idx >= 0 && idx < kMaxGaudiDevices) {
        g_current_device = idx;
      }
    }
  }

  c10::Stream getStream(c10::Device d) const noexcept override {
    const c10::DeviceIndex idx =
        d.has_index() ? d.index() : static_cast<c10::DeviceIndex>(current_device());
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(kGaudiDeviceType, idx));
  }

  c10::Stream getDefaultStream(c10::Device d) const override {
    return getStream(d);
  }

  c10::Stream exchangeStream(c10::Stream s) const noexcept override {
    return s;
  }

  c10::DeviceIndex deviceCount() const noexcept override {
    return static_cast<c10::DeviceIndex>(kMaxGaudiDevices);
  }

  void synchronizeDevice(const c10::DeviceIndex device_index) const override {
    torch_gaudirt::synchronize_device(static_cast<int>(device_index));
  }

  void synchronizeStream(const c10::Stream& stream) const override {
    torch_gaudirt::synchronize_device(static_cast<int>(stream.device_index()));
  }
};

}  // namespace

REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_gaudi_allocator);
C10_REGISTER_GUARD_IMPL(PrivateUse1, GaudiDeviceGuardImpl);

c10::Allocator* get_gaudi_allocator() {
  return &g_gaudi_allocator;
}

void check_grt(int32_t rc, const char* what) {
  if (rc == GRT_OK) return;
  const char* msg = grt_last_error();
  std::ostringstream oss;
  oss << what << ": " << (msg && msg[0] != '\0' ? msg : "GaudiRT error");
  if (rc == GRT_ERR_INVALID_ARG) {
    throw std::invalid_argument(oss.str());
  }
  throw std::runtime_error(oss.str());
}

int current_device() noexcept {
  return g_current_device;
}

void set_current_device(int device_idx) {
  TORCH_CHECK(device_idx >= 0 && device_idx < kMaxGaudiDevices,
              "torch_gaudirt: device index ", device_idx, " out of [0, ", kMaxGaudiDevices, ")");
  g_current_device = device_idx;
}

grt_context_t* find_context(int device_idx) {
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto it = g_devices.find(device_idx);
  return (it != g_devices.end()) ? it->second.ctx : nullptr;
}

grt_context_t* get_context(int device_idx) {
  TORCH_CHECK(device_idx >= 0 && device_idx < kMaxGaudiDevices,
              "torch_gaudirt: device index ", device_idx, " out of range");
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto& slot = g_devices[device_idx];
  if (!slot.ctx) {
    grt_context_t* raw = nullptr;
    check_grt(
        grt_context_create(static_cast<uint32_t>(device_idx),
                           env_or_empty("GAUDIRT_AOT_DIR"),
                           env_or_empty("GAUDIRT_INCLUDE_DIR"),
                           env_or_empty("GAUDIRT_CACHE_DIR"),
                           &raw),
        "grt_context_create");
    slot.ctx = raw;
  }
  return slot.ctx;
}

void borrow_context(int device_idx, grt_context_t* external_ctx) {
  TORCH_CHECK(device_idx >= 0 && device_idx < kMaxGaudiDevices,
              "torch_gaudirt: device index ", device_idx, " out of range");
  TORCH_CHECK(external_ctx != nullptr, "torch_gaudirt: null external grt_context_t*");
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto& slot = g_devices[device_idx];
  if (slot.ctx) {
    if (grt_context_id(slot.ctx) == grt_context_id(external_ctx)) {
      return;
    }
    TORCH_CHECK(false,
                "torch_gaudirt: device ", device_idx,
                " already has a different active native GaudiRT context");
  }
  grt_context_t* retained = nullptr;
  check_grt(grt_context_retain(external_ctx, &retained), "grt_context_retain");
  slot.ctx = retained;
}

void shutdown_all_contexts() {
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  for (auto& kv : g_devices) {
    kv.second.capture_params.clear();
    if (kv.second.ctx) {
      grt_context_destroy(kv.second.ctx);
      kv.second.ctx = nullptr;
    }
  }
  g_devices.clear();
}

void synchronize_device(int device_idx) {
  if (grt_context_t* ctx = find_context(device_idx)) {
    check_grt(grt_context_sync(ctx), "grt_context_sync");
  }
}

grt_addr_t register_capture_param(int device_idx, const at::Tensor& proto) {
  require_gaudi_device(proto, "proto", device_idx);
  TORCH_CHECK(proto.is_contiguous(), "register_capture_param: proto tensor must be contiguous");
  grt_context_t* ctx = get_context(device_idx);
  const uint64_t base = reinterpret_cast<uint64_t>(proto.data_ptr());
  const size_t nbytes = tensor_nbytes(proto);
  TORCH_CHECK(base != 0ull && nbytes > 0u, "register_capture_param: empty or null proto tensor");

  grt_addr_t param{};
  check_grt(grt_capture_param_addr(ctx, base, &param), "grt_capture_param_addr");

  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto& vec = g_devices[device_idx].capture_params;
  // Ensure distinct prototype ranges don't silently shadow each other during capture.
  for (const auto& existing : vec) {
    const uint64_t e0 = existing.base_addr;
    const uint64_t e1 = e0 + existing.size;
    const uint64_t n1 = base + nbytes;
    TORCH_CHECK(!(base < e1 && e0 < n1),
                "register_capture_param: prototype tensor overlaps an already-registered graph parameter");
  }
  vec.push_back(CaptureParamRange{base, nbytes, param});
  return param;
}

void clear_capture_params(int device_idx) {
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto it = g_devices.find(device_idx);
  if (it != g_devices.end()) {
    it->second.capture_params.clear();
  }
}

grt_addr_t resolve_tensor_addr(int device_idx, const at::Tensor& t) {
  if (!t.defined() || t.numel() == 0) {
    return grt_addr_t{0ull, 0ull, 0u, 0ll};
  }
  const uint64_t ptr = reinterpret_cast<uint64_t>(t.data_ptr());
  grt_context_t* ctx = get_context(device_idx);
  if (grt_context_is_capturing(ctx) == 1) {
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    auto it = g_devices.find(device_idx);
    if (it != g_devices.end()) {
      for (const auto& r : it->second.capture_params) {
        if (ptr >= r.base_addr && ptr < r.base_addr + r.size) {
          grt_addr_t out = r.param;
          out.addr = ptr;
          out.patch_offset = static_cast<int64_t>(ptr - r.base_addr);
          return out;
        }
      }
    }
  }
  return grt_addr_t{ptr, 0ull, 0u, 0ll};
}

gaudirt::AddrRef resolve_addr_ref(int device_idx, const at::Tensor& t) {
  return gaudirt::capi::to_addr_ref(resolve_tensor_addr(device_idx, t));
}

int require_gaudi_device(const at::Tensor& t, const char* name, int expected_dev) {
  TORCH_CHECK(t.defined(), name, ": undefined tensor");
  TORCH_CHECK(t.device().type() == kGaudiDeviceType,
              name, ": expected tensor on 'gaudi' device, got ", t.device());
  const int dev = static_cast<int>(t.device().index());
  if (expected_dev >= 0) {
    TORCH_CHECK(dev == expected_dev,
                name, ": tensor on gaudi:", dev, " does not match expected gaudi:", expected_dev);
  }
  return dev;
}

gaudirt::DType to_gaudirt_dtype(at::ScalarType st, const char* op_name) {
  switch (st) {
    case at::kBFloat16:
      return gaudirt::DType::BF16;
    case at::kFloat:
      return gaudirt::DType::FP32;
    case at::kHalf:
      return gaudirt::DType::FP16;
    case at::kInt:
      return gaudirt::DType::INT32;
    case at::kByte:
      return gaudirt::DType::UINT8;
    case at::kFloat8_e4m3fn:
      return gaudirt::DType::FP8_143;
    case at::kFloat8_e5m2:
      return gaudirt::DType::FP8_152;
    default:
      TORCH_CHECK(false, op_name, ": unsupported Gaudi dtype ", st);
  }
}

void track_op(grt_context_t* ctx,
              const std::vector<TensorSpan>& reads,
              const std::vector<TensorSpan>& writes,
              size_t op_sram_bytes) {
  std::vector<grt_operand_span_t> r;
  std::vector<grt_operand_span_t> w;
  r.reserve(reads.size());
  w.reserve(writes.size());
  for (const auto& s : reads) {
    if (s.bytes > 0u) r.push_back(grt_operand_span_t{s.addr, s.bytes});
  }
  for (const auto& s : writes) {
    if (s.bytes > 0u) w.push_back(grt_operand_span_t{s.addr, s.bytes});
  }
  check_grt(
      grt_context_track_op(ctx, r.data(), r.size(), w.data(), w.size(), op_sram_bytes),
      "grt_context_track_op");
}

}  // namespace torch_gaudirt
