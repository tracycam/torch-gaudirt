// SPDX-License-Identifier: Apache-2.0
// Demand-driven PyTorch PrivateUse1 ('gaudi') ATen registrations backed directly
// by GaudiRT L0/L1/L2 (MME, 5xEDMA, Gaudi2VliwAsm Codegen, AOT) + L3a libgaudirt_c.so
// (zero FlashInfer, zero Synapse, zero HCL).
#include "gaudi_runtime.hpp"

#include <ATen/EmptyTensor.h>
#include <ATen/ExpandUtils.h>
#include <ATen/NativeFunctions.h>
#include <ATen/native/ResizeCommon.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/empty.h>
#include <c10/util/BFloat16.h>
#include <torch/library.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch_gaudirt {

namespace {

// -----------------------------------------------------------------------------
// Tier 1 Core Storage, Allocation, Resize, Fill, Copy (Eager & Capture)
// -----------------------------------------------------------------------------

at::Tensor gaudi_empty_memory_format(
    at::IntArrayRef size,
    std::optional<at::ScalarType> dtype_opt,
    std::optional<at::Layout> layout_opt,
    std::optional<at::Device> device_opt,
    std::optional<bool> pin_memory_opt,
    std::optional<at::MemoryFormat> memory_format_opt) {
  TORCH_CHECK(!layout_opt.has_value() || *layout_opt == at::kStrided,
              "torch_gaudirt: only strided layout is supported");
  TORCH_CHECK(!pin_memory_opt.has_value() || !*pin_memory_opt,
              "torch_gaudirt: pin_memory is only valid for CPU tensors");
  const c10::Device dev = device_opt.has_value()
                              ? *device_opt
                              : c10::Device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(current_device()));
  const c10::DeviceGuard guard(dev);
  return at::detail::empty_generic(
      size,
      get_gaudi_allocator(),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      c10::dtype_or_default(dtype_opt),
      memory_format_opt);
}

at::Tensor gaudi_empty_strided(
    at::IntArrayRef size,
    at::IntArrayRef stride,
    std::optional<at::ScalarType> dtype_opt,
    std::optional<at::Layout> layout_opt,
    std::optional<at::Device> device_opt,
    std::optional<bool> pin_memory_opt) {
  TORCH_CHECK(!layout_opt.has_value() || *layout_opt == at::kStrided,
              "torch_gaudirt: only strided layout is supported");
  TORCH_CHECK(!pin_memory_opt.has_value() || !*pin_memory_opt,
              "torch_gaudirt: pin_memory is only valid for CPU tensors");
  const c10::Device dev = device_opt.has_value()
                              ? *device_opt
                              : c10::Device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(current_device()));
  const c10::DeviceGuard guard(dev);
  return at::detail::empty_strided_generic(
      size,
      stride,
      get_gaudi_allocator(),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      c10::dtype_or_default(dtype_opt));
}

void resize_bytes_gaudi(c10::StorageImpl* storage, size_t new_size_bytes, int dev) {
  TORCH_CHECK(storage->resizable(),
              "gaudi::resize_: Trying to resize storage that is not resizable");
  TORCH_CHECK(storage->allocator() == get_gaudi_allocator(),
              "gaudi::resize_: cannot resize storage backed by a custom/collective allocator");
  const size_t old_nbytes = storage->nbytes();
  if (new_size_bytes == 0u) {
    storage->set_data_ptr_noswap(
        c10::DataPtr(nullptr, nullptr, nullptr,
                     c10::Device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(dev))));
    storage->set_nbytes(0u);
    return;
  }
  grt_context_t* ctx = get_context(dev);
  if (old_nbytes > 0u) {
    TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
                "gaudi::resize_: reallocating non-empty storage is not supported during graph capture");
  }
  const c10::DeviceGuard guard(c10::Device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(dev)));
  c10::DataPtr new_data = get_gaudi_allocator()->allocate(new_size_bytes);
  const size_t copy_bytes = std::min(old_nbytes, new_size_bytes);
  if (copy_bytes > 0u && storage->data() != nullptr) {
    grt_addr_t da{};
    da.addr = reinterpret_cast<uint64_t>(new_data.get());
    grt_addr_t sa{};
    sa.addr = reinterpret_cast<uint64_t>(storage->data());
    gaudirt::capi::stream(ctx).edma_copy(
        gaudirt::capi::to_addr_ref(da), gaudirt::capi::to_addr_ref(sa), copy_bytes);
    track_op(ctx, {{sa, copy_bytes}}, {{da, copy_bytes}});
  }
  storage->set_data_ptr_noswap(std::move(new_data));
  storage->set_nbytes(new_size_bytes);
}

const at::Tensor& gaudi_resize_(const at::Tensor& self,
                                at::IntArrayRef size,
                                std::optional<at::MemoryFormat> optional_memory_format) {
  if (self.has_names()) {
    return at::native::resize_named_tensor_(self, size, optional_memory_format);
  }
  const int dev = require_gaudi_device(self, "gaudi::resize_");
  if (optional_memory_format.has_value()) {
    const auto mf = *optional_memory_format;
    TORCH_CHECK(mf == at::MemoryFormat::Contiguous || mf == at::MemoryFormat::Preserve,
                "gaudi::resize_: only Contiguous or Preserve memory format is supported");
  }
  auto* impl = self.unsafeGetTensorImpl();
  int64_t new_numel = 1;
  for (int64_t s : size) {
    TORCH_CHECK(s >= 0, "gaudi::resize_: negative dimension size ", s);
    new_numel *= s;
  }
  if (new_numel > 0) {
    const size_t required = at::detail::computeStorageNbytesContiguous(
        size, impl->dtype().itemsize(), impl->storage_offset());
    const at::Storage& storage = impl->unsafe_storage();
    TORCH_CHECK(storage, "gaudi::resize_: invalid null storage");
    if (required > storage.nbytes()) {
      resize_bytes_gaudi(storage.unsafeGetStorageImpl(), required, dev);
    }
  }
  if (impl->sizes() != size ||
      (optional_memory_format.has_value() && *optional_memory_format == at::MemoryFormat::Contiguous)) {
    impl->set_sizes_contiguous(size);
  }
  return self;
}

at::Tensor& gaudi_fill_u32_bytes(at::Tensor& self, uint32_t pat32, uint8_t pat8, const char* op_name) {
  const int dev = require_gaudi_device(self, op_name);
  if (self.numel() == 0) return self;
  TORCH_CHECK(self.is_contiguous(), op_name, ": tensor must be contiguous");
  grt_context_t* ctx = get_context(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              op_name, ": host/PDMA fill/zero is not supported during torch.gaudi.graph capture");
  const size_t nbytes = tensor_nbytes(self);
  const uint64_t addr = reinterpret_cast<uint64_t>(self.data_ptr());
  if ((nbytes % 4u) == 0u) {
    check_grt(grt_memset_u32(ctx, addr, pat32, nbytes), op_name);
  } else {
    // Small unaligned tail fallback (e.g., odd BF16 or uint8 count).
    std::vector<uint8_t> host(nbytes);
    if (self.element_size() == 1) {
      std::memset(host.data(), pat8, nbytes);
    } else if (self.element_size() == 2) {
      const uint16_t u16 = static_cast<uint16_t>(pat32 & 0xFFFFu);
      for (size_t i = 0; i + 2 <= nbytes; i += 2) std::memcpy(host.data() + i, &u16, 2);
    } else {
      for (size_t i = 0; i + 4 <= nbytes; i += 4) std::memcpy(host.data() + i, &pat32, 4);
    }
    check_grt(grt_copy_h2d(ctx, addr, host.data(), nbytes), op_name);
  }
  return self;
}

at::Tensor& gaudi_zero_(at::Tensor& self) {
  return gaudi_fill_u32_bytes(self, 0u, 0u, "gaudi::zero_");
}

at::Tensor& gaudi_fill_scalar_(at::Tensor& self, const at::Scalar& value) {
  if (self.numel() == 0) return self;
  uint32_t pat32 = 0u;
  uint8_t pat8 = 0u;
  switch (self.scalar_type()) {
    case at::kBFloat16: {
      c10::BFloat16 bf(value.toFloat());
      uint16_t bits = bf.x;
      pat32 = (static_cast<uint32_t>(bits) << 16) | static_cast<uint32_t>(bits);
      break;
    }
    case at::kFloat: {
      float f = value.toFloat();
      std::memcpy(&pat32, &f, sizeof(float));
      break;
    }
    case at::kInt: {
      int32_t v = static_cast<int32_t>(value.toLong());
      std::memcpy(&pat32, &v, sizeof(int32_t));
      break;
    }
    case at::kLong: {
      int64_t v = value.toLong();
      uint32_t lo = static_cast<uint32_t>(static_cast<uint64_t>(v) & 0xFFFFFFFFull);
      uint32_t hi = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32);
      if (lo == hi) {
        return gaudi_fill_u32_bytes(self, lo, 0u, "gaudi::fill_.Scalar");
      }
      const int dev = require_gaudi_device(self, "gaudi::fill_.Scalar");
      TORCH_CHECK(self.is_contiguous(), "gaudi::fill_.Scalar: tensor must be contiguous");
      grt_context_t* ctx = get_context(dev);
      TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
                  "gaudi::fill_.Scalar: host/PDMA fill/zero is not supported during torch.gaudi.graph capture");
      std::vector<int64_t> host(static_cast<size_t>(self.numel()), v);
      check_grt(grt_copy_h2d(ctx, reinterpret_cast<uint64_t>(self.data_ptr()),
                             host.data(), tensor_nbytes(self)),
                "gaudi::fill_.Scalar");
      return self;
    }
    case at::kByte: {
      pat8 = static_cast<uint8_t>(value.toLong() & 0xFF);
      pat32 = static_cast<uint32_t>(pat8) * 0x01010101u;
      break;
    }
    default:
      TORCH_CHECK(false, "gaudi::fill_.Scalar: unsupported dtype ", self.scalar_type());
  }
  return gaudi_fill_u32_bytes(self, pat32, pat8, "gaudi::fill_.Scalar");
}

// Checks whether a tensor collapses cleanly at `split` into a 2D strided matrix:
//   outer dims [0..split-1] -> `rows` contiguous with uniform `row_stride_elems`
//   inner dims [split..ndim-1] -> contiguous `row_elems` elements (unit inner stride).
struct Strided2DView {
  uint32_t rows = 0;
  uint32_t row_bytes = 0;
  uint64_t row_stride_bytes = 0;
  size_t span_bytes = 0;
};

bool try_as_strided_2d(const at::Tensor& t, int64_t split, Strided2DView& out) {
  const int64_t ndim = t.dim();
  if (ndim < 2 || split <= 0 || split >= ndim) return false;
  if (t.numel() == 0) return false;

  int64_t inner = 1;
  for (int64_t d = ndim - 1; d >= split; --d) {
    if (t.size(d) > 1 && t.stride(d) != inner) return false;
    inner *= t.size(d);
  }
  int64_t outer = 1;
  int64_t base_stride = -1;
  int64_t expected_stride = 0;
  for (int64_t d = split - 1; d >= 0; --d) {
    if (t.size(d) > 1) {
      if (base_stride < 0) {
        base_stride = t.stride(d);
        expected_stride = base_stride * t.size(d);
      } else {
        if (t.stride(d) != expected_stride) return false;
        expected_stride *= t.size(d);
      }
    }
    outer *= t.size(d);
  }
  if (base_stride < 0) base_stride = inner;  // All outer dims have size 1
  if (base_stride < inner) return false;     // Reject overlapping/negative row strides

  const int64_t eb = static_cast<int64_t>(t.element_size());
  const int64_t row_bytes = inner * eb;
  if (row_bytes > std::numeric_limits<int32_t>::max() ||
      outer > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  out.rows = static_cast<uint32_t>(outer);
  out.row_bytes = static_cast<uint32_t>(row_bytes);
  out.row_stride_bytes = static_cast<uint64_t>(base_stride) * static_cast<uint64_t>(eb);
  out.span_bytes = static_cast<size_t>((outer - 1) * base_stride + inner) * static_cast<size_t>(eb);
  return true;
}

at::Tensor gaudi_copy_from(const at::Tensor& self, const at::Tensor& dst, bool /*non_blocking*/) {
  TORCH_CHECK(self.sizes() == dst.sizes(),
              "gaudi::_copy_from: shape mismatch ", self.sizes(), " vs ", dst.sizes());
  if (self.numel() == 0) return dst;

  const bool src_gaudi = (self.device().type() == kGaudiDeviceType);
  const bool dst_gaudi = (dst.device().type() == kGaudiDeviceType);

  if (!src_gaudi && dst_gaudi) {
    // CPU -> Gaudi2 H2D (automatically waits for any in-flight Compute readers/writers of dst)
    const int dev = require_gaudi_device(dst, "copy_from dst");
    grt_context_t* ctx = get_context(dev);
    TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
                "gaudi::_copy_from(CPU->Gaudi): host-to-device copy is not supported during torch.gaudi.graph capture");
    at::Tensor src_cpu = self.to(at::kCPU, dst.scalar_type(), /*non_blocking=*/false, /*copy=*/false).contiguous();
    if (dst.is_contiguous()) {
      check_grt(
          grt_copy_h2d(ctx, reinterpret_cast<uint64_t>(dst.data_ptr()),
                       src_cpu.data_ptr(), tensor_nbytes(dst)),
          "grt_copy_h2d");
      return dst;
    }
    at::Tensor tmp = at::empty(dst.sizes(), dst.options());
    check_grt(
        grt_copy_h2d(ctx, reinterpret_cast<uint64_t>(tmp.data_ptr()),
                     src_cpu.data_ptr(), tensor_nbytes(tmp)),
        "grt_copy_h2d");
    return gaudi_copy_from(tmp, dst, false);
  }

  if (src_gaudi && !dst_gaudi) {
    // Gaudi2 -> CPU D2H (automatically waits for producer Compute Event before PDMA readback!)
    const int dev = require_gaudi_device(self, "copy_from src");
    grt_context_t* ctx = get_context(dev);
    TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
                "gaudi::_copy_from(Gaudi->CPU): device-to-host readback is not supported during torch.gaudi.graph capture");
    at::Tensor src_c = self.is_contiguous() ? self : self.contiguous();
    if (dst.scalar_type() == src_c.scalar_type() && dst.is_contiguous()) {
      check_grt(
          grt_copy_d2h(ctx, dst.data_ptr(),
                       reinterpret_cast<uint64_t>(src_c.data_ptr()), tensor_nbytes(src_c)),
          "grt_copy_d2h");
    } else {
      at::Tensor tmp = at::empty(src_c.sizes(), src_c.options().device(at::kCPU));
      check_grt(
          grt_copy_d2h(ctx, tmp.data_ptr(),
                       reinterpret_cast<uint64_t>(src_c.data_ptr()), tensor_nbytes(src_c)),
          "grt_copy_d2h");
      const_cast<at::Tensor&>(dst).copy_(tmp);
    }
    return dst;
  }

  if (src_gaudi && dst_gaudi) {
    // Gaudi2 -> Gaudi2 D2D via 5xEDMA (async on Compute Stream; PatchSlot-aware in Capture!)
    const int dev = require_gaudi_device(self, "copy_from src");
    require_gaudi_device(dst, "copy_from dst", dev);
    TORCH_CHECK(self.scalar_type() == dst.scalar_type(),
                "gaudi::_copy_from(Gaudi->Gaudi): dtype conversion not supported; use .to(dtype)");
    grt_context_t* ctx = get_context(dev);
    const grt_addr_t da = resolve_tensor_addr(dev, dst);
    const grt_addr_t sa = resolve_tensor_addr(dev, self);
    const bool same_fixed = (da.patch_id == 0u && sa.patch_id == 0u && da.addr == sa.addr);
    const bool same_patch = (da.patch_id != 0u && da.patch_id == sa.patch_id &&
                             da.graph_id == sa.graph_id && da.patch_offset == sa.patch_offset);

    if (self.is_contiguous() && dst.is_contiguous()) {
      if (same_fixed || same_patch) return dst;
      const size_t nbytes = tensor_nbytes(dst);
      gaudirt::capi::stream(ctx).edma_copy(
          gaudirt::capi::to_addr_ref(da), gaudirt::capi::to_addr_ref(sa), nbytes);
      track_op(ctx, {{sa, nbytes}}, {{da, nbytes}});
      return dst;
    }

    // 2D strided D2D copy via single hardware 5xEDMA op (enables x[:, a:b].contiguous() / .copy_()!)
    Strided2DView sv{}, dv{};
    bool matched = false;
    for (int64_t split = self.dim() - 1; split >= 1; --split) {
      if (try_as_strided_2d(self, split, sv) && try_as_strided_2d(dst, split, dv)) {
        matched = true;
        break;
      }
    }
    TORCH_CHECK(matched,
                "gaudi::_copy_from(Gaudi->Gaudi): unsupported non-contiguous layout (src strides=",
                self.strides(), ", dst strides=", dst.strides(), ")");
    if ((same_fixed || same_patch) && sv.row_stride_bytes == dv.row_stride_bytes) {
      return dst;
    }
    gaudirt::EdmaCopy2DParams ep{};
    ep.dst = gaudirt::capi::to_addr_ref(da);
    ep.src = gaudirt::capi::to_addr_ref(sa);
    ep.row_bytes = sv.row_bytes;
    ep.rows = sv.rows;
    ep.dst_stride = dv.row_stride_bytes;
    ep.src_stride = sv.row_stride_bytes;
    gaudirt::capi::stream(ctx).edma_copy_2d(ep);
    track_op(ctx, {{sa, sv.span_bytes}}, {{da, dv.span_bytes}});
    return dst;
  }

  TORCH_CHECK(false, "gaudi::_copy_from: neither src nor dst is on Gaudi device");
}

at::Tensor gaudi_copy_from_and_resize(const at::Tensor& self, const at::Tensor& dst) {
  dst.resize_(self.sizes());
  return gaudi_copy_from(self, dst, false);
}

at::Scalar gaudi_local_scalar_dense(const at::Tensor& self) {
  const int dev = require_gaudi_device(self, "_local_scalar_dense");
  TORCH_CHECK(self.numel() == 1, "_local_scalar_dense: expected 1-element tensor");
  grt_context_t* ctx = get_context(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              "gaudi::_local_scalar_dense: host readback is not supported during torch.gaudi.graph capture");
  at::Tensor cpu_t = at::empty({1}, self.options().device(at::kCPU));
  check_grt(
      grt_copy_d2h(ctx, cpu_t.data_ptr(),
                   reinterpret_cast<uint64_t>(self.data_ptr()), self.element_size()),
      "_local_scalar_dense");
  return at::_local_scalar_dense(cpu_t);
}

// -----------------------------------------------------------------------------
// Tier 2 Universal ATen Layer (Gaudi2VliwAsm Codegen + 5xEDMA cat + arange)
// -----------------------------------------------------------------------------

template <typename BuildFn>
const gaudirt::ops::CodegenKernelSpec* get_cached_aten_spec(
    const std::string& key,
    BuildFn&& build_fn) {
  static std::mutex mu;
  static std::unordered_map<std::string, gaudirt::ops::CodegenKernelSpec> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  auto [ins, _] = cache.emplace(key, build_fn());
  return &ins->second;
}

std::string aten_dt_tag(gaudirt::DType dt) {
  switch (dt) {
    case gaudirt::DType::BF16:    return "bf16";
    case gaudirt::DType::FP32:    return "f32";
    case gaudirt::DType::FP16:    return "f16";
    case gaudirt::DType::FP8_143: return "fp8";
    default:                      return "other";
  }
}

const char* bcast_tag(gaudirt::ops::Broadcast bc) {
  switch (bc) {
    case gaudirt::ops::Broadcast::Full2D: return "f";
    case gaudirt::ops::Broadcast::ColVec: return "c";
    case gaudirt::ops::Broadcast::RowVec: return "r";
    default:                              return "o";
  }
}

void flatten_2d_shape(const at::Tensor& t, uint32_t& rows, uint32_t& cols) {
  if (t.dim() == 0) {
    rows = 1u;
    cols = 1u;
    return;
  }
  cols = static_cast<uint32_t>(t.size(-1));
  rows = (cols > 0u) ? static_cast<uint32_t>(t.numel() / static_cast<int64_t>(cols)) : 0u;
}

void require_float_codegen_dtype(at::ScalarType st, const char* op_name) {
  TORCH_CHECK(st == at::kBFloat16 || st == at::kFloat || st == at::kHalf,
              op_name, ": Codegen ATen ops support bfloat16, float32, or float16 (got ", st, ")");
}

enum class UnaryKind { Neg, Abs, Exp, Rcp, Rsqrt, Sqrt, Silu, Sigmoid, Tanh, Relu, GeluErf, GeluTanh };

at::Tensor& launch_gaudi_unary_out(const at::Tensor& self, at::Tensor& out,
                                   UnaryKind kind, const char* tag) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(out, tag, dev);
  require_float_codegen_dtype(self.scalar_type(), tag);
  TORCH_CHECK(self.scalar_type() == out.scalar_type(), tag, ": dtype mismatch");
  if (out.sizes() != self.sizes()) {
    out.resize_(self.sizes());
  }
  TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");
  if (self.numel() == 0) return out;

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto dt = to_gaudirt_dtype(src.scalar_type(), tag);
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const std::string key = std::string("aten_u_") + tag + "_" + aten_dt_tag(dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    gaudirt::ops::PointwiseBuilder b(key);
    auto x = b.input(dt);
    gaudirt::ops::Val y = x;
    switch (kind) {
      case UnaryKind::Neg:      y = b.neg(x); break;
      case UnaryKind::Abs:      y = b.abs(x); break;
      case UnaryKind::Exp:      y = b.exp(x); break;
      case UnaryKind::Rcp:      y = b.rcp(x); break;
      case UnaryKind::Rsqrt:    y = b.rsqrt(x); break;
      case UnaryKind::Sqrt:     y = b.sqrt(x); break;
      case UnaryKind::Silu:     y = b.silu(x); break;
      case UnaryKind::Sigmoid:  y = b.sigmoid(x); break;
      case UnaryKind::Tanh:     y = b.tanh(x); break;
      case UnaryKind::Relu:     y = b.relu(x); break;
      case UnaryKind::GeluErf:  y = b.gelu_erf(x); break;
      case UnaryKind::GeluTanh: y = b.gelu_tanh(x); break;
    }
    b.output(y, dt);
    return b.build();
  });

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  gaudirt::ops::launch_pointwise(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), *spec,
      {gaudirt::capi::to_addr_ref(xa)}, {gaudirt::capi::to_addr_ref(oa)}, rows, cols);
  const size_t nb = tensor_nbytes(out);
  track_op(ctx, {{xa, nb}}, {{oa, nb}});
  return out;
}

at::Tensor& gaudi_clamp_out(const at::Tensor& self,
                            const std::optional<at::Scalar>& min_opt,
                            const std::optional<at::Scalar>& max_opt,
                            at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::clamp");
  require_gaudi_device(out, "gaudi::clamp out", dev);
  require_float_codegen_dtype(self.scalar_type(), "gaudi::clamp");
  TORCH_CHECK(self.scalar_type() == out.scalar_type(), "gaudi::clamp: dtype mismatch");
  TORCH_CHECK(min_opt.has_value() || max_opt.has_value(),
              "gaudi::clamp: at least one of min or max must be provided");
  if (out.sizes() != self.sizes()) {
    out.resize_(self.sizes());
  }
  TORCH_CHECK(out.is_contiguous(), "gaudi::clamp: contiguous output tensor required");
  if (self.numel() == 0) return out;

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto dt = to_gaudirt_dtype(src.scalar_type(), "gaudi::clamp");
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const bool has_min = min_opt.has_value();
  const bool has_max = max_opt.has_value();
  const std::string key = std::string("aten_clamp_") + (has_min ? "l" : "") +
                          (has_max ? "u" : "") + "_" + aten_dt_tag(dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    gaudirt::ops::PointwiseBuilder b(key);
    auto x = b.input(dt);
    gaudirt::ops::Val y = x;
    if (has_min && has_max) {
      auto lo = b.scalar_f32();
      auto hi = b.scalar_f32();
      y = b.clamp(x, lo, hi);
    } else if (has_min) {
      y = b.max(x, b.scalar_f32());
    } else {
      y = b.min(x, b.scalar_f32());
    }
    b.output(y, dt);
    return b.build();
  });

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<gaudirt::SrfArg> srfs;
  if (has_min) srfs.push_back(gaudirt::SrfArg::f32(min_opt->toFloat()));
  if (has_max) srfs.push_back(gaudirt::SrfArg::f32(max_opt->toFloat()));
  gaudirt::ops::launch_pointwise(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), *spec,
      {gaudirt::capi::to_addr_ref(xa)}, {gaudirt::capi::to_addr_ref(oa)}, rows, cols, srfs);
  const size_t nb = tensor_nbytes(out);
  track_op(ctx, {{xa, nb}}, {{oa, nb}});
  return out;
}

enum class BinaryKind { Add, Sub, Mul, Div };

// Resolves exact-shape, ColVec ([C] / [1..1, C]), or RowVec ([..., 1]) broadcast against `out`.
gaudirt::ops::Broadcast classify_operand_broadcast(const at::Tensor& out, const at::Tensor& x,
                                                   uint32_t rows, uint32_t cols, const char* tag) {
  if (x.sizes() == out.sizes()) return gaudirt::ops::Broadcast::Full2D;
  if (x.numel() == static_cast<int64_t>(cols) && x.dim() >= 1 &&
      static_cast<uint32_t>(x.size(-1)) == cols) {
    return gaudirt::ops::Broadcast::ColVec;
  }
  if (x.numel() == static_cast<int64_t>(rows) && out.dim() >= 2 && x.dim() == out.dim() &&
      x.size(-1) == 1) {
    bool ok = true;
    for (int64_t i = 0; i + 1 < out.dim(); ++i) {
      if (x.size(i) != out.size(i)) ok = false;
    }
    if (ok) return gaudirt::ops::Broadcast::RowVec;
  }
  TORCH_CHECK(false, tag, ": unsupported broadcast shapes out=", out.sizes(), " operand=", x.sizes());
}

at::Tensor& launch_gaudi_scalar_bin_out(const at::Tensor& self, float scalar_val,
                                        bool scalar_on_lhs, float rhs_alpha,
                                        at::Tensor& out, BinaryKind kind, const char* tag) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(out, tag, dev);
  require_float_codegen_dtype(self.scalar_type(), tag);
  TORCH_CHECK(self.scalar_type() == out.scalar_type(), tag, ": dtype mismatch");
  if (out.sizes() != self.sizes()) {
    out.resize_(self.sizes());
  }
  TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");
  if (self.numel() == 0) return out;

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto dt = to_gaudirt_dtype(src.scalar_type(), tag);
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const bool use_alpha = scalar_on_lhs && (kind == BinaryKind::Add || kind == BinaryKind::Sub) &&
                         (rhs_alpha != 1.0f);
  const std::string key = std::string(scalar_on_lhs ? "aten_ls_" : "aten_rs_") + tag + "_" +
                          aten_dt_tag(dt) + (use_alpha ? "_a" : "");
  const auto* spec = get_cached_aten_spec(key, [&]() {
    gaudirt::ops::PointwiseBuilder b(key);
    auto x = b.input(dt);
    auto s = b.scalar_f32();
    auto lhs = scalar_on_lhs ? s : x;
    auto rhs = scalar_on_lhs ? x : s;
    if (use_alpha) rhs = b.mul(rhs, b.scalar_f32());
    gaudirt::ops::Val y = x;
    switch (kind) {
      case BinaryKind::Add: y = b.add(lhs, rhs); break;
      case BinaryKind::Sub: y = b.sub(lhs, rhs); break;
      case BinaryKind::Mul: y = b.mul(lhs, rhs); break;
      case BinaryKind::Div: y = b.div(lhs, rhs); break;
    }
    b.output(y, dt);
    return b.build();
  });

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<gaudirt::SrfArg> srfs = {gaudirt::SrfArg::f32(scalar_val)};
  if (use_alpha) srfs.push_back(gaudirt::SrfArg::f32(rhs_alpha));
  gaudirt::ops::launch_pointwise(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), *spec,
      {gaudirt::capi::to_addr_ref(xa)}, {gaudirt::capi::to_addr_ref(oa)}, rows, cols, srfs);
  const size_t nb = tensor_nbytes(out);
  track_op(ctx, {{xa, nb}}, {{oa, nb}});
  return out;
}

at::Tensor& launch_gaudi_binary_out(const at::Tensor& self, const at::Tensor& other,
                                    at::Tensor& out, BinaryKind kind, float alpha,
                                    const char* tag) {
  const bool a_cpu_s = (self.dim() == 0 && self.device().is_cpu());
  const bool b_cpu_s = (other.dim() == 0 && other.device().is_cpu());
  if (a_cpu_s && !b_cpu_s) {
    return launch_gaudi_scalar_bin_out(other, self.item<float>(), /*scalar_on_lhs=*/true,
                                       alpha, out, kind, tag);
  }
  if (b_cpu_s && !a_cpu_s) {
    const float eff = (kind == BinaryKind::Add || kind == BinaryKind::Sub)
                          ? (other.item<float>() * alpha)
                          : other.item<float>();
    return launch_gaudi_scalar_bin_out(self, eff, /*scalar_on_lhs=*/false, 1.0f, out, kind, tag);
  }

  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(other, tag, dev);
  require_gaudi_device(out, tag, dev);
  require_float_codegen_dtype(self.scalar_type(), tag);
  TORCH_CHECK(self.scalar_type() == other.scalar_type() && self.scalar_type() == out.scalar_type(),
              tag, ": dtype mismatch");
  const auto out_sizes = at::infer_size(self.sizes(), other.sizes());
  if (out.sizes() != out_sizes) {
    out.resize_(out_sizes);
  }
  TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");
  if (out.numel() == 0) return out;

  // Fast path: exact-shape contiguous Add with alpha==1 uses GaudiRT's canonical residual_add.
  if (kind == BinaryKind::Add && alpha == 1.0f &&
      self.sizes() == other.sizes() && self.is_contiguous() && other.is_contiguous()) {
    uint32_t rows = 0u, cols = 0u;
    flatten_2d_shape(out, rows, cols);
    const auto dt = to_gaudirt_dtype(out.scalar_type(), tag);
    grt_context_t* ctx = get_context(dev);
    const grt_addr_t aa = resolve_tensor_addr(dev, self);
    const grt_addr_t ba = resolve_tensor_addr(dev, other);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    gaudirt::ops::residual_add(
        gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
        gaudirt::capi::to_addr_ref(aa), gaudirt::capi::to_addr_ref(ba),
        gaudirt::capi::to_addr_ref(oa), rows, cols, dt);
    const size_t nb = tensor_nbytes(out);
    track_op(ctx, {{aa, nb}, {ba, nb}}, {{oa, nb}});
    return out;
  }

  at::Tensor a_c = self.is_contiguous() ? self : self.contiguous();
  at::Tensor b_c = other.is_contiguous() ? other : other.contiguous();
  const auto dt = to_gaudirt_dtype(out.scalar_type(), tag);
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(out, rows, cols);
  const auto lhs_bc = classify_operand_broadcast(out, a_c, rows, cols, tag);
  const auto rhs_bc = classify_operand_broadcast(out, b_c, rows, cols, tag);
  const bool use_alpha = (kind == BinaryKind::Add || kind == BinaryKind::Sub) && (alpha != 1.0f);
  const std::string key = std::string("aten_b_") + tag + "_" + aten_dt_tag(dt) + "_" +
                          bcast_tag(lhs_bc) + bcast_tag(rhs_bc) + (use_alpha ? "_a" : "");
  const auto* spec = get_cached_aten_spec(key, [&]() {
    gaudirt::ops::PointwiseBuilder b(key);
    auto lhs = b.input(dt, lhs_bc);
    auto rhs = b.input(dt, rhs_bc);
    if (use_alpha) rhs = b.mul(rhs, b.scalar_f32());
    gaudirt::ops::Val y = lhs;
    switch (kind) {
      case BinaryKind::Add: y = b.add(lhs, rhs); break;
      case BinaryKind::Sub: y = b.sub(lhs, rhs); break;
      case BinaryKind::Mul: y = b.mul(lhs, rhs); break;
      case BinaryKind::Div: y = b.div(lhs, rhs); break;
    }
    b.output(y, dt);
    return b.build();
  });

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
  const grt_addr_t ba = resolve_tensor_addr(dev, b_c);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<gaudirt::SrfArg> srfs;
  if (use_alpha) srfs.push_back(gaudirt::SrfArg::f32(alpha));
  gaudirt::ops::launch_pointwise(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), *spec,
      {gaudirt::capi::to_addr_ref(aa), gaudirt::capi::to_addr_ref(ba)},
      {gaudirt::capi::to_addr_ref(oa)}, rows, cols, srfs);
  track_op(ctx, {{aa, tensor_nbytes(a_c)}, {ba, tensor_nbytes(b_c)}},
           {{oa, tensor_nbytes(out)}});
  return out;
}

at::Tensor alloc_binary_out(const at::Tensor& a, const at::Tensor& b) {
  const bool a_cpu_s = (a.dim() == 0 && a.device().is_cpu());
  const bool b_cpu_s = (b.dim() == 0 && b.device().is_cpu());
  if (a_cpu_s && !b_cpu_s) return at::empty(b.sizes(), b.options());
  if (b_cpu_s && !a_cpu_s) return at::empty(a.sizes(), a.options());
  return at::empty(at::infer_size(a.sizes(), b.sizes()), a.options());
}

at::Tensor& gaudi_add_out(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::Add, alpha.toFloat(), "add");
}
at::Tensor gaudi_add_tensor(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_add_out(a, b, alpha, out);
}
at::Tensor& gaudi_add_inplace(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  return gaudi_add_out(self, other, alpha, self);
}
at::Tensor& gaudi_sub_out(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::Sub, alpha.toFloat(), "sub");
}
at::Tensor gaudi_sub_tensor(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_sub_out(a, b, alpha, out);
}
at::Tensor& gaudi_sub_inplace(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  return gaudi_sub_out(self, other, alpha, self);
}
at::Tensor& gaudi_mul_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::Mul, 1.0f, "mul");
}
at::Tensor gaudi_mul_tensor(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_mul_out(a, b, out);
}
at::Tensor& gaudi_mul_inplace(at::Tensor& self, const at::Tensor& other) {
  return gaudi_mul_out(self, other, self);
}
at::Tensor& gaudi_div_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::Div, 1.0f, "div");
}
at::Tensor gaudi_div_tensor(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_div_out(a, b, out);
}
at::Tensor& gaudi_div_inplace(at::Tensor& self, const at::Tensor& other) {
  return gaudi_div_out(self, other, self);
}

at::Tensor gaudi_add_scalar(const at::Tensor& a, const at::Scalar& other, const at::Scalar& alpha) {
  at::Tensor out = at::empty(a.sizes(), a.options());
  return launch_gaudi_scalar_bin_out(a, other.toFloat() * alpha.toFloat(), false, 1.0f, out, BinaryKind::Add, "add");
}
at::Tensor& gaudi_add_scalar_inplace(at::Tensor& a, const at::Scalar& other, const at::Scalar& alpha) {
  return launch_gaudi_scalar_bin_out(a, other.toFloat() * alpha.toFloat(), false, 1.0f, a, BinaryKind::Add, "add");
}
at::Tensor gaudi_sub_scalar(const at::Tensor& a, const at::Scalar& other, const at::Scalar& alpha) {
  at::Tensor out = at::empty(a.sizes(), a.options());
  return launch_gaudi_scalar_bin_out(a, other.toFloat() * alpha.toFloat(), false, 1.0f, out, BinaryKind::Sub, "sub");
}
at::Tensor& gaudi_sub_scalar_inplace(at::Tensor& a, const at::Scalar& other, const at::Scalar& alpha) {
  return launch_gaudi_scalar_bin_out(a, other.toFloat() * alpha.toFloat(), false, 1.0f, a, BinaryKind::Sub, "sub");
}
at::Tensor gaudi_mul_scalar(const at::Tensor& a, const at::Scalar& other) {
  at::Tensor out = at::empty(a.sizes(), a.options());
  return launch_gaudi_scalar_bin_out(a, other.toFloat(), false, 1.0f, out, BinaryKind::Mul, "mul");
}
at::Tensor& gaudi_mul_scalar_inplace(at::Tensor& a, const at::Scalar& other) {
  return launch_gaudi_scalar_bin_out(a, other.toFloat(), false, 1.0f, a, BinaryKind::Mul, "mul");
}
at::Tensor gaudi_div_scalar(const at::Tensor& a, const at::Scalar& other) {
  at::Tensor out = at::empty(a.sizes(), a.options());
  return launch_gaudi_scalar_bin_out(a, other.toFloat(), false, 1.0f, out, BinaryKind::Div, "div");
}
at::Tensor& gaudi_div_scalar_inplace(at::Tensor& a, const at::Scalar& other) {
  return launch_gaudi_scalar_bin_out(a, other.toFloat(), false, 1.0f, a, BinaryKind::Div, "div");
}

#define DEFINE_GAUDI_UNARY(NAME, KIND)                                                    \
  at::Tensor& gaudi_##NAME##_out(const at::Tensor& self, at::Tensor& out) {               \
    return launch_gaudi_unary_out(self, out, UnaryKind::KIND, #NAME);                     \
  }                                                                                       \
  at::Tensor gaudi_##NAME(const at::Tensor& self) {                                       \
    at::Tensor out = at::empty(self.sizes(), self.options());                             \
    return gaudi_##NAME##_out(self, out);                                                 \
  }

DEFINE_GAUDI_UNARY(neg, Neg)
DEFINE_GAUDI_UNARY(abs, Abs)
DEFINE_GAUDI_UNARY(exp, Exp)
DEFINE_GAUDI_UNARY(reciprocal, Rcp)
DEFINE_GAUDI_UNARY(rsqrt, Rsqrt)
DEFINE_GAUDI_UNARY(sqrt, Sqrt)
DEFINE_GAUDI_UNARY(silu, Silu)
DEFINE_GAUDI_UNARY(sigmoid, Sigmoid)
DEFINE_GAUDI_UNARY(tanh, Tanh)
#undef DEFINE_GAUDI_UNARY

at::Tensor gaudi_relu(const at::Tensor& self) {
  at::Tensor out = at::empty(self.sizes(), self.options());
  return launch_gaudi_unary_out(self, out, UnaryKind::Relu, "relu");
}
at::Tensor& gaudi_relu_inplace(at::Tensor& self) {
  return launch_gaudi_unary_out(self, self, UnaryKind::Relu, "relu");
}

at::Tensor& gaudi_gelu_out(const at::Tensor& self, c10::string_view approximate, at::Tensor& out) {
  const bool use_tanh = (approximate == "tanh");
  TORCH_CHECK(approximate == "none" || use_tanh,
              "gaudi::gelu: approximate must be 'none' or 'tanh'");
  return launch_gaudi_unary_out(self, out, use_tanh ? UnaryKind::GeluTanh : UnaryKind::GeluErf,
                                use_tanh ? "gelu_tanh" : "gelu_erf");
}
at::Tensor gaudi_gelu(const at::Tensor& self, c10::string_view approximate) {
  at::Tensor out = at::empty(self.sizes(), self.options());
  return gaudi_gelu_out(self, approximate, out);
}

at::Tensor& gaudi_arange_start_out(const at::Scalar& start,
                                   const at::Scalar& end,
                                   const at::Scalar& step,
                                   at::Tensor& out) {
  const int dev = require_gaudi_device(out, "gaudi::arange");
  grt_context_t* ctx = get_context(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              "gaudi::arange: host-initialized arange is not supported during torch.gaudi.graph capture");
  at::Tensor cpu_t = at::arange(start, end, step, out.options().device(at::kCPU));
  if (out.sizes() != cpu_t.sizes()) {
    out.resize_(cpu_t.sizes());
  }
  TORCH_CHECK(out.is_contiguous(), "gaudi::arange: output tensor must be contiguous");
  if (cpu_t.numel() > 0) {
    gaudi_copy_from(cpu_t, out, false);
  }
  return out;
}

at::Tensor& gaudi_cat_out(const at::ITensorListRef& tensors_ref, int64_t dim, at::Tensor& out) {
  auto tensors = tensors_ref.materialize();
  TORCH_CHECK(!tensors.empty(), "gaudi::cat: expected non-empty list of tensors");
  const at::Tensor& first = tensors[0];
  const int dev = require_gaudi_device(first, "gaudi::cat");
  require_gaudi_device(out, "gaudi::cat out", dev);
  const int64_t ndim = first.dim();
  TORCH_CHECK(ndim >= 1, "gaudi::cat: zero-dimensional tensor cannot be concatenated");
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(d >= 0 && d < ndim, "gaudi::cat: dim ", dim, " out of range for ndim ", ndim);

  int64_t total_cat = 0;
  for (const at::Tensor& t : tensors) {
    require_gaudi_device(t, "gaudi::cat input", dev);
    TORCH_CHECK(t.dim() == ndim && t.scalar_type() == first.scalar_type(),
                "gaudi::cat: all inputs must share dim and dtype");
    for (int64_t i = 0; i < ndim; ++i) {
      if (i != d) {
        TORCH_CHECK(t.size(i) == first.size(i), "gaudi::cat: non-cat dimension mismatch");
      }
    }
    total_cat += t.size(d);
  }
  std::vector<int64_t> out_sizes(first.sizes().begin(), first.sizes().end());
  out_sizes[static_cast<size_t>(d)] = total_cat;
  if (out.sizes() != out_sizes) {
    out.resize_(out_sizes);
  }
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == first.scalar_type(),
              "gaudi::cat: out must be contiguous with matching dtype");
  if (out.numel() == 0) return out;

  int64_t outer = 1;
  for (int64_t i = 0; i < d; ++i) outer *= first.size(i);
  int64_t inner_elems = 1;
  for (int64_t i = d + 1; i < ndim; ++i) inner_elems *= first.size(i);
  const int64_t eb = static_cast<int64_t>(first.element_size());
  const int64_t inner_bytes = inner_elems * eb;
  const uint64_t dst_stride = static_cast<uint64_t>(total_cat) * static_cast<uint64_t>(inner_bytes);

  grt_context_t* ctx = get_context(dev);
  auto& st = gaudirt::capi::stream(ctx);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const gaudirt::AddrRef o_ref = gaudirt::capi::to_addr_ref(oa);
  std::vector<at::Tensor> materialized;
  std::vector<TensorSpan> reads;
  reads.reserve(tensors.size());

  int64_t cat_off = 0;
  for (const at::Tensor& t_raw : tensors) {
    const int64_t seg = t_raw.size(d);
    if (seg == 0) continue;
    at::Tensor t = t_raw.is_contiguous() ? t_raw : t_raw.contiguous();
    if (!t_raw.is_contiguous()) materialized.push_back(t);
    const grt_addr_t ta = resolve_tensor_addr(dev, t);
    const gaudirt::AddrRef t_ref = gaudirt::capi::to_addr_ref(ta);
    const size_t t_bytes = tensor_nbytes(t);
    reads.push_back({ta, t_bytes});

    const int64_t row_bytes = seg * inner_bytes;
    const int64_t dst_off = cat_off * inner_bytes;
    if (outer == 1) {
      const bool same_fixed = (oa.patch_id == 0u && ta.patch_id == 0u &&
                               (oa.addr + static_cast<uint64_t>(dst_off)) == ta.addr);
      if (!same_fixed) {
        st.edma_copy(o_ref + dst_off, t_ref, t_bytes);
      }
    } else {
      TORCH_CHECK(row_bytes <= std::numeric_limits<int32_t>::max() &&
                      outer <= std::numeric_limits<int32_t>::max(),
                  "gaudi::cat: 2D EDMA span exceeds INT32_MAX");
      gaudirt::EdmaCopy2DParams ep{};
      ep.dst = o_ref + dst_off;
      ep.src = t_ref;
      ep.row_bytes = static_cast<uint32_t>(row_bytes);
      ep.rows = static_cast<uint32_t>(outer);
      ep.dst_stride = dst_stride;
      ep.src_stride = static_cast<uint64_t>(row_bytes);
      st.edma_copy_2d(ep);
    }
    cat_off += seg;
  }
  track_op(ctx, reads, {{oa, tensor_nbytes(out)}});
  return out;
}

at::Tensor gaudi_cat(const at::ITensorListRef& tensors_ref, int64_t dim) {
  auto tensors = tensors_ref.materialize();
  TORCH_CHECK(!tensors.empty(), "gaudi::cat: expected non-empty list of tensors");
  const at::Tensor& first = tensors[0];
  const int64_t ndim = first.dim();
  TORCH_CHECK(ndim >= 1, "gaudi::cat: zero-dimensional tensor cannot be concatenated");
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(d >= 0 && d < ndim, "gaudi::cat: dim out of range");
  int64_t total_cat = 0;
  for (const at::Tensor& t : tensors) total_cat += t.size(d);
  std::vector<int64_t> out_sizes(first.sizes().begin(), first.sizes().end());
  out_sizes[static_cast<size_t>(d)] = total_cat;
  at::Tensor out = at::empty(out_sizes, first.options());
  return gaudi_cat_out(tensors_ref, dim, out);
}

at::Tensor gaudi_to_copy(const at::Tensor& self,
                         std::optional<at::ScalarType> dtype_opt,
                         std::optional<at::Layout> layout_opt,
                         std::optional<at::Device> device_opt,
                         std::optional<bool> pin_memory_opt,
                         bool non_blocking,
                         std::optional<at::MemoryFormat> memory_format_opt) {
  TORCH_CHECK(!layout_opt.has_value() || *layout_opt == at::kStrided,
              "gaudi::_to_copy: only strided layout supported");
  const at::ScalarType dst_st = dtype_opt.value_or(self.scalar_type());
  const at::Device dst_dev = device_opt.value_or(self.device());
  auto opts = self.options().dtype(dst_st).device(dst_dev);
  if (pin_memory_opt.has_value()) opts = opts.pinned_memory(*pin_memory_opt);

  at::Tensor out = at::empty(self.sizes(), opts, memory_format_opt);
  if (self.numel() == 0) return out;

  // Same-device Gaudi dtype cast via Gaudi2VliwAsm (zero CPU roundtrip, Capture-safe!).
  if (self.device().type() == kGaudiDeviceType && dst_dev.type() == kGaudiDeviceType &&
      self.device().index() == dst_dev.index() && dst_st != self.scalar_type()) {
    const int dev = static_cast<int>(self.device().index());
    require_float_codegen_dtype(self.scalar_type(), "gaudi::_to_copy");
    require_float_codegen_dtype(dst_st, "gaudi::_to_copy");
    at::Tensor src = self.is_contiguous() ? self : self.contiguous();
    const auto in_dt = to_gaudirt_dtype(src.scalar_type(), "gaudi::_to_copy");
    const auto out_dt = to_gaudirt_dtype(dst_st, "gaudi::_to_copy");
    uint32_t rows = 0u, cols = 0u;
    flatten_2d_shape(src, rows, cols);
    const std::string key = "aten_cast_" + aten_dt_tag(in_dt) + "_to_" + aten_dt_tag(out_dt);
    const auto* spec = get_cached_aten_spec(key, [&]() {
      gaudirt::ops::PointwiseBuilder b(key);
      b.output(b.input(in_dt), out_dt);
      return b.build();
    });
    grt_context_t* ctx = get_context(dev);
    const grt_addr_t sa = resolve_tensor_addr(dev, src);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    gaudirt::ops::launch_pointwise(
        gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), *spec,
        {gaudirt::capi::to_addr_ref(sa)}, {gaudirt::capi::to_addr_ref(oa)}, rows, cols);
    track_op(ctx, {{sa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    return out;
  }

  gaudi_copy_from(self, out, non_blocking);
  return out;
}

at::Tensor& gaudi_softmax_out(const at::Tensor& self, int64_t dim, bool half_to_float, at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::_softmax");
  require_gaudi_device(out, "gaudi::_softmax out", dev);
  const int64_t d = (dim < 0) ? (dim + self.dim()) : dim;
  TORCH_CHECK(self.dim() >= 1 && d == self.dim() - 1,
              "gaudi::_softmax: currently supports last-dim softmax (dim=-1)");
  if (out.sizes() != self.sizes()) {
    out.resize_(self.sizes());
  }
  TORCH_CHECK(out.is_contiguous(), "gaudi::_softmax: contiguous output tensor required");
  if (self.numel() == 0) return out;
  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto in_dt = to_gaudirt_dtype(src.scalar_type(), "gaudi::_softmax");
  const auto out_dt = half_to_float ? gaudirt::DType::FP32
                                    : to_gaudirt_dtype(out.scalar_type(), "gaudi::_softmax");
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  grt_context_t* ctx = get_context(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  gaudirt::ops::row_softmax(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(sa), gaudirt::capi::to_addr_ref(oa),
      rows, cols, in_dt, out_dt);
  track_op(ctx, {{sa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
  return out;
}

at::Tensor gaudi_softmax(const at::Tensor& self, int64_t dim, bool half_to_float) {
  auto opts = half_to_float ? self.options().dtype(at::kFloat) : self.options();
  at::Tensor out = at::empty(self.sizes(), opts);
  return gaudi_softmax_out(self, dim, half_to_float, out);
}

enum class ReduceKind { Sum, Mean, Max };

at::Tensor& launch_gaudi_row_reduce_out(const at::Tensor& self,
                                        at::OptionalIntArrayRef dim_opt,
                                        bool keepdim,
                                        ReduceKind kind,
                                        at::Tensor& out,
                                        const char* tag) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(out, tag, dev);
  require_float_codegen_dtype(self.scalar_type(), tag);
  require_float_codegen_dtype(out.scalar_type(), tag);

  const bool reduce_all = (!dim_opt.has_value() || dim_opt->empty());
  std::vector<int64_t> out_sizes;
  uint32_t rows = 0u, cols = 0u;
  if (reduce_all) {
    if (keepdim) out_sizes.assign(static_cast<size_t>(self.dim()), 1);
    TORCH_CHECK(self.numel() <= std::numeric_limits<uint32_t>::max(),
                tag, ": full-tensor reduction numel exceeds uint32_t");
    rows = 1u;
    cols = static_cast<uint32_t>(self.numel());
  } else {
    TORCH_CHECK(self.dim() >= 1 && dim_opt->size() == 1u,
                tag, ": supports full-tensor or single last-dim reduction");
    const int64_t raw_d = (*dim_opt)[0];
    const int64_t d = (raw_d < 0) ? (raw_d + self.dim()) : raw_d;
    TORCH_CHECK(d == self.dim() - 1, tag, ": currently supports full-tensor or dim=-1 reduction");
    for (int64_t i = 0; i + 1 < self.dim(); ++i) out_sizes.push_back(self.size(i));
    if (keepdim) out_sizes.push_back(1);
    flatten_2d_shape(self, rows, cols);
  }
  if (out.sizes() != out_sizes) {
    out.resize_(out_sizes);
  }
  TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");
  if (self.numel() == 0) {
    if (kind == ReduceKind::Sum && out.numel() > 0) out.zero_();
    return out;
  }

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto in_dt = to_gaudirt_dtype(src.scalar_type(), tag);
  const auto out_dt = to_gaudirt_dtype(out.scalar_type(), tag);
  const char* ktag = (kind == ReduceKind::Sum) ? "sum" : (kind == ReduceKind::Mean ? "mean" : "max");
  const std::string key = std::string("aten_r_") + ktag + "_" + aten_dt_tag(in_dt) + "_" + aten_dt_tag(out_dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    gaudirt::ops::RowReduceBuilder b(key);
    auto x = b.input(in_dt);
    gaudirt::ops::Val r = (kind == ReduceKind::Max) ? b.reduce_max(x) : b.reduce_sum(x);
    if (kind == ReduceKind::Mean) r = b.mul(r, b.inv_cols());
    b.output_row_scalar(r, out_dt);
    return b.build();
  });

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  gaudirt::ops::launch_row_reduce(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), *spec,
      {gaudirt::capi::to_addr_ref(xa)}, {gaudirt::capi::to_addr_ref(oa)}, rows, cols);
  track_op(ctx, {{xa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
  return out;
}

at::Tensor gaudi_sum_dim(const at::Tensor& self, at::OptionalIntArrayRef dim,
                         bool keepdim, std::optional<at::ScalarType> dtype) {
  const at::ScalarType out_st = dtype.value_or(self.scalar_type());
  at::Tensor out = at::empty({0}, self.options().dtype(out_st));
  return launch_gaudi_row_reduce_out(self, dim, keepdim, ReduceKind::Sum, out, "gaudi::sum");
}

at::Tensor gaudi_mean_dim(const at::Tensor& self, at::OptionalIntArrayRef dim,
                          bool keepdim, std::optional<at::ScalarType> dtype) {
  const at::ScalarType out_st = dtype.value_or(self.scalar_type());
  at::Tensor out = at::empty({0}, self.options().dtype(out_st));
  return launch_gaudi_row_reduce_out(self, dim, keepdim, ReduceKind::Mean, out, "gaudi::mean");
}

at::Tensor& gaudi_amax_out(const at::Tensor& self, at::IntArrayRef dim,
                           bool keepdim, at::Tensor& out) {
  return launch_gaudi_row_reduce_out(self, dim, keepdim, ReduceKind::Max, out, "gaudi::amax");
}

// -----------------------------------------------------------------------------
// Tier 1 Native Embedding & MME GEMM / BMM / AddMM
// -----------------------------------------------------------------------------

at::Tensor gaudi_embedding(const at::Tensor& weight,
                           const at::Tensor& indices,
                           int64_t /*padding_idx*/,
                           bool /*scale_grad_by_freq*/,
                           bool sparse) {
  TORCH_CHECK(!sparse, "gaudi::embedding: sparse=True is not supported");
  const int dev = require_gaudi_device(weight, "embedding weight");
  require_gaudi_device(indices, "embedding indices", dev);
  TORCH_CHECK(weight.dim() == 2 && weight.is_contiguous(),
              "gaudi::embedding: weight must be contiguous 2D [vocab, hidden]");
  TORCH_CHECK(weight.scalar_type() == at::kBFloat16,
              "gaudi::embedding: weight must be bfloat16");
  TORCH_CHECK(indices.is_contiguous() &&
                  (indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong),
              "gaudi::embedding: indices must be contiguous int32 or int64");

  std::vector<int64_t> out_sizes(indices.sizes().begin(), indices.sizes().end());
  out_sizes.push_back(weight.size(1));
  at::Tensor out = at::empty(out_sizes, weight.options());
  const int64_t num_tokens = indices.numel();
  if (num_tokens == 0) return out;

  const uint32_t vocab_size = static_cast<uint32_t>(weight.size(0));
  const uint32_t hidden_dim = static_cast<uint32_t>(weight.size(1));
  const bool is_i64 = (indices.scalar_type() == at::kLong);

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t wa = resolve_tensor_addr(dev, weight);
  const grt_addr_t ia = resolve_tensor_addr(dev, indices);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  gaudirt::ops::embedding(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(wa),
      gaudirt::capi::to_addr_ref(ia),
      gaudirt::capi::to_addr_ref(oa),
      static_cast<uint32_t>(num_tokens), vocab_size, hidden_dim, is_i64);
  track_op(ctx, {{wa, tensor_nbytes(weight)}, {ia, tensor_nbytes(indices)}},
           {{oa, tensor_nbytes(out)}});
  return out;
}

// Shared 2D/3D MME GEMM helper with zero-copy transposed-B detection (`w.t()` from F.linear!)
void launch_gaudi_gemm(const at::Tensor& a, const at::Tensor& b, at::Tensor& out,
                       bool accumulate, const char* op_name) {
  const int dev = require_gaudi_device(a, op_name);
  require_gaudi_device(b, op_name, dev);
  require_gaudi_device(out, op_name, dev);
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), op_name, ": A and B must share dtype");

  const bool is_3d = (a.dim() == 3);
  TORCH_CHECK((a.dim() == 2 && b.dim() == 2 && out.dim() == 2) ||
                  (a.dim() == 3 && b.dim() == 3 && out.dim() == 3),
              op_name, ": expected 2D or 3D tensors");

  const uint32_t batch = is_3d ? static_cast<uint32_t>(a.size(0)) : 1u;
  const uint32_t M = static_cast<uint32_t>(a.size(is_3d ? 1 : 0));
  const uint32_t K = static_cast<uint32_t>(a.size(is_3d ? 2 : 1));
  const uint32_t bK = static_cast<uint32_t>(b.size(is_3d ? 1 : 0));
  const uint32_t N = static_cast<uint32_t>(b.size(is_3d ? 2 : 1));
  TORCH_CHECK(K == bK, op_name, ": K mismatch ", K, " vs ", bK);
  TORCH_CHECK(static_cast<uint32_t>(out.size(is_3d ? 1 : 0)) == M &&
                  static_cast<uint32_t>(out.size(is_3d ? 2 : 1)) == N,
              op_name, ": output shape mismatch");
  if (is_3d) {
    TORCH_CHECK(static_cast<uint32_t>(b.size(0)) == batch &&
                    static_cast<uint32_t>(out.size(0)) == batch,
                op_name, ": batch dimension mismatch");
  }

  const int row_d = is_3d ? 1 : 0;
  const int col_d = is_3d ? 2 : 1;
  TORCH_CHECK(a.stride(col_d) == 1 && out.stride(col_d) == 1,
              op_name, ": A and out must have unit inner stride");

  bool trans_b = false;
  uint32_t ldb = 0u;
  if (b.stride(col_d) == 1) {
    trans_b = false;
    ldb = static_cast<uint32_t>(b.stride(row_d));
  } else if (b.stride(row_d) == 1) {
    // Zero-copy transposed B view (e.g. `weight.t()` from `torch.nn.functional.linear`)!
    trans_b = true;
    ldb = static_cast<uint32_t>(b.stride(col_d));
  } else {
    TORCH_CHECK(false, op_name, ": B must be row-major or column-major (transposed contiguous)");
  }

  const uint32_t lda = static_cast<uint32_t>(a.stride(row_d));
  const uint32_t ldc = static_cast<uint32_t>(out.stride(row_d));

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t a_addr = resolve_tensor_addr(dev, a);
  const grt_addr_t b_addr = resolve_tensor_addr(dev, b);
  const grt_addr_t c_addr = resolve_tensor_addr(dev, out);

  gaudirt::GemmParams gp{};
  gp.addr_a = gaudirt::capi::to_addr_ref(a_addr);
  gp.addr_b = gaudirt::capi::to_addr_ref(b_addr);
  gp.addr_c = gaudirt::capi::to_addr_ref(c_addr);
  gp.M = M;
  gp.N = N;
  gp.K = K;
  gp.dtype_in = to_gaudirt_dtype(a.scalar_type(), op_name);
  gp.dtype_out = to_gaudirt_dtype(out.scalar_type(), op_name);
  gp.trans_b = trans_b;
  gp.accumulate = accumulate;
  gp.batch = batch;
  gp.lda = (lda == K) ? 0u : lda;
  gp.ldb = (ldb == (trans_b ? K : N)) ? 0u : ldb;
  gp.ldc = (ldc == N) ? 0u : ldc;
  if (is_3d) {
    gp.stride_a = a.stride(0);
    gp.stride_b = b.stride(0);
    gp.stride_c = out.stride(0);
  }

  gaudirt::capi::stream(ctx).gemm(gp);

  const size_t in_eb = static_cast<size_t>(a.element_size());
  const size_t out_eb = static_cast<size_t>(out.element_size());
  auto span_bytes = [&](uint32_t rows, uint32_t fcd, uint32_t ld_eff, int64_t st_b, size_t eb) -> size_t {
    if (batch == 0u || rows == 0u || fcd == 0u) return 0u;
    const size_t bs = (batch > 1u && st_b >= 0) ? static_cast<size_t>(batch - 1u) * static_cast<size_t>(st_b) : 0u;
    return (bs + static_cast<size_t>(rows - 1u) * static_cast<size_t>(ld_eff) + fcd) * eb;
  };
  const size_t a_bytes = span_bytes(M, K, lda, is_3d ? a.stride(0) : -1, in_eb);
  const size_t b_bytes = span_bytes(trans_b ? N : K, trans_b ? K : N, ldb, is_3d ? b.stride(0) : -1, in_eb);
  const size_t c_bytes = span_bytes(M, N, ldc, is_3d ? out.stride(0) : -1, out_eb);
  track_op(ctx, {{a_addr, a_bytes}, {b_addr, b_bytes}}, {{c_addr, c_bytes}});
}

at::Tensor& gaudi_mm_out(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  launch_gaudi_gemm(self, mat2, out, /*accumulate=*/false, "gaudi::mm");
  return out;
}

at::Tensor gaudi_mm(const at::Tensor& self, const at::Tensor& mat2) {
  at::Tensor out = at::empty({self.size(0), mat2.size(1)}, self.options());
  return gaudi_mm_out(self, mat2, out);
}

at::Tensor& gaudi_bmm_out(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  launch_gaudi_gemm(self, mat2, out, /*accumulate=*/false, "gaudi::bmm");
  return out;
}

at::Tensor gaudi_bmm(const at::Tensor& self, const at::Tensor& mat2) {
  at::Tensor out = at::empty({self.size(0), self.size(1), mat2.size(2)}, self.options());
  return gaudi_bmm_out(self, mat2, out);
}

at::Tensor& gaudi_addmm_out(const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
                            const at::Scalar& beta, const at::Scalar& alpha, at::Tensor& out) {
  TORCH_CHECK(alpha.toDouble() == 1.0 && beta.toDouble() == 1.0,
              "gaudi::addmm: only alpha == 1 and beta == 1 are supported");
  if (self.dim() == 2 && self.sizes() == out.sizes() && self.is_contiguous() && out.is_contiguous()) {
    if (self.data_ptr() != out.data_ptr()) {
      gaudi_copy_from(self, out, false);
    }
    launch_gaudi_gemm(mat1, mat2, out, /*accumulate=*/true, "gaudi::addmm");
    return out;
  }
  // 1D bias [N] broadcast: GEMM -> bias_scale_residual_epilogue!
  TORCH_CHECK(self.dim() == 1 && self.size(0) == mat2.size(1) && self.is_contiguous(),
              "gaudi::addmm: self must be [M, N] or 1D bias [N]");
  const int dev = require_gaudi_device(mat1, "addmm");
  require_gaudi_device(self, "addmm bias", dev);
  grt_context_t* ctx = get_context(dev);
  at::Tensor tmp = at::empty({mat1.size(0), mat2.size(1)}, out.options());
  launch_gaudi_gemm(mat1, mat2, tmp, /*accumulate=*/false, "gaudi::addmm");
  const grt_addr_t t_addr = resolve_tensor_addr(dev, tmp);
  const grt_addr_t b_addr = resolve_tensor_addr(dev, self);
  const grt_addr_t o_addr = resolve_tensor_addr(dev, out);
  const auto dt = to_gaudirt_dtype(out.scalar_type(), "gaudi::addmm");
  const auto bdt = to_gaudirt_dtype(self.scalar_type(), "gaudi::addmm");
  gaudirt::ops::bias_scale_residual_epilogue(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(t_addr),
      gaudirt::AddrRef{}, gaudirt::AddrRef{},
      gaudirt::capi::to_addr_ref(b_addr), gaudirt::AddrRef{},
      gaudirt::capi::to_addr_ref(o_addr),
      static_cast<uint32_t>(out.size(0)), static_cast<uint32_t>(out.size(1)),
      dt, dt, bdt);
  track_op(ctx, {{t_addr, tensor_nbytes(tmp)}, {b_addr, tensor_nbytes(self)}},
           {{o_addr, tensor_nbytes(out)}});
  return out;
}

at::Tensor gaudi_addmm(const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
                       const at::Scalar& beta, const at::Scalar& alpha) {
  at::Tensor out = at::empty({mat1.size(0), mat2.size(1)}, mat1.options());
  return gaudi_addmm_out(self, mat1, mat2, beta, alpha, out);
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", TORCH_FN(gaudi_empty_memory_format));
  m.impl("empty_strided", TORCH_FN(gaudi_empty_strided));
  m.impl("resize_", TORCH_FN(gaudi_resize_));
  m.impl("_copy_from", TORCH_FN(gaudi_copy_from));
  m.impl("_copy_from_and_resize", TORCH_FN(gaudi_copy_from_and_resize));
  m.impl("view", TORCH_FN(at::native::view));
  m.impl("as_strided", TORCH_FN(at::native::as_strided_tensorimpl));
  m.impl("_reshape_alias", TORCH_FN(at::native::_reshape_alias));
  m.impl("zero_", TORCH_FN(gaudi_zero_));
  m.impl("fill_.Scalar", TORCH_FN(gaudi_fill_scalar_));
  m.impl("_local_scalar_dense", TORCH_FN(gaudi_local_scalar_dense));
  m.impl("add.Tensor", TORCH_FN(gaudi_add_tensor));
  m.impl("add.out", TORCH_FN(gaudi_add_out));
  m.impl("add_.Tensor", TORCH_FN(gaudi_add_inplace));
  m.impl("add.Scalar", TORCH_FN(gaudi_add_scalar));
  m.impl("add_.Scalar", TORCH_FN(gaudi_add_scalar_inplace));
  m.impl("sub.Tensor", TORCH_FN(gaudi_sub_tensor));
  m.impl("sub.out", TORCH_FN(gaudi_sub_out));
  m.impl("sub_.Tensor", TORCH_FN(gaudi_sub_inplace));
  m.impl("sub.Scalar", TORCH_FN(gaudi_sub_scalar));
  m.impl("sub_.Scalar", TORCH_FN(gaudi_sub_scalar_inplace));
  m.impl("mul.Tensor", TORCH_FN(gaudi_mul_tensor));
  m.impl("mul.out", TORCH_FN(gaudi_mul_out));
  m.impl("mul_.Tensor", TORCH_FN(gaudi_mul_inplace));
  m.impl("mul.Scalar", TORCH_FN(gaudi_mul_scalar));
  m.impl("mul_.Scalar", TORCH_FN(gaudi_mul_scalar_inplace));
  m.impl("div.Tensor", TORCH_FN(gaudi_div_tensor));
  m.impl("div.out", TORCH_FN(gaudi_div_out));
  m.impl("div_.Tensor", TORCH_FN(gaudi_div_inplace));
  m.impl("div.Scalar", TORCH_FN(gaudi_div_scalar));
  m.impl("div_.Scalar", TORCH_FN(gaudi_div_scalar_inplace));
  m.impl("neg", TORCH_FN(gaudi_neg));
  m.impl("neg.out", TORCH_FN(gaudi_neg_out));
  m.impl("abs", TORCH_FN(gaudi_abs));
  m.impl("abs.out", TORCH_FN(gaudi_abs_out));
  m.impl("exp", TORCH_FN(gaudi_exp));
  m.impl("exp.out", TORCH_FN(gaudi_exp_out));
  m.impl("reciprocal", TORCH_FN(gaudi_reciprocal));
  m.impl("reciprocal.out", TORCH_FN(gaudi_reciprocal_out));
  m.impl("rsqrt", TORCH_FN(gaudi_rsqrt));
  m.impl("rsqrt.out", TORCH_FN(gaudi_rsqrt_out));
  m.impl("sqrt", TORCH_FN(gaudi_sqrt));
  m.impl("sqrt.out", TORCH_FN(gaudi_sqrt_out));
  m.impl("silu", TORCH_FN(gaudi_silu));
  m.impl("silu.out", TORCH_FN(gaudi_silu_out));
  m.impl("sigmoid", TORCH_FN(gaudi_sigmoid));
  m.impl("sigmoid.out", TORCH_FN(gaudi_sigmoid_out));
  m.impl("tanh", TORCH_FN(gaudi_tanh));
  m.impl("tanh.out", TORCH_FN(gaudi_tanh_out));
  m.impl("relu", TORCH_FN(gaudi_relu));
  m.impl("relu_", TORCH_FN(gaudi_relu_inplace));
  m.impl("gelu", TORCH_FN(gaudi_gelu));
  m.impl("gelu.out", TORCH_FN(gaudi_gelu_out));
  m.impl("clamp.out", TORCH_FN(gaudi_clamp_out));
  m.impl("_softmax", TORCH_FN(gaudi_softmax));
  m.impl("_softmax.out", TORCH_FN(gaudi_softmax_out));
  m.impl("sum.dim_IntList", TORCH_FN(gaudi_sum_dim));
  m.impl("mean.dim", TORCH_FN(gaudi_mean_dim));
  m.impl("amax.out", TORCH_FN(gaudi_amax_out));
  m.impl("arange.start_out", TORCH_FN(gaudi_arange_start_out));
  m.impl("cat", TORCH_FN(gaudi_cat));
  m.impl("cat.out", TORCH_FN(gaudi_cat_out));
  m.impl("_to_copy", TORCH_FN(gaudi_to_copy));
  m.impl("embedding", TORCH_FN(gaudi_embedding));
  m.impl("mm", TORCH_FN(gaudi_mm));
  m.impl("mm.out", TORCH_FN(gaudi_mm_out));
  m.impl("bmm", TORCH_FN(gaudi_bmm));
  m.impl("bmm.out", TORCH_FN(gaudi_bmm_out));
  m.impl("addmm", TORCH_FN(gaudi_addmm));
  m.impl("addmm.out", TORCH_FN(gaudi_addmm_out));
}

}  // namespace torch_gaudirt
