// SPDX-License-Identifier: Apache-2.0
// Demand-driven PyTorch PrivateUse1 ('gaudi') ATen registrations backed directly
// by GaudiRT L0/L1/L2 (MME, 5xEDMA, Gaudi2VliwAsm Codegen, Pure-VLIW Indexing, AOT)
// + L3a libgaudirt_c.so (zero FlashInfer, zero Synapse, zero HCL, zero tpc-clang).
#include "gaudi_runtime.hpp"
#include "grt_codegen_c.hpp"

#include <ATen/EmptyTensor.h>
#include <ATen/ExpandUtils.h>
#include <ATen/NativeFunctions.h>
#include <ATen/native/ResizeCommon.h>
#include <ATen/native/RangeUtils.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/empty.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace torch_gaudirt {

namespace {

// Forward declarations for helpers shared across sections.
at::Tensor gaudi_copy_from(const at::Tensor& self, const at::Tensor& dst, bool non_blocking);
at::Tensor gaudi_to_copy(const at::Tensor& self,
                         std::optional<at::ScalarType> dtype_opt,
                         std::optional<at::Layout> layout_opt,
                         std::optional<at::Device> device_opt,
                         std::optional<bool> pin_memory_opt,
                         bool non_blocking,
                         std::optional<at::MemoryFormat> memory_format_opt);
at::Tensor gaudi_cast_same_device(const at::Tensor& self, at::ScalarType dst_st);
at::Tensor gaudi_index_select(const at::Tensor& self, int64_t dim, const at::Tensor& index);
at::Tensor gaudi_div_scalar_mode(const at::Tensor& self, const at::Scalar& other,
                                 std::optional<c10::string_view> rounding_mode);
void launch_gaudi_gemm(const at::Tensor& a, const at::Tensor& b, at::Tensor& out,
                       bool accumulate, const char* op_name);

template <typename BuildFn>
const grt_codegen_spec_t* get_cached_aten_spec(
    const std::string& key,
    BuildFn&& build_fn) {
  static std::mutex mu;
  static std::unordered_map<std::string, CodegenSpecHandle> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second.get();
  auto [ins, _] = cache.emplace(key, build_fn());
  return ins->second.get();
}

std::string aten_dt_tag(uint32_t dt) {
  switch (dt) {
    case GRT_DTYPE_BF16:    return "bf16";
    case GRT_DTYPE_FP32:    return "f32";
    case GRT_DTYPE_FP16:    return "f16";
    case GRT_DTYPE_INT32:   return "i32";
    case GRT_DTYPE_UINT8:   return "u8";
    case GRT_DTYPE_FP8_143: return "fp8";
    default:                return "other";
  }
}

const char* bcast_tag(uint32_t bc) {
  switch (bc) {
    case GRT_CG_FULL_2D: return "f";
    case GRT_CG_COL_VEC: return "c";
    case GRT_CG_ROW_VEC: return "r";
    default:             return "o";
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

bool is_float_codegen_dtype(at::ScalarType st) noexcept {
  return st == at::kBFloat16 || st == at::kFloat || st == at::kHalf;
}

bool is_codegen_dtype(at::ScalarType st) noexcept {
  return st == at::kBFloat16 || st == at::kFloat || st == at::kHalf ||
         st == at::kInt || st == at::kByte || st == at::kBool;
}

void require_float_codegen_dtype(at::ScalarType st, const char* op_name) {
  TORCH_CHECK(is_float_codegen_dtype(st),
              op_name, ": requires bfloat16, float32, or float16 (got ", st, ")");
}

void require_codegen_dtype(at::ScalarType st, const char* op_name) {
  TORCH_CHECK(is_codegen_dtype(st),
              op_name, ": unsupported Codegen dtype ", st);
}

// -----------------------------------------------------------------------------
// Tier 1 Core Storage, Allocation, Resize, Async/Capture-Safe Fill, Copy, Clone, Repeat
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
  ScopedContext ctx(dev);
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
    {
      PreparedOpScope prep_op(ctx, {{sa, copy_bytes}}, {{da, copy_bytes}});
      check_grt(grt_stream_edma_copy(ctx,
          da, sa, copy_bytes), "grt_stream_edma_copy");
      prep_op.commit();
    }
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

// Asynchronous 24xTPC VLIW constant fill (works identically in Eager & Graph Capture!).
void launch_vliw_const_fill(int dev,
                            const grt_addr_t& oa,
                            size_t nbytes,
                            uint32_t rows,
                            uint32_t cols,
                            uint32_t dt,
                            float val_f32) {
  const std::string key = "aten_fill_" + aten_dt_tag(dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    b.output(b.scalar_f32(), dt);
    return b.build();
  });
  ScopedContext ctx(dev);
  {
    PreparedOpScope prep_op(ctx, {}, {{oa, nbytes}});
    launch_codegen_c(ctx, spec,
        {}, {oa}, rows, cols, {(val_f32)});
    prep_op.commit();
  }
}

at::Tensor& gaudi_fill_scalar_(at::Tensor& self, const at::Scalar& value) {
  const int dev = require_gaudi_device(self, "gaudi::fill_.Scalar");
  if (self.numel() == 0) return self;
  if (!self.is_contiguous()) {
    at::Tensor tmp = at::empty(self.sizes(), self.options());
    gaudi_fill_scalar_(tmp, value);
    gaudi_copy_from(tmp, self, false);
    return self;
  }

  const auto st = self.scalar_type();
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(self, rows, cols);
  const grt_addr_t oa = resolve_tensor_addr(dev, self);
  const size_t nb = tensor_nbytes(self);

  // Fast asynchronous 24xTPC VLIW fill (0 host sync, 100% Capture-safe!).
  if (st == at::kBFloat16 || st == at::kFloat || st == at::kHalf) {
    launch_vliw_const_fill(dev, oa, nb, rows, cols,
                           to_grt_dtype(st, "gaudi::fill_.Scalar"), value.toFloat());
    return self;
  }
  if (st == at::kBool) {
    launch_vliw_const_fill(dev, oa, nb, rows, cols, GRT_DTYPE_UINT8,
                           value.toBool() ? 1.0f : 0.0f);
    return self;
  }
  if (st == at::kByte) {
    const uint8_t b = static_cast<uint8_t>(value.toLong() & 0xFF);
    launch_vliw_const_fill(dev, oa, nb, rows, cols, GRT_DTYPE_UINT8, static_cast<float>(b));
    return self;
  }
  if (st == at::kChar) {
    const uint8_t b = static_cast<uint8_t>(static_cast<int8_t>(value.toLong()));
    launch_vliw_const_fill(dev, oa, nb, rows, cols, GRT_DTYPE_UINT8, static_cast<float>(b));
    return self;
  }
  if (st == at::kFloat8_e4m3fn) {
    const c10::Float8_e4m3fn v(value.toFloat());
    launch_vliw_const_fill(dev, oa, nb, rows, cols, GRT_DTYPE_UINT8, static_cast<float>(v.x));
    return self;
  }
  if (st == at::kFloat8_e5m2) {
    const c10::Float8_e5m2 v(value.toFloat());
    launch_vliw_const_fill(dev, oa, nb, rows, cols, GRT_DTYPE_UINT8, static_cast<float>(v.x));
    return self;
  }
  if (st == at::kFloat8_e8m0fnu) {
    const c10::Float8_e8m0fnu v(value.toFloat());
    launch_vliw_const_fill(dev, oa, nb, rows, cols, GRT_DTYPE_UINT8, static_cast<float>(v.x));
    return self;
  }
  if (st == at::kInt) {
    TORCH_CHECK(self.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "gaudi::fill_.Scalar: numel exceeds INT32_MAX");
    const int32_t v32 = static_cast<int32_t>(value.toLong());
    ScopedContext ctx(dev);
    {
      PreparedOpScope prep_op(ctx, {}, {{oa, nb}});
      check_grt(grt_op_i32_binary(
                    ctx, kNullGrtAddr, kNullGrtAddr, oa,
                    static_cast<uint32_t>(self.numel()), GRT_I32_FILL,
                    /*b_is_scalar=*/1u, v32, /*scalar_on_lhs=*/0u),
                "grt_op_i32_binary(Fill)");
      prep_op.commit();
    }
    return self;
  }
  if (st == at::kLong) {
    TORCH_CHECK(self.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "gaudi::fill_.Scalar: numel exceeds INT32_MAX");
    const int64_t v64 = value.toLong();
    ScopedContext ctx(dev);
    {
      PreparedOpScope prep_op(ctx, {}, {{oa, nb}});
      check_grt(grt_op_i64_binary(
                    ctx, kNullGrtAddr, kNullGrtAddr, oa,
                    static_cast<uint32_t>(self.numel()), GRT_I64_FILL,
                    /*b_is_scalar=*/1u, v64, /*scalar_on_lhs=*/0u),
                "grt_op_i64_binary(Fill)");
      prep_op.commit();
    }
    return self;
  }
  TORCH_CHECK(false, "gaudi::fill_.Scalar: unsupported dtype ", st);
}

at::Tensor& gaudi_zero_(at::Tensor& self) {
  return gaudi_fill_scalar_(self, at::Scalar(0));
}

at::Tensor& gaudi_fill_tensor_(at::Tensor& self, const at::Tensor& value) {
  TORCH_CHECK(value.dim() == 0, "gaudi::fill_.Tensor: value must be a 0-dim scalar tensor");
  if (value.device().type() == kGaudiDeviceType) {
    at::Tensor v = (value.scalar_type() == self.scalar_type())
                       ? value
                       : gaudi_cast_same_device(value, self.scalar_type());
    gaudi_copy_from(v.expand(self.sizes()), self, false);
    return self;
  }
  return gaudi_fill_scalar_(self, value.item());
}

// Checks whether a tensor collapses cleanly at `split` into a 2D strided matrix.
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
  if (base_stride < 0) base_stride = inner;
  if (base_stride < inner) return false;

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

size_t compute_strided_span_bytes(const at::Tensor& t) {
  if (t.numel() == 0) return 0u;
  int64_t max_off = 0;
  for (int64_t d = 0; d < t.dim(); ++d) {
    if (t.size(d) > 1) {
      TORCH_CHECK(t.stride(d) >= 0, "gaudi::_copy_from: negative strides are not supported");
      max_off += (t.size(d) - 1) * t.stride(d);
    }
  }
  return static_cast<size_t>(max_off + 1) * static_cast<size_t>(t.element_size());
}

void release_pinned_cpu_tensor(void* p) noexcept {
  delete static_cast<at::Tensor*>(p);
}

at::Tensor gaudi_copy_from(const at::Tensor& self, const at::Tensor& dst, bool non_blocking) {
  if (self.sizes() != dst.sizes()) {
    if (self.numel() == 1 && dst.numel() == 1) {
      return gaudi_copy_from(self.reshape(dst.sizes()), dst, non_blocking);
    }
    return gaudi_copy_from(self.expand(dst.sizes()), dst, non_blocking);
  }
  if (self.numel() == 0) return dst;

  const bool src_gaudi = (self.device().type() == kGaudiDeviceType);
  const bool dst_gaudi = (dst.device().type() == kGaudiDeviceType);

  if (!src_gaudi && dst_gaudi) {
    const int dev = require_gaudi_device(dst, "copy_from dst");
    // Prepare contiguous CPU source outside the per-device context lock so multi-threaded
    // weight loaders overlap CPU dtype conversion/packing across threads.
    at::Tensor src_cpu = self.to(at::kCPU, dst.scalar_type(), /*non_blocking=*/false, /*copy=*/false).contiguous();
    ScopedContext ctx(dev);
    TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
                "gaudi::_copy_from(CPU->Gaudi): host-to-device copy is not supported during torch.gaudi.graph capture");
    const size_t staged_tx_limit = grt_copy_h2d_async_max_bytes();
    auto copy_h2d_contig = [&](uint64_t dst_addr, size_t nbytes) {
      uint64_t src_dev_va = 0ull;
      const bool is_pinned =
          lookup_pinned_host_dev_addr(dev, src_cpu.data_ptr(), nbytes, &src_dev_va);
      if (is_pinned && (non_blocking || nbytes > staged_tx_limit)) {
        if (!non_blocking) {
          // Check before submitting so forbid_sync() fails cleanly without leaving DMA in flight.
          check_sync_allowed("copy_from(H2D pinned blocking)");
        }
        auto* src_pin = new at::Tensor(src_cpu);
        const int32_t rc = grt_copy_h2d_pinned_async_v2(
            ctx, dst_addr, src_dev_va, nbytes, src_pin, &release_pinned_cpu_tensor);
        if (rc != GRT_OK) {
          if (rc != GRT_ERR_INFLIGHT) {
            delete src_pin;
          }
          check_grt(rc, "grt_copy_h2d_pinned_async_v2");
        }
        if (!non_blocking) {
          // Synchronous copy_(..., non_blocking=False) promises immediate CPU mutation safety.
          check_grt(grt_context_sync(ctx), "grt_context_sync");
        }
        return;
      }
      if (nbytes <= staged_tx_limit) {
        // Immediate staged async H2D: copies src_cpu into the pinned TX ring and rings the
        // PDMA doorbell before returning (safe for immediate caller mutation/free).
        check_grt(grt_copy_h2d_async(ctx, dst_addr, src_cpu.data_ptr(), nbytes),
                  "grt_copy_h2d_async");
      } else {
        // Unpinned H2D exceeding the single-shot TX ring staging limit requires a blocking copy
        // (grt_copy_h2d_async returns GRT_ERR_UNSUPPORTED rather than silently synchronizing).
        check_sync_allowed("copy_from(H2D unpinned)");
        check_grt(grt_copy_h2d(ctx, dst_addr, src_cpu.data_ptr(), nbytes), "grt_copy_h2d");
      }
    };
    if (dst.is_contiguous()) {
      copy_h2d_contig(reinterpret_cast<uint64_t>(dst.data_ptr()), tensor_nbytes(dst));
      return dst;
    }
    at::Tensor tmp = at::empty(dst.sizes(), dst.options());
    copy_h2d_contig(reinterpret_cast<uint64_t>(tmp.data_ptr()), tensor_nbytes(tmp));
    return gaudi_copy_from(tmp, dst, false);
  }

  if (src_gaudi && !dst_gaudi) {
    const int dev = require_gaudi_device(self, "copy_from src");
    ScopedContext ctx(dev);
    TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
                "gaudi::_copy_from(Gaudi->CPU): device-to-host readback is not supported during torch.gaudi.graph capture");
    at::Tensor src_c = self.is_contiguous() ? self : self.contiguous();
    if (dst.scalar_type() == src_c.scalar_type() && dst.is_contiguous()) {
      const size_t nbytes = tensor_nbytes(src_c);
      uint64_t dst_dev_va = 0ull;
      if (lookup_pinned_host_dev_addr(dev, dst.data_ptr(), nbytes, &dst_dev_va)) {
        if (!non_blocking) {
          // Check before submitting so forbid_sync() fails cleanly without leaving DMA in flight.
          check_sync_allowed("copy_from(D2H pinned blocking)");
        }
        auto* dst_pin = new at::Tensor(dst);
        const int32_t rc = grt_copy_d2h_pinned_async_v2(
            ctx, dst_dev_va, reinterpret_cast<uint64_t>(src_c.data_ptr()),
            nbytes, dst_pin, &release_pinned_cpu_tensor);
        if (rc != GRT_OK) {
          if (rc != GRT_ERR_INFLIGHT) {
            delete dst_pin;
          }
          check_grt(rc, "grt_copy_d2h_pinned_async_v2");
        }
        if (!non_blocking) {
          check_grt(grt_context_sync(ctx), "grt_context_sync");
          check_grt(grt_context_check_and_clear_oob(ctx), "grt_context_check_and_clear_oob");
        }
      } else {
        // Unpinned D2H cannot complete asynchronously in hardware without deferred host staging;
        // perform an explicit synchronous copy (guarded by check_sync_allowed).
        check_sync_allowed("copy_from(D2H)");
        check_grt(
            grt_copy_d2h(ctx, dst.data_ptr(),
                         reinterpret_cast<uint64_t>(src_c.data_ptr()), nbytes),
            "grt_copy_d2h");
        check_grt(grt_context_check_and_clear_oob(ctx), "grt_context_check_and_clear_oob");
      }
    } else {
      check_sync_allowed("copy_from(D2H)");
      at::Tensor tmp = at::empty(src_c.sizes(), src_c.options().device(at::kCPU));
      check_grt(
          grt_copy_d2h(ctx, tmp.data_ptr(),
                       reinterpret_cast<uint64_t>(src_c.data_ptr()), tensor_nbytes(src_c)),
          "grt_copy_d2h");
      check_grt(grt_context_check_and_clear_oob(ctx), "grt_context_check_and_clear_oob");
      const_cast<at::Tensor&>(dst).copy_(tmp);
    }
    return dst;
  }

  if (src_gaudi && dst_gaudi) {
    const int dev = require_gaudi_device(self, "copy_from src");
    require_gaudi_device(dst, "copy_from dst", dev);
    if (self.scalar_type() != dst.scalar_type()) {
      // Zero-allocation direct 2D-EDMA narrowing for contiguous INT64 -> INT32
      // (little-endian low 32 bits, stride 8B -> 4B; hot path for decode metadata).
      if (self.scalar_type() == at::kLong && dst.scalar_type() == at::kInt &&
          self.is_contiguous() && dst.is_contiguous()) {
        const uint64_t n = static_cast<uint64_t>(self.numel());
        if (n <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
          ScopedContext ctx(dev);
          const grt_addr_t da = resolve_tensor_addr(dev, dst);
          const grt_addr_t sa = resolve_tensor_addr(dev, self);
          grt_edma_copy_2d_params_t ep{};
          ep.dst = da;
          ep.src = sa;
          ep.row_bytes = 4u;
          ep.rows = static_cast<uint32_t>(n);
          ep.dst_stride = 4u;
          ep.src_stride = 8u;
          {
            PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(self)}}, {{da, tensor_nbytes(dst)}});
            check_grt(grt_stream_edma_copy_2d(ctx, &ep), "grt_stream_edma_copy_2d");
            prep_op.commit();
          }
          return dst;
        }
      }
      at::Tensor casted = gaudi_cast_same_device(self, dst.scalar_type());
      return gaudi_copy_from(casted, dst, false);
    }
    ScopedContext ctx(dev);
    const grt_addr_t da = resolve_tensor_addr(dev, dst);
    const grt_addr_t sa = resolve_tensor_addr(dev, self);
    const bool same_fixed = (da.patch_id == 0u && sa.patch_id == 0u && da.addr == sa.addr);
    const bool same_patch = (da.patch_id != 0u && da.patch_id == sa.patch_id &&
                             da.graph_id == sa.graph_id && da.patch_offset == sa.patch_offset);

    if (self.is_contiguous() && dst.is_contiguous()) {
      if (same_fixed || same_patch) return dst;
      const size_t nbytes = tensor_nbytes(dst);
      {
        PreparedOpScope prep_op(ctx, {{sa, nbytes}}, {{da, nbytes}});
        check_grt(grt_stream_edma_copy(ctx,
            da, sa, nbytes), "grt_stream_edma_copy");
        prep_op.commit();
      }
      return dst;
    }

    // Fast 2D strided D2D copy via single hardware 5xEDMA op.
    Strided2DView sv{}, dv{};
    bool matched = false;
    for (int64_t split = self.dim() - 1; split >= 1; --split) {
      if (try_as_strided_2d(self, split, sv) && try_as_strided_2d(dst, split, dv)) {
        matched = true;
        break;
      }
    }
    if (matched) {
      if ((same_fixed || same_patch) && sv.row_stride_bytes == dv.row_stride_bytes) {
        return dst;
      }
      grt_edma_copy_2d_params_t ep{};
      ep.dst = da;
      ep.src = sa;
      ep.row_bytes = sv.row_bytes;
      ep.rows = sv.rows;
      ep.dst_stride = dv.row_stride_bytes;
      ep.src_stride = sv.row_stride_bytes;
      {
        PreparedOpScope prep_op(ctx, {{sa, sv.span_bytes}}, {{da, dv.span_bytes}});
        check_grt(grt_stream_edma_copy_2d(ctx, &ep), "grt_stream_edma_copy_2d");
        prep_op.commit();
      }
      return dst;
    }

    // Fast 24-core 0-LUT 256B-SIMD batched 2D transpose (`eff_eb` in {1, 2, 4, 8, 16} bytes):
    // handles both `x.transpose(-2, -1).contiguous()` / `x.movedim(1, -1).contiguous()` on any
    // 1/2/4/8/16-byte dtype AND outer transposes with contiguous trailing inner blocks of
    // 2/4/8/16 bytes (e.g. `[1014, 8112, 8]` BF16 -> `[8112, 1014, 8]` BF16 as 16B elements)
    // in 1 single 256B-vectorized TPC launch with gcd-aligned 24-core partitioning.
    if (dst.is_contiguous() && self.dim() >= 2) {
      const int64_t raw_eb = static_cast<int64_t>(self.element_size());
      int64_t inner_elems = 1;
      int64_t d_hi = self.dim() - 1;
      while (d_hi >= 0) {
        const int64_t sz = self.size(d_hi);
        if (sz == 1) {
          --d_hi;
          continue;
        }
        if (self.stride(d_hi) == inner_elems) {
          inner_elems *= sz;
          --d_hi;
        } else {
          break;
        }
      }
      const int64_t eff_eb = inner_elems * raw_eb;
      if ((eff_eb == 1 || eff_eb == 2 || eff_eb == 4 || eff_eb == 8 || eff_eb == 16) &&
          d_hi >= 1) {
        int64_t d_r = d_hi;
        while (d_r >= 0 && self.size(d_r) == 1) --d_r;
        int64_t d_c = d_r - 1;
        while (d_c >= 0 && self.size(d_c) == 1) --d_c;
        if (d_r > d_c && d_c >= 0) {
          const int64_t R = self.size(d_r);
          const int64_t C = self.size(d_c);
          const int64_t word_mult = (eff_eb > 4) ? (eff_eb / 4) : 1;
          if (R > 1 && C > 1 &&
              self.stride(d_c) == inner_elems &&
              self.stride(d_r) == C * inner_elems &&
              R * word_mult <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
              C * word_mult <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
              static_cast<uint64_t>(R) * static_cast<uint64_t>(C) * static_cast<uint64_t>(word_mult) <=
                  static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            bool outer_contig = true;
            int64_t exp_stride = R * C * inner_elems;
            int64_t batch = 1;
            for (int64_t d = d_c - 1; d >= 0; --d) {
              const int64_t sz = self.size(d);
              if (sz > 1 && self.stride(d) != exp_stride) {
                outer_contig = false;
                break;
              }
              batch *= sz;
              exp_stride *= sz;
            }
            if (outer_contig && batch <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
              const size_t nbytes = tensor_nbytes(dst);
              if (self.storage().is_alias_of(dst.storage())) {
                at::Tensor tmp = at::empty(dst.sizes(), dst.options());
                const grt_addr_t ta = resolve_tensor_addr(dev, tmp);
                {
                  PreparedOpScope prep_op(ctx, {{sa, nbytes}}, {{ta, nbytes}});
                  check_grt(grt_op_transpose_batched(
                                ctx, sa, ta,
                                static_cast<uint32_t>(batch), static_cast<uint32_t>(R),
                                static_cast<uint32_t>(C), static_cast<uint32_t>(eff_eb)),
                            "grt_op_transpose_batched");
                  prep_op.commit();
                }
                {
                  PreparedOpScope prep_op(ctx, {{ta, nbytes}}, {{da, nbytes}});
                  check_grt(grt_stream_edma_copy(ctx, da, ta, nbytes), "grt_stream_edma_copy");
                  prep_op.commit();
                }
              } else {
                {
                  PreparedOpScope prep_op(ctx, {{sa, nbytes}}, {{da, nbytes}});
                  check_grt(grt_op_transpose_batched(
                                ctx, sa, da,
                                static_cast<uint32_t>(batch), static_cast<uint32_t>(R),
                                static_cast<uint32_t>(C), static_cast<uint32_t>(eff_eb)),
                            "grt_op_transpose_batched");
                  prep_op.commit();
                }
              }
              return dst;
            }
          }
        }
      }
    }

    // Fast O(1)-op broadcast copy when `self` is a 1-element view expanded to any shape
    // (every dim with size > 1 has stride == 0; works in Eager & Capture with zero CPU sync!).
    bool is_scalar_bcast = dst.is_contiguous();
    for (int64_t d = 0; is_scalar_bcast && d < self.dim(); ++d) {
      if (self.size(d) > 1 && self.stride(d) != 0) is_scalar_bcast = false;
    }
    if (is_scalar_bcast) {
      if (self.scalar_type() == at::kLong) {
        const uint32_t n = static_cast<uint32_t>(dst.numel());
        const std::string key = "aten_bcast1_u64_raw";
        const auto* spec = get_cached_aten_spec(key, [&]() {
          PointwiseBuilderC b(key);
          b.output(b.input(GRT_DTYPE_FP32, GRT_CG_COL_VEC), GRT_DTYPE_FP32);
          return b.build();
        });
        {
          PreparedOpScope prep_op(ctx, {{sa, 8u}}, {{da, tensor_nbytes(dst)}});
          launch_codegen_c(ctx, spec,
              {sa}, {da}, n, 2u);
          prep_op.commit();
        }
        return dst;
      }
      if (is_codegen_dtype(self.scalar_type())) {
        const auto dt = (self.element_size() == 4)
            ? static_cast<uint32_t>(GRT_DTYPE_FP32)
            : to_grt_dtype(self.scalar_type(), "gaudi::_copy_from");
        uint32_t rows = 0u, cols = 0u;
        flatten_2d_shape(dst, rows, cols);
        const std::string key_r = "aten_bcast1_r_" + aten_dt_tag(dt);
        const auto* spec_r = get_cached_aten_spec(key_r, [&]() {
          PointwiseBuilderC b(key_r);
          b.output(b.input(dt, GRT_CG_ROW_VEC), dt);
          return b.build();
        });
        if (rows == 1u) {
          {
            PreparedOpScope prep_op(ctx, {{sa, static_cast<size_t>(self.element_size())}}, {{da, tensor_nbytes(dst)}});
            launch_codegen_c(ctx, spec_r,
                {sa}, {da}, 1u, cols);
            prep_op.commit();
          }
          return dst;
        }
        at::Tensor row_tmp = at::empty({static_cast<int64_t>(cols)}, dst.options());
        const grt_addr_t ta = resolve_tensor_addr(dev, row_tmp);
        {
          PreparedOpScope prep_op(ctx, {{sa, static_cast<size_t>(self.element_size())}}, {{ta, tensor_nbytes(row_tmp)}});
          launch_codegen_c(ctx, spec_r,
              {sa}, {ta}, 1u, cols);
          prep_op.commit();
        }
        const std::string key_c = "aten_bcast1_c_" + aten_dt_tag(dt);
        const auto* spec_c = get_cached_aten_spec(key_c, [&]() {
          PointwiseBuilderC b(key_c);
          b.output(b.input(dt, GRT_CG_COL_VEC), dt);
          return b.build();
        });
        {
          PreparedOpScope prep_op(ctx, {{ta, tensor_nbytes(row_tmp)}}, {{da, tensor_nbytes(dst)}});
          launch_codegen_c(ctx, spec_c,
              {ta}, {da}, rows, cols);
          prep_op.commit();
        }
        return dst;
      }
    }

    // Fast O(1)-op broadcast copies for arbitrary leading-dim, trailing-dim, or middle-dim
    // `.expand()` views (eliminates the 4096-slice EDMA limit in Eager & Capture!).
    if (dst.is_contiguous() && self.dim() >= 2 && !self.storage().is_alias_of(dst.storage())) {
      const int64_t esz = static_cast<int64_t>(self.element_size());
      const int64_t nd = self.dim();

      // If `self` has any zero-stride broadcast dims AND its un-broadcasted base is
      // non-contiguous (e.g. `primes[:, i].expand(T, ...)` with strides `[0, 24, 1]`),
      // materialize the compact base ONCE so Pattern A/B/C broadcasts in O(1) ops.
      bool has_bcast_dim = false;
      std::vector<int64_t> unb_sz(static_cast<size_t>(nd));
      std::vector<int64_t> unb_st(static_cast<size_t>(nd));
      for (int64_t d = 0; d < nd; ++d) {
        if (self.size(d) > 1 && self.stride(d) == 0) {
          has_bcast_dim = true;
          unb_sz[static_cast<size_t>(d)] = 1;
          unb_st[static_cast<size_t>(d)] = 0;
        } else {
          unb_sz[static_cast<size_t>(d)] = self.size(d);
          unb_st[static_cast<size_t>(d)] = self.stride(d);
        }
      }
      if (has_bcast_dim) {
        at::Tensor unb = self.as_strided(unb_sz, unb_st, self.storage_offset());
        if (!unb.is_contiguous()) {
          at::Tensor base = unb.contiguous();
          return gaudi_copy_from(base.expand(dst.sizes()), dst, false);
        }
      }

      // Pattern A: trailing contiguous suffix of C elements repeated R times (`strides = [0,..,0, ..., 1]`).
      {
        int64_t exp_s = 1;
        int64_t s_idx = nd;
        for (int64_t d = nd - 1; d >= 0; --d) {
          const int64_t sz = self.size(d);
          if (sz == 1 || self.stride(d) == exp_s) {
            exp_s *= sz;
            s_idx = d;
          } else {
            break;
          }
        }
        bool lead_zero = (s_idx > 0 && s_idx < nd);
        for (int64_t d = 0; lead_zero && d < s_idx; ++d) {
          if (self.size(d) > 1 && self.stride(d) != 0) lead_zero = false;
        }
        if (lead_zero) {
          const int64_t C = exp_s;
          const int64_t R = dst.numel() / C;
          if (R > 1 && R <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            uint32_t copy_dt = GRT_DTYPE_FP32;
            int64_t col_mult = 1;
            bool ok = false;
            if (esz == 4 || esz == 8 || esz == 16) {
              copy_dt = GRT_DTYPE_FP32;
              col_mult = esz / 4;
              ok = true;
            } else if (esz == 2) {
              copy_dt = (self.scalar_type() == at::kHalf) ? GRT_DTYPE_FP16 : GRT_DTYPE_BF16;
              ok = true;
            } else if (esz == 1) {
              copy_dt = GRT_DTYPE_UINT8;
              ok = true;
            }
            if (ok && C * col_mult <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
              const uint32_t rows = static_cast<uint32_t>(R);
              const uint32_t cols = static_cast<uint32_t>(C * col_mult);
              const std::string key = "aten_bcast_colvec_" + aten_dt_tag(copy_dt);
              const auto* spec = get_cached_aten_spec(key, [&]() {
                PointwiseBuilderC b(key);
                b.output(b.input(copy_dt, GRT_CG_COL_VEC), copy_dt);
                return b.build();
              });
              {
                PreparedOpScope prep_op(ctx, {{sa, static_cast<size_t>(C * esz)}}, {{da, tensor_nbytes(dst)}});
                launch_codegen_c(ctx, spec,
                    {sa}, {da}, rows, cols);
                prep_op.commit();
              }
              return dst;
            }
          }
        }
      }

      // Pattern B: leading contiguous prefix of R elements repeated C times (`strides = [..., 1, 0,..,0]`).
      {
        int64_t C = 1;
        int64_t s_idx = nd;
        for (int64_t d = nd - 1; d >= 0; --d) {
          const int64_t sz = self.size(d);
          if (sz == 1 || self.stride(d) == 0) {
            C *= sz;
            s_idx = d;
          } else {
            break;
          }
        }
        bool lead_contig = (s_idx > 0 && s_idx < nd && C > 1);
        int64_t exp_s = 1;
        for (int64_t d = s_idx - 1; lead_contig && d >= 0; --d) {
          const int64_t sz = self.size(d);
          if (sz > 1 && self.stride(d) != exp_s) lead_contig = false;
          exp_s *= sz;
        }
        if (lead_contig) {
          const int64_t R = exp_s;
          if (R >= 1 && R <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
              C <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            if (esz == 4 || esz == 2 || esz == 1) {
              const uint32_t copy_dt =
                  (esz == 4) ? GRT_DTYPE_FP32
                  : (esz == 1) ? GRT_DTYPE_UINT8
                  : ((self.scalar_type() == at::kHalf) ? GRT_DTYPE_FP16 : GRT_DTYPE_BF16);
              const std::string key = "aten_bcast_rowvec_" + aten_dt_tag(copy_dt);
              const auto* spec = get_cached_aten_spec(key, [&]() {
                PointwiseBuilderC b(key);
                b.output(b.input(copy_dt, GRT_CG_ROW_VEC), copy_dt);
                return b.build();
              });
              {
                PreparedOpScope prep_op(ctx, {{sa, static_cast<size_t>(R * esz)}}, {{da, tensor_nbytes(dst)}});
                launch_codegen_c(ctx, spec,
                    {sa}, {da},
                    static_cast<uint32_t>(R), static_cast<uint32_t>(C));
                prep_op.commit();
              }
              return dst;
            }
            if (esz == 8 &&
                static_cast<uint64_t>(R) * 2ull <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
                static_cast<uint64_t>(C) * 2ull <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
              {
                PreparedOpScope prep_op(ctx, {{sa, static_cast<size_t>(R * 8)}}, {{da, tensor_nbytes(dst)}});
                check_grt(grt_op_bcast_row_u64(
                              ctx, sa, da,
                              static_cast<uint32_t>(R), static_cast<uint32_t>(C)),
                          "grt_op_bcast_row_u64");
                prep_op.commit();
              }
              return dst;
            }
          }
        }
      }

      // Pattern C: general multi-axis / middle-dim broadcast on a contiguous un-broadcasted base
      // (decomposes axis-by-axis into Pattern A / Pattern B / O(1) row-gather with zero slice limit).
      if (has_bcast_dim) {
        at::Tensor cur = self.as_strided(unb_sz, unb_st, self.storage_offset());
        std::vector<int64_t> cur_sz = unb_sz;
        for (int64_t d = nd - 1; d >= 0; --d) {
          const int64_t rep = dst.size(d);
          if (rep <= cur_sz[static_cast<size_t>(d)]) continue;
          int64_t outer = 1;
          for (int64_t i = 0; i < d; ++i) outer *= cur_sz[static_cast<size_t>(i)];
          int64_t inner = 1;
          for (int64_t i = d + 1; i < nd; ++i) inner *= cur_sz[static_cast<size_t>(i)];
          std::vector<int64_t> next_sz = cur_sz;
          next_sz[static_cast<size_t>(d)] = rep;
          if (outer == 1 || inner == 1) {
            cur = cur.expand(next_sz).contiguous();
          } else {
            at::Tensor idx = gaudi_div_scalar_mode(
                at::arange(0, outer * rep, cur.options().dtype(at::kInt)),
                at::Scalar(rep), c10::string_view("floor"));
            cur = gaudi_index_select(cur.view({outer, inner}), 0, idx).view(next_sz);
          }
          cur_sz = std::move(next_sz);
        }
        return gaudi_copy_from(cur, dst, false);
      }
    }

    // General N-D strided / transposed / broadcast (expand) D2D copy via 5xEDMA slices.
    // Handles `[B, H, T, D].transpose(1, 2).contiguous()`, `[ws, M, N].movedim(0, 1).contiguous()`,
    // `.expand(...).contiguous()`, and arbitrary non-negative strided views (Eager & Capture!).
    const int64_t ndim = self.dim();
    const int64_t eb = static_cast<int64_t>(self.element_size());
    int64_t inner = 1;
    int64_t split = ndim;
    for (int64_t d = ndim - 1; d >= 0; --d) {
      if (self.size(d) == 1) {
        split = d;
        continue;
      }
      if (self.stride(d) == inner && dst.stride(d) == inner) {
        inner *= self.size(d);
        split = d;
      } else {
        break;
      }
    }
    const int64_t row_bytes = inner * eb;
    // Pick the LARGEST non-contiguous dimension `fd` in `[0, split)` eligible for hardware
    // 2D EDMA (`stride_bytes >= row_bytes` and fits in uint32). This collapses both
    // transposes (`[1, S, H, D]`) and middle-dim broadcasts (`[S, 1, D] -> [S, H, D]`)
    // across the largest axis, cutting EDMA launches by 32x-1000x.
    int64_t edma_dim = -1;
    uint32_t edma_rows = 1u;
    uint32_t edma_src_stride = 0u;
    uint32_t edma_dst_stride = 0u;
    if (row_bytes <= std::numeric_limits<int32_t>::max()) {
      for (int64_t d = 0; d < split; ++d) {
        if (self.size(d) <= 1 || self.size(d) > std::numeric_limits<int32_t>::max()) continue;
        if (self.stride(d) <= 0 || dst.stride(d) <= 0) continue;
        const uint64_t ss = static_cast<uint64_t>(self.stride(d)) * static_cast<uint64_t>(eb);
        const uint64_t ds = static_cast<uint64_t>(dst.stride(d)) * static_cast<uint64_t>(eb);
        if (ss < static_cast<uint64_t>(row_bytes) || ds < static_cast<uint64_t>(row_bytes)) continue;
        if (ss > std::numeric_limits<uint32_t>::max() || ds > std::numeric_limits<uint32_t>::max()) continue;
        if (static_cast<uint32_t>(self.size(d)) > edma_rows) {
          edma_dim = d;
          edma_rows = static_cast<uint32_t>(self.size(d));
          edma_src_stride = static_cast<uint32_t>(ss);
          edma_dst_stride = static_cast<uint32_t>(ds);
        }
      }
    }
    std::vector<int64_t> outer_dims;
    outer_dims.reserve(static_cast<size_t>(split));
    int64_t outer_iters = 1;
    for (int64_t d = 0; d < split; ++d) {
      if (d == edma_dim || self.size(d) == 1) continue;
      outer_dims.push_back(d);
      outer_iters *= self.size(d);
    }

    TORCH_CHECK(outer_iters <= 4096,
                "gaudi::_copy_from: non-contiguous strided copy requires ", outer_iters,
                " EDMA slices (max 4096); src strides=", self.strides(),
                ", dst strides=", dst.strides());

    const size_t src_span = compute_strided_span_bytes(self);
    const size_t dst_span = compute_strided_span_bytes(dst);

    std::vector<int64_t> coord(outer_dims.size(), 0);
    {
      PreparedOpScope prep_op(ctx, {{sa, src_span}}, {{da, dst_span}});
      for (int64_t iter = 0; iter < outer_iters; ++iter) {
        int64_t s_off = 0;
        int64_t d_off = 0;
        for (size_t k = 0; k < outer_dims.size(); ++k) {
          const int64_t d = outer_dims[k];
          s_off += coord[k] * self.stride(d);
          d_off += coord[k] * dst.stride(d);
        }
        if (edma_rows > 1u) {
          grt_edma_copy_2d_params_t ep{};
          ep.dst = grt_addr_offset(da, d_off * eb);
          ep.src = grt_addr_offset(sa, s_off * eb);
          ep.row_bytes = static_cast<uint32_t>(row_bytes);
          ep.rows = edma_rows;
          ep.dst_stride = edma_dst_stride;
          ep.src_stride = edma_src_stride;
          check_grt(grt_stream_edma_copy_2d(ctx, &ep), "grt_stream_edma_copy_2d");
        } else {
          check_grt(grt_stream_edma_copy(
                        ctx, grt_addr_offset(da, d_off * eb),
                        grt_addr_offset(sa, s_off * eb), static_cast<size_t>(row_bytes)),
                    "grt_stream_edma_copy");
        }
        for (size_t k = outer_dims.size(); k-- > 0;) {
          const int64_t d = outer_dims[k];
          if (++coord[k] < self.size(d)) break;
          coord[k] = 0;
        }
      }
      prep_op.commit();
    }
    return dst;
  }

  TORCH_CHECK(false, "gaudi::_copy_from: neither src nor dst is on Gaudi device");
}

void gaudi_foreach_copy_(at::TensorList self, at::TensorList src, bool non_blocking) {
  TORCH_CHECK(self.size() == src.size(),
              "gaudi::_foreach_copy_: self and src must have the same length");
  for (size_t i = 0; i < self.size(); ++i) {
    if (self[i].numel() == 0) continue;
    gaudi_copy_from(src[i], self[i], non_blocking);
  }
}

at::Tensor gaudi_copy_from_and_resize(const at::Tensor& self, const at::Tensor& dst) {
  dst.resize_(self.sizes());
  return gaudi_copy_from(self, dst, false);
}

at::Tensor gaudi_clone(const at::Tensor& self,
                       std::optional<at::MemoryFormat> memory_format_opt) {
  require_gaudi_device(self, "gaudi::clone");
  if (memory_format_opt.has_value()) {
    const auto mf = *memory_format_opt;
    TORCH_CHECK(mf == at::MemoryFormat::Contiguous || mf == at::MemoryFormat::Preserve,
                "gaudi::clone: only Contiguous or Preserve memory format is supported");
  }
  at::Tensor out = at::empty(self.sizes(), self.options());
  if (self.numel() > 0) {
    gaudi_copy_from(self, out, false);
  }
  return out;
}

at::Tensor gaudi_repeat(const at::Tensor& self, at::IntArrayRef repeats) {
  const int dev = require_gaudi_device(self, "gaudi::repeat");
  TORCH_CHECK(static_cast<int64_t>(repeats.size()) >= self.dim(),
              "gaudi::repeat: number of dims in repeats must be >= self.dim()");
  const int64_t ndim = static_cast<int64_t>(repeats.size());
  const int64_t pad = ndim - self.dim();
  std::vector<int64_t> cur_shape(static_cast<size_t>(ndim), 1);
  for (int64_t i = 0; i < self.dim(); ++i) {
    cur_shape[static_cast<size_t>(pad + i)] = self.size(i);
  }
  std::vector<int64_t> final_shape(static_cast<size_t>(ndim), 1);
  for (int64_t i = 0; i < ndim; ++i) {
    TORCH_CHECK(repeats[static_cast<size_t>(i)] >= 0, "gaudi::repeat: negative repeat count");
    final_shape[static_cast<size_t>(i)] = cur_shape[static_cast<size_t>(i)] * repeats[static_cast<size_t>(i)];
  }
  if (self.numel() == 0) {
    return at::empty(final_shape, self.options());
  }
  for (int64_t s : final_shape) {
    if (s == 0) return at::empty(final_shape, self.options());
  }

  at::Tensor cur = gaudi_clone(self, at::MemoryFormat::Contiguous).view(cur_shape);
  ScopedContext ctx(dev);
  const int64_t eb = static_cast<int64_t>(self.element_size());

  for (int64_t ax = ndim - 1; ax >= 0; --ax) {
    const int64_t rep = repeats[static_cast<size_t>(ax)];
    if (rep == 1) continue;
    int64_t outer = 1;
    for (int64_t i = 0; i < ax; ++i) outer *= cur_shape[static_cast<size_t>(i)];
    int64_t inner = 1;
    for (int64_t i = ax; i < ndim; ++i) inner *= cur_shape[static_cast<size_t>(i)];
    const int64_t row_bytes = inner * eb;
    std::vector<int64_t> next_shape = cur_shape;
    next_shape[static_cast<size_t>(ax)] *= rep;
    at::Tensor nxt = at::empty(next_shape, cur.options());
    const grt_addr_t sa = resolve_tensor_addr(dev, cur);
    const grt_addr_t da = resolve_tensor_addr(dev, nxt);
    if (outer != 1) {
      TORCH_CHECK(row_bytes <= std::numeric_limits<int32_t>::max() &&
                      outer <= std::numeric_limits<int32_t>::max(),
                  "gaudi::repeat: 2D EDMA span exceeds INT32_MAX");
    }
    {
      PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(cur)}}, {{da, tensor_nbytes(nxt)}});
      if (outer == 1) {
        for (int64_t r = 0; r < rep; ++r) {
          check_grt(grt_stream_edma_copy(
                        ctx, grt_addr_offset(da, r * row_bytes), sa, static_cast<size_t>(row_bytes)),
                    "grt_stream_edma_copy");
        }
      } else {
        const uint32_t dst_stride = static_cast<uint32_t>(static_cast<uint64_t>(rep) * static_cast<uint64_t>(row_bytes));
        for (int64_t r = 0; r < rep; ++r) {
          grt_edma_copy_2d_params_t ep{};
          ep.dst = grt_addr_offset(da, r * row_bytes);
          ep.src = sa;
          ep.row_bytes = static_cast<uint32_t>(row_bytes);
          ep.rows = static_cast<uint32_t>(outer);
          ep.dst_stride = dst_stride;
          ep.src_stride = static_cast<uint32_t>(row_bytes);
          check_grt(grt_stream_edma_copy_2d(ctx, &ep), "grt_stream_edma_copy_2d");
        }
      }
      prep_op.commit();
    }
    cur = std::move(nxt);
    cur_shape = std::move(next_shape);
  }
  return cur;
}

at::Scalar gaudi_local_scalar_dense(const at::Tensor& self) {
  const int dev = require_gaudi_device(self, "_local_scalar_dense");
  TORCH_CHECK(self.numel() == 1, "_local_scalar_dense: expected 1-element tensor");
  ScopedContext ctx(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              "gaudi::_local_scalar_dense: host readback is not supported during torch.gaudi.graph capture");
  check_sync_allowed("_local_scalar_dense");
  at::Tensor cpu_t = at::empty({1}, self.options().device(at::kCPU));
  check_grt(
      grt_copy_d2h(ctx, cpu_t.data_ptr(),
                   reinterpret_cast<uint64_t>(self.data_ptr()), self.element_size()),
      "_local_scalar_dense");
  return at::_local_scalar_dense(cpu_t);
}

// -----------------------------------------------------------------------------
// Tier 2 Device Dtype Cast (`_to_copy` — VLIW + 5xEDMA INT64 <-> INT32)
// -----------------------------------------------------------------------------

void cast_index_width_into(const at::Tensor& input, at::Tensor& out) {
  const int dev = require_gaudi_device(input, "gaudi::index_cast");
  require_gaudi_device(out, "gaudi::index_cast out", dev);
  TORCH_CHECK(out.is_contiguous() && out.numel() == input.numel() &&
                  (out.scalar_type() == at::kLong || out.scalar_type() == at::kInt),
              "gaudi::index_cast: contiguous matching-numel int32/int64 output required");
  const auto src = input.is_contiguous() ? input : input.contiguous();
  if (src.numel() == 0) return;
  TORCH_CHECK(src.numel() <= 0x3fffffff, "gaudi::index_cast: too many words");
  ScopedContext ctx(dev);
  const auto sa = resolve_tensor_addr(dev, src);
  const auto oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_index_cast(
                  ctx, sa, oa, static_cast<uint32_t>(src.numel()),
                  (out.scalar_type() == at::kLong) ? 1u : 0u),
              "grt_op_index_cast");
    prep_op.commit();
  }
}

at::Tensor cast_index_width(const at::Tensor& input, at::ScalarType dtype) {
  require_gaudi_device(input, "gaudi::index_cast");
  auto out = at::empty(input.sizes(), input.options().dtype(dtype));
  cast_index_width_into(input, out);
  return out;
}

at::Tensor cast_i64_to_i32_device(const at::Tensor& src) {
  return cast_index_width(src, at::kInt);
}

at::Tensor cast_i32_to_i64_device(const at::Tensor& src) {
  return cast_index_width(src, at::kLong);
}

at::Tensor gaudi_cast_same_device(const at::Tensor& self, at::ScalarType dst_st) {
  const int dev = require_gaudi_device(self, "gaudi::_to_copy");
  if (self.scalar_type() == dst_st) {
    return gaudi_clone(self, at::MemoryFormat::Contiguous);
  }
  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  if (src.numel() == 0) {
    return at::empty(src.sizes(), src.options().dtype(dst_st));
  }

  if (dst_st == at::kFloat8_e4m3fn) {
    at::Tensor f32 = (src.scalar_type() == at::kFloat) ? src : gaudi_cast_same_device(src, at::kFloat);
    TORCH_CHECK(f32.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "gaudi::_to_copy(->fp8_e4m3fn): numel exceeds INT32_MAX");
    at::Tensor out = at::empty(f32.sizes(), f32.options().dtype(at::kFloat8_e4m3fn));
    ScopedContext ctx(dev);
    const grt_addr_t sa = resolve_tensor_addr(dev, f32);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    {
      PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(f32)}}, {{oa, tensor_nbytes(out)}});
      check_grt(grt_op_fp8_e4m3fn_cast(
                    ctx, sa, oa, static_cast<uint32_t>(f32.numel()), /*to_fp8=*/1u),
                "grt_op_fp8_e4m3fn_cast");
      prep_op.commit();
    }
    return out;
  }
  if (src.scalar_type() == at::kFloat8_e4m3fn) {
    TORCH_CHECK(src.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "gaudi::_to_copy(fp8_e4m3fn->): numel exceeds INT32_MAX");
    at::Tensor f32 = at::empty(src.sizes(), src.options().dtype(at::kFloat));
    ScopedContext ctx(dev);
    const grt_addr_t sa = resolve_tensor_addr(dev, src);
    const grt_addr_t oa = resolve_tensor_addr(dev, f32);
    {
      PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(f32)}});
      check_grt(grt_op_fp8_e4m3fn_cast(
                    ctx, sa, oa, static_cast<uint32_t>(src.numel()), /*to_fp8=*/0u),
                "grt_op_fp8_e4m3fn_cast");
      prep_op.commit();
    }
    return (dst_st == at::kFloat) ? f32 : gaudi_cast_same_device(f32, dst_st);
  }

  if (src.scalar_type() == at::kLong) {
    if (dst_st == at::kInt) return cast_i64_to_i32_device(src);
    if (dst_st == at::kBool) {
      // Exact full 64-bit non-zero check via i64_cmp (0-LUT, capture-safe).
      at::Tensor out = at::empty(src.sizes(), src.options().dtype(at::kBool));
      TORCH_CHECK(src.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                  "gaudi::_to_copy(i64->bool): numel exceeds INT32_MAX");
      const uint32_t n = static_cast<uint32_t>(src.numel());
      ScopedContext ctx(dev);
      const grt_addr_t sa = resolve_tensor_addr(dev, src);
      const grt_addr_t oa = resolve_tensor_addr(dev, out);
      {
        PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
        check_grt(grt_op_i64_cmp(
                      ctx, sa, kNullGrtAddr, oa, n, GRT_ICMP_NE, /*b_is_scalar=*/1u, 0),
                  "grt_op_i64_cmp");
        prep_op.commit();
      }
      return out;
    }
    if (is_float_codegen_dtype(dst_st)) {
      // Exact IEEE-754 RNE full 64-bit signed int64 -> float32 (0-LUT 256B-SIMD).
      TORCH_CHECK(src.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                  "gaudi::_to_copy(i64->float): numel exceeds INT32_MAX");
      at::Tensor f32 = at::empty(src.sizes(), src.options().dtype(at::kFloat));
      const uint32_t n = static_cast<uint32_t>(src.numel());
      ScopedContext ctx(dev);
      const grt_addr_t sa = resolve_tensor_addr(dev, src);
      const grt_addr_t oa = resolve_tensor_addr(dev, f32);
      {
        PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(f32)}});
        check_grt(grt_op_i64_to_f32(ctx, sa, oa, n), "grt_op_i64_to_f32");
        prep_op.commit();
      }
      return (dst_st == at::kFloat) ? f32 : gaudi_cast_same_device(f32, dst_st);
    }
    return gaudi_cast_same_device(cast_i64_to_i32_device(src), dst_st);
  }
  if (dst_st == at::kLong) {
    if (src.scalar_type() == at::kInt) return cast_i32_to_i64_device(src);
    return cast_i32_to_i64_device(gaudi_cast_same_device(src, at::kInt));
  }

  require_codegen_dtype(src.scalar_type(), "gaudi::_to_copy");
  require_codegen_dtype(dst_st, "gaudi::_to_copy");
  at::Tensor out = at::empty(src.sizes(), src.options().dtype(dst_st));
  const auto in_dt = to_grt_dtype(src.scalar_type(), "gaudi::_to_copy");
  const auto out_dt = to_grt_dtype(dst_st, "gaudi::_to_copy");
  const bool to_bool = (dst_st == at::kBool);
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const std::string key = "aten_cast_" + aten_dt_tag(in_dt) + "_to_" +
                          (to_bool ? std::string("bool") : aten_dt_tag(out_dt));
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto x = b.input(in_dt);
    auto y = to_bool ? b.cmp_ne(x, b.constant(0.0f)) : x;
    b.output(y, out_dt);
    return b.build();
  });

  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        {sa}, {oa}, rows, cols);
    prep_op.commit();
  }
  return out;
}

void gaudi_cast_same_device_into(const at::Tensor& self, at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::_to_copy_into");
  require_gaudi_device(out, "gaudi::_to_copy_into out", dev);
  TORCH_CHECK(out.is_contiguous() && out.sizes() == self.sizes(),
              "gaudi::_to_copy_into: contiguous matching-shape output required");
  if (self.numel() == 0) return;
  const at::ScalarType dst_st = out.scalar_type();
  if (self.scalar_type() == dst_st) {
    gaudi_copy_from(self, out, false);
    return;
  }
  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  if (src.scalar_type() == at::kInt && dst_st == at::kLong) {
    cast_index_width_into(src, out);
    return;
  }
  if (src.scalar_type() == at::kLong && dst_st == at::kInt) {
    cast_index_width_into(src, out);
    return;
  }
  if (dst_st == at::kLong) {
    cast_index_width_into(gaudi_cast_same_device(src, at::kInt), out);
    return;
  }
  if (src.scalar_type() != at::kFloat8_e4m3fn && dst_st != at::kFloat8_e4m3fn &&
      src.scalar_type() != at::kLong) {
    require_codegen_dtype(src.scalar_type(), "gaudi::_to_copy_into");
    require_codegen_dtype(dst_st, "gaudi::_to_copy_into");
    const auto in_dt = to_grt_dtype(src.scalar_type(), "gaudi::_to_copy_into");
    const auto out_dt = to_grt_dtype(dst_st, "gaudi::_to_copy_into");
    const bool to_bool = (dst_st == at::kBool);
    uint32_t rows = 0u, cols = 0u;
    flatten_2d_shape(src, rows, cols);
    const std::string key = "aten_cast_" + aten_dt_tag(in_dt) + "_to_" +
                            (to_bool ? std::string("bool") : aten_dt_tag(out_dt));
    const auto* spec = get_cached_aten_spec(key, [&]() {
      PointwiseBuilderC b(key);
      auto x = b.input(in_dt);
      auto y = to_bool ? b.cmp_ne(x, b.constant(0.0f)) : x;
      b.output(y, out_dt);
      return b.build();
    });
    ScopedContext ctx(dev);
    const grt_addr_t sa = resolve_tensor_addr(dev, src);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    {
      PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
      launch_codegen_c(ctx, spec, {sa}, {oa}, rows, cols);
      prep_op.commit();
    }
    return;
  }
  gaudi_copy_from(gaudi_cast_same_device(src, dst_st), out, false);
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

  if (self.device().type() == kGaudiDeviceType && dst_dev.type() == kGaudiDeviceType &&
      self.device().index() == dst_dev.index() && dst_st != self.scalar_type()) {
    return gaudi_cast_same_device(self, dst_st);
  }

  at::Tensor out = at::empty(self.sizes(), opts, memory_format_opt);
  if (self.numel() == 0) return out;
  gaudi_copy_from(self, out, non_blocking);
  return out;
}

// -----------------------------------------------------------------------------
// Exact Full-Precision Integer Elementwise Helpers (INT32 & INT64, 0-LUT, zero FP32 rounding)
// -----------------------------------------------------------------------------

at::Tensor& launch_i32_binary_out(const at::Tensor& self, const at::Tensor& other,
                                  at::Tensor& out, uint32_t op,
                                  const char* tag) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(other, tag, dev);
  require_gaudi_device(out, tag, dev);
  const auto out_sizes = at::infer_size(self.sizes(), other.sizes());
  if (out.sizes() != out_sizes) out.resize_(out_sizes);
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kInt,
              tag, ": contiguous int32 output required");
  if (out.numel() == 0) return out;
  TORCH_CHECK(out.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              tag, ": numel exceeds INT32_MAX");

  at::Tensor a_i = (self.scalar_type() == at::kInt)
      ? self : gaudi_cast_same_device(self, at::kInt);
  at::Tensor b_i = (other.scalar_type() == at::kInt)
      ? other : gaudi_cast_same_device(other, at::kInt);
  at::Tensor a_c = (a_i.sizes() == out.sizes() && a_i.is_contiguous())
      ? a_i : a_i.expand(out.sizes()).contiguous();
  at::Tensor b_c = (b_i.sizes() == out.sizes() && b_i.is_contiguous())
      ? b_i : b_i.expand(out.sizes()).contiguous();

  const uint32_t n = static_cast<uint32_t>(out.numel());
  ScopedContext ctx(dev);
  const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
  const grt_addr_t ba = resolve_tensor_addr(dev, b_c);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const size_t nb = tensor_nbytes(out);
  {
    PreparedOpScope prep_op(ctx, {{aa, nb}, {ba, nb}}, {{oa, nb}});
    check_grt(grt_op_i32_binary(
                  ctx, aa, ba, oa, n, op, /*b_is_scalar=*/0u, 0, /*scalar_on_lhs=*/0u),
              "grt_op_i32_binary");
    prep_op.commit();
  }
  return out;
}

at::Tensor& launch_i32_binary_scalar_out(const at::Tensor& self, int32_t b_scalar,
                                         at::Tensor& out, uint32_t op,
                                         const char* tag, bool scalar_on_lhs = false) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(out, tag, dev);
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kInt,
              tag, ": contiguous int32 output required");
  if (out.numel() == 0) return out;
  TORCH_CHECK(out.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              tag, ": numel exceeds INT32_MAX");

  at::Tensor a_i = (self.scalar_type() == at::kInt)
      ? self : gaudi_cast_same_device(self, at::kInt);
  at::Tensor a_c = a_i.is_contiguous() ? a_i : a_i.contiguous();
  const uint32_t n = static_cast<uint32_t>(out.numel());
  ScopedContext ctx(dev);
  const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const size_t nb = tensor_nbytes(out);
  {
    PreparedOpScope prep_op(ctx, {{aa, nb}}, {{oa, nb}});
    check_grt(grt_op_i32_binary(
                  ctx, aa, kNullGrtAddr, oa, n, op, /*b_is_scalar=*/1u, b_scalar,
                  scalar_on_lhs ? 1u : 0u),
              "grt_op_i32_binary");
    prep_op.commit();
  }
  return out;
}

at::Tensor& launch_i64_binary_out(const at::Tensor& self, const at::Tensor& other,
                                  at::Tensor& out, uint32_t op,
                                  const char* tag) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(other, tag, dev);
  require_gaudi_device(out, tag, dev);
  const auto out_sizes = at::infer_size(self.sizes(), other.sizes());
  if (out.sizes() != out_sizes) out.resize_(out_sizes);
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kLong,
              tag, ": contiguous int64 output required");
  if (out.numel() == 0) return out;
  TORCH_CHECK(out.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              tag, ": numel exceeds INT32_MAX");

  at::Tensor a_l = (self.scalar_type() == at::kLong)
      ? self : gaudi_cast_same_device(self, at::kLong);
  at::Tensor b_l = (other.scalar_type() == at::kLong)
      ? other : gaudi_cast_same_device(other, at::kLong);
  at::Tensor a_c = (a_l.sizes() == out.sizes() && a_l.is_contiguous())
      ? a_l : a_l.expand(out.sizes()).contiguous();
  at::Tensor b_c = (b_l.sizes() == out.sizes() && b_l.is_contiguous())
      ? b_l : b_l.expand(out.sizes()).contiguous();

  const uint32_t n = static_cast<uint32_t>(out.numel());
  ScopedContext ctx(dev);
  const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
  const grt_addr_t ba = resolve_tensor_addr(dev, b_c);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const size_t nb = tensor_nbytes(out);
  {
    PreparedOpScope prep_op(ctx, {{aa, nb}, {ba, nb}}, {{oa, nb}});
    check_grt(grt_op_i64_binary(
                  ctx, aa, ba, oa, n, op, /*b_is_scalar=*/0u, 0, /*scalar_on_lhs=*/0u),
              "grt_op_i64_binary");
    prep_op.commit();
  }
  return out;
}

at::Tensor& launch_i64_binary_scalar_out(const at::Tensor& self, int64_t b_scalar,
                                         at::Tensor& out, uint32_t op,
                                         const char* tag, bool scalar_on_lhs = false) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(out, tag, dev);
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kLong,
              tag, ": contiguous int64 output required");
  if (out.numel() == 0) return out;
  TORCH_CHECK(out.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              tag, ": numel exceeds INT32_MAX");

  at::Tensor a_l = (self.scalar_type() == at::kLong)
      ? self : gaudi_cast_same_device(self, at::kLong);
  at::Tensor a_c = a_l.is_contiguous() ? a_l : a_l.contiguous();
  const uint32_t n = static_cast<uint32_t>(out.numel());
  ScopedContext ctx(dev);
  const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const size_t nb = tensor_nbytes(out);
  {
    PreparedOpScope prep_op(ctx, {{aa, nb}}, {{oa, nb}});
    check_grt(grt_op_i64_binary(
                  ctx, aa, kNullGrtAddr, oa, n, op, /*b_is_scalar=*/1u, b_scalar,
                  scalar_on_lhs ? 1u : 0u),
              "grt_op_i64_binary");
    prep_op.commit();
  }
  return out;
}

// -----------------------------------------------------------------------------
// Tier 2 Universal Elementwise Ops (Unary, Clamp, Binary, Compare, Where, MaskedFill)
// -----------------------------------------------------------------------------

enum class UnaryKind {
  Neg, Abs, Exp, Log, Rcp, Rsqrt, Sqrt, Silu, Sigmoid, Tanh, Relu, GeluErf, GeluTanh, Softplus, Sin, Cos, Round, Sign
};

at::Tensor& launch_gaudi_unary_out(const at::Tensor& self, at::Tensor& out,
                                   UnaryKind kind, const char* tag) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(out, tag, dev);
  if (kind == UnaryKind::Round && c10::isIntegralType(self.scalar_type(), /*includeBool=*/false)) {
    TORCH_CHECK(self.scalar_type() == out.scalar_type(), tag, ": dtype mismatch");
    if (out.sizes() != self.sizes()) out.resize_(self.sizes());
    TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");
    if (self.numel() > 0) {
      gaudi_copy_from(self, out, false);
    }
    return out;
  }
  const bool allow_int = (kind == UnaryKind::Neg || kind == UnaryKind::Abs ||
                          kind == UnaryKind::Relu || kind == UnaryKind::Sign);
  if (allow_int && (self.scalar_type() == at::kInt || self.scalar_type() == at::kLong)) {
    TORCH_CHECK(self.scalar_type() == out.scalar_type(), tag, ": dtype mismatch");
    if (out.sizes() != self.sizes()) out.resize_(self.sizes());
    TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");
    if (self.numel() == 0) return out;
    if (self.scalar_type() == at::kInt) {
      if (kind == UnaryKind::Neg) {
        return launch_i32_binary_scalar_out(
            self, 0, out, GRT_I32_SUB, tag, /*scalar_on_lhs=*/true);
      }
      if (kind == UnaryKind::Abs) {
        return launch_i32_binary_scalar_out(self, 0, out, GRT_I32_ABS, tag);
      }
      if (kind == UnaryKind::Sign) {
        launch_i32_binary_scalar_out(self, -1, out, GRT_I32_MAX, tag);
        return launch_i32_binary_scalar_out(out, 1, out, GRT_I32_MIN, tag);
      }
      return launch_i32_binary_scalar_out(self, 0, out, GRT_I32_MAX, tag);
    }
    if (kind == UnaryKind::Neg) {
      return launch_i64_binary_scalar_out(
          self, 0, out, GRT_I64_SUB, tag, /*scalar_on_lhs=*/true);
    }
    if (kind == UnaryKind::Abs) {
      return launch_i64_binary_scalar_out(self, 0, out, GRT_I64_ABS, tag);
    }
    if (kind == UnaryKind::Sign) {
      launch_i64_binary_scalar_out(self, -1, out, GRT_I64_MAX, tag);
      return launch_i64_binary_scalar_out(out, 1, out, GRT_I64_MIN, tag);
    }
    return launch_i64_binary_scalar_out(self, 0, out, GRT_I64_MAX, tag);
  }
  require_float_codegen_dtype(self.scalar_type(), tag);
  TORCH_CHECK(self.scalar_type() == out.scalar_type(), tag, ": dtype mismatch");
  if (out.sizes() != self.sizes()) {
    out.resize_(self.sizes());
  }
  TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");
  if (self.numel() == 0) return out;

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto dt = to_grt_dtype(src.scalar_type(), tag);
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const std::string key = std::string("aten_u_") + tag + "_" + aten_dt_tag(dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto x = b.input(dt);
    CgVal y = x;
    switch (kind) {
      case UnaryKind::Neg:      y = b.neg(x); break;
      case UnaryKind::Abs:      y = b.abs(x); break;
      case UnaryKind::Exp:      y = b.exp(x); break;
      case UnaryKind::Log:      y = b.log(x); break;
      case UnaryKind::Rcp:      y = b.rcp(x); break;
      case UnaryKind::Rsqrt:    y = b.rsqrt(x); break;
      case UnaryKind::Sqrt:     y = b.sqrt(x); break;
      case UnaryKind::Silu:     y = b.silu(x); break;
      case UnaryKind::Sigmoid:  y = b.sigmoid(x); break;
      case UnaryKind::Tanh:     y = b.tanh(x); break;
      case UnaryKind::Relu:     y = b.relu(x); break;
      case UnaryKind::GeluErf:  y = b.gelu_erf(x); break;
      case UnaryKind::GeluTanh: y = b.gelu_tanh(x); break;
      case UnaryKind::Softplus: y = b.softplus(x); break;
      case UnaryKind::Sin:      y = b.sin(x); break;
      case UnaryKind::Cos:      y = b.cos(x); break;
      case UnaryKind::Round: {
        // Exact IEEE-754 RTNE in FP32 via 2^23 magic addition: preserves |x| >= 2^23, Inf, NaN.
        auto mag = b.abs(x);
        auto z = b.constant(0.0f);
        auto m = b.where(b.cmp_ge(x, z), b.constant(8388608.0f), b.constant(-8388608.0f));
        auto r = b.sub(b.add(x, m), m);
        y = b.where(b.cmp_lt(mag, b.constant(8388608.0f)), r, x);
        break;
      }
      case UnaryKind::Sign: {
        // Matches PyTorch torch.sign semantics: >0 -> 1, <0 -> -1, 0 or NaN -> 0.
        auto z = b.constant(0.0f);
        y = b.where(b.cmp_gt(x, z), b.constant(1.0f),
                    b.where(b.cmp_lt(x, z), b.constant(-1.0f), z));
        break;
      }
    }
    b.output(y, dt);
    return b.build();
  });

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const size_t nb = tensor_nbytes(out);
  {
    PreparedOpScope prep_op(ctx, {{xa, nb}}, {{oa, nb}});
    launch_codegen_c(ctx, spec,
        {xa}, {oa}, rows, cols);
    prep_op.commit();
  }
  return out;
}

#define DEFINE_GAUDI_UNARY(NAME, KIND)                                                    \
  at::Tensor& gaudi_##NAME##_out(const at::Tensor& self, at::Tensor& out) {               \
    return launch_gaudi_unary_out(self, out, UnaryKind::KIND, #NAME);                     \
  }                                                                                       \
  at::Tensor gaudi_##NAME(const at::Tensor& self) {                                       \
    at::Tensor out = at::empty(self.sizes(), self.options());                             \
    return gaudi_##NAME##_out(self, out);                                                 \
  }                                                                                       \
  at::Tensor& gaudi_##NAME##_inplace(at::Tensor& self) {                                  \
    return gaudi_##NAME##_out(self, self);                                                \
  }

DEFINE_GAUDI_UNARY(neg, Neg)
DEFINE_GAUDI_UNARY(abs, Abs)
DEFINE_GAUDI_UNARY(exp, Exp)
DEFINE_GAUDI_UNARY(log, Log)
DEFINE_GAUDI_UNARY(reciprocal, Rcp)
DEFINE_GAUDI_UNARY(rsqrt, Rsqrt)
DEFINE_GAUDI_UNARY(sqrt, Sqrt)
DEFINE_GAUDI_UNARY(silu, Silu)
DEFINE_GAUDI_UNARY(sigmoid, Sigmoid)
DEFINE_GAUDI_UNARY(tanh, Tanh)
DEFINE_GAUDI_UNARY(sin, Sin)
DEFINE_GAUDI_UNARY(cos, Cos)
DEFINE_GAUDI_UNARY(round, Round)
DEFINE_GAUDI_UNARY(sign, Sign)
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

at::Tensor& gaudi_softplus_out(const at::Tensor& self,
                               const at::Scalar& beta_s,
                               const at::Scalar& threshold_s,
                               at::Tensor& out) {
  const float beta = static_cast<float>(beta_s.toDouble());
  const float threshold = static_cast<float>(threshold_s.toDouble());
  TORCH_CHECK(beta != 0.0f, "gaudi::softplus: beta must be non-zero");
  if (beta == 1.0f && threshold == 20.0f) {
    return launch_gaudi_unary_out(self, out, UnaryKind::Softplus, "softplus");
  }
  const int dev = require_gaudi_device(self, "gaudi::softplus");
  require_gaudi_device(out, "gaudi::softplus out", dev);
  require_float_codegen_dtype(self.scalar_type(), "gaudi::softplus");
  TORCH_CHECK(self.scalar_type() == out.scalar_type(), "gaudi::softplus: dtype mismatch");
  if (out.sizes() != self.sizes()) {
    out.resize_(self.sizes());
  }
  TORCH_CHECK(out.is_contiguous(), "gaudi::softplus: contiguous output tensor required");
  if (self.numel() == 0) return out;

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto dt = to_grt_dtype(src.scalar_type(), "gaudi::softplus");
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const std::string key = std::string("aten_u_softplus_bt_") + aten_dt_tag(dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto x = b.input(dt);
    auto b_srf = b.scalar_f32();
    auto inv_b_srf = b.scalar_f32();
    auto th_srf = b.scalar_f32();
    auto bx = b.mul(x, b_srf);
    auto bx_safe = b.min(bx, th_srf);
    auto sp = b.mul(b.log(b.add(b.constant(1.0f), b.exp(bx_safe))), inv_b_srf);
    auto y = b.where(b.cmp_gt(bx, th_srf), x, sp);
    b.output(y, dt);
    return b.build();
  });

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const size_t nb = tensor_nbytes(out);
  {
    PreparedOpScope prep_op(ctx, {{xa, nb}}, {{oa, nb}});
    launch_codegen_c(ctx, spec,
        {xa}, {oa},
        rows, cols,
        {(beta),
         (1.0f / beta),
         (threshold)});
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_softplus(const at::Tensor& self,
                          const at::Scalar& beta,
                          const at::Scalar& threshold) {
  at::Tensor out = at::empty(self.sizes(), self.options());
  return gaudi_softplus_out(self, beta, threshold, out);
}
at::Tensor& gaudi_gelu_inplace(at::Tensor& self, c10::string_view approximate) {
  return gaudi_gelu_out(self, approximate, self);
}

enum class BoolPredUnary { LogicalNot, IsNan, IsInf, IsNegInf, IsPosInf, IsFinite };

at::Tensor& launch_gaudi_bool_unary_out(const at::Tensor& self, at::Tensor& out,
                                        BoolPredUnary kind, const char* tag) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(out, tag, dev);
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBool,
              tag, ": out must be contiguous bool");
  if (self.numel() == 0) return out;

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  if (src.scalar_type() == at::kLong) {
    if (kind == BoolPredUnary::LogicalNot) {
      at::Tensor b = gaudi_cast_same_device(src, at::kBool);
      return launch_gaudi_bool_unary_out(b, out, kind, tag);
    }
    // Integers are always finite, never NaN or Inf.
    gaudi_fill_scalar_(out, at::Scalar(kind == BoolPredUnary::IsFinite));
    return out;
  }
  require_codegen_dtype(src.scalar_type(), tag);
  if ((src.scalar_type() == at::kInt || src.scalar_type() == at::kByte || src.scalar_type() == at::kBool) &&
      kind != BoolPredUnary::LogicalNot) {
    gaudi_fill_scalar_(out, at::Scalar(kind == BoolPredUnary::IsFinite));
    return out;
  }

  const auto dt = to_grt_dtype(src.scalar_type(), tag);
  // Fast native 256B-SIMD path for bool/uint8 logical_not / bitwise_not (zero FP32 unpack/pack!).
  if (kind == BoolPredUnary::LogicalNot &&
      (src.scalar_type() == at::kBool || src.scalar_type() == at::kByte) &&
      src.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    ScopedContext ctx(dev);
    const grt_addr_t xa = resolve_tensor_addr(dev, src);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    {
      PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
      check_grt(grt_op_byte_logic_1d(
                    ctx, xa, kNullGrtAddr, oa,
                    static_cast<uint32_t>(src.numel()), GRT_BLOGIC_BOOL_NOT),
                "grt_op_byte_logic_1d");
      prep_op.commit();
    }
    return out;
  }

  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const std::string key = std::string("aten_bu_") + tag + "_" + aten_dt_tag(dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto x = b.input(dt);
    CgVal y = x;
    switch (kind) {
      case BoolPredUnary::LogicalNot:
        y = b.cmp_eq(x, b.constant(0.0f));
        break;
      case BoolPredUnary::IsNan:
        y = b.cmp_ne(x, x);
        break;
      case BoolPredUnary::IsInf:
        y = b.cmp_gt(b.abs(x), b.constant(std::numeric_limits<float>::max()));
        break;
      case BoolPredUnary::IsNegInf:
        y = b.cmp_lt(x, b.constant(-std::numeric_limits<float>::max()));
        break;
      case BoolPredUnary::IsPosInf:
        y = b.cmp_gt(x, b.constant(std::numeric_limits<float>::max()));
        break;
      case BoolPredUnary::IsFinite:
        y = b.cmp_le(b.abs(x), b.constant(std::numeric_limits<float>::max()));
        break;
    }
    b.output(y, GRT_DTYPE_UINT8);
    return b.build();
  });

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        {xa}, {oa}, rows, cols);
    prep_op.commit();
  }
  return out;
}

at::Tensor& gaudi_logical_not_out(const at::Tensor& self, at::Tensor& out) {
  return launch_gaudi_bool_unary_out(self, out, BoolPredUnary::LogicalNot, "logical_not");
}
at::Tensor gaudi_logical_not(const at::Tensor& self) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  return gaudi_logical_not_out(self, out);
}
at::Tensor& gaudi_logical_not_inplace(at::Tensor& self) {
  TORCH_CHECK(self.scalar_type() == at::kBool, "gaudi::logical_not_: bool tensor required");
  return gaudi_logical_not_out(self, self);
}
at::Tensor& gaudi_bitwise_not_out(const at::Tensor& self, at::Tensor& out) {
  TORCH_CHECK(self.scalar_type() == at::kBool && out.scalar_type() == at::kBool,
              "gaudi::bitwise_not: bool tensors required");
  return launch_gaudi_bool_unary_out(self, out, BoolPredUnary::LogicalNot, "logical_not");
}
at::Tensor gaudi_bitwise_not(const at::Tensor& self) {
  TORCH_CHECK(self.scalar_type() == at::kBool, "gaudi::bitwise_not: bool tensor required");
  return gaudi_logical_not(self);
}
at::Tensor gaudi_isnan(const at::Tensor& self) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  return launch_gaudi_bool_unary_out(self, out, BoolPredUnary::IsNan, "isnan");
}
at::Tensor gaudi_isinf(const at::Tensor& self) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  return launch_gaudi_bool_unary_out(self, out, BoolPredUnary::IsInf, "isinf");
}
at::Tensor& gaudi_isneginf_out(const at::Tensor& self, at::Tensor& out) {
  return launch_gaudi_bool_unary_out(self, out, BoolPredUnary::IsNegInf, "isneginf");
}
at::Tensor gaudi_isneginf(const at::Tensor& self) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  return gaudi_isneginf_out(self, out);
}
at::Tensor& gaudi_isposinf_out(const at::Tensor& self, at::Tensor& out) {
  return launch_gaudi_bool_unary_out(self, out, BoolPredUnary::IsPosInf, "isposinf");
}
at::Tensor gaudi_isposinf(const at::Tensor& self) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  return gaudi_isposinf_out(self, out);
}
at::Tensor gaudi_isfinite(const at::Tensor& self) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  return launch_gaudi_bool_unary_out(self, out, BoolPredUnary::IsFinite, "isfinite");
}

at::Tensor& gaudi_clamp_out(const at::Tensor& self,
                            const std::optional<at::Scalar>& min_opt,
                            const std::optional<at::Scalar>& max_opt,
                            at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::clamp");
  require_gaudi_device(out, "gaudi::clamp out", dev);
  TORCH_CHECK(min_opt.has_value() || max_opt.has_value(),
              "gaudi::clamp: at least one of min or max must be provided");
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous(), "gaudi::clamp: contiguous output tensor required");
  if (self.numel() == 0) return out;

  if (self.scalar_type() == at::kLong) {
    TORCH_CHECK(out.scalar_type() == at::kLong, "gaudi::clamp: dtype mismatch");
    const bool min_int = !min_opt.has_value() || min_opt->isIntegral(/*includeBool=*/true);
    const bool max_int = !max_opt.has_value() || max_opt->isIntegral(/*includeBool=*/true);
    if (min_int && max_int) {
      if (min_opt.has_value() && max_opt.has_value()) {
        const int64_t lo = min_opt->toLong();
        const int64_t hi = max_opt->toLong();
        if (lo > hi) {
          return gaudi_fill_scalar_(out, at::Scalar(hi));
        }
        launch_i64_binary_scalar_out(self, lo, out, GRT_I64_MAX, "gaudi::clamp");
        return launch_i64_binary_scalar_out(out, hi, out, GRT_I64_MIN, "gaudi::clamp");
      }
      if (min_opt.has_value()) {
        return launch_i64_binary_scalar_out(
            self, min_opt->toLong(), out, GRT_I64_MAX, "gaudi::clamp");
      }
      return launch_i64_binary_scalar_out(
          self, max_opt->toLong(), out, GRT_I64_MIN, "gaudi::clamp");
    }
  }
  if (self.scalar_type() == at::kInt) {
    TORCH_CHECK(out.scalar_type() == at::kInt, "gaudi::clamp: dtype mismatch");
    const bool min_int = !min_opt.has_value() || min_opt->isIntegral(/*includeBool=*/true);
    const bool max_int = !max_opt.has_value() || max_opt->isIntegral(/*includeBool=*/true);
    if (min_int && max_int) {
      constexpr int64_t kI32Min = std::numeric_limits<int32_t>::min();
      constexpr int64_t kI32Max = std::numeric_limits<int32_t>::max();
      auto clamp_to_i32 = [](int64_t v) -> int32_t {
        if (v < kI32Min) return std::numeric_limits<int32_t>::min();
        if (v > kI32Max) return std::numeric_limits<int32_t>::max();
        return static_cast<int32_t>(v);
      };
      if (min_opt.has_value() && max_opt.has_value()) {
        const int64_t lo64 = min_opt->toLong();
        const int64_t hi64 = max_opt->toLong();
        if (lo64 > hi64) {
          return gaudi_fill_scalar_(out, at::Scalar(static_cast<int64_t>(clamp_to_i32(hi64))));
        }
        launch_i32_binary_scalar_out(
            self, clamp_to_i32(lo64), out, GRT_I32_MAX, "gaudi::clamp");
        return launch_i32_binary_scalar_out(
            out, clamp_to_i32(hi64), out, GRT_I32_MIN, "gaudi::clamp");
      }
      if (min_opt.has_value()) {
        return launch_i32_binary_scalar_out(
            self, clamp_to_i32(min_opt->toLong()), out, GRT_I32_MAX, "gaudi::clamp");
      }
      return launch_i32_binary_scalar_out(
          self, clamp_to_i32(max_opt->toLong()), out, GRT_I32_MIN, "gaudi::clamp");
    }
  }

  TORCH_CHECK(is_float_codegen_dtype(self.scalar_type()),
              "gaudi::clamp: unsupported dtype ", self.scalar_type());
  TORCH_CHECK(self.scalar_type() == out.scalar_type(), "gaudi::clamp: dtype mismatch");

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto dt = to_grt_dtype(src.scalar_type(), "gaudi::clamp");
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const bool has_min = min_opt.has_value();
  const bool has_max = max_opt.has_value();
  const std::string key = std::string("aten_clamp_") + (has_min ? "l" : "") +
                          (has_max ? "u" : "") + "_" + aten_dt_tag(dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto x = b.input(dt);
    CgVal y = x;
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

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<float> srfs;
  if (has_min) srfs.push_back((min_opt->toFloat()));
  if (has_max) srfs.push_back((max_opt->toFloat()));
  const size_t nb = tensor_nbytes(out);
  {
    PreparedOpScope prep_op(ctx, {{xa, nb}}, {{oa, nb}});
    launch_codegen_c(ctx, spec,
        {xa}, {oa}, rows, cols, srfs);
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_clamp(const at::Tensor& self,
                       const std::optional<at::Scalar>& min_opt,
                       const std::optional<at::Scalar>& max_opt) {
  at::Tensor out = at::empty(self.sizes(), self.options());
  return gaudi_clamp_out(self, min_opt, max_opt, out);
}
at::Tensor& gaudi_clamp_inplace(at::Tensor& self,
                                const std::optional<at::Scalar>& min_opt,
                                const std::optional<at::Scalar>& max_opt) {
  return gaudi_clamp_out(self, min_opt, max_opt, self);
}
at::Tensor gaudi_clamp_min(const at::Tensor& self, const at::Scalar& min_val) {
  return gaudi_clamp(self, min_val, std::nullopt);
}
at::Tensor& gaudi_clamp_min_inplace(at::Tensor& self, const at::Scalar& min_val) {
  return gaudi_clamp_out(self, min_val, std::nullopt, self);
}
at::Tensor gaudi_clamp_max(const at::Tensor& self, const at::Scalar& max_val) {
  return gaudi_clamp(self, std::nullopt, max_val);
}
at::Tensor& gaudi_clamp_max_inplace(at::Tensor& self, const at::Scalar& max_val) {
  return gaudi_clamp_out(self, std::nullopt, max_val, self);
}

enum class BinaryKind { Add, Sub, Mul, Div, Max, Min, LogicalAnd, LogicalOr };

// Resolves exact-shape, ColVec ([C] / [1..1, C]), or RowVec ([..., 1]) broadcast against `out`.
// Returns true if matched; false if general N-D expand() materialization is needed.
bool try_classify_broadcast(const at::Tensor& out, const at::Tensor& x,
                            uint32_t rows, uint32_t cols, uint32_t& bc) {
  if (x.sizes() == out.sizes()) {
    bc = GRT_CG_FULL_2D;
    return true;
  }
  if (x.numel() == static_cast<int64_t>(cols) && x.dim() >= 1 &&
      static_cast<uint32_t>(x.size(-1)) == cols) {
    bc = GRT_CG_COL_VEC;
    return true;
  }
  if (x.numel() == static_cast<int64_t>(rows) && out.dim() >= 2 && x.dim() == out.dim() &&
      x.size(-1) == 1) {
    bool ok = true;
    for (int64_t i = 0; i + 1 < out.dim(); ++i) {
      if (x.size(i) != out.size(i)) ok = false;
    }
    if (ok) {
      bc = GRT_CG_ROW_VEC;
      return true;
    }
  }
  return false;
}

at::Tensor& launch_gaudi_scalar_bin_out(const at::Tensor& self, float scalar_val,
                                        bool scalar_on_lhs, float rhs_alpha,
                                        at::Tensor& out, BinaryKind kind, const char* tag) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(out, tag, dev);
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");
  if (self.numel() == 0) return out;

  if (self.scalar_type() == at::kLong || out.scalar_type() == at::kLong) {
    at::Tensor s_i32 = (self.scalar_type() == at::kLong) ? cast_i64_to_i32_device(self) : self;
    const at::ScalarType tmp_st = (out.scalar_type() == at::kLong) ? at::kInt : out.scalar_type();
    at::Tensor tmp_out = at::empty(out.sizes(), out.options().dtype(tmp_st));
    launch_gaudi_scalar_bin_out(s_i32, scalar_val, scalar_on_lhs, rhs_alpha, tmp_out, kind, tag);
    if (out.scalar_type() == at::kLong) {
      at::Tensor widened = cast_i32_to_i64_device(tmp_out);
      gaudi_copy_from(widened, out, false);
    } else {
      gaudi_copy_from(tmp_out, out, false);
    }
    return out;
  }

  require_codegen_dtype(self.scalar_type(), tag);
  require_codegen_dtype(out.scalar_type(), tag);
  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto in_dt = to_grt_dtype(src.scalar_type(), tag);
  const auto out_dt = to_grt_dtype(out.scalar_type(), tag);
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const bool use_alpha = scalar_on_lhs && (kind == BinaryKind::Add || kind == BinaryKind::Sub) &&
                         (rhs_alpha != 1.0f);
  const std::string key = std::string(scalar_on_lhs ? "aten_ls_" : "aten_rs_") + tag + "_" +
                          aten_dt_tag(in_dt) + "_" + aten_dt_tag(out_dt) + (use_alpha ? "_a" : "");
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto x = b.input(in_dt);
    auto s = b.scalar_f32();
    auto lhs = scalar_on_lhs ? s : x;
    auto rhs = scalar_on_lhs ? x : s;
    if (use_alpha) rhs = b.mul(rhs, b.scalar_f32());
    CgVal y = x;
    switch (kind) {
      case BinaryKind::Add: y = b.add(lhs, rhs); break;
      case BinaryKind::Sub: y = b.sub(lhs, rhs); break;
      case BinaryKind::Mul: y = b.mul(lhs, rhs); break;
      case BinaryKind::Div: y = b.div(lhs, rhs); break;
      case BinaryKind::Max: y = b.max(lhs, rhs); break;
      case BinaryKind::Min: y = b.min(lhs, rhs); break;
      case BinaryKind::LogicalAnd:
        y = b.mul(b.cmp_ne(lhs, b.constant(0.0f)), b.cmp_ne(rhs, b.constant(0.0f)));
        break;
      case BinaryKind::LogicalOr:
        y = b.max(b.cmp_ne(lhs, b.constant(0.0f)), b.cmp_ne(rhs, b.constant(0.0f)));
        break;
    }
    b.output(y, out_dt);
    return b.build();
  });

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<float> srfs = {(scalar_val)};
  if (use_alpha) srfs.push_back((rhs_alpha));
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        {xa}, {oa}, rows, cols, srfs);
    prep_op.commit();
  }
  return out;
}

bool try_to_i32_op(BinaryKind kind, uint32_t& op) {
  switch (kind) {
    case BinaryKind::Add: op = GRT_I32_ADD; return true;
    case BinaryKind::Sub: op = GRT_I32_SUB; return true;
    case BinaryKind::Mul: op = GRT_I32_MUL; return true;
    case BinaryKind::Min: op = GRT_I32_MIN; return true;
    case BinaryKind::Max: op = GRT_I32_MAX; return true;
    default: return false;
  }
}

bool try_to_i64_op(BinaryKind kind, uint32_t& op) {
  switch (kind) {
    case BinaryKind::Add: op = GRT_I64_ADD; return true;
    case BinaryKind::Sub: op = GRT_I64_SUB; return true;
    case BinaryKind::Mul: op = GRT_I64_MUL; return true;
    case BinaryKind::Min: op = GRT_I64_MIN; return true;
    case BinaryKind::Max: op = GRT_I64_MAX; return true;
    default: return false;
  }
}

// Dispatches scalar binary op through exact 32/64-bit integer kernels whenever operands and
// output are integral, falling back to FP32 PointwiseBuilder only for floating-point ops.
at::Tensor& launch_gaudi_scalar_bin_exact_out(const at::Tensor& self, const at::Scalar& other,
                                              const at::Scalar& alpha, bool scalar_on_lhs,
                                              at::Tensor& out, BinaryKind kind, const char* tag) {
  const bool int_eligible =
      c10::isIntegralType(self.scalar_type(), /*includeBool=*/true) &&
      other.isIntegral(/*includeBool=*/true) &&
      alpha.isIntegral(/*includeBool=*/true) &&
      (out.scalar_type() == at::kInt || out.scalar_type() == at::kLong);
  if (int_eligible) {
    const int64_t a_val = (kind == BinaryKind::Add || kind == BinaryKind::Sub) ? alpha.toLong() : 1ll;
    const int64_t s_val = other.toLong();
    if (out.scalar_type() == at::kLong) {
      uint32_t iop{};
      if (try_to_i64_op(kind, iop)) {
        if (!scalar_on_lhs) {
          const int64_t eff = (kind == BinaryKind::Add || kind == BinaryKind::Sub)
              ? static_cast<int64_t>(static_cast<uint64_t>(s_val) * static_cast<uint64_t>(a_val))
              : s_val;
          return launch_i64_binary_scalar_out(self, eff, out, iop, tag, /*scalar_on_lhs=*/false);
        }
        at::Tensor rhs = self;
        if (a_val != 1ll) {
          rhs = at::empty(self.sizes(), self.options().dtype(at::kLong));
          launch_i64_binary_scalar_out(self, a_val, rhs, GRT_I64_MUL, tag);
        }
        return launch_i64_binary_scalar_out(rhs, s_val, out, iop, tag, /*scalar_on_lhs=*/true);
      }
    } else if (out.scalar_type() == at::kInt) {
      uint32_t iop{};
      if (try_to_i32_op(kind, iop)) {
        if (!scalar_on_lhs) {
          const int32_t eff = (kind == BinaryKind::Add || kind == BinaryKind::Sub)
              ? static_cast<int32_t>(static_cast<uint64_t>(s_val) * static_cast<uint64_t>(a_val))
              : static_cast<int32_t>(s_val);
          return launch_i32_binary_scalar_out(self, eff, out, iop, tag, /*scalar_on_lhs=*/false);
        }
        at::Tensor rhs = self;
        if (a_val != 1ll) {
          rhs = at::empty(self.sizes(), self.options().dtype(at::kInt));
          launch_i32_binary_scalar_out(
              self, static_cast<int32_t>(a_val), rhs, GRT_I32_MUL, tag);
        }
        return launch_i32_binary_scalar_out(
            rhs, static_cast<int32_t>(s_val), out, iop, tag, /*scalar_on_lhs=*/true);
      }
    }
  }
  const float af = (kind == BinaryKind::Add || kind == BinaryKind::Sub) ? alpha.toFloat() : 1.0f;
  if (!scalar_on_lhs) {
    return launch_gaudi_scalar_bin_out(
        self, other.toFloat() * af, /*scalar_on_lhs=*/false, 1.0f, out, kind, tag);
  }
  return launch_gaudi_scalar_bin_out(self, other.toFloat(), /*scalar_on_lhs=*/true, af, out, kind, tag);
}

at::Tensor& launch_gaudi_binary_out(const at::Tensor& self, const at::Tensor& other,
                                    at::Tensor& out, BinaryKind kind, const at::Scalar& alpha_s,
                                    const char* tag) {
  const bool a_cpu_s = (self.dim() == 0 && self.device().is_cpu());
  const bool b_cpu_s = (other.dim() == 0 && other.device().is_cpu());
  if (a_cpu_s && !b_cpu_s) {
    return launch_gaudi_scalar_bin_exact_out(
        other, self.item(), alpha_s, /*scalar_on_lhs=*/true, out, kind, tag);
  }
  if (b_cpu_s && !a_cpu_s) {
    return launch_gaudi_scalar_bin_exact_out(
        self, other.item(), alpha_s, /*scalar_on_lhs=*/false, out, kind, tag);
  }

  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(other, tag, dev);
  require_gaudi_device(out, tag, dev);
  const auto out_sizes = at::infer_size(self.sizes(), other.sizes());
  if (out.sizes() != out_sizes) out.resize_(out_sizes);
  TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");
  if (out.numel() == 0) return out;

  // Exact full 64-bit / 32-bit integer Add/Sub/Mul/Min/Max (zero FP32 rounding, 0-LUT).
  const bool both_int =
      c10::isIntegralType(self.scalar_type(), /*includeBool=*/true) &&
      c10::isIntegralType(other.scalar_type(), /*includeBool=*/true) &&
      alpha_s.isIntegral(/*includeBool=*/true);
  if (both_int && out.scalar_type() == at::kLong) {
    uint32_t iop{};
    if (try_to_i64_op(kind, iop)) {
      const int64_t a_val = (kind == BinaryKind::Add || kind == BinaryKind::Sub) ? alpha_s.toLong() : 1ll;
      at::Tensor rhs = other;
      if (a_val != 1ll) {
        rhs = at::empty(other.sizes(), other.options().dtype(at::kLong));
        launch_i64_binary_scalar_out(other, a_val, rhs, GRT_I64_MUL, tag);
      }
      return launch_i64_binary_out(self, rhs, out, iop, tag);
    }
  }
  if (both_int && out.scalar_type() == at::kInt) {
    uint32_t iop{};
    if (try_to_i32_op(kind, iop)) {
      const int64_t a_val = (kind == BinaryKind::Add || kind == BinaryKind::Sub) ? alpha_s.toLong() : 1ll;
      at::Tensor rhs = other;
      if (a_val != 1ll) {
        rhs = at::empty(other.sizes(), other.options().dtype(at::kInt));
        launch_i32_binary_scalar_out(
            other, static_cast<int32_t>(a_val), rhs, GRT_I32_MUL, tag);
      }
      return launch_i32_binary_out(self, rhs, out, iop, tag);
    }
  }

  // Exact full 64-bit non-zero test for LogicalAnd / LogicalOr with int64 operands.
  if ((kind == BinaryKind::LogicalAnd || kind == BinaryKind::LogicalOr) &&
      (self.scalar_type() == at::kLong || other.scalar_type() == at::kLong)) {
    at::Tensor a_b = (self.scalar_type() == at::kLong) ? gaudi_cast_same_device(self, at::kBool) : self;
    at::Tensor b_b = (other.scalar_type() == at::kLong) ? gaudi_cast_same_device(other, at::kBool) : other;
    return launch_gaudi_binary_out(a_b, b_b, out, kind, alpha_s, tag);
  }

  const float alpha = alpha_s.toFloat();

  // Handle remaining INT64 operands cleanly via 5xEDMA narrowing / widening.
  if (self.scalar_type() == at::kLong || other.scalar_type() == at::kLong ||
      out.scalar_type() == at::kLong) {
    at::Tensor a_w = (self.scalar_type() == at::kLong) ? cast_i64_to_i32_device(self) : self;
    at::Tensor b_w = (other.scalar_type() == at::kLong) ? cast_i64_to_i32_device(other) : other;
    const at::ScalarType tmp_st = (out.scalar_type() == at::kLong) ? at::kInt : out.scalar_type();
    at::Tensor tmp_out = at::empty(out.sizes(), out.options().dtype(tmp_st));
    launch_gaudi_binary_out(a_w, b_w, tmp_out, kind, alpha_s, tag);
    if (out.scalar_type() == at::kLong) {
      at::Tensor widened = cast_i32_to_i64_device(tmp_out);
      gaudi_copy_from(widened, out, false);
    } else {
      gaudi_copy_from(tmp_out, out, false);
    }
    return out;
  }

  require_codegen_dtype(self.scalar_type(), tag);
  require_codegen_dtype(other.scalar_type(), tag);
  require_codegen_dtype(out.scalar_type(), tag);

  // Fast path: exact-shape contiguous float Add with alpha==1 uses GaudiRT's canonical residual_add.
  if (kind == BinaryKind::Add && alpha == 1.0f &&
      is_float_codegen_dtype(out.scalar_type()) &&
      self.scalar_type() == out.scalar_type() && other.scalar_type() == out.scalar_type() &&
      self.sizes() == other.sizes() && self.is_contiguous() && other.is_contiguous()) {
    uint32_t rows = 0u, cols = 0u;
    flatten_2d_shape(out, rows, cols);
    const auto dt = to_grt_dtype(out.scalar_type(), tag);
    ScopedContext ctx(dev);
    const grt_addr_t aa = resolve_tensor_addr(dev, self);
    const grt_addr_t ba = resolve_tensor_addr(dev, other);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    const size_t nb = tensor_nbytes(out);
    {
      PreparedOpScope prep_op(ctx, {{aa, nb}, {ba, nb}}, {{oa, nb}});
      check_grt(grt_op_residual_add(ctx, aa, ba, oa, rows, cols, dt),
                "grt_op_residual_add");
      prep_op.commit();
    }
    return out;
  }

  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(out, rows, cols);
  at::Tensor a_c = self.is_contiguous() ? self : self.contiguous();
  at::Tensor b_c = other.is_contiguous() ? other : other.contiguous();
  uint32_t lhs_bc = GRT_CG_FULL_2D;
  uint32_t rhs_bc = GRT_CG_FULL_2D;
  if (!try_classify_broadcast(out, a_c, rows, cols, lhs_bc)) {
    a_c = a_c.expand(out.sizes()).contiguous();
    lhs_bc = GRT_CG_FULL_2D;
  }
  if (!try_classify_broadcast(out, b_c, rows, cols, rhs_bc)) {
    b_c = b_c.expand(out.sizes()).contiguous();
    rhs_bc = GRT_CG_FULL_2D;
  }

  // Fast native 256B-SIMD path for bool/uint8 LogicalOr & LogicalAnd (Full2D and RowVec broadcast).
  if ((kind == BinaryKind::LogicalOr || kind == BinaryKind::LogicalAnd) &&
      (a_c.scalar_type() == at::kBool || a_c.scalar_type() == at::kByte) &&
      (b_c.scalar_type() == at::kBool || b_c.scalar_type() == at::kByte) &&
      out.scalar_type() == at::kBool &&
      out.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    const auto bop = (kind == BinaryKind::LogicalOr)
        ? GRT_BLOGIC_BOOL_OR
        : GRT_BLOGIC_BOOL_AND;
    if (lhs_bc == GRT_CG_FULL_2D && rhs_bc == GRT_CG_FULL_2D) {
      ScopedContext ctx(dev);
      const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
      const grt_addr_t ba = resolve_tensor_addr(dev, b_c);
      const grt_addr_t oa = resolve_tensor_addr(dev, out);
      {
        PreparedOpScope prep_op(ctx, {{aa, tensor_nbytes(a_c)}, {ba, tensor_nbytes(b_c)}}, {{oa, tensor_nbytes(out)}});
        check_grt(grt_op_byte_logic_1d(
                      ctx, aa, ba, oa, static_cast<uint32_t>(out.numel()), bop),
                  "grt_op_byte_logic_1d");
        prep_op.commit();
      }
      return out;
    }
    if ((lhs_bc == GRT_CG_FULL_2D && rhs_bc == GRT_CG_ROW_VEC) ||
        (lhs_bc == GRT_CG_ROW_VEC && rhs_bc == GRT_CG_FULL_2D)) {
      const at::Tensor& full_t = (lhs_bc == GRT_CG_FULL_2D) ? a_c : b_c;
      const at::Tensor& row_t  = (lhs_bc == GRT_CG_FULL_2D) ? b_c : a_c;
      ScopedContext ctx(dev);
      const grt_addr_t fa = resolve_tensor_addr(dev, full_t);
      const grt_addr_t ra = resolve_tensor_addr(dev, row_t);
      const grt_addr_t oa = resolve_tensor_addr(dev, out);
      {
        PreparedOpScope prep_op(ctx, {{fa, tensor_nbytes(full_t)}, {ra, tensor_nbytes(row_t)}}, {{oa, tensor_nbytes(out)}});
        check_grt(grt_op_byte_logic_row_bcast(ctx, fa, ra, oa, rows, cols, bop),
                  "grt_op_byte_logic_row_bcast");
        prep_op.commit();
      }
      return out;
    }
  }

  const auto a_dt = to_grt_dtype(a_c.scalar_type(), tag);
  const auto b_dt = to_grt_dtype(b_c.scalar_type(), tag);
  const auto o_dt = to_grt_dtype(out.scalar_type(), tag);
  const bool use_alpha = (kind == BinaryKind::Add || kind == BinaryKind::Sub) && (alpha != 1.0f);
  const std::string key = std::string("aten_b_") + tag + "_" + aten_dt_tag(a_dt) + "_" +
                          aten_dt_tag(b_dt) + "_" + aten_dt_tag(o_dt) + "_" +
                          bcast_tag(lhs_bc) + bcast_tag(rhs_bc) + (use_alpha ? "_a" : "");
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto lhs = b.input(a_dt, lhs_bc);
    auto rhs = b.input(b_dt, rhs_bc);
    if (use_alpha) rhs = b.mul(rhs, b.scalar_f32());
    CgVal y = lhs;
    switch (kind) {
      case BinaryKind::Add: y = b.add(lhs, rhs); break;
      case BinaryKind::Sub: y = b.sub(lhs, rhs); break;
      case BinaryKind::Mul: y = b.mul(lhs, rhs); break;
      case BinaryKind::Div: y = b.div(lhs, rhs); break;
      case BinaryKind::Max: y = b.max(lhs, rhs); break;
      case BinaryKind::Min: y = b.min(lhs, rhs); break;
      case BinaryKind::LogicalAnd:
        y = b.mul(b.cmp_ne(lhs, b.constant(0.0f)), b.cmp_ne(rhs, b.constant(0.0f)));
        break;
      case BinaryKind::LogicalOr:
        y = b.max(b.cmp_ne(lhs, b.constant(0.0f)), b.cmp_ne(rhs, b.constant(0.0f)));
        break;
    }
    b.output(y, o_dt);
    return b.build();
  });

  ScopedContext ctx(dev);
  const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
  const grt_addr_t ba = resolve_tensor_addr(dev, b_c);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<float> srfs;
  if (use_alpha) srfs.push_back((alpha));
  {
    PreparedOpScope prep_op(ctx, {{aa, tensor_nbytes(a_c)}, {ba, tensor_nbytes(b_c)}}, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        {aa, ba},
        {oa}, rows, cols, srfs);
    prep_op.commit();
  }
  return out;
}

at::Tensor alloc_binary_out(const at::Tensor& a, const at::Tensor& b, bool true_div = false) {
  const bool a_cpu_s = (a.dim() == 0 && a.device().is_cpu());
  const bool b_cpu_s = (b.dim() == 0 && b.device().is_cpu());
  at::ScalarType res_st = at::result_type(a, b);
  if (true_div && c10::isIntegralType(res_st, /*includeBool=*/true)) {
    res_st = at::kFloat;
  }
  if (a_cpu_s && !b_cpu_s) return at::empty(b.sizes(), b.options().dtype(res_st));
  if (b_cpu_s && !a_cpu_s) return at::empty(a.sizes(), a.options().dtype(res_st));
  return at::empty(at::infer_size(a.sizes(), b.sizes()), a.options().dtype(res_st));
}

at::Tensor& gaudi_add_out(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::Add, alpha, "add");
}
at::Tensor gaudi_add_tensor(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_add_out(a, b, alpha, out);
}
at::Tensor& gaudi_add_inplace(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  return gaudi_add_out(self, other, alpha, self);
}
at::Tensor& gaudi_sub_out(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::Sub, alpha, "sub");
}
at::Tensor gaudi_sub_tensor(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_sub_out(a, b, alpha, out);
}
at::Tensor& gaudi_sub_inplace(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  return gaudi_sub_out(self, other, alpha, self);
}
at::Tensor& gaudi_mul_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::Mul, at::Scalar(1), "mul");
}
at::Tensor gaudi_mul_tensor(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_mul_out(a, b, out);
}
at::Tensor& gaudi_mul_inplace(at::Tensor& self, const at::Tensor& other) {
  return gaudi_mul_out(self, other, self);
}
at::Tensor& gaudi_div_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::Div, at::Scalar(1), "div");
}
at::Tensor gaudi_div_tensor(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b, /*true_div=*/true);
  return gaudi_div_out(a, b, out);
}
at::Tensor& gaudi_div_inplace(at::Tensor& self, const at::Tensor& other) {
  return gaudi_div_out(self, other, self);
}

at::Tensor gaudi_add_scalar(const at::Tensor& a, const at::Scalar& other, const at::Scalar& alpha) {
  const at::ScalarType st = at::result_type(a, other);
  at::Tensor out = at::empty(a.sizes(), a.options().dtype(st));
  return launch_gaudi_scalar_bin_exact_out(a, other, alpha, false, out, BinaryKind::Add, "add");
}
at::Tensor& gaudi_add_scalar_inplace(at::Tensor& a, const at::Scalar& other, const at::Scalar& alpha) {
  return launch_gaudi_scalar_bin_exact_out(a, other, alpha, false, a, BinaryKind::Add, "add");
}
at::Tensor gaudi_sub_scalar(const at::Tensor& a, const at::Scalar& other, const at::Scalar& alpha) {
  const at::ScalarType st = at::result_type(a, other);
  at::Tensor out = at::empty(a.sizes(), a.options().dtype(st));
  return launch_gaudi_scalar_bin_exact_out(a, other, alpha, false, out, BinaryKind::Sub, "sub");
}
at::Tensor& gaudi_sub_scalar_inplace(at::Tensor& a, const at::Scalar& other, const at::Scalar& alpha) {
  return launch_gaudi_scalar_bin_exact_out(a, other, alpha, false, a, BinaryKind::Sub, "sub");
}
at::Tensor gaudi_mul_scalar(const at::Tensor& a, const at::Scalar& other) {
  const at::ScalarType st = at::result_type(a, other);
  at::Tensor out = at::empty(a.sizes(), a.options().dtype(st));
  return launch_gaudi_scalar_bin_exact_out(a, other, at::Scalar(1), false, out, BinaryKind::Mul, "mul");
}
at::Tensor& gaudi_mul_scalar_inplace(at::Tensor& a, const at::Scalar& other) {
  return launch_gaudi_scalar_bin_exact_out(a, other, at::Scalar(1), false, a, BinaryKind::Mul, "mul");
}
at::Tensor gaudi_div_scalar(const at::Tensor& a, const at::Scalar& other) {
  at::ScalarType st = at::result_type(a, other);
  if (c10::isIntegralType(st, /*includeBool=*/true)) st = at::kFloat;
  at::Tensor out = at::empty(a.sizes(), a.options().dtype(st));
  return launch_gaudi_scalar_bin_out(a, other.toFloat(), false, 1.0f, out, BinaryKind::Div, "div");
}
at::Tensor& gaudi_div_scalar_inplace(at::Tensor& a, const at::Scalar& other) {
  return launch_gaudi_scalar_bin_out(a, other.toFloat(), false, 1.0f, a, BinaryKind::Div, "div");
}

// Exact signed integer floor/trunc division by any non-zero integer scalar (0-LUT, full 32/64-bit).
at::Tensor& gaudi_int_floor_div_scalar_out(const at::Tensor& self, int64_t divisor,
                                           bool trunc_mode, at::Tensor& out) {
  TORCH_CHECK(divisor != 0, "gaudi::div(rounding_mode): division by zero");
  const int dev = require_gaudi_device(self, "gaudi::div_mode");
  require_gaudi_device(out, "gaudi::div_mode out", dev);
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous(), "gaudi::div_mode: contiguous output tensor required");
  if (self.numel() == 0) return out;
  if (out.scalar_type() == at::kLong) {
    const auto iop = trunc_mode ? GRT_I64_TRUNC_DIV
                                : GRT_I64_FLOOR_DIV;
    return launch_i64_binary_scalar_out(self, divisor, out, iop, "gaudi::div_mode");
  }
  if (out.scalar_type() == at::kInt) {
    const auto iop = trunc_mode ? GRT_I32_TRUNC_DIV
                                : GRT_I32_FLOOR_DIV;
    if (divisor >= std::numeric_limits<int32_t>::min() &&
        divisor <= std::numeric_limits<int32_t>::max()) {
      return launch_i32_binary_scalar_out(
          self, static_cast<int32_t>(divisor), out, iop, "gaudi::div_mode");
    }
    at::Tensor tmp64 = at::empty(out.sizes(), out.options().dtype(at::kLong));
    launch_i64_binary_scalar_out(
        self, divisor, tmp64,
        trunc_mode ? GRT_I64_TRUNC_DIV : GRT_I64_FLOOR_DIV,
        "gaudi::div_mode");
    gaudi_copy_from(cast_i64_to_i32_device(tmp64), out, false);
    return out;
  }
  // Sub-32-bit integral dtypes (int8/uint8): promote through exact int32.
  at::Tensor tmp32 = at::empty(out.sizes(), out.options().dtype(at::kInt));
  gaudi_int_floor_div_scalar_out(self, divisor, trunc_mode, tmp32);
  gaudi_copy_from(gaudi_cast_same_device(tmp32, out.scalar_type()), out, false);
  return out;
}

at::Tensor gaudi_div_scalar_mode(const at::Tensor& self, const at::Scalar& other,
                                 std::optional<c10::string_view> rounding_mode) {
  if (!rounding_mode.has_value()) {
    return gaudi_div_scalar(self, other);
  }
  const bool is_floor = (*rounding_mode == "floor");
  const bool is_trunc = (*rounding_mode == "trunc");
  TORCH_CHECK(is_floor || is_trunc,
              "gaudi::div.Scalar_mode: unsupported rounding_mode '", *rounding_mode, "'");
  if (c10::isIntegralType(self.scalar_type(), /*includeBool=*/false) && other.isIntegral(false)) {
    at::Tensor out = at::empty(self.sizes(), self.options());
    return gaudi_int_floor_div_scalar_out(self, other.toLong(), is_trunc, out);
  }
  // Floating-point floor/trunc via int32 roundtrip for moderate values.
  at::Tensor q = gaudi_div_scalar(self, other);
  at::Tensor qi = gaudi_cast_same_device(q, at::kInt);
  return gaudi_cast_same_device(qi, q.scalar_type());
}

at::Tensor& gaudi_div_scalar_mode_inplace(at::Tensor& self, const at::Scalar& other,
                                          std::optional<c10::string_view> rounding_mode) {
  at::Tensor res = gaudi_div_scalar_mode(self, other, rounding_mode);
  gaudi_copy_from(res, self, false);
  return self;
}

at::Tensor gaudi_div_tensor_mode(const at::Tensor& self, const at::Tensor& other,
                                 std::optional<c10::string_view> rounding_mode) {
  if (!rounding_mode.has_value()) {
    return gaudi_div_tensor(self, other);
  }
  if (other.dim() == 0 && other.device().is_cpu()) {
    return gaudi_div_scalar_mode(self, other.item(), rounding_mode);
  }
  const bool is_floor = (*rounding_mode == "floor");
  const bool is_trunc = (*rounding_mode == "trunc");
  TORCH_CHECK(is_floor || is_trunc, "gaudi::div.Tensor_mode: unsupported rounding_mode");
  const at::ScalarType res_st = at::result_type(self, other);
  if (c10::isIntegralType(self.scalar_type(), /*includeBool=*/false) &&
      c10::isIntegralType(other.scalar_type(), /*includeBool=*/false)) {
    if (self.dim() == 0 && self.device().is_cpu()) {
      at::Tensor out = at::empty(other.sizes(), other.options().dtype(res_st));
      if (res_st == at::kLong) {
        return launch_i64_binary_scalar_out(
            other, self.item<int64_t>(), out,
            is_trunc ? GRT_I64_TRUNC_DIV : GRT_I64_FLOOR_DIV,
            "gaudi::div_mode", /*scalar_on_lhs=*/true);
      }
      if (res_st == at::kInt) {
        return launch_i32_binary_scalar_out(
            other, static_cast<int32_t>(self.item<int64_t>()), out,
            is_trunc ? GRT_I32_TRUNC_DIV : GRT_I32_FLOOR_DIV,
            "gaudi::div_mode", /*scalar_on_lhs=*/true);
      }
    } else if (res_st == at::kLong) {
      at::Tensor out = at::empty(at::infer_size(self.sizes(), other.sizes()),
                                 self.options().dtype(at::kLong));
      return launch_i64_binary_out(
          self, other, out,
          is_trunc ? GRT_I64_TRUNC_DIV : GRT_I64_FLOOR_DIV,
          "gaudi::div_mode");
    } else if (res_st == at::kInt) {
      at::Tensor out = at::empty(at::infer_size(self.sizes(), other.sizes()),
                                 self.options().dtype(at::kInt));
      return launch_i32_binary_out(
          self, other, out,
          is_trunc ? GRT_I32_TRUNC_DIV : GRT_I32_FLOOR_DIV,
          "gaudi::div_mode");
    }
  }
  at::Tensor q = gaudi_div_tensor(self, other);
  if (c10::isIntegralType(res_st, false)) {
    at::Tensor shifted = is_floor ? gaudi_sub_scalar(q, at::Scalar(0.5 - 1e-4), at::Scalar(1)) : q;
    return gaudi_cast_same_device(shifted, res_st);
  }
  return q;
}

at::Tensor& gaudi_div_tensor_mode_inplace(at::Tensor& self, const at::Tensor& other,
                                          std::optional<c10::string_view> rounding_mode) {
  at::Tensor res = gaudi_div_tensor_mode(self, other, rounding_mode);
  gaudi_copy_from(res, self, false);
  return self;
}

at::Tensor gaudi_floor_divide(const at::Tensor& self, const at::Tensor& other) {
  return gaudi_div_tensor_mode(self, other, c10::string_view("floor"));
}
at::Tensor gaudi_floor_divide_scalar(const at::Tensor& self, const at::Scalar& other) {
  return gaudi_div_scalar_mode(self, other, c10::string_view("floor"));
}

at::Tensor& gaudi_remainder_scalar_out(const at::Tensor& self, const at::Scalar& other,
                                       at::Tensor& out) {
  if (other.isIntegral(/*includeBool=*/false) &&
      c10::isIntegralType(self.scalar_type(), /*includeBool=*/false)) {
    if (out.scalar_type() == at::kLong) {
      return launch_i64_binary_scalar_out(
          self, other.toLong(), out, GRT_I64_REMAINDER, "gaudi::remainder");
    }
    if (out.scalar_type() == at::kInt) {
      const int64_t dv = other.toLong();
      if (dv >= std::numeric_limits<int32_t>::min() && dv <= std::numeric_limits<int32_t>::max()) {
        return launch_i32_binary_scalar_out(
            self, static_cast<int32_t>(dv), out, GRT_I32_REMAINDER, "gaudi::remainder");
      }
    }
  }
  at::Tensor q = gaudi_div_scalar_mode(self, other, c10::string_view("floor"));
  at::Tensor prod = gaudi_mul_scalar(q, other);
  at::Tensor res = gaudi_sub_tensor(self, prod, at::Scalar(1));
  if (out.sizes() != res.sizes()) out.resize_(res.sizes());
  gaudi_copy_from(res, out, false);
  return out;
}
at::Tensor gaudi_remainder_scalar(const at::Tensor& self, const at::Scalar& other) {
  if (other.isIntegral(/*includeBool=*/false) &&
      c10::isIntegralType(self.scalar_type(), /*includeBool=*/false)) {
    if (self.scalar_type() == at::kLong) {
      at::Tensor out = at::empty(self.sizes(), self.options());
      return launch_i64_binary_scalar_out(
          self, other.toLong(), out, GRT_I64_REMAINDER, "gaudi::remainder");
    }
    if (self.scalar_type() == at::kInt) {
      const int64_t dv = other.toLong();
      if (dv >= std::numeric_limits<int32_t>::min() && dv <= std::numeric_limits<int32_t>::max()) {
        at::Tensor out = at::empty(self.sizes(), self.options());
        return launch_i32_binary_scalar_out(
            self, static_cast<int32_t>(dv), out, GRT_I32_REMAINDER, "gaudi::remainder");
      }
    }
  }
  at::Tensor q = gaudi_div_scalar_mode(self, other, c10::string_view("floor"));
  at::Tensor prod = gaudi_mul_scalar(q, other);
  return gaudi_sub_tensor(self, prod, at::Scalar(1));
}
at::Tensor& gaudi_remainder_tensor_out(const at::Tensor& self, const at::Tensor& other,
                                       at::Tensor& out) {
  if (other.dim() == 0 && other.device().is_cpu()) {
    return gaudi_remainder_scalar_out(self, other.item(), out);
  }
  if (c10::isIntegralType(self.scalar_type(), /*includeBool=*/false) &&
      c10::isIntegralType(other.scalar_type(), /*includeBool=*/false)) {
    if (self.dim() == 0 && self.device().is_cpu()) {
      if (out.scalar_type() == at::kLong) {
        return launch_i64_binary_scalar_out(
            other, self.item<int64_t>(), out, GRT_I64_REMAINDER,
            "gaudi::remainder", /*scalar_on_lhs=*/true);
      }
      if (out.scalar_type() == at::kInt) {
        return launch_i32_binary_scalar_out(
            other, static_cast<int32_t>(self.item<int64_t>()), out,
            GRT_I32_REMAINDER, "gaudi::remainder", /*scalar_on_lhs=*/true);
      }
    } else if (out.scalar_type() == at::kLong) {
      return launch_i64_binary_out(
          self, other, out, GRT_I64_REMAINDER, "gaudi::remainder");
    } else if (out.scalar_type() == at::kInt) {
      return launch_i32_binary_out(
          self, other, out, GRT_I32_REMAINDER, "gaudi::remainder");
    }
  }
  at::Tensor q = gaudi_div_tensor_mode(self, other, c10::string_view("floor"));
  at::Tensor prod = gaudi_mul_tensor(q, other);
  at::Tensor res = gaudi_sub_tensor(self, prod, at::Scalar(1));
  if (out.sizes() != res.sizes()) out.resize_(res.sizes());
  gaudi_copy_from(res, out, false);
  return out;
}
at::Tensor gaudi_remainder_tensor(const at::Tensor& self, const at::Tensor& other) {
  if (other.dim() == 0 && other.device().is_cpu()) {
    return gaudi_remainder_scalar(self, other.item());
  }
  const at::ScalarType res_st = at::result_type(self, other);
  if (c10::isIntegralType(self.scalar_type(), /*includeBool=*/false) &&
      c10::isIntegralType(other.scalar_type(), /*includeBool=*/false) &&
      (res_st == at::kLong || res_st == at::kInt)) {
    const bool a_cpu = (self.dim() == 0 && self.device().is_cpu());
    const auto out_sizes = a_cpu ? other.sizes().vec() : at::infer_size(self.sizes(), other.sizes());
    at::Tensor out = at::empty(out_sizes, (a_cpu ? other.options() : self.options()).dtype(res_st));
    return gaudi_remainder_tensor_out(self, other, out);
  }
  at::Tensor q = gaudi_div_tensor_mode(self, other, c10::string_view("floor"));
  at::Tensor prod = gaudi_mul_tensor(q, other);
  return gaudi_sub_tensor(self, prod, at::Scalar(1));
}

at::Tensor& gaudi_maximum_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::Max, at::Scalar(1), "max");
}
at::Tensor gaudi_maximum(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_maximum_out(a, b, out);
}
at::Tensor& gaudi_minimum_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::Min, at::Scalar(1), "min");
}
at::Tensor gaudi_minimum(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_minimum_out(a, b, out);
}

at::Tensor& gaudi_logical_and_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::LogicalAnd, at::Scalar(1), "land");
}
at::Tensor gaudi_logical_and(const at::Tensor& a, const at::Tensor& b) {
  const auto sz = at::infer_size(a.sizes(), b.sizes());
  at::Tensor out = at::empty(sz, a.options().dtype(at::kBool));
  return gaudi_logical_and_out(a, b, out);
}
at::Tensor& gaudi_logical_and_inplace(at::Tensor& self, const at::Tensor& other) {
  return gaudi_logical_and_out(self, other, self);
}
at::Tensor& gaudi_logical_or_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_gaudi_binary_out(a, b, out, BinaryKind::LogicalOr, at::Scalar(1), "lor");
}
at::Tensor gaudi_logical_or(const at::Tensor& a, const at::Tensor& b) {
  const auto sz = at::infer_size(a.sizes(), b.sizes());
  at::Tensor out = at::empty(sz, a.options().dtype(at::kBool));
  return gaudi_logical_or_out(a, b, out);
}
at::Tensor& gaudi_logical_or_inplace(at::Tensor& self, const at::Tensor& other) {
  return gaudi_logical_or_out(self, other, self);
}

at::Tensor& gaudi_ne_tensor_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out);
at::Tensor& gaudi_ne_scalar_out(const at::Tensor& a, const at::Scalar& b, at::Tensor& out);

uint32_t map_i64_bitwise_to_i32(uint32_t op) {
  switch (op) {
    case GRT_I64_BITWISE_AND: return GRT_I32_BITWISE_AND;
    case GRT_I64_BITWISE_OR:  return GRT_I32_BITWISE_OR;
    case GRT_I64_BITWISE_XOR: return GRT_I32_BITWISE_XOR;
    case GRT_I64_SHL:        return GRT_I32_SHL;
    case GRT_I64_ASHR:       return GRT_I32_ASHR;
    default:
      TORCH_CHECK(false, "gaudi::bitwise: unsupported op");
  }
}

at::Tensor& launch_bitwise_binary_out(const at::Tensor& a, const at::Tensor& b,
                                      at::Tensor& out, uint32_t op,
                                      const char* tag) {
  const bool is_shift = (op == GRT_I64_SHL ||
                         op == GRT_I64_ASHR);
  if (!is_shift && a.scalar_type() == at::kBool && b.scalar_type() == at::kBool &&
      out.scalar_type() == at::kBool) {
    if (op == GRT_I64_BITWISE_AND) return gaudi_logical_and_out(a, b, out);
    if (op == GRT_I64_BITWISE_OR) return gaudi_logical_or_out(a, b, out);
    return gaudi_ne_tensor_out(a, b, out);
  }
  if (!is_shift && a.scalar_type() == at::kByte && b.scalar_type() == at::kByte &&
      out.scalar_type() == at::kByte) {
    const int dev = require_gaudi_device(a, tag);
    require_gaudi_device(b, tag, dev);
    require_gaudi_device(out, tag, dev);
    const auto out_sizes = at::infer_size(a.sizes(), b.sizes());
    if (out.sizes() != out_sizes) out.resize_(out_sizes);
    TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");
    if (out.numel() == 0) return out;
    if (out.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      const auto bop = (op == GRT_I64_BITWISE_OR)
          ? GRT_BLOGIC_U8_OR
          : (op == GRT_I64_BITWISE_AND)
              ? GRT_BLOGIC_U8_AND
              : GRT_BLOGIC_U8_XOR;
      at::Tensor ac = (a.sizes() == out_sizes && a.is_contiguous()) ? a : a.expand(out_sizes).contiguous();
      at::Tensor bc = (b.sizes() == out_sizes && b.is_contiguous()) ? b : b.expand(out_sizes).contiguous();
      ScopedContext ctx(dev);
      const grt_addr_t aa = resolve_tensor_addr(dev, ac);
      const grt_addr_t ba = resolve_tensor_addr(dev, bc);
      const grt_addr_t oa = resolve_tensor_addr(dev, out);
      {
        PreparedOpScope prep_op(ctx, {{aa, tensor_nbytes(ac)}, {ba, tensor_nbytes(bc)}}, {{oa, tensor_nbytes(out)}});
        check_grt(grt_op_byte_logic_1d(
                      ctx, aa, ba, oa, static_cast<uint32_t>(out.numel()), bop),
                  "grt_op_byte_logic_1d");
        prep_op.commit();
      }
      return out;
    }
  }
  TORCH_CHECK(c10::isIntegralType(a.scalar_type(), /*includeBool=*/!is_shift) &&
                  c10::isIntegralType(b.scalar_type(), /*includeBool=*/!is_shift) &&
                  c10::isIntegralType(out.scalar_type(), /*includeBool=*/!is_shift),
              tag, ": integral tensors required");
  if (out.scalar_type() == at::kLong) {
    return launch_i64_binary_out(a, b, out, op, tag);
  }
  const auto i32_op = map_i64_bitwise_to_i32(op);
  if (out.scalar_type() == at::kInt) {
    return launch_i32_binary_out(a, b, out, i32_op, tag);
  }
  const auto out_sizes = at::infer_size(a.sizes(), b.sizes());
  if (out.sizes() != out_sizes) out.resize_(out_sizes);
  at::Tensor tmp = at::empty(out_sizes, out.options().dtype(at::kInt));
  launch_i32_binary_out(a, b, tmp, i32_op, tag);
  at::Tensor narrowed = gaudi_cast_same_device(tmp, out.scalar_type());
  gaudi_copy_from(narrowed, out, false);
  return out;
}

at::Tensor& launch_bitwise_scalar_out(const at::Tensor& self, const at::Scalar& other,
                                      at::Tensor& out, uint32_t op,
                                      const char* tag, bool scalar_on_lhs = false) {
  const bool is_shift = (op == GRT_I64_SHL ||
                         op == GRT_I64_ASHR);
  if (!is_shift && self.scalar_type() == at::kBool && out.scalar_type() == at::kBool) {
    if (out.sizes() != self.sizes()) out.resize_(self.sizes());
    if (op == GRT_I64_BITWISE_XOR) {
      return gaudi_ne_scalar_out(self, other, out);
    }
    const bool bv = other.toBool();
    if (op == GRT_I64_BITWISE_AND) {
      if (bv) {
        gaudi_copy_from(self, out, false);
        return out;
      }
      return gaudi_fill_scalar_(out, at::Scalar(false));
    }
    if (bv) {
      return gaudi_fill_scalar_(out, at::Scalar(true));
    }
    gaudi_copy_from(self, out, false);
    return out;
  }
  TORCH_CHECK(c10::isIntegralType(self.scalar_type(), /*includeBool=*/!is_shift) &&
                  c10::isIntegralType(out.scalar_type(), /*includeBool=*/!is_shift),
              tag, ": integral tensors required");
  if (out.scalar_type() == at::kLong) {
    return launch_i64_binary_scalar_out(self, other.toLong(), out, op, tag, scalar_on_lhs);
  }
  const auto i32_op = map_i64_bitwise_to_i32(op);
  if (out.scalar_type() == at::kInt) {
    return launch_i32_binary_scalar_out(
        self, static_cast<int32_t>(other.toLong()), out, i32_op, tag, scalar_on_lhs);
  }
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  at::Tensor tmp = at::empty(self.sizes(), out.options().dtype(at::kInt));
  launch_i32_binary_scalar_out(
      self, static_cast<int32_t>(other.toLong()), tmp, i32_op, tag, scalar_on_lhs);
  at::Tensor narrowed = gaudi_cast_same_device(tmp, out.scalar_type());
  gaudi_copy_from(narrowed, out, false);
  return out;
}

at::Tensor& gaudi_bitwise_and_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_bitwise_binary_out(a, b, out, GRT_I64_BITWISE_AND, "gaudi::bitwise_and");
}
at::Tensor gaudi_bitwise_and(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_bitwise_and_out(a, b, out);
}
at::Tensor& gaudi_bitwise_and_inplace(at::Tensor& self, const at::Tensor& other) {
  return gaudi_bitwise_and_out(self, other, self);
}
at::Tensor& gaudi_bitwise_and_scalar_out(const at::Tensor& self, const at::Scalar& other, at::Tensor& out) {
  return launch_bitwise_scalar_out(self, other, out, GRT_I64_BITWISE_AND, "gaudi::bitwise_and");
}
at::Tensor gaudi_bitwise_and_scalar(const at::Tensor& self, const at::Scalar& other) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::result_type(self, other)));
  return gaudi_bitwise_and_scalar_out(self, other, out);
}
at::Tensor& gaudi_bitwise_and_scalar_tensor_out(const at::Scalar& self, const at::Tensor& other, at::Tensor& out) {
  return launch_bitwise_scalar_out(other, self, out, GRT_I64_BITWISE_AND, "gaudi::bitwise_and", /*scalar_on_lhs=*/true);
}
at::Tensor gaudi_bitwise_and_scalar_tensor(const at::Scalar& self, const at::Tensor& other) {
  at::Tensor out = at::empty(other.sizes(), other.options().dtype(at::result_type(self, other)));
  return gaudi_bitwise_and_scalar_tensor_out(self, other, out);
}

at::Tensor& gaudi_bitwise_or_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_bitwise_binary_out(a, b, out, GRT_I64_BITWISE_OR, "gaudi::bitwise_or");
}
at::Tensor gaudi_bitwise_or(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_bitwise_or_out(a, b, out);
}
at::Tensor& gaudi_bitwise_or_inplace(at::Tensor& self, const at::Tensor& other) {
  return gaudi_bitwise_or_out(self, other, self);
}
at::Tensor& gaudi_bitwise_or_scalar_out(const at::Tensor& self, const at::Scalar& other, at::Tensor& out) {
  return launch_bitwise_scalar_out(self, other, out, GRT_I64_BITWISE_OR, "gaudi::bitwise_or");
}
at::Tensor gaudi_bitwise_or_scalar(const at::Tensor& self, const at::Scalar& other) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::result_type(self, other)));
  return gaudi_bitwise_or_scalar_out(self, other, out);
}
at::Tensor& gaudi_bitwise_or_scalar_tensor_out(const at::Scalar& self, const at::Tensor& other, at::Tensor& out) {
  return launch_bitwise_scalar_out(other, self, out, GRT_I64_BITWISE_OR, "gaudi::bitwise_or", /*scalar_on_lhs=*/true);
}
at::Tensor gaudi_bitwise_or_scalar_tensor(const at::Scalar& self, const at::Tensor& other) {
  at::Tensor out = at::empty(other.sizes(), other.options().dtype(at::result_type(self, other)));
  return gaudi_bitwise_or_scalar_tensor_out(self, other, out);
}

at::Tensor& gaudi_bitwise_xor_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_bitwise_binary_out(a, b, out, GRT_I64_BITWISE_XOR, "gaudi::bitwise_xor");
}
at::Tensor gaudi_bitwise_xor(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_bitwise_xor_out(a, b, out);
}
at::Tensor& gaudi_bitwise_xor_inplace(at::Tensor& self, const at::Tensor& other) {
  return gaudi_bitwise_xor_out(self, other, self);
}
at::Tensor& gaudi_bitwise_xor_scalar_out(const at::Tensor& self, const at::Scalar& other, at::Tensor& out) {
  return launch_bitwise_scalar_out(self, other, out, GRT_I64_BITWISE_XOR, "gaudi::bitwise_xor");
}
at::Tensor gaudi_bitwise_xor_scalar(const at::Tensor& self, const at::Scalar& other) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::result_type(self, other)));
  return gaudi_bitwise_xor_scalar_out(self, other, out);
}

at::Tensor& gaudi_bitwise_lshift_tensor_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_bitwise_binary_out(a, b, out, GRT_I64_SHL, "gaudi::bitwise_left_shift");
}
at::Tensor gaudi_bitwise_lshift_tensor(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_bitwise_lshift_tensor_out(a, b, out);
}
at::Tensor& gaudi_bitwise_lshift_scalar_out(const at::Tensor& self, const at::Scalar& other, at::Tensor& out) {
  return launch_bitwise_scalar_out(self, other, out, GRT_I64_SHL, "gaudi::bitwise_left_shift");
}
at::Tensor gaudi_bitwise_lshift_scalar(const at::Tensor& self, const at::Scalar& other) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::result_type(self, other)));
  return gaudi_bitwise_lshift_scalar_out(self, other, out);
}
at::Tensor& gaudi_bitwise_lshift_scalar_tensor_out(const at::Scalar& self, const at::Tensor& other, at::Tensor& out) {
  return launch_bitwise_scalar_out(other, self, out, GRT_I64_SHL, "gaudi::bitwise_left_shift", /*scalar_on_lhs=*/true);
}
at::Tensor gaudi_bitwise_lshift_scalar_tensor(const at::Scalar& self, const at::Tensor& other) {
  at::Tensor out = at::empty(other.sizes(), other.options().dtype(at::result_type(self, other)));
  return gaudi_bitwise_lshift_scalar_tensor_out(self, other, out);
}

at::Tensor& gaudi_bitwise_rshift_tensor_out(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  return launch_bitwise_binary_out(a, b, out, GRT_I64_ASHR, "gaudi::bitwise_right_shift");
}
at::Tensor gaudi_bitwise_rshift_tensor(const at::Tensor& a, const at::Tensor& b) {
  at::Tensor out = alloc_binary_out(a, b);
  return gaudi_bitwise_rshift_tensor_out(a, b, out);
}
at::Tensor& gaudi_bitwise_rshift_scalar_out(const at::Tensor& self, const at::Scalar& other, at::Tensor& out) {
  return launch_bitwise_scalar_out(self, other, out, GRT_I64_ASHR, "gaudi::bitwise_right_shift");
}
at::Tensor gaudi_bitwise_rshift_scalar(const at::Tensor& self, const at::Scalar& other) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(at::result_type(self, other)));
  return gaudi_bitwise_rshift_scalar_out(self, other, out);
}
at::Tensor& gaudi_bitwise_rshift_scalar_tensor_out(const at::Scalar& self, const at::Tensor& other, at::Tensor& out) {
  return launch_bitwise_scalar_out(other, self, out, GRT_I64_ASHR, "gaudi::bitwise_right_shift", /*scalar_on_lhs=*/true);
}
at::Tensor gaudi_bitwise_rshift_scalar_tensor(const at::Scalar& self, const at::Tensor& other) {
  at::Tensor out = at::empty(other.sizes(), other.options().dtype(at::result_type(self, other)));
  return gaudi_bitwise_rshift_scalar_tensor_out(self, other, out);
}

at::Tensor& gaudi_pow_scalar_out(const at::Tensor& self, const at::Scalar& exponent, at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::pow");
  require_gaudi_device(out, "gaudi::pow out", dev);
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous(), "gaudi::pow: contiguous output tensor required");
  if (self.numel() == 0) return out;
  const double p = exponent.toDouble();
  if (p == 0.0) {
    return gaudi_fill_scalar_(out, at::Scalar(1));
  }
  if (p == 1.0) {
    gaudi_copy_from(self, out, false);
    return out;
  }
  if (p == 2.0) {
    return gaudi_mul_out(self, self, out);
  }
  if (p == 0.5) {
    return gaudi_sqrt_out(self, out);
  }
  if (p == -0.5) {
    return gaudi_rsqrt_out(self, out);
  }
  if (p == -1.0) {
    return gaudi_reciprocal_out(self, out);
  }
  require_float_codegen_dtype(self.scalar_type(), "gaudi::pow");
  require_float_codegen_dtype(out.scalar_type(), "gaudi::pow");
  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto in_dt = to_grt_dtype(src.scalar_type(), "gaudi::pow");
  const auto out_dt = to_grt_dtype(out.scalar_type(), "gaudi::pow");
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const std::string key = "aten_pow_s_" + aten_dt_tag(in_dt) + "_" + aten_dt_tag(out_dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto x = b.input(in_dt);
    auto e = b.scalar_f32();
    b.output(b.exp(b.mul(e, b.log(x))), out_dt);
    return b.build();
  });
  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        {xa}, {oa}, rows, cols,
        {(static_cast<float>(p))});
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_pow_scalar(const at::Tensor& self, const at::Scalar& exponent) {
  at::ScalarType st = at::result_type(self, exponent);
  if (c10::isIntegralType(st, false) && exponent.toDouble() < 0.0) st = at::kFloat;
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(st));
  return gaudi_pow_scalar_out(self, exponent, out);
}

at::Tensor& gaudi_pow_scalar_base_out(const at::Scalar& base, const at::Tensor& exponent, at::Tensor& out) {
  const int dev = require_gaudi_device(exponent, "gaudi::pow.Scalar");
  require_gaudi_device(out, "gaudi::pow.Scalar out", dev);
  if (out.sizes() != exponent.sizes()) out.resize_(exponent.sizes());
  TORCH_CHECK(out.is_contiguous(), "gaudi::pow.Scalar: contiguous output tensor required");
  if (exponent.numel() == 0) return out;
  const double b_val = base.toDouble();
  if (b_val == 1.0) {
    return gaudi_fill_scalar_(out, at::Scalar(1));
  }
  TORCH_CHECK(b_val > 0.0, "gaudi::pow.Scalar: base must be positive (got ", b_val, ")");
  require_float_codegen_dtype(exponent.scalar_type(), "gaudi::pow.Scalar");
  require_float_codegen_dtype(out.scalar_type(), "gaudi::pow.Scalar");
  at::Tensor src = exponent.is_contiguous() ? exponent : exponent.contiguous();
  const auto in_dt = to_grt_dtype(src.scalar_type(), "gaudi::pow.Scalar");
  const auto out_dt = to_grt_dtype(out.scalar_type(), "gaudi::pow.Scalar");
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const std::string key = "aten_pow_sb_" + aten_dt_tag(in_dt) + "_" + aten_dt_tag(out_dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto x = b.input(in_dt);
    auto log_b = b.scalar_f32();
    b.output(b.exp(b.mul(log_b, x)), out_dt);
    return b.build();
  });
  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        {xa}, {oa}, rows, cols,
        {(static_cast<float>(std::log(b_val)))});
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_pow_scalar_base(const at::Scalar& base, const at::Tensor& exponent) {
  at::ScalarType st = at::result_type(base, exponent);
  if (c10::isIntegralType(st, false)) st = at::kFloat;
  at::Tensor out = at::empty(exponent.sizes(), exponent.options().dtype(st));
  return gaudi_pow_scalar_base_out(base, exponent, out);
}

at::Tensor& gaudi_polar_out(const at::Tensor& abs, const at::Tensor& angle, at::Tensor& out) {
  const int dev = require_gaudi_device(abs, "gaudi::polar abs");
  require_gaudi_device(angle, "gaudi::polar angle", dev);
  require_gaudi_device(out, "gaudi::polar out", dev);
  TORCH_CHECK(abs.scalar_type() == at::kFloat && angle.scalar_type() == at::kFloat,
              "gaudi::polar: requires float32 abs and angle (got ",
              abs.scalar_type(), ", ", angle.scalar_type(), ")");
  TORCH_CHECK(out.scalar_type() == at::kComplexFloat,
              "gaudi::polar: requires complex64 out (got ", out.scalar_type(), ")");
  auto bcast = at::broadcast_tensors({abs, angle});
  const at::Tensor a_c = bcast[0].is_contiguous() ? bcast[0] : bcast[0].contiguous();
  const at::Tensor th_c = bcast[1].is_contiguous() ? bcast[1] : bcast[1].contiguous();
  if (out.sizes() != a_c.sizes()) out.resize_(a_c.sizes());
  if (out.numel() == 0) return out;
  if (!out.is_contiguous()) {
    at::Tensor tmp = at::empty(out.sizes(), out.options());
    gaudi_polar_out(a_c, th_c, tmp);
    gaudi_copy_from(tmp, out, false);
    return out;
  }
  const int64_t numel = out.numel();
  TORCH_CHECK(numel <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
              "gaudi::polar: numel exceeds 32-bit EDMA row count");

  at::Tensor re = at::empty(out.sizes(), a_c.options());
  at::Tensor im = at::empty(out.sizes(), a_c.options());
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(a_c, rows, cols);
  const std::string key = "aten_polar_f32";
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto r = b.input(GRT_DTYPE_FP32);
    auto th = b.input(GRT_DTYPE_FP32);
    b.output(b.mul(r, b.cos(th)), GRT_DTYPE_FP32);
    b.output(b.mul(r, b.sin(th)), GRT_DTYPE_FP32);
    return b.build();
  });

  ScopedContext ctx(dev);
  const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
  const grt_addr_t tha = resolve_tensor_addr(dev, th_c);
  const grt_addr_t rea = resolve_tensor_addr(dev, re);
  const grt_addr_t ima = resolve_tensor_addr(dev, im);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{aa, tensor_nbytes(a_c)}, {tha, tensor_nbytes(th_c)}}, {{rea, tensor_nbytes(re)}, {ima, tensor_nbytes(im)}});
    launch_codegen_c(ctx, spec,
        {aa, tha},
        {rea, ima},
        rows, cols);
    prep_op.commit();
  }

  // Interleave (re, im) FP32 into contiguous Complex64 via two 5xEDMA 2D strided writes.
  grt_edma_copy_2d_params_t ep_re{};
  ep_re.dst = oa;
  ep_re.src = rea;
  ep_re.row_bytes = 4u;
  ep_re.rows = static_cast<uint32_t>(numel);
  ep_re.dst_stride = 8u;
  ep_re.src_stride = 4u;
  grt_edma_copy_2d_params_t ep_im = ep_re;
  ep_im.dst = grt_addr_offset(oa, 4ll);
  ep_im.src = ima;
  {
    PreparedOpScope prep_op(ctx, {{rea, tensor_nbytes(re)}, {ima, tensor_nbytes(im)}},
                            {{oa, tensor_nbytes(out)}});
    check_grt(grt_stream_edma_copy_2d(ctx, &ep_re), "grt_stream_edma_copy_2d");
    check_grt(grt_stream_edma_copy_2d(ctx, &ep_im), "grt_stream_edma_copy_2d");
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_polar(const at::Tensor& abs, const at::Tensor& angle) {
  const auto sz = at::infer_size(abs.sizes(), angle.sizes());
  at::Tensor out = at::empty(sz, abs.options().dtype(at::kComplexFloat));
  return gaudi_polar_out(abs, angle, out);
}

// -----------------------------------------------------------------------------
// All 6 Comparisons (eq, ne, lt, le, gt, ge -> Tensor & Scalar, outputting Bool)
// -----------------------------------------------------------------------------

enum class CmpKind { Eq, Ne, Lt, Le, Gt, Ge };

CgVal emit_cmp_node(PointwiseBuilderC& b,
                                CmpKind kind,
                                CgVal lhs,
                                CgVal rhs) {
  switch (kind) {
    case CmpKind::Eq: return b.cmp_eq(lhs, rhs);
    case CmpKind::Ne: return b.cmp_ne(lhs, rhs);
    case CmpKind::Lt: return b.cmp_lt(lhs, rhs);
    case CmpKind::Le: return b.cmp_le(lhs, rhs);
    case CmpKind::Gt: return b.cmp_gt(lhs, rhs);
    case CmpKind::Ge: return b.cmp_ge(lhs, rhs);
  }
  return b.cmp_eq(lhs, rhs);
}

uint32_t to_int_cmp_op(CmpKind kind) {
  switch (kind) {
    case CmpKind::Eq: return GRT_ICMP_EQ;
    case CmpKind::Ne: return GRT_ICMP_NE;
    case CmpKind::Lt: return GRT_ICMP_LT;
    case CmpKind::Le: return GRT_ICMP_LE;
    case CmpKind::Gt: return GRT_ICMP_GT;
    case CmpKind::Ge: return GRT_ICMP_GE;
  }
  return GRT_ICMP_EQ;
}

at::Tensor& launch_gaudi_cmp_scalar_out(const at::Tensor& self, const at::Scalar& other,
                                        at::Tensor& out, CmpKind kind, const char* tag) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(out, tag, dev);
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBool,
              tag, ": contiguous bool output tensor required");
  if (self.numel() == 0) return out;

  // Exact full 64-bit / 32-bit integer comparison (zero FP32 rounding, 0-LUT).
  if (other.isIntegral(/*includeBool=*/true) &&
      (self.scalar_type() == at::kLong || self.scalar_type() == at::kInt)) {
    TORCH_CHECK(self.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                tag, ": numel exceeds INT32_MAX");
    const int64_t sv = other.toLong();
    const uint32_t n = static_cast<uint32_t>(self.numel());
    const auto iop = to_int_cmp_op(kind);
    const bool fits_i32 = (sv >= std::numeric_limits<int32_t>::min() &&
                           sv <= std::numeric_limits<int32_t>::max());
    if (self.scalar_type() == at::kInt && fits_i32) {
      at::Tensor a_c = self.is_contiguous() ? self : self.contiguous();
      ScopedContext ctx(dev);
      const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
      const grt_addr_t oa = resolve_tensor_addr(dev, out);
      {
        PreparedOpScope prep_op(ctx, {{aa, tensor_nbytes(a_c)}}, {{oa, tensor_nbytes(out)}});
        check_grt(grt_op_i32_cmp(
                      ctx, aa, kNullGrtAddr, oa, n, iop, /*b_is_scalar=*/1u,
                      static_cast<int32_t>(sv)),
                  "grt_op_i32_cmp");
        prep_op.commit();
      }
      return out;
    }
    at::Tensor a_l = (self.scalar_type() == at::kLong)
        ? self : gaudi_cast_same_device(self, at::kLong);
    at::Tensor a_c = a_l.is_contiguous() ? a_l : a_l.contiguous();
    ScopedContext ctx(dev);
    const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    {
      PreparedOpScope prep_op(ctx, {{aa, tensor_nbytes(a_c)}}, {{oa, tensor_nbytes(out)}});
      check_grt(grt_op_i64_cmp(
                    ctx, aa, kNullGrtAddr, oa, n, iop, /*b_is_scalar=*/1u, sv),
                "grt_op_i64_cmp");
      prep_op.commit();
    }
    return out;
  }

  at::Tensor src = (self.scalar_type() == at::kLong)
                       ? cast_i64_to_i32_device(self)
                       : (self.is_contiguous() ? self : self.contiguous());
  require_codegen_dtype(src.scalar_type(), tag);
  const auto in_dt = to_grt_dtype(src.scalar_type(), tag);
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const std::string key = std::string("aten_cmps_") + tag + "_" + aten_dt_tag(in_dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto x = b.input(in_dt);
    auto s = b.scalar_f32();
    b.output(emit_cmp_node(b, kind, x, s), GRT_DTYPE_UINT8);
    return b.build();
  });
  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        {xa}, {oa}, rows, cols,
        {(other.toFloat())});
    prep_op.commit();
  }
  return out;
}

at::Tensor& launch_gaudi_cmp_tensor_out(const at::Tensor& self, const at::Tensor& other,
                                        at::Tensor& out, CmpKind kind, const char* tag) {
  const bool a_cpu_s = (self.dim() == 0 && self.device().is_cpu());
  const bool b_cpu_s = (other.dim() == 0 && other.device().is_cpu());
  if (b_cpu_s && !a_cpu_s) {
    return launch_gaudi_cmp_scalar_out(self, other.item(), out, kind, tag);
  }
  if (a_cpu_s && !b_cpu_s) {
    CmpKind flipped = kind;
    if (kind == CmpKind::Lt) flipped = CmpKind::Gt;
    else if (kind == CmpKind::Le) flipped = CmpKind::Ge;
    else if (kind == CmpKind::Gt) flipped = CmpKind::Lt;
    else if (kind == CmpKind::Ge) flipped = CmpKind::Le;
    return launch_gaudi_cmp_scalar_out(other, self.item(), out, flipped, tag);
  }

  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(other, tag, dev);
  require_gaudi_device(out, tag, dev);
  const auto out_sizes = at::infer_size(self.sizes(), other.sizes());
  if (out.sizes() != out_sizes) out.resize_(out_sizes);
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBool,
              tag, ": contiguous bool output tensor required");
  if (out.numel() == 0) return out;

  // Exact full 64-bit / 32-bit integer tensor comparison (zero FP32 rounding, 0-LUT).
  if (c10::isIntegralType(self.scalar_type(), /*includeBool=*/true) &&
      c10::isIntegralType(other.scalar_type(), /*includeBool=*/true) &&
      (self.scalar_type() == at::kLong || other.scalar_type() == at::kLong ||
       self.scalar_type() == at::kInt  || other.scalar_type() == at::kInt)) {
    TORCH_CHECK(out.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                tag, ": numel exceeds INT32_MAX");
    const uint32_t n = static_cast<uint32_t>(out.numel());
    const auto iop = to_int_cmp_op(kind);
    const bool use_i64 = (self.scalar_type() == at::kLong || other.scalar_type() == at::kLong);
    const at::ScalarType tgt_st = use_i64 ? at::kLong : at::kInt;
    at::Tensor a_t = (self.scalar_type() == tgt_st) ? self : gaudi_cast_same_device(self, tgt_st);
    at::Tensor b_t = (other.scalar_type() == tgt_st) ? other : gaudi_cast_same_device(other, tgt_st);
    at::Tensor a_c = (a_t.sizes() == out.sizes() && a_t.is_contiguous())
        ? a_t : a_t.expand(out.sizes()).contiguous();
    at::Tensor b_c = (b_t.sizes() == out.sizes() && b_t.is_contiguous())
        ? b_t : b_t.expand(out.sizes()).contiguous();
    ScopedContext ctx(dev);
    const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
    const grt_addr_t ba = resolve_tensor_addr(dev, b_c);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    {
      PreparedOpScope prep_op(ctx, {{aa, tensor_nbytes(a_c)}, {ba, tensor_nbytes(b_c)}},
                              {{oa, tensor_nbytes(out)}});
      if (use_i64) {
        check_grt(grt_op_i64_cmp(ctx, aa, ba, oa, n, iop, /*b_is_scalar=*/0u, 0),
                  "grt_op_i64_cmp");
      } else {
        check_grt(grt_op_i32_cmp(ctx, aa, ba, oa, n, iop, /*b_is_scalar=*/0u, 0),
                  "grt_op_i32_cmp");
      }
      prep_op.commit();
    }
    return out;
  }

  at::Tensor a_c = (self.scalar_type() == at::kLong)
                       ? cast_i64_to_i32_device(self)
                       : (self.is_contiguous() ? self : self.contiguous());
  at::Tensor b_c = (other.scalar_type() == at::kLong)
                       ? cast_i64_to_i32_device(other)
                       : (other.is_contiguous() ? other : other.contiguous());
  require_codegen_dtype(a_c.scalar_type(), tag);
  require_codegen_dtype(b_c.scalar_type(), tag);

  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(out, rows, cols);
  uint32_t lhs_bc = GRT_CG_FULL_2D;
  uint32_t rhs_bc = GRT_CG_FULL_2D;
  if (!try_classify_broadcast(out, a_c, rows, cols, lhs_bc)) {
    a_c = a_c.expand(out.sizes()).contiguous();
    lhs_bc = GRT_CG_FULL_2D;
  }
  if (!try_classify_broadcast(out, b_c, rows, cols, rhs_bc)) {
    b_c = b_c.expand(out.sizes()).contiguous();
    rhs_bc = GRT_CG_FULL_2D;
  }

  const auto a_dt = to_grt_dtype(a_c.scalar_type(), tag);
  const auto b_dt = to_grt_dtype(b_c.scalar_type(), tag);
  const std::string key = std::string("aten_cmpt_") + tag + "_" + aten_dt_tag(a_dt) + "_" +
                          aten_dt_tag(b_dt) + "_" + bcast_tag(lhs_bc) + bcast_tag(rhs_bc);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto lhs = b.input(a_dt, lhs_bc);
    auto rhs = b.input(b_dt, rhs_bc);
    b.output(emit_cmp_node(b, kind, lhs, rhs), GRT_DTYPE_UINT8);
    return b.build();
  });

  ScopedContext ctx(dev);
  const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
  const grt_addr_t ba = resolve_tensor_addr(dev, b_c);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{aa, tensor_nbytes(a_c)}, {ba, tensor_nbytes(b_c)}}, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        {aa, ba},
        {oa}, rows, cols);
    prep_op.commit();
  }
  return out;
}

#define DEFINE_GAUDI_CMP(NAME, KIND)                                                         \
  at::Tensor& gaudi_##NAME##_tensor_out(const at::Tensor& a, const at::Tensor& b,            \
                                        at::Tensor& out) {                                   \
    return launch_gaudi_cmp_tensor_out(a, b, out, CmpKind::KIND, #NAME);                     \
  }                                                                                          \
  at::Tensor gaudi_##NAME##_tensor(const at::Tensor& a, const at::Tensor& b) {               \
    const bool a_cpu = (a.dim() == 0 && a.device().is_cpu());                                \
    const auto sz = a_cpu ? b.sizes().vec() : at::infer_size(a.sizes(), b.sizes());          \
    const auto opts = (a_cpu ? b.options() : a.options()).dtype(at::kBool);                  \
    at::Tensor out = at::empty(sz, opts);                                                    \
    return gaudi_##NAME##_tensor_out(a, b, out);                                             \
  }                                                                                          \
  at::Tensor& gaudi_##NAME##_scalar_out(const at::Tensor& a, const at::Scalar& b,            \
                                        at::Tensor& out) {                                   \
    return launch_gaudi_cmp_scalar_out(a, b, out, CmpKind::KIND, #NAME);                     \
  }                                                                                          \
  at::Tensor gaudi_##NAME##_scalar(const at::Tensor& a, const at::Scalar& b) {               \
    at::Tensor out = at::empty(a.sizes(), a.options().dtype(at::kBool));                     \
    return gaudi_##NAME##_scalar_out(a, b, out);                                             \
  }

DEFINE_GAUDI_CMP(eq, Eq)
DEFINE_GAUDI_CMP(ne, Ne)
DEFINE_GAUDI_CMP(lt, Lt)
DEFINE_GAUDI_CMP(le, Le)
DEFINE_GAUDI_CMP(gt, Gt)
DEFINE_GAUDI_CMP(ge, Ge)
#undef DEFINE_GAUDI_CMP

// -----------------------------------------------------------------------------
// Ternary `where` & `masked_fill`
// -----------------------------------------------------------------------------

at::Tensor& gaudi_where_self_out(const at::Tensor& condition,
                                 const at::Tensor& self,
                                 const at::Tensor& other,
                                 at::Tensor& out) {
  const int dev = require_gaudi_device(condition, "gaudi::where condition");
  require_gaudi_device(out, "gaudi::where out", dev);
  TORCH_CHECK(condition.scalar_type() == at::kBool || condition.scalar_type() == at::kByte,
              "gaudi::where: condition must be bool or uint8");

  const bool x_cpu_s = (self.dim() == 0 && self.device().is_cpu());
  const bool y_cpu_s = (other.dim() == 0 && other.device().is_cpu());
  auto out_sizes = condition.sizes().vec();
  if (!x_cpu_s) {
    require_gaudi_device(self, "gaudi::where self", dev);
    out_sizes = at::infer_size(out_sizes, self.sizes());
  }
  if (!y_cpu_s) {
    require_gaudi_device(other, "gaudi::where other", dev);
    out_sizes = at::infer_size(out_sizes, other.sizes());
  }
  if (out.sizes() != out_sizes) out.resize_(out_sizes);
  TORCH_CHECK(out.is_contiguous(), "gaudi::where: contiguous output required");
  if (out.numel() == 0) return out;

  if (out.scalar_type() == at::kLong) {
    // Exact bit-preserving 64-bit where: `out = ((a ^ b) & (cond * -1)) ^ b`
    // using exact 64-bit i64_binary (zero FP32 rounding / zero 32-bit truncation!).
    auto to_i64_contig = [&](const at::Tensor& t, bool is_cpu_scalar) -> at::Tensor {
      if (is_cpu_scalar) {
        at::Tensor filled = at::empty(out.sizes(), out.options().dtype(at::kLong));
        gaudi_fill_scalar_(filled, t.item());
        return filled;
      }
      at::Tensor l = (t.scalar_type() == at::kLong) ? t : gaudi_cast_same_device(t, at::kLong);
      return (l.sizes() == out.sizes() && l.is_contiguous())
          ? l : l.expand(out.sizes()).contiguous();
    };
    at::Tensor cond_c = (condition.sizes() == out.sizes() && condition.is_contiguous())
        ? condition : condition.expand(out.sizes()).contiguous();
    at::Tensor cond_i64 = gaudi_cast_same_device(cond_c, at::kLong);
    at::Tensor mask = at::empty(out.sizes(), out.options().dtype(at::kLong));
    launch_i64_binary_scalar_out(cond_i64, -1, mask, GRT_I64_MUL, "gaudi::where");
    at::Tensor a_c = to_i64_contig(self, x_cpu_s);
    at::Tensor b_c = to_i64_contig(other, y_cpu_s);
    at::Tensor diff = at::empty(out.sizes(), out.options().dtype(at::kLong));
    launch_i64_binary_out(a_c, b_c, diff, GRT_I64_BITWISE_XOR, "gaudi::where");
    launch_i64_binary_out(diff, mask, diff, GRT_I64_BITWISE_AND, "gaudi::where");
    launch_i64_binary_out(diff, b_c, out, GRT_I64_BITWISE_XOR, "gaudi::where");
    return out;
  }

  if (out.scalar_type() == at::kInt) {
    // Exact bit-preserving 32-bit integer where via single 64-lane SIMD kernel (0-LUT).
    TORCH_CHECK(out.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "gaudi::where: numel exceeds INT32_MAX");
    at::Tensor cond_c = (condition.sizes() == out.sizes() && condition.is_contiguous())
        ? condition : condition.expand(out.sizes()).contiguous();
    at::Tensor a_c, b_c;
    int32_t a_scalar = 0, b_scalar = 0;
    if (x_cpu_s) {
      a_scalar = static_cast<int32_t>(self.item<int64_t>());
    } else {
      at::Tensor t = (self.scalar_type() == at::kInt) ? self : gaudi_cast_same_device(self, at::kInt);
      a_c = (t.sizes() == out.sizes() && t.is_contiguous()) ? t : t.expand(out.sizes()).contiguous();
    }
    if (y_cpu_s) {
      b_scalar = static_cast<int32_t>(other.item<int64_t>());
    } else {
      at::Tensor t = (other.scalar_type() == at::kInt) ? other : gaudi_cast_same_device(other, at::kInt);
      b_c = (t.sizes() == out.sizes() && t.is_contiguous()) ? t : t.expand(out.sizes()).contiguous();
    }
    const uint32_t n = static_cast<uint32_t>(out.numel());
    ScopedContext ctx(dev);
    const grt_addr_t ca = resolve_tensor_addr(dev, cond_c);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    std::vector<TensorSpan> reads = {{ca, tensor_nbytes(cond_c)}};
    grt_addr_t a_ref{};
    grt_addr_t b_ref{};
    if (!x_cpu_s) {
      const grt_addr_t aa = resolve_tensor_addr(dev, a_c);
      a_ref = aa;
      reads.push_back({aa, tensor_nbytes(a_c)});
    }
    if (!y_cpu_s) {
      const grt_addr_t ba = resolve_tensor_addr(dev, b_c);
      b_ref = ba;
      reads.push_back({ba, tensor_nbytes(b_c)});
    }
    {
      PreparedOpScope prep_op(ctx, reads, {{oa, tensor_nbytes(out)}});
      check_grt(grt_op_i32_where(
                    ctx, ca, a_ref, b_ref, oa, n,
                    x_cpu_s ? 1u : 0u, a_scalar, y_cpu_s ? 1u : 0u, b_scalar),
                "grt_op_i32_where");
      prep_op.commit();
    }
    return out;
  }

  if ((!x_cpu_s && self.scalar_type() == at::kLong) ||
      (!y_cpu_s && other.scalar_type() == at::kLong)) {
    at::Tensor xw = (!x_cpu_s && self.scalar_type() == at::kLong) ? cast_i64_to_i32_device(self) : self;
    at::Tensor yw = (!y_cpu_s && other.scalar_type() == at::kLong) ? cast_i64_to_i32_device(other) : other;
    gaudi_where_self_out(condition, xw, yw, out);
    return out;
  }

  require_codegen_dtype(out.scalar_type(), "gaudi::where out");
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(out, rows, cols);

  at::Tensor c_c = condition.is_contiguous() ? condition : condition.contiguous();
  uint32_t c_bc = GRT_CG_FULL_2D;
  if (!try_classify_broadcast(out, c_c, rows, cols, c_bc)) {
    c_c = c_c.expand(out.sizes()).contiguous();
    c_bc = GRT_CG_FULL_2D;
  }

  at::Tensor x_c, y_c;
  uint32_t x_bc = GRT_CG_FULL_2D;
  uint32_t y_bc = GRT_CG_FULL_2D;
  if (!x_cpu_s) {
    require_codegen_dtype(self.scalar_type(), "gaudi::where self");
    x_c = self.is_contiguous() ? self : self.contiguous();
    if (!try_classify_broadcast(out, x_c, rows, cols, x_bc)) {
      x_c = x_c.expand(out.sizes()).contiguous();
      x_bc = GRT_CG_FULL_2D;
    }
  }
  if (!y_cpu_s) {
    require_codegen_dtype(other.scalar_type(), "gaudi::where other");
    y_c = other.is_contiguous() ? other : other.contiguous();
    if (!try_classify_broadcast(out, y_c, rows, cols, y_bc)) {
      y_c = y_c.expand(out.sizes()).contiguous();
      y_bc = GRT_CG_FULL_2D;
    }
  }

  const auto o_dt = to_grt_dtype(out.scalar_type(), "gaudi::where out");
  const std::string key =
      std::string("aten_where_") + bcast_tag(c_bc) + "_" +
      (x_cpu_s ? std::string("s") : (aten_dt_tag(to_grt_dtype(x_c.scalar_type(), "where")) + bcast_tag(x_bc))) + "_" +
      (y_cpu_s ? std::string("s") : (aten_dt_tag(to_grt_dtype(y_c.scalar_type(), "where")) + bcast_tag(y_bc))) + "_" +
      aten_dt_tag(o_dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    PointwiseBuilderC b(key);
    auto cv = b.input(GRT_DTYPE_UINT8, c_bc);
    auto xv = x_cpu_s ? b.scalar_f32() : b.input(to_grt_dtype(x_c.scalar_type(), "where"), x_bc);
    auto yv = y_cpu_s ? b.scalar_f32() : b.input(to_grt_dtype(y_c.scalar_type(), "where"), y_bc);
    b.output(b.where(cv, xv, yv), o_dt);
    return b.build();
  });

  ScopedContext ctx(dev);
  const grt_addr_t ca = resolve_tensor_addr(dev, c_c);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<grt_addr_t> ins = {ca};
  std::vector<TensorSpan> reads = {{ca, tensor_nbytes(c_c)}};
  std::vector<float> srfs;
  if (x_cpu_s) {
    srfs.push_back((self.item<float>()));
  } else {
    const grt_addr_t xa = resolve_tensor_addr(dev, x_c);
    ins.push_back(xa);
    reads.push_back({xa, tensor_nbytes(x_c)});
  }
  if (y_cpu_s) {
    srfs.push_back((other.item<float>()));
  } else {
    const grt_addr_t ya = resolve_tensor_addr(dev, y_c);
    ins.push_back(ya);
    reads.push_back({ya, tensor_nbytes(y_c)});
  }
  {
    PreparedOpScope prep_op(ctx, reads, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        ins, {oa}, rows, cols, srfs);
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_where_self(const at::Tensor& condition,
                            const at::Tensor& self,
                            const at::Tensor& other) {
  auto sz = condition.sizes().vec();
  if (!(self.dim() == 0 && self.device().is_cpu())) sz = at::infer_size(sz, self.sizes());
  if (!(other.dim() == 0 && other.device().is_cpu())) sz = at::infer_size(sz, other.sizes());
  const at::ScalarType st = at::result_type(self, other);
  at::Tensor out = at::empty(sz, condition.options().dtype(st));
  return gaudi_where_self_out(condition, self, other, out);
}

at::Tensor& gaudi_masked_fill_scalar_inplace(at::Tensor& self, const at::Tensor& mask,
                                             const at::Scalar& value) {
  at::Tensor val_cpu = at::scalar_tensor(value, self.options().device(at::kCPU));
  if (self.is_contiguous()) {
    return gaudi_where_self_out(mask, val_cpu, self, self);
  }
  at::Tensor tmp = gaudi_where_self(mask, val_cpu, self);
  gaudi_copy_from(tmp, self, false);
  return self;
}

at::Tensor gaudi_masked_fill_scalar(const at::Tensor& self, const at::Tensor& mask,
                                    const at::Scalar& value) {
  at::Tensor val_cpu = at::scalar_tensor(value, self.options().device(at::kCPU));
  return gaudi_where_self(mask, val_cpu, self);
}

at::Tensor& gaudi_masked_fill_tensor_inplace(at::Tensor& self, const at::Tensor& mask,
                                             const at::Tensor& value) {
  TORCH_CHECK(value.dim() == 0, "gaudi::masked_fill_: value must be a 0-dim scalar tensor");
  if (value.device().type() == kGaudiDeviceType) {
    at::Tensor res = gaudi_where_self(mask, value, self);
    gaudi_copy_from(res, self, false);
    return self;
  }
  return gaudi_masked_fill_scalar_inplace(self, mask, value.item());
}

at::Tensor gaudi_masked_fill_tensor(const at::Tensor& self, const at::Tensor& mask,
                                    const at::Tensor& value) {
  TORCH_CHECK(value.dim() == 0, "gaudi::masked_fill: value must be a 0-dim scalar tensor");
  if (value.device().type() == kGaudiDeviceType) {
    return gaudi_where_self(mask, value, self);
  }
  return gaudi_masked_fill_scalar(self, mask, value.item());
}

// -----------------------------------------------------------------------------
// Tier 2 Reductions, Softmax, LogSoftmax, Argmax, Max/Min dim, Equal
// -----------------------------------------------------------------------------

at::Tensor& gaudi_softmax_out(const at::Tensor& self, int64_t dim, bool half_to_float, at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::_softmax");
  require_gaudi_device(out, "gaudi::_softmax out", dev);
  const int64_t d = (dim < 0) ? (dim + self.dim()) : dim;
  TORCH_CHECK(self.dim() >= 1 && d >= 0 && d < self.dim(),
              "gaudi::_softmax: dim out of range");
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous(), "gaudi::_softmax: contiguous output tensor required");
  if (self.numel() == 0) return out;
  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  if (d != self.dim() - 1) {
    at::Tensor x_f32 = (src.scalar_type() == at::kFloat)
        ? src
        : gaudi_cast_same_device(src, at::kFloat);
    at::Tensor m = x_f32.amax(d, /*keepdim=*/true);
    at::Tensor e = (x_f32 - m).exp();
    at::Tensor p = e / e.sum(d, /*keepdim=*/true);
    at::Tensor res = (out.scalar_type() == at::kFloat)
        ? p
        : gaudi_cast_same_device(p, out.scalar_type());
    gaudi_copy_from(res, out, false);
    return out;
  }
  const auto in_dt = to_grt_dtype(src.scalar_type(), "gaudi::_softmax");
  const auto out_dt = half_to_float ? static_cast<uint32_t>(GRT_DTYPE_FP32)
                                    : to_grt_dtype(out.scalar_type(), "gaudi::_softmax");
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_row_softmax(ctx, sa, oa, rows, cols, in_dt, out_dt),
              "grt_op_row_softmax");
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_softmax(const at::Tensor& self, int64_t dim, bool half_to_float) {
  auto opts = half_to_float ? self.options().dtype(at::kFloat) : self.options();
  at::Tensor out = at::empty(self.sizes(), opts);
  return gaudi_softmax_out(self, dim, half_to_float, out);
}

at::Tensor& gaudi_log_softmax_out(const at::Tensor& self, int64_t dim, bool half_to_float, at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::_log_softmax");
  require_gaudi_device(out, "gaudi::_log_softmax out", dev);
  const int64_t d = (dim < 0) ? (dim + self.dim()) : dim;
  TORCH_CHECK(self.dim() >= 1 && d >= 0 && d < self.dim(),
              "gaudi::_log_softmax: dim out of range");
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous(), "gaudi::_log_softmax: contiguous output tensor required");
  if (self.numel() == 0) return out;
  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  if (d != self.dim() - 1) {
    at::Tensor x_f32 = (src.scalar_type() == at::kFloat)
        ? src
        : gaudi_cast_same_device(src, at::kFloat);
    at::Tensor m = x_f32.amax(d, /*keepdim=*/true);
    at::Tensor shifted = x_f32 - m;
    at::Tensor lp = shifted - shifted.exp().sum(d, /*keepdim=*/true).log();
    at::Tensor res = (out.scalar_type() == at::kFloat)
        ? lp
        : gaudi_cast_same_device(lp, out.scalar_type());
    gaudi_copy_from(res, out, false);
    return out;
  }
  require_float_codegen_dtype(src.scalar_type(), "gaudi::_log_softmax");
  const auto in_dt = to_grt_dtype(src.scalar_type(), "gaudi::_log_softmax");
  const auto out_dt = half_to_float ? static_cast<uint32_t>(GRT_DTYPE_FP32)
                                    : to_grt_dtype(out.scalar_type(), "gaudi::_log_softmax");
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  const std::string key = "aten_log_softmax_" + aten_dt_tag(in_dt) + "_" + aten_dt_tag(out_dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    RowReduceBuilderC b(key);
    auto x = b.input(in_dt);
    auto m = b.reduce_max(x);
    auto shifted = b.sub(x, m);
    auto s = b.reduce_sum(b.exp(shifted));
    b.output_2d(b.sub(shifted, b.log(s)), out_dt);
    return b.build();
  });
  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        {sa}, {oa}, rows, cols);
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_log_softmax(const at::Tensor& self, int64_t dim, bool half_to_float) {
  auto opts = half_to_float ? self.options().dtype(at::kFloat) : self.options();
  at::Tensor out = at::empty(self.sizes(), opts);
  return gaudi_log_softmax_out(self, dim, half_to_float, out);
}

enum class ReduceKind { Sum, Mean, Max, Min, Any, All };

at::Tensor& launch_gaudi_row_reduce_out(const at::Tensor& self,
                                        at::OptionalIntArrayRef dim_opt,
                                        bool keepdim,
                                        ReduceKind kind,
                                        at::Tensor& out,
                                        const char* tag) {
  const int dev = require_gaudi_device(self, tag);
  require_gaudi_device(out, tag, dev);

  const bool reduce_all = (!dim_opt.has_value() || dim_opt->empty());
  std::vector<int64_t> out_sizes;
  uint32_t rows = 0u, cols = 0u;
  int64_t red_dim = -1;
  if (reduce_all) {
    if (keepdim) out_sizes.assign(static_cast<size_t>(self.dim()), 1);
    TORCH_CHECK(self.numel() <= std::numeric_limits<uint32_t>::max(),
                tag, ": full-tensor reduction numel exceeds uint32_t");
    rows = 1u;
    cols = static_cast<uint32_t>(self.numel());
  } else {
    TORCH_CHECK(self.dim() >= 1 && dim_opt->size() == 1u,
                tag, ": supports full-tensor or single-dim reduction");
    const int64_t raw_d = (*dim_opt)[0];
    red_dim = (raw_d < 0) ? (raw_d + self.dim()) : raw_d;
    TORCH_CHECK(red_dim >= 0 && red_dim < self.dim(), tag, ": dim out of range");
    for (int64_t i = 0; i < self.dim(); ++i) {
      if (i == red_dim) {
        if (keepdim) out_sizes.push_back(1);
      } else {
        out_sizes.push_back(self.size(i));
      }
    }
  }
  if (out.sizes() != out_sizes) out.resize_(out_sizes);
  TORCH_CHECK(out.is_contiguous(), tag, ": contiguous output tensor required");

  if (self.numel() == 0) {
    if (out.numel() > 0) {
      if (kind == ReduceKind::Sum || kind == ReduceKind::Any) {
        gaudi_fill_scalar_(out, at::Scalar(0));
      } else if (kind == ReduceKind::All) {
        gaudi_fill_scalar_(out, at::Scalar(1));
      } else if (kind == ReduceKind::Mean) {
        gaudi_fill_scalar_(out, at::Scalar(std::numeric_limits<double>::quiet_NaN()));
      } else if (kind == ReduceKind::Max || kind == ReduceKind::Min) {
        TORCH_CHECK(false, tag, ": Expected reduction dim to have non-zero size");
      }
    }
    return out;
  }

  // Non-last-dim reduction on contiguous [Outer, R, Inner] along axis 1 (R = size(red_dim)).
  if (!reduce_all && red_dim != self.dim() - 1) {
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < red_dim; ++i) outer *= self.size(i);
    const int64_t R = self.size(red_dim);
    for (int64_t i = red_dim + 1; i < self.dim(); ++i) inner *= self.size(i);

    at::Tensor self_c = self.is_contiguous() ? self : self.contiguous();
    at::Tensor x3 = self_c.view({outer, R, inner});

    if (R == 1) {
      at::Tensor sq = (self_c.scalar_type() == out.scalar_type())
          ? x3.select(1, 0)
          : gaudi_cast_same_device(x3.select(1, 0), out.scalar_type());
      gaudi_copy_from(sq.view(out.sizes()), out, false);
      return out;
    }

    // Fast path 1: 2xMME single-call broadcast BMM for floating-point Sum/Mean with aligned R.
    const auto st_in = self_c.scalar_type();
    const auto st_out = out.scalar_type();
    const bool mme_in_ok = (st_in == at::kBFloat16 || st_in == at::kHalf || st_in == at::kFloat);
    const bool mme_out_ok = (st_out == st_in) || (st_out == at::kFloat && st_in != at::kFloat);
    if ((kind == ReduceKind::Sum || kind == ReduceKind::Mean) &&
        mme_in_ok && mme_out_ok && (R % 8 == 0) &&
        outer <= std::numeric_limits<uint32_t>::max() &&
        inner <= std::numeric_limits<uint32_t>::max() &&
        R <= std::numeric_limits<uint32_t>::max()) {
      at::Tensor w = at::empty({1, 1, R}, self_c.options());
      const double scale = (kind == ReduceKind::Mean) ? (1.0 / static_cast<double>(R)) : 1.0;
      gaudi_fill_scalar_(w, at::Scalar(scale));
      at::Tensor out3 = out.view({outer, 1, inner});
      launch_gaudi_gemm(w.expand({outer, 1, R}), x3, out3, /*accumulate=*/false, tag);
      return out;
    }

    // Fast path 2: direct slice folding along R (each select(1, i) is a single 2D EDMA copy).
    if (R <= 16 || outer * inner > 4096) {
      const at::ScalarType acc_st =
          (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kHalf)
              ? at::kFloat
              : out.scalar_type();
      at::Tensor acc = gaudi_cast_same_device(x3.select(1, 0).contiguous(), acc_st);
      for (int64_t i = 1; i < R; ++i) {
        at::Tensor sl = gaudi_cast_same_device(x3.select(1, i).contiguous(), acc_st);
        if (kind == ReduceKind::Sum || kind == ReduceKind::Mean) acc.add_(sl);
        else if (kind == ReduceKind::Max) acc = gaudi_maximum(acc, sl);
        else if (kind == ReduceKind::Min) acc = gaudi_minimum(acc, sl);
        else if (kind == ReduceKind::Any) acc = gaudi_logical_or(acc, sl);
        else if (kind == ReduceKind::All) acc = gaudi_logical_and(acc, sl);
      }
      if (kind == ReduceKind::Mean) acc.div_(static_cast<double>(R));
      at::Tensor res = (acc_st == out.scalar_type())
          ? acc
          : gaudi_cast_same_device(acc, out.scalar_type());
      gaudi_copy_from(res.view(out.sizes()), out, false);
      return out;
    }

    // General axis reduction: move `red_dim` to last dim via strided D2D transpose + RowReduce.
    at::Tensor moved = x3.permute({0, 2, 1}).contiguous();
    at::Tensor tmp_out = at::empty({0}, out.options());
    launch_gaudi_row_reduce_out(moved, at::IntArrayRef({2}), false, kind, tmp_out, tag);
    gaudi_copy_from(tmp_out.view(out.sizes()), out, false);
    return out;
  }

  if (!reduce_all) {
    flatten_2d_shape(self, rows, cols);
  }

  // Fast 256B-coalesced packed small-K reduction for last-dim Max/Min/Sum (K in {4, 8, 16}, FP32/BF16).
  if (!reduce_all && (cols == 4u || cols == 8u || cols == 16u) && rows >= 64u &&
      (kind == ReduceKind::Max || kind == ReduceKind::Min || kind == ReduceKind::Sum) &&
      self.scalar_type() == out.scalar_type() &&
      (self.scalar_type() == at::kFloat || self.scalar_type() == at::kBFloat16) &&
      static_cast<uint64_t>(rows) * cols <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    at::Tensor src = self.is_contiguous() ? self : self.contiguous();
    const auto rop = (kind == ReduceKind::Max)
        ? GRT_RSMK_MAX
        : (kind == ReduceKind::Min)
            ? GRT_RSMK_MIN
            : GRT_RSMK_SUM;
    ScopedContext ctx(dev);
    const grt_addr_t xa = resolve_tensor_addr(dev, src);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    {
      PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
      check_grt(grt_op_row_reduce_small_k(
                    ctx, xa, oa, rows, cols, to_grt_dtype(src.scalar_type(), tag), rop),
                "grt_op_row_reduce_small_k");
      prep_op.commit();
    }
    return out;
  }

  if (self.scalar_type() == at::kLong || out.scalar_type() == at::kLong) {
    at::Tensor s_w = (self.scalar_type() == at::kLong) ? cast_i64_to_i32_device(self) : self;
    const at::ScalarType tmp_st = (out.scalar_type() == at::kLong) ? at::kInt : out.scalar_type();
    at::Tensor tmp_out = at::empty(out.sizes(), out.options().dtype(tmp_st));
    launch_gaudi_row_reduce_out(s_w, dim_opt, keepdim, kind, tmp_out, tag);
    if (out.scalar_type() == at::kLong) {
      at::Tensor widened = cast_i32_to_i64_device(tmp_out);
      gaudi_copy_from(widened, out, false);
    } else {
      gaudi_copy_from(tmp_out, out, false);
    }
    return out;
  }

  if (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kHalf) {
    at::Tensor tmp_f32 = at::empty(out.sizes(), out.options().dtype(at::kFloat));
    launch_gaudi_row_reduce_out(self, dim_opt, keepdim, kind, tmp_f32, tag);
    at::Tensor casted = gaudi_cast_same_device(tmp_f32, out.scalar_type());
    gaudi_copy_from(casted, out, false);
    return out;
  }

  require_codegen_dtype(self.scalar_type(), tag);
  require_codegen_dtype(out.scalar_type(), tag);
  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const auto in_dt = to_grt_dtype(src.scalar_type(), tag);
  const auto out_dt = to_grt_dtype(out.scalar_type(), tag);
  const char* ktag = (kind == ReduceKind::Sum)  ? "sum"
                   : (kind == ReduceKind::Mean) ? "mean"
                   : (kind == ReduceKind::Max)  ? "max"
                   : (kind == ReduceKind::Min)  ? "min"
                   : (kind == ReduceKind::Any)  ? "any"
                                                : "all";
  const std::string key = std::string("aten_r_") + ktag + "_" + aten_dt_tag(in_dt) + "_" + aten_dt_tag(out_dt);
  const auto* spec = get_cached_aten_spec(key, [&]() {
    RowReduceBuilderC b(key);
    auto x = b.input(in_dt);
    CgVal r = x;
    switch (kind) {
      case ReduceKind::Sum:  r = b.reduce_sum(x); break;
      case ReduceKind::Mean: r = b.mul(b.reduce_sum(x), b.inv_cols()); break;
      case ReduceKind::Max:  r = b.reduce_max(x); break;
      case ReduceKind::Min:  r = b.reduce_min(x); break;
      case ReduceKind::Any:  r = b.reduce_max(b.cmp_ne(x, b.constant(0.0f))); break;
      case ReduceKind::All:  r = b.reduce_min(b.cmp_ne(x, b.constant(0.0f))); break;
    }
    b.output_row_scalar(r, out_dt);
    return b.build();
  });

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    launch_codegen_c(ctx, spec,
        {xa}, {oa}, rows, cols);
    prep_op.commit();
  }
  return out;
}

at::ScalarType resolve_sum_dtype(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  if (dtype.has_value()) return *dtype;
  if (self.scalar_type() == at::kBool || self.scalar_type() == at::kByte ||
      self.scalar_type() == at::kInt) {
    return at::kLong;
  }
  return self.scalar_type();
}

at::Tensor gaudi_sum_all(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  const at::ScalarType out_st = resolve_sum_dtype(self, dtype);
  at::Tensor out = at::empty({0}, self.options().dtype(out_st));
  return launch_gaudi_row_reduce_out(self, std::nullopt, false, ReduceKind::Sum, out, "gaudi::sum");
}
at::Tensor gaudi_sum_dim(const at::Tensor& self, at::OptionalIntArrayRef dim,
                         bool keepdim, std::optional<at::ScalarType> dtype) {
  const at::ScalarType out_st = resolve_sum_dtype(self, dtype);
  at::Tensor out = at::empty({0}, self.options().dtype(out_st));
  return launch_gaudi_row_reduce_out(self, dim, keepdim, ReduceKind::Sum, out, "gaudi::sum");
}
at::Tensor& gaudi_sum_out(const at::Tensor& self, at::OptionalIntArrayRef dim,
                          bool keepdim, std::optional<at::ScalarType> /*dtype*/, at::Tensor& out) {
  return launch_gaudi_row_reduce_out(self, dim, keepdim, ReduceKind::Sum, out, "gaudi::sum");
}

at::Tensor gaudi_mean_all(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  const at::ScalarType out_st = dtype.value_or(self.scalar_type());
  at::Tensor out = at::empty({0}, self.options().dtype(out_st));
  return launch_gaudi_row_reduce_out(self, std::nullopt, false, ReduceKind::Mean, out, "gaudi::mean");
}
at::Tensor gaudi_mean_dim(const at::Tensor& self, at::OptionalIntArrayRef dim,
                          bool keepdim, std::optional<at::ScalarType> dtype) {
  const at::ScalarType out_st = dtype.value_or(self.scalar_type());
  at::Tensor out = at::empty({0}, self.options().dtype(out_st));
  return launch_gaudi_row_reduce_out(self, dim, keepdim, ReduceKind::Mean, out, "gaudi::mean");
}
at::Tensor& gaudi_mean_out(const at::Tensor& self, at::OptionalIntArrayRef dim,
                           bool keepdim, std::optional<at::ScalarType> /*dtype*/, at::Tensor& out) {
  return launch_gaudi_row_reduce_out(self, dim, keepdim, ReduceKind::Mean, out, "gaudi::mean");
}

at::Tensor& gaudi_amax_out(const at::Tensor& self, at::IntArrayRef dim,
                           bool keepdim, at::Tensor& out) {
  return launch_gaudi_row_reduce_out(self, dim, keepdim, ReduceKind::Max, out, "gaudi::amax");
}
at::Tensor gaudi_amax(const at::Tensor& self, at::IntArrayRef dim, bool keepdim) {
  at::Tensor out = at::empty({0}, self.options());
  return gaudi_amax_out(self, dim, keepdim, out);
}
at::Tensor& gaudi_amin_out(const at::Tensor& self, at::IntArrayRef dim,
                           bool keepdim, at::Tensor& out) {
  return launch_gaudi_row_reduce_out(self, dim, keepdim, ReduceKind::Min, out, "gaudi::amin");
}
at::Tensor gaudi_amin(const at::Tensor& self, at::IntArrayRef dim, bool keepdim) {
  at::Tensor out = at::empty({0}, self.options());
  return gaudi_amin_out(self, dim, keepdim, out);
}

at::Tensor gaudi_max_all(const at::Tensor& self) {
  return gaudi_amax(self, {}, false);
}
at::Tensor gaudi_min_all(const at::Tensor& self) {
  return gaudi_amin(self, {}, false);
}

at::Tensor gaudi_any_all(const at::Tensor& self) {
  at::Tensor out = at::empty({0}, self.options().dtype(at::kBool));
  return launch_gaudi_row_reduce_out(self, std::nullopt, false, ReduceKind::Any, out, "gaudi::any");
}
at::Tensor gaudi_any_dim(const at::Tensor& self, int64_t dim, bool keepdim) {
  at::Tensor out = at::empty({0}, self.options().dtype(at::kBool));
  return launch_gaudi_row_reduce_out(self, at::IntArrayRef({dim}), keepdim, ReduceKind::Any, out, "gaudi::any");
}
at::Tensor& gaudi_any_out(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& out) {
  return launch_gaudi_row_reduce_out(self, at::IntArrayRef({dim}), keepdim, ReduceKind::Any, out, "gaudi::any");
}

at::Tensor gaudi_all_all(const at::Tensor& self) {
  at::Tensor out = at::empty({0}, self.options().dtype(at::kBool));
  return launch_gaudi_row_reduce_out(self, std::nullopt, false, ReduceKind::All, out, "gaudi::all");
}
at::Tensor gaudi_all_dim(const at::Tensor& self, int64_t dim, bool keepdim) {
  at::Tensor out = at::empty({0}, self.options().dtype(at::kBool));
  return launch_gaudi_row_reduce_out(self, at::IntArrayRef({dim}), keepdim, ReduceKind::All, out, "gaudi::all");
}
at::Tensor& gaudi_all_out(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& out) {
  return launch_gaudi_row_reduce_out(self, at::IntArrayRef({dim}), keepdim, ReduceKind::All, out, "gaudi::all");
}

bool gaudi_equal(const at::Tensor& self, const at::Tensor& other) {
  const int dev = require_gaudi_device(self, "gaudi::equal");
  require_gaudi_device(other, "gaudi::equal other", dev);
  if (self.scalar_type() != other.scalar_type() || self.sizes() != other.sizes()) return false;
  if (self.numel() == 0) return true;
  return gaudi_all_all(gaudi_eq_tensor(self, other)).item<bool>();
}

// The device reduction writes the ATen int64 destination directly.
at::Tensor& gaudi_argmax_out(const at::Tensor& self,
                             std::optional<int64_t> dim_opt,
                             bool keepdim,
                             at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::argmax");
  require_gaudi_device(out, "gaudi::argmax out", dev);
  TORCH_CHECK(self.numel() > 0, "gaudi::argmax: empty tensor");
  std::vector<int64_t> out_sizes;
  uint32_t rows = 1u, cols = 1u;
  if (!dim_opt.has_value()) {
    if (keepdim) out_sizes.assign(static_cast<size_t>(self.dim()), 1);
    TORCH_CHECK(self.numel() <= std::numeric_limits<uint32_t>::max(),
                "gaudi::argmax: numel exceeds uint32_t");
    rows = 1u;
    cols = static_cast<uint32_t>(self.numel());
  } else {
    const int64_t raw_d = *dim_opt;
    const int64_t d = (raw_d < 0) ? (raw_d + self.dim()) : raw_d;
    TORCH_CHECK(self.dim() >= 1 && d == self.dim() - 1,
                "gaudi::argmax: currently supports dim=None or dim=-1");
    for (int64_t i = 0; i + 1 < self.dim(); ++i) out_sizes.push_back(self.size(i));
    if (keepdim) out_sizes.push_back(1);
    flatten_2d_shape(self, rows, cols);
  }
  if (out.sizes() != out_sizes) out.resize_(out_sizes);
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kLong,
              "gaudi::argmax: contiguous int64 out required");

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  if (src.scalar_type() != at::kBFloat16 && src.scalar_type() != at::kFloat) {
    src = gaudi_cast_same_device(src, at::kFloat);
  }
  const auto dt = to_grt_dtype(src.scalar_type(), "gaudi::argmax");
  if (out.numel() == 0) return out;
  ScopedContext ctx(dev);
  const auto la = resolve_tensor_addr(dev, src);
  const auto oa = resolve_tensor_addr(dev, out);
  size_t scratch = 0u;
  {
    PreparedOpScope prep_op(ctx, {{la, tensor_nbytes(src)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_argmax_sram(ctx, la, oa, rows, cols, dt, /*wide=*/1u, &scratch),
              "grt_op_argmax_sram");
    prep_op.commit(scratch);
  }
  return out;
}

at::Tensor gaudi_argmax(const at::Tensor& self, std::optional<int64_t> dim_opt, bool keepdim) {
  at::Tensor out = at::empty({0}, self.options().dtype(at::kLong));
  return gaudi_argmax_out(self, dim_opt, keepdim, out);
}

at::Tensor gaudi_count_nonzero_dim_intlist(const at::Tensor& self, at::IntArrayRef dim) {
  require_gaudi_device(self, "gaudi::count_nonzero");
  at::Tensor mask_i64 = (self.scalar_type() == at::kBool ? self : self.ne(0)).to(at::kLong);
  if (dim.empty()) {
    return gaudi_sum_all(mask_i64, at::kLong);
  }
  return gaudi_sum_dim(mask_i64, dim, /*keepdim=*/false, at::kLong);
}

at::Tensor gaudi_count_nonzero_dim(const at::Tensor& self, std::optional<int64_t> dim_opt) {
  if (!dim_opt.has_value()) {
    return gaudi_count_nonzero_dim_intlist(self, at::IntArrayRef{});
  }
  int64_t d = *dim_opt;
  return gaudi_count_nonzero_dim_intlist(self, at::IntArrayRef(&d, 1));
}

// -----------------------------------------------------------------------------
// Tier 2 Pure-VLIW Indexing & Sequence Ops
// (index_select, index.Tensor, _index_put_impl_, gather, scatter_, cumsum, topk, sort)
// -----------------------------------------------------------------------------

// Wraps negative indices (`idx < 0 ? idx + dim_size : idx`) on device to match PyTorch semantics
// Wraps negative indices in `[-dim_size, -1]` to `[0, dim_size - 1]` using exact native
// int32 or int64 arithmetic (never truncating high 32-bit OOB words).
at::Tensor wrap_neg_indices(const at::Tensor& idx_raw, int64_t dim_size) {
  const int dev = require_gaudi_device(idx_raw, "wrap_neg_indices");
  TORCH_CHECK(idx_raw.scalar_type() == at::kInt || idx_raw.scalar_type() == at::kLong,
              "indices must be int32 or int64");
  at::Tensor idx = idx_raw.is_contiguous() ? idx_raw : idx_raw.contiguous();
  if (idx.numel() == 0) return idx;
  TORCH_CHECK(idx.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "wrap_neg_indices: numel exceeds INT32_MAX");
  TORCH_CHECK(dim_size >= 0 && dim_size <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "wrap_neg_indices: dim_size exceeds INT32_MAX");
  at::Tensor out = at::empty(idx.sizes(), idx.options());
  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, idx);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const size_t nb = tensor_nbytes(out);
  {
    PreparedOpScope prep_op(ctx, {{xa, nb}}, {{oa, nb}});
    if (idx.scalar_type() == at::kLong) {
      check_grt(grt_op_i64_binary(
                    ctx, xa, kNullGrtAddr, oa, static_cast<uint32_t>(idx.numel()),
                    GRT_I64_WRAP_NEG, /*b_is_scalar=*/1u, dim_size, /*scalar_on_lhs=*/0u),
                "grt_op_i64_binary(WrapNeg)");
    } else {
      check_grt(grt_op_i32_binary(
                    ctx, xa, kNullGrtAddr, oa, static_cast<uint32_t>(idx.numel()),
                    GRT_I32_WRAP_NEG, /*b_is_scalar=*/1u, static_cast<int32_t>(dim_size),
                    /*scalar_on_lhs=*/0u),
                "grt_op_i32_binary(WrapNeg)");
    }
    prep_op.commit();
  }
  return out;
}

// Flattens 2D wrapped indices `(i0, i1)` into `i0 * size1 + i1` while preserving exact per-axis
// 32/64-bit bounds checks: any element where `i0` or `i1` is out of `[0, size_d)` is mapped
// to `-1` (int32), guaranteeing the downstream checked gather/scatter trips sticky OOB.
at::Tensor flatten_2d_checked_indices(const at::Tensor& i0_raw,
                                      const at::Tensor& i1_raw,
                                      int64_t size0,
                                      int64_t size1) {
  const auto bsz = at::infer_size(i0_raw.sizes(), i1_raw.sizes());
  int64_t total = 1;
  for (int64_t d : bsz) total *= d;
  if (total == 0) {
    return at::empty({0}, i0_raw.options().dtype(at::kInt));
  }
  const int dev = require_gaudi_device(i0_raw, "flatten_2d_checked_indices");
  TORCH_CHECK(i1_raw.device() == i0_raw.device(),
              "flatten_2d_checked_indices: index tensors must reside on the same Gaudi device");
  TORCH_CHECK((i0_raw.scalar_type() == at::kInt || i0_raw.scalar_type() == at::kLong) &&
                  (i1_raw.scalar_type() == at::kInt || i1_raw.scalar_type() == at::kLong),
              "flatten_2d_checked_indices: indices must be int32 or int64");

  constexpr int64_t kI32Max = std::numeric_limits<int32_t>::max();
  const bool fits_fused =
      (size0 >= 0 && size0 <= kI32Max && size1 >= 0 && size1 <= kI32Max &&
       size0 * size1 <= kI32Max && total <= kI32Max);
  if (fits_fused) {
    // Classify zero-clone 2D/1D broadcast shapes (mode: 0=full, 1=[R,1], 2=[1,C], 3=[1,1]).
    int64_t rows = 1, cols = total;
    uint32_t mode0 = 0u, mode1 = 0u;
    at::Tensor t0, t1;
    auto classify_2d = [&](const at::Tensor& raw, int64_t R, int64_t C,
                           at::Tensor& out_t, uint32_t& out_mode) -> bool {
      const auto sz = raw.sizes();
      if (raw.dim() == 0 || (raw.numel() == 1)) {
        out_t = raw.is_contiguous() ? raw : raw.contiguous();
        out_mode = 3u;
        return true;
      }
      if (raw.dim() == 1) {
        if (sz[0] == C) {
          out_t = raw.is_contiguous() ? raw : raw.contiguous();
          out_mode = (R == 1) ? 0u : 2u;
          return true;
        }
        return false;
      }
      if (raw.dim() == 2) {
        if (sz[0] == R && sz[1] == C) {
          out_t = raw.is_contiguous() ? raw : raw.contiguous();
          out_mode = 0u;
          return true;
        }
        if (sz[0] == R && sz[1] == 1) {
          out_t = raw.is_contiguous() ? raw : raw.contiguous();
          out_mode = 1u;
          return true;
        }
        if (sz[0] == 1 && sz[1] == C) {
          out_t = raw.is_contiguous() ? raw : raw.contiguous();
          out_mode = 2u;
          return true;
        }
      }
      return false;
    };

    bool matched_2d = false;
    if (bsz.size() == 2 && bsz[0] <= kI32Max && bsz[1] <= kI32Max) {
      at::Tensor c0, c1;
      uint32_t m0 = 0u, m1 = 0u;
      if (classify_2d(i0_raw, bsz[0], bsz[1], c0, m0) &&
          classify_2d(i1_raw, bsz[0], bsz[1], c1, m1)) {
        rows = bsz[0];
        cols = bsz[1];
        t0 = std::move(c0);
        t1 = std::move(c1);
        mode0 = m0;
        mode1 = m1;
        matched_2d = true;
      }
    }
    if (!matched_2d && bsz.size() <= 1) {
      rows = 1;
      cols = total;
      t0 = i0_raw.is_contiguous() ? i0_raw : i0_raw.contiguous();
      t1 = i1_raw.is_contiguous() ? i1_raw : i1_raw.contiguous();
      mode0 = (t0.numel() == 1 && total > 1) ? 3u : 0u;
      mode1 = (t1.numel() == 1 && total > 1) ? 3u : 0u;
      matched_2d = true;
    }
    if (!matched_2d) {
      rows = 1;
      cols = total;
      t0 = i0_raw.expand(bsz).contiguous().view({-1});
      t1 = i1_raw.expand(bsz).contiguous().view({-1});
      mode0 = 0u;
      mode1 = 0u;
    }

    at::Tensor out = at::empty({total}, i0_raw.options().dtype(at::kInt));
    ScopedContext ctx(dev);
    const grt_addr_t a0 = resolve_tensor_addr(dev, t0);
    const grt_addr_t a1 = resolve_tensor_addr(dev, t1);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    const uint32_t w0 = (t0.scalar_type() == at::kLong) ? 1u : 0u;
    const uint32_t w1 = (t1.scalar_type() == at::kLong) ? 1u : 0u;
    {
      PreparedOpScope prep_op(ctx, {{a0, tensor_nbytes(t0)}, {a1, tensor_nbytes(t1)}},
                              {{oa, tensor_nbytes(out)}});
      check_grt(grt_op_flatten_2d_checked(
                    ctx, a0, a1, oa,
                    static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                    static_cast<uint32_t>(size0), static_cast<uint32_t>(size1),
                    w0, w1, mode0, mode1),
                "grt_op_flatten_2d_checked");
      prep_op.commit();
    }
    return out;
  }

  at::Tensor i0 = wrap_neg_indices(i0_raw.expand(bsz).contiguous().view({-1}), size0);
  at::Tensor i1 = wrap_neg_indices(i1_raw.expand(bsz).contiguous().view({-1}), size1);
  at::Tensor bad0 = gaudi_logical_or(gaudi_lt_scalar(i0, at::Scalar(0)),
                                     gaudi_ge_scalar(i0, at::Scalar(size0)));
  at::Tensor bad1 = gaudi_logical_or(gaudi_lt_scalar(i1, at::Scalar(0)),
                                     gaudi_ge_scalar(i1, at::Scalar(size1)));
  at::Tensor bad = gaudi_logical_or(bad0, bad1);
  at::Tensor i0_32 = (i0.scalar_type() == at::kLong) ? cast_i64_to_i32_device(i0) : i0;
  at::Tensor i1_32 = (i1.scalar_type() == at::kLong) ? cast_i64_to_i32_device(i1) : i1;
  at::Tensor flat = gaudi_add_tensor(
      gaudi_mul_scalar(i0_32, at::Scalar(size1)), i1_32, at::Scalar(1));
  at::Tensor neg1_cpu = at::scalar_tensor(-1, at::TensorOptions().dtype(at::kInt).device(at::kCPU));
  return gaudi_where_self(bad, neg1_cpu, flat);
}

void launch_row_gather_tensor(int dev,
                              const at::Tensor& src_contig,
                              const at::Tensor& idx_1d,
                              at::Tensor& out_contig,
                              bool check_oob = true) {
  TORCH_CHECK(idx_1d.scalar_type() == at::kInt || idx_1d.scalar_type() == at::kLong,
              "gaudi::row_gather: indices must be int32 or int64");
  const bool idx_is_i64 = (idx_1d.scalar_type() == at::kLong);
  const uint32_t num_out_rows = static_cast<uint32_t>(idx_1d.numel());
  const uint32_t num_src_rows = static_cast<uint32_t>(src_contig.size(0));
  if (num_out_rows == 0u || out_contig.numel() == 0) return;
  const int64_t row_elems64 = src_contig.numel() / static_cast<int64_t>(num_src_rows);
  uint32_t dt = GRT_DTYPE_BF16;
  uint32_t eff_elems = static_cast<uint32_t>(row_elems64);
  const auto st = src_contig.scalar_type();
  if (st == at::kLong || st == at::kDouble || st == at::kComplexFloat) {
    dt = GRT_DTYPE_INT32;
    eff_elems *= 2u;
  } else if (st == at::kComplexDouble) {
    dt = GRT_DTYPE_INT32;
    eff_elems *= 4u;
  } else if (st == at::kComplexHalf) {
    dt = GRT_DTYPE_INT32;
  } else {
    dt = to_grt_dtype(st, "row_gather");
  }
  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src_contig);
  const grt_addr_t ia = resolve_tensor_addr(dev, idx_1d);
  const grt_addr_t oa = resolve_tensor_addr(dev, out_contig);
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src_contig)}, {ia, tensor_nbytes(idx_1d)}}, {{oa, tensor_nbytes(out_contig)}});
    check_grt(grt_op_row_gather(
                  ctx, sa, ia, oa,
                  num_out_rows, num_src_rows, eff_elems, dt,
                  idx_is_i64 ? 1u : 0u, /*skip_negative=*/0u,
                  /*src_col_stride=*/1u, /*src_row_stride=*/0u,
                  /*rshift_i32=*/0u, check_oob ? 1u : 0u),
              "grt_op_row_gather");
    prep_op.commit();
  }
}

// Returns true when `t` has contiguous inner rows (dims 1..ndim-1) and a positive outer
// row stride along dim 0 (`stride(0) >= row_elems`, or `size(0) == 1`), enabling direct
// zero-staging strided `grt_op_row_scatter`.
bool try_row_contiguous_stride(const at::Tensor& t, int64_t& out_row_stride_elems) {
  if (t.dim() < 1 || t.numel() == 0) return false;
  const int64_t n_rows = t.size(0);
  const int64_t row_elems = t.numel() / n_rows;
  if (t.is_contiguous()) {
    out_row_stride_elems = row_elems;
    return true;
  }
  int64_t expected_stride = 1;
  for (int64_t d = t.dim() - 1; d >= 1; --d) {
    const int64_t sz = t.size(d);
    if (sz > 1 && t.stride(d) != expected_stride) return false;
    expected_stride *= sz;
  }
  if (n_rows == 1) {
    out_row_stride_elems = row_elems;
    return true;
  }
  const int64_t s0 = t.stride(0);
  if (s0 < row_elems) return false;
  out_row_stride_elems = s0;
  return true;
}

void launch_row_scatter_tensor(int dev,
                               const std::optional<at::Tensor>& src_contig_opt,
                               const at::Tensor& idx_1d,
                               at::Tensor& dst,
                               bool fill_zero,
                               bool check_oob = true) {
  TORCH_CHECK(idx_1d.scalar_type() == at::kInt || idx_1d.scalar_type() == at::kLong,
              "gaudi::row_scatter: indices must be int32 or int64");
  const bool idx_is_i64 = (idx_1d.scalar_type() == at::kLong);
  const uint32_t num_in_rows = static_cast<uint32_t>(idx_1d.numel());
  const uint32_t num_dst_rows = static_cast<uint32_t>(dst.size(0));
  if (num_in_rows == 0u || dst.numel() == 0) return;
  int64_t dst_row_stride64 = 0;
  TORCH_CHECK(try_row_contiguous_stride(dst, dst_row_stride64),
              "gaudi::row_scatter: dst must be row-contiguous along inner dimensions");
  const int64_t row_elems64 = dst.numel() / static_cast<int64_t>(num_dst_rows);
  uint32_t dt = GRT_DTYPE_BF16;
  int64_t scale = 1;
  const auto st = dst.scalar_type();
  if (st == at::kLong || st == at::kDouble || st == at::kComplexFloat) {
    dt = GRT_DTYPE_INT32;
    scale = 2;
  } else if (st == at::kComplexDouble) {
    dt = GRT_DTYPE_INT32;
    scale = 4;
  } else if (st == at::kComplexHalf) {
    dt = GRT_DTYPE_INT32;
  } else {
    dt = to_grt_dtype(st, "row_scatter");
  }
  const int64_t eff_elems64 = row_elems64 * scale;
  const int64_t eff_stride64 = dst_row_stride64 * scale;
  TORCH_CHECK(eff_elems64 > 0 && eff_stride64 >= eff_elems64 &&
                  eff_stride64 <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::row_scatter: row stride overflows TPC int32 dimension");
  const uint32_t eff_elems = static_cast<uint32_t>(eff_elems64);
  const uint32_t eff_stride = static_cast<uint32_t>(eff_stride64);
  const size_t dst_span_bytes = static_cast<size_t>(
      (static_cast<uint64_t>(num_dst_rows - 1u) * eff_stride + eff_elems) *
      static_cast<uint64_t>(grt_dtype_size(dt)));

  ScopedContext ctx(dev);
  const grt_addr_t ia = resolve_tensor_addr(dev, idx_1d);
  const grt_addr_t da = resolve_tensor_addr(dev, dst);
  grt_addr_t sa = kNullGrtAddr;
  std::vector<TensorSpan> reads = {{ia, tensor_nbytes(idx_1d)}};
  if (!fill_zero && src_contig_opt.has_value()) {
    sa = resolve_tensor_addr(dev, *src_contig_opt);
    reads.push_back({sa, tensor_nbytes(*src_contig_opt)});
  }
  {
    PreparedOpScope prep_op(ctx, reads, {{da, dst_span_bytes}});
    check_grt(grt_op_row_scatter(
                  ctx, fill_zero ? kNullGrtAddr : sa, ia, da,
                  num_in_rows, num_dst_rows, eff_elems, dt,
                  idx_is_i64 ? 1u : 0u, fill_zero ? 1u : 0u,
                  (eff_stride == eff_elems) ? 0u : eff_stride,
                  check_oob ? 1u : 0u),
              "grt_op_row_scatter");
    prep_op.commit();
  }
}

at::Tensor& gaudi_index_select_out(const at::Tensor& self, int64_t dim,
                                   const at::Tensor& index, at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::index_select");
  require_gaudi_device(index, "gaudi::index_select index", dev);
  require_gaudi_device(out, "gaudi::index_select out", dev);
  TORCH_CHECK(index.dim() <= 1 && (index.scalar_type() == at::kInt || index.scalar_type() == at::kLong),
              "gaudi::index_select: index must be 0D or 1D int32/int64");
  const int64_t ndim = self.dim();
  const int64_t d = (ndim == 0) ? 0 : ((dim < 0) ? (dim + ndim) : dim);
  TORCH_CHECK(ndim == 0 || (d >= 0 && d < ndim), "gaudi::index_select: dim out of range");

  std::vector<int64_t> out_sizes(self.sizes().begin(), self.sizes().end());
  if (ndim > 0) {
    out_sizes[static_cast<size_t>(d)] = index.numel();
  }
  if (out.sizes() != out_sizes) out.resize_(out_sizes);
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == self.scalar_type(),
              "gaudi::index_select: contiguous matching-dtype out required");
  if (out.numel() == 0) return out;
  if (ndim == 0) {
    gaudi_copy_from(self, out, false);
    return out;
  }

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  // PyTorch index_select strictly requires indices in [0, src.size(d)); negative indices are OOB!
  at::Tensor idx_1d = index.contiguous().view({-1});

  if (d == 0) {
    launch_row_gather_tensor(dev, src, idx_1d, out);
    return out;
  }
  if (d == ndim - 1 && src.scalar_type() != at::kLong) {
    uint32_t rows = 0u, src_cols = 0u;
    flatten_2d_shape(src, rows, src_cols);
    const uint32_t out_cols = static_cast<uint32_t>(idx_1d.numel());
    at::Tensor idx_2d = idx_1d.unsqueeze(0).expand({static_cast<int64_t>(rows), static_cast<int64_t>(out_cols)}).contiguous();
    ScopedContext ctx(dev);
    const grt_addr_t sa = resolve_tensor_addr(dev, src);
    const grt_addr_t ia = resolve_tensor_addr(dev, idx_2d);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    {
      PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}, {ia, tensor_nbytes(idx_2d)}}, {{oa, tensor_nbytes(out)}});
      check_grt(grt_op_gather_dim1(
                    ctx, sa, ia, oa, rows, src_cols, out_cols,
                    to_grt_dtype(src.scalar_type(), "gaudi::index_select"),
                    (idx_2d.scalar_type() == at::kLong) ? 1u : 0u, /*check_oob=*/1u),
                "grt_op_gather_dim1");
      prep_op.commit();
    }
    return out;
  }
  // General dim `0 < d < ndim`: zero-transpose axis gather along `d` with exact per-slice bounds.
  int64_t outer = 1;
  for (int64_t i = 0; i < d; ++i) outer *= src.size(i);
  int64_t inner = 1;
  for (int64_t i = d + 1; i < ndim; ++i) inner *= src.size(i);
  const int64_t dim_sz = src.size(d);
  const int64_t k_sel = idx_1d.numel();
  const int64_t inner_bytes = inner * static_cast<int64_t>(src.element_size());
  const uint64_t src_slice_b = static_cast<uint64_t>(dim_sz) * static_cast<uint64_t>(inner_bytes);
  const uint64_t dst_slice_b = static_cast<uint64_t>(k_sel) * static_cast<uint64_t>(inner_bytes);

  if (outer > 1 &&
      outer <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
      dim_sz <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
      k_sel <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
      inner_bytes <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
      src_slice_b <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) &&
      dst_slice_b <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    at::Tensor idx_2d = idx_1d.unsqueeze(0).expand({outer, k_sel}).contiguous();
    ScopedContext ctx(dev);
    const grt_addr_t sa = resolve_tensor_addr(dev, src);
    const grt_addr_t ia = resolve_tensor_addr(dev, idx_2d);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    {
      PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}, {ia, tensor_nbytes(idx_2d)}}, {{oa, tensor_nbytes(out)}});
      check_grt(grt_op_gather_axis_block(
                    ctx, sa, ia, oa,
                    static_cast<uint32_t>(outer), static_cast<uint32_t>(dim_sz),
                    static_cast<uint32_t>(k_sel), static_cast<uint32_t>(inner_bytes),
                    (idx_2d.scalar_type() == at::kLong) ? 1u : 0u, /*check_oob=*/1u),
                "grt_op_gather_axis_block");
      prep_op.commit();
    }
    return out;
  }

  at::Tensor src_view = src.view({outer, dim_sz, inner});
  at::Tensor out_view = out.view({outer, k_sel, inner});
  for (int64_t o = 0; o < outer; ++o) {
    at::Tensor sub_src = src_view.select(0, o);
    at::Tensor sub_out = out_view.select(0, o);
    launch_row_gather_tensor(dev, sub_src, idx_1d, sub_out);
  }
  return out;
}

at::Tensor gaudi_index_select(const at::Tensor& self, int64_t dim, const at::Tensor& index) {
  at::Tensor out = at::empty({0}, self.options());
  return gaudi_index_select_out(self, dim, index, out);
}

at::Tensor gaudi_index_tensor(const at::Tensor& self,
                              const c10::List<std::optional<at::Tensor>>& indices) {
  const int dev = require_gaudi_device(self, "gaudi::index.Tensor");
  std::vector<std::pair<int64_t, at::Tensor>> active;
  for (size_t i = 0; i < indices.size(); ++i) {
    const auto opt = indices.get(i);
    if (opt.has_value() && opt->defined()) {
      active.emplace_back(static_cast<int64_t>(i), *opt);
    }
  }
  if (active.empty()) return gaudi_clone(self, at::MemoryFormat::Contiguous);

  // Case 1: Single index at dim 0 (e.g. `x[idx]` where idx is integer ND tensor or 1D bool mask).
  if (active.size() == 1u && active[0].first == 0) {
    const at::Tensor& idx_t = active[0].second;
    require_gaudi_device(idx_t, "gaudi::index.Tensor idx", dev);
    if (idx_t.scalar_type() == at::kBool) {
      // Eager boolean mask indexing: read back small mask to compute exact output indices.
      ScopedContext ctx(dev);
      TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
                  "gaudi::index.Tensor: boolean mask indexing produces dynamic shape and is not supported during capture");
      at::Tensor mask_cpu = idx_t.to(at::kCPU);
      at::Tensor nz_cpu = at::nonzero(mask_cpu);
      if (idx_t.dim() == 1) {
        at::Tensor pos = nz_cpu.select(1, 0).to(self.device(), at::kInt);
        return gaudi_index_select(self, 0, pos);
      }
      // Flattened ND boolean mask
      at::Tensor flat_mask = mask_cpu.reshape({-1});
      at::Tensor flat_pos = at::nonzero(flat_mask).select(1, 0).to(self.device(), at::kInt);
      std::vector<int64_t> flat_shape = {flat_mask.numel()};
      for (int64_t d = idx_t.dim(); d < self.dim(); ++d) flat_shape.push_back(self.size(d));
      return gaudi_index_select(self.contiguous().view(flat_shape), 0, flat_pos);
    }
    TORCH_CHECK(idx_t.scalar_type() == at::kInt || idx_t.scalar_type() == at::kLong,
                "gaudi::index.Tensor: unsupported index dtype ", idx_t.scalar_type());
    at::Tensor src = self.is_contiguous() ? self : self.contiguous();
    at::Tensor flat_idx = wrap_neg_indices(idx_t.contiguous().view({-1}), src.size(0));
    std::vector<int64_t> out_sizes(idx_t.sizes().begin(), idx_t.sizes().end());
    for (int64_t d = 1; d < src.dim(); ++d) out_sizes.push_back(src.size(d));
    at::Tensor out = at::empty(out_sizes, src.options());
    if (out.numel() > 0) {
      std::vector<int64_t> flat_out_sz = {flat_idx.numel()};
      for (int64_t d = 1; d < src.dim(); ++d) flat_out_sz.push_back(src.size(d));
      at::Tensor flat_out = out.view(flat_out_sz);
      launch_row_gather_tensor(dev, src, flat_idx, flat_out);
    }
    return out;
  }

  // Case 2: Single integer index at dim `d > 0` (e.g. `x[:, idx]`).
  if (active.size() == 1u && active[0].first > 0) {
    const int64_t d = active[0].first;
    const at::Tensor& idx_t = active[0].second;
    require_gaudi_device(idx_t, "gaudi::index.Tensor idx", dev);
    TORCH_CHECK(idx_t.dim() <= 1 && (idx_t.scalar_type() == at::kInt || idx_t.scalar_type() == at::kLong),
                "gaudi::index.Tensor: dim>0 indexing requires 0D/1D integer index");
    at::Tensor wrapped = wrap_neg_indices(idx_t.contiguous().view({-1}), self.size(d));
    at::Tensor res = gaudi_index_select(self, d, wrapped);
    if (idx_t.dim() == 0) return res.squeeze(d);
    return res;
  }

  // Case 3: Consecutive 2D pair `x[idx0, idx1]` (e.g. `req_to_token[req_pool_indices, positions]`).
  if (active.size() == 2u && active[0].first == 0 && active[1].first == 1 && self.dim() >= 2) {
    const at::Tensor& i0_raw = active[0].second;
    const at::Tensor& i1_raw = active[1].second;
    require_gaudi_device(i0_raw, "gaudi::index.Tensor idx0", dev);
    require_gaudi_device(i1_raw, "gaudi::index.Tensor idx1", dev);
    const auto bsz = at::infer_size(i0_raw.sizes(), i1_raw.sizes());
    at::Tensor flat_idx = flatten_2d_checked_indices(i0_raw, i1_raw, self.size(0), self.size(1));
    std::vector<int64_t> flat_src_sz = {self.size(0) * self.size(1)};
    std::vector<int64_t> out_sizes(bsz.begin(), bsz.end());
    std::vector<int64_t> flat_out_sz = {flat_idx.numel()};
    for (int64_t d = 2; d < self.dim(); ++d) {
      flat_src_sz.push_back(self.size(d));
      out_sizes.push_back(self.size(d));
      flat_out_sz.push_back(self.size(d));
    }
    at::Tensor src = self.is_contiguous() ? self : self.contiguous();
    at::Tensor out = at::empty(out_sizes, src.options());
    if (out.numel() > 0) {
      at::Tensor flat_out = out.view(flat_out_sz);
      launch_row_gather_tensor(dev, src.view(flat_src_sz), flat_idx, flat_out);
    }
    return out;
  }

  TORCH_CHECK(false, "gaudi::index.Tensor: unsupported multi-index pattern (active dims=",
              active.size(), ")");
}

at::Tensor& gaudi_index_put_impl_(at::Tensor& self,
                                  const c10::List<std::optional<at::Tensor>>& indices,
                                  const at::Tensor& values,
                                  bool accumulate,
                                  bool /*unsafe*/) {
  TORCH_CHECK(!accumulate, "gaudi::_index_put_impl_: accumulate=True is not yet supported");
  const int dev = require_gaudi_device(self, "gaudi::_index_put_impl_");
  std::vector<std::pair<int64_t, at::Tensor>> active;
  for (size_t i = 0; i < indices.size(); ++i) {
    const auto opt = indices.get(i);
    if (opt.has_value() && opt->defined()) {
      active.emplace_back(static_cast<int64_t>(i), *opt);
    }
  }
  if (active.empty()) {
    gaudi_copy_from(values.expand(self.sizes()), self, false);
    return self;
  }

  // Case 1: Boolean mask assignment `self[mask] = values`.
  if (active.size() == 1u && active[0].first == 0 &&
      active[0].second.scalar_type() == at::kBool) {
    const at::Tensor& mask = active[0].second;
    require_gaudi_device(mask, "gaudi::_index_put_impl_ mask", dev);
    TORCH_CHECK(mask.dim() <= self.dim(),
                "gaudi::_index_put_impl_: boolean mask has more dimensions than target");
    for (int64_t d = 0; d < mask.dim(); ++d) {
      TORCH_CHECK(mask.size(d) == self.size(d),
                  "gaudi::_index_put_impl_: boolean mask shape mismatch at dim ", d);
    }
    auto make_expanded_mask = [&]() -> at::Tensor {
      if (mask.dim() == self.dim()) return mask;
      std::vector<int64_t> m_sz(mask.sizes().begin(), mask.sizes().end());
      while (static_cast<int64_t>(m_sz.size()) < self.dim()) m_sz.push_back(1);
      return mask.view(m_sz);
    };
    if (values.numel() == 1) {
      at::Tensor mask_b = make_expanded_mask();
      if (values.device().type() == kGaudiDeviceType) {
        at::Tensor val_c = (values.scalar_type() == self.scalar_type())
            ? values : gaudi_cast_same_device(values, self.scalar_type());
        at::Tensor res = gaudi_where_self(mask_b, val_c.reshape({}), self);
        gaudi_copy_from(res, self, false);
        return self;
      }
      at::Scalar sv = values.item();
      return gaudi_masked_fill_scalar_inplace(self, mask_b, sv);
    }
    // Zero-sync broadcast assignment `self[mask] = tail_vec` (e.g. `span[types == 0] = vec`
    // where values has rank <= self.dim() - mask.dim() and broadcasts directly to trailing dims):
    // executes purely on-device via `where` with zero D2H and full graph-capture safety.
    const int64_t tail_ndim = self.dim() - mask.dim();
    if (tail_ndim > 0 && values.dim() <= tail_ndim) {
      bool bcast_tail = true;
      const int64_t v_nd = values.dim();
      for (int64_t i = 0; i < v_nd; ++i) {
        const int64_t vs = values.size(v_nd - 1 - i);
        const int64_t ss = self.size(self.dim() - 1 - i);
        if (vs != 1 && vs != ss) {
          bcast_tail = false;
          break;
        }
      }
      if (bcast_tail) {
        at::Tensor mask_b = make_expanded_mask();
        at::Tensor val_dev = (values.device().type() == kGaudiDeviceType)
            ? values : values.to(self.device(), self.scalar_type());
        if (val_dev.scalar_type() != self.scalar_type()) {
          val_dev = gaudi_cast_same_device(val_dev, self.scalar_type());
        }
        at::Tensor res = gaudi_where_self(mask_b, val_dev, self);
        gaudi_copy_from(res, self, false);
        return self;
      }
    }
    ScopedContext ctx(dev);
    TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
                "gaudi::_index_put_impl_: non-scalar boolean mask assignment is not supported during capture");
    at::Tensor nz_cpu = at::nonzero(mask.to(at::kCPU).reshape({-1}));
    at::Tensor flat_pos = nz_cpu.select(1, 0).to(self.device(), at::kInt);
    if (flat_pos.numel() == 0) return self;
    c10::List<std::optional<at::Tensor>> pos_indices;
    pos_indices.push_back(flat_pos);
    if (mask.dim() == 1) {
      return gaudi_index_put_impl_(self, pos_indices, values, accumulate, /*unsafe=*/false);
    }
    std::vector<int64_t> flat_shape = {mask.numel()};
    for (int64_t d = mask.dim(); d < self.dim(); ++d) flat_shape.push_back(self.size(d));
    at::Tensor work = self.is_contiguous() ? self : self.contiguous();
    at::Tensor flat_view = work.view(flat_shape);
    gaudi_index_put_impl_(flat_view, pos_indices, values, accumulate, /*unsafe=*/false);
    if (!self.is_contiguous()) {
      gaudi_copy_from(work, self, false);
    }
    return self;
  }

  // Case 2: Row scatter `self[idx] = values` (dim 0 integer index).
  // Supports both contiguous AND row-contiguous strided views (e.g. `buf[idx, :k] = val`
  // or `buf[idx, c0:c1] = val`) directly in hardware with zero staging allocation!
  if (active.size() == 1u && active[0].first == 0) {
    int64_t dst_row_stride64 = 0;
    const int64_t dtype_scale =
        (self.scalar_type() == at::kLong || self.scalar_type() == at::kDouble ||
         self.scalar_type() == at::kComplexFloat) ? 2 :
        (self.scalar_type() == at::kComplexDouble) ? 4 : 1;
    const bool direct_strided =
        try_row_contiguous_stride(self, dst_row_stride64) &&
        (dst_row_stride64 <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / dtype_scale);
    if (direct_strided) {
      const at::Tensor& idx_t = active[0].second;
      require_gaudi_device(idx_t, "gaudi::_index_put_impl_ idx", dev);
      at::Tensor flat_idx = wrap_neg_indices(idx_t.contiguous().view({-1}), self.size(0));
      if (flat_idx.numel() == 0) return self;

      // Zero-temp fast path for `dst[idx] = 0`!
      if (values.numel() == 1 && values.device().is_cpu() && values.item<double>() == 0.0) {
        launch_row_scatter_tensor(dev, std::nullopt, flat_idx, self, /*fill_zero=*/true);
        return self;
      }

      std::vector<int64_t> expected_sz(idx_t.sizes().begin(), idx_t.sizes().end());
      std::vector<int64_t> flat_val_sz = {flat_idx.numel()};
      for (int64_t d = 1; d < self.dim(); ++d) {
        expected_sz.push_back(self.size(d));
        flat_val_sz.push_back(self.size(d));
      }
      at::Tensor val_dev = (values.device().type() == kGaudiDeviceType)
                               ? values
                               : values.to(self.device(), self.scalar_type());
      if (val_dev.scalar_type() != self.scalar_type()) {
        val_dev = gaudi_cast_same_device(val_dev, self.scalar_type());
      }
      at::Tensor val_c = (values.numel() == 1 && values.device().is_cpu())
                             ? at::empty(flat_val_sz, self.options()).fill_(values.item())
                             : val_dev.expand(expected_sz).contiguous().view(flat_val_sz);
      launch_row_scatter_tensor(dev, val_c, flat_idx, self, /*fill_zero=*/false);
      return self;
    }
  }

  if (!self.is_contiguous()) {
    at::Tensor tmp = self.contiguous();
    gaudi_index_put_impl_(tmp, indices, values, accumulate, /*unsafe=*/false);
    gaudi_copy_from(tmp, self, false);
    return self;
  }

  // Case 2b: Single integer index at dim `d > 0` (e.g. `self[:, idx] = values`).
  if (active.size() == 1u && active[0].first > 0) {
    const int64_t d = active[0].first;
    const at::Tensor& idx_t = active[0].second;
    require_gaudi_device(idx_t, "gaudi::_index_put_impl_ idx", dev);
    TORCH_CHECK(idx_t.scalar_type() == at::kInt || idx_t.scalar_type() == at::kLong,
                "gaudi::_index_put_impl_: dim>0 indexing requires integer index");
    at::Tensor flat_idx = wrap_neg_indices(idx_t.contiguous().view({-1}), self.size(d));
    if (flat_idx.numel() == 0) return self;

    int64_t outer = 1;
    for (int64_t i = 0; i < d; ++i) outer *= self.size(i);
    int64_t inner = 1;
    for (int64_t i = d + 1; i < self.dim(); ++i) inner *= self.size(i);
    std::vector<int64_t> expected_sz(self.sizes().begin(), self.sizes().begin() + d);
    for (int64_t s : idx_t.sizes()) expected_sz.push_back(s);
    for (int64_t i = d + 1; i < self.dim(); ++i) {
      expected_sz.push_back(self.size(i));
    }

    const bool fill_zero =
        (values.numel() == 1 && values.device().is_cpu() && values.item<double>() == 0.0);
    if (outer == 1) {
      at::Tensor dst_2d = self.view({self.size(d), inner});
      if (fill_zero) {
        launch_row_scatter_tensor(dev, std::nullopt, flat_idx, dst_2d, /*fill_zero=*/true);
        return self;
      }
      at::Tensor val_dev = (values.device().type() == kGaudiDeviceType)
                               ? values
                               : values.to(self.device(), self.scalar_type());
      if (val_dev.scalar_type() != self.scalar_type()) {
        val_dev = gaudi_cast_same_device(val_dev, self.scalar_type());
      }
      at::Tensor val_2d = (values.numel() == 1 && values.device().is_cpu())
                              ? at::empty({flat_idx.numel(), inner}, self.options()).fill_(values.item())
                              : val_dev.expand(expected_sz).contiguous().view({flat_idx.numel(), inner});
      launch_row_scatter_tensor(dev, val_2d, flat_idx, dst_2d, /*fill_zero=*/false);
      return self;
    }

    // Single-launch 24-core 256B-SIMD axis scatter for outer > 1 (zero host loops!).
    std::vector<int64_t> flat_val_sz = {outer, flat_idx.numel(), inner};
    at::Tensor val_c;
    if (fill_zero) {
      val_c = at::zeros(flat_val_sz, self.options());
    } else {
      at::Tensor val_dev = (values.device().type() == kGaudiDeviceType)
                               ? values
                               : values.to(self.device(), self.scalar_type());
      if (val_dev.scalar_type() != self.scalar_type()) {
        val_dev = gaudi_cast_same_device(val_dev, self.scalar_type());
      }
      val_c = (values.numel() == 1 && values.device().is_cpu())
                  ? at::empty(flat_val_sz, self.options()).fill_(values.item())
                  : val_dev.expand(expected_sz).contiguous().view(flat_val_sz);
      if (val_c.storage().is_alias_of(self.storage())) {
        val_c = val_c.clone();
      }
    }
    const int64_t inner_bytes = inner * static_cast<int64_t>(self.element_size());
    ScopedContext ctx(dev);
    const grt_addr_t sa = resolve_tensor_addr(dev, val_c);
    const grt_addr_t ia = resolve_tensor_addr(dev, flat_idx);
    const grt_addr_t da = resolve_tensor_addr(dev, self);
    {
      PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(val_c)}, {ia, tensor_nbytes(flat_idx)}}, {{da, tensor_nbytes(self)}});
      check_grt(grt_op_scatter_axis(
                    ctx, sa, ia, da,
                    static_cast<uint32_t>(outer), static_cast<uint32_t>(flat_idx.numel()),
                    static_cast<uint32_t>(self.size(d)), static_cast<uint32_t>(inner_bytes),
                    (flat_idx.scalar_type() == at::kLong) ? 1u : 0u, /*check_oob=*/1u),
                "grt_op_scatter_axis");
      prep_op.commit();
    }
    return self;
  }

  // Case 3: 2D pair `self[idx0, idx1] = values` (e.g. `req_to_token[req_idx, pos] = slots`).
  if (active.size() == 2u && active[0].first == 0 && active[1].first == 1 && self.dim() >= 2) {
    const at::Tensor& i0_raw = active[0].second;
    const at::Tensor& i1_raw = active[1].second;
    require_gaudi_device(i0_raw, "gaudi::_index_put_impl_ idx0", dev);
    require_gaudi_device(i1_raw, "gaudi::_index_put_impl_ idx1", dev);
    const auto bsz = at::infer_size(i0_raw.sizes(), i1_raw.sizes());
    at::Tensor flat_idx = flatten_2d_checked_indices(i0_raw, i1_raw, self.size(0), self.size(1));
    if (flat_idx.numel() == 0) return self;
    std::vector<int64_t> flat_dst_sz = {self.size(0) * self.size(1)};
    std::vector<int64_t> expected_sz(bsz.begin(), bsz.end());
    std::vector<int64_t> flat_val_sz = {flat_idx.numel()};
    for (int64_t d = 2; d < self.dim(); ++d) {
      flat_dst_sz.push_back(self.size(d));
      expected_sz.push_back(self.size(d));
      flat_val_sz.push_back(self.size(d));
    }
    at::Tensor flat_dst = self.view(flat_dst_sz);
    if (values.numel() == 1 && values.device().is_cpu() && values.item<double>() == 0.0) {
      launch_row_scatter_tensor(dev, std::nullopt, flat_idx, flat_dst, /*fill_zero=*/true);
      return self;
    }
    at::Tensor val_dev = (values.device().type() == kGaudiDeviceType)
                             ? values
                             : values.to(self.device(), self.scalar_type());
    if (val_dev.scalar_type() != self.scalar_type()) {
      val_dev = gaudi_cast_same_device(val_dev, self.scalar_type());
    }
    at::Tensor val_c = (values.numel() == 1 && values.device().is_cpu())
                           ? at::empty(flat_val_sz, self.options()).fill_(values.item())
                           : val_dev.expand(expected_sz).contiguous().view(flat_val_sz);
    launch_row_scatter_tensor(dev, val_c, flat_idx, flat_dst, /*fill_zero=*/false);
    return self;
  }

  TORCH_CHECK(false, "gaudi::_index_put_impl_: unsupported index pattern");
}

void require_int_index_dtype(const at::Tensor& idx, const char* op_name) {
  TORCH_CHECK(idx.scalar_type() == at::kInt || idx.scalar_type() == at::kLong,
              op_name, ": Expected dtype int32/int64 for index, got ", idx.scalar_type());
}

at::Tensor& gaudi_index_fill_scalar_(at::Tensor& self,
                                     int64_t dim,
                                     const at::Tensor& index,
                                     const at::Scalar& value) {
  const int dev = require_gaudi_device(self, "gaudi::index_fill_");
  require_gaudi_device(index, "gaudi::index_fill_ index", dev);
  TORCH_CHECK(index.dim() <= 1 && index.scalar_type() == at::kLong,
              "index_fill_(): Expected dtype int64 for index, got ", index.scalar_type());
  if (self.numel() == 0 || index.numel() == 0) return self;
  const int64_t d = at::maybe_wrap_dim(dim, self.dim());
  c10::List<std::optional<at::Tensor>> idx_list;
  for (int64_t i = 0; i < d; ++i) idx_list.push_back(std::nullopt);
  idx_list.push_back(index);
  at::Tensor val_t = at::scalar_tensor(
      value, at::TensorOptions().dtype(self.scalar_type()).device(at::kCPU));
  return gaudi_index_put_impl_(self, idx_list, val_t, /*accumulate=*/false, /*unsafe=*/false);
}

at::Tensor& gaudi_index_fill_tensor_(at::Tensor& self,
                                     int64_t dim,
                                     const at::Tensor& index,
                                     const at::Tensor& value) {
  TORCH_CHECK(value.dim() == 0, "gaudi::index_fill_: value must be a 0-dim scalar tensor");
  const int dev = require_gaudi_device(self, "gaudi::index_fill_");
  require_gaudi_device(index, "gaudi::index_fill_ index", dev);
  TORCH_CHECK(index.dim() <= 1 && index.scalar_type() == at::kLong,
              "index_fill_(): Expected dtype int64 for index, got ", index.scalar_type());
  if (self.numel() == 0 || index.numel() == 0) return self;
  const int64_t d = at::maybe_wrap_dim(dim, self.dim());
  c10::List<std::optional<at::Tensor>> idx_list;
  for (int64_t i = 0; i < d; ++i) idx_list.push_back(std::nullopt);
  idx_list.push_back(index);
  return gaudi_index_put_impl_(self, idx_list, value, /*accumulate=*/false, /*unsafe=*/false);
}

at::Tensor gaudi_index_fill_scalar(const at::Tensor& self,
                                   int64_t dim,
                                   const at::Tensor& index,
                                   const at::Scalar& value) {
  at::Tensor out = self.clone();
  return gaudi_index_fill_scalar_(out, dim, index, value);
}

at::Tensor gaudi_index_fill_tensor(const at::Tensor& self,
                                   int64_t dim,
                                   const at::Tensor& index,
                                   const at::Tensor& value) {
  at::Tensor out = self.clone();
  return gaudi_index_fill_tensor_(out, dim, index, value);
}

at::Tensor& gaudi_gather_out(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                             bool /*sparse_grad*/, at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::gather");
  require_gaudi_device(index, "gaudi::gather index", dev);
  require_gaudi_device(out, "gaudi::gather out", dev);
  const int64_t ndim = self.dim();
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(ndim >= 1 && d >= 0 && d < ndim, "gaudi::gather: dim out of range");
  if (out.sizes() != index.sizes()) out.resize_(index.sizes());
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == self.scalar_type(),
              "gaudi::gather: contiguous matching-dtype out required");
  if (out.numel() == 0) return out;
  require_int_index_dtype(index, "gather()");

  if (ndim == 1) {
    return gaudi_index_select_out(self, 0, index, out);
  }
  if (d != ndim - 1) {
    // Direct single-launch 24-TPC block gather when trailing index dims (k > d) are
    // broadcast copies (stride == 0) covering the full trailing inner block of `self`.
    // Eliminates 2x transposes, expanded-index materialization, and intermediate scratch.
    bool trailing_broadcast_match = true;
    int64_t inner = 1;
    for (int64_t k = d + 1; k < ndim; ++k) {
      if (index.size(k) != self.size(k) ||
          (index.size(k) > 1 && index.stride(k) != 0)) {
        trailing_broadcast_match = false;
        break;
      }
      inner *= self.size(k);
    }
    if (trailing_broadcast_match &&
        (index.scalar_type() == at::kInt || index.scalar_type() == at::kLong)) {
      at::Tensor src_view = self;
      int64_t outer = 1;
      for (int64_t k = 0; k < d; ++k) {
        TORCH_CHECK(index.size(k) <= src_view.size(k), "gaudi::gather: index dim exceeds input dim");
        if (index.size(k) < src_view.size(k)) {
          src_view = src_view.narrow(k, 0, index.size(k));
        }
        outer *= index.size(k);
      }
      const int64_t src_dim = src_view.size(d);
      const int64_t out_dim = index.size(d);
      const int64_t inner_bytes = inner * static_cast<int64_t>(self.element_size());
      const uint64_t src_slice_b = static_cast<uint64_t>(src_dim) * static_cast<uint64_t>(inner_bytes);
      const uint64_t dst_slice_b = static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(inner_bytes);
      if (outer <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
          src_dim <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
          out_dim <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
          inner_bytes <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
          src_slice_b <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) &&
          dst_slice_b <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        at::Tensor idx_slice = index;
        for (int64_t k = ndim - 1; k > d; --k) {
          idx_slice = idx_slice.select(k, 0);
        }
        at::Tensor idx_2d = idx_slice.contiguous().view({outer, out_dim});
        at::Tensor src_c = (src_view.is_contiguous() && !src_view.storage().is_alias_of(out.storage()))
            ? src_view
            : src_view.contiguous().clone();
        if (idx_2d.storage().is_alias_of(out.storage())) {
          idx_2d = idx_2d.clone();
        }
        ScopedContext ctx(dev);
        const grt_addr_t sa = resolve_tensor_addr(dev, src_c);
        const grt_addr_t ia = resolve_tensor_addr(dev, idx_2d);
        const grt_addr_t oa = resolve_tensor_addr(dev, out);
        {
          PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src_c)}, {ia, tensor_nbytes(idx_2d)}}, {{oa, tensor_nbytes(out)}});
          check_grt(grt_op_gather_axis_block(
                        ctx, sa, ia, oa,
                        static_cast<uint32_t>(outer), static_cast<uint32_t>(src_dim),
                        static_cast<uint32_t>(out_dim), static_cast<uint32_t>(inner_bytes),
                        (idx_2d.scalar_type() == at::kLong) ? 1u : 0u, /*check_oob=*/1u),
                    "grt_op_gather_axis_block");
          prep_op.commit();
        }
        return out;
      }
    }
    at::Tensor self_m = self.movedim(d, -1);
    at::Tensor idx_m = index.movedim(d, -1);
    at::Tensor tmp = at::empty(idx_m.sizes(), out.options());
    gaudi_gather_out(self_m, ndim - 1, idx_m, false, tmp);
    gaudi_copy_from(tmp.movedim(-1, d), out, false);
    return out;
  }
  at::Tensor src_view = self;
  for (int64_t k = 0; k < ndim - 1; ++k) {
    TORCH_CHECK(index.size(k) <= src_view.size(k), "gaudi::gather: index dim exceeds input dim");
    if (index.size(k) < src_view.size(k)) {
      src_view = src_view.narrow(k, 0, index.size(k));
    }
  }
  if (src_view.scalar_type() == at::kLong) {
    // Exact single-launch full 64-bit gather via gather_axis_block (inner_bytes = 8; zero 32-bit truncation!).
    at::Tensor src_c = (src_view.is_contiguous() && !src_view.storage().is_alias_of(out.storage()))
        ? src_view
        : src_view.contiguous().clone();
    at::Tensor idx_c = (index.is_contiguous() && !index.storage().is_alias_of(out.storage()))
        ? index
        : index.contiguous().clone();
    uint32_t rows = 0u, src_cols = 0u;
    flatten_2d_shape(src_c, rows, src_cols);
    const uint32_t out_cols = static_cast<uint32_t>(idx_c.size(-1));
    ScopedContext ctx(dev);
    const grt_addr_t sa = resolve_tensor_addr(dev, src_c);
    const grt_addr_t ia = resolve_tensor_addr(dev, idx_c);
    const grt_addr_t oa = resolve_tensor_addr(dev, out);
    {
      PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src_c)}, {ia, tensor_nbytes(idx_c)}}, {{oa, tensor_nbytes(out)}});
      check_grt(grt_op_gather_axis_block(
                    ctx, sa, ia, oa, rows, src_cols, out_cols, 8u,
                    (idx_c.scalar_type() == at::kLong) ? 1u : 0u, /*check_oob=*/1u),
                "grt_op_gather_axis_block");
      prep_op.commit();
    }
    return out;
  }
  at::Tensor src = src_view.is_contiguous() ? src_view : src_view.contiguous();
  at::Tensor idx = index.is_contiguous() ? index : index.contiguous();
  uint32_t rows = 0u, src_cols = 0u;
  flatten_2d_shape(src, rows, src_cols);
  const uint32_t out_cols = static_cast<uint32_t>(idx.size(-1));
  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src);
  const grt_addr_t ia = resolve_tensor_addr(dev, idx);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}, {ia, tensor_nbytes(idx)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_gather_dim1(
                  ctx, sa, ia, oa, rows, src_cols, out_cols,
                  to_grt_dtype(src.scalar_type(), "gaudi::gather"),
                  (idx.scalar_type() == at::kLong) ? 1u : 0u, /*check_oob=*/1u),
              "grt_op_gather_dim1");
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_gather(const at::Tensor& self, int64_t dim, const at::Tensor& index, bool sparse_grad) {
  at::Tensor out = at::empty(index.sizes(), self.options());
  return gaudi_gather_out(self, dim, index, sparse_grad, out);
}

at::Tensor& gaudi_index_copy_inplace(at::Tensor& self, int64_t dim,
                                     const at::Tensor& index, const at::Tensor& source) {
  const int dev = require_gaudi_device(self, "gaudi::index_copy_");
  require_gaudi_device(index, "gaudi::index_copy_ index", dev);
  require_gaudi_device(source, "gaudi::index_copy_ source", dev);
  // Strict PyTorch ATen index_copy_ contract: exact dtype, rank, and non-indexed dims.
  TORCH_CHECK(self.scalar_type() == source.scalar_type(),
              "index_copy_(): self and source expected to have the same dtype, but got ",
              self.scalar_type(), " and ", source.scalar_type());
  TORCH_CHECK(self.dim() == source.dim(),
              "index_copy_(): self and source must have the same number of dimensions, got ",
              self.dim(), " and ", source.dim());
  TORCH_CHECK(index.dim() <= 1 && index.scalar_type() == at::kLong,
              "index_copy_(): Expected a long tensor for index, but got ",
              index.scalar_type());

  const int64_t ndim = self.dim();
  if (ndim == 0) {
    TORCH_CHECK(dim == 0 || dim == -1, "index_copy_(): dim out of range for 0D tensor");
    TORCH_CHECK(index.numel() == 1,
                "index_copy_(): Number of indices (", index.numel(), ") should be 1 for 0D tensor");
    ScopedContext ctx(dev);
    if (grt_context_is_capturing(ctx) == 0 && !is_sync_forbidden()) {
      const int64_t v = index.item<int64_t>();
      TORCH_CHECK_INDEX(v == 0, "index_copy_(): index ", v, " is out of bounds for 0D tensor");
    }
    gaudi_copy_from(source, self, false);
    return self;
  }

  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(d >= 0 && d < ndim, "index_copy_(): dim ", dim, " out of range for ", ndim, "D tensor");
  const int64_t idx_len = index.numel();
  TORCH_CHECK(source.size(d) == idx_len,
              "index_copy_(): Number of indices (", idx_len,
              ") should be equal to source.size(dim) (", source.size(d), ")");
  for (int64_t k = 0; k < ndim; ++k) {
    if (k == d) continue;
    TORCH_CHECK(self.size(k) == source.size(k),
                "index_copy_(): source/destination size mismatch at dim ", k,
                " (", source.size(k), " vs ", self.size(k), ")");
  }
  if (idx_len == 0 || self.numel() == 0) return self;

  at::Tensor idx_1d = index.contiguous().view({idx_len});

  if (!self.is_contiguous()) {
    at::Tensor tmp = self.contiguous();
    gaudi_index_copy_inplace(tmp, d, idx_1d, source);
    gaudi_copy_from(tmp, self, false);
    return self;
  }

  at::Tensor src_c = (source.is_contiguous() && !source.storage().is_alias_of(self.storage()))
      ? source
      : source.contiguous().clone();
  if (idx_1d.storage().is_alias_of(self.storage())) {
    idx_1d = idx_1d.clone();
  }

  int64_t outer = 1;
  for (int64_t k = 0; k < d; ++k) outer *= self.size(k);
  int64_t inner = 1;
  for (int64_t k = d + 1; k < ndim; ++k) inner *= self.size(k);
  const int64_t dim_size = self.size(d);
  const int64_t inner_bytes = inner * static_cast<int64_t>(self.element_size());

  // Fast single-launch 24-core row scatter when outer == 1 (supports both int32 & int64 natively
  // with embedded sticky hardware OOB detection -> still 1 TPC launch!).
  if (outer == 1) {
    at::Tensor dst_2d = self.view({dim_size, inner});
    at::Tensor src_2d = src_c.view({idx_len, inner});
    launch_row_scatter_tensor(dev, src_2d, idx_1d, dst_2d, /*fill_zero=*/false, /*check_oob=*/true);
  } else {
    // Single-launch 24-core 256B-SIMD axis scatter for arbitrary dim > 0 (0 host loops!).
    TORCH_CHECK(outer <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                    idx_len <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                    dim_size <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                    inner_bytes <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "index_copy_(): tensor dimensions exceed INT32_MAX");
    ScopedContext ctx(dev);
    const grt_addr_t sa = resolve_tensor_addr(dev, src_c);
    const grt_addr_t ia = resolve_tensor_addr(dev, idx_1d);
    const grt_addr_t da = resolve_tensor_addr(dev, self);
    {
      PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src_c)}, {ia, tensor_nbytes(idx_1d)}}, {{da, tensor_nbytes(self)}});
      check_grt(grt_op_scatter_axis(
                    ctx, sa, ia, da,
                    static_cast<uint32_t>(outer), static_cast<uint32_t>(idx_len),
                    static_cast<uint32_t>(dim_size), static_cast<uint32_t>(inner_bytes),
                    (idx_1d.scalar_type() == at::kLong) ? 1u : 0u, /*check_oob=*/1u),
                "grt_op_scatter_axis");
      prep_op.commit();
    }
  }
  {
    ScopedContext ctx(dev);
    if (grt_context_is_capturing(ctx) == 0 && !is_sync_forbidden()) {
      check_grt(grt_context_check_and_clear_oob(ctx), "index_copy_");
    }
  }
  return self;
}

at::Tensor& gaudi_index_copy_out(const at::Tensor& self, int64_t dim,
                                 const at::Tensor& index, const at::Tensor& source,
                                 at::Tensor& out) {
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  if (self.numel() > 0) gaudi_copy_from(self, out, false);
  return gaudi_index_copy_inplace(out, dim, index, source);
}

at::Tensor gaudi_index_copy(const at::Tensor& self, int64_t dim,
                            const at::Tensor& index, const at::Tensor& source) {
  at::Tensor out = gaudi_clone(self, at::MemoryFormat::Contiguous);
  return gaudi_index_copy_inplace(out, dim, index, source);
}

at::Tensor& gaudi_searchsorted_tensor_out(
    const at::Tensor& sorted_sequence,
    const at::Tensor& self,
    bool out_int32,
    bool right,
    std::optional<c10::string_view> side,
    const std::optional<at::Tensor>& sorter,
    at::Tensor& out) {
  const int dev = require_gaudi_device(sorted_sequence, "gaudi::searchsorted");
  require_gaudi_device(self, "gaudi::searchsorted values", dev);
  require_gaudi_device(out, "gaudi::searchsorted out", dev);
  TORCH_CHECK(sorted_sequence.dim() >= 1, "gaudi::searchsorted: sorted_sequence must be >= 1D");
  bool is_right = right;
  if (side.has_value()) {
    TORCH_CHECK(*side == "left" || *side == "right",
                "gaudi::searchsorted: side must be 'left' or 'right'");
    is_right = (*side == "right");
  }
  (void)out_int32;
  TORCH_CHECK(out.scalar_type() == at::kInt || out.scalar_type() == at::kLong,
              "gaudi::searchsorted: out must be int32 or int64");
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  TORCH_CHECK(out.is_contiguous(), "gaudi::searchsorted: contiguous out required");
  if (out.numel() == 0) return out;

  const int64_t N = sorted_sequence.size(-1);
  if (N == 0) {
    gaudi_zero_(out);
    return out;
  }
  TORCH_CHECK(N <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::searchsorted: sequence length exceeds INT32_MAX");

  at::Tensor seq = sorted_sequence.is_contiguous() ? sorted_sequence : sorted_sequence.contiguous();
  if (sorter.has_value() && sorter->defined()) {
    require_gaudi_device(*sorter, "gaudi::searchsorted sorter", dev);
    seq = (seq.dim() == 1)
        ? gaudi_index_select(seq, 0, *sorter)
        : gaudi_gather(seq, -1, *sorter, /*sparse_grad=*/false);
  }
  at::Tensor q = self.is_contiguous() ? self : self.contiguous();
  at::ScalarType common_st = c10::promoteTypes(seq.scalar_type(), q.scalar_type());
  if (common_st == at::kHalf || common_st == at::kDouble) {
    common_st = at::kFloat;
  } else if (common_st == at::kByte || common_st == at::kChar ||
             common_st == at::kShort || common_st == at::kBool) {
    common_st = at::kInt;
  }
  if (seq.scalar_type() != common_st) seq = gaudi_cast_same_device(seq, common_st);
  if (q.scalar_type() != common_st) q = gaudi_cast_same_device(q, common_st);

  int64_t B = 1;
  int64_t K = 0;
  bool seq_batched = false;
  if (seq.dim() == 1) {
    B = 1;
    K = q.numel();
    seq_batched = false;
  } else {
    TORCH_CHECK(seq.dim() == q.dim(),
                "gaudi::searchsorted: ND sorted_sequence must match values rank");
    for (int64_t d = 0; d < seq.dim() - 1; ++d) {
      TORCH_CHECK(seq.size(d) == q.size(d),
                  "gaudi::searchsorted: leading dim mismatch at dim ", d);
      B *= seq.size(d);
    }
    K = q.size(-1);
    seq_batched = (B > 1);
  }
  TORCH_CHECK(B <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                  K <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::searchsorted: batch/query dim exceeds INT32_MAX");

  const bool data_is_i64 = (common_st == at::kLong);
  const uint32_t dt = data_is_i64
      ? static_cast<uint32_t>(GRT_DTYPE_INT32)
      : to_grt_dtype(common_st, "gaudi::searchsorted");

  const bool aliased = out.storage().is_alias_of(seq.storage()) ||
                       out.storage().is_alias_of(q.storage());
  at::Tensor dst = aliased ? at::empty(out.sizes(), out.options()) : out;

  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, seq);
  const grt_addr_t qa = resolve_tensor_addr(dev, q);
  const grt_addr_t oa = resolve_tensor_addr(dev, dst);
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(seq)}, {qa, tensor_nbytes(q)}}, {{oa, tensor_nbytes(dst)}});
    check_grt(grt_op_searchsorted(
                  ctx, sa, qa, oa,
                  static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                  seq_batched ? 1u : 0u, dt, data_is_i64 ? 1u : 0u,
                  is_right ? 1u : 0u, (out.scalar_type() == at::kLong) ? 1u : 0u),
              "grt_op_searchsorted");
    prep_op.commit();
  }
  if (aliased) {
    gaudi_copy_from(dst, out, false);
  }
  return out;
}

at::Tensor gaudi_searchsorted_tensor(
    const at::Tensor& sorted_sequence,
    const at::Tensor& self,
    bool out_int32,
    bool right,
    std::optional<c10::string_view> side,
    const std::optional<at::Tensor>& sorter) {
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(out_int32 ? at::kInt : at::kLong));
  return gaudi_searchsorted_tensor_out(sorted_sequence, self, out_int32, right, side, sorter, out);
}

at::Tensor& gaudi_searchsorted_scalar_out(
    const at::Tensor& sorted_sequence,
    const at::Scalar& self,
    bool out_int32,
    bool right,
    std::optional<c10::string_view> side,
    const std::optional<at::Tensor>& sorter,
    at::Tensor& out) {
  TORCH_CHECK(sorted_sequence.dim() == 1,
              "gaudi::searchsorted.Scalar: sorted_sequence must be 1D");
  const at::ScalarType q_st = at::result_type(sorted_sequence, self);
  at::Tensor q = at::empty({}, sorted_sequence.options().dtype(q_st));
  gaudi_fill_scalar_(q, self);
  return gaudi_searchsorted_tensor_out(sorted_sequence, q, out_int32, right, side, sorter, out);
}

at::Tensor gaudi_searchsorted_scalar(
    const at::Tensor& sorted_sequence,
    const at::Scalar& self,
    bool out_int32,
    bool right,
    std::optional<c10::string_view> side,
    const std::optional<at::Tensor>& sorter) {
  at::Tensor out = at::empty({}, sorted_sequence.options().dtype(out_int32 ? at::kInt : at::kLong));
  return gaudi_searchsorted_scalar_out(sorted_sequence, self, out_int32, right, side, sorter, out);
}

uint32_t encode_scatter_scalar_bits(at::ScalarType st, const at::Scalar& value) {
  switch (st) {
    case at::kFloat: {
      float f = value.toFloat();
      uint32_t u = 0u;
      std::memcpy(&u, &f, 4);
      return u;
    }
    case at::kBFloat16: {
      c10::BFloat16 bf(value.toFloat());
      return static_cast<uint32_t>(bf.x);
    }
    case at::kHalf: {
      c10::Half h(value.toFloat());
      return static_cast<uint32_t>(h.x);
    }
    case at::kInt: {
      int32_t v = static_cast<int32_t>(value.toLong());
      uint32_t u = 0u;
      std::memcpy(&u, &v, 4);
      return u;
    }
    case at::kBool:
      return value.toBool() ? 1u : 0u;
    case at::kByte:
      return static_cast<uint32_t>(value.toLong() & 0xFF);
    default:
      TORCH_CHECK(false, "gaudi::scatter_: unsupported scalar dtype ", st);
  }
}

at::Tensor& gaudi_scatter_src_inplace(at::Tensor& self, int64_t dim,
                                      const at::Tensor& index, const at::Tensor& src) {
  const int dev = require_gaudi_device(self, "gaudi::scatter_");
  require_gaudi_device(index, "gaudi::scatter_ index", dev);
  require_gaudi_device(src, "gaudi::scatter_ src", dev);
  TORCH_CHECK(self.is_contiguous(), "gaudi::scatter_: contiguous target required");
  const int64_t ndim = self.dim();
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(ndim >= 1 && d >= 0 && d < ndim, "gaudi::scatter_: dim out of range");
  TORCH_CHECK(index.dim() == ndim, "gaudi::scatter_: index must have same ndim as self");
  TORCH_CHECK(src.dim() == ndim, "gaudi::scatter_: src must have same ndim as self");
  TORCH_CHECK(src.scalar_type() == self.scalar_type(),
              "gaudi::scatter_: Expected self.dtype to be equal to src.dtype");
  for (int64_t k = 0; k < ndim; ++k) {
    TORCH_CHECK(src.size(k) >= index.size(k),
                "gaudi::scatter_: src.size(", k, ") must be >= index.size(", k, ")");
    if (k != d) {
      TORCH_CHECK(index.size(k) <= self.size(k),
                  "gaudi::scatter_: index.size(", k, ") must be <= self.size(", k, ")");
    }
  }
  if (index.numel() == 0) return self;
  require_int_index_dtype(index, "scatter_()");
  if (ndim > 1 && d != ndim - 1) {
    at::Tensor self_m = self.movedim(d, -1).contiguous();
    gaudi_scatter_src_inplace(self_m, ndim - 1, index.movedim(d, -1), src.movedim(d, -1));
    gaudi_copy_from(self_m.movedim(-1, d), self, false);
    return self;
  }

  if (ndim == 1) {
    at::Tensor idx_c = index.is_contiguous() ? index : index.contiguous();
    at::Tensor src_sub = (src.size(0) == index.size(0)) ? src : src.narrow(0, 0, index.size(0));
    at::Tensor src_c = src_sub.is_contiguous() ? src_sub : src_sub.contiguous();
    launch_row_scatter_tensor(dev, src_c, idx_c, self, false, /*check_oob=*/true);
    return self;
  }

  // Narrow outer dims of `self` and `src` to match `index` (PyTorch allows index.size(k) <= self.size(k)
  // and src.size(k) >= index.size(k) for all outer dims k != d).
  at::Tensor self_sub = self;
  at::Tensor src_sub = src;
  bool self_needs_copyback = false;
  for (int64_t k = 0; k < ndim - 1; ++k) {
    if (self_sub.size(k) != index.size(k)) {
      self_sub = self_sub.narrow(k, 0, index.size(k));
    }
    if (src_sub.size(k) != index.size(k)) {
      src_sub = src_sub.narrow(k, 0, index.size(k));
    }
  }
  at::Tensor dst_work = self_sub;
  if (!dst_work.is_contiguous()) {
    dst_work = dst_work.contiguous();
    self_needs_copyback = true;
  }
  at::Tensor idx = index.is_contiguous() ? index : index.contiguous();
  at::Tensor s_c = src_sub.is_contiguous() ? src_sub : src_sub.contiguous();
  uint32_t rows = 0u, dst_cols = 0u;
  flatten_2d_shape(dst_work, rows, dst_cols);
  const uint32_t idx_cols = static_cast<uint32_t>(idx.size(-1));
  const uint32_t src_cols = static_cast<uint32_t>(s_c.size(-1));
  const bool data_is_i64 = (self.scalar_type() == at::kLong);
  const uint32_t dt = data_is_i64 ? GRT_DTYPE_INT32
                                  : to_grt_dtype(self.scalar_type(), "gaudi::scatter_");
  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, s_c);
  const grt_addr_t ia = resolve_tensor_addr(dev, idx);
  const grt_addr_t da = resolve_tensor_addr(dev, dst_work);
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(s_c)}, {ia, tensor_nbytes(idx)}}, {{da, tensor_nbytes(dst_work)}});
    check_grt(grt_op_scatter_dim1_v2(
                  ctx, sa, ia, da, rows, idx_cols, src_cols, dst_cols,
                  dt, data_is_i64 ? 1u : 0u,
                  (idx.scalar_type() == at::kLong) ? 1u : 0u,
                  /*fill_scalar=*/0u, 0ull, /*check_oob=*/1u),
              "grt_op_scatter_dim1_v2");
    prep_op.commit();
  }
  if (self_needs_copyback) {
    gaudi_copy_from(dst_work, self_sub, false);
  }
  return self;
}

at::Tensor& gaudi_scatter_value_inplace(at::Tensor& self, int64_t dim,
                                        const at::Tensor& index, const at::Scalar& value) {
  const int dev = require_gaudi_device(self, "gaudi::scatter_.value");
  require_gaudi_device(index, "gaudi::scatter_.value index", dev);
  TORCH_CHECK(self.is_contiguous(), "gaudi::scatter_.value: contiguous target required");
  const int64_t ndim = self.dim();
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(ndim >= 1 && d >= 0 && d < ndim, "gaudi::scatter_.value: dim out of range");
  TORCH_CHECK(index.dim() == ndim, "gaudi::scatter_.value: index must have same ndim as self");
  for (int64_t k = 0; k < ndim; ++k) {
    if (k != d) {
      TORCH_CHECK(index.size(k) <= self.size(k),
                  "gaudi::scatter_.value: index.size(", k, ") must be <= self.size(", k, ")");
    }
  }
  if (index.numel() == 0) return self;
  require_int_index_dtype(index, "scatter_()");
  if (ndim > 1 && d != ndim - 1) {
    at::Tensor self_m = self.movedim(d, -1).contiguous();
    gaudi_scatter_value_inplace(self_m, ndim - 1, index.movedim(d, -1), value);
    gaudi_copy_from(self_m.movedim(-1, d), self, false);
    return self;
  }

  at::Tensor self_sub = self;
  bool self_needs_copyback = false;
  for (int64_t k = 0; k < ndim - 1; ++k) {
    if (self_sub.size(k) != index.size(k)) {
      self_sub = self_sub.narrow(k, 0, index.size(k));
    }
  }
  at::Tensor dst_work = self_sub;
  if (!dst_work.is_contiguous()) {
    dst_work = dst_work.contiguous();
    self_needs_copyback = true;
  }
  at::Tensor idx = index.is_contiguous() ? index : index.contiguous();
  uint32_t rows = 0u, dst_cols = 0u;
  flatten_2d_shape(dst_work, rows, dst_cols);
  const uint32_t idx_cols = static_cast<uint32_t>(idx.size(-1));
  const bool data_is_i64 = (self.scalar_type() == at::kLong);
  const uint32_t dt = data_is_i64 ? GRT_DTYPE_INT32
                                  : to_grt_dtype(self.scalar_type(), "gaudi::scatter_.value");
  uint64_t bits64 = 0ull;
  if (data_is_i64) {
    const int64_t v = value.to<int64_t>();
    std::memcpy(&bits64, &v, sizeof(bits64));
  } else {
    bits64 = static_cast<uint64_t>(encode_scatter_scalar_bits(self.scalar_type(), value));
  }
  ScopedContext ctx(dev);
  const grt_addr_t ia = resolve_tensor_addr(dev, idx);
  const grt_addr_t da = resolve_tensor_addr(dev, dst_work);
  {
    PreparedOpScope prep_op(ctx, {{ia, tensor_nbytes(idx)}}, {{da, tensor_nbytes(dst_work)}});
    check_grt(grt_op_scatter_dim1_v2(
                  ctx, kNullGrtAddr, ia, da, rows, idx_cols, idx_cols, dst_cols,
                  dt, data_is_i64 ? 1u : 0u,
                  (idx.scalar_type() == at::kLong) ? 1u : 0u,
                  /*fill_scalar=*/1u, bits64, /*check_oob=*/1u),
              "grt_op_scatter_dim1_v2");
    prep_op.commit();
  }
  if (self_needs_copyback) {
    gaudi_copy_from(dst_work, self_sub, false);
  }
  return self;
}

at::Tensor gaudi_scatter_src(const at::Tensor& self, int64_t dim,
                             const at::Tensor& index, const at::Tensor& src) {
  at::Tensor out = gaudi_clone(self, at::MemoryFormat::Contiguous);
  return gaudi_scatter_src_inplace(out, dim, index, src);
}
at::Tensor gaudi_scatter_value(const at::Tensor& self, int64_t dim,
                               const at::Tensor& index, const at::Scalar& value) {
  at::Tensor out = gaudi_clone(self, at::MemoryFormat::Contiguous);
  return gaudi_scatter_value_inplace(out, dim, index, value);
}

at::Tensor& gaudi_scatter_add_inplace(at::Tensor& self, int64_t dim,
                                      const at::Tensor& index, const at::Tensor& src) {
  const int dev = require_gaudi_device(self, "gaudi::scatter_add_");
  require_gaudi_device(index, "gaudi::scatter_add_ index", dev);
  require_gaudi_device(src, "gaudi::scatter_add_ src", dev);
  TORCH_CHECK(self.scalar_type() == src.scalar_type(),
              "scatter_add_(): Expected self.dtype to be equal to src.dtype (",
              self.scalar_type(), " vs ", src.scalar_type(), ")");
  const int64_t ndim = self.dim();
  TORCH_CHECK(index.dim() == ndim && src.dim() == ndim,
              "scatter_add_(): self, index, and src must have the same number of dimensions (",
              ndim, ", ", index.dim(), ", ", src.dim(), ")");
  if (ndim == 0) {
    TORCH_CHECK(dim == 0 || dim == -1, "scatter_add_(): dim out of range for 0D tensor");
    return gaudi_add_inplace(self, src, at::Scalar(1));
  }
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(d >= 0 && d < ndim, "scatter_add_(): dim ", dim, " out of range for ", ndim, "D tensor");
  for (int64_t k = 0; k < ndim; ++k) {
    TORCH_CHECK(index.size(k) <= src.size(k),
                "scatter_add_(): index.size(", k, ")=", index.size(k),
                " must be <= src.size(", k, ")=", src.size(k));
    if (k != d) {
      TORCH_CHECK(index.size(k) <= self.size(k),
                  "scatter_add_(): index.size(", k, ")=", index.size(k),
                  " must be <= self.size(", k, ")=", self.size(k));
    }
  }
  if (index.numel() == 0 || self.numel() == 0) return self;
  require_int_index_dtype(index, "scatter_add_()");

  const at::ScalarType st = self.scalar_type();
  const bool data_is_i64 = (st == at::kLong);
  uint32_t data_dt = GRT_DTYPE_FP32;
  if (data_is_i64) {
    data_dt = GRT_DTYPE_INT32;
  } else if (st == at::kFloat) {
    data_dt = GRT_DTYPE_FP32;
  } else if (st == at::kBFloat16) {
    data_dt = GRT_DTYPE_BF16;
  } else if (st == at::kInt) {
    data_dt = GRT_DTYPE_INT32;
  } else {
    TORCH_CHECK(false, "scatter_add_(): unsupported dtype ", st,
                " (supported: float32, bfloat16, int32, int64)");
  }

  at::Tensor dst_sub = self;
  at::Tensor src_sub = src;
  for (int64_t k = 0; k < ndim; ++k) {
    if (src_sub.size(k) > index.size(k)) {
      src_sub = src_sub.narrow(k, 0, index.size(k));
    }
    if (k != d && dst_sub.size(k) > index.size(k)) {
      dst_sub = dst_sub.narrow(k, 0, index.size(k));
    }
  }
  if (!dst_sub.is_contiguous()) {
    at::Tensor tmp = dst_sub.contiguous();
    gaudi_scatter_add_inplace(tmp, d, index, src_sub);
    gaudi_copy_from(tmp, dst_sub, false);
    return self;
  }

  at::Tensor idx_c = (index.is_contiguous() && !index.storage().is_alias_of(dst_sub.storage()))
      ? index
      : index.contiguous().clone();
  at::Tensor src_c = (src_sub.is_contiguous() && !src_sub.storage().is_alias_of(dst_sub.storage()))
      ? src_sub
      : src_sub.contiguous().clone();

  int64_t outer = 1;
  for (int64_t k = 0; k < d; ++k) outer *= dst_sub.size(k);
  int64_t inner = 1;
  for (int64_t k = d + 1; k < ndim; ++k) inner *= dst_sub.size(k);
  const int64_t dst_dim = dst_sub.size(d);
  const int64_t src_dim = idx_c.size(d);
  TORCH_CHECK(outer <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                  dst_dim <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                  src_dim <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                  inner <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "scatter_add_(): tensor dimensions exceed INT32_MAX");

  ScopedContext ctx(dev);
  const grt_addr_t da = resolve_tensor_addr(dev, dst_sub);
  const grt_addr_t ia = resolve_tensor_addr(dev, idx_c);
  const grt_addr_t sa = resolve_tensor_addr(dev, src_c);
  {
    PreparedOpScope prep_op(ctx, {{ia, tensor_nbytes(idx_c)}, {sa, tensor_nbytes(src_c)}}, {{da, tensor_nbytes(dst_sub)}});
    check_grt(grt_op_scatter_add_axis(
                  ctx, da, ia, sa,
                  static_cast<uint32_t>(outer), static_cast<uint32_t>(dst_dim),
                  static_cast<uint32_t>(src_dim), static_cast<uint32_t>(inner),
                  data_dt, data_is_i64 ? 1u : 0u,
                  (idx_c.scalar_type() == at::kLong) ? 1u : 0u, /*check_oob=*/1u),
              "grt_op_scatter_add_axis");
    prep_op.commit();
  }
  return self;
}

at::Tensor& gaudi_scatter_add_out(const at::Tensor& self, int64_t dim,
                                  const at::Tensor& index, const at::Tensor& src,
                                  at::Tensor& out) {
  const bool same_target =
      out.storage().is_alias_of(self.storage()) &&
      out.storage_offset() == self.storage_offset() &&
      out.sizes() == self.sizes() &&
      out.strides() == self.strides() &&
      out.scalar_type() == self.scalar_type();
  if (!same_target) {
    if (out.sizes() != self.sizes()) out.resize_(self.sizes());
    if (self.numel() > 0) gaudi_copy_from(self, out, false);
  }
  return gaudi_scatter_add_inplace(out, dim, index, src);
}

at::Tensor gaudi_scatter_add(const at::Tensor& self, int64_t dim,
                             const at::Tensor& index, const at::Tensor& src) {
  at::Tensor out = gaudi_clone(self, at::MemoryFormat::Contiguous);
  return gaudi_scatter_add_inplace(out, dim, index, src);
}

void launch_scan_last_dim_tensor(int dev,
                                 const at::Tensor& src_contig,
                                 at::Tensor& out_contig,
                                 uint32_t op,
                                 bool exclusive) {
  TORCH_CHECK(src_contig.is_contiguous() && out_contig.is_contiguous(),
              "gaudi::scan_last_dim: contiguous tensors required");
  TORCH_CHECK(src_contig.sizes() == out_contig.sizes() &&
                  src_contig.scalar_type() == out_contig.scalar_type(),
              "gaudi::scan_last_dim: src/out shape or dtype mismatch");
  if (src_contig.numel() == 0) return;

  const at::ScalarType st = src_contig.scalar_type();
  const bool is_i64 = (st == at::kLong);
  uint32_t dt = GRT_DTYPE_FP32;
  if (is_i64) {
    dt = GRT_DTYPE_INT32;
  } else if (st == at::kBool || st == at::kByte) {
    dt = GRT_DTYPE_UINT8;
  } else if (st == at::kInt) {
    dt = GRT_DTYPE_INT32;
  } else if (st == at::kBFloat16) {
    dt = GRT_DTYPE_BF16;
  } else if (st == at::kFloat) {
    dt = GRT_DTYPE_FP32;
  } else {
    TORCH_CHECK(false, "gaudi::scan_last_dim: unsupported dtype ", st);
  }

  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src_contig, rows, cols);
  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src_contig);
  const grt_addr_t oa = resolve_tensor_addr(dev, out_contig);
  size_t sram_bytes = 0u;
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src_contig)}}, {{oa, tensor_nbytes(out_contig)}});
    check_grt(grt_op_scan_last_dim(
                  ctx, sa, oa, rows, cols, dt, is_i64 ? 1u : 0u, op,
                  exclusive ? 1u : 0u, &sram_bytes),
              "grt_op_scan_last_dim");
    prep_op.commit(sram_bytes);
  }
}

at::Tensor& dispatch_scan_along_dim_out(const at::Tensor& self, int64_t dim,
                                        std::optional<at::ScalarType> dtype_opt,
                                        at::Tensor& out,
                                        uint32_t op,
                                        const char* name) {
  const int dev = require_gaudi_device(self, name);
  require_gaudi_device(out, name, dev);
  const int64_t ndim = self.dim();
  const int64_t d = (ndim == 0) ? 0 : ((dim < 0) ? (dim + ndim) : dim);
  TORCH_CHECK(ndim == 0 || (d >= 0 && d < ndim), name, ": dim out of range");
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  if (self.numel() == 0) return out;

  const at::ScalarType target_st = dtype_opt.value_or(out.scalar_type());
  if (ndim == 0 || self.size(d) == 1) {
    at::Tensor src =
        (self.scalar_type() == target_st) ? self : gaudi_cast_same_device(self, target_st);
    gaudi_copy_from(src, out, false);
    return out;
  }

  at::Tensor work_in = (d == ndim - 1) ? self : self.transpose(d, ndim - 1);
  // Upcast FP16 -> FP32 and signed Char -> INT32 for native SIMD scan, then cast back.
  at::ScalarType compute_st = target_st;
  if (compute_st == at::kHalf) compute_st = at::kFloat;
  else if (compute_st == at::kChar || compute_st == at::kShort) compute_st = at::kInt;

  at::Tensor src_c = (work_in.scalar_type() == compute_st)
                         ? (work_in.is_contiguous() ? work_in : work_in.contiguous())
                         : gaudi_cast_same_device(work_in.contiguous(), compute_st);
  const bool can_write_direct =
      (d == ndim - 1) && out.is_contiguous() && (out.scalar_type() == compute_st);
  if (can_write_direct) {
    launch_scan_last_dim_tensor(dev, src_c, out, op, /*exclusive=*/false);
    return out;
  }
  at::Tensor tmp_out = at::empty(src_c.sizes(), src_c.options());
  launch_scan_last_dim_tensor(dev, src_c, tmp_out, op, /*exclusive=*/false);
  at::Tensor res = (compute_st == target_st) ? tmp_out : gaudi_cast_same_device(tmp_out, target_st);
  if (d != ndim - 1) res = res.transpose(d, ndim - 1);
  gaudi_copy_from(res, out, false);
  return out;
}

}  // namespace

void launch_reduce_axis_tensor(int dev,
                               const at::Tensor& src,
                               at::Tensor& out,
                               int64_t dim,
                               uint32_t op) {
  require_gaudi_device(src, "gaudi::reduce_axis src", dev);
  require_gaudi_device(out, "gaudi::reduce_axis out", dev);
  const int64_t ndim = src.dim();
  TORCH_CHECK(ndim >= 1, "gaudi::reduce_axis: input must be at least 1D");
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(d >= 0 && d < ndim, "gaudi::reduce_axis: dim out of range");

  int64_t outer = 1, inner = 1;
  for (int64_t i = 0; i < d; ++i) outer *= src.size(i);
  const int64_t reduce_dim = src.size(d);
  for (int64_t i = d + 1; i < ndim; ++i) inner *= src.size(i);

  TORCH_CHECK(out.numel() == outer * inner,
              "gaudi::reduce_axis: output numel mismatch (got ", out.numel(),
              ", expected ", outer * inner, ")");
  if (src.numel() == 0 || out.numel() == 0) return;

  const at::ScalarType st = src.scalar_type();
  TORCH_CHECK(out.scalar_type() == st, "gaudi::reduce_axis: src/out dtype mismatch");
  const bool is_i64 = (st == at::kLong);
  uint32_t dt = GRT_DTYPE_FP32;
  if (is_i64) {
    dt = GRT_DTYPE_INT32;
  } else if (st == at::kFloat) {
    dt = GRT_DTYPE_FP32;
  } else if (st == at::kBFloat16) {
    dt = GRT_DTYPE_BF16;
  } else if (st == at::kInt) {
    dt = GRT_DTYPE_INT32;
  } else {
    TORCH_CHECK(false, "gaudi::reduce_axis: unsupported dtype ", st,
                " (supported: float32, bfloat16, int32, int64)");
  }

  TORCH_CHECK(outer <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                  reduce_dim <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                  inner <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::reduce_axis: dimension exceeds INT32_MAX");

  at::Tensor src_c = src.is_contiguous() ? src : src.contiguous();
  const bool out_direct = out.is_contiguous() && !out.storage().is_alias_of(src_c.storage());
  at::Tensor dst = out_direct ? out : at::empty(out.sizes(), out.options());

  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src_c);
  const grt_addr_t oa = resolve_tensor_addr(dev, dst);
  size_t sram_bytes = 0u;
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src_c)}}, {{oa, tensor_nbytes(dst)}});
    check_grt(grt_op_reduce_axis(
                  ctx, sa, oa,
                  static_cast<uint32_t>(outer), static_cast<uint32_t>(reduce_dim),
                  static_cast<uint32_t>(inner), dt, is_i64 ? 1u : 0u, op, &sram_bytes),
              "grt_op_reduce_axis");
    prep_op.commit(sram_bytes);
  }

  if (!out_direct) {
    gaudi_copy_from(dst, out, false);
  }
}

namespace {

at::Tensor& gaudi_cumsum_out(const at::Tensor& self, int64_t dim,
                             std::optional<at::ScalarType> dtype_opt, at::Tensor& out) {
  return dispatch_scan_along_dim_out(
      self, dim, dtype_opt, out, GRT_SCAN_SUM, "gaudi::cumsum");
}

at::Tensor gaudi_cumsum(const at::Tensor& self, int64_t dim, std::optional<at::ScalarType> dtype_opt) {
  at::ScalarType out_st = dtype_opt.value_or(
      (self.scalar_type() == at::kBool || self.scalar_type() == at::kByte ||
       self.scalar_type() == at::kInt)
          ? at::kLong
          : self.scalar_type());
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(out_st));
  return gaudi_cumsum_out(self, dim, out_st, out);
}

at::Tensor& gaudi_log1p_out(const at::Tensor& self, at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::log1p");
  require_gaudi_device(out, "gaudi::log1p out", dev);
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  if (self.numel() == 0) return out;
  at::Tensor x = (self.scalar_type() == at::kFloat)
                     ? (self.is_contiguous() ? self : self.contiguous())
                     : gaudi_cast_same_device(self, at::kFloat);
  at::Tensor u = gaudi_add_scalar(x, at::Scalar(1.0), at::Scalar(1));
  at::Tensor d = gaudi_sub_scalar(u, at::Scalar(1.0), at::Scalar(1));
  at::Tensor is_zero = gaudi_eq_scalar(d, at::Scalar(0.0));
  at::Tensor safe_d = gaudi_where_self(is_zero, at::full_like(d, 1.0), d);
  at::Tensor ratio = gaudi_div_tensor(x, safe_d);
  at::Tensor log_u = gaudi_log(u);
  at::Tensor res = gaudi_where_self(is_zero, x, gaudi_mul_tensor(log_u, ratio));
  if (out.scalar_type() != at::kFloat) {
    res = gaudi_cast_same_device(res, out.scalar_type());
  }
  gaudi_copy_from(res, out, false);
  return out;
}

at::Tensor gaudi_log1p(const at::Tensor& self) {
  at::ScalarType st = at::isFloatingType(self.scalar_type()) ? self.scalar_type() : at::kFloat;
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(st));
  return gaudi_log1p_out(self, out);
}

at::Tensor& gaudi_log1p_inplace(at::Tensor& self) {
  return gaudi_log1p_out(self, self);
}

at::Tensor& gaudi_expm1_out(const at::Tensor& self, at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::expm1");
  require_gaudi_device(out, "gaudi::expm1 out", dev);
  if (out.sizes() != self.sizes()) out.resize_(self.sizes());
  if (self.numel() == 0) return out;
  at::Tensor x = (self.scalar_type() == at::kFloat)
                     ? (self.is_contiguous() ? self : self.contiguous())
                     : gaudi_cast_same_device(self, at::kFloat);
  at::Tensor ax = gaudi_abs(x);
  at::Tensor small = gaudi_lt_scalar(ax, at::Scalar(1e-3));
  at::Tensor t1 = gaudi_add_scalar(gaudi_mul_scalar(x, at::Scalar(1.0 / 6.0)), at::Scalar(0.5), at::Scalar(1));
  at::Tensor t2 = gaudi_add_scalar(gaudi_mul_tensor(x, t1), at::Scalar(1.0), at::Scalar(1));
  at::Tensor poly = gaudi_mul_tensor(x, t2);
  at::Tensor exact = gaudi_sub_scalar(gaudi_exp(x), at::Scalar(1.0), at::Scalar(1));
  at::Tensor res = gaudi_where_self(small, poly, exact);
  if (out.scalar_type() != at::kFloat) {
    res = gaudi_cast_same_device(res, out.scalar_type());
  }
  gaudi_copy_from(res, out, false);
  return out;
}

at::Tensor gaudi_expm1(const at::Tensor& self) {
  at::ScalarType st = at::isFloatingType(self.scalar_type()) ? self.scalar_type() : at::kFloat;
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(st));
  return gaudi_expm1_out(self, out);
}

at::Tensor& gaudi_expm1_inplace(at::Tensor& self) {
  return gaudi_expm1_out(self, self);
}

at::Tensor& gaudi_cumprod_out(const at::Tensor& self, int64_t dim,
                              std::optional<at::ScalarType> dtype_opt, at::Tensor& out) {
  return dispatch_scan_along_dim_out(
      self, dim, dtype_opt, out, GRT_SCAN_PROD, "gaudi::cumprod");
}

at::Tensor gaudi_cumprod(const at::Tensor& self, int64_t dim, std::optional<at::ScalarType> dtype_opt) {
  at::ScalarType out_st = dtype_opt.value_or(
      (self.scalar_type() == at::kBool || self.scalar_type() == at::kByte ||
       self.scalar_type() == at::kInt)
          ? at::kLong
          : self.scalar_type());
  at::Tensor out = at::empty(self.sizes(), self.options().dtype(out_st));
  return gaudi_cumprod_out(self, dim, out_st, out);
}

void gaudi_cummax_helper(const at::Tensor& self, at::Tensor& values, at::Tensor& indices, int64_t dim) {
  const int dev = require_gaudi_device(self, "gaudi::cummax");
  require_gaudi_device(values, "gaudi::cummax values", dev);
  require_gaudi_device(indices, "gaudi::cummax indices", dev);
  const int64_t ndim = self.dim();
  if (self.numel() == 0) return;
  if (ndim == 0) {
    gaudi_copy_from(self, values, false);
    gaudi_fill_scalar_(indices, at::Scalar(0));
    return;
  }
  const int64_t d = at::maybe_wrap_dim(dim, ndim);
  if (d != ndim - 1 || !values.is_contiguous() || !indices.is_contiguous()) {
    at::Tensor s_m = self.movedim(d, -1).contiguous();
    at::Tensor v_m = at::empty(s_m.sizes(), values.options());
    at::Tensor i_m = at::empty(s_m.sizes(), indices.options());
    gaudi_cummax_helper(s_m, v_m, i_m, ndim - 1);
    gaudi_copy_from(v_m.movedim(-1, d), values, false);
    gaudi_copy_from(i_m.movedim(-1, d), indices, false);
    return;
  }
  const auto st = self.scalar_type();
  if (st != at::kInt && st != at::kFloat && st != at::kBFloat16) {
    const at::ScalarType work_st =
        c10::isIntegralType(st, /*includeBool=*/true) ? at::kInt : at::kFloat;
    at::Tensor s_w = gaudi_cast_same_device(self, work_st);
    at::Tensor v_w = at::empty(self.sizes(), self.options().dtype(work_st));
    gaudi_cummax_helper(s_w, v_w, indices, d);
    gaudi_copy_from(gaudi_cast_same_device(v_w, values.scalar_type()), values, false);
    return;
  }
  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src, rows, cols);
  at::Tensor idx_i32 = (indices.scalar_type() == at::kInt)
      ? indices : at::empty(src.sizes(), src.options().dtype(at::kInt));
  {
    ScopedContext ctx(dev);
    const grt_addr_t sa = resolve_tensor_addr(dev, src);
    const grt_addr_t va = resolve_tensor_addr(dev, values);
    const grt_addr_t ia = resolve_tensor_addr(dev, idx_i32);
    {
      PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}}, {{va, tensor_nbytes(values)}, {ia, tensor_nbytes(idx_i32)}});
      check_grt(grt_op_cummax_last_dim(
                    ctx, sa, va, ia, rows, cols, to_grt_dtype(st, "gaudi::cummax")),
                "grt_op_cummax_last_dim");
      prep_op.commit();
    }
  }
  if (indices.scalar_type() != at::kInt) {
    gaudi_copy_from(cast_i32_to_i64_device(idx_i32), indices, false);
  }
}

at::Tensor gaudi_flip(const at::Tensor& self, at::IntArrayRef dims) {
  const int dev = require_gaudi_device(self, "gaudi::flip");
  if (self.numel() == 0 || dims.empty()) {
    return gaudi_clone(self, at::MemoryFormat::Contiguous);
  }
  const int64_t ndim = self.dim();
  std::vector<bool> flip_dim(static_cast<size_t>(ndim), false);
  for (int64_t raw_d : dims) {
    const int64_t d = at::maybe_wrap_dim(raw_d, ndim);
    TORCH_CHECK(!flip_dim[static_cast<size_t>(d)],
                "gaudi::flip: dimension ", d, " appears multiple times");
    flip_dim[static_cast<size_t>(d)] = true;
  }
  at::Tensor cur = self;
  const auto i32_opts = self.options().dtype(at::kInt);
  for (int64_t d = 0; d < ndim; ++d) {
    if (!flip_dim[static_cast<size_t>(d)]) continue;
    const int64_t len = cur.size(d);
    if (len <= 1) continue;
    at::Tensor seq = at::arange(0, len, i32_opts);
    at::Tensor max_v = at::empty({len}, i32_opts);
    gaudi_fill_scalar_(max_v, at::Scalar(len - 1));
    at::Tensor rev_idx = gaudi_sub_tensor(max_v, seq, at::Scalar(1));
    cur = gaudi_index_select(cur, d, rev_idx);
  }
  if (cur.is_same(self)) {
    return gaudi_clone(self, at::MemoryFormat::Contiguous);
  }
  (void)dev;
  return cur;
}

at::Tensor& gaudi_flip_out(const at::Tensor& self, at::IntArrayRef dims, at::Tensor& out) {
  at::Tensor res = gaudi_flip(self, dims);
  if (out.sizes() != res.sizes()) out.resize_(res.sizes());
  gaudi_copy_from(res, out, false);
  return out;
}

std::tuple<at::Tensor&, at::Tensor&> gaudi_topk_values(
    const at::Tensor& self, int64_t k, int64_t dim, bool largest, bool sorted,
    at::Tensor& values, at::Tensor& indices) {
  const int dev = require_gaudi_device(self, "gaudi::topk");
  require_gaudi_device(values, "gaudi::topk values", dev);
  require_gaudi_device(indices, "gaudi::topk indices", dev);
  const int64_t ndim = self.dim();
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(ndim >= 1 && d == ndim - 1, "gaudi::topk: currently supports dim=-1");
  TORCH_CHECK(k >= 0 && k <= self.size(-1), "gaudi::topk: k=", k, " out of [0, ", self.size(-1), "]");

  std::vector<int64_t> out_sizes(self.sizes().begin(), self.sizes().end());
  out_sizes.back() = k;
  if (values.sizes() != out_sizes) values.resize_(out_sizes);
  if (indices.sizes() != out_sizes) indices.resize_(out_sizes);
  TORCH_CHECK(values.is_contiguous() && indices.is_contiguous() &&
                  values.scalar_type() == self.scalar_type() &&
                  indices.scalar_type() == at::kLong,
              "gaudi::topk: contiguous matching-dtype values and int64 indices required");
  if (values.numel() == 0) return {values, indices};

  at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const bool need_f32_cast = (src.scalar_type() != at::kBFloat16 && src.scalar_type() != at::kFloat);
  at::Tensor src_w = need_f32_cast ? gaudi_cast_same_device(src, at::kFloat) : src;
  at::Tensor val_w = need_f32_cast ? at::empty(out_sizes, src.options().dtype(at::kFloat)) : values;
  at::Tensor idx_i32 = at::empty(out_sizes, indices.options().dtype(at::kInt));

  uint32_t rows = 0u, cols = 0u;
  flatten_2d_shape(src_w, rows, cols);
  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src_w);
  const grt_addr_t va = resolve_tensor_addr(dev, val_w);
  const grt_addr_t ia = resolve_tensor_addr(dev, idx_i32);
  size_t workspace = 0u;
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src_w)}}, {{va, tensor_nbytes(val_w)}, {ia, tensor_nbytes(idx_i32)}});
    check_grt(grt_op_row_topk(
                  ctx, sa, va, ia, rows, cols, static_cast<uint32_t>(k),
                  to_grt_dtype(src_w.scalar_type(), "gaudi::topk"),
                  largest ? 1u : 0u, sorted ? 1u : 0u, &workspace),
              "grt_op_row_topk");
    prep_op.commit(workspace);
  }

  if (need_f32_cast) {
    gaudi_cast_same_device_into(val_w, values);
  }
  cast_index_width_into(idx_i32, indices);
  return {values, indices};
}

std::tuple<at::Tensor, at::Tensor> gaudi_topk(
    const at::Tensor& self, int64_t k, int64_t dim, bool largest, bool sorted) {
  std::vector<int64_t> out_sizes(self.sizes().begin(), self.sizes().end());
  if (!out_sizes.empty()) out_sizes.back() = k;
  at::Tensor values = at::empty(out_sizes, self.options());
  at::Tensor indices = at::empty(out_sizes, self.options().dtype(at::kLong));
  gaudi_topk_values(self, k, dim, largest, sorted, values, indices);
  return {values, indices};
}

std::tuple<at::Tensor&, at::Tensor&> gaudi_sort_values(
    const at::Tensor& self, int64_t dim, bool descending,
    at::Tensor& values, at::Tensor& indices) {
  const int64_t ndim = self.dim();
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(ndim >= 1 && d == ndim - 1, "gaudi::sort: currently supports dim=-1");
  return gaudi_topk_values(self, self.size(-1), d, /*largest=*/descending, /*sorted=*/true,
                           values, indices);
}

std::tuple<at::Tensor, at::Tensor> gaudi_sort(const at::Tensor& self, int64_t dim, bool descending) {
  at::Tensor values = at::empty(self.sizes(), self.options());
  at::Tensor indices = at::empty(self.sizes(), self.options().dtype(at::kLong));
  gaudi_sort_values(self, dim, descending, values, indices);
  return {values, indices};
}

std::tuple<at::Tensor&, at::Tensor&> gaudi_sort_values_stable(
    const at::Tensor& self, std::optional<bool> /*stable*/, int64_t dim, bool descending,
    at::Tensor& values, at::Tensor& indices) {
  // GaudiRT row_topk(sorted=true) orders ties strictly by ascending original column index.
  return gaudi_sort_values(self, dim, descending, values, indices);
}

std::tuple<at::Tensor, at::Tensor> gaudi_sort_stable(
    const at::Tensor& self, std::optional<bool> /*stable*/, int64_t dim, bool descending) {
  return gaudi_sort(self, dim, descending);
}

std::tuple<at::Tensor, at::Tensor> gaudi_max_dim(const at::Tensor& self, int64_t dim, bool keepdim) {
  const int64_t d = (dim < 0) ? (dim + self.dim()) : dim;
  TORCH_CHECK(self.dim() >= 1 && d == self.dim() - 1, "gaudi::max.dim: currently supports dim=-1");
  auto [vals, idxs] = gaudi_topk(self, 1, d, /*largest=*/true, /*sorted=*/true);
  if (!keepdim) {
    vals = vals.squeeze(d);
    idxs = idxs.squeeze(d);
  }
  return {vals, idxs};
}

std::tuple<at::Tensor, at::Tensor> gaudi_min_dim(const at::Tensor& self, int64_t dim, bool keepdim) {
  const int64_t d = (dim < 0) ? (dim + self.dim()) : dim;
  TORCH_CHECK(self.dim() >= 1 && d == self.dim() - 1, "gaudi::min.dim: currently supports dim=-1");
  auto [vals, idxs] = gaudi_topk(self, 1, d, /*largest=*/false, /*sorted=*/true);
  if (!keepdim) {
    vals = vals.squeeze(d);
    idxs = idxs.squeeze(d);
  }
  return {vals, idxs};
}

// -----------------------------------------------------------------------------
// Tier 1 Arange, Cat, Embedding & MME GEMM / BMM / AddMM
// -----------------------------------------------------------------------------

void gaudi_record_stream(at::Tensor& self, c10::Stream s) {
  const int dev = require_gaudi_device(self, "gaudi::record_stream");
  if (s.id() != 0 && self.storage().data() != nullptr) {
    mark_block_deferred_free(dev, reinterpret_cast<uint64_t>(self.storage().data()));
  }
}

at::Tensor& gaudi_arange_start_out(const at::Scalar& start,
                                   const at::Scalar& end,
                                   const at::Scalar& step,
                                   at::Tensor& out) {
  const int dev = require_gaudi_device(out, "gaudi::arange");
  ScopedContext ctx(dev);
  const auto st = out.scalar_type();
  if (st == at::kLong || st == at::kInt) {
    const bool wide = st == at::kLong;
    const int64_t stride = step.toLong();
    TORCH_CHECK(stride != 0, "gaudi::arange: integer step must be nonzero");
    const int64_t count = wide
        ? at::native::compute_arange_size<int64_t>(start, end, step)
        : at::native::compute_arange_size<int32_t>(start, end, step);
    TORCH_CHECK(count <= (std::numeric_limits<int32_t>::max() >> wide),
                "gaudi::arange: output exceeds the TPC word dimension");
    if (out.dim() != 1 || out.numel() != count) out.resize_({count});
    if (count == 0) return out;
    auto target = out.is_contiguous() ? out : at::empty({count}, out.options());
    const grt_addr_t oa = resolve_tensor_addr(dev, target);
    {
      PreparedOpScope prep_op(ctx, {}, {{oa, tensor_nbytes(target)}});
      check_grt(grt_op_integer_arange(
                    ctx, oa, static_cast<uint32_t>(count),
                    start.toLong(), stride, wide ? 1u : 0u),
                "grt_op_integer_arange");
      prep_op.commit();
    }
    if (!target.is_same(out)) gaudi_copy_from(target, out, false);
    return out;
  }
  at::Tensor cpu_t = at::arange(start, end, step, out.options().device(at::kCPU));
  if (out.sizes() != cpu_t.sizes()) {
    out.resize_(cpu_t.sizes());
  }
  TORCH_CHECK(out.is_contiguous(), "gaudi::arange: output tensor must be contiguous");
  const int64_t n = cpu_t.numel();
  if (n == 0) {
    return out;
  }
  if (grt_context_is_capturing(ctx) == 0) {
    gaudi_copy_from(cpu_t, out, false);
    return out;
  }

  // Capture-safe on-device arange (zero H2D copy):
  // fill(step) -> exclusive cumsum -> add(start).
  if (n == 1) {
    return gaudi_fill_scalar_(out, start);
  }
  if (st == at::kHalf) {
    at::Tensor f32 = at::empty({n}, out.options().dtype(at::kFloat));
    gaudi_arange_start_out(start, end, step, f32);
    gaudi_copy_from(gaudi_cast_same_device(f32, at::kHalf), out, false);
    return out;
  }
  TORCH_CHECK(st == at::kFloat || st == at::kBFloat16,
              "gaudi::arange: captured arange unsupported dtype ", st);
  TORCH_CHECK(n <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::arange: length exceeds INT32_MAX");
  at::Tensor tmp = at::empty({n}, out.options());
  gaudi_fill_scalar_(tmp, step);
  const grt_addr_t ta = resolve_tensor_addr(dev, tmp);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{ta, tensor_nbytes(tmp)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_cumsum_last_dim(
                  ctx, ta, oa, 1u, static_cast<uint32_t>(n),
                  to_grt_dtype(st, "gaudi::arange"), /*exclusive=*/1u),
              "grt_op_cumsum_last_dim");
    prep_op.commit();
  }
  if (start.toDouble() != 0.0) {
    gaudi_add_scalar_inplace(out, start, at::Scalar(1));
  }
  return out;
}

at::Tensor& gaudi_linspace_out(const at::Scalar& start,
                               const at::Scalar& end,
                               int64_t steps,
                               at::Tensor& out) {
  const int dev = require_gaudi_device(out, "gaudi::linspace");
  TORCH_CHECK(steps >= 0, "gaudi::linspace: number of steps must be non-negative");
  ScopedContext ctx(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              "gaudi::linspace: host-initialized linspace is not supported during torch.gaudi.graph capture");
  at::Tensor cpu_t = at::linspace(start, end, steps, out.options().device(at::kCPU));
  if (out.sizes() != cpu_t.sizes()) {
    out.resize_(cpu_t.sizes());
  }
  TORCH_CHECK(out.is_contiguous(), "gaudi::linspace: output tensor must be contiguous");
  if (cpu_t.numel() > 0) {
    gaudi_copy_from(cpu_t, out, false);
  }
  return out;
}

at::Tensor gaudi_unfold(const at::Tensor& self, int64_t dimension, int64_t size, int64_t step) {
  require_gaudi_device(self, "gaudi::unfold");
  const int64_t ndim = self.dim();
  const int64_t dim = at::maybe_wrap_dim(dimension, ndim);
  const int64_t max_size = (ndim == 0) ? 1 : self.size(dim);
  TORCH_CHECK(size >= 0 && size <= max_size,
              "gaudi::unfold: maximum size for tensor at dimension ", dim, " is ", max_size,
              " but size is ", size);
  TORCH_CHECK(step > 0, "gaudi::unfold: step is ", step, " but must be > 0");

  std::vector<int64_t> new_sizes(static_cast<size_t>(ndim + 1));
  std::vector<int64_t> new_strides(static_cast<size_t>(ndim + 1));
  for (int64_t d = 0; d < ndim; ++d) {
    new_sizes[static_cast<size_t>(d)] = self.size(d);
    new_strides[static_cast<size_t>(d)] = self.stride(d);
  }
  const int64_t dim_stride = (ndim == 0) ? 1 : self.stride(dim);
  new_sizes[static_cast<size_t>(dim)] = (max_size - size) / step + 1;
  new_strides[static_cast<size_t>(dim)] = step * dim_stride;
  new_sizes[static_cast<size_t>(ndim)] = size;
  new_strides[static_cast<size_t>(ndim)] = dim_stride;
  return self.as_strided(new_sizes, new_strides, self.storage_offset());
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gaudi_native_layer_norm(
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    double eps) {
  const int dev = require_gaudi_device(input, "gaudi::native_layer_norm");
  const int64_t k = static_cast<int64_t>(normalized_shape.size());
  TORCH_CHECK(k >= 1 && input.dim() >= k,
              "gaudi::native_layer_norm: invalid normalized_shape for input dim ", input.dim());
  const int64_t outer_ndim = input.dim() - k;
  int64_t M = 1;
  std::vector<int64_t> stat_shape;
  stat_shape.reserve(static_cast<size_t>(input.dim()));
  for (int64_t i = 0; i < outer_ndim; ++i) {
    M *= input.size(i);
    stat_shape.push_back(input.size(i));
  }
  int64_t N = 1;
  for (int64_t i = 0; i < k; ++i) {
    TORCH_CHECK(input.size(outer_ndim + i) == normalized_shape[static_cast<size_t>(i)],
                "gaudi::native_layer_norm: trailing input shape mismatch with normalized_shape");
    N *= normalized_shape[static_cast<size_t>(i)];
    stat_shape.push_back(1);
  }
  const at::ScalarType stat_dtype =
      (input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kHalf)
          ? at::kFloat
          : input.scalar_type();
  if (M == 0 || N == 0) {
    return {
        at::empty(input.sizes(), input.options()),
        at::empty(stat_shape, input.options().dtype(stat_dtype)),
        at::empty(stat_shape, input.options().dtype(stat_dtype)),
    };
  }

  at::Tensor x2 = input.contiguous().view({M, N});
  at::Tensor xf = (x2.scalar_type() == at::kFloat) ? x2 : gaudi_cast_same_device(x2, at::kFloat);
  at::Tensor mean = gaudi_mean_dim(xf, at::OptionalIntArrayRef({-1}), /*keepdim=*/true, std::nullopt);
  at::Tensor diff = gaudi_sub_tensor(xf, mean, at::Scalar(1));
  at::Tensor var =
      gaudi_mean_dim(gaudi_mul_tensor(diff, diff), at::OptionalIntArrayRef({-1}), /*keepdim=*/true, std::nullopt);
  at::Tensor rstd = gaudi_rsqrt(gaudi_add_scalar(var, at::Scalar(eps), at::Scalar(1)));
  at::Tensor y = gaudi_mul_tensor(diff, rstd);

  if (weight.has_value() && weight->defined()) {
    require_gaudi_device(*weight, "gaudi::native_layer_norm weight", dev);
    TORCH_CHECK(weight->numel() == N, "gaudi::native_layer_norm: weight numel mismatch");
    at::Tensor wf = weight->contiguous().view({1, N});
    if (wf.scalar_type() != at::kFloat) wf = gaudi_cast_same_device(wf, at::kFloat);
    y = gaudi_mul_tensor(y, wf);
  }
  if (bias.has_value() && bias->defined()) {
    require_gaudi_device(*bias, "gaudi::native_layer_norm bias", dev);
    TORCH_CHECK(bias->numel() == N, "gaudi::native_layer_norm: bias numel mismatch");
    at::Tensor bf = bias->contiguous().view({1, N});
    if (bf.scalar_type() != at::kFloat) bf = gaudi_cast_same_device(bf, at::kFloat);
    y = gaudi_add_tensor(y, bf, at::Scalar(1));
  }
  if (y.scalar_type() != input.scalar_type()) {
    y = gaudi_cast_same_device(y, input.scalar_type());
  }
  at::Tensor mean_out = (mean.scalar_type() == stat_dtype) ? mean : gaudi_cast_same_device(mean, stat_dtype);
  at::Tensor rstd_out = (rstd.scalar_type() == stat_dtype) ? rstd : gaudi_cast_same_device(rstd, stat_dtype);
  return {y.view(input.sizes()), mean_out.view(stat_shape), rstd_out.view(stat_shape)};
}

at::Tensor& gaudi_cat_out(const at::ITensorListRef& tensors_ref, int64_t dim, at::Tensor& out) {
  auto tensors = tensors_ref.materialize();
  TORCH_CHECK(!tensors.empty(), "gaudi::cat: expected non-empty list of tensors");
  const int dev = require_gaudi_device(out, "gaudi::cat out");
  const at::Tensor* ref = nullptr;
  for (const at::Tensor& t : tensors) {
    require_gaudi_device(t, "gaudi::cat input", dev);
    if (!(t.dim() == 1 && t.size(0) == 0)) {
      ref = &t;
      break;
    }
  }
  if (ref == nullptr) ref = &tensors[0].get();
  const int64_t ndim = ref->dim();
  TORCH_CHECK(ndim >= 1, "gaudi::cat: zero-dimensional tensor cannot be concatenated");
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(d >= 0 && d < ndim, "gaudi::cat: dim ", dim, " out of range for ndim ", ndim);

  int64_t total_cat = 0;
  for (const at::Tensor& t : tensors) {
    if (t.dim() == 1 && t.size(0) == 0 && ndim != 1) continue;
    TORCH_CHECK(t.dim() == ndim, "gaudi::cat: all non-empty inputs must share dim");
    for (int64_t i = 0; i < ndim; ++i) {
      if (i != d) {
        TORCH_CHECK(t.size(i) == ref->size(i), "gaudi::cat: non-cat dimension mismatch");
      }
    }
    total_cat += t.size(d);
  }
  std::vector<int64_t> out_sizes(ref->sizes().begin(), ref->sizes().end());
  out_sizes[static_cast<size_t>(d)] = total_cat;
  if (out.sizes() != out_sizes) out.resize_(out_sizes);
  TORCH_CHECK(out.is_contiguous(), "gaudi::cat: out must be contiguous");
  if (out.numel() == 0) return out;

  const at::ScalarType dst_st = out.scalar_type();
  int64_t outer = 1;
  for (int64_t i = 0; i < d; ++i) outer *= ref->size(i);
  int64_t inner_elems = 1;
  for (int64_t i = d + 1; i < ndim; ++i) inner_elems *= ref->size(i);
  const int64_t eb = static_cast<int64_t>(out.element_size());
  const int64_t inner_bytes = inner_elems * eb;
  const uint64_t dst_stride = static_cast<uint64_t>(total_cat) * static_cast<uint64_t>(inner_bytes);

  ScopedContext ctx(dev);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<at::Tensor> materialized;
  std::vector<TensorSpan> reads;
  reads.reserve(tensors.size());

  struct CatSlice {
    grt_addr_t ta{};
    size_t t_bytes = 0u;
    int64_t row_bytes = 0;
    int64_t dst_off = 0;
    bool skip_same_fixed = false;
  };
  std::vector<CatSlice> slices;
  slices.reserve(tensors.size());

  // Pass 1: materialize casts/contiguous views and validate bounds BEFORE preparing/submitting
  // the cat EDMA batch (avoids nesting PreparedOpScope with cast/contiguous ops).
  int64_t cat_off = 0;
  for (const at::Tensor& t_raw : tensors) {
    if (t_raw.dim() == 1 && t_raw.size(0) == 0 && ndim != 1) continue;
    const int64_t seg = t_raw.size(d);
    if (seg == 0) continue;
    at::Tensor t = t_raw;
    if (t.scalar_type() != dst_st) {
      t = gaudi_cast_same_device(t, dst_st);
      materialized.push_back(t);
    }
    if (!t.is_contiguous()) {
      t = t.contiguous();
      materialized.push_back(t);
    }
    const grt_addr_t ta = resolve_tensor_addr(dev, t);
    const size_t t_bytes = tensor_nbytes(t);
    const int64_t row_bytes = seg * inner_bytes;
    const int64_t dst_off = cat_off * inner_bytes;
    if (outer != 1) {
      TORCH_CHECK(row_bytes <= std::numeric_limits<int32_t>::max() &&
                      outer <= std::numeric_limits<int32_t>::max(),
                  "gaudi::cat: 2D EDMA span exceeds INT32_MAX");
    }
    const bool same_fixed = (outer == 1 && oa.patch_id == 0u && ta.patch_id == 0u &&
                             (oa.addr + static_cast<uint64_t>(dst_off)) == ta.addr);
    reads.push_back({ta, t_bytes});
    slices.push_back(CatSlice{ta, t_bytes, row_bytes, dst_off, same_fixed});
    cat_off += seg;
  }

  // Pass 2: prepare retention once for all slices, emit all EDMA copies, then commit.
  {
    PreparedOpScope prep_op(ctx, reads, {{oa, tensor_nbytes(out)}});
    for (const CatSlice& sl : slices) {
      if (outer == 1) {
        if (!sl.skip_same_fixed) {
          check_grt(grt_stream_edma_copy(ctx, grt_addr_offset(oa, sl.dst_off), sl.ta, sl.t_bytes),
                    "grt_stream_edma_copy");
        }
      } else {
        grt_edma_copy_2d_params_t ep{};
        ep.dst = grt_addr_offset(oa, sl.dst_off);
        ep.src = sl.ta;
        ep.row_bytes = static_cast<uint32_t>(sl.row_bytes);
        ep.rows = static_cast<uint32_t>(outer);
        ep.dst_stride = static_cast<uint32_t>(dst_stride);
        ep.src_stride = static_cast<uint32_t>(sl.row_bytes);
        check_grt(grt_stream_edma_copy_2d(ctx, &ep), "grt_stream_edma_copy_2d");
      }
    }
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_cat(const at::ITensorListRef& tensors_ref, int64_t dim) {
  auto tensors = tensors_ref.materialize();
  TORCH_CHECK(!tensors.empty(), "gaudi::cat: expected non-empty list of tensors");
  const at::Tensor* ref = nullptr;
  at::ScalarType promoted = tensors[0].get().scalar_type();
  for (const at::Tensor& t : tensors) {
    promoted = c10::promoteTypes(promoted, t.scalar_type());
    if (ref == nullptr && !(t.dim() == 1 && t.size(0) == 0)) ref = &t;
  }
  if (ref == nullptr) ref = &tensors[0].get();
  const int64_t ndim = ref->dim();
  TORCH_CHECK(ndim >= 1, "gaudi::cat: zero-dimensional tensor cannot be concatenated");
  const int64_t d = (dim < 0) ? (dim + ndim) : dim;
  TORCH_CHECK(d >= 0 && d < ndim, "gaudi::cat: dim out of range");
  int64_t total_cat = 0;
  for (const at::Tensor& t : tensors) {
    if (t.dim() == 1 && t.size(0) == 0 && ndim != 1) continue;
    total_cat += t.size(d);
  }
  std::vector<int64_t> out_sizes(ref->sizes().begin(), ref->sizes().end());
  out_sizes[static_cast<size_t>(d)] = total_cat;
  at::Tensor out = at::empty(out_sizes, ref->options().dtype(promoted));
  return gaudi_cat_out(tensors_ref, dim, out);
}

at::Tensor& gaudi_im2col_out(const at::Tensor& self,
                             at::IntArrayRef kernel_size,
                             at::IntArrayRef dilation,
                             at::IntArrayRef padding,
                             at::IntArrayRef stride,
                             at::Tensor& out) {
  const int dev = require_gaudi_device(self, "gaudi::im2col");
  require_gaudi_device(out, "gaudi::im2col out", dev);
  TORCH_CHECK(self.dim() == 3 || self.dim() == 4,
              "gaudi::im2col: expected 3D or 4D input tensor, got ", self.dim(), "D");
  TORCH_CHECK(kernel_size.size() == 2 && dilation.size() == 2 &&
                  padding.size() == 2 && stride.size() == 2,
              "gaudi::im2col: kernel_size, dilation, padding, stride must have length 2");
  const int64_t kH = kernel_size[0], kW = kernel_size[1];
  const int64_t dH = dilation[0], dW = dilation[1];
  const int64_t pH = padding[0], pW = padding[1];
  const int64_t sH = stride[0], sW = stride[1];
  TORCH_CHECK(kH > 0 && kW > 0 && dH > 0 && dW > 0 && pH >= 0 && pW >= 0 && sH > 0 && sW > 0,
              "gaudi::im2col: invalid kernel_size/dilation/padding/stride");

  const bool batched = (self.dim() == 4);
  const int64_t N = batched ? self.size(0) : 1;
  const int64_t C = batched ? self.size(1) : self.size(0);
  const int64_t H = batched ? self.size(2) : self.size(1);
  const int64_t W = batched ? self.size(3) : self.size(2);
  const int64_t Hp = H + 2 * pH;
  const int64_t Wp = W + 2 * pW;
  const int64_t h_num = Hp - dH * (kH - 1) - 1;
  const int64_t w_num = Wp - dW * (kW - 1) - 1;
  TORCH_CHECK(h_num >= 0 && w_num >= 0,
              "gaudi::im2col: calculated output spatial size is non-positive");
  const int64_t outH = h_num / sH + 1;
  const int64_t outW = w_num / sW + 1;

  if (batched) {
    const std::array<int64_t, 3> out_sz{N, C * kH * kW, outH * outW};
    if (out.sizes() != out_sz) out.resize_(out_sz);
  } else {
    const std::array<int64_t, 2> out_sz{C * kH * kW, outH * outW};
    if (out.sizes() != out_sz) out.resize_(out_sz);
  }
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == self.scalar_type(),
              "gaudi::im2col: contiguous matching-dtype output tensor required");
  if (out.numel() == 0) return out;

  at::Tensor src = (self.is_contiguous() && !self.storage().is_alias_of(out.storage()))
      ? self : self.contiguous().clone();
  src = src.view({N, C, H, W});
  if (pW > 0) {
    at::Tensor pad_w = at::zeros({N, C, H, pW}, src.options());
    std::vector<at::Tensor> parts{pad_w, src, pad_w};
    src = gaudi_cat(parts, 3);
  }
  if (pH > 0) {
    at::Tensor pad_h = at::zeros({N, C, pH, Wp}, src.options());
    std::vector<at::Tensor> parts{pad_h, src, pad_h};
    src = gaudi_cat(parts, 2);
  }
  TORCH_CHECK(Hp * Wp <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                  kH * kW * outH * outW <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::im2col: spatial size exceeds INT32_MAX");

  const auto idx_opts = src.options().dtype(at::kInt);
  at::Tensor kh_t = gaudi_mul_scalar(at::arange(0, kH, idx_opts), at::Scalar(dH * Wp)).view({kH, 1, 1, 1});
  at::Tensor kw_t = gaudi_mul_scalar(at::arange(0, kW, idx_opts), at::Scalar(dW)).view({1, kW, 1, 1});
  at::Tensor oh_t = gaudi_mul_scalar(at::arange(0, outH, idx_opts), at::Scalar(sH * Wp)).view({1, 1, outH, 1});
  at::Tensor ow_t = gaudi_mul_scalar(at::arange(0, outW, idx_opts), at::Scalar(sW)).view({1, 1, 1, outW});
  at::Tensor idx_1d = gaudi_add_tensor(
      gaudi_add_tensor(kh_t, kw_t, at::Scalar(1)),
      gaudi_add_tensor(oh_t, ow_t, at::Scalar(1)),
      at::Scalar(1)).reshape({-1});

  at::Tensor flat_out = out.view({N * C, kH * kW * outH * outW});
  gaudi_index_select_out(src.view({N * C, Hp * Wp}), /*dim=*/1, idx_1d, flat_out);
  return out;
}

at::Tensor gaudi_im2col(const at::Tensor& self,
                        at::IntArrayRef kernel_size,
                        at::IntArrayRef dilation,
                        at::IntArrayRef padding,
                        at::IntArrayRef stride) {
  at::Tensor out = at::empty({0}, self.options());
  return gaudi_im2col_out(self, kernel_size, dilation, padding, stride, out);
}

at::Tensor gaudi_roll(const at::Tensor& self, at::IntArrayRef shifts, at::IntArrayRef dims) {
  require_gaudi_device(self, "gaudi::roll");
  if (self.numel() == 0 || shifts.empty()) {
    return self.clone();
  }
  if (dims.empty()) {
    TORCH_CHECK(shifts.size() == 1,
                "gaudi::roll: shifts must have size 1 when dims is empty");
    return gaudi_roll(self.reshape({-1}), shifts, {0}).reshape(self.sizes());
  }
  TORCH_CHECK(shifts.size() == dims.size(),
              "gaudi::roll: shifts and dims must have the same length");
  at::Tensor cur = self;
  bool copied = false;
  for (size_t i = 0; i < shifts.size(); ++i) {
    const int64_t d = at::maybe_wrap_dim(dims[i], cur.dim());
    const int64_t sz = cur.size(d);
    if (sz <= 1) continue;
    int64_t sh = shifts[i] % sz;
    if (sh < 0) sh += sz;
    if (sh == 0) continue;
    const int64_t split = sz - sh;
    at::Tensor tail = cur.slice(d, split, sz);
    at::Tensor head = cur.slice(d, 0, split);
    std::array<at::Tensor, 2> parts = {tail, head};
    cur = gaudi_cat(parts, d);
    copied = true;
  }
  return copied ? cur : cur.clone();
}

// ============================================================================
// Dynamic-Output Eager Utility Ops & Random Sampling Ops (non-capture only)
// ============================================================================

std::tuple<at::Tensor, at::Tensor, at::Tensor> gaudi_unique2(
    const at::Tensor& self, bool sorted, bool return_inverse, bool return_counts) {
  const int dev = require_gaudi_device(self, "gaudi::_unique2");
  ScopedContext ctx(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              "gaudi::_unique2: dynamic output shape is not supported during torch.gaudi.graph capture");
  auto [u_cpu, inv_cpu, cnt_cpu] = at::_unique2(self.to(at::kCPU), sorted, return_inverse, return_counts);
  return std::make_tuple(
      u_cpu.to(self.device()),
      return_inverse ? inv_cpu.to(self.device()) : at::empty({0}, self.options().dtype(at::kLong)),
      return_counts ? cnt_cpu.to(self.device()) : at::empty({0}, self.options().dtype(at::kLong)));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gaudi_unique_consecutive(
    const at::Tensor& self, bool return_inverse, bool return_counts, std::optional<int64_t> dim) {
  const int dev = require_gaudi_device(self, "gaudi::unique_consecutive");
  ScopedContext ctx(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              "gaudi::unique_consecutive: dynamic output shape is not supported during torch.gaudi.graph capture");
  auto [u_cpu, inv_cpu, cnt_cpu] =
      at::unique_consecutive(self.to(at::kCPU), return_inverse, return_counts, dim);
  return std::make_tuple(
      u_cpu.to(self.device()),
      return_inverse ? inv_cpu.to(self.device()) : at::empty({0}, self.options().dtype(at::kLong)),
      return_counts ? cnt_cpu.to(self.device()) : at::empty({0}, self.options().dtype(at::kLong)));
}

at::Tensor gaudi_repeat_interleave_tensor(const at::Tensor& repeats,
                                          std::optional<int64_t> output_size) {
  const int dev = require_gaudi_device(repeats, "gaudi::repeat_interleave");
  TORCH_CHECK(repeats.dim() == 1,
              "gaudi::repeat_interleave.Tensor: repeats must be a 1D tensor");
  const auto st = repeats.scalar_type();
  TORCH_CHECK(st == at::kInt || st == at::kLong,
              "gaudi::repeat_interleave.Tensor: repeats must be int32 or int64");
  const int64_t n = repeats.numel();
  if (n == 0) {
    if (output_size.has_value()) {
      TORCH_CHECK(*output_size == 0,
                  "gaudi::repeat_interleave.Tensor: output_size must be 0 for empty repeats");
    }
    return at::empty({0}, repeats.options());
  }
  const at::Tensor cum_ends =
      at::cumsum(st == at::kLong ? repeats : repeats.to(at::kLong), 0, at::kLong);
  int64_t total = 0;
  if (output_size.has_value()) {
    total = *output_size;
    TORCH_CHECK(total >= 0,
                "gaudi::repeat_interleave.Tensor: output_size must be non-negative");
  } else {
    ScopedContext ctx(dev);
    TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
                "gaudi::repeat_interleave.Tensor: dynamic output shape (output_size=None) "
                "is not supported during torch.gaudi.graph capture");
    total = cum_ends.narrow(0, n - 1, 1).to(at::kCPU).item<int64_t>();
    TORCH_CHECK(total >= 0,
                "gaudi::repeat_interleave.Tensor: repeats sum must be non-negative");
  }
  if (total == 0) {
    return at::empty({0}, repeats.options());
  }
  const at::Tensor pos = at::arange(total, repeats.options().dtype(at::kLong));
  const bool out_i32 = (st == at::kInt);
  return gaudi_searchsorted_tensor(
      cum_ends, pos, /*out_int32=*/out_i32, /*right=*/true, std::nullopt, std::nullopt);
}

at::Tensor gaudi_nonzero(const at::Tensor& self) {
  const int dev = require_gaudi_device(self, "gaudi::nonzero");
  ScopedContext ctx(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              "gaudi::nonzero: dynamic output shape is not supported during torch.gaudi.graph capture");
  return at::nonzero(self.to(at::kCPU)).to(self.device());
}

at::Tensor& gaudi_isin_tensor_tensor_out(const at::Tensor& elements,
                                         const at::Tensor& test_elements,
                                         bool assume_unique,
                                         bool invert,
                                         at::Tensor& out) {
  const int dev = require_gaudi_device(elements, "gaudi::isin");
  require_gaudi_device(test_elements, "gaudi::isin test_elements", dev);
  require_gaudi_device(out, "gaudi::isin out", dev);
  if (out.sizes() != elements.sizes()) out.resize_(elements.sizes());
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBool,
              "gaudi::isin: out must be contiguous bool");
  if (elements.numel() == 0) return out;
  if (test_elements.numel() == 0) {
    gaudi_fill_scalar_(out, at::Scalar(invert));
    return out;
  }
  ScopedContext ctx(dev);
  if (grt_context_is_capturing(ctx) != 0) {
    TORCH_CHECK(test_elements.numel() <= 64,
                "gaudi::isin: test_elements.numel() > 64 not supported during capture");
    at::Tensor e = elements.contiguous().view({-1, 1});
    at::Tensor t = test_elements.contiguous().view({1, -1});
    at::Tensor eq = gaudi_eq_tensor(e, t);
    at::Tensor matched = gaudi_any_dim(eq, /*dim=*/-1, /*keepdim=*/false);
    if (invert) matched = gaudi_logical_not(matched);
    gaudi_copy_from(matched.view(elements.sizes()), out, false);
    return out;
  }
  at::Tensor out_cpu = at::empty(elements.sizes(), out.options().device(at::kCPU));
  at::isin_out(out_cpu, elements.to(at::kCPU), test_elements.to(at::kCPU), assume_unique, invert);
  gaudi_copy_from(out_cpu, out, false);
  return out;
}

at::Tensor gaudi_isin_tensor_tensor(const at::Tensor& elements,
                                    const at::Tensor& test_elements,
                                    bool assume_unique,
                                    bool invert) {
  at::Tensor out = at::empty(elements.sizes(), elements.options().dtype(at::kBool));
  return gaudi_isin_tensor_tensor_out(elements, test_elements, assume_unique, invert, out);
}

at::Tensor& gaudi_masked_scatter_(at::Tensor& self, const at::Tensor& mask, const at::Tensor& source) {
  const int dev = require_gaudi_device(self, "gaudi::masked_scatter_");
  require_gaudi_device(mask, "gaudi::masked_scatter_ mask", dev);
  require_gaudi_device(source, "gaudi::masked_scatter_ source", dev);
  TORCH_CHECK(mask.scalar_type() == at::kBool, "gaudi::masked_scatter_: mask must be bool");
  if (self.numel() == 0) return self;

  at::Tensor src_c = (source.scalar_type() == self.scalar_type())
                         ? (source.is_contiguous() ? source : source.contiguous())
                         : gaudi_cast_same_device(source.is_contiguous() ? source : source.contiguous(),
                                                  self.scalar_type());

  // Fast on-device row-scatter path for `[T, H]` masked by broadcast `[T, 1]` -> `[T, H]`
  // (e.g. multimodal vision embedding replacement in VLM prefill).
  if (self.dim() == 2 && self.is_contiguous() && mask.dim() == 2 &&
      mask.size(0) == self.size(0) &&
      (mask.size(1) == 1 || (mask.size(1) == self.size(1) && mask.stride(1) == 0))) {
    at::Tensor row_mask = mask.select(1, 0);
    at::Tensor rows_i64 = gaudi_nonzero(row_mask).view({-1});
    const int64_t m = rows_i64.numel();
    if (m == 0) return self;
    const int64_t h = self.size(1);
    TORCH_CHECK(src_c.numel() >= m * h,
                "gaudi::masked_scatter_: source has fewer elements than true mask positions");
    at::Tensor rows_i32 = gaudi_cast_same_device(rows_i64, at::kInt);
    at::Tensor src_rows = src_c.view({-1}).narrow(0, 0, m * h).view({m, h});
    launch_row_scatter_tensor(dev, src_rows, rows_i32, self, /*fill_zero=*/false);
    return self;
  }

  at::Tensor mask_b = mask.expand(self.sizes()).contiguous().view({-1});
  at::Tensor idx_i64 = gaudi_nonzero(mask_b).view({-1});
  const int64_t k = idx_i64.numel();
  if (k == 0) return self;
  TORCH_CHECK(src_c.numel() >= k,
              "gaudi::masked_scatter_: source has fewer elements than true mask positions");
  at::Tensor idx_i32 = gaudi_cast_same_device(idx_i64, at::kInt);
  at::Tensor src_flat = src_c.view({-1}).narrow(0, 0, k);
  if (self.is_contiguous()) {
    at::Tensor self_flat = self.view({-1});
    launch_row_scatter_tensor(dev, src_flat, idx_i32, self_flat, /*fill_zero=*/false);
  } else {
    at::Tensor tmp = self.contiguous();
    at::Tensor tmp_flat = tmp.view({-1});
    launch_row_scatter_tensor(dev, src_flat, idx_i32, tmp_flat, /*fill_zero=*/false);
    gaudi_copy_from(tmp, self, false);
  }
  return self;
}

at::Tensor gaudi_masked_scatter(const at::Tensor& self, const at::Tensor& mask, const at::Tensor& source) {
  at::Tensor out = gaudi_clone(self, std::nullopt);
  return gaudi_masked_scatter_(out, mask, source);
}

at::Tensor& gaudi_uniform_(at::Tensor& self, double from, double to,
                           std::optional<at::Generator> generator) {
  const int dev = require_gaudi_device(self, "gaudi::uniform_");
  ScopedContext ctx(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              "gaudi::uniform_: host RNG is not supported during torch.gaudi.graph capture");
  if (self.numel() == 0) return self;
  at::Tensor cpu_t = at::empty(self.sizes(), self.options().device(at::kCPU));
  cpu_t.uniform_(from, to, generator);
  gaudi_copy_from(cpu_t, self, false);
  return self;
}

at::Tensor& gaudi_exponential_(at::Tensor& self, double lambd,
                               std::optional<at::Generator> generator) {
  const int dev = require_gaudi_device(self, "gaudi::exponential_");
  ScopedContext ctx(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              "gaudi::exponential_: host RNG is not supported during torch.gaudi.graph capture");
  if (self.numel() == 0) return self;
  at::Tensor cpu_t = at::empty(self.sizes(), self.options().device(at::kCPU));
  cpu_t.exponential_(lambd, generator);
  gaudi_copy_from(cpu_t, self, false);
  return self;
}

at::Tensor gaudi_multinomial(const at::Tensor& self, int64_t num_samples, bool replacement,
                             std::optional<at::Generator> generator) {
  const int dev = require_gaudi_device(self, "gaudi::multinomial");
  ScopedContext ctx(dev);
  TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
              "gaudi::multinomial: host RNG is not supported during torch.gaudi.graph capture");
  at::Tensor cpu_p = self.to(at::kCPU, at::kFloat);
  at::Tensor out_cpu = at::multinomial(cpu_p, num_samples, replacement, generator);
  return out_cpu.to(self.device());
}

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
  TORCH_CHECK(indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong,
              "gaudi::embedding: indices must be int32 or int64");
  at::Tensor idx_c = indices.is_contiguous() ? indices : indices.contiguous();

  std::vector<int64_t> out_sizes(idx_c.sizes().begin(), idx_c.sizes().end());
  out_sizes.push_back(weight.size(1));
  at::Tensor out = at::empty(out_sizes, weight.options());
  const int64_t num_tokens = idx_c.numel();
  if (num_tokens == 0) return out;

  const uint32_t vocab_size = static_cast<uint32_t>(weight.size(0));
  const uint32_t hidden_dim = static_cast<uint32_t>(weight.size(1));
  const bool is_i64 = (idx_c.scalar_type() == at::kLong);

  ScopedContext ctx(dev);
  const grt_addr_t wa = resolve_tensor_addr(dev, weight);
  const grt_addr_t ia = resolve_tensor_addr(dev, idx_c);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  {
    PreparedOpScope prep_op(ctx, {{wa, tensor_nbytes(weight)}, {ia, tensor_nbytes(idx_c)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_embedding(
                  ctx, wa, ia, oa,
                  static_cast<uint32_t>(num_tokens), vocab_size, hidden_dim,
                  is_i64 ? 1u : 0u, /*check_oob=*/1u),
              "grt_op_embedding");
    prep_op.commit();
  }
  return out;
}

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

  if (batch == 0u || M == 0u || N == 0u) return;
  if (K == 0u) {
    if (!accumulate) out.zero_();
    return;
  }

  // Normalize A, B, and out to hardware MME layouts (zero-copy when already compliant):
  //   A   : unit inner stride (row-major, eff_lda >= K)
  //   B   : unit inner stride (row-major) OR unit row stride (trans_b=true, col-major)
  //   out : unit inner stride (row-major, eff_ldc >= N)
  const bool a_ok = (K <= 1u || a.stride(col_d) == 1) &&
                    (M <= 1u || a.stride(row_d) >= static_cast<int64_t>(K)) &&
                    (!is_3d || batch <= 1u || a.stride(0) >= 0);
  if (!a_ok) {
    at::Tensor a_c = a.contiguous();
    launch_gaudi_gemm(a_c, b, out, accumulate, op_name);
    return;
  }
  const bool b_row_ok = (N <= 1u || b.stride(col_d) == 1) &&
                        (K <= 1u || b.stride(row_d) >= static_cast<int64_t>(N)) &&
                        (!is_3d || batch <= 1u || b.stride(0) >= 0);
  const bool b_col_ok = (K <= 1u || b.stride(row_d) == 1) &&
                        (N <= 1u || b.stride(col_d) >= static_cast<int64_t>(K)) &&
                        (!is_3d || batch <= 1u || b.stride(0) >= 0);
  if (!b_row_ok && !b_col_ok) {
    at::Tensor b_c = b.contiguous();
    launch_gaudi_gemm(a, b_c, out, accumulate, op_name);
    return;
  }
  const bool out_ok = (N <= 1u || out.stride(col_d) == 1) &&
                      (M <= 1u || out.stride(row_d) >= static_cast<int64_t>(N)) &&
                      (!is_3d || batch <= 1u || out.stride(0) >= 0);
  if (!out_ok) {
    at::Tensor out_c = accumulate ? out.contiguous() : at::empty(out.sizes(), out.options());
    launch_gaudi_gemm(a, b, out_c, accumulate, op_name);
    gaudi_copy_from(out_c, out, false);
    return;
  }

  const bool trans_b = !b_row_ok;
  const uint32_t lda = (M <= 1u) ? K : static_cast<uint32_t>(a.stride(row_d));
  const uint32_t ldb = trans_b
      ? ((N <= 1u) ? K : static_cast<uint32_t>(b.stride(col_d)))
      : ((K <= 1u) ? N : static_cast<uint32_t>(b.stride(row_d)));
  const uint32_t ldc = (M <= 1u) ? N : static_cast<uint32_t>(out.stride(row_d));

  // Gaudi2 MME systolic CD granularity is 8 elements (BF16/FP16) or 16 elements (FP8).
  // For arbitrary unaligned K (e.g. TP-sharded ViT MLP intermediate sizes such as 4304/4=1076),
  // zero-pad K up to the next hardware CD boundary via 5xEDMA (bit-exact, 0-overhead for aligned K).
  const uint32_t k_align =
      (a.scalar_type() == at::kFloat8_e4m3fn || a.scalar_type() == at::kFloat8_e5m2) ? 16u : 8u;
  if ((K % k_align) != 0u) {
    const int64_t k_pad = static_cast<int64_t>(((K + k_align - 1u) / k_align) * k_align);
    at::Tensor a_pad = is_3d
        ? at::empty({static_cast<int64_t>(batch), static_cast<int64_t>(M), k_pad}, a.options())
        : at::empty({static_cast<int64_t>(M), k_pad}, a.options());
    a_pad.zero_();
    gaudi_copy_from(a, a_pad.narrow(col_d, 0, static_cast<int64_t>(K)), false);

    at::Tensor b_pad_view;
    if (trans_b) {
      at::Tensor bt_pad = is_3d
          ? at::empty({static_cast<int64_t>(batch), static_cast<int64_t>(N), k_pad}, b.options())
          : at::empty({static_cast<int64_t>(N), k_pad}, b.options());
      bt_pad.zero_();
      gaudi_copy_from(b.transpose(row_d, col_d),
                      bt_pad.narrow(col_d, 0, static_cast<int64_t>(K)), false);
      b_pad_view = bt_pad.transpose(row_d, col_d);
    } else {
      at::Tensor b_pad = is_3d
          ? at::empty({static_cast<int64_t>(batch), k_pad, static_cast<int64_t>(N)}, b.options())
          : at::empty({k_pad, static_cast<int64_t>(N)}, b.options());
      b_pad.zero_();
      gaudi_copy_from(b, b_pad.narrow(row_d, 0, static_cast<int64_t>(K)), false);
      b_pad_view = b_pad;
    }
    launch_gaudi_gemm(a_pad, b_pad_view, out, accumulate, op_name);
    return;
  }

  // Gaudi2 MME natively executes BF16/FP16/FP8 inputs with FP32 accumulation & output.
  // For FP32 inputs (e.g. SDPA math / ViT / general PyTorch FP32 matmul), decompose into
  // a 2-term BF16 residual split (A = A_hi + A_lo, B = B_hi + B_lo) and accumulate 3 MME
  // passes into FP32 output (~16-bit mantissa precision, >TF32, 100% MME hardware, Eager & Capture).
  if (a.scalar_type() == at::kFloat) {
    auto split_bf16 = [](const at::Tensor& t) -> std::pair<at::Tensor, at::Tensor> {
      at::Tensor tc = t.is_contiguous() ? t : t.contiguous();
      at::Tensor hi = gaudi_cast_same_device(tc, at::kBFloat16);
      at::Tensor hi_f32 = gaudi_cast_same_device(hi, at::kFloat);
      at::Tensor lo = gaudi_cast_same_device(gaudi_sub_tensor(tc, hi_f32, at::Scalar(1)), at::kBFloat16);
      return {hi, lo};
    };
    auto [a_hi, a_lo] = split_bf16(a);
    at::Tensor b_hi, b_lo;
    if (trans_b) {
      auto [bt_hi, bt_lo] = split_bf16(b.transpose(row_d, col_d));
      b_hi = bt_hi.transpose(row_d, col_d);
      b_lo = bt_lo.transpose(row_d, col_d);
    } else {
      std::tie(b_hi, b_lo) = split_bf16(b);
    }
    launch_gaudi_gemm(a_hi, b_hi, out, accumulate, op_name);
    launch_gaudi_gemm(a_hi, b_lo, out, /*accumulate=*/true, op_name);
    launch_gaudi_gemm(a_lo, b_hi, out, /*accumulate=*/true, op_name);
    return;
  }

  ScopedContext ctx(dev);
  const grt_addr_t a_addr = resolve_tensor_addr(dev, a);
  const grt_addr_t b_addr = resolve_tensor_addr(dev, b);
  const grt_addr_t c_addr = resolve_tensor_addr(dev, out);

  grt_gemm_params_t gp{};
  gp.addr_a = a_addr;
  gp.addr_b = b_addr;
  gp.addr_c = c_addr;
  gp.M = M;
  gp.N = N;
  gp.K = K;
  gp.dtype_in = to_grt_dtype(a.scalar_type(), op_name);
  gp.dtype_out = to_grt_dtype(out.scalar_type(), op_name);
  gp.trans_b = trans_b ? 1u : 0u;
  gp.accumulate = accumulate ? 1u : 0u;
  gp.batch = batch;
  gp.lda = (lda == K) ? 0u : lda;
  gp.ldb = (ldb == (trans_b ? K : N)) ? 0u : ldb;
  gp.ldc = (ldc == N) ? 0u : ldc;
  if (is_3d) {
    gp.stride_a = a.stride(0);
    gp.stride_b = b.stride(0);
    gp.stride_c = out.stride(0);
  } else {
    gp.stride_a = -1;
    gp.stride_b = -1;
    gp.stride_c = -1;
  }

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
  {
    PreparedOpScope prep_op(ctx, {{a_addr, a_bytes}, {b_addr, b_bytes}}, {{c_addr, c_bytes}});
    check_grt(grt_stream_gemm(ctx, &gp), "grt_stream_gemm");
    prep_op.commit();
  }
}

at::Tensor& gaudi_mm_out(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  launch_gaudi_gemm(self, mat2, out, /*accumulate=*/false, "gaudi::mm");
  return out;
}
at::Tensor gaudi_mm(const at::Tensor& self, const at::Tensor& mat2) {
  at::Tensor out = at::empty({self.size(0), mat2.size(1)}, self.options());
  return gaudi_mm_out(self, mat2, out);
}
at::Tensor& gaudi_mm_dtype_out(const at::Tensor& self, const at::Tensor& mat2,
                               at::ScalarType out_dtype, at::Tensor& out) {
  TORCH_CHECK(out.scalar_type() == out_dtype,
              "gaudi::mm.dtype_out: out.dtype (", out.scalar_type(),
              ") must match out_dtype (", out_dtype, ")");
  const std::array<int64_t, 2> expected_sizes = {self.size(0), mat2.size(1)};
  if (out.sizes() != expected_sizes) out.resize_(expected_sizes);
  launch_gaudi_gemm(self, mat2, out, /*accumulate=*/false, "gaudi::mm.dtype");
  return out;
}
at::Tensor gaudi_mm_dtype(const at::Tensor& self, const at::Tensor& mat2,
                          at::ScalarType out_dtype) {
  at::Tensor out = at::empty({self.size(0), mat2.size(1)}, self.options().dtype(out_dtype));
  return gaudi_mm_dtype_out(self, mat2, out_dtype, out);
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
  TORCH_CHECK(self.dim() == 1 && self.size(0) == mat2.size(1) && self.is_contiguous(),
              "gaudi::addmm: self must be [M, N] or 1D bias [N]");
  const int dev = require_gaudi_device(mat1, "addmm");
  require_gaudi_device(self, "addmm bias", dev);
  ScopedContext ctx(dev);
  at::Tensor tmp = at::empty({mat1.size(0), mat2.size(1)}, out.options());
  launch_gaudi_gemm(mat1, mat2, tmp, /*accumulate=*/false, "gaudi::addmm");
  const grt_addr_t t_addr = resolve_tensor_addr(dev, tmp);
  const grt_addr_t b_addr = resolve_tensor_addr(dev, self);
  const grt_addr_t o_addr = resolve_tensor_addr(dev, out);
  const auto dt = to_grt_dtype(out.scalar_type(), "gaudi::addmm");
  const auto bdt = to_grt_dtype(self.scalar_type(), "gaudi::addmm");
  {
    PreparedOpScope prep_op(ctx, {{t_addr, tensor_nbytes(tmp)}, {b_addr, tensor_nbytes(self)}}, {{o_addr, tensor_nbytes(out)}});
    check_grt(grt_op_bias_scale_residual_epilogue(
                  ctx, t_addr, kNullGrtAddr, kNullGrtAddr, b_addr, kNullGrtAddr, o_addr,
                  static_cast<uint32_t>(out.size(0)), static_cast<uint32_t>(out.size(1)),
                  dt, dt, bdt),
              "grt_op_bias_scale_residual_epilogue");
    prep_op.commit();
  }
  return out;
}

at::Tensor gaudi_addmm(const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
                       const at::Scalar& beta, const at::Scalar& alpha) {
  at::Tensor out = at::empty({mat1.size(0), mat2.size(1)}, mat1.options());
  return gaudi_addmm_out(self, mat1, mat2, beta, alpha, out);
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  // Core Storage, Allocation, Resize, Copy, Clone, Repeat, Fill
  m.impl("empty.memory_format", TORCH_FN(gaudi_empty_memory_format));
  m.impl("empty_strided", TORCH_FN(gaudi_empty_strided));
  m.impl("resize_", TORCH_FN(gaudi_resize_));
  m.impl("_copy_from", TORCH_FN(gaudi_copy_from));
  m.impl("_copy_from_and_resize", TORCH_FN(gaudi_copy_from_and_resize));
  m.impl("clone", TORCH_FN(gaudi_clone));
  m.impl("repeat", TORCH_FN(gaudi_repeat));
  m.impl("view", TORCH_FN(at::native::view));
  m.impl("as_strided", TORCH_FN(at::native::as_strided_tensorimpl));
  m.impl("_reshape_alias", TORCH_FN(at::native::_reshape_alias));
  m.impl("zero_", TORCH_FN(gaudi_zero_));
  m.impl("fill_.Scalar", TORCH_FN(gaudi_fill_scalar_));
  m.impl("fill_.Tensor", TORCH_FN(gaudi_fill_tensor_));
  m.impl("_local_scalar_dense", TORCH_FN(gaudi_local_scalar_dense));
  m.impl("_to_copy", TORCH_FN(gaudi_to_copy));

  // Binary Arithmetic, Floor/Trunc Div, Remainder, Min/Max, Pow, Logical/Bitwise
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
  m.impl("div.Tensor_mode", TORCH_FN(gaudi_div_tensor_mode));
  m.impl("div_.Tensor_mode", TORCH_FN(gaudi_div_tensor_mode_inplace));
  m.impl("div.Scalar_mode", TORCH_FN(gaudi_div_scalar_mode));
  m.impl("div_.Scalar_mode", TORCH_FN(gaudi_div_scalar_mode_inplace));
  m.impl("floor_divide", TORCH_FN(gaudi_floor_divide));
  m.impl("floor_divide.Scalar", TORCH_FN(gaudi_floor_divide_scalar));
  m.impl("remainder.Scalar", TORCH_FN(gaudi_remainder_scalar));
  m.impl("remainder.Scalar_out", TORCH_FN(gaudi_remainder_scalar_out));
  m.impl("remainder.Tensor", TORCH_FN(gaudi_remainder_tensor));
  m.impl("remainder.Tensor_out", TORCH_FN(gaudi_remainder_tensor_out));
  m.impl("maximum", TORCH_FN(gaudi_maximum));
  m.impl("maximum.out", TORCH_FN(gaudi_maximum_out));
  m.impl("minimum", TORCH_FN(gaudi_minimum));
  m.impl("minimum.out", TORCH_FN(gaudi_minimum_out));
  m.impl("pow.Tensor_Scalar", TORCH_FN(gaudi_pow_scalar));
  m.impl("pow.Tensor_Scalar_out", TORCH_FN(gaudi_pow_scalar_out));
  m.impl("pow.Scalar", TORCH_FN(gaudi_pow_scalar_base));
  m.impl("pow.Scalar_out", TORCH_FN(gaudi_pow_scalar_base_out));
  m.impl("logical_and", TORCH_FN(gaudi_logical_and));
  m.impl("logical_and.out", TORCH_FN(gaudi_logical_and_out));
  m.impl("logical_and_", TORCH_FN(gaudi_logical_and_inplace));
  m.impl("logical_or", TORCH_FN(gaudi_logical_or));
  m.impl("logical_or.out", TORCH_FN(gaudi_logical_or_out));
  m.impl("logical_or_", TORCH_FN(gaudi_logical_or_inplace));
  m.impl("bitwise_and.Tensor", TORCH_FN(gaudi_bitwise_and));
  m.impl("bitwise_and.Tensor_out", TORCH_FN(gaudi_bitwise_and_out));
  m.impl("bitwise_and_.Tensor", TORCH_FN(gaudi_bitwise_and_inplace));
  m.impl("bitwise_and.Scalar", TORCH_FN(gaudi_bitwise_and_scalar));
  m.impl("bitwise_and.Scalar_out", TORCH_FN(gaudi_bitwise_and_scalar_out));
  m.impl("bitwise_and.Scalar_Tensor", TORCH_FN(gaudi_bitwise_and_scalar_tensor));
  m.impl("bitwise_and.Scalar_Tensor_out", TORCH_FN(gaudi_bitwise_and_scalar_tensor_out));
  m.impl("bitwise_or.Tensor", TORCH_FN(gaudi_bitwise_or));
  m.impl("bitwise_or.Tensor_out", TORCH_FN(gaudi_bitwise_or_out));
  m.impl("bitwise_or_.Tensor", TORCH_FN(gaudi_bitwise_or_inplace));
  m.impl("bitwise_or.Scalar", TORCH_FN(gaudi_bitwise_or_scalar));
  m.impl("bitwise_or.Scalar_out", TORCH_FN(gaudi_bitwise_or_scalar_out));
  m.impl("bitwise_or.Scalar_Tensor", TORCH_FN(gaudi_bitwise_or_scalar_tensor));
  m.impl("bitwise_or.Scalar_Tensor_out", TORCH_FN(gaudi_bitwise_or_scalar_tensor_out));
  m.impl("bitwise_xor.Tensor", TORCH_FN(gaudi_bitwise_xor));
  m.impl("bitwise_xor.Tensor_out", TORCH_FN(gaudi_bitwise_xor_out));
  m.impl("bitwise_xor_.Tensor", TORCH_FN(gaudi_bitwise_xor_inplace));
  m.impl("bitwise_xor.Scalar", TORCH_FN(gaudi_bitwise_xor_scalar));
  m.impl("bitwise_xor.Scalar_out", TORCH_FN(gaudi_bitwise_xor_scalar_out));
  m.impl("bitwise_left_shift.Tensor", TORCH_FN(gaudi_bitwise_lshift_tensor));
  m.impl("bitwise_left_shift.Tensor_out", TORCH_FN(gaudi_bitwise_lshift_tensor_out));
  m.impl("bitwise_left_shift.Tensor_Scalar", TORCH_FN(gaudi_bitwise_lshift_scalar));
  m.impl("bitwise_left_shift.Tensor_Scalar_out", TORCH_FN(gaudi_bitwise_lshift_scalar_out));
  m.impl("bitwise_left_shift.Scalar_Tensor", TORCH_FN(gaudi_bitwise_lshift_scalar_tensor));
  m.impl("bitwise_left_shift.Scalar_Tensor_out", TORCH_FN(gaudi_bitwise_lshift_scalar_tensor_out));
  m.impl("bitwise_right_shift.Tensor", TORCH_FN(gaudi_bitwise_rshift_tensor));
  m.impl("bitwise_right_shift.Tensor_out", TORCH_FN(gaudi_bitwise_rshift_tensor_out));
  m.impl("bitwise_right_shift.Tensor_Scalar", TORCH_FN(gaudi_bitwise_rshift_scalar));
  m.impl("bitwise_right_shift.Tensor_Scalar_out", TORCH_FN(gaudi_bitwise_rshift_scalar_out));
  m.impl("bitwise_right_shift.Scalar_Tensor", TORCH_FN(gaudi_bitwise_rshift_scalar_tensor));
  m.impl("bitwise_right_shift.Scalar_Tensor_out", TORCH_FN(gaudi_bitwise_rshift_scalar_tensor_out));
  m.impl("__lshift__.Tensor", TORCH_FN(gaudi_bitwise_lshift_tensor));
  m.impl("__lshift__.Tensor_out", TORCH_FN(gaudi_bitwise_lshift_tensor_out));
  m.impl("__lshift__.Scalar", TORCH_FN(gaudi_bitwise_lshift_scalar));
  m.impl("__lshift__.Scalar_out", TORCH_FN(gaudi_bitwise_lshift_scalar_out));
  m.impl("__rshift__.Tensor", TORCH_FN(gaudi_bitwise_rshift_tensor));
  m.impl("__rshift__.Tensor_out", TORCH_FN(gaudi_bitwise_rshift_tensor_out));
  m.impl("__rshift__.Scalar", TORCH_FN(gaudi_bitwise_rshift_scalar));
  m.impl("__rshift__.Scalar_out", TORCH_FN(gaudi_bitwise_rshift_scalar_out));

  // Unary Arithmetic, Activations, Predicates, Clamp
  m.impl("neg", TORCH_FN(gaudi_neg));
  m.impl("neg.out", TORCH_FN(gaudi_neg_out));
  m.impl("neg_", TORCH_FN(gaudi_neg_inplace));
  m.impl("abs", TORCH_FN(gaudi_abs));
  m.impl("abs.out", TORCH_FN(gaudi_abs_out));
  m.impl("abs_", TORCH_FN(gaudi_abs_inplace));
  m.impl("exp", TORCH_FN(gaudi_exp));
  m.impl("exp.out", TORCH_FN(gaudi_exp_out));
  m.impl("exp_", TORCH_FN(gaudi_exp_inplace));
  m.impl("expm1", TORCH_FN(gaudi_expm1));
  m.impl("expm1.out", TORCH_FN(gaudi_expm1_out));
  m.impl("expm1_", TORCH_FN(gaudi_expm1_inplace));
  m.impl("log", TORCH_FN(gaudi_log));
  m.impl("log.out", TORCH_FN(gaudi_log_out));
  m.impl("log_", TORCH_FN(gaudi_log_inplace));
  m.impl("log1p", TORCH_FN(gaudi_log1p));
  m.impl("log1p.out", TORCH_FN(gaudi_log1p_out));
  m.impl("log1p_", TORCH_FN(gaudi_log1p_inplace));
  m.impl("reciprocal", TORCH_FN(gaudi_reciprocal));
  m.impl("reciprocal.out", TORCH_FN(gaudi_reciprocal_out));
  m.impl("reciprocal_", TORCH_FN(gaudi_reciprocal_inplace));
  m.impl("rsqrt", TORCH_FN(gaudi_rsqrt));
  m.impl("rsqrt.out", TORCH_FN(gaudi_rsqrt_out));
  m.impl("rsqrt_", TORCH_FN(gaudi_rsqrt_inplace));
  m.impl("sqrt", TORCH_FN(gaudi_sqrt));
  m.impl("sqrt.out", TORCH_FN(gaudi_sqrt_out));
  m.impl("sqrt_", TORCH_FN(gaudi_sqrt_inplace));
  m.impl("silu", TORCH_FN(gaudi_silu));
  m.impl("silu.out", TORCH_FN(gaudi_silu_out));
  m.impl("silu_", TORCH_FN(gaudi_silu_inplace));
  m.impl("sigmoid", TORCH_FN(gaudi_sigmoid));
  m.impl("sigmoid.out", TORCH_FN(gaudi_sigmoid_out));
  m.impl("sigmoid_", TORCH_FN(gaudi_sigmoid_inplace));
  m.impl("tanh", TORCH_FN(gaudi_tanh));
  m.impl("tanh.out", TORCH_FN(gaudi_tanh_out));
  m.impl("tanh_", TORCH_FN(gaudi_tanh_inplace));
  m.impl("sin", TORCH_FN(gaudi_sin));
  m.impl("sin.out", TORCH_FN(gaudi_sin_out));
  m.impl("sin_", TORCH_FN(gaudi_sin_inplace));
  m.impl("cos", TORCH_FN(gaudi_cos));
  m.impl("cos.out", TORCH_FN(gaudi_cos_out));
  m.impl("cos_", TORCH_FN(gaudi_cos_inplace));
  m.impl("round", TORCH_FN(gaudi_round));
  m.impl("round.out", TORCH_FN(gaudi_round_out));
  m.impl("round_", TORCH_FN(gaudi_round_inplace));
  m.impl("sign", TORCH_FN(gaudi_sign));
  m.impl("sign.out", TORCH_FN(gaudi_sign_out));
  m.impl("sign_", TORCH_FN(gaudi_sign_inplace));
  m.impl("polar", TORCH_FN(gaudi_polar));
  m.impl("polar.out", TORCH_FN(gaudi_polar_out));
  m.impl("relu", TORCH_FN(gaudi_relu));
  m.impl("relu_", TORCH_FN(gaudi_relu_inplace));
  m.impl("gelu", TORCH_FN(gaudi_gelu));
  m.impl("gelu.out", TORCH_FN(gaudi_gelu_out));
  m.impl("gelu_", TORCH_FN(gaudi_gelu_inplace));
  m.impl("softplus", TORCH_FN(gaudi_softplus));
  m.impl("softplus.out", TORCH_FN(gaudi_softplus_out));
  m.impl("logical_not", TORCH_FN(gaudi_logical_not));
  m.impl("logical_not.out", TORCH_FN(gaudi_logical_not_out));
  m.impl("logical_not_", TORCH_FN(gaudi_logical_not_inplace));
  m.impl("bitwise_not", TORCH_FN(gaudi_bitwise_not));
  m.impl("bitwise_not.out", TORCH_FN(gaudi_bitwise_not_out));
  m.impl("isnan", TORCH_FN(gaudi_isnan));
  m.impl("isinf", TORCH_FN(gaudi_isinf));
  m.impl("isneginf", TORCH_FN(gaudi_isneginf));
  m.impl("isneginf.out", TORCH_FN(gaudi_isneginf_out));
  m.impl("isposinf", TORCH_FN(gaudi_isposinf));
  m.impl("isposinf.out", TORCH_FN(gaudi_isposinf_out));
  m.impl("isfinite", TORCH_FN(gaudi_isfinite));
  m.impl("clamp", TORCH_FN(gaudi_clamp));
  m.impl("clamp.out", TORCH_FN(gaudi_clamp_out));
  m.impl("clamp_", TORCH_FN(gaudi_clamp_inplace));
  m.impl("clamp_min", TORCH_FN(gaudi_clamp_min));
  m.impl("clamp_min_", TORCH_FN(gaudi_clamp_min_inplace));
  m.impl("clamp_max", TORCH_FN(gaudi_clamp_max));
  m.impl("clamp_max_", TORCH_FN(gaudi_clamp_max_inplace));

  // Comparisons, Where, MaskedFill
  m.impl("eq.Tensor", TORCH_FN(gaudi_eq_tensor));
  m.impl("eq.Tensor_out", TORCH_FN(gaudi_eq_tensor_out));
  m.impl("eq.Scalar", TORCH_FN(gaudi_eq_scalar));
  m.impl("eq.Scalar_out", TORCH_FN(gaudi_eq_scalar_out));
  m.impl("ne.Tensor", TORCH_FN(gaudi_ne_tensor));
  m.impl("ne.Tensor_out", TORCH_FN(gaudi_ne_tensor_out));
  m.impl("ne.Scalar", TORCH_FN(gaudi_ne_scalar));
  m.impl("ne.Scalar_out", TORCH_FN(gaudi_ne_scalar_out));
  m.impl("lt.Tensor", TORCH_FN(gaudi_lt_tensor));
  m.impl("lt.Tensor_out", TORCH_FN(gaudi_lt_tensor_out));
  m.impl("lt.Scalar", TORCH_FN(gaudi_lt_scalar));
  m.impl("lt.Scalar_out", TORCH_FN(gaudi_lt_scalar_out));
  m.impl("le.Tensor", TORCH_FN(gaudi_le_tensor));
  m.impl("le.Tensor_out", TORCH_FN(gaudi_le_tensor_out));
  m.impl("le.Scalar", TORCH_FN(gaudi_le_scalar));
  m.impl("le.Scalar_out", TORCH_FN(gaudi_le_scalar_out));
  m.impl("gt.Tensor", TORCH_FN(gaudi_gt_tensor));
  m.impl("gt.Tensor_out", TORCH_FN(gaudi_gt_tensor_out));
  m.impl("gt.Scalar", TORCH_FN(gaudi_gt_scalar));
  m.impl("gt.Scalar_out", TORCH_FN(gaudi_gt_scalar_out));
  m.impl("ge.Tensor", TORCH_FN(gaudi_ge_tensor));
  m.impl("ge.Tensor_out", TORCH_FN(gaudi_ge_tensor_out));
  m.impl("ge.Scalar", TORCH_FN(gaudi_ge_scalar));
  m.impl("ge.Scalar_out", TORCH_FN(gaudi_ge_scalar_out));
  m.impl("where.self", TORCH_FN(gaudi_where_self));
  m.impl("where.self_out", TORCH_FN(gaudi_where_self_out));
  m.impl("masked_fill_.Scalar", TORCH_FN(gaudi_masked_fill_scalar_inplace));
  m.impl("masked_fill.Scalar", TORCH_FN(gaudi_masked_fill_scalar));
  m.impl("masked_fill_.Tensor", TORCH_FN(gaudi_masked_fill_tensor_inplace));
  m.impl("masked_fill.Tensor", TORCH_FN(gaudi_masked_fill_tensor));
  m.impl("masked_scatter_", TORCH_FN(gaudi_masked_scatter_));
  m.impl("masked_scatter", TORCH_FN(gaudi_masked_scatter));
  m.impl("isin.Tensor_Tensor", TORCH_FN(gaudi_isin_tensor_tensor));
  m.impl("isin.Tensor_Tensor_out", TORCH_FN(gaudi_isin_tensor_tensor_out));

  // Reductions, Softmax, LogSoftmax, Argmax, Equal
  m.impl("_softmax", TORCH_FN(gaudi_softmax));
  m.impl("_softmax.out", TORCH_FN(gaudi_softmax_out));
  m.impl("_log_softmax", TORCH_FN(gaudi_log_softmax));
  m.impl("_log_softmax.out", TORCH_FN(gaudi_log_softmax_out));
  m.impl("sum", TORCH_FN(gaudi_sum_all));
  m.impl("sum.dim_IntList", TORCH_FN(gaudi_sum_dim));
  m.impl("sum.IntList_out", TORCH_FN(gaudi_sum_out));
  m.impl("mean", TORCH_FN(gaudi_mean_all));
  m.impl("mean.dim", TORCH_FN(gaudi_mean_dim));
  m.impl("mean.out", TORCH_FN(gaudi_mean_out));
  m.impl("amax", TORCH_FN(gaudi_amax));
  m.impl("amax.out", TORCH_FN(gaudi_amax_out));
  m.impl("amin", TORCH_FN(gaudi_amin));
  m.impl("amin.out", TORCH_FN(gaudi_amin_out));
  m.impl("max", TORCH_FN(gaudi_max_all));
  m.impl("max.dim", TORCH_FN(gaudi_max_dim));
  m.impl("min", TORCH_FN(gaudi_min_all));
  m.impl("min.dim", TORCH_FN(gaudi_min_dim));
  m.impl("any", TORCH_FN(gaudi_any_all));
  m.impl("any.dim", TORCH_FN(gaudi_any_dim));
  m.impl("any.out", TORCH_FN(gaudi_any_out));
  m.impl("all", TORCH_FN(gaudi_all_all));
  m.impl("all.dim", TORCH_FN(gaudi_all_dim));
  m.impl("all.out", TORCH_FN(gaudi_all_out));
  m.impl("argmax", TORCH_FN(gaudi_argmax));
  m.impl("argmax.out", TORCH_FN(gaudi_argmax_out));
  m.impl("count_nonzero.dim_IntList", TORCH_FN(gaudi_count_nonzero_dim_intlist));
  m.impl("count_nonzero", TORCH_FN(gaudi_count_nonzero_dim));
  m.impl("equal", TORCH_FN(gaudi_equal));

  // Pure-VLIW Indexing & Sequence Ops
  m.impl("index_select", TORCH_FN(gaudi_index_select));
  m.impl("index_select.out", TORCH_FN(gaudi_index_select_out));
  m.impl("index.Tensor", TORCH_FN(gaudi_index_tensor));
  m.impl("_index_put_impl_", TORCH_FN(gaudi_index_put_impl_));
  m.impl("index_fill_.int_Scalar", TORCH_FN(gaudi_index_fill_scalar_));
  m.impl("index_fill_.int_Tensor", TORCH_FN(gaudi_index_fill_tensor_));
  m.impl("index_fill.int_Scalar", TORCH_FN(gaudi_index_fill_scalar));
  m.impl("index_fill.int_Tensor", TORCH_FN(gaudi_index_fill_tensor));
  m.impl("index_copy_", TORCH_FN(gaudi_index_copy_inplace));
  m.impl("index_copy", TORCH_FN(gaudi_index_copy));
  m.impl("index_copy.out", TORCH_FN(gaudi_index_copy_out));
  m.impl("searchsorted.Tensor", TORCH_FN(gaudi_searchsorted_tensor));
  m.impl("searchsorted.Tensor_out", TORCH_FN(gaudi_searchsorted_tensor_out));
  m.impl("searchsorted.Scalar", TORCH_FN(gaudi_searchsorted_scalar));
  m.impl("searchsorted.Scalar_out", TORCH_FN(gaudi_searchsorted_scalar_out));
  m.impl("gather", TORCH_FN(gaudi_gather));
  m.impl("gather.out", TORCH_FN(gaudi_gather_out));
  m.impl("scatter_.src", TORCH_FN(gaudi_scatter_src_inplace));
  m.impl("scatter_.value", TORCH_FN(gaudi_scatter_value_inplace));
  m.impl("scatter.src", TORCH_FN(gaudi_scatter_src));
  m.impl("scatter.value", TORCH_FN(gaudi_scatter_value));
  m.impl("scatter_add_", TORCH_FN(gaudi_scatter_add_inplace));
  m.impl("scatter_add", TORCH_FN(gaudi_scatter_add));
  m.impl("scatter_add.out", TORCH_FN(gaudi_scatter_add_out));
  m.impl("cumsum", TORCH_FN(gaudi_cumsum));
  m.impl("cumsum.out", TORCH_FN(gaudi_cumsum_out));
  m.impl("cumprod", TORCH_FN(gaudi_cumprod));
  m.impl("cumprod.out", TORCH_FN(gaudi_cumprod_out));
  m.impl("_cummax_helper", TORCH_FN(gaudi_cummax_helper));
  m.impl("flip", TORCH_FN(gaudi_flip));
  m.impl("flip.out", TORCH_FN(gaudi_flip_out));
  m.impl("topk", TORCH_FN(gaudi_topk));
  m.impl("topk.values", TORCH_FN(gaudi_topk_values));
  m.impl("sort", TORCH_FN(gaudi_sort));
  m.impl("sort.values", TORCH_FN(gaudi_sort_values));
  m.impl("sort.stable", TORCH_FN(gaudi_sort_stable));
  m.impl("sort.values_stable", TORCH_FN(gaudi_sort_values_stable));

  // Core Arange, Linspace, Unfold, LayerNorm, Cat, Embedding & MME GEMM / BMM / AddMM
  m.impl("record_stream", TORCH_FN(gaudi_record_stream));
  m.impl("_foreach_copy_", TORCH_FN(gaudi_foreach_copy_));
  m.impl("arange.start_out", TORCH_FN(gaudi_arange_start_out));
  m.impl("linspace.out", TORCH_FN(gaudi_linspace_out));
  m.impl("unfold", TORCH_FN(gaudi_unfold));
  m.impl("im2col", TORCH_FN(gaudi_im2col));
  m.impl("im2col.out", TORCH_FN(gaudi_im2col_out));
  m.impl("native_layer_norm", TORCH_FN(gaudi_native_layer_norm));
  m.impl("cat", TORCH_FN(gaudi_cat));
  m.impl("cat.out", TORCH_FN(gaudi_cat_out));
  m.impl("roll", TORCH_FN(gaudi_roll));
  m.impl("_unique2", TORCH_FN(gaudi_unique2));
  m.impl("unique_consecutive", TORCH_FN(gaudi_unique_consecutive));
  m.impl("repeat_interleave.Tensor", TORCH_FN(gaudi_repeat_interleave_tensor));
  m.impl("nonzero", TORCH_FN(gaudi_nonzero));
  m.impl("uniform_", TORCH_FN(gaudi_uniform_));
  m.impl("exponential_", TORCH_FN(gaudi_exponential_));
  m.impl("multinomial", TORCH_FN(gaudi_multinomial));
  m.impl("embedding", TORCH_FN(gaudi_embedding));
  m.impl("mm", TORCH_FN(gaudi_mm));
  m.impl("mm.out", TORCH_FN(gaudi_mm_out));
  m.impl("mm.dtype", TORCH_FN(gaudi_mm_dtype));
  m.impl("mm.dtype_out", TORCH_FN(gaudi_mm_dtype_out));
  m.impl("bmm", TORCH_FN(gaudi_bmm));
  m.impl("bmm.out", TORCH_FN(gaudi_bmm_out));
  m.impl("addmm", TORCH_FN(gaudi_addmm));
  m.impl("addmm.out", TORCH_FN(gaudi_addmm_out));
}

}  // namespace torch_gaudirt
