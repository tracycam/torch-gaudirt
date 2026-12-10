// SPDX-License-Identifier: Apache-2.0
// Demand-driven minimal PyTorch PrivateUse1 ('gaudi') ATen registrations backed directly
// by GaudiRT L0/L1/L2 + L3a libgaudirt_c.so (zero FlashInfer, zero Synapse, zero HCL).
#include "gaudi_runtime.hpp"

#include <ATen/EmptyTensor.h>
#include <ATen/NativeFunctions.h>
#include <ATen/ops/empty.h>
#include <c10/util/BFloat16.h>
#include <torch/library.h>

#include <cstring>
#include <vector>

namespace torch_gaudirt {

namespace {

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
    TORCH_CHECK(dst.is_contiguous(), "gaudi::_copy_from(CPU->Gaudi): destination must be contiguous");
    check_grt(
        grt_copy_h2d(ctx, reinterpret_cast<uint64_t>(dst.data_ptr()),
                     src_cpu.data_ptr(), tensor_nbytes(dst)),
        "grt_copy_h2d");
    return dst;
  }

  if (src_gaudi && !dst_gaudi) {
    // Gaudi2 -> CPU D2H (automatically waits for producer Compute Event before PDMA readback!)
    const int dev = require_gaudi_device(self, "copy_from src");
    grt_context_t* ctx = get_context(dev);
    TORCH_CHECK(grt_context_is_capturing(ctx) == 0,
                "gaudi::_copy_from(Gaudi->CPU): device-to-host readback is not supported during torch.gaudi.graph capture");
    TORCH_CHECK(self.is_contiguous(), "gaudi::_copy_from(Gaudi->CPU): source must be contiguous");
    if (dst.scalar_type() == self.scalar_type() && dst.is_contiguous()) {
      check_grt(
          grt_copy_d2h(ctx, dst.data_ptr(),
                       reinterpret_cast<uint64_t>(self.data_ptr()), tensor_nbytes(self)),
          "grt_copy_d2h");
    } else {
      at::Tensor tmp = at::empty(self.sizes(), self.options().device(at::kCPU));
      check_grt(
          grt_copy_d2h(ctx, tmp.data_ptr(),
                       reinterpret_cast<uint64_t>(self.data_ptr()), tensor_nbytes(self)),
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
                "gaudi::_copy_from(Gaudi->Gaudi): dtype conversion not supported; cast on CPU");
    TORCH_CHECK(self.is_contiguous() && dst.is_contiguous(),
                "gaudi::_copy_from(Gaudi->Gaudi): both src and dst must be contiguous");
    grt_context_t* ctx = get_context(dev);
    const size_t nbytes = tensor_nbytes(dst);
    const grt_addr_t da = resolve_tensor_addr(dev, dst);
    const grt_addr_t sa = resolve_tensor_addr(dev, self);
    const bool same_fixed = (da.patch_id == 0u && sa.patch_id == 0u && da.addr == sa.addr);
    const bool same_patch = (da.patch_id != 0u && da.patch_id == sa.patch_id &&
                             da.graph_id == sa.graph_id && da.patch_offset == sa.patch_offset);
    if (same_fixed || same_patch) {
      return dst;
    }
    const gaudirt::AddrRef dst_ref = gaudirt::capi::to_addr_ref(da);
    const gaudirt::AddrRef src_ref = gaudirt::capi::to_addr_ref(sa);
    auto& st = gaudirt::capi::stream(ctx);
    constexpr size_t kMaxChunk = 512ull * 1024ull * 1024ull;
    constexpr uint32_t kRowStripe = 4096u;
    size_t off = 0u;
    while (off < nbytes) {
      const size_t rem = nbytes - off;
      const size_t chunk = std::min(rem, kMaxChunk);
      const size_t full_rows = chunk / kRowStripe;
      gaudirt::EdmaCopy2DParams ep{};
      ep.dst = dst_ref + static_cast<int64_t>(off);
      ep.src = src_ref + static_cast<int64_t>(off);
      if (full_rows > 0u) {
        ep.row_bytes = kRowStripe;
        ep.rows = static_cast<uint32_t>(full_rows);
        st.edma_copy_2d(ep);
        off += full_rows * kRowStripe;
      } else {
        ep.row_bytes = static_cast<uint32_t>(chunk);
        ep.rows = 1u;
        st.edma_copy_2d(ep);
        off += chunk;
      }
    }
    track_op(ctx, {{sa, nbytes}}, {{da, nbytes}});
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

at::Tensor& gaudi_add_out(const at::Tensor& self, const at::Tensor& other,
                          const at::Scalar& alpha, at::Tensor& out) {
  const int dev = require_gaudi_device(self, "add self");
  require_gaudi_device(other, "add other", dev);
  require_gaudi_device(out, "add out", dev);
  TORCH_CHECK(alpha.toDouble() == 1.0, "gaudi::add: only alpha == 1 is supported");
  TORCH_CHECK(self.sizes() == other.sizes() && self.sizes() == out.sizes(),
              "gaudi::add: exact shape match required (no implicit broadcast)");
  TORCH_CHECK(self.scalar_type() == other.scalar_type() && self.scalar_type() == out.scalar_type(),
              "gaudi::add: dtype mismatch");
  TORCH_CHECK(self.is_contiguous() && other.is_contiguous() && out.is_contiguous(),
              "gaudi::add: contiguous tensors required");
  if (self.numel() == 0) return out;

  const auto dt = to_gaudirt_dtype(self.scalar_type(), "gaudi::add");
  const uint32_t cols = static_cast<uint32_t>(self.size(-1));
  const uint32_t rows = static_cast<uint32_t>(self.numel() / cols);
  grt_context_t* ctx = get_context(dev);
  const grt_addr_t a_addr = resolve_tensor_addr(dev, self);
  const grt_addr_t b_addr = resolve_tensor_addr(dev, other);
  const grt_addr_t o_addr = resolve_tensor_addr(dev, out);

  gaudirt::ops::residual_add(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(a_addr),
      gaudirt::capi::to_addr_ref(b_addr),
      gaudirt::capi::to_addr_ref(o_addr),
      rows, cols, dt);
  const size_t nb = tensor_nbytes(out);
  track_op(ctx, {{a_addr, nb}, {b_addr, nb}}, {{o_addr, nb}});
  return out;
}

at::Tensor gaudi_add_tensor(const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  at::Tensor out = at::empty(self.sizes(), self.options());
  return gaudi_add_out(self, other, alpha, out);
}

at::Tensor& gaudi_add_inplace(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  return gaudi_add_out(self, other, alpha, self);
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
  m.impl("embedding", TORCH_FN(gaudi_embedding));
  m.impl("mm", TORCH_FN(gaudi_mm));
  m.impl("mm.out", TORCH_FN(gaudi_mm_out));
  m.impl("bmm", TORCH_FN(gaudi_bmm));
  m.impl("bmm.out", TORCH_FN(gaudi_bmm_out));
  m.impl("addmm", TORCH_FN(gaudi_addmm));
  m.impl("addmm.out", TORCH_FN(gaudi_addmm_out));
}

}  // namespace torch_gaudirt
