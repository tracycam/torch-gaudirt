// SPDX-License-Identifier: Apache-2.0
// Demand-driven PyTorch custom ops (`torch.ops.gaudi.*`) backed directly by GaudiRT L1/L2,
// with BOTH PrivateUse1 execution kernels AND Meta (FakeTensor / torch.compile) registrations.
#if TORCH_GAUDIRT_WITH_DEVICE
#include "gaudi_runtime.hpp"
#else
#include <ATen/ATen.h>
#endif

#include <torch/library.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace torch_gaudirt {

namespace {

#if TORCH_GAUDIRT_WITH_DEVICE

std::string lower_str(const std::string& s) {
  std::string out = s;
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

uint32_t parse_decay_mode(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "scalar") return GRT_DELTA_DECAY_SCALAR;
  if (k == "per_key" || k == "perkey") return GRT_DELTA_DECAY_PER_KEY;
  TORCH_CHECK(false, "gaudi::delta_rule: invalid decay_mode '", s, "'");
}

uint32_t parse_moe_quant(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "bf16" || k == "bfloat16") return GRT_MOE_QUANT_BF16;
  if (k == "block_fp8" || k == "block_fp8_128" || k == "blockfp8" || k == "fp8") {
    return GRT_MOE_QUANT_BLOCKFP8_128;
  }
  if (k == "mxfp4") return GRT_MOE_QUANT_MXFP4;
  TORCH_CHECK(false, "gaudi::moe_block: invalid quant_mode '", s, "'");
}

uint32_t parse_moe_scoring(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "softmax") return GRT_MOE_SCORE_SOFTMAX;
  if (k == "sigmoid") return GRT_MOE_SCORE_SIGMOID;
  if (k == "sqrt_softplus" || k == "sqrtsoftplus") return GRT_MOE_SCORE_SQRT_SOFTPLUS;
  TORCH_CHECK(false, "gaudi::moe_block: invalid scoring_mode '", s, "'");
}

uint32_t parse_moe_act(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "silu") return GRT_MOE_ACT_SILU;
  if (k == "silu_oai") return GRT_MOE_ACT_SILU_OAI;
  if (k == "gelu_tanh") return GRT_MOE_ACT_GELU_TANH;
  TORCH_CHECK(false, "gaudi::moe_block: invalid act_mode '", s, "'");
}

uint32_t parse_moe_exec(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "auto") return GRT_MOE_EXEC_AUTO;
  if (k == "vpu" || k == "vpu_streaming") return GRT_MOE_EXEC_VPU_STREAMING;
  if (k == "hybrid_mme" || k == "mme") return GRT_MOE_EXEC_HYBRID_MME;
  TORCH_CHECK(false, "gaudi::moe_block: invalid exec_mode '", s, "'");
}

// Compute exact bounding byte span of a non-negative-stride view starting at its data_ptr.
size_t tensor_view_span_bytes(const at::Tensor& t) {
  if (t.numel() == 0) return 0u;
  uint64_t max_off = 0ull;
  for (int64_t d = 0; d < t.dim(); ++d) {
    const int64_t sz = t.size(d);
    const int64_t st = t.stride(d);
    TORCH_CHECK(st >= 0, "gaudi: negative tensor strides are unsupported");
    if (sz > 1) {
      max_off += static_cast<uint64_t>(sz - 1) * static_cast<uint64_t>(st);
    }
  }
  return static_cast<size_t>((max_off + 1ull) * static_cast<uint64_t>(t.element_size()));
}

// Validate a 2D [rows, cols] (or [rows, 1, cols]) view with contiguous last dim and uniform
// row stride in [cols, UINT32_MAX]. Returns 0 when contiguous, or row_stride in elements.
uint32_t resolve_2d_row_stride(const at::Tensor& t, uint32_t rows, uint32_t cols,
                               const char* where) {
  if (t.is_contiguous()) return 0u;
  int64_t s0 = 0;
  if (t.dim() == 2 && t.size(0) == static_cast<int64_t>(rows) &&
      t.size(1) == static_cast<int64_t>(cols)) {
    TORCH_CHECK(cols <= 1u || t.stride(1) == 1,
                where, ": last dimension must be contiguous (stride == 1)");
    s0 = t.stride(0);
  } else if (t.dim() == 3 && t.size(1) == 1 &&
             t.size(0) == static_cast<int64_t>(rows) &&
             t.size(2) == static_cast<int64_t>(cols)) {
    TORCH_CHECK(cols <= 1u || t.stride(2) == 1,
                where, ": last dimension must be contiguous (stride == 1)");
    s0 = t.stride(0);
  } else {
    TORCH_CHECK(false, where, ": non-contiguous input must be a 2D [rows, cols] view");
  }
  if (rows <= 1u) return 0u;
  TORCH_CHECK(s0 >= static_cast<int64_t>(cols) &&
                  s0 <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
              where, ": 2D row stride must be in [cols, UINT32_MAX]");
  return (s0 == static_cast<int64_t>(cols)) ? 0u : static_cast<uint32_t>(s0);
}

// Validate a 3D [T, H, D] view with contiguous inner [H, D] and uniform token stride >= H*D.
// Returns 0 when contiguous, or tok_stride in elements.
uint32_t resolve_3d_tok_stride(const at::Tensor& t, const char* where) {
  if (t.is_contiguous()) return 0u;
  TORCH_CHECK(t.dim() == 3, where, ": non-contiguous input must be a 3D [T, H, D] view");
  const int64_t T = t.size(0), H = t.size(1), D = t.size(2);
  TORCH_CHECK((D <= 1 || t.stride(2) == 1) && (H <= 1 || t.stride(1) == D),
              where, ": inner [H, D] dimensions must be contiguous");
  if (T <= 1) return 0u;
  const int64_t inner = H * D;
  const int64_t s0 = t.stride(0);
  TORCH_CHECK(s0 >= inner &&
                  s0 <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
              where, ": 3D token stride must be in [H*D, UINT32_MAX]");
  return (s0 == inner) ? 0u : static_cast<uint32_t>(s0);
}

// -----------------------------------------------------------------------------
// PrivateUse1 Implementations
// -----------------------------------------------------------------------------

at::Tensor& gemm_out_impl(const at::Tensor& a, const at::Tensor& b, at::Tensor& out,
                          bool trans_b, bool accumulate) {
  const int dev = require_gaudi_device(a, "gemm_out a");
  require_gaudi_device(b, "gemm_out b", dev);
  require_gaudi_device(out, "gemm_out out", dev);
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2,
              "gaudi::gemm_out: expected 2D tensors");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && out.is_contiguous(),
              "gaudi::gemm_out: expected contiguous tensors");
  const uint32_t M = static_cast<uint32_t>(a.size(0));
  const uint32_t K = static_cast<uint32_t>(a.size(1));
  const uint32_t N = static_cast<uint32_t>(trans_b ? b.size(0) : b.size(1));
  const uint32_t bK = static_cast<uint32_t>(trans_b ? b.size(1) : b.size(0));
  TORCH_CHECK(K == bK && out.size(0) == M && out.size(1) == N,
              "gaudi::gemm_out: shape mismatch");

  ScopedContext ctx(dev);
  const grt_addr_t aa = resolve_tensor_addr(dev, a);
  const grt_addr_t ba = resolve_tensor_addr(dev, b);
  const grt_addr_t ca = resolve_tensor_addr(dev, out);

  grt_gemm_params_t gp{};
  gp.addr_a = aa;
  gp.addr_b = ba;
  gp.addr_c = ca;
  gp.M = M;
  gp.N = N;
  gp.K = K;
  gp.dtype_in = to_grt_dtype(a.scalar_type(), "gemm_out");
  gp.dtype_out = to_grt_dtype(out.scalar_type(), "gemm_out");
  gp.trans_b = trans_b ? 1u : 0u;
  gp.accumulate = accumulate ? 1u : 0u;
  gp.batch = 1u;
  gp.stride_a = -1;
  gp.stride_b = -1;
  gp.stride_c = -1;
  {
    PreparedOpScope prep_op(ctx, {{aa, tensor_nbytes(a)}, {ba, tensor_nbytes(b)}}, {{ca, tensor_nbytes(out)}});
    check_grt(grt_stream_gemm(ctx, &gp), "grt_stream_gemm");
    prep_op.commit();
  }
  return out;
}

at::Tensor& edma_copy_2d_impl(at::Tensor& dst, const at::Tensor& src,
                              int64_t row_bytes, int64_t rows,
                              int64_t dst_stride, int64_t src_stride,
                              int64_t dst_byte_offset, int64_t src_byte_offset) {
  const int dev = require_gaudi_device(dst, "edma_copy_2d dst");
  require_gaudi_device(src, "edma_copy_2d src", dev);
  TORCH_CHECK(row_bytes > 0 && rows > 0 && dst_byte_offset >= 0 && src_byte_offset >= 0,
              "gaudi::edma_copy_2d_: invalid copy parameters");
  ScopedContext ctx(dev);
  grt_addr_t da = resolve_tensor_addr(dev, dst);
  grt_addr_t sa = resolve_tensor_addr(dev, src);
  da.addr += static_cast<uint64_t>(dst_byte_offset);
  da.patch_offset += dst_byte_offset;
  sa.addr += static_cast<uint64_t>(src_byte_offset);
  sa.patch_offset += src_byte_offset;

  grt_edma_copy_2d_params_t ep{};
  ep.dst = da;
  ep.src = sa;
  ep.row_bytes = static_cast<uint32_t>(row_bytes);
  ep.rows = static_cast<uint32_t>(rows);
  ep.dst_stride = static_cast<uint32_t>(dst_stride);
  ep.src_stride = static_cast<uint32_t>(src_stride);
  const size_t eff_ss = (src_stride == 0) ? static_cast<size_t>(row_bytes) : static_cast<size_t>(src_stride);
  const size_t eff_ds = (dst_stride == 0) ? static_cast<size_t>(row_bytes) : static_cast<size_t>(dst_stride);
  const size_t s_nb = static_cast<size_t>(rows - 1) * eff_ss + static_cast<size_t>(row_bytes);
  const size_t d_nb = static_cast<size_t>(rows - 1) * eff_ds + static_cast<size_t>(row_bytes);
  {
    PreparedOpScope prep_op(ctx, {{sa, s_nb}}, {{da, d_nb}});
    check_grt(grt_stream_edma_copy_2d(ctx, &ep), "grt_stream_edma_copy_2d");
    prep_op.commit();
  }
  return dst;
}

at::Tensor& rms_norm_out_impl(const at::Tensor& x, const at::Tensor& gamma, at::Tensor& out,
                              double eps, double weight_offset) {
  const int dev = require_gaudi_device(x, "rms_norm x");
  require_gaudi_device(gamma, "rms_norm gamma", dev);
  require_gaudi_device(out, "rms_norm out", dev);
  TORCH_CHECK(gamma.is_contiguous() && out.is_contiguous(),
              "gaudi::rms_norm: contiguous gamma and out tensors required");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gamma.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              "gaudi::rms_norm: BF16 tensors required");
  const uint32_t cols = static_cast<uint32_t>(gamma.numel());
  TORCH_CHECK(cols > 0u && (x.numel() % cols) == 0 && out.numel() == x.numel(),
              "gaudi::rms_norm: shape mismatch");
  const uint32_t rows = static_cast<uint32_t>(x.numel() / cols);
  const uint32_t x_row_stride = resolve_2d_row_stride(x, rows, cols, "gaudi::rms_norm x");

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t ga = resolve_tensor_addr(dev, gamma);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_view_span_bytes(x)}, {ga, tensor_nbytes(gamma)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_rms_norm(
                  ctx, xa, ga, oa, rows, cols,
                  static_cast<float>(eps), static_cast<float>(weight_offset), x_row_stride),
              "grt_op_rms_norm");
    prep_op.commit();
  }
  return out;
}

at::Tensor& rms_norm_inplace_impl(at::Tensor& x, const at::Tensor& gamma,
                                  double eps, double weight_offset) {
  return rms_norm_out_impl(x, gamma, x, eps, weight_offset);
}

void fused_add_rms_norm_out_impl(const at::Tensor& x, const at::Tensor& residual,
                                 const at::Tensor& gamma, at::Tensor& residual_out,
                                 at::Tensor& norm_out, double eps, double weight_offset) {
  const int dev = require_gaudi_device(x, "fused_add_rms_norm x");
  require_gaudi_device(residual, "fused_add_rms_norm residual", dev);
  require_gaudi_device(gamma, "fused_add_rms_norm gamma", dev);
  require_gaudi_device(residual_out, "fused_add_rms_norm residual_out", dev);
  require_gaudi_device(norm_out, "fused_add_rms_norm norm_out", dev);
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && gamma.is_contiguous() &&
                  residual_out.is_contiguous() && norm_out.is_contiguous(),
              "gaudi::fused_add_rms_norm: contiguous tensors required");
  const uint32_t cols = static_cast<uint32_t>(gamma.numel());
  TORCH_CHECK(cols > 0u && (x.numel() % cols) == 0 && residual.numel() == x.numel() &&
                  residual_out.numel() == x.numel() && norm_out.numel() == x.numel(),
              "gaudi::fused_add_rms_norm: shape mismatch");
  const uint32_t rows = static_cast<uint32_t>(x.numel() / cols);

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t ra = resolve_tensor_addr(dev, residual);
  const grt_addr_t ga = resolve_tensor_addr(dev, gamma);
  const grt_addr_t roa = resolve_tensor_addr(dev, residual_out);
  const grt_addr_t noa = resolve_tensor_addr(dev, norm_out);
  const size_t xnb = tensor_nbytes(x);
  {
    PreparedOpScope prep_op(ctx, {{xa, xnb}, {ra, xnb}, {ga, tensor_nbytes(gamma)}}, {{roa, xnb}, {noa, xnb}});
    check_grt(grt_op_fused_add_rms_norm(
                  ctx, xa, ra, ga, roa, noa, rows, cols,
                  static_cast<float>(eps), static_cast<float>(weight_offset)),
              "grt_op_fused_add_rms_norm");
    prep_op.commit();
  }
}

at::Tensor& rms_norm_gated_out_impl(const at::Tensor& x, const at::Tensor& gate,
                                    const at::Tensor& gamma, at::Tensor& out,
                                    double eps, bool sigmoid_gate, bool norm_before_gate) {
  const int dev = require_gaudi_device(x, "rms_norm_gated x");
  require_gaudi_device(gate, "rms_norm_gated gate", dev);
  require_gaudi_device(gamma, "rms_norm_gated gamma", dev);
  require_gaudi_device(out, "rms_norm_gated out", dev);
  TORCH_CHECK(gamma.is_contiguous() && out.is_contiguous(),
              "gaudi::rms_norm_gated: contiguous gamma and out tensors required");
  const uint32_t cols = static_cast<uint32_t>(gamma.numel());
  TORCH_CHECK(cols > 0u && (x.numel() % cols) == 0 && gate.numel() == x.numel() && out.numel() == x.numel(),
              "gaudi::rms_norm_gated: shape mismatch");
  const uint32_t rows = static_cast<uint32_t>(x.numel() / cols);
  const uint32_t x_row_stride = resolve_2d_row_stride(x, rows, cols, "gaudi::rms_norm_gated x");
  const uint32_t gate_row_stride =
      resolve_2d_row_stride(gate, rows, cols, "gaudi::rms_norm_gated gate");
  const bool gamma_f32 = (gamma.scalar_type() == at::kFloat);

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t gaa = resolve_tensor_addr(dev, gate);
  const grt_addr_t gma = resolve_tensor_addr(dev, gamma);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_view_span_bytes(x)}, {gaa, tensor_view_span_bytes(gate)},
            {gma, tensor_nbytes(gamma)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_rms_norm_gated(
                  ctx, xa, gaa, gma, oa, rows, cols, static_cast<float>(eps),
                  sigmoid_gate ? 1u : 0u, norm_before_gate ? 1u : 0u, gamma_f32 ? 1u : 0u,
                  x_row_stride, gate_row_stride),
              "grt_op_rms_norm_gated");
    prep_op.commit();
  }
  return out;
}

void rotary_pos_out_impl(const at::Tensor& query, const at::Tensor& key,
                         const at::Tensor& positions, const at::Tensor& cos_sin_cache,
                         at::Tensor& query_out, at::Tensor& key_out, bool is_neox) {
  const int dev = require_gaudi_device(query, "rotary_pos query");
  require_gaudi_device(key, "rotary_pos key", dev);
  require_gaudi_device(positions, "rotary_pos positions", dev);
  require_gaudi_device(cos_sin_cache, "rotary_pos cos_sin_cache", dev);
  require_gaudi_device(query_out, "rotary_pos query_out", dev);
  require_gaudi_device(key_out, "rotary_pos key_out", dev);
  TORCH_CHECK(query.dim() == 3 && key.dim() == 3 && positions.dim() == 1 && cos_sin_cache.dim() == 2,
              "gaudi::rotary_pos: expected query[T,Hq,D], key[T,Hkv,D], positions[T], cos_sin[max_pos,rd]");
  TORCH_CHECK(positions.is_contiguous() && cos_sin_cache.is_contiguous() &&
                  query_out.is_contiguous() && key_out.is_contiguous(),
              "gaudi::rotary_pos: contiguous positions/cos_sin_cache/outputs required");
  const uint32_t q_tok_stride = resolve_3d_tok_stride(query, "gaudi::rotary_pos query");
  const uint32_t k_tok_stride = resolve_3d_tok_stride(key, "gaudi::rotary_pos key");
  const uint32_t T = static_cast<uint32_t>(query.size(0));
  const uint32_t Hq = static_cast<uint32_t>(query.size(1));
  const uint32_t D = static_cast<uint32_t>(query.size(2));
  const uint32_t Hkv = static_cast<uint32_t>(key.size(1));
  const uint32_t max_pos = static_cast<uint32_t>(cos_sin_cache.size(0));
  const uint32_t rd = static_cast<uint32_t>(cos_sin_cache.size(1));
  TORCH_CHECK(key.size(0) == T && key.size(2) == D && positions.size(0) == T &&
                  query_out.sizes() == query.sizes() && key_out.sizes() == key.sizes(),
              "gaudi::rotary_pos: shape mismatch");

  ScopedContext ctx(dev);
  const grt_addr_t qa = resolve_tensor_addr(dev, query);
  const grt_addr_t ka = resolve_tensor_addr(dev, key);
  const grt_addr_t pa = resolve_tensor_addr(dev, positions);
  const grt_addr_t csa = resolve_tensor_addr(dev, cos_sin_cache);
  const grt_addr_t qoa = resolve_tensor_addr(dev, query_out);
  const grt_addr_t koa = resolve_tensor_addr(dev, key_out);
  {
    PreparedOpScope prep_op(ctx, {{qa, tensor_view_span_bytes(query)}, {ka, tensor_view_span_bytes(key)},
            {pa, tensor_nbytes(positions)}, {csa, tensor_nbytes(cos_sin_cache)}}, {{qoa, tensor_nbytes(query_out)}, {koa, tensor_nbytes(key_out)}});
    check_grt(grt_op_rotary_pos(
                  ctx, qa, ka, pa, csa, qoa, koa,
                  T, Hq, Hkv, D, rd, max_pos, is_neox ? 1u : 0u, q_tok_stride, k_tok_stride),
              "grt_op_rotary_pos");
    prep_op.commit();
  }
}

void rotary_pos_inplace_impl(at::Tensor& query, at::Tensor& key,
                             const at::Tensor& positions, const at::Tensor& cos_sin_cache,
                             bool is_neox) {
  rotary_pos_out_impl(query, key, positions, cos_sin_cache, query, key, is_neox);
}

at::Tensor& swiglu_out_impl(const at::Tensor& gate_up, at::Tensor& out, double clamp_limit) {
  const int dev = require_gaudi_device(gate_up, "swiglu gate_up");
  require_gaudi_device(out, "swiglu out", dev);
  TORCH_CHECK(gate_up.is_contiguous() && out.is_contiguous(), "gaudi::swiglu: contiguous required");
  const uint32_t inter_dim = static_cast<uint32_t>(out.size(-1));
  TORCH_CHECK(inter_dim > 0u && gate_up.size(-1) == 2 * inter_dim &&
                  gate_up.numel() == 2 * out.numel(),
              "gaudi::swiglu: shape mismatch");
  const uint32_t rows = static_cast<uint32_t>(out.numel() / inter_dim);
  const auto dt = to_grt_dtype(out.scalar_type(), "gaudi::swiglu");

  ScopedContext ctx(dev);
  const grt_addr_t gua = resolve_tensor_addr(dev, gate_up);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{gua, tensor_nbytes(gate_up)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_swiglu(ctx, gua, oa, rows, inter_dim, dt, static_cast<float>(clamp_limit)),
              "grt_op_swiglu");
    prep_op.commit();
  }
  return out;
}

at::Tensor& gated_mul_add_out_impl(const at::Tensor& x, const at::Tensor& gate, at::Tensor& out,
                                   const std::optional<at::Tensor>& residual_opt,
                                   bool sigmoid_gate, bool gate_is_row_scalar) {
  const int dev = require_gaudi_device(x, "gated_mul_add x");
  require_gaudi_device(gate, "gated_mul_add gate", dev);
  require_gaudi_device(out, "gated_mul_add out", dev);
  TORCH_CHECK(out.is_contiguous(), "gaudi::gated_mul_add: contiguous out required");
  const uint32_t cols = static_cast<uint32_t>(x.size(-1));
  TORCH_CHECK(cols > 0u && (x.numel() % cols) == 0 && out.numel() == x.numel(),
              "gaudi::gated_mul_add: shape mismatch");
  const uint32_t rows = static_cast<uint32_t>(x.numel() / cols);
  TORCH_CHECK(gate.numel() == (gate_is_row_scalar ? static_cast<int64_t>(rows) : x.numel()),
              "gaudi::gated_mul_add: gate size mismatch");
  const uint32_t x_row_stride = resolve_2d_row_stride(x, rows, cols, "gaudi::gated_mul_add x");
  uint32_t gate_row_stride = 0u;
  if (gate_is_row_scalar) {
    TORCH_CHECK(gate.is_contiguous(), "gaudi::gated_mul_add: contiguous row-scalar gate required");
  } else {
    gate_row_stride = resolve_2d_row_stride(gate, rows, cols, "gaudi::gated_mul_add gate");
  }

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t ga = resolve_tensor_addr(dev, gate);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  grt_addr_t ra{0ull, 0ull, 0u, 0ll};
  size_t rnb = 0u;
  if (residual_opt.has_value() && residual_opt->defined()) {
    require_gaudi_device(*residual_opt, "gated_mul_add residual", dev);
    TORCH_CHECK(residual_opt->is_contiguous() && residual_opt->numel() == x.numel(),
                "gaudi::gated_mul_add: residual mismatch");
    ra = resolve_tensor_addr(dev, *residual_opt);
    rnb = tensor_nbytes(*residual_opt);
  }
  const auto dt = to_grt_dtype(x.scalar_type(), "gaudi::gated_mul_add");
  const auto gdt = to_grt_dtype(gate.scalar_type(), "gaudi::gated_mul_add");
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_view_span_bytes(x)}, {ga, tensor_view_span_bytes(gate)}, {ra, rnb}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_gated_mul_add(
                  ctx, xa, ga, ra, oa, rows, cols,
                  sigmoid_gate ? 1u : 0u, gate_is_row_scalar ? 1u : 0u, dt, gdt,
                  x_row_stride, gate_row_stride),
              "grt_op_gated_mul_add");
    prep_op.commit();
  }
  return out;
}

at::Tensor& causal_conv1d_prefill_out_impl(
    const at::Tensor& x, const at::Tensor& weight, const std::optional<at::Tensor>& bias_opt,
    const at::Tensor& query_start_loc, const at::Tensor& cache_indices,
    const at::Tensor& has_initial_state, at::Tensor& conv_state, at::Tensor& out,
    bool apply_silu, int64_t pad_slot_id) {
  const int dev = require_gaudi_device(x, "causal_conv1d_prefill x");
  require_gaudi_device(weight, "causal_conv1d_prefill weight", dev);
  require_gaudi_device(query_start_loc, "causal_conv1d_prefill query_start_loc", dev);
  require_gaudi_device(cache_indices, "causal_conv1d_prefill cache_indices", dev);
  require_gaudi_device(has_initial_state, "causal_conv1d_prefill has_initial_state", dev);
  require_gaudi_device(conv_state, "causal_conv1d_prefill conv_state", dev);
  require_gaudi_device(out, "causal_conv1d_prefill out", dev);
  TORCH_CHECK(x.dim() == 2 && weight.is_contiguous() && query_start_loc.is_contiguous() &&
                  cache_indices.is_contiguous() && has_initial_state.is_contiguous() &&
                  conv_state.is_contiguous() && out.is_contiguous(),
              "gaudi::causal_conv1d_prefill: contiguous weight/metadata/state/out required");

  grt_causal_conv1d_cfg_t ccfg{};
  ccfg.dim = static_cast<uint32_t>(x.size(1));
  ccfg.width = static_cast<uint32_t>(weight.size(0));
  ccfg.state_len = static_cast<uint32_t>(conv_state.size(1));
  ccfg.num_slots = static_cast<uint32_t>(conv_state.size(0));
  ccfg.apply_silu = apply_silu;
  ccfg.pad_slot_id = static_cast<int32_t>(pad_slot_id);
  ccfg.weight_dtype = to_grt_dtype(weight.scalar_type(), "causal_conv1d_prefill");
  const uint32_t x_row_stride = resolve_2d_row_stride(
      x, static_cast<uint32_t>(x.size(0)), ccfg.dim, "gaudi::causal_conv1d_prefill x");

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t wa = resolve_tensor_addr(dev, weight);
  grt_addr_t ba{0ull, 0ull, 0u, 0ll};
  size_t bnb = 0u;
  if (bias_opt.has_value() && bias_opt->defined()) {
    require_gaudi_device(*bias_opt, "causal_conv1d_prefill bias", dev);
    TORCH_CHECK(bias_opt->is_contiguous(), "gaudi::causal_conv1d_prefill: contiguous bias required");
    ba = resolve_tensor_addr(dev, *bias_opt);
    bnb = tensor_nbytes(*bias_opt);
  }
  const grt_addr_t qsla = resolve_tensor_addr(dev, query_start_loc);
  const grt_addr_t cia = resolve_tensor_addr(dev, cache_indices);
  const grt_addr_t hisa = resolve_tensor_addr(dev, has_initial_state);
  const grt_addr_t sta = resolve_tensor_addr(dev, conv_state);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_view_span_bytes(x)}, {wa, tensor_nbytes(weight)}, {ba, bnb},
            {qsla, tensor_nbytes(query_start_loc)}, {cia, tensor_nbytes(cache_indices)},
            {hisa, tensor_nbytes(has_initial_state)}}, {{sta, tensor_nbytes(conv_state)}, {oa, tensor_nbytes(out)}});
    check_grt(grt_op_causal_conv1d_prefill(
                  ctx, &ccfg, xa, wa, ba, qsla, cia, hisa, sta, oa,
                  static_cast<uint32_t>(x.size(0)), static_cast<uint32_t>(cache_indices.size(0)),
                  x_row_stride),
              "grt_op_causal_conv1d_prefill");
    prep_op.commit();
  }
  return out;
}

at::Tensor& causal_conv1d_update_out_impl(
    const at::Tensor& x, const at::Tensor& weight, const std::optional<at::Tensor>& bias_opt,
    const at::Tensor& state_indices, at::Tensor& conv_state, at::Tensor& out,
    bool apply_silu, int64_t pad_slot_id) {
  const int dev = require_gaudi_device(x, "causal_conv1d_update x");
  require_gaudi_device(weight, "causal_conv1d_update weight", dev);
  require_gaudi_device(state_indices, "causal_conv1d_update state_indices", dev);
  require_gaudi_device(conv_state, "causal_conv1d_update conv_state", dev);
  require_gaudi_device(out, "causal_conv1d_update out", dev);
  TORCH_CHECK(x.dim() == 2 && weight.is_contiguous() && state_indices.is_contiguous() &&
                  conv_state.is_contiguous() && out.is_contiguous(),
              "gaudi::causal_conv1d_update: contiguous weight/state_indices/state/out required");

  grt_causal_conv1d_cfg_t ccfg{};
  ccfg.dim = static_cast<uint32_t>(x.size(1));
  ccfg.width = static_cast<uint32_t>(weight.size(0));
  ccfg.state_len = static_cast<uint32_t>(conv_state.size(1));
  ccfg.num_slots = static_cast<uint32_t>(conv_state.size(0));
  ccfg.apply_silu = apply_silu;
  ccfg.pad_slot_id = static_cast<int32_t>(pad_slot_id);
  ccfg.weight_dtype = to_grt_dtype(weight.scalar_type(), "causal_conv1d_update");
  const uint32_t x_row_stride = resolve_2d_row_stride(
      x, static_cast<uint32_t>(x.size(0)), ccfg.dim, "gaudi::causal_conv1d_update x");

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t wa = resolve_tensor_addr(dev, weight);
  grt_addr_t ba{0ull, 0ull, 0u, 0ll};
  size_t bnb = 0u;
  if (bias_opt.has_value() && bias_opt->defined()) {
    require_gaudi_device(*bias_opt, "causal_conv1d_update bias", dev);
    TORCH_CHECK(bias_opt->is_contiguous(), "gaudi::causal_conv1d_update: contiguous bias required");
    ba = resolve_tensor_addr(dev, *bias_opt);
    bnb = tensor_nbytes(*bias_opt);
  }
  const grt_addr_t sia = resolve_tensor_addr(dev, state_indices);
  const grt_addr_t sta = resolve_tensor_addr(dev, conv_state);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_view_span_bytes(x)}, {wa, tensor_nbytes(weight)}, {ba, bnb},
            {sia, tensor_nbytes(state_indices)}}, {{sta, tensor_nbytes(conv_state)}, {oa, tensor_nbytes(out)}});
    check_grt(grt_op_causal_conv1d_update(
                  ctx, &ccfg, xa, wa, ba, sia, sta, oa,
                  static_cast<uint32_t>(x.size(0)), x_row_stride),
              "grt_op_causal_conv1d_update");
    prep_op.commit();
  }
  return out;
}

at::Tensor& causal_conv1d_verify_out_impl(
    const at::Tensor& x, const at::Tensor& weight, const std::optional<at::Tensor>& bias_opt,
    const at::Tensor& state_indices, const at::Tensor& conv_state,
    at::Tensor& inter_conv, at::Tensor& out,
    const std::optional<at::Tensor>& parent_idx_opt,
    bool apply_silu, int64_t pad_slot_id) {
  const int dev = require_gaudi_device(x, "causal_conv1d_verify x");
  require_gaudi_device(weight, "causal_conv1d_verify weight", dev);
  require_gaudi_device(state_indices, "causal_conv1d_verify state_indices", dev);
  require_gaudi_device(conv_state, "causal_conv1d_verify conv_state", dev);
  require_gaudi_device(inter_conv, "causal_conv1d_verify inter_conv", dev);
  require_gaudi_device(out, "causal_conv1d_verify out", dev);
  TORCH_CHECK(x.dim() == 2 && weight.is_contiguous() && state_indices.is_contiguous() &&
                  conv_state.is_contiguous() && inter_conv.is_contiguous() && out.is_contiguous(),
              "gaudi::causal_conv1d_verify: contiguous weight/state_indices/conv_state/inter_conv/out required");
  TORCH_CHECK(inter_conv.dim() == 4,
              "gaudi::causal_conv1d_verify: inter_conv must be 4D [inter_slots, draft_tokens, state_len, dim]");
  const uint32_t batch_size = static_cast<uint32_t>(state_indices.size(0));
  const uint32_t draft_tokens = static_cast<uint32_t>(inter_conv.size(1));
  const uint32_t inter_slots = static_cast<uint32_t>(inter_conv.size(0));
  TORCH_CHECK(static_cast<uint64_t>(x.size(0)) == static_cast<uint64_t>(batch_size) * draft_tokens &&
                  out.sizes() == x.sizes(),
              "gaudi::causal_conv1d_verify: x/out rows must equal batch_size * draft_tokens");
  TORCH_CHECK(inter_conv.size(2) == conv_state.size(1) && inter_conv.size(3) == x.size(1),
              "gaudi::causal_conv1d_verify: inter_conv trailing shape mismatch");

  grt_causal_conv1d_cfg_t ccfg{};
  ccfg.dim = static_cast<uint32_t>(x.size(1));
  ccfg.width = static_cast<uint32_t>(weight.size(0));
  ccfg.state_len = static_cast<uint32_t>(conv_state.size(1));
  ccfg.num_slots = static_cast<uint32_t>(conv_state.size(0));
  ccfg.apply_silu = apply_silu;
  ccfg.pad_slot_id = static_cast<int32_t>(pad_slot_id);
  ccfg.weight_dtype = to_grt_dtype(weight.scalar_type(), "causal_conv1d_verify");
  const uint32_t x_row_stride = resolve_2d_row_stride(
      x, static_cast<uint32_t>(x.size(0)), ccfg.dim, "gaudi::causal_conv1d_verify x");

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t wa = resolve_tensor_addr(dev, weight);
  grt_addr_t ba{0ull, 0ull, 0u, 0ll};
  size_t bnb = 0u;
  if (bias_opt.has_value() && bias_opt->defined()) {
    require_gaudi_device(*bias_opt, "causal_conv1d_verify bias", dev);
    TORCH_CHECK(bias_opt->is_contiguous(), "gaudi::causal_conv1d_verify: contiguous bias required");
    ba = resolve_tensor_addr(dev, *bias_opt);
    bnb = tensor_nbytes(*bias_opt);
  }
  grt_addr_t pa{0ull, 0ull, 0u, 0ll};
  size_t pnb = 0u;
  if (parent_idx_opt.has_value() && parent_idx_opt->defined()) {
    require_gaudi_device(*parent_idx_opt, "causal_conv1d_verify parent_idx", dev);
    TORCH_CHECK(parent_idx_opt->is_contiguous() && parent_idx_opt->scalar_type() == at::kInt &&
                    parent_idx_opt->dim() == 2 && parent_idx_opt->size(0) == batch_size &&
                    parent_idx_opt->size(1) == draft_tokens,
                "gaudi::causal_conv1d_verify: parent_idx must be contiguous INT32 [batch_size, draft_tokens]");
    pa = resolve_tensor_addr(dev, *parent_idx_opt);
    pnb = tensor_nbytes(*parent_idx_opt);
  }
  const grt_addr_t sia = resolve_tensor_addr(dev, state_indices);
  const grt_addr_t sta = resolve_tensor_addr(dev, conv_state);
  const grt_addr_t ica = resolve_tensor_addr(dev, inter_conv);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_view_span_bytes(x)}, {wa, tensor_nbytes(weight)}, {ba, bnb},
            {sia, tensor_nbytes(state_indices)}, {sta, tensor_nbytes(conv_state)}, {pa, pnb}}, {{ica, tensor_nbytes(inter_conv)}, {oa, tensor_nbytes(out)}});
    check_grt(grt_op_causal_conv1d_verify(
                  ctx, &ccfg, xa, wa, ba, sia, sta, ica, oa, pa,
                  batch_size, draft_tokens, inter_slots, x_row_stride),
              "grt_op_causal_conv1d_verify");
    prep_op.commit();
  }
  return out;
}

void delta_rule_prepare_gates_out_impl(
    const at::Tensor& a_raw, const at::Tensor& b_raw,
    const at::Tensor& a_log, const at::Tensor& dt_bias,
    at::Tensor& out_log_decay, at::Tensor& out_beta) {
  const int dev = require_gaudi_device(a_raw, "delta_rule_prepare_gates a_raw");
  require_gaudi_device(b_raw, "delta_rule_prepare_gates b_raw", dev);
  require_gaudi_device(a_log, "delta_rule_prepare_gates a_log", dev);
  require_gaudi_device(dt_bias, "delta_rule_prepare_gates dt_bias", dev);
  require_gaudi_device(out_log_decay, "delta_rule_prepare_gates out_log_decay", dev);
  require_gaudi_device(out_beta, "delta_rule_prepare_gates out_beta", dev);
  TORCH_CHECK(a_raw.dim() == 2 && b_raw.sizes() == a_raw.sizes() &&
                  a_raw.scalar_type() == b_raw.scalar_type() &&
                  a_log.scalar_type() == dt_bias.scalar_type() &&
                  out_log_decay.scalar_type() == at::kFloat &&
                  out_beta.scalar_type() == at::kFloat &&
                  out_log_decay.sizes() == a_raw.sizes() && out_beta.sizes() == a_raw.sizes(),
              "gaudi::delta_rule_prepare_gates: shape/dtype mismatch (outputs must be FP32 [T, Hv])");
  TORCH_CHECK(a_log.is_contiguous() && dt_bias.is_contiguous() &&
                  out_log_decay.is_contiguous() && out_beta.is_contiguous(),
              "gaudi::delta_rule_prepare_gates: contiguous params and outputs required");
  const uint32_t T = static_cast<uint32_t>(a_raw.size(0));
  const uint32_t Hv = static_cast<uint32_t>(a_raw.size(1));
  const uint32_t a_row_stride = resolve_2d_row_stride(
      a_raw, T, Hv, "gaudi::delta_rule_prepare_gates a_raw");
  const uint32_t b_row_stride = resolve_2d_row_stride(
      b_raw, T, Hv, "gaudi::delta_rule_prepare_gates b_raw");

  ScopedContext ctx(dev);
  const grt_addr_t ara = resolve_tensor_addr(dev, a_raw);
  const grt_addr_t bra = resolve_tensor_addr(dev, b_raw);
  const grt_addr_t ala = resolve_tensor_addr(dev, a_log);
  const grt_addr_t dta = resolve_tensor_addr(dev, dt_bias);
  const grt_addr_t ga = resolve_tensor_addr(dev, out_log_decay);
  const grt_addr_t bea = resolve_tensor_addr(dev, out_beta);
  {
    PreparedOpScope prep_op(ctx, {{ara, tensor_view_span_bytes(a_raw)}, {bra, tensor_view_span_bytes(b_raw)},
            {ala, tensor_nbytes(a_log)}, {dta, tensor_nbytes(dt_bias)}}, {{ga, tensor_nbytes(out_log_decay)}, {bea, tensor_nbytes(out_beta)}});
    check_grt(grt_op_delta_rule_prepare_gates(
                  ctx, ara, bra, ala, dta, ga, bea, T, Hv,
                  to_grt_dtype(a_raw.scalar_type(), "delta_rule_prepare_gates"),
                  to_grt_dtype(a_log.scalar_type(), "delta_rule_prepare_gates"),
                  a_row_stride, b_row_stride),
              "grt_op_delta_rule_prepare_gates");
    prep_op.commit();
  }
}

at::Tensor& delta_rule_dispatch(
    bool use_wy,
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& log_decay, const at::Tensor& beta,
    const at::Tensor& query_start_loc, const at::Tensor& cache_indices,
    const at::Tensor& has_initial_state, at::Tensor& ssm_state, at::Tensor& out,
    const std::string& decay_mode, bool l2_norm_qk, std::optional<double> q_scale_opt,
    int64_t pad_slot_id) {
  const int dev = require_gaudi_device(q, "delta_rule q");
  require_gaudi_device(k, "delta_rule k", dev);
  require_gaudi_device(v, "delta_rule v", dev);
  require_gaudi_device(log_decay, "delta_rule log_decay", dev);
  require_gaudi_device(beta, "delta_rule beta", dev);
  require_gaudi_device(query_start_loc, "delta_rule query_start_loc", dev);
  require_gaudi_device(cache_indices, "delta_rule cache_indices", dev);
  require_gaudi_device(has_initial_state, "delta_rule has_initial_state", dev);
  require_gaudi_device(ssm_state, "delta_rule ssm_state", dev);
  require_gaudi_device(out, "delta_rule out", dev);
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 &&
                  log_decay.is_contiguous() && beta.is_contiguous() &&
                  query_start_loc.is_contiguous() && cache_indices.is_contiguous() &&
                  has_initial_state.is_contiguous() && ssm_state.is_contiguous() &&
                  out.is_contiguous(),
              "gaudi::delta_rule: expected 3D q/k/v and contiguous gates/metadata/state/out");
  const uint32_t q_tok_stride = resolve_3d_tok_stride(q, "gaudi::delta_rule q");
  const uint32_t k_tok_stride = resolve_3d_tok_stride(k, "gaudi::delta_rule k");
  const uint32_t v_tok_stride = resolve_3d_tok_stride(v, "gaudi::delta_rule v");

  grt_delta_rule_cfg_t dcfg{};
  dcfg.num_k_heads = static_cast<uint32_t>(q.size(1));
  dcfg.num_v_heads = static_cast<uint32_t>(v.size(1));
  dcfg.head_k_dim = static_cast<uint32_t>(q.size(2));
  dcfg.head_v_dim = static_cast<uint32_t>(v.size(2));
  dcfg.num_slots = static_cast<uint32_t>(ssm_state.size(0));
  dcfg.decay_mode = parse_decay_mode(decay_mode);
  dcfg.state_dtype = to_grt_dtype(ssm_state.scalar_type(), "delta_rule");
  dcfg.l2_norm_qk = l2_norm_qk;
  if (q_scale_opt.has_value()) dcfg.q_scale = static_cast<float>(*q_scale_opt);
  dcfg.pad_slot_id = static_cast<int32_t>(pad_slot_id);

  const uint32_t T = static_cast<uint32_t>(q.size(0));
  const uint32_t B = static_cast<uint32_t>(cache_indices.size(0));

  ScopedContext ctx(dev);
  const grt_addr_t qa = resolve_tensor_addr(dev, q);
  const grt_addr_t ka = resolve_tensor_addr(dev, k);
  const grt_addr_t va = resolve_tensor_addr(dev, v);
  const grt_addr_t ga = resolve_tensor_addr(dev, log_decay);
  const grt_addr_t ba = resolve_tensor_addr(dev, beta);
  const grt_addr_t qsla = resolve_tensor_addr(dev, query_start_loc);
  const grt_addr_t cia = resolve_tensor_addr(dev, cache_indices);
  const grt_addr_t hisa = resolve_tensor_addr(dev, has_initial_state);
  const grt_addr_t sta = resolve_tensor_addr(dev, ssm_state);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  size_t sram_bytes = 0u;
  {
    PreparedOpScope prep_op(
        ctx,
        {{qa, tensor_view_span_bytes(q)}, {ka, tensor_view_span_bytes(k)},
         {va, tensor_view_span_bytes(v)},
         {ga, tensor_nbytes(log_decay)}, {ba, tensor_nbytes(beta)},
         {qsla, tensor_nbytes(query_start_loc)}, {cia, tensor_nbytes(cache_indices)},
         {hisa, tensor_nbytes(has_initial_state)}},
        {{sta, tensor_nbytes(ssm_state)}, {oa, tensor_nbytes(out)}});
    if (use_wy) {
      check_grt(grt_op_delta_rule_prefill_wy(
                    ctx, &dcfg, qa, ka, va, ga, ba, qsla, cia, hisa, sta, oa,
                    T, B, q_tok_stride, k_tok_stride, v_tok_stride, &sram_bytes),
                "grt_op_delta_rule_prefill_wy");
    } else {
      check_grt(grt_op_delta_rule_recurrent(
                    ctx, &dcfg, qa, ka, va, ga, ba, qsla, cia, hisa, sta, oa,
                    T, B, q_tok_stride, k_tok_stride, v_tok_stride),
                "grt_op_delta_rule_recurrent");
    }
    prep_op.commit(sram_bytes);
  }
  return out;
}

at::Tensor& delta_rule_recurrent_out_impl(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& log_decay, const at::Tensor& beta,
    const at::Tensor& query_start_loc, const at::Tensor& cache_indices,
    const at::Tensor& has_initial_state, at::Tensor& ssm_state, at::Tensor& out,
    const std::string& decay_mode, bool l2_norm_qk, std::optional<double> q_scale_opt,
    int64_t pad_slot_id) {
  return delta_rule_dispatch(false, q, k, v, log_decay, beta, query_start_loc,
                             cache_indices, has_initial_state, ssm_state, out,
                             decay_mode, l2_norm_qk, q_scale_opt, pad_slot_id);
}

at::Tensor& delta_rule_prefill_wy_out_impl(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& log_decay, const at::Tensor& beta,
    const at::Tensor& query_start_loc, const at::Tensor& cache_indices,
    const at::Tensor& has_initial_state, at::Tensor& ssm_state, at::Tensor& out,
    bool l2_norm_qk, std::optional<double> q_scale_opt, int64_t pad_slot_id) {
  return delta_rule_dispatch(true, q, k, v, log_decay, beta, query_start_loc,
                             cache_indices, has_initial_state, ssm_state, out,
                             "scalar", l2_norm_qk, q_scale_opt, pad_slot_id);
}

at::Tensor& delta_rule_verify_out_impl(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& log_decay, const at::Tensor& beta,
    const at::Tensor& cache_indices, const at::Tensor& ssm_state,
    at::Tensor& inter_ssm, at::Tensor& out,
    const std::optional<at::Tensor>& parent_idx_opt,
    const std::string& decay_mode, bool l2_norm_qk, std::optional<double> q_scale_opt,
    int64_t pad_slot_id) {
  const int dev = require_gaudi_device(q, "delta_rule_verify q");
  require_gaudi_device(k, "delta_rule_verify k", dev);
  require_gaudi_device(v, "delta_rule_verify v", dev);
  require_gaudi_device(log_decay, "delta_rule_verify log_decay", dev);
  require_gaudi_device(beta, "delta_rule_verify beta", dev);
  require_gaudi_device(cache_indices, "delta_rule_verify cache_indices", dev);
  require_gaudi_device(ssm_state, "delta_rule_verify ssm_state", dev);
  require_gaudi_device(inter_ssm, "delta_rule_verify inter_ssm", dev);
  require_gaudi_device(out, "delta_rule_verify out", dev);
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 &&
                  log_decay.is_contiguous() && beta.is_contiguous() &&
                  cache_indices.is_contiguous() && ssm_state.is_contiguous() &&
                  inter_ssm.is_contiguous() && out.is_contiguous(),
              "gaudi::delta_rule_verify: expected 3D q/k/v and contiguous gates/metadata/states/out");
  TORCH_CHECK(inter_ssm.dim() == 5 && inter_ssm.scalar_type() == ssm_state.scalar_type(),
              "gaudi::delta_rule_verify: inter_ssm must be 5D [inter_slots, draft_tokens, HV, V, K] matching ssm_state dtype");
  const uint32_t batch_size = static_cast<uint32_t>(cache_indices.size(0));
  const uint32_t inter_slots = static_cast<uint32_t>(inter_ssm.size(0));
  const uint32_t draft_tokens = static_cast<uint32_t>(inter_ssm.size(1));
  TORCH_CHECK(static_cast<uint64_t>(q.size(0)) == static_cast<uint64_t>(batch_size) * draft_tokens &&
                  out.sizes() == v.sizes(),
              "gaudi::delta_rule_verify: q/out token count must equal batch_size * draft_tokens");
  const uint32_t q_tok_stride = resolve_3d_tok_stride(q, "gaudi::delta_rule_verify q");
  const uint32_t k_tok_stride = resolve_3d_tok_stride(k, "gaudi::delta_rule_verify k");
  const uint32_t v_tok_stride = resolve_3d_tok_stride(v, "gaudi::delta_rule_verify v");

  grt_delta_rule_cfg_t dcfg{};
  dcfg.num_k_heads = static_cast<uint32_t>(q.size(1));
  dcfg.num_v_heads = static_cast<uint32_t>(v.size(1));
  dcfg.head_k_dim = static_cast<uint32_t>(q.size(2));
  dcfg.head_v_dim = static_cast<uint32_t>(v.size(2));
  dcfg.num_slots = static_cast<uint32_t>(ssm_state.size(0));
  dcfg.decay_mode = parse_decay_mode(decay_mode);
  dcfg.state_dtype = to_grt_dtype(ssm_state.scalar_type(), "delta_rule_verify");
  dcfg.l2_norm_qk = l2_norm_qk;
  if (q_scale_opt.has_value()) dcfg.q_scale = static_cast<float>(*q_scale_opt);
  dcfg.pad_slot_id = static_cast<int32_t>(pad_slot_id);

  ScopedContext ctx(dev);
  const grt_addr_t qa = resolve_tensor_addr(dev, q);
  const grt_addr_t ka = resolve_tensor_addr(dev, k);
  const grt_addr_t va = resolve_tensor_addr(dev, v);
  const grt_addr_t ga = resolve_tensor_addr(dev, log_decay);
  const grt_addr_t ba = resolve_tensor_addr(dev, beta);
  const grt_addr_t cia = resolve_tensor_addr(dev, cache_indices);
  const grt_addr_t sta = resolve_tensor_addr(dev, ssm_state);
  const grt_addr_t isa = resolve_tensor_addr(dev, inter_ssm);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  grt_addr_t pa{0ull, 0ull, 0u, 0ll};
  size_t pnb = 0u;
  if (parent_idx_opt.has_value() && parent_idx_opt->defined()) {
    require_gaudi_device(*parent_idx_opt, "delta_rule_verify parent_idx", dev);
    TORCH_CHECK(parent_idx_opt->is_contiguous() && parent_idx_opt->scalar_type() == at::kInt &&
                    parent_idx_opt->dim() == 2 && parent_idx_opt->size(0) == batch_size &&
                    parent_idx_opt->size(1) == draft_tokens,
                "gaudi::delta_rule_verify: parent_idx must be contiguous INT32 [batch_size, draft_tokens]");
    pa = resolve_tensor_addr(dev, *parent_idx_opt);
    pnb = tensor_nbytes(*parent_idx_opt);
  }

  {
    PreparedOpScope prep_op(ctx, {{qa, tensor_view_span_bytes(q)}, {ka, tensor_view_span_bytes(k)},
            {va, tensor_view_span_bytes(v)}, {ga, tensor_nbytes(log_decay)},
            {ba, tensor_nbytes(beta)}, {cia, tensor_nbytes(cache_indices)},
            {sta, tensor_nbytes(ssm_state)}, {pa, pnb}}, {{isa, tensor_nbytes(inter_ssm)}, {oa, tensor_nbytes(out)}});
    check_grt(grt_op_delta_rule_verify(
                  ctx, &dcfg, qa, ka, va, ga, ba, cia, sta, isa, oa, pa,
                  batch_size, draft_tokens, inter_slots,
                  q_tok_stride, k_tok_stride, v_tok_stride),
              "grt_op_delta_rule_verify");
    prep_op.commit();
  }
  return out;
}

at::Tensor& state_pool_spec_commit_impl(
    at::Tensor& dst_pool, const at::Tensor& src_inter,
    const at::Tensor& dst_slots, const at::Tensor& src_steps,
    const std::optional<at::Tensor>& track_dst_slots_opt,
    const std::optional<at::Tensor>& track_src_steps_opt,
    int64_t pad_slot_id) {
  const int dev = require_gaudi_device(dst_pool, "state_pool_spec_commit dst_pool");
  require_gaudi_device(src_inter, "state_pool_spec_commit src_inter", dev);
  require_gaudi_device(dst_slots, "state_pool_spec_commit dst_slots", dev);
  require_gaudi_device(src_steps, "state_pool_spec_commit src_steps", dev);
  TORCH_CHECK(dst_pool.is_contiguous() && src_inter.is_contiguous() &&
                  dst_slots.is_contiguous() && src_steps.is_contiguous(),
              "gaudi::state_pool_spec_commit_: contiguous tensors required");
  TORCH_CHECK(dst_pool.dim() >= 3 && src_inter.dim() == dst_pool.dim() + 1 &&
                  dst_pool.size(0) == src_inter.size(0) &&
                  dst_pool.scalar_type() == src_inter.scalar_type(),
              "gaudi::state_pool_spec_commit_: dst_pool [L, S, ...] vs src_inter [L, BS_max, K, ...] mismatch");
  TORCH_CHECK(dst_slots.dim() == 1 && src_steps.dim() == 1 &&
                  dst_slots.size(0) == src_steps.size(0) &&
                  dst_slots.scalar_type() == at::kInt && src_steps.scalar_type() == at::kInt,
              "gaudi::state_pool_spec_commit_: dst_slots and src_steps must be 1D INT32 [batch_size]");
  int64_t state_elems = 1;
  for (int64_t d = 2; d < dst_pool.dim(); ++d) {
    TORCH_CHECK(dst_pool.size(d) == src_inter.size(d + 1),
                "gaudi::state_pool_spec_commit_: trailing state shape mismatch at dim ", d);
    state_elems *= dst_pool.size(d);
  }
  const int64_t state_bytes64 = state_elems * static_cast<int64_t>(dst_pool.element_size());
  TORCH_CHECK(state_bytes64 > 0 && state_bytes64 <= std::numeric_limits<uint32_t>::max(),
              "gaudi::state_pool_spec_commit_: state_bytes out of range");

  const uint32_t num_layers = static_cast<uint32_t>(dst_pool.size(0));
  const uint32_t dst_num_slots = static_cast<uint32_t>(dst_pool.size(1));
  const uint32_t inter_num_slots = static_cast<uint32_t>(src_inter.size(1));
  const uint32_t draft_tokens = static_cast<uint32_t>(src_inter.size(2));
  const uint32_t batch_size = static_cast<uint32_t>(dst_slots.size(0));
  if (num_layers == 0u || batch_size == 0u) return dst_pool;

  ScopedContext ctx(dev);
  const grt_addr_t da = resolve_tensor_addr(dev, dst_pool);
  const grt_addr_t sa = resolve_tensor_addr(dev, src_inter);
  const grt_addr_t sla = resolve_tensor_addr(dev, dst_slots);
  const grt_addr_t sta = resolve_tensor_addr(dev, src_steps);
  grt_addr_t tsla{0ull, 0ull, 0u, 0ll};
  grt_addr_t tsta{0ull, 0ull, 0u, 0ll};
  size_t tsl_nb = 0u, tst_nb = 0u;
  if (track_dst_slots_opt.has_value() && track_dst_slots_opt->defined() &&
      track_src_steps_opt.has_value() && track_src_steps_opt->defined()) {
    require_gaudi_device(*track_dst_slots_opt, "state_pool_spec_commit track_dst_slots", dev);
    require_gaudi_device(*track_src_steps_opt, "state_pool_spec_commit track_src_steps", dev);
    TORCH_CHECK(track_dst_slots_opt->is_contiguous() && track_src_steps_opt->is_contiguous() &&
                    track_dst_slots_opt->scalar_type() == at::kInt &&
                    track_src_steps_opt->scalar_type() == at::kInt &&
                    track_dst_slots_opt->numel() == batch_size &&
                    track_src_steps_opt->numel() == batch_size,
                "gaudi::state_pool_spec_commit_: track tensors must be contiguous INT32 [batch_size]");
    tsla = resolve_tensor_addr(dev, *track_dst_slots_opt);
    tsta = resolve_tensor_addr(dev, *track_src_steps_opt);
    tsl_nb = tensor_nbytes(*track_dst_slots_opt);
    tst_nb = tensor_nbytes(*track_src_steps_opt);
  }

  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src_inter)}, {sla, tensor_nbytes(dst_slots)},
            {sta, tensor_nbytes(src_steps)}, {tsla, tsl_nb}, {tsta, tst_nb}}, {{da, tensor_nbytes(dst_pool)}});
    check_grt(grt_op_state_pool_spec_commit(
                  ctx, da, sa, sla, sta, tsla, tsta,
                  num_layers, dst_num_slots, inter_num_slots, draft_tokens,
                  static_cast<uint32_t>(state_bytes64), batch_size, static_cast<int32_t>(pad_slot_id)),
              "grt_op_state_pool_spec_commit");
    prep_op.commit();
  }
  return dst_pool;
}

at::Tensor& moe_block_out_impl(
    const at::Tensor& x, const at::Tensor& w_router,
    const at::Tensor& w13, const at::Tensor& w2, at::Tensor& out,
    int64_t top_k,
    const std::optional<at::Tensor>& correction_bias_opt,
    const std::optional<at::Tensor>& w13_scale_opt,
    const std::optional<at::Tensor>& w2_scale_opt,
    const std::optional<at::Tensor>& residual_opt,
    const std::optional<at::Tensor>& hbm_workspace_opt,
    int64_t local_begin, int64_t local_experts,
    const std::string& quant_mode, const std::string& scoring_mode,
    const std::string& act_mode, const std::string& exec_mode,
    int64_t mme_capacity, bool renormalize, double routed_scale, double clamp_limit) {
  const int dev = require_gaudi_device(x, "moe_block x");
  require_gaudi_device(w_router, "moe_block w_router", dev);
  require_gaudi_device(w13, "moe_block w13", dev);
  require_gaudi_device(w2, "moe_block w2", dev);
  require_gaudi_device(out, "moe_block out", dev);

  grt_moe_config_t mcfg{};
  mcfg.num_tokens = static_cast<uint32_t>(x.size(0));
  mcfg.hidden_dim = static_cast<uint32_t>(x.size(1));
  mcfg.inter_dim = static_cast<uint32_t>(w2.size(1));
  mcfg.num_experts = static_cast<uint32_t>(w_router.size(0));
  mcfg.top_k = static_cast<uint32_t>(top_k);
  mcfg.local_begin = static_cast<uint32_t>(local_begin);
  mcfg.local_experts = (local_experts > 0) ? static_cast<uint32_t>(local_experts)
                                           : static_cast<uint32_t>(w13.size(0));
  mcfg.quant_mode = parse_moe_quant(quant_mode);
  mcfg.scoring_mode = parse_moe_scoring(scoring_mode);
  mcfg.act_mode = parse_moe_act(act_mode);
  mcfg.exec_mode = parse_moe_exec(exec_mode);
  mcfg.mme_capacity = static_cast<uint32_t>(mme_capacity);
  mcfg.renormalize = renormalize;
  mcfg.routed_scale = static_cast<float>(routed_scale);
  mcfg.clamp_limit = static_cast<float>(clamp_limit);
  mcfg.out_dtype = to_grt_dtype(out.scalar_type(), "moe_block");

  ScopedContext ctx(dev);
  const size_t sram_used = static_cast<size_t>(grt_context_sram_used(ctx));
  const size_t sram_cap = static_cast<size_t>(grt_context_sram_capacity(ctx));
  const size_t aligned_used = (sram_used + 255u) & ~size_t(255u);
  const size_t aligned_rem = (aligned_used <= sram_cap) ? (sram_cap - aligned_used) : 0u;
  grt_moe_plan_info_t plan{};
  check_grt(grt_moe_plan_compute(&mcfg, aligned_rem, &plan), "grt_moe_plan_compute");

  auto opt_addr = [&](const std::optional<at::Tensor>& opt, const char* nm, size_t& nb) -> grt_addr_t {
    if (opt.has_value() && opt->defined()) {
      require_gaudi_device(*opt, nm, dev);
      nb = tensor_nbytes(*opt);
      return resolve_tensor_addr(dev, *opt);
    }
    nb = 0u;
    return grt_addr_t{0ull, 0ull, 0u, 0ll};
  };

  size_t cb_nb = 0u, w13s_nb = 0u, w2s_nb = 0u, res_nb = 0u, ws_nb = 0u;
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t wra = resolve_tensor_addr(dev, w_router);
  const grt_addr_t cba = opt_addr(correction_bias_opt, "moe_block correction_bias", cb_nb);
  const grt_addr_t w13a = resolve_tensor_addr(dev, w13);
  const grt_addr_t w13sa = opt_addr(w13_scale_opt, "moe_block w13_scale", w13s_nb);
  const grt_addr_t w2a = resolve_tensor_addr(dev, w2);
  const grt_addr_t w2sa = opt_addr(w2_scale_opt, "moe_block w2_scale", w2s_nb);
  const grt_addr_t resa = opt_addr(residual_opt, "moe_block residual", res_nb);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const grt_addr_t wsa = opt_addr(hbm_workspace_opt, "moe_block hbm_workspace", ws_nb);

  if (!plan.fits_in_sram) {
    TORCH_CHECK(ws_nb >= plan.workspace_bytes,
                "gaudi::moe_block: hbm_workspace too small (have ", ws_nb,
                " bytes, need >= ", plan.workspace_bytes, " bytes)");
  }

  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(x)}, {wra, tensor_nbytes(w_router)}, {cba, cb_nb},
            {w13a, tensor_nbytes(w13)}, {w13sa, w13s_nb},
            {w2a, tensor_nbytes(w2)}, {w2sa, w2s_nb}, {resa, res_nb}}, {{oa, tensor_nbytes(out)}, {wsa, plan.fits_in_sram ? 0u : plan.workspace_bytes}}, plan.sram_workspace_bytes);
    check_grt(grt_op_moe_block(
                  ctx, &mcfg, xa, wra, cba, w13a, w13sa, w2a, w2sa, resa, oa, wsa),
              "grt_op_moe_block");
    prep_op.commit();
  }
  return out;
}

std::tuple<at::Tensor, at::Tensor> moe_router_topk_out_impl(
    const at::Tensor& logits,
    at::Tensor& out_weights,
    at::Tensor& out_ids,
    int64_t top_k,
    const std::optional<at::Tensor>& correction_bias_opt,
    const std::string& scoring_mode,
    bool renormalize,
    double routed_scale,
    const std::optional<at::Tensor>& num_token_non_padded_opt) {
  const int dev = require_gaudi_device(logits, "moe_router_topk logits");
  require_gaudi_device(out_weights, "moe_router_topk out_weights", dev);
  require_gaudi_device(out_ids, "moe_router_topk out_ids", dev);
  TORCH_CHECK(logits.dim() == 2 && logits.is_contiguous() &&
                  (logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kBFloat16),
              "gaudi::moe_router_topk_out: logits must be contiguous 2D [T, E] FP32 or BF16");
  const uint32_t rows = static_cast<uint32_t>(logits.size(0));
  const uint32_t num_experts = static_cast<uint32_t>(logits.size(1));
  TORCH_CHECK(top_k > 0 && static_cast<uint32_t>(top_k) <= num_experts,
              "gaudi::moe_router_topk_out: invalid top_k=", top_k, " for num_experts=", num_experts);
  TORCH_CHECK(out_weights.sizes() == at::IntArrayRef({rows, top_k}) &&
                  out_weights.is_contiguous() && out_weights.scalar_type() == at::kFloat,
              "gaudi::moe_router_topk_out: out_weights must be contiguous [T, K] FP32");
  TORCH_CHECK(out_ids.sizes() == at::IntArrayRef({rows, top_k}) &&
                  out_ids.is_contiguous() && out_ids.scalar_type() == at::kInt,
              "gaudi::moe_router_topk_out: out_ids must be contiguous [T, K] INT32");
  if (rows == 0u) return {out_weights, out_ids};

  const bool has_cb = correction_bias_opt.has_value() && correction_bias_opt->defined();
  size_t cb_nb = 0u;
  grt_addr_t cba{0ull, 0ull, 0u, 0ll};
  if (has_cb) {
    require_gaudi_device(*correction_bias_opt, "moe_router_topk correction_bias", dev);
    TORCH_CHECK(correction_bias_opt->sizes() == at::IntArrayRef({num_experts}) &&
                    correction_bias_opt->is_contiguous() &&
                    correction_bias_opt->scalar_type() == at::kFloat,
                "gaudi::moe_router_topk_out: correction_bias must be contiguous [E] FP32");
    cb_nb = tensor_nbytes(*correction_bias_opt);
    cba = resolve_tensor_addr(dev, *correction_bias_opt);
  }

  const bool has_vr =
      num_token_non_padded_opt.has_value() && num_token_non_padded_opt->defined();
  bool vr_is_i64 = false;
  size_t vr_nb = 0u;
  grt_addr_t vra{0ull, 0ull, 0u, 0ll};
  if (has_vr) {
    require_gaudi_device(*num_token_non_padded_opt, "moe_router_topk num_token_non_padded", dev);
    TORCH_CHECK(num_token_non_padded_opt->numel() == 1 &&
                    num_token_non_padded_opt->is_contiguous() &&
                    (num_token_non_padded_opt->scalar_type() == at::kInt ||
                     num_token_non_padded_opt->scalar_type() == at::kLong),
                "gaudi::moe_router_topk_out: num_token_non_padded must be contiguous 1-element INT32 or INT64");
    vr_is_i64 = (num_token_non_padded_opt->scalar_type() == at::kLong);
    vr_nb = tensor_nbytes(*num_token_non_padded_opt);
    vra = resolve_tensor_addr(dev, *num_token_non_padded_opt);
  }

  ScopedContext ctx(dev);
  const grt_addr_t la = resolve_tensor_addr(dev, logits);
  const grt_addr_t wa = resolve_tensor_addr(dev, out_weights);
  const grt_addr_t ia = resolve_tensor_addr(dev, out_ids);

  std::vector<TensorSpan> reads = {{la, tensor_nbytes(logits)}};
  if (has_cb) reads.push_back({cba, cb_nb});
  if (has_vr) reads.push_back({vra, vr_nb});
  {
    PreparedOpScope prep_op(ctx, reads, {{wa, tensor_nbytes(out_weights)}, {ia, tensor_nbytes(out_ids)}});
    check_grt(grt_op_moe_router_topk_masked(
                  ctx, la, has_cb ? cba : kNullGrtAddr, wa, ia,
                  rows, num_experts, static_cast<uint32_t>(top_k),
                  parse_moe_scoring(scoring_mode), renormalize ? 1u : 0u,
                  static_cast<float>(routed_scale),
                  to_grt_dtype(logits.scalar_type(), "moe_router_topk"),
                  has_vr ? vra : kNullGrtAddr, vr_is_i64 ? 1u : 0u),
              "grt_op_moe_router_topk_masked");
    prep_op.commit();
  }
  return {out_weights, out_ids};
}

// Strongly-typed, device-scoped bounded LRU of parameterized GraphExec plans for
// Eager HybridMme MoE calls (avoids rebuilding Static-CQ QMAN descriptors per layer
// while keeping GaudiRT KernelCache strictly scoped to compiled TPC kernels).
struct MoeEagerPlanKey {
  uint32_t num_tokens = 0;
  uint32_t hidden_dim = 0;
  uint32_t inter_dim = 0;
  uint32_t top_k = 0;
  uint32_t num_experts = 0;
  uint32_t local_begin = 0;
  uint32_t local_experts = 0;
  uint32_t mme_cap = 0;
  uint32_t mme_num_tiles = 0;
  uint32_t mme_chunk_experts = 0;
  uint32_t mme_deq_w13_grp = 0;
  uint32_t mme_deq_w2_grp = 0;
  uint32_t max_local_pairs = 0;
  uint32_t clamp_bits = 0;
  uint8_t quant_mode = 0;
  uint8_t act_mode = 0;
  uint8_t out_dtype = 0;
  uint8_t flags = 0;  // bit0:zero_ovf, bit1:fits_sram, bit2:split_sram, bit3:x_is_out, bit4:has_scales
  uint16_t align128_mask = 0;
  uint64_t sram_hot_addr = 0;

  bool operator==(const MoeEagerPlanKey& o) const noexcept {
    return num_tokens == o.num_tokens && hidden_dim == o.hidden_dim &&
           inter_dim == o.inter_dim && top_k == o.top_k &&
           num_experts == o.num_experts && local_begin == o.local_begin &&
           local_experts == o.local_experts && mme_cap == o.mme_cap &&
           mme_num_tiles == o.mme_num_tiles && mme_chunk_experts == o.mme_chunk_experts &&
           mme_deq_w13_grp == o.mme_deq_w13_grp && mme_deq_w2_grp == o.mme_deq_w2_grp &&
           max_local_pairs == o.max_local_pairs &&
           clamp_bits == o.clamp_bits && quant_mode == o.quant_mode &&
           act_mode == o.act_mode && out_dtype == o.out_dtype &&
           flags == o.flags && align128_mask == o.align128_mask &&
           sram_hot_addr == o.sram_hot_addr;
  }
};

struct MoeEagerPlanKeyHash {
  size_t operator()(const MoeEagerPlanKey& k) const noexcept {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) noexcept {
      h ^= v;
      h *= 1099511628211ull;
    };
    mix((uint64_t(k.num_tokens) << 32) | k.hidden_dim);
    mix((uint64_t(k.inter_dim) << 32) | (uint64_t(k.top_k) << 16) | k.local_experts);
    mix((uint64_t(k.num_experts) << 32) | k.local_begin);
    mix((uint64_t(k.mme_cap) << 32) | k.mme_num_tiles);
    mix((uint64_t(k.mme_chunk_experts) << 32) | (uint64_t(k.mme_deq_w13_grp) << 16) |
        k.mme_deq_w2_grp);
    mix((uint64_t(k.max_local_pairs) << 32) | k.clamp_bits);
    mix((uint64_t(k.quant_mode) << 24) |
        (uint64_t(k.act_mode) << 16) | (uint64_t(k.out_dtype) << 8) | k.flags);
    mix((uint64_t(k.align128_mask) << 48) ^ k.sram_hot_addr);
    return static_cast<size_t>(h);
  }
};

struct MoeEagerPlanEntry {
  grt_graph_t* graph = nullptr;
  std::vector<grt_addr_t> addr_params;
  grt_patch_slot_t valid_tokens_srf{0ull, 0u, 0u};
  ~MoeEagerPlanEntry() noexcept {
    if (graph) grt_graph_destroy(graph);
  }
};

struct DeviceMoePlanCache {
  static constexpr size_t kMaxEntries = 32u;
  std::mutex mu;
  std::list<std::pair<MoeEagerPlanKey, std::shared_ptr<MoeEagerPlanEntry>>> lru;
  std::unordered_map<
      MoeEagerPlanKey,
      std::list<std::pair<MoeEagerPlanKey, std::shared_ptr<MoeEagerPlanEntry>>>::iterator,
      MoeEagerPlanKeyHash>
      index;

  std::shared_ptr<MoeEagerPlanEntry> find(const MoeEagerPlanKey& key) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = index.find(key);
    if (it == index.end()) return nullptr;
    lru.splice(lru.begin(), lru, it->second);
    return it->second->second;
  }

  void insert(const MoeEagerPlanKey& key, std::shared_ptr<MoeEagerPlanEntry> entry) {
    // Destroy replaced/evicted entries outside `mu` so ~MoeEagerPlanEntry() ->
    // grt_graph_destroy() (which acquires ctx_mu) cannot invert lock order with mu.
    std::shared_ptr<MoeEagerPlanEntry> evicted;
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = index.find(key); it != index.end()) {
      evicted = std::move(it->second->second);
      it->second->second = std::move(entry);
      lru.splice(lru.begin(), lru, it->second);
      return;
    }
    if (lru.size() >= kMaxEntries) {
      evicted = std::move(lru.back().second);
      index.erase(lru.back().first);
      lru.pop_back();
    }
    lru.emplace_front(key, std::move(entry));
    index.emplace(key, lru.begin());
  }

  void clear() {
    decltype(lru) evicted;
    {
      std::lock_guard<std::mutex> lk(mu);
      index.clear();
      evicted.swap(lru);
    }
  }
};

DeviceMoePlanCache g_moe_eager_plans[kMaxGaudiDevices];

}  // namespace

void clear_eager_op_plans(int device_idx) {
  if (device_idx >= 0 && device_idx < kMaxGaudiDevices) {
    g_moe_eager_plans[device_idx].clear();
  }
}

void clear_all_eager_op_plans() {
  for (int d = 0; d < kMaxGaudiDevices; ++d) {
    g_moe_eager_plans[d].clear();
  }
}

namespace {

at::Tensor& moe_routed_experts_out_impl(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w13,
    const at::Tensor& w2,
    at::Tensor& out,
    const std::optional<at::Tensor>& w13_scale_opt,
    const std::optional<at::Tensor>& w2_scale_opt,
    const std::optional<at::Tensor>& hbm_workspace_opt,
    int64_t num_experts,
    int64_t local_begin,
    int64_t local_experts,
    const std::string& quant_mode,
    const std::string& act_mode,
    const std::string& exec_mode,
    int64_t mme_capacity,
    double clamp_limit,
    int64_t max_local_pairs) {
  const int dev = require_gaudi_device(x, "moe_routed_experts x");
  require_gaudi_device(topk_ids, "moe_routed_experts topk_ids", dev);
  require_gaudi_device(topk_weights, "moe_routed_experts topk_weights", dev);
  require_gaudi_device(w13, "moe_routed_experts w13", dev);
  require_gaudi_device(w2, "moe_routed_experts w2", dev);
  require_gaudi_device(out, "moe_routed_experts out", dev);
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
              "gaudi::moe_routed_experts_out: x must be contiguous 2D [T, H] BF16");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.is_contiguous() && topk_ids.scalar_type() == at::kInt &&
                  topk_ids.size(0) == x.size(0),
              "gaudi::moe_routed_experts_out: topk_ids must be contiguous [T, K] INT32");
  TORCH_CHECK(topk_weights.sizes() == topk_ids.sizes() && topk_weights.is_contiguous() &&
                  topk_weights.scalar_type() == at::kFloat,
              "gaudi::moe_routed_experts_out: topk_weights must be contiguous [T, K] FP32");
  TORCH_CHECK(w13.dim() == 3 && w2.dim() == 3 && w13.is_contiguous() && w2.is_contiguous(),
              "gaudi::moe_routed_experts_out: w13 and w2 must be contiguous 3D");
  TORCH_CHECK(out.sizes() == x.sizes() && out.is_contiguous() &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
              "gaudi::moe_routed_experts_out: out must be contiguous [T, H] BF16 or FP32");
  if (x.size(0) == 0) return out;
  TORCH_CHECK(max_local_pairs >= 0 &&
                  max_local_pairs <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
              "gaudi::moe_routed_experts_out: max_local_pairs out of uint32 range");
  const uint32_t eff_max_local_pairs = static_cast<uint32_t>(max_local_pairs);

  const uint32_t eff_local = (local_experts > 0) ? static_cast<uint32_t>(local_experts)
                                                 : static_cast<uint32_t>(w13.size(0));
  const uint32_t eff_begin = static_cast<uint32_t>(local_begin);
  const uint32_t eff_total = (num_experts > 0) ? static_cast<uint32_t>(num_experts)
                                               : (eff_begin + eff_local);

  grt_moe_config_t mcfg{};
  mcfg.num_tokens = static_cast<uint32_t>(x.size(0));
  mcfg.hidden_dim = static_cast<uint32_t>(x.size(1));
  mcfg.inter_dim = static_cast<uint32_t>(w2.size(1));
  mcfg.num_experts = eff_total;
  mcfg.top_k = static_cast<uint32_t>(topk_ids.size(1));
  mcfg.local_begin = eff_begin;
  mcfg.local_experts = eff_local;
  mcfg.quant_mode = parse_moe_quant(quant_mode);
  mcfg.act_mode = parse_moe_act(act_mode);
  mcfg.exec_mode = parse_moe_exec(exec_mode);
  mcfg.mme_capacity = static_cast<uint32_t>(mme_capacity);
  mcfg.clamp_limit = static_cast<float>(clamp_limit);
  mcfg.out_dtype = to_grt_dtype(out.scalar_type(), "moe_routed_experts");

  ScopedContext ctx(dev);
  const size_t sram_used = static_cast<size_t>(grt_context_sram_used(ctx));
  const size_t sram_cap = static_cast<size_t>(grt_context_sram_capacity(ctx));
  const size_t aligned_used = (sram_used + 255u) & ~size_t(255u);
  const size_t aligned_rem = (aligned_used <= sram_cap) ? (sram_cap - aligned_used) : 0u;
  grt_moe_plan_info_t plan{};
  check_grt(grt_moe_plan_compute_v2(&mcfg, eff_max_local_pairs, aligned_rem, &plan),
            "grt_moe_plan_compute_v2");

  auto opt_addr = [&](const std::optional<at::Tensor>& opt, const char* nm, size_t& nb) -> grt_addr_t {
    if (opt.has_value() && opt->defined()) {
      require_gaudi_device(*opt, nm, dev);
      nb = tensor_nbytes(*opt);
      return resolve_tensor_addr(dev, *opt);
    }
    nb = 0u;
    return grt_addr_t{0ull, 0ull, 0u, 0ll};
  };

  size_t w13s_nb = 0u, w2s_nb = 0u, ws_nb = 0u;
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t ida = resolve_tensor_addr(dev, topk_ids);
  const grt_addr_t twa = resolve_tensor_addr(dev, topk_weights);
  const grt_addr_t w13a = resolve_tensor_addr(dev, w13);
  const grt_addr_t w13sa = opt_addr(w13_scale_opt, "moe_routed_experts w13_scale", w13s_nb);
  const grt_addr_t w2a = resolve_tensor_addr(dev, w2);
  const grt_addr_t w2sa = opt_addr(w2_scale_opt, "moe_routed_experts w2_scale", w2s_nb);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  at::Tensor auto_ws;
  grt_addr_t wsa = opt_addr(hbm_workspace_opt, "moe_routed_experts hbm_workspace", ws_nb);

  const bool is_eager_hybrid =
      (grt_context_is_capturing(ctx) == 0 && grt_context_is_eager_batching(ctx) == 0 &&
       plan.resolved_mode == GRT_MOE_EXEC_HYBRID_MME &&
       dev >= 0 && dev < kMaxGaudiDevices);

  // Power-of-two token-capacity bucketing for zero-overflow FP8/MXFP4 HybridMme Eager Prefills:
  // caches ONE compiled GraphExec per geometric bucket (cap_T = next_pow2(T)) and hot-patches
  // actual `valid_tokens = T` via SrfArg in ~20 ns, eliminating ~110 ms/shape host recompilation
  // stalls on every unique prompt length with zero input/output padding copies.
  grt_moe_config_t exec_mcfg = mcfg;
  grt_moe_plan_info_t exec_plan = plan;
  bool use_valid_tokens_srf = false;
  if (is_eager_hybrid && plan.supports_valid_tokens != 0u) {
    uint32_t cap_t = 64u;
    while (cap_t < mcfg.num_tokens && cap_t <= (1u << 29)) cap_t <<= 1;
    if (cap_t >= mcfg.num_tokens && cap_t <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
      grt_moe_config_t cand_cfg = mcfg;
      cand_cfg.num_tokens = cap_t;
      const uint32_t cand_mlp =
          (eff_max_local_pairs > 0u)
              ? std::min<uint32_t>(cap_t * mcfg.top_k,
                                   static_cast<uint32_t>(
                                       std::min<uint64_t>(
                                           std::numeric_limits<uint32_t>::max(),
                                           (static_cast<uint64_t>(eff_max_local_pairs) * cap_t +
                                            mcfg.num_tokens - 1u) /
                                               mcfg.num_tokens)))
              : 0u;
      grt_moe_plan_info_t cand_plan{};
      if (grt_moe_plan_compute_v2(&cand_cfg, cand_mlp, aligned_rem, &cand_plan) == GRT_OK &&
          cand_plan.supports_valid_tokens != 0u &&
          cand_plan.fits_in_sram == plan.fits_in_sram &&
          cand_plan.uses_split_sram == plan.uses_split_sram &&
          (ws_nb == 0u || cand_plan.fits_in_sram != 0u || ws_nb >= cand_plan.workspace_bytes)) {
        exec_mcfg = cand_cfg;
        exec_plan = cand_plan;
        use_valid_tokens_srf = true;
      }
    }
  }

  if (!exec_plan.fits_in_sram) {
    if (ws_nb == 0u) {
      auto_ws = at::empty({static_cast<int64_t>(exec_plan.workspace_bytes)},
                          x.options().dtype(at::kByte));
      ws_nb = tensor_nbytes(auto_ws);
      wsa = resolve_tensor_addr(dev, auto_ws);
    } else {
      TORCH_CHECK(ws_nb >= exec_plan.workspace_bytes,
                  "gaudi::moe_routed_experts_out: hbm_workspace too small (have ", ws_nb,
                  " bytes, need >= ", exec_plan.workspace_bytes, " bytes)");
    }
  }

  if (is_eager_hybrid) {
    const bool has_scales = (exec_mcfg.quant_mode == GRT_MOE_QUANT_BLOCKFP8_128 ||
                             exec_mcfg.quant_mode == GRT_MOE_QUANT_MXFP4);
    const bool x_is_out = (xa.addr == oa.addr);
    const bool has_hbm_ws = (exec_plan.fits_in_sram == 0u);
    const uint64_t sram_hot_addr =
        (exec_plan.fits_in_sram != 0u || exec_plan.uses_split_sram != 0u)
            ? (grt_context_sram_base_addr(ctx) + aligned_used) : 0ull;

    std::vector<uint64_t> addrs;
    addrs.reserve(9u);
    const size_t idx_x = addrs.size(); addrs.push_back(xa.addr);
    const size_t idx_ids = addrs.size(); addrs.push_back(ida.addr);
    const size_t idx_tw = addrs.size(); addrs.push_back(twa.addr);
    const size_t idx_w13 = addrs.size(); addrs.push_back(w13a.addr);
    const size_t idx_w2 = addrs.size(); addrs.push_back(w2a.addr);
    size_t idx_w13s = 0u, idx_w2s = 0u, idx_ws = 0u;
    if (has_scales) {
      idx_w13s = addrs.size(); addrs.push_back(w13sa.addr);
      idx_w2s = addrs.size(); addrs.push_back(w2sa.addr);
    }
    const size_t idx_out = x_is_out ? idx_x : addrs.size();
    if (!x_is_out) addrs.push_back(oa.addr);
    if (has_hbm_ws) {
      idx_ws = addrs.size(); addrs.push_back(wsa.addr);
    }

    uint16_t align128_mask = 0u;
    for (size_t i = 0u; i < addrs.size(); ++i) {
      if ((addrs[i] % 128u) == 0ull) align128_mask |= static_cast<uint16_t>(1u << i);
    }

    MoeEagerPlanKey key{};
    key.num_tokens = exec_mcfg.num_tokens;
    key.hidden_dim = exec_mcfg.hidden_dim;
    key.inter_dim = exec_mcfg.inter_dim;
    key.top_k = exec_mcfg.top_k;
    key.num_experts = exec_mcfg.num_experts;
    key.local_begin = exec_mcfg.local_begin;
    key.local_experts = exec_plan.local_experts;
    key.mme_cap = exec_plan.mme_cap;
    key.mme_num_tiles = exec_plan.mme_num_tiles;
    key.mme_chunk_experts = exec_plan.mme_chunk_experts;
    key.mme_deq_w13_grp = exec_plan.mme_deq_w13_grp;
    key.mme_deq_w2_grp = exec_plan.mme_deq_w2_grp;
    key.max_local_pairs = exec_plan.mme_zero_overflow ? 0u : eff_max_local_pairs;
    std::memcpy(&key.clamp_bits, &exec_mcfg.clamp_limit, sizeof(key.clamp_bits));
    key.quant_mode = static_cast<uint8_t>(exec_mcfg.quant_mode);
    key.act_mode = static_cast<uint8_t>(exec_mcfg.act_mode);
    key.out_dtype = static_cast<uint8_t>(exec_mcfg.out_dtype);
    key.flags = static_cast<uint8_t>((exec_plan.mme_zero_overflow != 0u ? 1u : 0u) |
                                     (exec_plan.fits_in_sram != 0u ? 2u : 0u) |
                                     (exec_plan.uses_split_sram != 0u ? 4u : 0u) |
                                     (x_is_out ? 8u : 0u) |
                                     (has_scales ? 16u : 0u) |
                                     (use_valid_tokens_srf ? 32u : 0u));
    key.align128_mask = align128_mask;
    key.sram_hot_addr = sram_hot_addr;

    auto entry = g_moe_eager_plans[dev].find(key);
    if (!entry) {
      struct CaptureGuard {
        grt_context_t* c;
        bool active = true;
        ~CaptureGuard() noexcept {
          if (active) grt_capture_abort(c);
        }
      };
      check_grt(grt_capture_begin(ctx), "grt_capture_begin(moe_eager_plan)");
      CaptureGuard cg{ctx.get(), true};
      std::vector<grt_addr_t> prefs;
      prefs.reserve(addrs.size());
      for (size_t i = 0u; i < addrs.size(); ++i) {
        grt_addr_t ref{};
        check_grt(grt_capture_param_addr(ctx, addrs[i], &ref), "grt_capture_param_addr");
        if (((align128_mask >> i) & 1u) != 0u) {
          check_grt(grt_stream_require_aligned(ctx, ref, 128u), "grt_stream_require_aligned");
        }
        prefs.push_back(ref);
      }
      grt_patch_slot_t vt_slot{0ull, 0u, 0u};
      if (use_valid_tokens_srf) {
        check_grt(grt_capture_param_srf(ctx, mcfg.num_tokens, &vt_slot),
                  "grt_capture_param_srf(valid_tokens)");
      }
      const uint32_t capture_mlp =
          use_valid_tokens_srf
              ? (eff_max_local_pairs > 0u
                     ? std::min<uint32_t>(
                           exec_mcfg.num_tokens * exec_mcfg.top_k,
                           static_cast<uint32_t>(std::min<uint64_t>(
                               std::numeric_limits<uint32_t>::max(),
                               (static_cast<uint64_t>(eff_max_local_pairs) * exec_mcfg.num_tokens +
                                mcfg.num_tokens - 1u) /
                                   mcfg.num_tokens)))
                     : 0u)
              : eff_max_local_pairs;
      check_grt(grt_op_moe_routed_experts_v3(
                    ctx, &exec_mcfg, capture_mlp,
                    prefs[idx_x], prefs[idx_ids], prefs[idx_tw],
                    prefs[idx_w13], has_scales ? prefs[idx_w13s] : kNullGrtAddr,
                    prefs[idx_w2], has_scales ? prefs[idx_w2s] : kNullGrtAddr,
                    prefs[idx_out], has_hbm_ws ? prefs[idx_ws] : kNullGrtAddr,
                    vt_slot, use_valid_tokens_srf ? mcfg.num_tokens : 0u),
                "grt_op_moe_routed_experts_v3(capture)");
      auto built = std::make_shared<MoeEagerPlanEntry>();
      check_grt(grt_capture_end(ctx, &built->graph), "grt_capture_end(moe_eager_plan)");
      cg.active = false;
      built->addr_params = std::move(prefs);
      built->valid_tokens_srf = vt_slot;
      g_moe_eager_plans[dev].insert(key, built);
      entry = std::move(built);
    }

    // ScopedContext already holds this device's ContextLock -> serialized set_addr + launch.
    // Prepare retention AFTER any cache-miss capture above so capture and staged_op never overlap.
    {
      PreparedOpScope prep_op(
          ctx,
          {{xa, tensor_nbytes(x)}, {ida, tensor_nbytes(topk_ids)}, {twa, tensor_nbytes(topk_weights)},
           {w13a, tensor_nbytes(w13)}, {w13sa, w13s_nb},
           {w2a, tensor_nbytes(w2)}, {w2sa, w2s_nb}},
          {{oa, tensor_nbytes(out)}, {wsa, exec_plan.fits_in_sram ? 0u : exec_plan.workspace_bytes}},
          exec_plan.sram_workspace_bytes);
      for (size_t i = 0u; i < addrs.size(); ++i) {
        check_grt(grt_graph_set_addr_raw(entry->graph, entry->addr_params[i], addrs[i]),
                  "grt_graph_set_addr_raw");
      }
      if (entry->valid_tokens_srf.patch_id != 0u) {
        check_grt(grt_graph_set_srf(entry->graph, entry->valid_tokens_srf, mcfg.num_tokens),
                  "grt_graph_set_srf(valid_tokens)");
      }
      check_grt(grt_graph_launch_raw(ctx, entry->graph), "grt_graph_launch_raw");
      prep_op.commit();
    }
  } else {
    PreparedOpScope prep_op(
        ctx,
        {{xa, tensor_nbytes(x)}, {ida, tensor_nbytes(topk_ids)}, {twa, tensor_nbytes(topk_weights)},
         {w13a, tensor_nbytes(w13)}, {w13sa, w13s_nb},
         {w2a, tensor_nbytes(w2)}, {w2sa, w2s_nb}},
        {{oa, tensor_nbytes(out)}, {wsa, plan.fits_in_sram ? 0u : plan.workspace_bytes}},
        plan.sram_workspace_bytes);
    check_grt(grt_op_moe_routed_experts_v2(
                  ctx, &mcfg, eff_max_local_pairs, xa, ida, twa, w13a, w13sa, w2a, w2sa, oa, wsa),
              "grt_op_moe_routed_experts_v2");
    prep_op.commit();
  }
  return out;
}

std::tuple<at::Tensor, at::Tensor> moe_ep_dispatch_plan_out_impl(
    const at::Tensor& topk_ids,
    at::Tensor& send_meta,
    at::Tensor& tok_rank_slot,
    int64_t num_experts,
    int64_t ep_size) {
  const int dev = require_gaudi_device(send_meta, "moe_ep_dispatch_plan send_meta");
  require_gaudi_device(topk_ids, "moe_ep_dispatch_plan topk_ids", dev);
  require_gaudi_device(tok_rank_slot, "moe_ep_dispatch_plan tok_rank_slot", dev);
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.is_contiguous() && topk_ids.scalar_type() == at::kInt,
              "gaudi::moe_ep_dispatch_plan_out: topk_ids must be contiguous [T, K] INT32");
  TORCH_CHECK(send_meta.dim() == 2 && send_meta.is_contiguous() && send_meta.scalar_type() == at::kInt &&
                  send_meta.size(0) == 3 && send_meta.size(1) == ep_size,
              "gaudi::moe_ep_dispatch_plan_out: send_meta must be contiguous [3, ep_size] INT32");
  TORCH_CHECK(tok_rank_slot.dim() == 2 && tok_rank_slot.is_contiguous() &&
                  tok_rank_slot.scalar_type() == at::kInt &&
                  tok_rank_slot.size(0) == topk_ids.size(0) && tok_rank_slot.size(1) == ep_size,
              "gaudi::moe_ep_dispatch_plan_out: tok_rank_slot must be contiguous [T, ep_size] INT32");
  TORCH_CHECK(num_experts > 0 && ep_size > 0, "gaudi::moe_ep_dispatch_plan_out: invalid num_experts/ep_size");

  const uint32_t num_tokens = static_cast<uint32_t>(topk_ids.size(0));
  const uint32_t top_k = static_cast<uint32_t>(topk_ids.size(1));
  ScopedContext ctx(dev);
  const grt_addr_t ida = (num_tokens > 0u) ? resolve_tensor_addr(dev, topk_ids) : kNullGrtAddr;
  const grt_addr_t sma = resolve_tensor_addr(dev, send_meta);
  const grt_addr_t sla = (num_tokens > 0u) ? resolve_tensor_addr(dev, tok_rank_slot) : kNullGrtAddr;
  PreparedOpScope prep_op(
      ctx,
      {{ida, num_tokens > 0u ? tensor_nbytes(topk_ids) : 0u}},
      {{sma, tensor_nbytes(send_meta)},
       {sla, num_tokens > 0u ? tensor_nbytes(tok_rank_slot) : 0u}});
  check_grt(grt_op_moe_ep_dispatch_plan(
                ctx, ida, sma, sla, num_tokens, top_k,
                static_cast<uint32_t>(num_experts), static_cast<uint32_t>(ep_size)),
            "grt_op_moe_ep_dispatch_plan");
  prep_op.commit();
  return {send_meta, tok_rank_slot};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> moe_ep_dispatch_pack_out_impl(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& send_meta,
    const at::Tensor& tok_rank_slot,
    at::Tensor& packed_x,
    at::Tensor& packed_ids,
    at::Tensor& packed_weights,
    int64_t num_experts,
    int64_t ep_size) {
  const int dev = require_gaudi_device(x, "moe_ep_dispatch_pack x");
  require_gaudi_device(topk_ids, "moe_ep_dispatch_pack topk_ids", dev);
  require_gaudi_device(topk_weights, "moe_ep_dispatch_pack topk_weights", dev);
  require_gaudi_device(send_meta, "moe_ep_dispatch_pack send_meta", dev);
  require_gaudi_device(tok_rank_slot, "moe_ep_dispatch_pack tok_rank_slot", dev);
  require_gaudi_device(packed_x, "moe_ep_dispatch_pack packed_x", dev);
  require_gaudi_device(packed_ids, "moe_ep_dispatch_pack packed_ids", dev);
  require_gaudi_device(packed_weights, "moe_ep_dispatch_pack packed_weights", dev);
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
              "gaudi::moe_ep_dispatch_pack_out: x must be contiguous [T, H] BF16");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.is_contiguous() && topk_ids.scalar_type() == at::kInt &&
                  topk_ids.size(0) == x.size(0),
              "gaudi::moe_ep_dispatch_pack_out: topk_ids must be contiguous [T, K] INT32");
  TORCH_CHECK(topk_weights.sizes() == topk_ids.sizes() && topk_weights.is_contiguous() &&
                  topk_weights.scalar_type() == at::kFloat,
              "gaudi::moe_ep_dispatch_pack_out: topk_weights must be contiguous [T, K] FP32");
  TORCH_CHECK(send_meta.dim() == 2 && send_meta.is_contiguous() && send_meta.scalar_type() == at::kInt &&
                  send_meta.size(0) == 3 && send_meta.size(1) == ep_size,
              "gaudi::moe_ep_dispatch_pack_out: send_meta must be contiguous [3, ep_size] INT32");
  TORCH_CHECK(tok_rank_slot.dim() == 2 && tok_rank_slot.is_contiguous() &&
                  tok_rank_slot.scalar_type() == at::kInt &&
                  tok_rank_slot.size(0) == x.size(0) && tok_rank_slot.size(1) == ep_size,
              "gaudi::moe_ep_dispatch_pack_out: tok_rank_slot must be contiguous [T, ep_size] INT32");
  TORCH_CHECK(packed_x.dim() == 2 && packed_x.is_contiguous() && packed_x.scalar_type() == at::kBFloat16 &&
                  packed_x.size(1) == x.size(1),
              "gaudi::moe_ep_dispatch_pack_out: packed_x must be contiguous [T_sent, H] BF16");
  TORCH_CHECK(packed_ids.dim() == 2 && packed_ids.is_contiguous() && packed_ids.scalar_type() == at::kInt &&
                  packed_ids.size(0) == packed_x.size(0) && packed_ids.size(1) == topk_ids.size(1),
              "gaudi::moe_ep_dispatch_pack_out: packed_ids must be contiguous [T_sent, K] INT32");
  TORCH_CHECK(packed_weights.sizes() == packed_ids.sizes() && packed_weights.is_contiguous() &&
                  packed_weights.scalar_type() == at::kFloat,
              "gaudi::moe_ep_dispatch_pack_out: packed_weights must be contiguous [T_sent, K] FP32");
  if (x.size(0) == 0 || packed_x.size(0) == 0) {
    return {packed_x, packed_ids, packed_weights};
  }

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t ida = resolve_tensor_addr(dev, topk_ids);
  const grt_addr_t twa = resolve_tensor_addr(dev, topk_weights);
  const grt_addr_t sma = resolve_tensor_addr(dev, send_meta);
  const grt_addr_t sla = resolve_tensor_addr(dev, tok_rank_slot);
  const grt_addr_t pxa = resolve_tensor_addr(dev, packed_x);
  const grt_addr_t pida = resolve_tensor_addr(dev, packed_ids);
  const grt_addr_t pwa = resolve_tensor_addr(dev, packed_weights);
  PreparedOpScope prep_op(
      ctx,
      {{xa, tensor_nbytes(x)}, {ida, tensor_nbytes(topk_ids)}, {twa, tensor_nbytes(topk_weights)},
       {sma, tensor_nbytes(send_meta)}, {sla, tensor_nbytes(tok_rank_slot)}},
      {{pxa, tensor_nbytes(packed_x)}, {pida, tensor_nbytes(packed_ids)},
       {pwa, tensor_nbytes(packed_weights)}});
  check_grt(grt_op_moe_ep_dispatch_pack(
                ctx, xa, ida, twa, sma, sla, pxa, pida, pwa,
                static_cast<uint32_t>(x.size(0)), static_cast<uint32_t>(x.size(1)),
                static_cast<uint32_t>(topk_ids.size(1)), static_cast<uint32_t>(packed_x.size(0)),
                static_cast<uint32_t>(num_experts), static_cast<uint32_t>(ep_size)),
            "grt_op_moe_ep_dispatch_pack");
  prep_op.commit();
  return {packed_x, packed_ids, packed_weights};
}

at::Tensor& moe_ep_combine_unpack_out_impl(
    const at::Tensor& sent_out,
    const at::Tensor& send_meta,
    const at::Tensor& tok_rank_slot,
    at::Tensor& out,
    int64_t ep_size) {
  const int dev = require_gaudi_device(out, "moe_ep_combine_unpack out");
  require_gaudi_device(sent_out, "moe_ep_combine_unpack sent_out", dev);
  require_gaudi_device(send_meta, "moe_ep_combine_unpack send_meta", dev);
  require_gaudi_device(tok_rank_slot, "moe_ep_combine_unpack tok_rank_slot", dev);
  TORCH_CHECK(out.dim() == 2 && out.is_contiguous() && out.scalar_type() == at::kBFloat16,
              "gaudi::moe_ep_combine_unpack_out: out must be contiguous [T, H] BF16");
  TORCH_CHECK(sent_out.dim() == 2 && sent_out.is_contiguous() &&
                  sent_out.scalar_type() == at::kBFloat16 && sent_out.size(1) == out.size(1),
              "gaudi::moe_ep_combine_unpack_out: sent_out must be contiguous [T_sent, H] BF16");
  TORCH_CHECK(send_meta.dim() == 2 && send_meta.is_contiguous() && send_meta.scalar_type() == at::kInt &&
                  send_meta.size(0) == 3 && send_meta.size(1) == ep_size,
              "gaudi::moe_ep_combine_unpack_out: send_meta must be contiguous [3, ep_size] INT32");
  TORCH_CHECK(tok_rank_slot.dim() == 2 && tok_rank_slot.is_contiguous() &&
                  tok_rank_slot.scalar_type() == at::kInt &&
                  tok_rank_slot.size(0) == out.size(0) && tok_rank_slot.size(1) == ep_size,
              "gaudi::moe_ep_combine_unpack_out: tok_rank_slot must be contiguous [T, ep_size] INT32");
  if (out.size(0) == 0) return out;

  const uint32_t total_sent = static_cast<uint32_t>(sent_out.size(0));
  ScopedContext ctx(dev);
  const grt_addr_t soa = (total_sent > 0u) ? resolve_tensor_addr(dev, sent_out) : kNullGrtAddr;
  const grt_addr_t sma = resolve_tensor_addr(dev, send_meta);
  const grt_addr_t sla = resolve_tensor_addr(dev, tok_rank_slot);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  PreparedOpScope prep_op(
      ctx,
      {{soa, total_sent > 0u ? tensor_nbytes(sent_out) : 0u},
       {sma, tensor_nbytes(send_meta)},
       {sla, tensor_nbytes(tok_rank_slot)}},
      {{oa, tensor_nbytes(out)}});
  check_grt(grt_op_moe_ep_combine_unpack(
                ctx, soa, sma, sla, oa,
                static_cast<uint32_t>(out.size(0)), static_cast<uint32_t>(out.size(1)),
                total_sent, static_cast<uint32_t>(ep_size)),
            "grt_op_moe_ep_combine_unpack");
  prep_op.commit();
  return out;
}

uint32_t parse_kv_layout(const std::string& s, const char* op_name) {
  const std::string k = lower_str(s);
  if (k == "nhd") return GRT_KV_LAYOUT_NHD;
  if (k == "hnd") return GRT_KV_LAYOUT_HND;
  TORCH_CHECK(false, op_name, ": kv_layout must be 'nhd' or 'hnd', got '", s, "'");
}

uint32_t parse_kv_format(const std::string& s, const char* op_name) {
  const std::string k = lower_str(s);
  if (k == "bf16" || k == "bfloat16") return GRT_KV_FORMAT_BF16;
  if (k == "fp8" || k == "fp8_e4m3" || k == "fp8_143") return GRT_KV_FORMAT_FP8_143;
  if (k == "mxfp4" || k == "fp4") return GRT_KV_FORMAT_MXFP4;
  TORCH_CHECK(false, op_name, ": kv_format must be 'bf16', 'fp8_e4m3'/'fp8_143', or 'mxfp4', got '",
              s, "'");
}

void validate_kv_storage(const at::Tensor& data,
                         const std::optional<at::Tensor>& scale_opt,
                         uint32_t fmt,
                         uint32_t head_dim,
                         int dev,
                         const char* op_name,
                         const char* tag) {
  require_gaudi_device(data, tag, dev);
  TORCH_CHECK(data.is_contiguous(), op_name, ": ", tag, " must be contiguous");
  const bool has_scale = scale_opt.has_value() && scale_opt->defined();
  if (fmt == GRT_KV_FORMAT_BF16) {
    TORCH_CHECK(data.scalar_type() == at::kBFloat16,
                op_name, ": ", tag, " must be BF16 for kv_format='bf16'");
    TORCH_CHECK(static_cast<uint32_t>(data.size(-1)) == head_dim,
                op_name, ": ", tag, " last dim mismatch (expected ", head_dim, ")");
    TORCH_CHECK(!has_scale,
                op_name, ": ", tag, " scale tensor must be None for kv_format='bf16'");
    return;
  }
  TORCH_CHECK((head_dim % 32u) == 0u,
              op_name, ": ", tag, " quantized kv_format requires head_dim % 32 == 0");
  if (fmt == GRT_KV_FORMAT_FP8_143) {
    TORCH_CHECK(data.scalar_type() == at::kFloat8_e4m3fn || data.scalar_type() == at::kByte,
                op_name, ": ", tag, " must be float8_e4m3fn or uint8 for kv_format='fp8_143'");
  } else {
    TORCH_CHECK(data.scalar_type() == at::kByte,
                op_name, ": ", tag, " must be uint8 for kv_format='mxfp4'");
  }
  const uint32_t expected_d0 = grt_kv_format_data_dim0(fmt, head_dim);
  TORCH_CHECK(static_cast<uint32_t>(data.size(-1)) == expected_d0,
              op_name, ": ", tag, " last dim mismatch (expected ", expected_d0, ")");
  TORCH_CHECK(has_scale,
              op_name, ": ", tag, " scale tensor is required for quantized kv_format");
  const at::Tensor& sc = *scale_opt;
  require_gaudi_device(sc, tag, dev);
  TORCH_CHECK(sc.is_contiguous() && sc.scalar_type() == at::kByte,
              op_name, ": ", tag, " scale tensor must be contiguous uint8");
  TORCH_CHECK(sc.dim() == data.dim() &&
                  static_cast<uint32_t>(sc.size(-1)) == head_dim / 32u,
              op_name, ": ", tag, " scale shape mismatch (expected last dim ", head_dim / 32u, ")");
  for (int64_t i = 0; i + 1 < data.dim(); ++i) {
    TORCH_CHECK(sc.size(i) == data.size(i),
                op_name, ": ", tag, " scale leading dim ", i, " mismatch");
  }
}

void kv_store_rows_impl(const at::Tensor& src, const at::Tensor& slots,
                        at::Tensor& dst_data,
                        const std::optional<at::Tensor>& dst_scale_opt,
                        const std::string& kv_format) {
  const int dev = require_gaudi_device(src, "kv_store_rows src");
  require_gaudi_device(slots, "kv_store_rows slots", dev);
  const auto fmt = parse_kv_format(kv_format, "gaudi::kv_store_rows_");
  TORCH_CHECK(src.dim() == 2 && src.is_contiguous() && src.scalar_type() == at::kBFloat16,
              "gaudi::kv_store_rows_: src must be contiguous 2D [T, D] BF16");
  TORCH_CHECK(slots.dim() == 1 && slots.is_contiguous() && slots.scalar_type() == at::kInt,
              "gaudi::kv_store_rows_: slots must be contiguous 1D [T] INT32");
  TORCH_CHECK(dst_data.dim() == 2,
              "gaudi::kv_store_rows_: dst_data must be 2D [max_slots, D_stored]");
  const uint32_t nnz = static_cast<uint32_t>(src.size(0));
  TORCH_CHECK(static_cast<uint32_t>(slots.size(0)) == nnz,
              "gaudi::kv_store_rows_: slots length mismatch");
  const uint32_t head_dim = static_cast<uint32_t>(src.size(1));
  validate_kv_storage(dst_data, dst_scale_opt, fmt, head_dim, dev,
                      "gaudi::kv_store_rows_", "dst_data");
  const uint64_t max_slots64 = static_cast<uint64_t>(dst_data.size(0));
  TORCH_CHECK(max_slots64 <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::kv_store_rows_: max_slots exceeds INT32_MAX");
  if (nnz == 0u) return;

  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src);
  const grt_addr_t la = resolve_tensor_addr(dev, slots);
  const grt_addr_t da = resolve_tensor_addr(dev, dst_data);
  grt_addr_t dsa{};
  const bool has_sc = (fmt != GRT_KV_FORMAT_BF16);
  if (has_sc) dsa = resolve_tensor_addr(dev, *dst_scale_opt);

  std::vector<TensorSpan> writes = {{da, tensor_nbytes(dst_data)}};
  if (has_sc) writes.push_back({dsa, tensor_nbytes(*dst_scale_opt)});
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}, {la, tensor_nbytes(slots)}}, writes);
    check_grt(grt_op_kv_store_rows(
                  ctx, sa, la, da, has_sc ? dsa : kNullGrtAddr,
                  nnz, head_dim, static_cast<uint32_t>(max_slots64), fmt),
              "grt_op_kv_store_rows");
    prep_op.commit();
  }
}

at::Tensor& kv_gather_rows_out_impl(const at::Tensor& src_data,
                                    const std::optional<at::Tensor>& src_scale_opt,
                                    const at::Tensor& slots,
                                    at::Tensor& dst,
                                    const std::string& kv_format) {
  const int dev = require_gaudi_device(src_data, "kv_gather_rows_out src_data");
  require_gaudi_device(slots, "kv_gather_rows_out slots", dev);
  require_gaudi_device(dst, "kv_gather_rows_out dst", dev);
  const auto fmt = parse_kv_format(kv_format, "gaudi::kv_gather_rows_out");
  TORCH_CHECK(src_data.dim() == 2,
              "gaudi::kv_gather_rows_out: src_data must be 2D [max_slots, D_stored]");
  TORCH_CHECK(slots.dim() == 1 && slots.is_contiguous() && slots.scalar_type() == at::kInt,
              "gaudi::kv_gather_rows_out: slots must be contiguous 1D [T] INT32");
  TORCH_CHECK(dst.dim() == 2 && dst.is_contiguous() && dst.scalar_type() == at::kBFloat16,
              "gaudi::kv_gather_rows_out: dst must be contiguous 2D [T, D] BF16");
  const uint32_t nnz = static_cast<uint32_t>(dst.size(0));
  TORCH_CHECK(static_cast<uint32_t>(slots.size(0)) == nnz,
              "gaudi::kv_gather_rows_out: slots length mismatch");
  const uint32_t head_dim = static_cast<uint32_t>(dst.size(1));
  validate_kv_storage(src_data, src_scale_opt, fmt, head_dim, dev,
                      "gaudi::kv_gather_rows_out", "src_data");
  const uint64_t max_slots64 = static_cast<uint64_t>(src_data.size(0));
  TORCH_CHECK(max_slots64 <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::kv_gather_rows_out: max_slots exceeds INT32_MAX");
  if (nnz == 0u) return dst;

  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src_data);
  const grt_addr_t la = resolve_tensor_addr(dev, slots);
  const grt_addr_t da = resolve_tensor_addr(dev, dst);
  grt_addr_t ssa{};
  const bool has_sc = (fmt != GRT_KV_FORMAT_BF16);
  if (has_sc) ssa = resolve_tensor_addr(dev, *src_scale_opt);

  std::vector<TensorSpan> reads = {{sa, tensor_nbytes(src_data)}, {la, tensor_nbytes(slots)}};
  if (has_sc) reads.push_back({ssa, tensor_nbytes(*src_scale_opt)});
  {
    PreparedOpScope prep_op(ctx, reads, {{da, tensor_nbytes(dst)}});
    check_grt(grt_op_kv_gather_rows(
                  ctx, sa, has_sc ? ssa : kNullGrtAddr, la, da,
                  nnz, head_dim, static_cast<uint32_t>(max_slots64), fmt),
              "grt_op_kv_gather_rows");
    prep_op.commit();
  }
  return dst;
}

void kv_store_inplace_impl(const at::Tensor& key, const at::Tensor& value,
                           const at::Tensor& slots,
                           at::Tensor& k_cache, at::Tensor& v_cache,
                           const std::string& kv_layout,
                           bool logical_slots,
                           const std::string& kv_format,
                           const std::optional<at::Tensor>& k_scale_cache_opt,
                           const std::optional<at::Tensor>& v_scale_cache_opt) {
  const int dev = require_gaudi_device(key, "kv_store_inplace key");
  require_gaudi_device(value, "kv_store_inplace value", dev);
  require_gaudi_device(slots, "kv_store_inplace slots", dev);
  const auto lay = parse_kv_layout(kv_layout, "gaudi::kv_store_inplace_");
  const auto fmt = parse_kv_format(kv_format, "gaudi::kv_store_inplace_");
  TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes() && slots.dim() == 1 &&
                  k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes(),
              "gaudi::kv_store_inplace_: invalid tensor dimensions");
  TORCH_CHECK(slots.is_contiguous(),
              "gaudi::kv_store_inplace_: contiguous slots required");
  const uint32_t k_tok_stride = resolve_3d_tok_stride(key, "gaudi::kv_store_inplace_ key");
  const uint32_t v_tok_stride = resolve_3d_tok_stride(value, "gaudi::kv_store_inplace_ value");
  TORCH_CHECK(key.scalar_type() == at::kBFloat16 && value.scalar_type() == at::kBFloat16 &&
                  slots.scalar_type() == at::kInt,
              "gaudi::kv_store_inplace_: expected BF16 key/value and INT32 slots");
  const uint32_t nnz = static_cast<uint32_t>(key.size(0));
  TORCH_CHECK(static_cast<uint32_t>(slots.size(0)) == nnz,
              "gaudi::kv_store_inplace_: slots length mismatch");
  const uint32_t num_kv_heads = static_cast<uint32_t>(key.size(1));
  const uint32_t head_dim = static_cast<uint32_t>(key.size(2));
  validate_kv_storage(k_cache, k_scale_cache_opt, fmt, head_dim, dev,
                      "gaudi::kv_store_inplace_", "k_cache");
  validate_kv_storage(v_cache, v_scale_cache_opt, fmt, head_dim, dev,
                      "gaudi::kv_store_inplace_", "v_cache");
  const uint32_t num_pages = static_cast<uint32_t>(k_cache.size(0));
  const uint32_t page_size = static_cast<uint32_t>(
      lay == GRT_KV_LAYOUT_HND ? k_cache.size(2) : k_cache.size(1));
  const uint32_t cache_hkv = static_cast<uint32_t>(
      lay == GRT_KV_LAYOUT_HND ? k_cache.size(1) : k_cache.size(2));
  TORCH_CHECK(cache_hkv == num_kv_heads,
              "gaudi::kv_store_inplace_: cache head count mismatch");
  const uint64_t max_slots64 = static_cast<uint64_t>(num_pages) * page_size;
  TORCH_CHECK(max_slots64 <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::kv_store_inplace_: max_slots exceeds INT32_MAX");
  if (nnz == 0u) return;

  ScopedContext ctx(dev);
  const grt_addr_t ka = resolve_tensor_addr(dev, key);
  const grt_addr_t va = resolve_tensor_addr(dev, value);
  const grt_addr_t sa = resolve_tensor_addr(dev, slots);
  const grt_addr_t kca = resolve_tensor_addr(dev, k_cache);
  const grt_addr_t vca = resolve_tensor_addr(dev, v_cache);
  grt_addr_t ksca{}, vsca{};
  const bool has_sc = (fmt != GRT_KV_FORMAT_BF16);
  if (has_sc) {
    ksca = resolve_tensor_addr(dev, *k_scale_cache_opt);
    vsca = resolve_tensor_addr(dev, *v_scale_cache_opt);
  }

  std::vector<TensorSpan> writes = {{kca, tensor_nbytes(k_cache)}, {vca, tensor_nbytes(v_cache)}};
  if (has_sc) {
    writes.push_back({ksca, tensor_nbytes(*k_scale_cache_opt)});
    writes.push_back({vsca, tensor_nbytes(*v_scale_cache_opt)});
  }
  {
    PreparedOpScope prep_op(ctx, {{ka, tensor_view_span_bytes(key)}, {va, tensor_view_span_bytes(value)},
            {sa, tensor_nbytes(slots)}}, writes);
    check_grt(grt_op_kv_store_inplace(
                  ctx, ka, va, sa, kca, vca,
                  nnz, num_kv_heads, head_dim, static_cast<uint32_t>(max_slots64), lay, page_size,
                  logical_slots, k_tok_stride, v_tok_stride, fmt,
                  has_sc ? ksca : kNullGrtAddr,
                  has_sc ? vsca : kNullGrtAddr),
              "grt_op_kv_store_inplace");
    prep_op.commit();
  }
}

at::Tensor& paged_attention_dynamic_out_impl(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    const at::Tensor& block_tables, const at::Tensor& seq_lens, at::Tensor& out,
    int64_t kv_bucket_len, const std::string& kv_layout, bool causal,
    int64_t window_left, double softcap, std::optional<double> sm_scale,
    int64_t tile_q, int64_t tile_k, bool derive_q_start, int64_t q_start_offset,
    const std::string& kv_format,
    const std::optional<at::Tensor>& k_scale_cache_opt,
    const std::optional<at::Tensor>& v_scale_cache_opt) {
  const int dev = require_gaudi_device(q, "paged_attention_dynamic q");
  require_gaudi_device(block_tables, "paged_attention_dynamic block_tables", dev);
  require_gaudi_device(seq_lens, "paged_attention_dynamic seq_lens", dev);
  require_gaudi_device(out, "paged_attention_dynamic out", dev);
  const auto lay = parse_kv_layout(kv_layout, "gaudi::paged_attention_dynamic_out");
  const auto fmt = parse_kv_format(kv_format, "gaudi::paged_attention_dynamic_out");

  TORCH_CHECK(q.dim() == 3 && out.sizes() == q.sizes() &&
                  k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes() &&
                  block_tables.dim() == 2 && seq_lens.dim() == 1,
              "gaudi::paged_attention_dynamic_out: invalid tensor dimensions");
  TORCH_CHECK(q.is_contiguous() && out.is_contiguous() &&
                  block_tables.is_contiguous() && seq_lens.is_contiguous(),
              "gaudi::paged_attention_dynamic_out: contiguous tensors required");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
                  block_tables.scalar_type() == at::kInt && seq_lens.scalar_type() == at::kInt,
              "gaudi::paged_attention_dynamic_out: expected BF16 q/out and INT32 block_tables/seq_lens");

  const uint32_t batch_size = static_cast<uint32_t>(block_tables.size(0));
  const uint32_t max_blocks = static_cast<uint32_t>(block_tables.size(1));
  TORCH_CHECK(batch_size > 0u && max_blocks > 0u &&
                  static_cast<uint32_t>(seq_lens.size(0)) == batch_size,
              "gaudi::paged_attention_dynamic_out: batch size mismatch");
  const uint32_t total_q = static_cast<uint32_t>(q.size(0));
  TORCH_CHECK(total_q > 0u && (total_q % batch_size) == 0u,
              "gaudi::paged_attention_dynamic_out: q.size(0) must be a positive multiple of batch_size");
  const uint32_t q_len = total_q / batch_size;
  const uint32_t num_q_heads = static_cast<uint32_t>(q.size(1));
  const uint32_t head_dim = static_cast<uint32_t>(q.size(2));
  validate_kv_storage(k_cache, k_scale_cache_opt, fmt, head_dim, dev,
                      "gaudi::paged_attention_dynamic_out", "k_cache");
  validate_kv_storage(v_cache, v_scale_cache_opt, fmt, head_dim, dev,
                      "gaudi::paged_attention_dynamic_out", "v_cache");
  const uint32_t max_num_pages = static_cast<uint32_t>(k_cache.size(0));
  const uint32_t num_kv_heads = static_cast<uint32_t>(
      lay == GRT_KV_LAYOUT_HND ? k_cache.size(1) : k_cache.size(2));
  const uint32_t page_size = static_cast<uint32_t>(
      lay == GRT_KV_LAYOUT_HND ? k_cache.size(2) : k_cache.size(1));
  TORCH_CHECK(window_left >= -1 && window_left < std::numeric_limits<int32_t>::max(),
              "gaudi::paged_attention_dynamic_out: window_left out of range");
  TORCH_CHECK(kv_bucket_len >= 0 && kv_bucket_len <= std::numeric_limits<int32_t>::max(),
              "gaudi::paged_attention_dynamic_out: kv_bucket_len out of range");
  TORCH_CHECK(tile_q >= 0 && tile_q <= std::numeric_limits<int32_t>::max() &&
                  tile_k >= 0 && tile_k <= std::numeric_limits<int32_t>::max() &&
                  q_start_offset >= 0 && q_start_offset <= std::numeric_limits<int32_t>::max(),
              "gaudi::paged_attention_dynamic_out: tile_q/tile_k/q_start_offset out of range");
  const uint64_t max_logical64 = static_cast<uint64_t>(max_blocks) * page_size;
  TORCH_CHECK(max_logical64 > 0u &&
                  max_logical64 <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::paged_attention_dynamic_out: max_blocks * page_size out of range");
  const uint32_t eff_bucket = (kv_bucket_len > 0)
                                  ? static_cast<uint32_t>(kv_bucket_len)
                                  : static_cast<uint32_t>(max_logical64);
  TORCH_CHECK(eff_bucket > 0u, "gaudi::paged_attention_dynamic_out: kv_bucket_len must be > 0");

  grt_attention_config_t acfg{};
  acfg.num_q_heads = num_q_heads;
  acfg.num_kv_heads = num_kv_heads;
  acfg.head_dim = head_dim;
  acfg.q_len = q_len;
  acfg.kv_len = eff_bucket;
  acfg.tile_q = static_cast<uint32_t>(tile_q);
  acfg.tile_k = static_cast<uint32_t>(tile_k);
  acfg.use_custom_scale = sm_scale.has_value();
  acfg.scale = sm_scale.has_value() ? static_cast<float>(*sm_scale) : 0.0f;
  acfg.softcap = static_cast<float>(softcap);
  acfg.causal = causal;
  acfg.window_size = (window_left >= 0) ? static_cast<int32_t>(window_left + 1) : 0;
  acfg.q_start_offset = static_cast<uint32_t>(q_start_offset);
  acfg.dynamic_kv_len = true;
  acfg.q_layout = GRT_KV_LAYOUT_NHD;
  acfg.kv_layout = lay;
  acfg.out_layout = GRT_KV_LAYOUT_NHD;

  ScopedContext ctx(dev);

  const grt_addr_t qa = resolve_tensor_addr(dev, q);
  const grt_addr_t kca = resolve_tensor_addr(dev, k_cache);
  const grt_addr_t vca = resolve_tensor_addr(dev, v_cache);
  const grt_addr_t bta = resolve_tensor_addr(dev, block_tables);
  const grt_addr_t sla = resolve_tensor_addr(dev, seq_lens);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  grt_addr_t ksca{}, vsca{};
  const bool has_sc = (fmt != GRT_KV_FORMAT_BF16);
  if (has_sc) {
    ksca = resolve_tensor_addr(dev, *k_scale_cache_opt);
    vsca = resolve_tensor_addr(dev, *v_scale_cache_opt);
  }

  size_t sram_bytes = 0u;
  std::vector<TensorSpan> reads = {
      {qa, tensor_nbytes(q)}, {kca, tensor_nbytes(k_cache)}, {vca, tensor_nbytes(v_cache)},
      {bta, tensor_nbytes(block_tables)}, {sla, tensor_nbytes(seq_lens)},
  };
  if (has_sc) {
    reads.push_back({ksca, tensor_nbytes(*k_scale_cache_opt)});
    reads.push_back({vsca, tensor_nbytes(*v_scale_cache_opt)});
  }
  {
    PreparedOpScope prep_op(ctx, reads, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_paged_attention_dynamic_sram(
                  ctx, &acfg, batch_size,
                  qa, kca, vca, bta, max_blocks, sla,
                  page_size, max_num_pages, oa,
                  derive_q_start ? 1u : 0u, fmt,
                  has_sc ? ksca : kNullGrtAddr,
                  has_sc ? vsca : kNullGrtAddr,
                  &sram_bytes),
              "grt_op_paged_attention_dynamic_sram");
    prep_op.commit(sram_bytes);
  }
  return out;
}

at::Tensor& embedding_out_impl(const at::Tensor& weight,
                               const at::Tensor& indices,
                               at::Tensor& out) {
  const int dev = require_gaudi_device(weight, "embedding_out weight");
  require_gaudi_device(indices, "embedding_out indices", dev);
  require_gaudi_device(out, "embedding_out out", dev);
  TORCH_CHECK(weight.dim() == 2 && weight.is_contiguous() &&
                  weight.scalar_type() == at::kBFloat16,
              "gaudi::embedding_out: weight must be contiguous 2D [vocab, hidden] BF16");
  TORCH_CHECK(indices.is_contiguous() &&
                  (indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong),
              "gaudi::embedding_out: indices must be contiguous INT32 or INT64");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  out.dim() == indices.dim() + 1 &&
                  out.size(-1) == weight.size(1),
              "gaudi::embedding_out: out shape/dtype mismatch");
  for (int64_t i = 0; i < indices.dim(); ++i) {
    TORCH_CHECK(out.size(i) == indices.size(i),
                "gaudi::embedding_out: leading dims mismatch between indices and out");
  }
  const int64_t num_tokens = indices.numel();
  if (num_tokens == 0) return out;

  ScopedContext ctx(dev);
  const grt_addr_t wa = resolve_tensor_addr(dev, weight);
  const grt_addr_t ia = resolve_tensor_addr(dev, indices);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{wa, tensor_nbytes(weight)}, {ia, tensor_nbytes(indices)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_embedding(
                  ctx, wa, ia, oa,
                  static_cast<uint32_t>(num_tokens),
                  static_cast<uint32_t>(weight.size(0)),
                  static_cast<uint32_t>(weight.size(1)),
                  (indices.scalar_type() == at::kLong) ? 1u : 0u, /*check_oob=*/1u),
              "grt_op_embedding");
    prep_op.commit();
  }
  return out;
}

at::Tensor& argmax_out_impl(const at::Tensor& logits,
                            at::Tensor& out_indices,
                            const std::optional<at::Tensor>& workspace_opt) {
  const int dev = require_gaudi_device(logits, "argmax_out logits");
  require_gaudi_device(out_indices, "argmax_out out_indices", dev);
  TORCH_CHECK(logits.dim() >= 1 && logits.is_contiguous(),
              "gaudi::argmax_out: logits must be contiguous >=1D");
  TORCH_CHECK(logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kFloat,
              "gaudi::argmax_out: logits must be BF16 or FP32");
  TORCH_CHECK(out_indices.is_contiguous() && out_indices.scalar_type() == at::kInt,
              "gaudi::argmax_out: out_indices must be contiguous INT32");
  TORCH_CHECK(logits.size(-1) < INT32_MAX, "gaudi::argmax_out: width exceeds index range");
  const uint32_t cols = static_cast<uint32_t>(logits.size(-1));
  TORCH_CHECK(cols > 0u, "gaudi::argmax_out: vocab dimension must be > 0");
  const int64_t rows64 = logits.numel() / static_cast<int64_t>(cols);
  TORCH_CHECK(out_indices.numel() == rows64,
              "gaudi::argmax_out: out_indices numel (", out_indices.numel(),
              ") != rows (", rows64, ")");
  if (rows64 == 0) return out_indices;
  TORCH_CHECK(rows64 <= INT32_MAX, "gaudi::argmax_out: row count exceeds TPC range");
  const uint32_t rows = static_cast<uint32_t>(rows64);
  const auto dt = to_grt_dtype(logits.scalar_type(), "gaudi::argmax_out");

  ScopedContext ctx(dev);
  const auto la = resolve_tensor_addr(dev, logits);
  const auto oa = resolve_tensor_addr(dev, out_indices);

  if (workspace_opt.has_value()) {
    const auto& ws = *workspace_opt;
    require_gaudi_device(ws, "argmax_out workspace", dev);
    const size_t bytes = grt_argmax_workspace_bytes(rows, cols);
    TORCH_CHECK(ws.is_contiguous() && tensor_nbytes(ws) >= bytes,
                "gaudi::argmax_out: expected contiguous workspace of at least ", bytes, " bytes");
    const auto wa = resolve_tensor_addr(dev, ws);
    {
      PreparedOpScope prep_op(ctx, {{la, tensor_nbytes(logits)}}, {{oa, tensor_nbytes(out_indices)}, {wa, bytes}});
      check_grt(grt_op_argmax(ctx, la, wa, oa, rows, cols, dt), "grt_op_argmax");
      prep_op.commit();
    }
  } else {
    size_t scratch = 0u;
    {
      PreparedOpScope prep_op(ctx, {{la, tensor_nbytes(logits)}}, {{oa, tensor_nbytes(out_indices)}});
      check_grt(grt_op_argmax_sram(ctx, la, oa, rows, cols, dt, /*wide=*/0u, &scratch),
                "grt_op_argmax_sram");
      prep_op.commit(scratch);
    }
  }
  return out_indices;
}

at::Tensor& apply_vocab_bitmask_out_impl(const at::Tensor& logits,
                                         const at::Tensor& bitmask,
                                         at::Tensor& out,
                                         int64_t active_cols,
                                         bool mask_tail) {
  const int dev = require_gaudi_device(logits, "apply_vocab_bitmask logits");
  require_gaudi_device(bitmask, "apply_vocab_bitmask bitmask", dev);
  require_gaudi_device(out, "apply_vocab_bitmask out", dev);
  TORCH_CHECK(logits.dim() == 2 && out.sizes() == logits.sizes() && bitmask.dim() == 2 &&
                  bitmask.size(0) == logits.size(0),
              "gaudi::apply_vocab_bitmask_out: expected 2D logits/out [rows, vocab] and bitmask [rows, words]");
  TORCH_CHECK(logits.is_contiguous() && bitmask.is_contiguous() && out.is_contiguous(),
              "gaudi::apply_vocab_bitmask_out: contiguous tensors required");
  TORCH_CHECK((logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kFloat) &&
                  out.scalar_type() == logits.scalar_type() &&
                  bitmask.scalar_type() == at::kInt,
              "gaudi::apply_vocab_bitmask_out: expected matching BF16/FP32 logits/out and INT32 bitmask");
  const uint32_t rows = static_cast<uint32_t>(logits.size(0));
  const uint32_t vocab = static_cast<uint32_t>(logits.size(1));
  const uint32_t mask_words = static_cast<uint32_t>(bitmask.size(1));
  TORCH_CHECK(active_cols >= 0 && active_cols <= std::numeric_limits<int32_t>::max(),
              "gaudi::apply_vocab_bitmask_out: active_cols out of range");
  const uint32_t eff_active = (active_cols == 0) ? vocab : static_cast<uint32_t>(active_cols);
  if (rows == 0u || vocab == 0u) return out;

  ScopedContext ctx(dev);
  const grt_addr_t la = resolve_tensor_addr(dev, logits);
  const grt_addr_t ba = resolve_tensor_addr(dev, bitmask);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{la, tensor_nbytes(logits)}, {ba, tensor_nbytes(bitmask)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_apply_vocab_bitmask(
                  ctx, la, ba, oa, rows, vocab, mask_words, eff_active,
                  mask_tail ? 1u : 0u,
                  to_grt_dtype(logits.scalar_type(), "gaudi::apply_vocab_bitmask_out")),
              "grt_op_apply_vocab_bitmask");
    prep_op.commit();
  }
  return out;
}

at::Tensor& sample_vocab_out_impl(const at::Tensor& logits,
                                  const at::Tensor& temperatures,
                                  const at::Tensor& top_ps,
                                  const at::Tensor& top_ks,
                                  const at::Tensor& min_ps,
                                  const at::Tensor& seeds,
                                  at::Tensor& out_ids,
                                  bool nan_to_neg_inf,
                                  const std::optional<at::Tensor>& out_chosen_logit,
                                  const std::optional<at::Tensor>& out_logsumexp,
                                  bool logprob_unscaled) {
  const int dev = require_gaudi_device(logits, "sample_vocab logits");
  require_gaudi_device(temperatures, "sample_vocab temperatures", dev);
  require_gaudi_device(top_ps, "sample_vocab top_ps", dev);
  require_gaudi_device(top_ks, "sample_vocab top_ks", dev);
  require_gaudi_device(min_ps, "sample_vocab min_ps", dev);
  require_gaudi_device(seeds, "sample_vocab seeds", dev);
  require_gaudi_device(out_ids, "sample_vocab out_ids", dev);
  const bool has_chosen = out_chosen_logit.has_value() && out_chosen_logit->defined();
  const bool has_lse = out_logsumexp.has_value() && out_logsumexp->defined();
  TORCH_CHECK(has_chosen == has_lse,
              "gaudi::sample_vocab_out: out_chosen_logit and out_logsumexp must either both be provided or both be None");
  TORCH_CHECK(logits.dim() == 2 && logits.is_contiguous() &&
                  (logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kFloat),
              "gaudi::sample_vocab_out: logits must be contiguous 2D [rows, vocab] BF16 or FP32");
  const int64_t rows = logits.size(0);
  const int64_t vocab = logits.size(1);
  TORCH_CHECK(temperatures.sizes() == at::IntArrayRef({rows}) && temperatures.is_contiguous() &&
                  temperatures.scalar_type() == at::kFloat &&
                  top_ps.sizes() == at::IntArrayRef({rows}) && top_ps.is_contiguous() &&
                  top_ps.scalar_type() == at::kFloat &&
                  top_ks.sizes() == at::IntArrayRef({rows}) && top_ks.is_contiguous() &&
                  top_ks.scalar_type() == at::kInt &&
                  min_ps.sizes() == at::IntArrayRef({rows}) && min_ps.is_contiguous() &&
                  min_ps.scalar_type() == at::kFloat &&
                  seeds.sizes() == at::IntArrayRef({rows, 2}) && seeds.is_contiguous() &&
                  seeds.scalar_type() == at::kInt &&
                  out_ids.sizes() == at::IntArrayRef({rows}) && out_ids.is_contiguous() &&
                  out_ids.scalar_type() == at::kInt,
              "gaudi::sample_vocab_out: invalid sampling parameter shapes or dtypes");
  if (has_chosen) {
    require_gaudi_device(*out_chosen_logit, "sample_vocab out_chosen_logit", dev);
    require_gaudi_device(*out_logsumexp, "sample_vocab out_logsumexp", dev);
    TORCH_CHECK(out_chosen_logit->sizes() == at::IntArrayRef({rows}) &&
                    out_chosen_logit->is_contiguous() &&
                    out_chosen_logit->scalar_type() == at::kFloat &&
                    out_logsumexp->sizes() == at::IntArrayRef({rows}) &&
                    out_logsumexp->is_contiguous() &&
                    out_logsumexp->scalar_type() == at::kFloat,
                "gaudi::sample_vocab_out: out_chosen_logit and out_logsumexp must be contiguous [rows] FP32");
  }
  if (rows == 0 || vocab == 0) return out_ids;

  ScopedContext ctx(dev);
  const grt_addr_t la = resolve_tensor_addr(dev, logits);
  const grt_addr_t ta = resolve_tensor_addr(dev, temperatures);
  const grt_addr_t pa = resolve_tensor_addr(dev, top_ps);
  const grt_addr_t ka = resolve_tensor_addr(dev, top_ks);
  const grt_addr_t ma = resolve_tensor_addr(dev, min_ps);
  const grt_addr_t sa = resolve_tensor_addr(dev, seeds);
  const grt_addr_t oa = resolve_tensor_addr(dev, out_ids);
  const grt_addr_t cla = has_chosen ? resolve_tensor_addr(dev, *out_chosen_logit) : grt_addr_t{};
  const grt_addr_t lsea = has_lse ? resolve_tensor_addr(dev, *out_logsumexp) : grt_addr_t{};
  std::vector<TensorSpan> outs = {{oa, tensor_nbytes(out_ids)}};
  if (has_chosen) {
    outs.push_back({cla, tensor_nbytes(*out_chosen_logit)});
    outs.push_back({lsea, tensor_nbytes(*out_logsumexp)});
  }
  {
    PreparedOpScope prep_op(ctx, {{la, tensor_nbytes(logits)}, {ta, tensor_nbytes(temperatures)},
            {pa, tensor_nbytes(top_ps)}, {ka, tensor_nbytes(top_ks)},
            {ma, tensor_nbytes(min_ps)}, {sa, tensor_nbytes(seeds)}}, outs);
    check_grt(grt_op_sample_vocab(
                  ctx, la, ta, pa, ka, ma, sa, oa,
                  static_cast<uint32_t>(rows), static_cast<uint32_t>(vocab),
                  to_grt_dtype(logits.scalar_type(), "gaudi::sample_vocab_out"),
                  nan_to_neg_inf ? 1u : 0u,
                  has_chosen ? cla : kNullGrtAddr,
                  has_lse ? lsea : kNullGrtAddr,
                  logprob_unscaled ? 1u : 0u),
              "grt_op_sample_vocab");
    prep_op.commit();
  }
  return out_ids;
}

at::Tensor& top_k_renorm_prob_out_impl(const at::Tensor& probs,
                                       const at::Tensor& top_ks,
                                       at::Tensor& out) {
  const int dev = require_gaudi_device(probs, "top_k_renorm_prob probs");
  require_gaudi_device(top_ks, "top_k_renorm_prob top_ks", dev);
  require_gaudi_device(out, "top_k_renorm_prob out", dev);
  TORCH_CHECK(probs.dim() == 2 && probs.is_contiguous() &&
                  (probs.scalar_type() == at::kFloat || probs.scalar_type() == at::kBFloat16),
              "gaudi::top_k_renorm_prob_out: probs must be contiguous 2D [rows, vocab] FP32 or BF16");
  const int64_t rows = probs.size(0);
  const int64_t vocab = probs.size(1);
  TORCH_CHECK(top_ks.sizes() == at::IntArrayRef({rows}) && top_ks.is_contiguous() &&
                  top_ks.scalar_type() == at::kInt &&
                  out.sizes() == probs.sizes() && out.is_contiguous() &&
                  out.scalar_type() == probs.scalar_type(),
              "gaudi::top_k_renorm_prob_out: invalid top_ks or out shape/dtype");
  if (rows == 0 || vocab == 0) return out;

  ScopedContext ctx(dev);
  const grt_addr_t pa = resolve_tensor_addr(dev, probs);
  const grt_addr_t ka = resolve_tensor_addr(dev, top_ks);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{pa, tensor_nbytes(probs)}, {ka, tensor_nbytes(top_ks)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_top_k_renorm_prob(
                  ctx, pa, ka, oa,
                  static_cast<uint32_t>(rows), static_cast<uint32_t>(vocab),
                  to_grt_dtype(probs.scalar_type(), "gaudi::top_k_renorm_prob_out")),
              "grt_op_top_k_renorm_prob");
    prep_op.commit();
  }
  return out;
}

at::Tensor& top_p_renorm_prob_out_impl(const at::Tensor& probs,
                                       const at::Tensor& top_ps,
                                       at::Tensor& out) {
  const int dev = require_gaudi_device(probs, "top_p_renorm_prob probs");
  require_gaudi_device(top_ps, "top_p_renorm_prob top_ps", dev);
  require_gaudi_device(out, "top_p_renorm_prob out", dev);
  TORCH_CHECK(probs.dim() == 2 && probs.is_contiguous() &&
                  (probs.scalar_type() == at::kFloat || probs.scalar_type() == at::kBFloat16),
              "gaudi::top_p_renorm_prob_out: probs must be contiguous 2D [rows, vocab] FP32 or BF16");
  const int64_t rows = probs.size(0);
  const int64_t vocab = probs.size(1);
  TORCH_CHECK(top_ps.sizes() == at::IntArrayRef({rows}) && top_ps.is_contiguous() &&
                  top_ps.scalar_type() == at::kFloat &&
                  out.sizes() == probs.sizes() && out.is_contiguous() &&
                  out.scalar_type() == probs.scalar_type(),
              "gaudi::top_p_renorm_prob_out: invalid top_ps or out shape/dtype");
  if (rows == 0 || vocab == 0) return out;

  ScopedContext ctx(dev);
  const grt_addr_t pa = resolve_tensor_addr(dev, probs);
  const grt_addr_t tpa = resolve_tensor_addr(dev, top_ps);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{pa, tensor_nbytes(probs)}, {tpa, tensor_nbytes(top_ps)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_top_p_renorm_prob(
                  ctx, pa, tpa, oa,
                  static_cast<uint32_t>(rows), static_cast<uint32_t>(vocab),
                  to_grt_dtype(probs.scalar_type(), "gaudi::top_p_renorm_prob_out")),
              "grt_op_top_p_renorm_prob");
    prep_op.commit();
  }
  return out;
}

void build_verify_tree_out_impl(const std::optional<at::Tensor>& top_scores_index,
                                const std::optional<at::Tensor>& parent_list,
                                const at::Tensor& seq_lens,
                                int64_t topk,
                                int64_t spec_steps,
                                int64_t num_verify_tokens,
                                at::Tensor& out_positions,
                                at::Tensor& out_retrieve_index,
                                at::Tensor& out_retrieve_next,
                                at::Tensor& out_retrieve_sib,
                                const std::optional<at::Tensor>& out_tree_mask) {
  const int dev = require_gaudi_device(seq_lens, "build_verify_tree seq_lens");
  require_gaudi_device(out_positions, "build_verify_tree out_positions", dev);
  require_gaudi_device(out_retrieve_index, "build_verify_tree out_retrieve_index", dev);
  require_gaudi_device(out_retrieve_next, "build_verify_tree out_retrieve_next", dev);
  require_gaudi_device(out_retrieve_sib, "build_verify_tree out_retrieve_sib", dev);
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.is_contiguous() && seq_lens.scalar_type() == at::kInt,
              "gaudi::build_verify_tree_out: seq_lens must be contiguous 1D [bs] INT32");
  TORCH_CHECK(num_verify_tokens >= 1 && num_verify_tokens <= 256 && topk >= 1 && spec_steps >= 0,
              "gaudi::build_verify_tree_out: invalid topk/spec_steps/num_verify_tokens");
  const int64_t bs = seq_lens.size(0);
  const std::array<int64_t, 2> k_shape_arr = {bs, num_verify_tokens};
  const at::IntArrayRef k_shape(k_shape_arr);
  TORCH_CHECK(out_positions.sizes() == k_shape && out_positions.is_contiguous() &&
                  out_positions.scalar_type() == at::kInt &&
                  out_retrieve_index.sizes() == k_shape && out_retrieve_index.is_contiguous() &&
                  out_retrieve_index.scalar_type() == at::kInt &&
                  out_retrieve_next.sizes() == k_shape && out_retrieve_next.is_contiguous() &&
                  out_retrieve_next.scalar_type() == at::kInt &&
                  out_retrieve_sib.sizes() == k_shape && out_retrieve_sib.is_contiguous() &&
                  out_retrieve_sib.scalar_type() == at::kInt,
              "gaudi::build_verify_tree_out: outputs must be contiguous [bs, k] INT32");

  const bool has_sel = top_scores_index.has_value() && top_scores_index->defined();
  if (num_verify_tokens > 1) {
    TORCH_CHECK(has_sel, "gaudi::build_verify_tree_out: top_scores_index required when k > 1");
    require_gaudi_device(*top_scores_index, "build_verify_tree top_scores_index", dev);
    TORCH_CHECK(top_scores_index->sizes() == at::IntArrayRef({bs, num_verify_tokens - 1}) &&
                    top_scores_index->is_contiguous() &&
                    top_scores_index->scalar_type() == at::kInt,
                "gaudi::build_verify_tree_out: top_scores_index must be contiguous [bs, k-1] INT32");
  }
  const bool has_par =
      parent_list.has_value() && parent_list->defined() && parent_list->numel() > 0;
  uint32_t parent_len = 0u;
  if (has_par) {
    require_gaudi_device(*parent_list, "build_verify_tree parent_list", dev);
    TORCH_CHECK(parent_list->dim() == 2 && parent_list->size(0) == bs &&
                    parent_list->is_contiguous() && parent_list->scalar_type() == at::kInt,
                "gaudi::build_verify_tree_out: parent_list must be contiguous [bs, parent_len] INT32");
    parent_len = static_cast<uint32_t>(parent_list->size(1));
  }
  const bool has_mask = out_tree_mask.has_value() && out_tree_mask->defined();
  if (has_mask) {
    require_gaudi_device(*out_tree_mask, "build_verify_tree out_tree_mask", dev);
    TORCH_CHECK(out_tree_mask->is_contiguous() &&
                    (out_tree_mask->scalar_type() == at::kBool ||
                     out_tree_mask->scalar_type() == at::kByte) &&
                    out_tree_mask->numel() == bs * num_verify_tokens * num_verify_tokens,
                "gaudi::build_verify_tree_out: out_tree_mask must be contiguous BOOL/UINT8 of size bs*k*k");
  }
  if (bs == 0) return;

  ScopedContext ctx(dev);
  const grt_addr_t sla = resolve_tensor_addr(dev, seq_lens);
  const grt_addr_t sela =
      (has_sel && top_scores_index->numel() > 0) ? resolve_tensor_addr(dev, *top_scores_index) : grt_addr_t{};
  const grt_addr_t para = has_par ? resolve_tensor_addr(dev, *parent_list) : grt_addr_t{};
  const grt_addr_t posa = resolve_tensor_addr(dev, out_positions);
  const grt_addr_t ria = resolve_tensor_addr(dev, out_retrieve_index);
  const grt_addr_t rna = resolve_tensor_addr(dev, out_retrieve_next);
  const grt_addr_t rsa = resolve_tensor_addr(dev, out_retrieve_sib);
  const grt_addr_t maska = has_mask ? resolve_tensor_addr(dev, *out_tree_mask) : grt_addr_t{};
  std::vector<TensorSpan> ins = {{sla, tensor_nbytes(seq_lens)}};
  if (has_sel && top_scores_index->numel() > 0) ins.push_back({sela, tensor_nbytes(*top_scores_index)});
  if (has_par) ins.push_back({para, tensor_nbytes(*parent_list)});
  std::vector<TensorSpan> outs = {
      {posa, tensor_nbytes(out_positions)}, {ria, tensor_nbytes(out_retrieve_index)},
      {rna, tensor_nbytes(out_retrieve_next)}, {rsa, tensor_nbytes(out_retrieve_sib)}};
  if (has_mask) outs.push_back({maska, tensor_nbytes(*out_tree_mask)});
  {
    PreparedOpScope prep_op(ctx, ins, outs);
    check_grt(grt_op_build_verify_tree(
                  ctx,
                  (has_sel && top_scores_index->numel() > 0) ? sela : kNullGrtAddr,
                  has_par ? para : kNullGrtAddr,
                  sla, posa, ria, rna, rsa,
                  has_mask ? maska : kNullGrtAddr,
                  static_cast<uint32_t>(bs), static_cast<uint32_t>(topk),
                  static_cast<uint32_t>(spec_steps), static_cast<uint32_t>(num_verify_tokens),
                  parent_len),
              "grt_op_build_verify_tree");
    prep_op.commit();
  }
}

void verify_tree_greedy_out_impl(const at::Tensor& candidates,
                                 const at::Tensor& retrieve_index,
                                 const at::Tensor& retrieve_next_token,
                                 const at::Tensor& retrieve_next_sib,
                                 const at::Tensor& target_predict,
                                 at::Tensor& out_predicts,
                                 at::Tensor& out_accept_index,
                                 at::Tensor& out_accept_num) {
  const int dev = require_gaudi_device(candidates, "verify_tree_greedy candidates");
  require_gaudi_device(retrieve_index, "verify_tree_greedy retrieve_index", dev);
  require_gaudi_device(retrieve_next_token, "verify_tree_greedy retrieve_next_token", dev);
  require_gaudi_device(retrieve_next_sib, "verify_tree_greedy retrieve_next_sib", dev);
  require_gaudi_device(target_predict, "verify_tree_greedy target_predict", dev);
  require_gaudi_device(out_predicts, "verify_tree_greedy out_predicts", dev);
  require_gaudi_device(out_accept_index, "verify_tree_greedy out_accept_index", dev);
  require_gaudi_device(out_accept_num, "verify_tree_greedy out_accept_num", dev);
  TORCH_CHECK(candidates.dim() == 2 && candidates.is_contiguous() &&
                  candidates.scalar_type() == at::kInt,
              "gaudi::verify_tree_greedy_out: candidates must be contiguous [bs, k] INT32");
  const int64_t bs = candidates.size(0);
  const int64_t k = candidates.size(1);
  const std::array<int64_t, 2> k_shape_arr = {bs, k};
  const at::IntArrayRef k_shape(k_shape_arr);
  TORCH_CHECK(retrieve_index.sizes() == k_shape && retrieve_index.is_contiguous() &&
                  retrieve_index.scalar_type() == at::kInt &&
                  retrieve_next_token.sizes() == k_shape && retrieve_next_token.is_contiguous() &&
                  retrieve_next_token.scalar_type() == at::kInt &&
                  retrieve_next_sib.sizes() == k_shape && retrieve_next_sib.is_contiguous() &&
                  retrieve_next_sib.scalar_type() == at::kInt &&
                  target_predict.sizes() == k_shape && target_predict.is_contiguous() &&
                  target_predict.scalar_type() == at::kInt &&
                  out_predicts.dim() == 1 && out_predicts.size(0) == bs * k &&
                  out_predicts.is_contiguous() && out_predicts.scalar_type() == at::kInt &&
                  out_accept_index.dim() == 2 && out_accept_index.size(0) == bs &&
                  out_accept_index.size(1) >= 1 && out_accept_index.is_contiguous() &&
                  out_accept_index.scalar_type() == at::kInt &&
                  out_accept_num.sizes() == at::IntArrayRef({bs}) &&
                  out_accept_num.is_contiguous() && out_accept_num.scalar_type() == at::kInt,
              "gaudi::verify_tree_greedy_out: invalid tensor shapes or dtypes");
  if (bs == 0 || k == 0) return;

  ScopedContext ctx(dev);
  const grt_addr_t ca = resolve_tensor_addr(dev, candidates);
  const grt_addr_t ria = resolve_tensor_addr(dev, retrieve_index);
  const grt_addr_t rna = resolve_tensor_addr(dev, retrieve_next_token);
  const grt_addr_t rsa = resolve_tensor_addr(dev, retrieve_next_sib);
  const grt_addr_t tpa = resolve_tensor_addr(dev, target_predict);
  const grt_addr_t opa = resolve_tensor_addr(dev, out_predicts);
  const grt_addr_t aia = resolve_tensor_addr(dev, out_accept_index);
  const grt_addr_t ana = resolve_tensor_addr(dev, out_accept_num);
  {
    PreparedOpScope prep_op(ctx, {{ca, tensor_nbytes(candidates)}, {ria, tensor_nbytes(retrieve_index)},
            {rna, tensor_nbytes(retrieve_next_token)}, {rsa, tensor_nbytes(retrieve_next_sib)},
            {tpa, tensor_nbytes(target_predict)}}, {{opa, tensor_nbytes(out_predicts)}, {aia, tensor_nbytes(out_accept_index)},
            {ana, tensor_nbytes(out_accept_num)}});
    check_grt(grt_op_verify_tree_greedy(
                  ctx, ca, ria, rna, rsa, tpa, opa, aia, ana,
                  static_cast<uint32_t>(bs), static_cast<uint32_t>(k),
                  static_cast<uint32_t>(out_accept_index.size(1))),
              "grt_op_verify_tree_greedy");
    prep_op.commit();
  }
}

void verify_tree_sample_out_impl(const at::Tensor& candidates,
                                 const at::Tensor& retrieve_index,
                                 const at::Tensor& retrieve_next_token,
                                 const at::Tensor& retrieve_next_sib,
                                 const at::Tensor& uniform_samples,
                                 const at::Tensor& final_uniform,
                                 const at::Tensor& target_probs,
                                 const std::optional<at::Tensor>& draft_probs,
                                 double threshold_single,
                                 double threshold_acc,
                                 bool use_rejection,
                                 at::Tensor& out_predicts,
                                 at::Tensor& out_accept_index,
                                 at::Tensor& out_accept_num) {
  const int dev = require_gaudi_device(candidates, "verify_tree_sample candidates");
  require_gaudi_device(retrieve_index, "verify_tree_sample retrieve_index", dev);
  require_gaudi_device(retrieve_next_token, "verify_tree_sample retrieve_next_token", dev);
  require_gaudi_device(retrieve_next_sib, "verify_tree_sample retrieve_next_sib", dev);
  require_gaudi_device(uniform_samples, "verify_tree_sample uniform_samples", dev);
  require_gaudi_device(final_uniform, "verify_tree_sample final_uniform", dev);
  require_gaudi_device(target_probs, "verify_tree_sample target_probs", dev);
  require_gaudi_device(out_predicts, "verify_tree_sample out_predicts", dev);
  require_gaudi_device(out_accept_index, "verify_tree_sample out_accept_index", dev);
  require_gaudi_device(out_accept_num, "verify_tree_sample out_accept_num", dev);
  TORCH_CHECK(candidates.dim() == 2 && candidates.is_contiguous() &&
                  candidates.scalar_type() == at::kInt,
              "gaudi::verify_tree_sample_out: candidates must be contiguous [bs, k] INT32");
  const int64_t bs = candidates.size(0);
  const int64_t k = candidates.size(1);
  const std::array<int64_t, 2> k_shape_arr = {bs, k};
  const at::IntArrayRef k_shape(k_shape_arr);
  TORCH_CHECK(retrieve_index.sizes() == k_shape && retrieve_index.is_contiguous() &&
                  retrieve_index.scalar_type() == at::kInt &&
                  retrieve_next_token.sizes() == k_shape && retrieve_next_token.is_contiguous() &&
                  retrieve_next_token.scalar_type() == at::kInt &&
                  retrieve_next_sib.sizes() == k_shape && retrieve_next_sib.is_contiguous() &&
                  retrieve_next_sib.scalar_type() == at::kInt &&
                  uniform_samples.dim() == 2 && uniform_samples.size(0) == bs &&
                  uniform_samples.is_contiguous() &&
                  uniform_samples.scalar_type() == at::kFloat &&
                  final_uniform.sizes() == at::IntArrayRef({bs}) && final_uniform.is_contiguous() &&
                  final_uniform.scalar_type() == at::kFloat &&
                  target_probs.dim() == 3 && target_probs.size(0) == bs &&
                  target_probs.size(1) == k && target_probs.is_contiguous() &&
                  target_probs.scalar_type() == at::kFloat &&
                  out_predicts.dim() == 1 && out_predicts.size(0) == bs * k &&
                  out_predicts.is_contiguous() && out_predicts.scalar_type() == at::kInt &&
                  out_accept_index.dim() == 2 && out_accept_index.size(0) == bs &&
                  out_accept_index.size(1) >= 1 && out_accept_index.is_contiguous() &&
                  out_accept_index.scalar_type() == at::kInt &&
                  out_accept_num.sizes() == at::IntArrayRef({bs}) &&
                  out_accept_num.is_contiguous() && out_accept_num.scalar_type() == at::kInt,
              "gaudi::verify_tree_sample_out: invalid tensor shapes or dtypes");
  const int64_t max_step = std::min<int64_t>(out_accept_index.size(1), k);
  const int64_t req_uniform_cols = use_rejection ? std::max<int64_t>(max_step - 1, 0) : k;
  const int64_t uniform_cols_i64 = uniform_samples.size(1);
  TORCH_CHECK(uniform_cols_i64 >= req_uniform_cols,
              "gaudi::verify_tree_sample_out: uniform_samples width ", uniform_cols_i64,
              " < required ", req_uniform_cols);
  const uint32_t uniform_cols = static_cast<uint32_t>(uniform_cols_i64);
  const int64_t vocab = target_probs.size(2);
  const bool has_draft = draft_probs.has_value() && draft_probs->defined();
  uint32_t draft_cols = 0u;
  if (use_rejection) {
    TORCH_CHECK(has_draft,
                "gaudi::verify_tree_sample_out: draft_probs required when use_rejection=True");
  }
  if (has_draft) {
    require_gaudi_device(*draft_probs, "verify_tree_sample draft_probs", dev);
    TORCH_CHECK(draft_probs->dim() == 3 && draft_probs->size(0) == bs &&
                    draft_probs->size(1) >= 1 && draft_probs->size(2) == vocab &&
                    draft_probs->is_contiguous() && draft_probs->scalar_type() == at::kFloat,
                "gaudi::verify_tree_sample_out: draft_probs must be contiguous [bs, cols, vocab] FP32");
    draft_cols = static_cast<uint32_t>(draft_probs->size(1));
  }
  if (bs == 0 || k == 0 || vocab == 0) return;

  ScopedContext ctx(dev);
  const grt_addr_t ca = resolve_tensor_addr(dev, candidates);
  const grt_addr_t ria = resolve_tensor_addr(dev, retrieve_index);
  const grt_addr_t rna = resolve_tensor_addr(dev, retrieve_next_token);
  const grt_addr_t rsa = resolve_tensor_addr(dev, retrieve_next_sib);
  const grt_addr_t usa = uniform_cols > 0u ? resolve_tensor_addr(dev, uniform_samples) : kNullGrtAddr;
  const grt_addr_t ufa = resolve_tensor_addr(dev, final_uniform);
  const grt_addr_t tpa = resolve_tensor_addr(dev, target_probs);
  const grt_addr_t dpa = has_draft ? resolve_tensor_addr(dev, *draft_probs) : grt_addr_t{};
  const grt_addr_t opa = resolve_tensor_addr(dev, out_predicts);
  const grt_addr_t aia = resolve_tensor_addr(dev, out_accept_index);
  const grt_addr_t ana = resolve_tensor_addr(dev, out_accept_num);
  std::vector<TensorSpan> ins = {
      {ca, tensor_nbytes(candidates)}, {ria, tensor_nbytes(retrieve_index)},
      {rna, tensor_nbytes(retrieve_next_token)}, {rsa, tensor_nbytes(retrieve_next_sib)},
      {ufa, tensor_nbytes(final_uniform)}, {tpa, tensor_nbytes(target_probs)}};
  if (uniform_cols > 0u) ins.push_back({usa, tensor_nbytes(uniform_samples)});
  if (has_draft) ins.push_back({dpa, tensor_nbytes(*draft_probs)});
  {
    PreparedOpScope prep_op(ctx, ins, {{opa, tensor_nbytes(out_predicts)}, {aia, tensor_nbytes(out_accept_index)},
            {ana, tensor_nbytes(out_accept_num)}});
    check_grt(grt_op_verify_tree_sample_v2(
                  ctx, ca, ria, rna, rsa, usa, ufa, tpa,
                  has_draft ? dpa : kNullGrtAddr,
                  opa, aia, ana,
                  static_cast<uint32_t>(bs), static_cast<uint32_t>(k),
                  static_cast<uint32_t>(out_accept_index.size(1)), static_cast<uint32_t>(vocab),
                  uniform_cols, draft_cols,
                  static_cast<float>(threshold_single), static_cast<float>(threshold_acc),
                  use_rejection ? 1u : 0u),
              "grt_op_verify_tree_sample_v2");
    prep_op.commit();
  }
}

std::tuple<at::Tensor, at::Tensor> fp8_row_quant_out_impl(const at::Tensor& x,
                                                          at::Tensor& out_fp8,
                                                          at::Tensor& out_scale,
                                                          double fp8_max) {
  const int dev = require_gaudi_device(x, "fp8_row_quant x");
  require_gaudi_device(out_fp8, "fp8_row_quant out_fp8", dev);
  require_gaudi_device(out_scale, "fp8_row_quant out_scale", dev);
  TORCH_CHECK(x.dim() >= 2 && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
              "gaudi::fp8_row_quant_out: x must be contiguous >=2D BF16");
  TORCH_CHECK(out_fp8.sizes() == x.sizes() && out_fp8.is_contiguous() &&
                  (out_fp8.scalar_type() == at::kFloat8_e4m3fn || out_fp8.scalar_type() == at::kByte),
              "gaudi::fp8_row_quant_out: out_fp8 must match x shape with float8_e4m3fn or uint8 dtype");
  const uint32_t cols = static_cast<uint32_t>(x.size(-1));
  const int64_t rows64 = x.numel() / static_cast<int64_t>(cols);
  TORCH_CHECK(out_scale.is_contiguous() && out_scale.scalar_type() == at::kFloat &&
                  out_scale.numel() == rows64,
              "gaudi::fp8_row_quant_out: out_scale must be contiguous FP32 with numel == rows");
  if (rows64 == 0) return {out_fp8, out_scale};

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t fa = resolve_tensor_addr(dev, out_fp8);
  const grt_addr_t sa = resolve_tensor_addr(dev, out_scale);
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(x)}}, {{fa, tensor_nbytes(out_fp8)}, {sa, tensor_nbytes(out_scale)}});
    check_grt(grt_op_fp8_row_quant(
                  ctx, xa, fa, sa, static_cast<uint32_t>(rows64), cols, static_cast<float>(fp8_max)),
              "grt_op_fp8_row_quant");
    prep_op.commit();
  }
  return {out_fp8, out_scale};
}

at::Tensor& fp8_linear_out_impl(const at::Tensor& x,
                                const at::Tensor& w_fp8,
                                const at::Tensor& w_scale,
                                at::Tensor& out,
                                const std::optional<at::Tensor>& bias_opt,
                                const std::optional<at::Tensor>& residual_opt,
                                double fp8_max,
                                const std::optional<at::Tensor>& input_scale) {
  const int dev = require_gaudi_device(x, "fp8_linear x");
  require_gaudi_device(w_fp8, "fp8_linear w_fp8", dev);
  require_gaudi_device(w_scale, "fp8_linear w_scale", dev);
  require_gaudi_device(out, "fp8_linear out", dev);
  const bool native = x.scalar_type() == at::kFloat8_e4m3fn;
  TORCH_CHECK(x.dim() >= 2 && x.is_contiguous() && (native || x.scalar_type() == at::kBFloat16),
              "gaudi::fp8_linear_out: expected contiguous BF16 or FP8_143 activations");
  TORCH_CHECK(native == input_scale.has_value(),
              "gaudi::fp8_linear_out: provide input_scale exactly for FP8_143 activations");
  TORCH_CHECK(w_fp8.dim() == 2 && w_fp8.is_contiguous() &&
                  (w_fp8.scalar_type() == at::kFloat8_e4m3fn || w_fp8.scalar_type() == at::kByte),
              "gaudi::fp8_linear_out: w_fp8 must be contiguous 2D [N, K] float8_e4m3fn or uint8");
  TORCH_CHECK(w_fp8.size(0) <= INT32_MAX && w_fp8.size(1) <= INT32_MAX,
              "gaudi::fp8_linear_out: weight dimensions exceed TPC range");
  const uint32_t N = static_cast<uint32_t>(w_fp8.size(0));
  const uint32_t K = static_cast<uint32_t>(w_fp8.size(1));
  TORCH_CHECK(x.size(-1) == K,
              "gaudi::fp8_linear_out: K mismatch x=", x.size(-1), " vs w_fp8=", K);
  TORCH_CHECK(w_scale.dim() == 1 && w_scale.size(0) == N && w_scale.is_contiguous() &&
                  w_scale.scalar_type() == at::kFloat,
              "gaudi::fp8_linear_out: w_scale must be contiguous 1D [N] FP32");
  TORCH_CHECK(K > 0, "gaudi::fp8_linear_out: K must be positive");
  const int64_t M64 = x.numel() / static_cast<int64_t>(K);
  TORCH_CHECK(M64 <= INT32_MAX, "gaudi::fp8_linear_out: row count exceeds TPC range");
  if (native) {
    require_gaudi_device(*input_scale, "fp8_linear input_scale", dev);
    TORCH_CHECK(input_scale->scalar_type() == at::kFloat && input_scale->is_contiguous() &&
                    (input_scale->numel() == 1 || input_scale->numel() == M64),
                "gaudi::fp8_linear_out: input_scale must be contiguous FP32, scalar or per row");
  }
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  out.dim() == x.dim() && out.size(-1) == N &&
                  out.numel() == M64 * static_cast<int64_t>(N),
              "gaudi::fp8_linear_out: out shape/dtype mismatch");
  for (int64_t i = 0; i + 1 < x.dim(); ++i) {
    TORCH_CHECK(out.size(i) == x.size(i),
                "gaudi::fp8_linear_out: leading dimensions of out must match x");
  }
  if (M64 == 0 || N == 0) return out;
  const uint32_t M = static_cast<uint32_t>(M64);

  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const bool has_res = residual_opt.has_value() && residual_opt->defined();
  uint32_t bias_dt = GRT_DTYPE_BF16;
  if (has_bias) {
    require_gaudi_device(*bias_opt, "fp8_linear bias", dev);
    TORCH_CHECK(bias_opt->dim() == 1 && bias_opt->size(0) == N && bias_opt->is_contiguous() &&
                    (bias_opt->scalar_type() == at::kBFloat16 || bias_opt->scalar_type() == at::kFloat),
                "gaudi::fp8_linear_out: bias must be contiguous 1D [N] BF16 or FP32");
    bias_dt = to_grt_dtype(bias_opt->scalar_type(), "gaudi::fp8_linear_out bias");
  }
  if (has_res) {
    require_gaudi_device(*residual_opt, "fp8_linear residual", dev);
    TORCH_CHECK(residual_opt->sizes() == out.sizes() && residual_opt->is_contiguous() &&
                    residual_opt->scalar_type() == at::kBFloat16,
                "gaudi::fp8_linear_out: residual must match out shape and BF16 dtype");
  }

  ScopedContext ctx(dev);

  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t sa = native ? resolve_tensor_addr(dev, *input_scale) : kNullGrtAddr;
  const grt_addr_t wa = resolve_tensor_addr(dev, w_fp8);
  const grt_addr_t wsa = resolve_tensor_addr(dev, w_scale);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const grt_addr_t ba = has_bias ? resolve_tensor_addr(dev, *bias_opt) : kNullGrtAddr;
  const grt_addr_t ra = has_res ? resolve_tensor_addr(dev, *residual_opt) : kNullGrtAddr;

  size_t sram_bytes = 0u;
  std::vector<TensorSpan> reads = {
      {xa, tensor_nbytes(x)}, {wa, tensor_nbytes(w_fp8)}, {wsa, tensor_nbytes(w_scale)}};
  if (native) reads.push_back({sa, tensor_nbytes(*input_scale)});
  if (has_bias) reads.push_back({ba, tensor_nbytes(*bias_opt)});
  if (has_res) reads.push_back({ra, tensor_nbytes(*residual_opt)});
  {
    PreparedOpScope prep_op(ctx, reads, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_fp8_linear(
                  ctx, xa, sa,
                  native ? static_cast<uint32_t>(input_scale->numel()) : 0u,
                  wa, wsa, ba, ra, oa,
                  M, N, K, bias_dt, static_cast<float>(fp8_max), &sram_bytes),
              "grt_op_fp8_linear");
    prep_op.commit(sram_bytes);
  }
  return out;
}

at::Tensor& block_fp8_linear_out_impl(const at::Tensor& x,
                                      const at::Tensor& w_fp8,
                                      const at::Tensor& w_scale,
                                      at::Tensor& out,
                                      const std::optional<at::Tensor>& bias_opt,
                                      const std::optional<at::Tensor>& residual_opt,
                                      int64_t block_n,
                                      int64_t block_k,
                                      double fp8_max) {
  const int dev = require_gaudi_device(x, "block_fp8_linear x");
  require_gaudi_device(w_fp8, "block_fp8_linear w_fp8", dev);
  require_gaudi_device(w_scale, "block_fp8_linear w_scale", dev);
  require_gaudi_device(out, "block_fp8_linear out", dev);
  TORCH_CHECK(x.dim() >= 2 && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
              "gaudi::block_fp8_linear_out: x must be contiguous >=2D BF16");
  TORCH_CHECK(w_fp8.dim() == 2 && w_fp8.is_contiguous() &&
                  (w_fp8.scalar_type() == at::kFloat8_e4m3fn || w_fp8.scalar_type() == at::kByte),
              "gaudi::block_fp8_linear_out: w_fp8 must be contiguous 2D [N, K] float8_e4m3fn or uint8");
  const uint32_t N = static_cast<uint32_t>(w_fp8.size(0));
  const uint32_t K = static_cast<uint32_t>(w_fp8.size(1));
  TORCH_CHECK(static_cast<uint32_t>(x.size(-1)) == K,
              "gaudi::block_fp8_linear_out: K mismatch x=", x.size(-1), " vs w_fp8=", K);
  TORCH_CHECK(block_n > 0 && block_k == 128,
              "gaudi::block_fp8_linear_out: requires block_n > 0 and block_k == 128");
  const int64_t exp_nb = (static_cast<int64_t>(N) + block_n - 1) / block_n;
  const int64_t exp_kb = (static_cast<int64_t>(K) + block_k - 1) / block_k;
  TORCH_CHECK(w_scale.dim() == 2 && w_scale.size(0) == exp_nb && w_scale.size(1) == exp_kb &&
                  w_scale.is_contiguous() && w_scale.scalar_type() == at::kFloat,
              "gaudi::block_fp8_linear_out: w_scale must be contiguous [", exp_nb, ", ", exp_kb, "] FP32");
  const int64_t M64 = x.numel() / static_cast<int64_t>(K);
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  out.dim() == x.dim() && out.size(-1) == N &&
                  out.numel() == M64 * static_cast<int64_t>(N),
              "gaudi::block_fp8_linear_out: out shape/dtype mismatch");
  for (int64_t i = 0; i + 1 < x.dim(); ++i) {
    TORCH_CHECK(out.size(i) == x.size(i),
                "gaudi::block_fp8_linear_out: leading dimensions of out must match x");
  }
  if (M64 == 0 || N == 0 || K == 0) return out;
  const uint32_t M = static_cast<uint32_t>(M64);

  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const bool has_res = residual_opt.has_value() && residual_opt->defined();
  uint32_t bias_dt = GRT_DTYPE_BF16;
  if (has_bias) {
    require_gaudi_device(*bias_opt, "block_fp8_linear bias", dev);
    TORCH_CHECK(bias_opt->dim() == 1 && bias_opt->size(0) == N && bias_opt->is_contiguous() &&
                    (bias_opt->scalar_type() == at::kBFloat16 || bias_opt->scalar_type() == at::kFloat),
                "gaudi::block_fp8_linear_out: bias must be contiguous 1D [N] BF16 or FP32");
    bias_dt = to_grt_dtype(bias_opt->scalar_type(), "block_fp8_linear bias");
  }
  if (has_res) {
    require_gaudi_device(*residual_opt, "block_fp8_linear residual", dev);
    TORCH_CHECK(residual_opt->sizes() == out.sizes() && residual_opt->is_contiguous() &&
                    residual_opt->scalar_type() == at::kBFloat16,
                "gaudi::block_fp8_linear_out: residual must match out shape and BF16 dtype");
  }

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t wa = resolve_tensor_addr(dev, w_fp8);
  const grt_addr_t wsa = resolve_tensor_addr(dev, w_scale);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const grt_addr_t ba = has_bias ? resolve_tensor_addr(dev, *bias_opt) : kNullGrtAddr;
  const grt_addr_t ra = has_res ? resolve_tensor_addr(dev, *residual_opt) : kNullGrtAddr;

  size_t scratch = 0u;
  std::vector<TensorSpan> reads = {
      {xa, tensor_nbytes(x)}, {wa, tensor_nbytes(w_fp8)}, {wsa, tensor_nbytes(w_scale)}};
  if (has_bias) reads.push_back({ba, tensor_nbytes(*bias_opt)});
  if (has_res) reads.push_back({ra, tensor_nbytes(*residual_opt)});
  {
    PreparedOpScope prep_op(ctx, reads, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_block_fp8_linear(
                  ctx, xa, wa, wsa, ba, ra, oa,
                  M, N, K, static_cast<uint32_t>(block_n), static_cast<uint32_t>(block_k),
                  bias_dt, static_cast<float>(fp8_max), &scratch),
              "grt_op_block_fp8_linear");
    prep_op.commit(scratch);
  }
  return out;
}

at::Tensor& stream_mix_combine_out_impl(const at::Tensor& x,
                                        const at::Tensor& weights,
                                        at::Tensor& out) {
  const int dev = require_gaudi_device(x, "stream_mix_combine x");
  require_gaudi_device(weights, "stream_mix_combine weights", dev);
  require_gaudi_device(out, "stream_mix_combine out", dev);
  TORCH_CHECK(x.is_contiguous() && weights.is_contiguous() && out.is_contiguous(),
              "gaudi::stream_mix_combine_out: contiguous tensors required");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weights.scalar_type() == at::kFloat &&
                  out.scalar_type() == at::kBFloat16,
              "gaudi::stream_mix_combine_out: x/out must be BF16 and weights FP32");
  TORCH_CHECK(weights.dim() == 2 && out.dim() == 2 &&
                  (x.dim() == 3 || x.dim() == 2),
              "gaudi::stream_mix_combine_out: expected weights[T,M], out[T,H], x[T,M,H] or [T,M*H]");
  const uint32_t T = static_cast<uint32_t>(weights.size(0));
  const uint32_t M = static_cast<uint32_t>(weights.size(1));
  const uint32_t H = static_cast<uint32_t>(out.size(1));
  TORCH_CHECK(out.size(0) == T && x.size(0) == T &&
                  x.numel() == static_cast<int64_t>(T) * M * H,
              "gaudi::stream_mix_combine_out: shape mismatch");
  if (T == 0u || H == 0u) return out;

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t wa = resolve_tensor_addr(dev, weights);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(x)}, {wa, tensor_nbytes(weights)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_stream_mix_combine(ctx, xa, wa, oa, T, M, H), "grt_op_stream_mix_combine");
    prep_op.commit();
  }
  return out;
}

at::Tensor& stream_mix_post_out_impl(const at::Tensor& y,
                                     const at::Tensor& residual,
                                     const at::Tensor& post_weights,
                                     const at::Tensor& comb_matrix,
                                     at::Tensor& out) {
  const int dev = require_gaudi_device(y, "stream_mix_post y");
  require_gaudi_device(residual, "stream_mix_post residual", dev);
  require_gaudi_device(post_weights, "stream_mix_post post_weights", dev);
  require_gaudi_device(comb_matrix, "stream_mix_post comb_matrix", dev);
  require_gaudi_device(out, "stream_mix_post out", dev);
  TORCH_CHECK(y.is_contiguous() && residual.is_contiguous() &&
                  post_weights.is_contiguous() && comb_matrix.is_contiguous() && out.is_contiguous(),
              "gaudi::stream_mix_post_out: contiguous tensors required");
  TORCH_CHECK(y.scalar_type() == at::kBFloat16 && residual.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16 &&
                  post_weights.scalar_type() == at::kFloat && comb_matrix.scalar_type() == at::kFloat,
              "gaudi::stream_mix_post_out: y/residual/out must be BF16 and post_weights/comb_matrix FP32");
  TORCH_CHECK(y.dim() == 2 && residual.dim() == 3 && out.sizes() == residual.sizes() &&
                  post_weights.dim() == 2 && comb_matrix.dim() == 3,
              "gaudi::stream_mix_post_out: expected y[T,H], residual/out[T,M,H], post[T,M], comb[T,M,M]");
  const uint32_t T = static_cast<uint32_t>(residual.size(0));
  const uint32_t M = static_cast<uint32_t>(residual.size(1));
  const uint32_t H = static_cast<uint32_t>(residual.size(2));
  TORCH_CHECK(y.size(0) == T && y.size(1) == H &&
                  post_weights.size(0) == T && post_weights.size(1) == M &&
                  comb_matrix.size(0) == T && comb_matrix.size(1) == M && comb_matrix.size(2) == M,
              "gaudi::stream_mix_post_out: shape mismatch");
  if (T == 0u || H == 0u) return out;

  ScopedContext ctx(dev);
  const grt_addr_t ya = resolve_tensor_addr(dev, y);
  const grt_addr_t ra = resolve_tensor_addr(dev, residual);
  const grt_addr_t pa = resolve_tensor_addr(dev, post_weights);
  const grt_addr_t ca = resolve_tensor_addr(dev, comb_matrix);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{ya, tensor_nbytes(y)}, {ra, tensor_nbytes(residual)},
            {pa, tensor_nbytes(post_weights)}, {ca, tensor_nbytes(comb_matrix)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_stream_mix_post(ctx, ya, ra, pa, ca, oa, T, M, H), "grt_op_stream_mix_post");
    prep_op.commit();
  }
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> stream_mix_sinkhorn_out_impl(
    const at::Tensor& mixes,
    const at::Tensor& scale,
    const at::Tensor& base,
    at::Tensor& out_pre,
    at::Tensor& out_post,
    at::Tensor& out_comb,
    int64_t sinkhorn_iters,
    double eps) {
  const int dev = require_gaudi_device(mixes, "stream_mix_sinkhorn mixes");
  require_gaudi_device(scale, "stream_mix_sinkhorn scale", dev);
  require_gaudi_device(base, "stream_mix_sinkhorn base", dev);
  require_gaudi_device(out_pre, "stream_mix_sinkhorn out_pre", dev);
  require_gaudi_device(out_post, "stream_mix_sinkhorn out_post", dev);
  require_gaudi_device(out_comb, "stream_mix_sinkhorn out_comb", dev);
  TORCH_CHECK(mixes.is_contiguous() && scale.is_contiguous() && base.is_contiguous() &&
                  out_pre.is_contiguous() && out_post.is_contiguous() && out_comb.is_contiguous(),
              "gaudi::stream_mix_sinkhorn_out: contiguous tensors required");
  TORCH_CHECK(mixes.scalar_type() == at::kFloat && scale.scalar_type() == at::kFloat &&
                  base.scalar_type() == at::kFloat && out_pre.scalar_type() == at::kFloat &&
                  out_post.scalar_type() == at::kFloat && out_comb.scalar_type() == at::kFloat,
              "gaudi::stream_mix_sinkhorn_out: FP32 tensors required");
  TORCH_CHECK(mixes.dim() == 2 && scale.numel() == 3 && base.dim() == 1 &&
                  out_pre.dim() == 2 && out_post.dim() == 2 && out_comb.dim() == 3,
              "gaudi::stream_mix_sinkhorn_out: rank mismatch");
  const uint32_t T = static_cast<uint32_t>(mixes.size(0));
  const uint32_t M = static_cast<uint32_t>(out_pre.size(1));
  const uint32_t C = (2u + M) * M;
  TORCH_CHECK(mixes.size(1) == C && base.size(0) == C &&
                  out_pre.size(0) == T && out_post.sizes() == out_pre.sizes() &&
                  out_comb.size(0) == T && out_comb.size(1) == M && out_comb.size(2) == M,
              "gaudi::stream_mix_sinkhorn_out: shape mismatch");
  if (T == 0u) return {out_pre, out_post, out_comb};

  ScopedContext ctx(dev);
  const grt_addr_t ma = resolve_tensor_addr(dev, mixes);
  const grt_addr_t sa = resolve_tensor_addr(dev, scale);
  const grt_addr_t ba = resolve_tensor_addr(dev, base);
  const grt_addr_t pra = resolve_tensor_addr(dev, out_pre);
  const grt_addr_t poa = resolve_tensor_addr(dev, out_post);
  const grt_addr_t coa = resolve_tensor_addr(dev, out_comb);
  {
    PreparedOpScope prep_op(ctx, {{ma, tensor_nbytes(mixes)}, {sa, tensor_nbytes(scale)}, {ba, tensor_nbytes(base)}}, {{pra, tensor_nbytes(out_pre)}, {poa, tensor_nbytes(out_post)}, {coa, tensor_nbytes(out_comb)}});
    check_grt(grt_op_stream_mix_sinkhorn(
                  ctx, ma, sa, ba, pra, poa, coa, T, M,
                  static_cast<uint32_t>(sinkhorn_iters), static_cast<float>(eps)),
              "grt_op_stream_mix_sinkhorn");
    prep_op.commit();
  }
  return {out_pre, out_post, out_comb};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> stream_mix_stats_out_impl(
    const at::Tensor& x,
    const at::Tensor& proj_weight,
    const at::Tensor& scale,
    const at::Tensor& base,
    at::Tensor& out_pre,
    at::Tensor& out_post,
    at::Tensor& out_comb,
    int64_t sinkhorn_iters,
    double rms_eps,
    double eps) {
  const int dev = require_gaudi_device(x, "stream_mix_stats x");
  require_gaudi_device(proj_weight, "stream_mix_stats proj_weight", dev);
  require_gaudi_device(scale, "stream_mix_stats scale", dev);
  require_gaudi_device(base, "stream_mix_stats base", dev);
  require_gaudi_device(out_pre, "stream_mix_stats out_pre", dev);
  require_gaudi_device(out_post, "stream_mix_stats out_post", dev);
  require_gaudi_device(out_comb, "stream_mix_stats out_comb", dev);
  TORCH_CHECK(x.is_contiguous() && proj_weight.is_contiguous() && scale.is_contiguous() &&
                  base.is_contiguous() && out_pre.is_contiguous() &&
                  out_post.is_contiguous() && out_comb.is_contiguous(),
              "gaudi::stream_mix_stats_out: contiguous tensors required");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && proj_weight.scalar_type() == at::kFloat &&
                  scale.scalar_type() == at::kFloat && base.scalar_type() == at::kFloat &&
                  out_pre.scalar_type() == at::kFloat && out_post.scalar_type() == at::kFloat &&
                  out_comb.scalar_type() == at::kFloat,
              "gaudi::stream_mix_stats_out: x must be BF16 and weights/outputs FP32");
  TORCH_CHECK((x.dim() == 3 || x.dim() == 2) && proj_weight.dim() == 2 &&
                  scale.numel() == 3 && base.dim() == 1 &&
                  out_pre.dim() == 2 && out_post.dim() == 2 && out_comb.dim() == 3,
              "gaudi::stream_mix_stats_out: rank mismatch");
  const uint32_t T = static_cast<uint32_t>(x.size(0));
  const uint32_t M = static_cast<uint32_t>(out_pre.size(1));
  const uint32_t C = (2u + M) * M;
  const uint32_t D = static_cast<uint32_t>(proj_weight.size(1));
  TORCH_CHECK(M > 0u && (D % M) == 0u && proj_weight.size(0) == C && base.size(0) == C &&
                  x.numel() == static_cast<int64_t>(T) * D &&
                  out_pre.size(0) == T && out_post.sizes() == out_pre.sizes() &&
                  out_comb.size(0) == T && out_comb.size(1) == M && out_comb.size(2) == M,
              "gaudi::stream_mix_stats_out: shape mismatch");
  if (T == 0u) return {out_pre, out_post, out_comb};

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t wa = resolve_tensor_addr(dev, proj_weight);
  const grt_addr_t sa = resolve_tensor_addr(dev, scale);
  const grt_addr_t ba = resolve_tensor_addr(dev, base);
  const grt_addr_t pra = resolve_tensor_addr(dev, out_pre);
  const grt_addr_t poa = resolve_tensor_addr(dev, out_post);
  const grt_addr_t coa = resolve_tensor_addr(dev, out_comb);
  size_t scratch = 0u;
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(x)}, {wa, tensor_nbytes(proj_weight)},
            {sa, tensor_nbytes(scale)}, {ba, tensor_nbytes(base)}}, {{pra, tensor_nbytes(out_pre)}, {poa, tensor_nbytes(out_post)}, {coa, tensor_nbytes(out_comb)}});
    check_grt(grt_op_stream_mix_stats(
                  ctx, xa, wa, sa, ba, pra, poa, coa,
                  T, M, D / M, static_cast<uint32_t>(sinkhorn_iters),
                  static_cast<float>(rms_eps), static_cast<float>(eps), &scratch),
              "grt_op_stream_mix_stats");
    prep_op.commit(scratch);
  }
  return {out_pre, out_post, out_comb};
}

at::Tensor& gated_norm_residual_out_impl(const at::Tensor& x,
                                         const at::Tensor& kv,
                                         const at::Tensor& q_weight,
                                         const at::Tensor& k_weight,
                                         at::Tensor& out,
                                         const std::optional<at::Tensor>& mask_ids_opt,
                                         double eps,
                                         double clamp_value,
                                         int64_t skip_id) {
  const int dev = require_gaudi_device(x, "gated_norm_residual x");
  require_gaudi_device(kv, "gated_norm_residual kv", dev);
  require_gaudi_device(q_weight, "gated_norm_residual q_weight", dev);
  require_gaudi_device(k_weight, "gated_norm_residual k_weight", dev);
  require_gaudi_device(out, "gated_norm_residual out", dev);
  TORCH_CHECK(x.is_contiguous() && kv.is_contiguous() && q_weight.is_contiguous() &&
                  k_weight.is_contiguous() && out.is_contiguous(),
              "gaudi::gated_norm_residual_out: contiguous tensors required");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && kv.scalar_type() == at::kBFloat16 &&
                  q_weight.scalar_type() == at::kBFloat16 && k_weight.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              "gaudi::gated_norm_residual_out: BF16 tensors required");
  TORCH_CHECK(x.dim() == 3 && out.sizes() == x.sizes() &&
                  q_weight.dim() == 2 && k_weight.sizes() == q_weight.sizes(),
              "gaudi::gated_norm_residual_out: expected x/out[T,M,D], q_weight/k_weight[M,D]");
  const uint32_t T = static_cast<uint32_t>(x.size(0));
  const uint32_t M = static_cast<uint32_t>(x.size(1));
  const uint32_t D = static_cast<uint32_t>(x.size(2));
  TORCH_CHECK(q_weight.size(0) == M && q_weight.size(1) == D &&
                  kv.size(0) == T && kv.numel() == static_cast<int64_t>(T) * (M + 1u) * D,
              "gaudi::gated_norm_residual_out: kv/weight shape mismatch");
  if (T == 0u || D == 0u) return out;

  const bool has_mask = mask_ids_opt.has_value() && mask_ids_opt->defined();
  bool mask_is_i64 = false;
  grt_addr_t ma{};
  size_t m_nb = 0u;
  if (has_mask) {
    require_gaudi_device(*mask_ids_opt, "gated_norm_residual mask_ids", dev);
    TORCH_CHECK(mask_ids_opt->is_contiguous() && mask_ids_opt->numel() == T &&
                    (mask_ids_opt->scalar_type() == at::kInt ||
                     mask_ids_opt->scalar_type() == at::kLong),
                "gaudi::gated_norm_residual_out: mask_ids must be contiguous [T] int32 or int64");
    mask_is_i64 = (mask_ids_opt->scalar_type() == at::kLong);
    ma = resolve_tensor_addr(dev, *mask_ids_opt);
    m_nb = tensor_nbytes(*mask_ids_opt);
  }

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t kva = resolve_tensor_addr(dev, kv);
  const grt_addr_t qwa = resolve_tensor_addr(dev, q_weight);
  const grt_addr_t kwa = resolve_tensor_addr(dev, k_weight);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<TensorSpan> reads = {
      {xa, tensor_nbytes(x)}, {kva, tensor_nbytes(kv)},
      {qwa, tensor_nbytes(q_weight)}, {kwa, tensor_nbytes(k_weight)}};
  if (has_mask) reads.push_back({ma, m_nb});
  {
    PreparedOpScope prep_op(ctx, reads, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_gated_norm_residual(
                  ctx, xa, kva, qwa, kwa, has_mask ? ma : kNullGrtAddr, oa,
                  T, M, D, static_cast<float>(eps), static_cast<float>(clamp_value),
                  skip_id, mask_is_i64 ? 1u : 0u),
              "grt_op_gated_norm_residual");
    prep_op.commit();
  }
  return out;
}

at::Tensor& rotary_pos_tail_out_impl(const at::Tensor& x,
                                     const at::Tensor& freqs_cos_sin,
                                     const at::Tensor& positions,
                                     at::Tensor& out,
                                     bool inverse) {
  const int dev = require_gaudi_device(x, "rotary_pos_tail x");
  require_gaudi_device(freqs_cos_sin, "rotary_pos_tail freqs_cos_sin", dev);
  require_gaudi_device(positions, "rotary_pos_tail positions", dev);
  require_gaudi_device(out, "rotary_pos_tail out", dev);
  TORCH_CHECK(x.is_contiguous() && freqs_cos_sin.is_contiguous() &&
                  positions.is_contiguous() && out.is_contiguous(),
              "gaudi::rotary_pos_tail_out: contiguous tensors required");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
              "gaudi::rotary_pos_tail_out: x and out must be BF16");
  TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && out.sizes() == x.sizes(),
              "gaudi::rotary_pos_tail_out: x/out must be 2D [T, D] or 3D [T, H, D] with matching shape");
  TORCH_CHECK(positions.dim() == 1 && positions.size(0) == x.size(0) &&
                  (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong),
              "gaudi::rotary_pos_tail_out: positions must be 1D [T] int32 or int64");
  TORCH_CHECK(freqs_cos_sin.dim() == 2 &&
                  (freqs_cos_sin.scalar_type() == at::kFloat ||
                   freqs_cos_sin.scalar_type() == at::kComplexFloat),
              "gaudi::rotary_pos_tail_out: freqs_cos_sin must be 2D FP32 [max_pos, rope_dim] or complex64 [max_pos, rope_dim/2]");

  const uint32_t T = static_cast<uint32_t>(x.size(0));
  const uint32_t H = (x.dim() == 3) ? static_cast<uint32_t>(x.size(1)) : 1u;
  const uint32_t D = static_cast<uint32_t>(x.size(-1));
  const uint32_t max_pos = static_cast<uint32_t>(freqs_cos_sin.size(0));
  const uint32_t rope_dim = (freqs_cos_sin.scalar_type() == at::kComplexFloat)
      ? static_cast<uint32_t>(freqs_cos_sin.size(1) * 2)
      : static_cast<uint32_t>(freqs_cos_sin.size(1));
  TORCH_CHECK(rope_dim > 0u && (rope_dim % 2u) == 0u && rope_dim <= D,
              "gaudi::rotary_pos_tail_out: invalid rope_dim=", rope_dim, " for head_dim=", D);
  if (T == 0u) return out;

  const bool pos_is_i64 = (positions.scalar_type() == at::kLong);
  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t fa = resolve_tensor_addr(dev, freqs_cos_sin);
  const grt_addr_t pa = resolve_tensor_addr(dev, positions);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{xa, tensor_nbytes(x)}, {fa, tensor_nbytes(freqs_cos_sin)}, {pa, tensor_nbytes(positions)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_rotary_pos_tail(
                  ctx, xa, fa, pa, oa, T, H, D, rope_dim, max_pos,
                  inverse ? 1u : 0u, pos_is_i64 ? 1u : 0u),
              "grt_op_rotary_pos_tail");
    prep_op.commit();
  }
  return out;
}

at::Tensor& sparse_kv_attention_sram_out_impl(const at::Tensor& q,
                                              const std::optional<at::Tensor>& k_cache_a_opt,
                                              const std::optional<at::Tensor>& indices_a_opt,
                                              at::Tensor& out,
                                              const std::optional<at::Tensor>& lengths_a_opt,
                                              const std::optional<at::Tensor>& k_cache_b_opt,
                                              const std::optional<at::Tensor>& indices_b_opt,
                                              const std::optional<at::Tensor>& lengths_b_opt,
                                              const std::optional<at::Tensor>& attn_sink_opt,
                                              std::optional<double> sm_scale_opt,
                                              const std::optional<at::Tensor>& out_lse_opt,
                                              const std::string& kv_format,
                                              const std::optional<at::Tensor>& k_scale_a_opt,
                                              const std::optional<at::Tensor>& k_scale_b_opt) {
  const int dev = require_gaudi_device(q, "sparse_kv_attention_sram q");
  require_gaudi_device(out, "sparse_kv_attention_sram out", dev);
  const auto fmt = parse_kv_format(kv_format, "gaudi::sparse_kv_attention_sram_out");
  TORCH_CHECK(q.dim() == 3 && q.is_contiguous() && q.scalar_type() == at::kBFloat16,
              "gaudi::sparse_kv_attention_sram_out: q must be contiguous 3D [T, H_q, D] BF16");
  TORCH_CHECK(out.sizes() == q.sizes() && out.is_contiguous() && out.scalar_type() == at::kBFloat16,
              "gaudi::sparse_kv_attention_sram_out: out must match q shape and BF16 dtype");

  const uint32_t T = static_cast<uint32_t>(q.size(0));
  const uint32_t H = static_cast<uint32_t>(q.size(1));
  const uint32_t D = static_cast<uint32_t>(q.size(2));
  TORCH_CHECK((D % 32u) == 0u, "gaudi::sparse_kv_attention_sram_out: head_dim must be a multiple of 32");
  if (T == 0u) return out;

  const float scale = sm_scale_opt.has_value()
      ? static_cast<float>(*sm_scale_opt)
      : (1.0f / std::sqrt(static_cast<float>(D)));
  const uint32_t expected_d0 = grt_kv_format_data_dim0(fmt, D);
  const bool has_sc = (fmt != GRT_KV_FORMAT_BF16);

  auto validate_source = [&](const std::optional<at::Tensor>& kc_opt,
                             const std::optional<at::Tensor>& ksc_opt,
                             const std::optional<at::Tensor>& idx_opt,
                             const std::optional<at::Tensor>& len_opt,
                             const char* tag,
                             grt_addr_t& kc_a, grt_addr_t& ksc_a,
                             grt_addr_t& idx_a, grt_addr_t& len_a,
                             uint32_t& num_slots, uint32_t& k_cnt,
                             std::vector<TensorSpan>& reads) {
    kc_a = {}; ksc_a = {}; idx_a = {}; len_a = {};
    num_slots = 0u; k_cnt = 0u;
    const bool has_kc = kc_opt.has_value() && kc_opt->defined();
    const bool has_idx = idx_opt.has_value() && idx_opt->defined();
    if (!has_kc && !has_idx) {
      TORCH_CHECK(!ksc_opt.has_value() || !ksc_opt->defined(),
                  "gaudi::sparse_kv_attention_sram_out: ", tag, " scale passed without k_cache");
      return;
    }
    TORCH_CHECK(has_kc && has_idx, "gaudi::sparse_kv_attention_sram_out: ", tag, " cache and indices must both be provided");
    validate_kv_storage(*kc_opt, ksc_opt, fmt, D, dev,
                        "gaudi::sparse_kv_attention_sram_out", tag);
    require_gaudi_device(*idx_opt, tag, dev);
    TORCH_CHECK(idx_opt->dim() == 2 && idx_opt->is_contiguous() &&
                    idx_opt->scalar_type() == at::kInt && idx_opt->size(0) == T,
                "gaudi::sparse_kv_attention_sram_out: ", tag, " indices must be contiguous [T, K] int32");
    num_slots = static_cast<uint32_t>(kc_opt->numel() / static_cast<int64_t>(expected_d0));
    k_cnt = static_cast<uint32_t>(idx_opt->size(1));
    if (k_cnt == 0u) return;
    kc_a = resolve_tensor_addr(dev, *kc_opt);
    idx_a = resolve_tensor_addr(dev, *idx_opt);
    reads.push_back({kc_a, tensor_nbytes(*kc_opt)});
    reads.push_back({idx_a, tensor_nbytes(*idx_opt)});
    if (has_sc) {
      ksc_a = resolve_tensor_addr(dev, *ksc_opt);
      reads.push_back({ksc_a, tensor_nbytes(*ksc_opt)});
    }
    if (len_opt.has_value() && len_opt->defined()) {
      require_gaudi_device(*len_opt, tag, dev);
      TORCH_CHECK(len_opt->dim() == 1 && len_opt->is_contiguous() &&
                      len_opt->scalar_type() == at::kInt && len_opt->size(0) == T,
                  "gaudi::sparse_kv_attention_sram_out: ", tag, " lengths must be contiguous [T] int32");
      len_a = resolve_tensor_addr(dev, *len_opt);
      reads.push_back({len_a, tensor_nbytes(*len_opt)});
    }
  };

  ScopedContext ctx(dev);
  const grt_addr_t qa = resolve_tensor_addr(dev, q);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<TensorSpan> reads = {{qa, tensor_nbytes(q)}};

  grt_addr_t kca{}, ksca{}, ia{}, la{}, kcb{}, kscb{}, ib{}, lb{};
  uint32_t nsa = 0u, ka = 0u, nsb = 0u, kb = 0u;
  validate_source(k_cache_a_opt, k_scale_a_opt, indices_a_opt, lengths_a_opt,
                  "source_a", kca, ksca, ia, la, nsa, ka, reads);
  validate_source(k_cache_b_opt, k_scale_b_opt, indices_b_opt, lengths_b_opt,
                  "source_b", kcb, kscb, ib, lb, nsb, kb, reads);

  grt_addr_t sinka{};
  const bool has_sink = attn_sink_opt.has_value() && attn_sink_opt->defined();
  if (has_sink) {
    require_gaudi_device(*attn_sink_opt, "sparse_kv_attention_sram attn_sink", dev);
    TORCH_CHECK(attn_sink_opt->dim() == 1 && attn_sink_opt->is_contiguous() &&
                    attn_sink_opt->scalar_type() == at::kFloat && attn_sink_opt->size(0) == H,
                "gaudi::sparse_kv_attention_sram_out: attn_sink must be contiguous [H_q] FP32");
    sinka = resolve_tensor_addr(dev, *attn_sink_opt);
    reads.push_back({sinka, tensor_nbytes(*attn_sink_opt)});
  }

  grt_addr_t lsea{};
  const bool has_lse = out_lse_opt.has_value() && out_lse_opt->defined();
  std::vector<TensorSpan> writes = {{oa, tensor_nbytes(out)}};
  if (has_lse) {
    require_gaudi_device(*out_lse_opt, "sparse_kv_attention_sram out_lse", dev);
    TORCH_CHECK(out_lse_opt->is_contiguous() && out_lse_opt->scalar_type() == at::kFloat &&
                    out_lse_opt->numel() == static_cast<int64_t>(T) * H,
                "gaudi::sparse_kv_attention_sram_out: out_lse must be contiguous [T, H_q] FP32");
    lsea = resolve_tensor_addr(dev, *out_lse_opt);
    writes.push_back({lsea, tensor_nbytes(*out_lse_opt)});
  }

  size_t scratch = 0u;
  {
    PreparedOpScope prep_op(ctx, reads, writes);
    check_grt(grt_op_sparse_kv_attention_sram(
                  ctx, qa,
                  ka > 0u ? kca : kNullGrtAddr,
                  ka > 0u ? ia : kNullGrtAddr,
                  la.addr != 0ull ? la : kNullGrtAddr,
                  kb > 0u ? kcb : kNullGrtAddr,
                  kb > 0u ? ib : kNullGrtAddr,
                  lb.addr != 0ull ? lb : kNullGrtAddr,
                  has_sink ? sinka : kNullGrtAddr,
                  oa,
                  T, H, D, nsa, ka, nsb, kb, scale,
                  has_lse ? lsea : kNullGrtAddr,
                  fmt,
                  (ka > 0u && has_sc) ? ksca : kNullGrtAddr,
                  (kb > 0u && has_sc) ? kscb : kNullGrtAddr,
                  &scratch),
              "grt_op_sparse_kv_attention_sram");
    prep_op.commit(scratch);
  }
  return out;
}

at::Tensor& sliding_window_attention_sram_out_impl(const at::Tensor& q,
                                                   const at::Tensor& k_cache,
                                                   const std::optional<at::Tensor>& kv_slots_opt,
                                                   at::IntArrayRef cu_seqlens_q_arr,
                                                   at::IntArrayRef cu_seqlens_kv_arr,
                                                   int64_t window_size,
                                                   at::Tensor& out,
                                                   const std::optional<at::Tensor>& attn_sink_opt,
                                                   const std::optional<at::Tensor>& out_lse_opt,
                                                   std::optional<double> sm_scale_opt,
                                                   const std::string& kv_format,
                                                   const std::optional<at::Tensor>& k_scale_opt) {
  const int dev = require_gaudi_device(q, "sliding_window_attention_sram q");
  require_gaudi_device(out, "sliding_window_attention_sram out", dev);
  const auto fmt = parse_kv_format(kv_format, "gaudi::sliding_window_attention_sram_out");
  TORCH_CHECK(q.dim() == 3 && q.is_contiguous() && q.scalar_type() == at::kBFloat16,
              "gaudi::sliding_window_attention_sram_out: q must be contiguous [T, H_q, D] BF16");
  TORCH_CHECK(out.sizes() == q.sizes() && out.is_contiguous() && out.scalar_type() == at::kBFloat16,
              "gaudi::sliding_window_attention_sram_out: out must match q shape and BF16 dtype");
  const uint32_t T = static_cast<uint32_t>(q.size(0));
  const uint32_t H = static_cast<uint32_t>(q.size(1));
  const uint32_t D = static_cast<uint32_t>(q.size(2));
  validate_kv_storage(k_cache, k_scale_opt, fmt, D, dev,
                      "gaudi::sliding_window_attention_sram_out", "k_cache");
  TORCH_CHECK(cu_seqlens_q_arr.size() >= 2 && cu_seqlens_q_arr.size() == cu_seqlens_kv_arr.size(),
              "gaudi::sliding_window_attention_sram_out: cu_seqlens_q and cu_seqlens_kv must have equal length >= 2");
  TORCH_CHECK(window_size >= 0, "gaudi::sliding_window_attention_sram_out: window_size must be >= 0");
  if (T == 0u) return out;

  const uint32_t B = static_cast<uint32_t>(cu_seqlens_q_arr.size() - 1);
  std::vector<uint32_t> cu_q(B + 1u), cu_kv(B + 1u);
  for (uint32_t i = 0u; i <= B; ++i) {
    TORCH_CHECK(cu_seqlens_q_arr[i] >= 0 && cu_seqlens_kv_arr[i] >= 0,
                "gaudi::sliding_window_attention_sram_out: negative cu_seqlens entry");
    cu_q[i] = static_cast<uint32_t>(cu_seqlens_q_arr[i]);
    cu_kv[i] = static_cast<uint32_t>(cu_seqlens_kv_arr[i]);
  }
  const uint32_t expected_d0 = grt_kv_format_data_dim0(fmt, D);
  const uint32_t num_slots = static_cast<uint32_t>(k_cache.numel() / static_cast<int64_t>(expected_d0));
  const float scale = sm_scale_opt.has_value()
      ? static_cast<float>(*sm_scale_opt)
      : (1.0f / std::sqrt(static_cast<float>(D)));

  ScopedContext ctx(dev);
  const grt_addr_t qa = resolve_tensor_addr(dev, q);
  const grt_addr_t ka = resolve_tensor_addr(dev, k_cache);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  std::vector<TensorSpan> reads = {{qa, tensor_nbytes(q)}, {ka, tensor_nbytes(k_cache)}};
  std::vector<TensorSpan> writes = {{oa, tensor_nbytes(out)}};
  grt_addr_t ksca{};
  const bool has_sc = (fmt != GRT_KV_FORMAT_BF16);
  if (has_sc) {
    ksca = resolve_tensor_addr(dev, *k_scale_opt);
    reads.push_back({ksca, tensor_nbytes(*k_scale_opt)});
  }

  grt_addr_t sla{};
  uint32_t total_kv = num_slots;
  const bool has_slots = kv_slots_opt.has_value() && kv_slots_opt->defined();
  if (has_slots) {
    require_gaudi_device(*kv_slots_opt, "sliding_window_attention_sram kv_slots", dev);
    TORCH_CHECK(kv_slots_opt->dim() == 1 && kv_slots_opt->is_contiguous() &&
                    kv_slots_opt->scalar_type() == at::kInt,
                "gaudi::sliding_window_attention_sram_out: kv_slots must be contiguous 1D int32");
    total_kv = static_cast<uint32_t>(kv_slots_opt->numel());
    sla = resolve_tensor_addr(dev, *kv_slots_opt);
    reads.push_back({sla, tensor_nbytes(*kv_slots_opt)});
  }

  grt_addr_t sinka{};
  const bool has_sink = attn_sink_opt.has_value() && attn_sink_opt->defined();
  if (has_sink) {
    require_gaudi_device(*attn_sink_opt, "sliding_window_attention_sram attn_sink", dev);
    TORCH_CHECK(attn_sink_opt->dim() == 1 && attn_sink_opt->is_contiguous() &&
                    attn_sink_opt->scalar_type() == at::kFloat && attn_sink_opt->size(0) == H,
                "gaudi::sliding_window_attention_sram_out: attn_sink must be contiguous [H_q] FP32");
    sinka = resolve_tensor_addr(dev, *attn_sink_opt);
    reads.push_back({sinka, tensor_nbytes(*attn_sink_opt)});
  }

  grt_addr_t lsea{};
  const bool has_lse = out_lse_opt.has_value() && out_lse_opt->defined();
  if (has_lse) {
    require_gaudi_device(*out_lse_opt, "sliding_window_attention_sram out_lse", dev);
    TORCH_CHECK(out_lse_opt->is_contiguous() && out_lse_opt->scalar_type() == at::kFloat &&
                    out_lse_opt->numel() == static_cast<int64_t>(T) * H,
                "gaudi::sliding_window_attention_sram_out: out_lse must be contiguous [T, H_q] FP32");
    lsea = resolve_tensor_addr(dev, *out_lse_opt);
    writes.push_back({lsea, tensor_nbytes(*out_lse_opt)});
  }

  size_t scratch = 0u;
  {
    PreparedOpScope prep_op(ctx, reads, writes);
    check_grt(grt_op_sliding_window_attention_sram(
                  ctx, qa, ka, has_slots ? sla : kNullGrtAddr,
                  cu_q.data(), cu_kv.data(), B,
                  has_sink ? sinka : kNullGrtAddr, oa,
                  has_lse ? lsea : kNullGrtAddr,
                  T, H, D, num_slots, total_kv, static_cast<uint32_t>(window_size), scale,
                  fmt, has_sc ? ksca : kNullGrtAddr, &scratch),
              "grt_op_sliding_window_attention_sram");
    prep_op.commit(scratch);
  }
  return out;
}

at::Tensor& merge_attention_outputs_out_impl(const at::Tensor& out_a,
                                             const at::Tensor& lse_a,
                                             const at::Tensor& out_b,
                                             const at::Tensor& lse_b,
                                             at::Tensor& out) {
  const int dev = require_gaudi_device(out_a, "merge_attention_outputs out_a");
  require_gaudi_device(lse_a, "merge_attention_outputs lse_a", dev);
  require_gaudi_device(out_b, "merge_attention_outputs out_b", dev);
  require_gaudi_device(lse_b, "merge_attention_outputs lse_b", dev);
  require_gaudi_device(out, "merge_attention_outputs out", dev);
  TORCH_CHECK(out_a.is_contiguous() && out_b.is_contiguous() && out.is_contiguous() &&
                  lse_a.is_contiguous() && lse_b.is_contiguous(),
              "gaudi::merge_attention_outputs_out: contiguous tensors required");
  TORCH_CHECK(out_a.scalar_type() == at::kBFloat16 && out_b.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16 &&
                  lse_a.scalar_type() == at::kFloat && lse_b.scalar_type() == at::kFloat,
              "gaudi::merge_attention_outputs_out: out_* must be BF16 and lse_* must be FP32");
  TORCH_CHECK(out_a.dim() >= 2 && out_b.sizes() == out_a.sizes() && out.sizes() == out_a.sizes(),
              "gaudi::merge_attention_outputs_out: out_a, out_b, out shapes must match");
  const uint32_t D = static_cast<uint32_t>(out_a.size(-1));
  const uint32_t rows = (D > 0u) ? static_cast<uint32_t>(out_a.numel() / static_cast<int64_t>(D)) : 0u;
  TORCH_CHECK(lse_a.numel() == rows && lse_b.numel() == rows,
              "gaudi::merge_attention_outputs_out: lse numel must equal out.numel() / head_dim");
  if (rows == 0u || D == 0u) return out;
  ScopedContext ctx(dev);
  const grt_addr_t oa = resolve_tensor_addr(dev, out_a);
  const grt_addr_t la = resolve_tensor_addr(dev, lse_a);
  const grt_addr_t ob = resolve_tensor_addr(dev, out_b);
  const grt_addr_t lb = resolve_tensor_addr(dev, lse_b);
  const grt_addr_t oo = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{oa, tensor_nbytes(out_a)}, {la, tensor_nbytes(lse_a)},
                 {ob, tensor_nbytes(out_b)}, {lb, tensor_nbytes(lse_b)}}, {{oo, tensor_nbytes(out)}});
    check_grt(grt_op_merge_attention_outputs(ctx, oa, la, ob, lb, oo, rows, D),
              "grt_op_merge_attention_outputs");
    prep_op.commit();
  }
  return out;
}

at::Tensor& weighted_relu_reduce_out_impl(const at::Tensor& scores,
                                          const at::Tensor& weights,
                                          at::Tensor& out) {
  const int dev = require_gaudi_device(scores, "weighted_relu_reduce scores");
  require_gaudi_device(weights, "weighted_relu_reduce weights", dev);
  require_gaudi_device(out, "weighted_relu_reduce out", dev);
  TORCH_CHECK(scores.dim() == 3 && scores.is_contiguous() && scores.scalar_type() == at::kBFloat16,
              "gaudi::weighted_relu_reduce_out: scores must be contiguous [R, H, W] BF16");
  TORCH_CHECK(weights.dim() == 2 && weights.is_contiguous() &&
                  (weights.scalar_type() == at::kBFloat16 || weights.scalar_type() == at::kFloat) &&
                  weights.size(0) == scores.size(0) && weights.size(1) == scores.size(1),
              "gaudi::weighted_relu_reduce_out: weights must be contiguous [R, H] BF16/FP32");
  TORCH_CHECK(out.dim() == 2 && out.is_contiguous() && out.scalar_type() == at::kFloat &&
                  out.size(0) == scores.size(0) && out.size(1) == scores.size(2),
              "gaudi::weighted_relu_reduce_out: out must be contiguous [R, W] FP32");
  const uint32_t R = static_cast<uint32_t>(scores.size(0));
  const uint32_t H = static_cast<uint32_t>(scores.size(1));
  const uint32_t W = static_cast<uint32_t>(scores.size(2));
  if (R == 0u || W == 0u) return out;
  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, scores);
  const grt_addr_t wa = resolve_tensor_addr(dev, weights);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const uint32_t wdt =
      (weights.scalar_type() == at::kBFloat16) ? GRT_DTYPE_BF16 : GRT_DTYPE_FP32;
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(scores)}, {wa, tensor_nbytes(weights)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_weighted_relu_reduce(ctx, sa, wa, oa, R, H, W, wdt),
              "grt_op_weighted_relu_reduce");
    prep_op.commit();
  }
  return out;
}

at::Tensor& fp8_mlp_sram_out_impl(const at::Tensor& x,
                                  const at::Tensor& gamma,
                                  const at::Tensor& w_gate_up_fp8,
                                  const at::Tensor& w_gate_up_scale,
                                  const at::Tensor& w_down_fp8,
                                  const at::Tensor& w_down_scale,
                                  at::Tensor& out,
                                  const std::optional<at::Tensor>& residual_opt,
                                  double eps,
                                  double weight_offset,
                                  double fp8_max) {
  const int dev = require_gaudi_device(x, "fp8_mlp_sram x");
  require_gaudi_device(gamma, "fp8_mlp_sram gamma", dev);
  require_gaudi_device(w_gate_up_fp8, "fp8_mlp_sram w_gate_up_fp8", dev);
  require_gaudi_device(w_gate_up_scale, "fp8_mlp_sram w_gate_up_scale", dev);
  require_gaudi_device(w_down_fp8, "fp8_mlp_sram w_down_fp8", dev);
  require_gaudi_device(w_down_scale, "fp8_mlp_sram w_down_scale", dev);
  require_gaudi_device(out, "fp8_mlp_sram out", dev);
  TORCH_CHECK(x.dim() == 2 && out.sizes() == x.sizes() &&
                  x.is_contiguous() && out.is_contiguous() &&
                  x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
              "gaudi::fp8_mlp_sram_out: x and out must be contiguous 2D [T, H] BF16");
  const uint32_t rows = static_cast<uint32_t>(x.size(0));
  const uint32_t H = static_cast<uint32_t>(x.size(1));
  TORCH_CHECK(gamma.sizes() == at::IntArrayRef({H}) && gamma.is_contiguous() &&
                  gamma.scalar_type() == at::kBFloat16,
              "gaudi::fp8_mlp_sram_out: gamma must be [H] BF16");
  TORCH_CHECK(w_gate_up_fp8.dim() == 2 && w_gate_up_fp8.size(1) == H &&
                  (w_gate_up_fp8.size(0) % 2) == 0 && w_gate_up_fp8.is_contiguous() &&
                  (w_gate_up_fp8.scalar_type() == at::kFloat8_e4m3fn ||
                   w_gate_up_fp8.scalar_type() == at::kByte),
              "gaudi::fp8_mlp_sram_out: w_gate_up_fp8 must be [2*I, H] float8_e4m3fn or uint8");
  const uint32_t I = static_cast<uint32_t>(w_gate_up_fp8.size(0) / 2);
  TORCH_CHECK(w_gate_up_scale.sizes() == at::IntArrayRef({2 * I}) &&
                  w_gate_up_scale.is_contiguous() && w_gate_up_scale.scalar_type() == at::kFloat &&
                  w_down_fp8.sizes() == at::IntArrayRef({H, I}) && w_down_fp8.is_contiguous() &&
                  (w_down_fp8.scalar_type() == at::kFloat8_e4m3fn ||
                   w_down_fp8.scalar_type() == at::kByte) &&
                  w_down_scale.sizes() == at::IntArrayRef({H}) && w_down_scale.is_contiguous() &&
                  w_down_scale.scalar_type() == at::kFloat,
              "gaudi::fp8_mlp_sram_out: w_down or scale shape/dtype mismatch");
  const bool has_res = residual_opt.has_value() && residual_opt->defined();
  if (has_res) {
    require_gaudi_device(*residual_opt, "fp8_mlp_sram residual", dev);
    TORCH_CHECK(residual_opt->sizes() == out.sizes() && residual_opt->is_contiguous() &&
                    residual_opt->scalar_type() == at::kBFloat16,
                "gaudi::fp8_mlp_sram_out: residual must match out [T, H] BF16");
  }
  if (rows == 0u) return out;

  ScopedContext ctx(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t ga = resolve_tensor_addr(dev, gamma);
  const grt_addr_t wgua = resolve_tensor_addr(dev, w_gate_up_fp8);
  const grt_addr_t wgusa = resolve_tensor_addr(dev, w_gate_up_scale);
  const grt_addr_t wda = resolve_tensor_addr(dev, w_down_fp8);
  const grt_addr_t wdsa = resolve_tensor_addr(dev, w_down_scale);
  const grt_addr_t ra = has_res ? resolve_tensor_addr(dev, *residual_opt) : kNullGrtAddr;
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  size_t scratch = 0u;
  std::vector<TensorSpan> reads = {
      {xa, tensor_nbytes(x)}, {ga, tensor_nbytes(gamma)},
      {wgua, tensor_nbytes(w_gate_up_fp8)}, {wgusa, tensor_nbytes(w_gate_up_scale)},
      {wda, tensor_nbytes(w_down_fp8)}, {wdsa, tensor_nbytes(w_down_scale)}};
  if (has_res) reads.push_back({ra, tensor_nbytes(*residual_opt)});
  {
    PreparedOpScope prep_op(ctx, reads, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_fp8_mlp_sram(
                  ctx, xa, ga, wgua, wgusa, wda, wdsa, ra, oa,
                  rows, H, I, static_cast<float>(eps), static_cast<float>(weight_offset),
                  static_cast<float>(fp8_max), &scratch),
              "grt_op_fp8_mlp_sram");
    prep_op.commit(scratch);
  }
  return out;
}

at::Tensor& row_gather_out_impl(const at::Tensor& src,
                                const at::Tensor& indices,
                                at::Tensor& out,
                                bool skip_negative,
                                int64_t src_col_stride,
                                int64_t rshift_i32) {
  const int dev = require_gaudi_device(src, "row_gather_out src");
  require_gaudi_device(indices, "row_gather_out indices", dev);
  require_gaudi_device(out, "row_gather_out out", dev);
  TORCH_CHECK(src.dim() >= 1 && indices.dim() == 1 && out.dim() == src.dim(),
              "gaudi::row_gather_out: expected >=1D src/out of matching rank and 1D indices");
  TORCH_CHECK(src.is_contiguous() && indices.is_contiguous() && out.is_contiguous(),
              "gaudi::row_gather_out: contiguous tensors required");
  TORCH_CHECK(indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong,
              "gaudi::row_gather_out: indices must be int32 or int64");
  TORCH_CHECK(src.scalar_type() == out.scalar_type(),
              "gaudi::row_gather_out: src and out must share dtype");
  TORCH_CHECK(out.size(0) == indices.size(0),
              "gaudi::row_gather_out: out.size(0) must match indices.size(0)");
  TORCH_CHECK(src_col_stride >= 1 && rshift_i32 >= 0 && rshift_i32 < 32,
              "gaudi::row_gather_out: invalid src_col_stride or rshift_i32");

  const uint32_t num_out_rows = static_cast<uint32_t>(out.size(0));
  const uint32_t num_src_rows = static_cast<uint32_t>(src.size(0));
  if (num_out_rows == 0u || out.numel() == 0) return out;
  TORCH_CHECK(num_src_rows > 0u, "gaudi::row_gather_out: empty src");

  const int64_t src_row_stride64 = src.numel() / static_cast<int64_t>(num_src_rows);
  const int64_t out_row_elems64 = out.numel() / static_cast<int64_t>(num_out_rows);
  TORCH_CHECK(out_row_elems64 > 0 &&
                  (out_row_elems64 - 1) * src_col_stride < src_row_stride64,
              "gaudi::row_gather_out: strided gather exceeds src row stride (",
              out_row_elems64, " * ", src_col_stride, " vs ", src_row_stride64, ")");

  uint32_t dt = GRT_DTYPE_BF16;
  uint32_t eff_row_elems = static_cast<uint32_t>(out_row_elems64);
  uint32_t eff_src_stride = static_cast<uint32_t>(src_row_stride64);
  if (src.scalar_type() == at::kLong) {
    TORCH_CHECK(src_col_stride == 1 && rshift_i32 == 0,
                "gaudi::row_gather_out: strided/shifted gather requires int32");
    dt = GRT_DTYPE_INT32;
    eff_row_elems *= 2u;
    eff_src_stride *= 2u;
  } else {
    dt = to_grt_dtype(src.scalar_type(), "gaudi::row_gather_out");
  }

  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src);
  const grt_addr_t ia = resolve_tensor_addr(dev, indices);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}, {ia, tensor_nbytes(indices)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_row_gather(
                  ctx, sa, ia, oa,
                  num_out_rows, num_src_rows, eff_row_elems, dt,
                  (indices.scalar_type() == at::kLong) ? 1u : 0u,
                  skip_negative ? 1u : 0u,
                  static_cast<uint32_t>(src_col_stride),
                  eff_src_stride,
                  static_cast<uint32_t>(rshift_i32),
                  /*check_oob=*/0u),
              "grt_op_row_gather");
    prep_op.commit();
  }
  return out;
}

at::Tensor& row_span_scatter_impl(const at::Tensor& src, const at::Tensor& rows,
                                  const at::Tensor& starts, const at::Tensor& ends,
                                  at::Tensor& dst) {
  const int dev = require_gaudi_device(dst, "row_span_scatter_ dst");
  TORCH_CHECK(dst.dim() == 2 && dst.scalar_type() == at::kInt && dst.is_contiguous() &&
              dst.size(0) <= INT32_MAX && dst.size(1) <= INT32_MAX,
              "row_span_scatter_: expected a contiguous INT32 matrix");
  for (auto* t : {&src, &rows, &starts, &ends}) {
    require_gaudi_device(*t, "row_span_scatter_ input", dev);
    TORCH_CHECK(t->dim() == 1 && t->is_contiguous() && t->numel() <= INT32_MAX &&
                (t->scalar_type() == at::kInt || t->scalar_type() == at::kLong),
                "row_span_scatter_: expected contiguous integer vectors");
  }
  TORCH_CHECK(starts.scalar_type() == at::kInt && ends.scalar_type() == at::kInt &&
              rows.numel() == starts.numel() && rows.numel() == ends.numel(),
              "row_span_scatter_: expected one pair of INT32 bounds per row");
  if (!src.numel()) return dst;
  ScopedContext ctx(dev);
  const auto sa = resolve_tensor_addr(dev, src);
  const auto ra = resolve_tensor_addr(dev, rows);
  const auto ba = resolve_tensor_addr(dev, starts);
  const auto ea = resolve_tensor_addr(dev, ends);
  const auto da = resolve_tensor_addr(dev, dst);
  size_t scratch = 0u;
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}, {ra, tensor_nbytes(rows)},
                 {ba, tensor_nbytes(starts)}, {ea, tensor_nbytes(ends)}}, {{da, tensor_nbytes(dst)}});
    check_grt(grt_op_row_span_scatter_i32(
                  ctx, sa, ra, ba, ea, da,
                  static_cast<uint32_t>(src.numel()), static_cast<uint32_t>(rows.numel()),
                  static_cast<uint32_t>(dst.size(0)), static_cast<uint32_t>(dst.size(1)),
                  (src.scalar_type() == at::kLong) ? 1u : 0u,
                  (rows.scalar_type() == at::kLong) ? 1u : 0u,
                  &scratch),
              "grt_op_row_span_scatter_i32");
    prep_op.commit(scratch);
  }
  return dst;
}

at::Tensor& row_scatter_inplace_impl(const std::optional<at::Tensor>& src_opt,
                                     const at::Tensor& indices,
                                     at::Tensor& dst,
                                     bool fill_zero) {
  const int dev = require_gaudi_device(dst, "row_scatter_ dst");
  require_gaudi_device(indices, "row_scatter_ indices", dev);
  TORCH_CHECK(dst.dim() >= 1 && indices.dim() == 1,
              "gaudi::row_scatter_: expected >=1D dst and 1D indices");
  TORCH_CHECK(indices.is_contiguous(),
              "gaudi::row_scatter_: contiguous indices required");
  TORCH_CHECK(indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong,
              "gaudi::row_scatter_: indices must be int32 or int64");

  const uint32_t num_in_rows = static_cast<uint32_t>(indices.size(0));
  const uint32_t num_dst_rows = static_cast<uint32_t>(dst.size(0));
  if (num_in_rows == 0u || dst.numel() == 0) return dst;
  TORCH_CHECK(num_dst_rows > 0u, "gaudi::row_scatter_: empty dst");
  const int64_t row_elems64 = dst.numel() / static_cast<int64_t>(num_dst_rows);
  int64_t dst_row_stride64 = row_elems64;
  if (!dst.is_contiguous()) {
    int64_t exp_s = 1;
    for (int64_t d = dst.dim() - 1; d >= 1; --d) {
      if (dst.size(d) > 1) {
        TORCH_CHECK(dst.stride(d) == exp_s,
                    "gaudi::row_scatter_: dst inner dimensions must be contiguous");
      }
      exp_s *= dst.size(d);
    }
    if (num_dst_rows > 1u) {
      dst_row_stride64 = dst.stride(0);
      TORCH_CHECK(dst_row_stride64 >= row_elems64,
                  "gaudi::row_scatter_: dst dim-0 stride must be >= row elements");
    }
  }

  grt_addr_t sa{};
  size_t s_nb = 0u;
  if (!fill_zero) {
    TORCH_CHECK(src_opt.has_value() && src_opt->defined(),
                "gaudi::row_scatter_: src tensor required when fill_zero=False");
    const at::Tensor& src = *src_opt;
    require_gaudi_device(src, "row_scatter_ src", dev);
    TORCH_CHECK(src.is_contiguous() && src.scalar_type() == dst.scalar_type() &&
                    src.size(0) == indices.size(0) &&
                    src.numel() == static_cast<int64_t>(num_in_rows) * row_elems64,
                "gaudi::row_scatter_: src shape/dtype mismatch");
    sa = resolve_tensor_addr(dev, src);
    s_nb = tensor_nbytes(src);
  }

  uint32_t dt = GRT_DTYPE_BF16;
  int64_t scale = 1;
  if (dst.scalar_type() == at::kLong) {
    dt = GRT_DTYPE_INT32;
    scale = 2;
  } else {
    dt = to_grt_dtype(dst.scalar_type(), "gaudi::row_scatter_");
  }
  const int64_t eff_elems64 = row_elems64 * scale;
  const int64_t eff_stride64 = dst_row_stride64 * scale;
  TORCH_CHECK(eff_stride64 <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::row_scatter_: dst row stride overflows TPC int32");
  const uint32_t eff_row_elems = static_cast<uint32_t>(eff_elems64);
  const uint32_t eff_dst_stride = static_cast<uint32_t>(eff_stride64);
  const size_t dst_span_bytes = static_cast<size_t>(
      (static_cast<uint64_t>(num_dst_rows - 1u) * eff_dst_stride + eff_row_elems) *
      static_cast<uint64_t>(grt_dtype_size(dt)));

  ScopedContext ctx(dev);
  const grt_addr_t ia = resolve_tensor_addr(dev, indices);
  const grt_addr_t da = resolve_tensor_addr(dev, dst);
  std::vector<TensorSpan> reads = {{ia, tensor_nbytes(indices)}};
  if (!fill_zero && s_nb > 0u) reads.push_back({sa, s_nb});
  {
    PreparedOpScope prep_op(ctx, reads, {{da, dst_span_bytes}});
    check_grt(grt_op_row_scatter(
                  ctx, fill_zero ? kNullGrtAddr : sa, ia, da,
                  num_in_rows, num_dst_rows, eff_row_elems, dt,
                  (indices.scalar_type() == at::kLong) ? 1u : 0u,
                  fill_zero ? 1u : 0u,
                  (eff_dst_stride == eff_row_elems) ? 0u : eff_dst_stride,
                  /*check_oob=*/0u),
              "grt_op_row_scatter");
    prep_op.commit();
  }
  return dst;
}

std::tuple<at::Tensor, at::Tensor> repack_mxfp4_nk_to_kn_out_impl(
    const at::Tensor& w_nk,
    const at::Tensor& s_nk,
    at::Tensor& w_kn,
    at::Tensor& s_kn,
    int64_t block_k) {
  const int dev = require_gaudi_device(w_nk, "repack_mxfp4_nk_to_kn w_nk");
  require_gaudi_device(w_kn, "repack_mxfp4_nk_to_kn w_kn", dev);
  TORCH_CHECK(w_nk.is_contiguous() && w_kn.is_contiguous() &&
                  w_nk.element_size() == 1 && w_kn.element_size() == 1,
              "gaudi::repack_mxfp4_nk_to_kn_out: w_nk and w_kn must be contiguous 1-byte tensors");
  TORCH_CHECK(w_nk.dim() >= 2 && w_kn.dim() == w_nk.dim(),
              "gaudi::repack_mxfp4_nk_to_kn_out: w_nk and w_kn must have matching rank >= 2");
  const int64_t N = w_nk.size(-2);
  const int64_t half_k = w_nk.size(-1);
  const int64_t K = half_k * 2;
  TORCH_CHECK(N >= 2 && (N % 2) == 0 && half_k >= 1,
              "gaudi::repack_mxfp4_nk_to_kn_out: N and K must be even >= 2");
  int64_t batch = 1;
  for (int64_t d = 0; d < w_nk.dim() - 2; ++d) {
    TORCH_CHECK(w_kn.size(d) == w_nk.size(d),
                "gaudi::repack_mxfp4_nk_to_kn_out: leading batch dims mismatch");
    batch *= w_nk.size(d);
  }
  TORCH_CHECK(w_kn.size(-2) == K && w_kn.size(-1) == N / 2,
              "gaudi::repack_mxfp4_nk_to_kn_out: w_kn shape must be [..., K, N/2]");

  const bool has_scales = (s_nk.numel() > 0 || s_kn.numel() > 0);
  if (has_scales) {
    require_gaudi_device(s_nk, "repack_mxfp4_nk_to_kn s_nk", dev);
    require_gaudi_device(s_kn, "repack_mxfp4_nk_to_kn s_kn", dev);
    TORCH_CHECK(s_nk.is_contiguous() && s_kn.is_contiguous() &&
                    s_nk.element_size() == 1 && s_kn.element_size() == 1,
                "gaudi::repack_mxfp4_nk_to_kn_out: s_nk and s_kn must be contiguous 1-byte tensors");
    TORCH_CHECK(block_k > 0 && (K % block_k) == 0,
                "gaudi::repack_mxfp4_nk_to_kn_out: K must be divisible by block_k > 0");
    const int64_t k_blocks = K / block_k;
    TORCH_CHECK(s_nk.dim() == w_nk.dim() && s_kn.dim() == w_nk.dim() &&
                    s_nk.size(-2) == N && s_nk.size(-1) == k_blocks &&
                    s_kn.size(-2) == k_blocks && s_kn.size(-1) == N &&
                    s_nk.numel() == batch * N * k_blocks &&
                    s_kn.numel() == batch * k_blocks * N,
                "gaudi::repack_mxfp4_nk_to_kn_out: scale shape mismatch");
  }
  if (batch == 0) return {w_kn, s_kn};

  ScopedContext ctx(dev);
  const grt_addr_t wnka = resolve_tensor_addr(dev, w_nk);
  const grt_addr_t wkna = resolve_tensor_addr(dev, w_kn);
  grt_addr_t snka{}, skna{};
  std::vector<TensorSpan> reads = {{wnka, tensor_nbytes(w_nk)}};
  std::vector<TensorSpan> writes = {{wkna, tensor_nbytes(w_kn)}};
  if (has_scales) {
    snka = resolve_tensor_addr(dev, s_nk);
    skna = resolve_tensor_addr(dev, s_kn);
    reads.push_back({snka, tensor_nbytes(s_nk)});
    writes.push_back({skna, tensor_nbytes(s_kn)});
  }
  {
    PreparedOpScope prep_op(ctx, reads, writes);
    check_grt(grt_op_repack_mxfp4_nk_to_kn(
                  ctx, wnka, wkna,
                  static_cast<uint32_t>(batch), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                  has_scales ? snka : kNullGrtAddr,
                  has_scales ? skna : kNullGrtAddr,
                  static_cast<uint32_t>(block_k)),
              "grt_op_repack_mxfp4_nk_to_kn");
    prep_op.commit();
  }
  return {w_kn, s_kn};
}

std::tuple<at::Tensor, at::Tensor> pack_ue8m0_linear_out_impl(
    const at::Tensor& weight,
    const at::Tensor& scale,
    at::Tensor& out_weight,
    at::Tensor& out_scale,
    int64_t block_n,
    int64_t block_k) {
  const int dev = require_gaudi_device(weight, "pack_ue8m0_linear weight");
  require_gaudi_device(scale, "pack_ue8m0_linear scale", dev);
  require_gaudi_device(out_weight, "pack_ue8m0_linear out_weight", dev);
  require_gaudi_device(out_scale, "pack_ue8m0_linear out_scale", dev);
  TORCH_CHECK(weight.dim() == 2 && out_weight.dim() == 2 && scale.dim() == 2 && out_scale.dim() == 1,
              "gaudi::pack_ue8m0_linear_out: expected 2D weight/scale/out_weight and 1D out_scale");
  TORCH_CHECK(weight.is_contiguous() && scale.is_contiguous() &&
                  out_weight.is_contiguous() && out_scale.is_contiguous(),
              "gaudi::pack_ue8m0_linear_out: all tensors must be contiguous");
  TORCH_CHECK(weight.element_size() == 1 && scale.element_size() == 1 &&
                  out_weight.element_size() == 1 && out_scale.scalar_type() == at::kFloat,
              "gaudi::pack_ue8m0_linear_out: expected 1-byte FP8/UE8M0 tensors and FP32 out_scale");
  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  TORCH_CHECK(block_n > 0 && block_k > 0,
              "gaudi::pack_ue8m0_linear_out: block_n and block_k must be > 0");
  const int64_t nb = (N + block_n - 1) / block_n;
  const int64_t kb = (K + block_k - 1) / block_k;
  TORCH_CHECK(out_weight.size(0) == N && out_weight.size(1) == K &&
                  scale.size(0) == nb && scale.size(1) == kb &&
                  out_scale.size(0) == N,
              "gaudi::pack_ue8m0_linear_out: tensor shape mismatch");
  if (N == 0 || K == 0) return {out_weight, out_scale};

  ScopedContext ctx(dev);
  const grt_addr_t wa = resolve_tensor_addr(dev, weight);
  const grt_addr_t sa = resolve_tensor_addr(dev, scale);
  const grt_addr_t owa = resolve_tensor_addr(dev, out_weight);
  const grt_addr_t osa = resolve_tensor_addr(dev, out_scale);
  {
    PreparedOpScope prep_op(
        ctx,
        {{wa, tensor_nbytes(weight)}, {sa, tensor_nbytes(scale)}},
        {{owa, tensor_nbytes(out_weight)}, {osa, tensor_nbytes(out_scale)}});
    check_grt(grt_op_pack_ue8m0_linear_fp8(
                  ctx, wa, sa, owa, osa,
                  static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                  static_cast<uint32_t>(block_n), static_cast<uint32_t>(block_k)),
              "grt_op_pack_ue8m0_linear_fp8");
    prep_op.commit();
  }
  return {out_weight, out_scale};
}

void release_external_cpu_tensor(void* p) {
  delete static_cast<at::Tensor*>(p);
}

uint32_t parse_table_quant_mode(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "bf16" || k == "bfloat16") return GRT_TABLE_QUANT_BF16;
  if (k == "fp8_e4m3_ue8m0" || k == "fp8_ue8m0" || k == "fp8") {
    return GRT_TABLE_QUANT_FP8_E4M3_UE8M0;
  }
  if (k == "fp8_e4m3fn_ue8m0" || k == "fp8fn_ue8m0" || k == "fp8fn") {
    return GRT_TABLE_QUANT_FP8_E4M3FN_UE8M0;
  }
  if (k == "mxfp4_ue8m0" || k == "mxfp4") {
    return GRT_TABLE_QUANT_MXFP4_UE8M0;
  }
  TORCH_CHECK(false, "gaudi::quantized_embedding_gather_out: invalid quant_mode '", s, "'");
}

at::Tensor& quantized_embedding_gather_out_impl(
    const std::optional<at::Tensor>& weight_opt,
    const std::optional<at::Tensor>& scale_opt,
    const at::Tensor& indices,
    at::Tensor& out,
    int64_t num_rows,
    int64_t dim,
    int64_t row_lo,
    const std::string& quant_mode_str,
    int64_t block_size,
    std::optional<int64_t> weight_dev_addr_opt,
    std::optional<int64_t> scale_dev_addr_opt) {
  const int dev = require_gaudi_device(indices, "quantized_embedding_gather_out indices");
  require_gaudi_device(out, "quantized_embedding_gather_out out", dev);
  TORCH_CHECK(indices.is_contiguous() &&
                  (indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong),
              "gaudi::quantized_embedding_gather_out: indices must be contiguous INT32 or INT64");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16,
              "gaudi::quantized_embedding_gather_out: out must be contiguous BF16");
  TORCH_CHECK(num_rows > 0 && row_lo >= 0 && dim > 0 &&
                  dim <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::quantized_embedding_gather_out: invalid num_rows/row_lo/dim");
  TORCH_CHECK(block_size > 0 &&
                  block_size <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
              "gaudi::quantized_embedding_gather_out: invalid block_size");

  const int64_t num_idx64 = indices.numel();
  if (num_idx64 == 0) {
    TORCH_CHECK(out.numel() == 0, "gaudi::quantized_embedding_gather_out: out must be empty");
    return out;
  }
  TORCH_CHECK(num_idx64 <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::quantized_embedding_gather_out: num_indices exceeds INT32_MAX");
  TORCH_CHECK(out.dim() >= 1 && out.size(-1) == dim && out.numel() == num_idx64 * dim,
              "gaudi::quantized_embedding_gather_out: out shape mismatch");

  const uint32_t mode = parse_table_quant_mode(quant_mode_str);
  const bool need_scale = (mode != GRT_TABLE_QUANT_BF16);

  uint64_t row_bytes_w = 0ull;
  uint64_t row_bytes_s = 0ull;
  if (mode == GRT_TABLE_QUANT_BF16) {
    row_bytes_w = static_cast<uint64_t>(dim) * 2ull;
  } else if (mode == GRT_TABLE_QUANT_FP8_E4M3_UE8M0 ||
             mode == GRT_TABLE_QUANT_FP8_E4M3FN_UE8M0) {
    TORCH_CHECK(block_size == 32 && (dim % 32) == 0,
                "gaudi::quantized_embedding_gather_out: FP8_E4M3*_UE8M0 requires block_size=32 and dim%32==0");
    row_bytes_w = static_cast<uint64_t>(dim);
    row_bytes_s = static_cast<uint64_t>(dim / 32);
  } else {
    TORCH_CHECK(block_size == 32 && (dim % 32) == 0,
                "gaudi::quantized_embedding_gather_out: MXFP4_UE8M0 requires block_size=32 and dim%32==0");
    row_bytes_w = static_cast<uint64_t>(dim / 2);
    row_bytes_s = static_cast<uint64_t>(dim / 32);
  }
  const uint64_t nr_u64 = static_cast<uint64_t>(num_rows);
  TORCH_CHECK(nr_u64 <= std::numeric_limits<size_t>::max() / row_bytes_w,
              "gaudi::quantized_embedding_gather_out: weight byte span overflow");
  const size_t weight_bytes = static_cast<size_t>(nr_u64 * row_bytes_w);
  const size_t scale_bytes = need_scale ? static_cast<size_t>(nr_u64 * row_bytes_s) : 0u;

  std::vector<at::Tensor> cpu_pins;
  auto resolve_table_operand = [&](const std::optional<at::Tensor>& t_opt,
                                   std::optional<int64_t> raw_addr_opt,
                                   size_t req_bytes,
                                   const char* name) -> grt_addr_t {
    const bool has_t = t_opt.has_value() && t_opt->defined();
    const bool has_raw = raw_addr_opt.has_value();
    TORCH_CHECK(has_t != has_raw,
                "gaudi::quantized_embedding_gather_out: provide exactly one of ",
                name, " tensor or ", name, "_dev_addr");
    if (has_raw) {
      const uint64_t va = static_cast<uint64_t>(*raw_addr_opt);
      TORCH_CHECK(va != 0ull, "gaudi::quantized_embedding_gather_out: ", name, "_dev_addr is 0");
      return grt_addr_t{va, 0ull, 0u, 0ll};
    }
    const at::Tensor& t = *t_opt;
    TORCH_CHECK(t.is_contiguous(),
                "gaudi::quantized_embedding_gather_out: ", name, " tensor must be contiguous");
    TORCH_CHECK(tensor_nbytes(t) >= req_bytes,
                "gaudi::quantized_embedding_gather_out: ", name, " tensor nbytes (",
                tensor_nbytes(t), ") < required (", req_bytes, ")");
    if (t.device().type() == kGaudiDeviceType) {
      require_gaudi_device(t, name, dev);
      return resolve_tensor_addr(dev, t);
    }
    if (t.device().type() == at::kCPU) {
      uint64_t dev_va = 0ull;
      TORCH_CHECK(lookup_pinned_host_dev_addr(dev, t.data_ptr(), req_bytes, &dev_va),
                  "gaudi::quantized_embedding_gather_out: CPU ", name,
                  " tensor must be pinned (pin_memory=True) or registered via torch.gaudi.host_register()");
      cpu_pins.push_back(t);
      return grt_addr_t{dev_va, 0ull, 0u, 0ll};
    }
    TORCH_CHECK(false,
                "gaudi::quantized_embedding_gather_out: ", name,
                " must reside on 'gaudi' or pinned/registered 'cpu' device, got ", t.device());
  };

  const grt_addr_t wa = resolve_table_operand(weight_opt, weight_dev_addr_opt, weight_bytes, "weight");
  grt_addr_t sa{};
  if (need_scale) {
    sa = resolve_table_operand(scale_opt, scale_dev_addr_opt, scale_bytes, "scale");
  }

  ScopedContext ctx(dev);
  const grt_addr_t ia = resolve_tensor_addr(dev, indices);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  grt_quantized_gather_cfg_t cfg{};
  cfg.num_rows = nr_u64;
  cfg.row_lo = static_cast<uint64_t>(row_lo);
  cfg.num_indices = static_cast<uint32_t>(num_idx64);
  cfg.dim = static_cast<uint32_t>(dim);
  cfg.block_size = static_cast<uint32_t>(block_size);
  cfg.mode = mode;
  cfg.indices_are_i64 = (indices.scalar_type() == at::kLong);

  std::vector<TensorSpan> reads;
  reads.reserve(3u);
  reads.push_back({wa, weight_bytes});
  if (need_scale) reads.push_back({sa, scale_bytes});
  reads.push_back({ia, tensor_nbytes(indices)});
  {
    PreparedOpScope prep_op(ctx, reads, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_quantized_embedding_gather(
                  ctx, wa, need_scale ? sa : kNullGrtAddr, ia, oa, &cfg),
              "grt_op_quantized_embedding_gather");
    prep_op.commit();
  }

  // Pin any CPU host-PMMU tensors across this Eager submission or active GraphExec capture.
  const uint64_t cap_id = grt_context_capture_id(ctx);
  for (const at::Tensor& cpu_t : cpu_pins) {
    auto* pin = new at::Tensor(cpu_t);
    const int32_t rc =
        grt_context_pin_external(ctx, cap_id, pin, &release_external_cpu_tensor);
    if (rc != GRT_OK) {
      delete pin;
      check_grt(rc, "grt_context_pin_external");
    }
  }
  return out;
}

at::Tensor& slice_copy_dynamic_impl(at::Tensor& dst,
                                    const at::Tensor& src,
                                    const at::Tensor& offset,
                                    const at::Tensor& size,
                                    bool offset_src) {
  const int dev = require_gaudi_device(dst, "gaudi::slice_copy_dynamic dst");
  require_gaudi_device(src, "gaudi::slice_copy_dynamic src", dev);
  require_gaudi_device(offset, "gaudi::slice_copy_dynamic offset", dev);
  require_gaudi_device(size, "gaudi::slice_copy_dynamic size", dev);
  TORCH_CHECK(src.dim() >= 1 && dst.dim() == src.dim(),
              "gaudi::slice_copy_dynamic: src and dst must have matching rank >= 1");
  TORCH_CHECK(src.scalar_type() == dst.scalar_type(),
              "gaudi::slice_copy_dynamic: src and dst dtype mismatch");
  TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(),
              "gaudi::slice_copy_dynamic: src and dst must be contiguous");
  TORCH_CHECK(offset.numel() == 1 &&
                  (offset.scalar_type() == at::kInt || offset.scalar_type() == at::kLong),
              "gaudi::slice_copy_dynamic: offset must be a 1-element int32/int64 device tensor");
  TORCH_CHECK(size.numel() == 1 &&
                  (size.scalar_type() == at::kInt || size.scalar_type() == at::kLong),
              "gaudi::slice_copy_dynamic: size must be a 1-element int32/int64 device tensor");
  int64_t row_elems = 1;
  for (int64_t d = 1; d < src.dim(); ++d) {
    TORCH_CHECK(src.size(d) == dst.size(d),
                "gaudi::slice_copy_dynamic: trailing shape mismatch at dim ", d);
    row_elems *= src.size(d);
  }
  const int64_t src_rows = src.size(0);
  const int64_t dst_rows = dst.size(0);
  const int64_t row_bytes = row_elems * static_cast<int64_t>(src.element_size());
  if (src_rows == 0 || dst_rows == 0 || row_bytes == 0) return dst;

  TORCH_CHECK(src_rows <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                  dst_rows <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                  row_bytes <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::slice_copy_dynamic: tensor dimensions exceed INT32_MAX");

  at::Tensor off_c = offset.is_contiguous() ? offset : offset.contiguous();
  at::Tensor sz_c = size.is_contiguous() ? size : size.contiguous();

  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src);
  const grt_addr_t da = resolve_tensor_addr(dev, dst);
  const grt_addr_t oa = resolve_tensor_addr(dev, off_c);
  const grt_addr_t za = resolve_tensor_addr(dev, sz_c);
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(src)}, {oa, tensor_nbytes(off_c)}, {za, tensor_nbytes(sz_c)}}, {{da, tensor_nbytes(dst)}});
    check_grt(grt_op_slice_copy_dynamic(
                  ctx, sa, da, oa, za,
                  static_cast<uint32_t>(src_rows), static_cast<uint32_t>(dst_rows),
                  static_cast<uint32_t>(row_bytes), offset_src ? 1u : 0u,
                  (off_c.scalar_type() == at::kLong) ? 1u : 0u,
                  (sz_c.scalar_type() == at::kLong) ? 1u : 0u),
              "grt_op_slice_copy_dynamic");
    prep_op.commit();
  }
  return dst;
}

at::Tensor& scan_last_dim_out_impl(const at::Tensor& input,
                                   int64_t op,
                                   bool exclusive,
                                   at::Tensor& out) {
  const int dev = require_gaudi_device(input, "gaudi::scan_last_dim_out input");
  require_gaudi_device(out, "gaudi::scan_last_dim_out out", dev);
  TORCH_CHECK(op >= 0 && op <= 2,
              "gaudi::scan_last_dim_out: op must be 0 (Sum), 1 (Prod), or 2 (Max)");
  TORCH_CHECK(input.dim() >= 1 && out.sizes() == input.sizes() &&
                  out.scalar_type() == input.scalar_type(),
              "gaudi::scan_last_dim_out: shape/dtype mismatch");
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous(),
              "gaudi::scan_last_dim_out: contiguous tensors required");
  if (input.numel() == 0) return out;

  const at::ScalarType st = input.scalar_type();
  const bool is_i64 = (st == at::kLong);
  uint32_t dt = GRT_DTYPE_FP32;
  if (is_i64) dt = GRT_DTYPE_INT32;
  else if (st == at::kBool || st == at::kByte) dt = GRT_DTYPE_UINT8;
  else if (st == at::kInt) dt = GRT_DTYPE_INT32;
  else if (st == at::kBFloat16) dt = GRT_DTYPE_BF16;
  else if (st == at::kFloat) dt = GRT_DTYPE_FP32;
  else TORCH_CHECK(false, "gaudi::scan_last_dim_out: unsupported dtype ", st);

  const int64_t cols = input.size(-1);
  const int64_t rows = input.numel() / cols;
  TORCH_CHECK(rows <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                  cols <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::scan_last_dim_out: dimensions exceed INT32_MAX");

  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, input);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  size_t sram_bytes = 0u;
  {
    PreparedOpScope prep_op(ctx, {{sa, tensor_nbytes(input)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_scan_last_dim(
                  ctx, sa, oa,
                  static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                  dt, is_i64 ? 1u : 0u, static_cast<uint32_t>(op),
                  exclusive ? 1u : 0u, &sram_bytes),
              "grt_op_scan_last_dim");
    prep_op.commit(sram_bytes);
  }
  return out;
}

at::Tensor& reduce_axis_out_impl(const at::Tensor& input,
                                 int64_t dim,
                                 int64_t op,
                                 at::Tensor& out) {
  const int dev = require_gaudi_device(input, "gaudi::reduce_axis_out input");
  require_gaudi_device(out, "gaudi::reduce_axis_out out", dev);
  TORCH_CHECK(op >= 0 && op <= 4,
              "gaudi::reduce_axis_out: op must be 0(Sum), 1(Min), 2(Max), 3(Prod), or 4(Mean)");
  launch_reduce_axis_tensor(
      dev, input, out, dim, static_cast<uint32_t>(op));
  return out;
}

at::Tensor& gather_strided_2d_out_impl(const at::Tensor& table,
                                       const at::Tensor& row_ids,
                                       const at::Tensor& col_ids,
                                       at::Tensor& out,
                                       const std::optional<at::Tensor>& row_lens_opt,
                                       int64_t col_stride,
                                       int64_t val_shift) {
  const int dev = require_gaudi_device(table, "gaudi::gather_strided_2d_out table");
  require_gaudi_device(row_ids, "gaudi::gather_strided_2d_out row_ids", dev);
  require_gaudi_device(col_ids, "gaudi::gather_strided_2d_out col_ids", dev);
  require_gaudi_device(out, "gaudi::gather_strided_2d_out out", dev);
  TORCH_CHECK(table.dim() == 2 && table.scalar_type() == at::kInt && table.is_contiguous(),
              "gaudi::gather_strided_2d_out: table must be contiguous 2D int32");
  TORCH_CHECK(row_ids.dim() == 1 && row_ids.scalar_type() == at::kInt && row_ids.is_contiguous(),
              "gaudi::gather_strided_2d_out: row_ids must be contiguous 1D int32");
  TORCH_CHECK(col_ids.dim() == 2 && col_ids.scalar_type() == at::kInt && col_ids.is_contiguous(),
              "gaudi::gather_strided_2d_out: col_ids must be contiguous 2D int32");
  TORCH_CHECK(out.dim() == 2 && out.scalar_type() == at::kInt && out.is_contiguous(),
              "gaudi::gather_strided_2d_out: out must be contiguous 2D int32");
  const int64_t batch = row_ids.size(0);
  const int64_t out_cols = col_ids.size(1);
  TORCH_CHECK(col_ids.size(0) == batch && out.size(0) == batch && out.size(1) == out_cols,
              "gaudi::gather_strided_2d_out: shape mismatch across row_ids/col_ids/out");
  TORCH_CHECK(col_stride >= 1 && col_stride <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::gather_strided_2d_out: col_stride must be in [1, INT32_MAX]");
  TORCH_CHECK(val_shift >= 0 && val_shift < 31,
              "gaudi::gather_strided_2d_out: val_shift must be in [0, 30]");
  if (batch == 0 || out_cols == 0) return out;

  const bool has_lens = row_lens_opt.has_value() && row_lens_opt->defined();
  if (has_lens) {
    const at::Tensor& rl = *row_lens_opt;
    require_gaudi_device(rl, "gaudi::gather_strided_2d_out row_lens", dev);
    TORCH_CHECK(rl.dim() == 1 && rl.size(0) == batch && rl.scalar_type() == at::kInt && rl.is_contiguous(),
                "gaudi::gather_strided_2d_out: row_lens must be contiguous 1D int32 [batch]");
  }

  ScopedContext ctx(dev);
  const grt_addr_t ta = resolve_tensor_addr(dev, table);
  const grt_addr_t ra = resolve_tensor_addr(dev, row_ids);
  const grt_addr_t ca = resolve_tensor_addr(dev, col_ids);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  grt_addr_t la{};
  if (has_lens) la = resolve_tensor_addr(dev, *row_lens_opt);

  std::vector<TensorSpan> reads = {
      {ta, tensor_nbytes(table)},
      {ra, tensor_nbytes(row_ids)},
      {ca, tensor_nbytes(col_ids)},
  };
  if (has_lens) reads.push_back({la, tensor_nbytes(*row_lens_opt)});
  {
    PreparedOpScope prep_op(ctx, reads, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_gather_strided_2d(
                  ctx, ta, ra, ca, has_lens ? la : kNullGrtAddr, oa,
                  static_cast<uint32_t>(batch), static_cast<uint32_t>(out_cols),
                  static_cast<uint32_t>(table.size(0)), static_cast<uint32_t>(table.size(1)),
                  static_cast<uint32_t>(col_stride), static_cast<uint32_t>(val_shift)),
              "grt_op_gather_strided_2d");
    prep_op.commit();
  }
  return out;
}

std::tuple<at::Tensor, at::Tensor> paged_block_expand_2d_out_impl(
    const at::Tensor& table,
    const std::optional<at::Tensor>& row_ids_opt,
    const at::Tensor& blocks,
    const at::Tensor& row_lens,
    at::Tensor& out_slots,
    at::Tensor& out_cols,
    const std::optional<at::Tensor>& out_cand_lens_opt,
    int64_t max_cols,
    int64_t block_size,
    int64_t col_stride,
    int64_t val_shift,
    int64_t page_size,
    int64_t invalid_col_val) {
  const int dev = require_gaudi_device(table, "gaudi::paged_block_expand_2d_out table");
  require_gaudi_device(blocks, "gaudi::paged_block_expand_2d_out blocks", dev);
  require_gaudi_device(row_lens, "gaudi::paged_block_expand_2d_out row_lens", dev);
  require_gaudi_device(out_slots, "gaudi::paged_block_expand_2d_out out_slots", dev);
  require_gaudi_device(out_cols, "gaudi::paged_block_expand_2d_out out_cols", dev);
  TORCH_CHECK((table.dim() == 1 || table.dim() == 2) &&
                  table.scalar_type() == at::kInt && table.is_contiguous(),
              "gaudi::paged_block_expand_2d_out: table must be contiguous 1D or 2D int32");
  TORCH_CHECK(blocks.dim() == 2 && blocks.scalar_type() == at::kInt && blocks.is_contiguous(),
              "gaudi::paged_block_expand_2d_out: blocks must be contiguous 2D int32");
  TORCH_CHECK(row_lens.dim() == 1 && row_lens.scalar_type() == at::kInt && row_lens.is_contiguous(),
              "gaudi::paged_block_expand_2d_out: row_lens must be contiguous 1D int32");
  TORCH_CHECK(out_slots.dim() == 2 && out_slots.scalar_type() == at::kInt && out_slots.is_contiguous(),
              "gaudi::paged_block_expand_2d_out: out_slots must be contiguous 2D int32");
  TORCH_CHECK(out_cols.dim() == 2 && out_cols.scalar_type() == at::kInt && out_cols.is_contiguous(),
              "gaudi::paged_block_expand_2d_out: out_cols must be contiguous 2D int32");

  const int64_t batch = blocks.size(0);
  const int64_t k_blocks = blocks.size(1);
  TORCH_CHECK(block_size >= 1 && block_size <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::paged_block_expand_2d_out: block_size must be >= 1");
  TORCH_CHECK(col_stride >= 1 && col_stride <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::paged_block_expand_2d_out: col_stride must be >= 1");
  TORCH_CHECK(val_shift >= 0 && val_shift < 31,
              "gaudi::paged_block_expand_2d_out: val_shift must be in [0, 30]");
  TORCH_CHECK(page_size >= 0 && page_size <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::paged_block_expand_2d_out: page_size out of range");
  TORCH_CHECK(max_cols >= 0 && max_cols <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::paged_block_expand_2d_out: max_cols out of range");
  TORCH_CHECK(invalid_col_val >= static_cast<int64_t>(std::numeric_limits<int32_t>::min()) &&
                  invalid_col_val <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::paged_block_expand_2d_out: invalid_col_val out of int32 range");
  const int64_t out_width = k_blocks * block_size;
  TORCH_CHECK(row_lens.size(0) == batch &&
                  out_slots.size(0) == batch && out_slots.size(1) == out_width &&
                  out_cols.size(0) == batch && out_cols.size(1) == out_width,
              "gaudi::paged_block_expand_2d_out: shape mismatch");
  if (batch == 0 || k_blocks == 0) return {out_slots, out_cols};

  const int64_t num_table_rows = (table.dim() == 2) ? table.size(0) : 1;
  const int64_t table_cols = (table.dim() == 2) ? table.size(1) : table.size(0);
  const bool has_row_ids = row_ids_opt.has_value() && row_ids_opt->defined();
  if (has_row_ids) {
    const at::Tensor& rid = *row_ids_opt;
    require_gaudi_device(rid, "gaudi::paged_block_expand_2d_out row_ids", dev);
    TORCH_CHECK(rid.dim() == 1 && rid.size(0) == batch &&
                    rid.scalar_type() == at::kInt && rid.is_contiguous(),
                "gaudi::paged_block_expand_2d_out: row_ids must be contiguous 1D int32 [batch]");
  }
  const bool has_cand_lens = out_cand_lens_opt.has_value() && out_cand_lens_opt->defined();
  if (has_cand_lens) {
    const at::Tensor& cl = *out_cand_lens_opt;
    require_gaudi_device(cl, "gaudi::paged_block_expand_2d_out out_cand_lens", dev);
    TORCH_CHECK(cl.dim() == 1 && cl.size(0) == batch &&
                    cl.scalar_type() == at::kInt && cl.is_contiguous(),
                "gaudi::paged_block_expand_2d_out: out_cand_lens must be contiguous 1D int32 [batch]");
  }

  ScopedContext ctx(dev);
  const grt_addr_t ta = resolve_tensor_addr(dev, table);
  const grt_addr_t ba = resolve_tensor_addr(dev, blocks);
  const grt_addr_t rla = resolve_tensor_addr(dev, row_lens);
  const grt_addr_t osa = resolve_tensor_addr(dev, out_slots);
  const grt_addr_t oca = resolve_tensor_addr(dev, out_cols);
  grt_addr_t rida = kNullGrtAddr;
  grt_addr_t ocla = kNullGrtAddr;
  std::vector<TensorSpan> reads = {
      {ta, tensor_nbytes(table)},
      {ba, tensor_nbytes(blocks)},
      {rla, tensor_nbytes(row_lens)},
  };
  if (has_row_ids) {
    rida = resolve_tensor_addr(dev, *row_ids_opt);
    reads.push_back({rida, tensor_nbytes(*row_ids_opt)});
  }
  std::vector<TensorSpan> writes = {
      {osa, tensor_nbytes(out_slots)},
      {oca, tensor_nbytes(out_cols)},
  };
  if (has_cand_lens) {
    ocla = resolve_tensor_addr(dev, *out_cand_lens_opt);
    writes.push_back({ocla, tensor_nbytes(*out_cand_lens_opt)});
  }
  const int64_t eff_max_cols = (max_cols > 0) ? max_cols : (table_cols / col_stride);
  {
    PreparedOpScope prep_op(ctx, reads, writes);
    check_grt(grt_op_paged_block_expand_2d(
                  ctx, ta, rida, ba, rla, osa, oca, ocla,
                  static_cast<uint32_t>(batch), static_cast<uint32_t>(k_blocks),
                  static_cast<uint32_t>(block_size), static_cast<uint32_t>(eff_max_cols),
                  static_cast<uint32_t>(num_table_rows), static_cast<uint32_t>(table_cols),
                  static_cast<uint32_t>(col_stride), static_cast<uint32_t>(val_shift),
                  static_cast<uint32_t>(page_size), static_cast<int32_t>(invalid_col_val)),
              "grt_op_paged_block_expand_2d");
    prep_op.commit();
  }
  return {out_slots, out_cols};
}

at::Tensor& gather_sort_pairs_i32_out_impl(
    const at::Tensor& keys,
    const at::Tensor& vals,
    const std::optional<at::Tensor>& picks_opt,
    at::Tensor& out_vals,
    const std::optional<at::Tensor>& out_keys_opt,
    int64_t invalid_key) {
  const int dev = require_gaudi_device(keys, "gaudi::gather_sort_pairs_i32_out keys");
  require_gaudi_device(vals, "gaudi::gather_sort_pairs_i32_out vals", dev);
  require_gaudi_device(out_vals, "gaudi::gather_sort_pairs_i32_out out_vals", dev);
  TORCH_CHECK(keys.dim() == 2 && keys.scalar_type() == at::kInt && keys.is_contiguous(),
              "gaudi::gather_sort_pairs_i32_out: keys must be contiguous 2D int32");
  TORCH_CHECK(vals.dim() == 2 && vals.scalar_type() == at::kInt && vals.is_contiguous(),
              "gaudi::gather_sort_pairs_i32_out: vals must be contiguous 2D int32");
  TORCH_CHECK(out_vals.dim() == 2 && out_vals.scalar_type() == at::kInt && out_vals.is_contiguous(),
              "gaudi::gather_sort_pairs_i32_out: out_vals must be contiguous 2D int32");
  const int64_t batch = keys.size(0);
  const int64_t in_width = keys.size(1);
  const int64_t k = out_vals.size(1);
  TORCH_CHECK(vals.size(0) == batch && vals.size(1) == in_width && out_vals.size(0) == batch,
              "gaudi::gather_sort_pairs_i32_out: shape mismatch across keys/vals/out_vals");
  TORCH_CHECK(invalid_key >= static_cast<int64_t>(std::numeric_limits<int32_t>::min()) &&
                  invalid_key <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::gather_sort_pairs_i32_out: invalid_key out of int32 range");
  if (batch == 0 || k == 0) return out_vals;
  TORCH_CHECK(k >= 1 && k <= 2048, "gaudi::gather_sort_pairs_i32_out: k must be in [1, 2048]");
  TORCH_CHECK(in_width > 0, "gaudi::gather_sort_pairs_i32_out: in_width must be > 0");

  const bool has_picks = picks_opt.has_value() && picks_opt->defined();
  if (has_picks) {
    const at::Tensor& p = *picks_opt;
    require_gaudi_device(p, "gaudi::gather_sort_pairs_i32_out picks", dev);
    TORCH_CHECK(p.dim() == 2 && p.size(0) == batch && p.size(1) == k &&
                    p.scalar_type() == at::kInt && p.is_contiguous(),
                "gaudi::gather_sort_pairs_i32_out: picks must be contiguous 2D int32 [batch, k]");
  }
  const bool emit_keys = out_keys_opt.has_value() && out_keys_opt->defined();
  if (emit_keys) {
    const at::Tensor& ok = *out_keys_opt;
    require_gaudi_device(ok, "gaudi::gather_sort_pairs_i32_out out_keys", dev);
    TORCH_CHECK(ok.dim() == 2 && ok.size(0) == batch && ok.size(1) == k &&
                    ok.scalar_type() == at::kInt && ok.is_contiguous(),
                "gaudi::gather_sort_pairs_i32_out: out_keys must be contiguous 2D int32 [batch, k]");
  }

  ScopedContext ctx(dev);
  const grt_addr_t ka = resolve_tensor_addr(dev, keys);
  const grt_addr_t va = resolve_tensor_addr(dev, vals);
  const grt_addr_t ova = resolve_tensor_addr(dev, out_vals);
  grt_addr_t pa = kNullGrtAddr;
  grt_addr_t oka = kNullGrtAddr;
  std::vector<TensorSpan> reads = {
      {ka, tensor_nbytes(keys)},
      {va, tensor_nbytes(vals)},
  };
  if (has_picks) {
    pa = resolve_tensor_addr(dev, *picks_opt);
    reads.push_back({pa, tensor_nbytes(*picks_opt)});
  }
  std::vector<TensorSpan> writes = {{ova, tensor_nbytes(out_vals)}};
  if (emit_keys) {
    oka = resolve_tensor_addr(dev, *out_keys_opt);
    writes.push_back({oka, tensor_nbytes(*out_keys_opt)});
  }
  size_t sram_bytes = 0u;
  {
    PreparedOpScope prep_op(ctx, reads, writes);
    check_grt(grt_op_gather_sort_pairs_i32(
                  ctx, ka, va, pa, ova, oka,
                  static_cast<uint32_t>(batch), static_cast<uint32_t>(in_width),
                  static_cast<uint32_t>(k), static_cast<int32_t>(invalid_key),
                  &sram_bytes),
              "grt_op_gather_sort_pairs_i32");
    prep_op.commit(sram_bytes);
  }
  return out_vals;
}

std::tuple<at::Tensor, at::Tensor> row_topk_dynamic_out_impl(
    const at::Tensor& input,
    const at::Tensor& row_lens,
    at::Tensor& out_values,
    at::Tensor& out_indices,
    bool sorted) {
  const int dev = require_gaudi_device(input, "gaudi::row_topk_dynamic_out input");
  require_gaudi_device(row_lens, "gaudi::row_topk_dynamic_out row_lens", dev);
  require_gaudi_device(out_values, "gaudi::row_topk_dynamic_out out_values", dev);
  require_gaudi_device(out_indices, "gaudi::row_topk_dynamic_out out_indices", dev);

  TORCH_CHECK(input.dim() == 2 && input.is_contiguous() &&
                  (input.scalar_type() == at::kFloat || input.scalar_type() == at::kBFloat16),
              "gaudi::row_topk_dynamic_out: input must be contiguous 2D FP32/BF16 [rows, max_cols]");
  const int64_t rows = input.size(0);
  const int64_t max_cols = input.size(1);
  TORCH_CHECK(row_lens.dim() == 1 && row_lens.size(0) == rows &&
                  row_lens.scalar_type() == at::kInt && row_lens.is_contiguous(),
              "gaudi::row_topk_dynamic_out: row_lens must be contiguous 1D int32 [rows]");
  TORCH_CHECK(out_values.dim() == 2 && out_values.size(0) == rows &&
                  out_values.scalar_type() == input.scalar_type() && out_values.is_contiguous(),
              "gaudi::row_topk_dynamic_out: out_values must match input dtype [rows, k]");
  const int64_t k = out_values.size(1);
  TORCH_CHECK(out_indices.dim() == 2 && out_indices.size(0) == rows && out_indices.size(1) == k &&
                  out_indices.scalar_type() == at::kInt && out_indices.is_contiguous(),
              "gaudi::row_topk_dynamic_out: out_indices must be contiguous int32 [rows, k]");
  if (rows == 0 || k == 0) return {out_values, out_indices};
  TORCH_CHECK(max_cols > 0 && max_cols <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::row_topk_dynamic_out: max_cols out of range");
  TORCH_CHECK(k >= 1 && k <= 2048,
              "gaudi::row_topk_dynamic_out: k must be in [1, 2048]");

  ScopedContext ctx(dev);
  const grt_addr_t ina = resolve_tensor_addr(dev, input);
  const grt_addr_t rla = resolve_tensor_addr(dev, row_lens);
  const grt_addr_t ova = resolve_tensor_addr(dev, out_values);
  const grt_addr_t oia = resolve_tensor_addr(dev, out_indices);
  const uint32_t dt =
      (input.scalar_type() == at::kBFloat16) ? GRT_DTYPE_BF16 : GRT_DTYPE_FP32;
  size_t sram_bytes = 0u;
  {
    PreparedOpScope prep_op(ctx, {{ina, tensor_nbytes(input)}, {rla, tensor_nbytes(row_lens)}}, {{ova, tensor_nbytes(out_values)}, {oia, tensor_nbytes(out_indices)}});
    check_grt(grt_op_row_topk_dynamic(
                  ctx, ina, rla, ova, oia,
                  static_cast<uint32_t>(rows), static_cast<uint32_t>(max_cols),
                  static_cast<uint32_t>(k), dt, sorted ? 1u : 0u, &sram_bytes),
              "grt_op_row_topk_dynamic");
    prep_op.commit(sram_bytes);
  }
  return {out_values, out_indices};
}

std::tuple<std::optional<at::Tensor>, at::Tensor> paged_weighted_score_topk_out_impl(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k_pool,
    const at::Tensor& slot_table,
    const std::optional<at::Tensor>& out_topk_vals_opt,
    at::Tensor& out_topk_idx,
    const std::optional<at::Tensor>& req_rows_opt,
    const std::optional<at::Tensor>& row_lens_opt,
    const std::optional<at::Tensor>& out_block_max_opt,
    int64_t max_cols,
    int64_t slot_stride,
    int64_t slot_shift,
    int64_t block_size,
    const std::string& kv_format,
    const std::optional<at::Tensor>& k_scale_pool_opt) {
  const int dev = require_gaudi_device(q, "gaudi::paged_weighted_score_topk_out q");
  require_gaudi_device(weights, "gaudi::paged_weighted_score_topk_out weights", dev);
  require_gaudi_device(slot_table, "gaudi::paged_weighted_score_topk_out slot_table", dev);
  require_gaudi_device(out_topk_idx, "gaudi::paged_weighted_score_topk_out out_topk_idx", dev);
  const auto fmt = parse_kv_format(kv_format, "gaudi::paged_weighted_score_topk_out");

  const bool emit_vals = out_topk_vals_opt.has_value() && out_topk_vals_opt->defined();
  TORCH_CHECK(q.dim() == 3 && q.scalar_type() == at::kBFloat16 && q.is_contiguous(),
              "gaudi::paged_weighted_score_topk_out: q must be contiguous 3D BF16 [B, H, D]");
  const int64_t batch = q.size(0);
  const int64_t num_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == batch && weights.size(1) == num_heads &&
                  weights.is_contiguous() &&
                  (weights.scalar_type() == at::kBFloat16 || weights.scalar_type() == at::kFloat),
              "gaudi::paged_weighted_score_topk_out: weights must be contiguous BF16/FP32 [B, H]");
  TORCH_CHECK(k_pool.dim() == 2,
              "gaudi::paged_weighted_score_topk_out: k_pool must be 2D [N, D_stored]");
  validate_kv_storage(k_pool, k_scale_pool_opt, fmt, static_cast<uint32_t>(head_dim), dev,
                      "gaudi::paged_weighted_score_topk_out", "k_pool");
  TORCH_CHECK(slot_table.dim() == 2 && slot_table.scalar_type() == at::kInt && slot_table.is_contiguous(),
              "gaudi::paged_weighted_score_topk_out: slot_table must be contiguous 2D int32");
  TORCH_CHECK(out_topk_idx.dim() == 2 && out_topk_idx.size(0) == batch &&
                  out_topk_idx.scalar_type() == at::kInt && out_topk_idx.is_contiguous(),
              "gaudi::paged_weighted_score_topk_out: out_topk_idx must be contiguous int32 [B, K]");
  const int64_t k = out_topk_idx.size(1);
  if (emit_vals) {
    const at::Tensor& ov = *out_topk_vals_opt;
    require_gaudi_device(ov, "gaudi::paged_weighted_score_topk_out out_topk_vals", dev);
    TORCH_CHECK(ov.dim() == 2 && ov.size(0) == batch && ov.size(1) == k &&
                    ov.scalar_type() == at::kFloat && ov.is_contiguous(),
                "gaudi::paged_weighted_score_topk_out: out_topk_vals must be contiguous FP32 [B, K]");
  }
  if (batch == 0 || k == 0) return {out_topk_vals_opt, out_topk_idx};

  const bool indirect = req_rows_opt.has_value() && req_rows_opt->defined();
  const bool has_lens = row_lens_opt.has_value() && row_lens_opt->defined();
  const bool emit_bmax = (block_size > 0);
  if (indirect) {
    const at::Tensor& rr = *req_rows_opt;
    require_gaudi_device(rr, "gaudi::paged_weighted_score_topk_out req_rows", dev);
    TORCH_CHECK(rr.dim() == 1 && rr.size(0) == batch && rr.scalar_type() == at::kInt && rr.is_contiguous(),
                "gaudi::paged_weighted_score_topk_out: req_rows must be contiguous int32 [B]");
    TORCH_CHECK(slot_stride >= 1 && slot_shift >= 0 && slot_shift < 31,
                "gaudi::paged_weighted_score_topk_out: invalid slot_stride/slot_shift");
    if (max_cols <= 0) max_cols = slot_table.size(1) / slot_stride;
  } else {
    TORCH_CHECK(slot_table.size(0) == batch,
                "gaudi::paged_weighted_score_topk_out: direct slot_table must have batch rows");
    if (max_cols <= 0) {
      max_cols = slot_table.size(1);
    } else {
      TORCH_CHECK(max_cols == slot_table.size(1),
                  "gaudi::paged_weighted_score_topk_out: direct mode requires max_cols == slot_table.size(1)");
    }
    slot_stride = 1;
    slot_shift = 0;
  }
  TORCH_CHECK(max_cols > 0 && max_cols <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::paged_weighted_score_topk_out: max_cols must be in [1, INT32_MAX]");

  if (has_lens) {
    const at::Tensor& rl = *row_lens_opt;
    require_gaudi_device(rl, "gaudi::paged_weighted_score_topk_out row_lens", dev);
    TORCH_CHECK(rl.dim() == 1 && rl.size(0) == batch && rl.scalar_type() == at::kInt && rl.is_contiguous(),
                "gaudi::paged_weighted_score_topk_out: row_lens must be contiguous int32 [B]");
  }

  TORCH_CHECK(block_size >= 0 && block_size <= 64,
              "gaudi::paged_weighted_score_topk_out: block_size must be in [0, 64]");
  if (emit_bmax) {
    TORCH_CHECK(out_block_max_opt.has_value() && out_block_max_opt->defined(),
                "gaudi::paged_weighted_score_topk_out: out_block_max required when block_size > 0");
    const at::Tensor& bm = *out_block_max_opt;
    require_gaudi_device(bm, "gaudi::paged_weighted_score_topk_out out_block_max", dev);
    const int64_t max_blocks = (max_cols + block_size - 1) / block_size;
    TORCH_CHECK(bm.dim() == 2 && bm.size(0) == batch && bm.size(1) == max_blocks &&
                    bm.scalar_type() == at::kFloat && bm.is_contiguous(),
                "gaudi::paged_weighted_score_topk_out: out_block_max must be contiguous FP32 [B, ceil(max_cols/block_size)]");
  }

  ScopedContext ctx(dev);
  const grt_addr_t qa = resolve_tensor_addr(dev, q);
  const grt_addr_t wa = resolve_tensor_addr(dev, weights);
  const grt_addr_t ka = resolve_tensor_addr(dev, k_pool);
  const grt_addr_t sa = resolve_tensor_addr(dev, slot_table);
  const grt_addr_t ia = resolve_tensor_addr(dev, out_topk_idx);
  grt_addr_t va{}, rra{}, rla{}, bma{}, ksca{};
  const bool has_sc = (fmt != GRT_KV_FORMAT_BF16);
  if (emit_vals) va = resolve_tensor_addr(dev, *out_topk_vals_opt);
  if (indirect) rra = resolve_tensor_addr(dev, *req_rows_opt);
  if (has_lens) rla = resolve_tensor_addr(dev, *row_lens_opt);
  if (emit_bmax) bma = resolve_tensor_addr(dev, *out_block_max_opt);
  if (has_sc) ksca = resolve_tensor_addr(dev, *k_scale_pool_opt);

  const uint32_t w_dt =
      (weights.scalar_type() == at::kBFloat16) ? GRT_DTYPE_BF16 : GRT_DTYPE_FP32;
  size_t sram_bytes = 0u;
  std::vector<TensorSpan> reads = {
      {qa, tensor_nbytes(q)},
      {wa, tensor_nbytes(weights)},
      {ka, tensor_nbytes(k_pool)},
      {sa, tensor_nbytes(slot_table)},
  };
  if (has_sc) reads.push_back({ksca, tensor_nbytes(*k_scale_pool_opt)});
  if (indirect) reads.push_back({rra, tensor_nbytes(*req_rows_opt)});
  if (has_lens) reads.push_back({rla, tensor_nbytes(*row_lens_opt)});
  std::vector<TensorSpan> writes = {
      {ia, tensor_nbytes(out_topk_idx)},
  };
  if (emit_vals) writes.push_back({va, tensor_nbytes(*out_topk_vals_opt)});
  if (emit_bmax) writes.push_back({bma, tensor_nbytes(*out_block_max_opt)});
  {
    PreparedOpScope prep_op(ctx, reads, writes);
    check_grt(grt_op_paged_weighted_score_topk(
                  ctx, qa, wa, ka, sa,
                  indirect ? rra : kNullGrtAddr,
                  has_lens ? rla : kNullGrtAddr,
                  emit_vals ? va : kNullGrtAddr,
                  ia,
                  emit_bmax ? bma : kNullGrtAddr,
                  static_cast<uint32_t>(batch), static_cast<uint32_t>(num_heads),
                  static_cast<uint32_t>(head_dim), static_cast<uint32_t>(k_pool.size(0)),
                  static_cast<uint32_t>(max_cols), static_cast<uint32_t>(k),
                  w_dt, static_cast<uint32_t>(slot_table.size(0)),
                  static_cast<uint32_t>(slot_table.size(1)),
                  static_cast<uint32_t>(slot_stride), static_cast<uint32_t>(slot_shift),
                  static_cast<uint32_t>(block_size),
                  fmt, has_sc ? ksca : kNullGrtAddr, &sram_bytes),
              "grt_op_paged_weighted_score_topk");
    prep_op.commit(sram_bytes);
  }
  return {out_topk_vals_opt, out_topk_idx};
}

at::Tensor& fp4_fake_quant_out_impl(const at::Tensor& src_raw,
                                    at::Tensor& out,
                                    int64_t scale_mode) {
  const int dev = require_gaudi_device(out, "gaudi::fp4_fake_quant_out");
  TORCH_CHECK(src_raw.device() == out.device(),
              "gaudi::fp4_fake_quant_out: src and out must be on the same Gaudi device");
  TORCH_CHECK(src_raw.scalar_type() == out.scalar_type() &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
              "gaudi::fp4_fake_quant_out: src and out must both be BF16 or FP32");
  TORCH_CHECK(src_raw.numel() == out.numel(),
              "gaudi::fp4_fake_quant_out: src and out numel mismatch");
  TORCH_CHECK(out.is_contiguous(), "gaudi::fp4_fake_quant_out: out must be contiguous");
  TORCH_CHECK(scale_mode == 0 || scale_mode == 1,
              "gaudi::fp4_fake_quant_out: scale_mode must be 0 (UE8M0-32) or 1 (E4M3FN-16)");
  if (out.numel() == 0) return out;
  TORCH_CHECK(out.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::fp4_fake_quant_out: numel exceeds INT32_MAX");
  at::Tensor src = src_raw.is_contiguous() ? src_raw : src_raw.contiguous();
  const uint32_t dt = (out.scalar_type() == at::kBFloat16) ? GRT_DTYPE_BF16 : GRT_DTYPE_FP32;
  ScopedContext ctx(dev);
  const grt_addr_t sa = resolve_tensor_addr(dev, src);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  const size_t nb = tensor_nbytes(out);
  {
    PreparedOpScope prep_op(ctx, {{sa, nb}}, {{oa, nb}});
    check_grt(grt_op_fp4_fake_quant(
                  ctx, sa, oa, static_cast<uint32_t>(out.numel()), dt,
                  static_cast<uint32_t>(scale_mode)),
              "grt_op_fp4_fake_quant");
    prep_op.commit();
  }
  return out;
}

void logits_bias_sample_partial_out_impl(const at::Tensor& base_logits_raw,
                                         const std::optional<at::Tensor>& bias_opt,
                                         const std::optional<at::Tensor>& temperatures_opt,
                                         const std::optional<at::Tensor>& offset_opt,
                                         const std::optional<at::Tensor>& logits_out_opt,
                                         const std::optional<at::Tensor>& partials_opt,
                                         int64_t width,
                                         int64_t vocab_start,
                                         int64_t parts,
                                         int64_t key,
                                         int64_t step,
                                         int64_t step_dtype_code) {
  const int dev = require_gaudi_device(base_logits_raw, "gaudi::logits_bias_sample_partial_out");
  TORCH_CHECK(base_logits_raw.dim() == 2,
              "gaudi::logits_bias_sample_partial_out: base_logits must be 2D");
  TORCH_CHECK(base_logits_raw.scalar_type() == at::kBFloat16 ||
                  base_logits_raw.scalar_type() == at::kFloat,
              "gaudi::logits_bias_sample_partial_out: base_logits must be BF16 or FP32");
  TORCH_CHECK(step_dtype_code == 0 || step_dtype_code == 1,
              "gaudi::logits_bias_sample_partial_out: step_dtype_code must be 0 (FP32) or 1 (BF16)");
  const int64_t rows = base_logits_raw.size(0);
  const int64_t padded = base_logits_raw.size(1);
  if (rows == 0 || padded == 0) return;

  at::Tensor base = base_logits_raw.is_contiguous() ? base_logits_raw : base_logits_raw.contiguous();
  const bool has_bias = bias_opt.has_value() && bias_opt->defined();
  const bool sample_enabled = temperatures_opt.has_value() && temperatures_opt->defined();
  const bool store_logits = logits_out_opt.has_value() && logits_out_opt->defined();
  const bool do_select = partials_opt.has_value() && partials_opt->defined();
  if (!store_logits && !do_select) return;

  at::Tensor bias;
  uint32_t bias_dt = GRT_DTYPE_FP32;
  if (has_bias) {
    TORCH_CHECK(bias_opt->device() == base.device() && bias_opt->dim() == 2 &&
                    bias_opt->size(0) == rows && bias_opt->size(1) == width,
                "gaudi::logits_bias_sample_partial_out: bias shape/device mismatch");
    TORCH_CHECK(bias_opt->scalar_type() == at::kBFloat16 || bias_opt->scalar_type() == at::kFloat,
                "gaudi::logits_bias_sample_partial_out: bias must be BF16 or FP32");
    bias = bias_opt->is_contiguous() ? *bias_opt : bias_opt->contiguous();
    bias_dt = (bias.scalar_type() == at::kBFloat16) ? GRT_DTYPE_BF16 : GRT_DTYPE_FP32;
  }

  at::Tensor temps, off;
  if (sample_enabled) {
    TORCH_CHECK(offset_opt.has_value() && offset_opt->defined(),
                "gaudi::logits_bias_sample_partial_out: offset_buf required when temperatures set");
    TORCH_CHECK(temperatures_opt->device() == base.device() &&
                    temperatures_opt->scalar_type() == at::kFloat &&
                    temperatures_opt->numel() == rows,
                "gaudi::logits_bias_sample_partial_out: temperatures must be FP32 [rows]");
    TORCH_CHECK(offset_opt->device() == base.device() &&
                    offset_opt->scalar_type() == at::kLong && offset_opt->numel() == 1,
                "gaudi::logits_bias_sample_partial_out: offset_buf must be INT64 [1]");
    temps = temperatures_opt->is_contiguous() ? *temperatures_opt : temperatures_opt->contiguous();
    off = offset_opt->is_contiguous() ? *offset_opt : offset_opt->contiguous();
  }

  const uint32_t step_dt = (step_dtype_code == 1) ? GRT_DTYPE_BF16 : GRT_DTYPE_FP32;
  if (store_logits) {
    TORCH_CHECK(logits_out_opt->device() == base.device() && logits_out_opt->is_contiguous() &&
                    logits_out_opt->dim() == 2 && logits_out_opt->size(0) == rows &&
                    logits_out_opt->size(1) == padded,
                "gaudi::logits_bias_sample_partial_out: logits_out must be contiguous [rows, padded]");
    TORCH_CHECK(logits_out_opt->scalar_type() == (step_dtype_code == 1 ? at::kBFloat16 : at::kFloat),
                "gaudi::logits_bias_sample_partial_out: logits_out dtype mismatch");
  }
  if (do_select) {
    TORCH_CHECK(partials_opt->device() == base.device() && partials_opt->is_contiguous() &&
                    partials_opt->scalar_type() == at::kFloat &&
                    partials_opt->numel() == rows * parts * 64,
                "gaudi::logits_bias_sample_partial_out: partials must be contiguous FP32 [rows, parts*64]");
  }

  const uint32_t base_dt = (base.scalar_type() == at::kBFloat16) ? GRT_DTYPE_BF16 : GRT_DTYPE_FP32;
  ScopedContext ctx(dev);
  const grt_addr_t ba = resolve_tensor_addr(dev, base);
  const grt_addr_t da = (has_bias && width > 0) ? resolve_tensor_addr(dev, bias) : kNullGrtAddr;
  const grt_addr_t ta = sample_enabled ? resolve_tensor_addr(dev, temps) : kNullGrtAddr;
  const grt_addr_t oa = sample_enabled ? resolve_tensor_addr(dev, off) : kNullGrtAddr;
  const grt_addr_t la = store_logits ? resolve_tensor_addr(dev, *logits_out_opt) : kNullGrtAddr;
  const grt_addr_t pa = do_select ? resolve_tensor_addr(dev, *partials_opt) : kNullGrtAddr;

  std::vector<TensorSpan> reads = {{ba, tensor_nbytes(base)}};
  std::vector<TensorSpan> writes;
  if (has_bias && width > 0) reads.push_back({da, tensor_nbytes(bias)});
  if (sample_enabled) {
    reads.push_back({ta, tensor_nbytes(temps)});
    reads.push_back({oa, tensor_nbytes(off)});
  }
  if (store_logits) writes.push_back({la, tensor_nbytes(*logits_out_opt)});
  if (do_select) writes.push_back({pa, tensor_nbytes(*partials_opt)});
  {
    PreparedOpScope prep_op(ctx, reads, writes);
    check_grt(grt_op_logits_bias_sample_partial(
                  ctx, ba, da, ta, oa, la, pa,
                  static_cast<uint32_t>(rows), static_cast<uint32_t>(width),
                  static_cast<uint32_t>(padded), static_cast<uint32_t>(vocab_start),
                  static_cast<uint32_t>(parts), static_cast<uint64_t>(key),
                  static_cast<uint32_t>(step), base_dt, bias_dt, step_dt,
                  has_bias ? 1u : 0u, store_logits ? 1u : 0u,
                  do_select ? 1u : 0u, sample_enabled ? 1u : 0u),
              "grt_op_logits_bias_sample_partial");
    prep_op.commit();
  }
}

at::Tensor& logits_bias_sample_finish_out_impl(const at::Tensor& gathered_raw,
                                               at::Tensor& out,
                                               int64_t rows,
                                               int64_t parts,
                                               int64_t world) {
  const int dev = require_gaudi_device(out, "gaudi::logits_bias_sample_finish_out");
  TORCH_CHECK(gathered_raw.device() == out.device() && gathered_raw.scalar_type() == at::kFloat,
              "gaudi::logits_bias_sample_finish_out: gathered must be FP32 on same device");
  TORCH_CHECK(out.scalar_type() == at::kLong && out.is_contiguous() && out.numel() == rows,
              "gaudi::logits_bias_sample_finish_out: out must be contiguous INT64 [rows]");
  TORCH_CHECK(gathered_raw.numel() == world * rows * parts * 64,
              "gaudi::logits_bias_sample_finish_out: gathered numel mismatch");
  if (rows == 0) return out;
  at::Tensor gathered = gathered_raw.is_contiguous() ? gathered_raw : gathered_raw.contiguous();
  ScopedContext ctx(dev);
  const grt_addr_t ga = resolve_tensor_addr(dev, gathered);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  {
    PreparedOpScope prep_op(ctx, {{ga, tensor_nbytes(gathered)}}, {{oa, tensor_nbytes(out)}});
    check_grt(grt_op_logits_bias_sample_finish(
                  ctx, ga, oa,
                  static_cast<uint32_t>(rows), static_cast<uint32_t>(parts),
                  static_cast<uint32_t>(world)),
              "grt_op_logits_bias_sample_finish");
    prep_op.commit();
  }
  return out;
}

at::Tensor rms_norm_impl(const at::Tensor& x, const at::Tensor& gamma,
                         double eps, double weight_offset) {
  at::Tensor out = at::empty(x.sizes(), x.options());
  if (x.numel() == 0) return out;
  rms_norm_out_impl(x, gamma, out, eps, weight_offset);
  return out;
}

std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm_impl(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& gamma,
    double eps, double weight_offset) {
  at::Tensor norm_out = at::empty(x.sizes(), x.options());
  at::Tensor res_out = at::empty(x.sizes(), x.options());
  if (x.numel() == 0) return {norm_out, res_out};
  fused_add_rms_norm_out_impl(x, residual, gamma, res_out, norm_out, eps, weight_offset);
  return {norm_out, res_out};
}

at::Tensor swiglu_impl(const at::Tensor& gate_up, double clamp_limit) {
  TORCH_CHECK(gate_up.dim() >= 1 && (gate_up.size(-1) % 2) == 0,
              "gaudi::swiglu: last dimension must be even");
  auto out_sizes = gate_up.sizes().vec();
  out_sizes.back() /= 2;
  at::Tensor out = at::empty(out_sizes, gate_up.options());
  if (out.numel() == 0) return out;
  swiglu_out_impl(gate_up, out, clamp_limit);
  return out;
}

at::Tensor gated_mul_add_impl(const at::Tensor& x, const at::Tensor& gate,
                              const std::optional<at::Tensor>& residual_opt,
                              bool sigmoid_gate, bool gate_is_row_scalar) {
  at::Tensor out = at::empty(x.sizes(), x.options());
  if (out.numel() == 0) return out;
  gated_mul_add_out_impl(x, gate, out, residual_opt, sigmoid_gate, gate_is_row_scalar);
  return out;
}

std::tuple<at::Tensor, at::Tensor> fp8_row_quant_impl(const at::Tensor& x, double fp8_max) {
  TORCH_CHECK(x.dim() >= 2, "gaudi::fp8_row_quant: x must be >=2D");
  at::Tensor out_fp8 = at::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));
  auto scale_sizes = x.sizes().slice(0, x.dim() - 1);
  at::Tensor out_scale = at::empty(scale_sizes, x.options().dtype(at::kFloat));
  if (x.numel() == 0) return {out_fp8, out_scale};
  return fp8_row_quant_out_impl(x, out_fp8, out_scale, fp8_max);
}

at::Tensor fp8_linear_impl(const at::Tensor& x,
                           const at::Tensor& w_fp8,
                           const at::Tensor& w_scale,
                           const std::optional<at::Tensor>& bias_opt,
                           const std::optional<at::Tensor>& residual_opt,
                           double fp8_max,
                           const std::optional<at::Tensor>& input_scale) {
  TORCH_CHECK(x.dim() >= 2 && w_fp8.dim() == 2, "gaudi::fp8_linear: expected >=2D x and 2D w_fp8");
  auto out_sizes = x.sizes().vec();
  out_sizes.back() = w_fp8.size(0);
  at::Tensor out = at::empty(out_sizes, x.options().dtype(at::kBFloat16));
  if (out.numel() == 0) return out;
  fp8_linear_out_impl(x, w_fp8, w_scale, out, bias_opt, residual_opt, fp8_max, input_scale);
  return out;
}

at::Tensor block_fp8_linear_impl(const at::Tensor& x,
                                 const at::Tensor& w_fp8,
                                 const at::Tensor& w_scale,
                                 const std::optional<at::Tensor>& bias_opt,
                                 const std::optional<at::Tensor>& residual_opt,
                                 int64_t block_n,
                                 int64_t block_k,
                                 double fp8_max) {
  TORCH_CHECK(x.dim() >= 2 && w_fp8.dim() == 2,
              "gaudi::block_fp8_linear: expected >=2D x and 2D w_fp8");
  auto out_sizes = x.sizes().vec();
  out_sizes.back() = w_fp8.size(0);
  at::Tensor out = at::empty(out_sizes, x.options().dtype(at::kBFloat16));
  if (out.numel() == 0) return out;
  block_fp8_linear_out_impl(x, w_fp8, w_scale, out, bias_opt, residual_opt, block_n, block_k, fp8_max);
  return out;
}
#endif  // TORCH_GAUDIRT_WITH_DEVICE

// -----------------------------------------------------------------------------
// Meta / FakeTensor Implementations (for torch.compile / Dynamo tracing)
// -----------------------------------------------------------------------------

at::Tensor& gemm_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor& out, bool, bool) {
  return out;
}
at::Tensor& edma_copy_2d_meta(at::Tensor& dst, const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {
  return dst;
}
at::Tensor& rms_norm_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor& out, double, double) {
  return out;
}
at::Tensor& rms_norm_inplace_meta(at::Tensor& x, const at::Tensor&, double, double) {
  return x;
}
void fused_add_rms_norm_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                 at::Tensor&, at::Tensor&, double, double) {}
at::Tensor& rms_norm_gated_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                    at::Tensor& out, double, bool, bool) {
  return out;
}
void rotary_pos_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                         at::Tensor&, at::Tensor&, bool) {}
void rotary_pos_inplace_meta(at::Tensor&, at::Tensor&, const at::Tensor&, const at::Tensor&, bool) {}
at::Tensor& swiglu_out_meta(const at::Tensor&, at::Tensor& out, double) { return out; }
at::Tensor& gated_mul_add_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor& out,
                                   const std::optional<at::Tensor>&, bool, bool) {
  return out;
}
at::Tensor& causal_conv1d_prefill_out_meta(
    const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor& out,
    bool, int64_t) {
  return out;
}
at::Tensor& causal_conv1d_update_out_meta(
    const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&,
    const at::Tensor&, at::Tensor&, at::Tensor& out, bool, int64_t) {
  return out;
}
void delta_rule_prepare_gates_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&) {}
at::Tensor& delta_rule_recurrent_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, at::Tensor&, at::Tensor& out,
    const std::string&, bool, std::optional<double>, int64_t) {
  return out;
}
at::Tensor& delta_rule_prefill_wy_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, at::Tensor&, at::Tensor& out,
    bool, std::optional<double>, int64_t) {
  return out;
}
at::Tensor& moe_block_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor& out,
    int64_t, const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, int64_t, int64_t,
    const std::string&, const std::string&, const std::string&, const std::string&,
    int64_t, bool, double, double) {
  return out;
}
std::tuple<at::Tensor, at::Tensor> moe_router_topk_out_meta(
    const at::Tensor&, at::Tensor& out_weights, at::Tensor& out_ids,
    int64_t, const std::optional<at::Tensor>&, const std::string&, bool, double,
    const std::optional<at::Tensor>&) {
  return {out_weights, out_ids};
}
at::Tensor& moe_routed_experts_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, at::Tensor& out,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, int64_t, int64_t, int64_t,
    const std::string&, const std::string&, const std::string&, int64_t, double, int64_t) {
  return out;
}
std::tuple<at::Tensor, at::Tensor> moe_ep_dispatch_plan_out_meta(
    const at::Tensor&, at::Tensor& send_meta, at::Tensor& tok_rank_slot, int64_t, int64_t) {
  return {send_meta, tok_rank_slot};
}
std::tuple<at::Tensor, at::Tensor, at::Tensor> moe_ep_dispatch_pack_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, at::Tensor& packed_x, at::Tensor& packed_ids,
    at::Tensor& packed_weights, int64_t, int64_t) {
  return {packed_x, packed_ids, packed_weights};
}
at::Tensor& moe_ep_combine_unpack_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor& out, int64_t) {
  return out;
}
void kv_store_rows_meta(const at::Tensor&, const at::Tensor&, at::Tensor&,
                        const std::optional<at::Tensor>&, const std::string&) {}
at::Tensor& kv_gather_rows_out_meta(const at::Tensor&, const std::optional<at::Tensor>&,
                                    const at::Tensor&, at::Tensor& dst,
                                    const std::string&) {
  return dst;
}
void kv_store_inplace_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                           at::Tensor&, at::Tensor&, const std::string&, bool,
                           const std::string&, const std::optional<at::Tensor>&,
                           const std::optional<at::Tensor>&) {}
at::Tensor& paged_attention_dynamic_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, at::Tensor& out,
    int64_t, const std::string&, bool, int64_t, double, std::optional<double>,
    int64_t, int64_t, bool, int64_t, const std::string&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&) {
  return out;
}
at::Tensor& embedding_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor& out) { return out; }
at::Tensor& quantized_embedding_gather_out_meta(
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    const at::Tensor&,
    at::Tensor& out,
    int64_t,
    int64_t,
    int64_t,
    const std::string&,
    int64_t,
    std::optional<int64_t>,
    std::optional<int64_t>) {
  return out;
}
at::Tensor& argmax_out_meta(const at::Tensor&, at::Tensor& out_indices,
                            const std::optional<at::Tensor>&) {
  return out_indices;
}
at::Tensor& apply_vocab_bitmask_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor& out,
                                         int64_t, bool) {
  return out;
}
at::Tensor& sample_vocab_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                  const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                  at::Tensor& out_ids, bool,
                                  const std::optional<at::Tensor>&,
                                  const std::optional<at::Tensor>&, bool) {
  return out_ids;
}
at::Tensor& top_k_renorm_prob_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor& out) {
  return out;
}
at::Tensor& top_p_renorm_prob_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor& out) {
  return out;
}
void build_verify_tree_out_meta(const std::optional<at::Tensor>&,
                                const std::optional<at::Tensor>&,
                                const at::Tensor&, int64_t, int64_t, int64_t,
                                at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
                                const std::optional<at::Tensor>&) {}
void verify_tree_greedy_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                 const at::Tensor&, const at::Tensor&,
                                 at::Tensor&, at::Tensor&, at::Tensor&) {}
void verify_tree_sample_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                 const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                 const at::Tensor&, const std::optional<at::Tensor>&,
                                 double, double, bool, at::Tensor&, at::Tensor&, at::Tensor&) {}
std::tuple<at::Tensor, at::Tensor> fp8_row_quant_out_meta(const at::Tensor&,
                                                          at::Tensor& out_fp8,
                                                          at::Tensor& out_scale, double) {
  return {out_fp8, out_scale};
}
at::Tensor& fp8_linear_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                at::Tensor& out, const std::optional<at::Tensor>&,
                                const std::optional<at::Tensor>&, double, const std::optional<at::Tensor>&) {
  return out;
}
at::Tensor& block_fp8_linear_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                      at::Tensor& out, const std::optional<at::Tensor>&,
                                      const std::optional<at::Tensor>&, int64_t, int64_t, double) {
  return out;
}
at::Tensor& stream_mix_combine_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor& out) {
  return out;
}
at::Tensor& stream_mix_post_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                     const at::Tensor&, at::Tensor& out) {
  return out;
}
std::tuple<at::Tensor, at::Tensor, at::Tensor> stream_mix_sinkhorn_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor& out_pre, at::Tensor& out_post, at::Tensor& out_comb, int64_t, double) {
  return {out_pre, out_post, out_comb};
}
std::tuple<at::Tensor, at::Tensor, at::Tensor> stream_mix_stats_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor& out_pre, at::Tensor& out_post, at::Tensor& out_comb, int64_t, double, double) {
  return {out_pre, out_post, out_comb};
}
at::Tensor& gated_norm_residual_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                         const at::Tensor&, at::Tensor& out,
                                         const std::optional<at::Tensor>&, double, double, int64_t) {
  return out;
}
at::Tensor& rotary_pos_tail_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                     at::Tensor& out, bool) {
  return out;
}
at::Tensor& sparse_kv_attention_sram_out_meta(const at::Tensor&, const std::optional<at::Tensor>&,
                                              const std::optional<at::Tensor>&, at::Tensor& out,
                                              const std::optional<at::Tensor>&,
                                              const std::optional<at::Tensor>&,
                                              const std::optional<at::Tensor>&,
                                              const std::optional<at::Tensor>&,
                                              const std::optional<at::Tensor>&,
                                              std::optional<double>,
                                              const std::optional<at::Tensor>&,
                                              const std::string&,
                                              const std::optional<at::Tensor>&,
                                              const std::optional<at::Tensor>&) {
  return out;
}
at::Tensor& sliding_window_attention_sram_out_meta(const at::Tensor&, const at::Tensor&,
                                                   const std::optional<at::Tensor>&,
                                                   at::IntArrayRef, at::IntArrayRef, int64_t,
                                                   at::Tensor& out,
                                                   const std::optional<at::Tensor>&,
                                                   const std::optional<at::Tensor>&,
                                                   std::optional<double>,
                                                   const std::string&,
                                                   const std::optional<at::Tensor>&) {
  return out;
}
at::Tensor& merge_attention_outputs_out_meta(const at::Tensor&, const at::Tensor&,
                                             const at::Tensor&, const at::Tensor&,
                                             at::Tensor& out) {
  return out;
}
at::Tensor& weighted_relu_reduce_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor& out) {
  return out;
}
at::Tensor& fp8_mlp_sram_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                  const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                  at::Tensor& out, const std::optional<at::Tensor>&,
                                  double, double, double) {
  return out;
}
at::Tensor& row_gather_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor& out,
                                bool, int64_t, int64_t) {
  return out;
}
at::Tensor& row_span_scatter_meta(const at::Tensor&, const at::Tensor&,
                                  const at::Tensor&, const at::Tensor&, at::Tensor& dst) {
  return dst;
}
at::Tensor& row_scatter_inplace_meta(const std::optional<at::Tensor>&, const at::Tensor&,
                                     at::Tensor& dst, bool) {
  return dst;
}
std::tuple<at::Tensor, at::Tensor> repack_mxfp4_nk_to_kn_out_meta(
    const at::Tensor&, const at::Tensor&, at::Tensor& w_kn, at::Tensor& s_kn, int64_t) {
  return {w_kn, s_kn};
}
std::tuple<at::Tensor, at::Tensor> pack_ue8m0_linear_out_meta(
    const at::Tensor&, const at::Tensor&, at::Tensor& out_weight, at::Tensor& out_scale,
    int64_t, int64_t) {
  return {out_weight, out_scale};
}
at::Tensor& causal_conv1d_verify_out_meta(
    const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&,
    const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor& out,
    const std::optional<at::Tensor>&, bool, int64_t) {
  return out;
}
at::Tensor& delta_rule_verify_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, at::Tensor&, at::Tensor& out,
    const std::optional<at::Tensor>&, const std::string&, bool, std::optional<double>, int64_t) {
  return out;
}
at::Tensor& state_pool_spec_commit_meta(
    at::Tensor& dst_pool, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&, int64_t) {
  return dst_pool;
}
at::Tensor& slice_copy_dynamic_meta(at::Tensor& dst, const at::Tensor&, const at::Tensor&,
                                    const at::Tensor&, bool) {
  return dst;
}
at::Tensor& scan_last_dim_out_meta(const at::Tensor&, int64_t, bool, at::Tensor& out) {
  return out;
}
at::Tensor& reduce_axis_out_meta(const at::Tensor&, int64_t, int64_t, at::Tensor& out) {
  return out;
}
at::Tensor& gather_strided_2d_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                       at::Tensor& out, const std::optional<at::Tensor>&,
                                       int64_t, int64_t) {
  return out;
}
std::tuple<at::Tensor, at::Tensor> paged_block_expand_2d_out_meta(
    const at::Tensor&, const std::optional<at::Tensor>&, const at::Tensor&, const at::Tensor&,
    at::Tensor& out_slots, at::Tensor& out_cols, const std::optional<at::Tensor>&,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {
  return {out_slots, out_cols};
}
at::Tensor& gather_sort_pairs_i32_out_meta(
    const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&,
    at::Tensor& out_vals, const std::optional<at::Tensor>&, int64_t) {
  return out_vals;
}
std::tuple<at::Tensor, at::Tensor> row_topk_dynamic_out_meta(
    const at::Tensor&, const at::Tensor&, at::Tensor& out_values, at::Tensor& out_indices, bool) {
  return {out_values, out_indices};
}
std::tuple<std::optional<at::Tensor>, at::Tensor> paged_weighted_score_topk_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const std::optional<at::Tensor>& out_topk_vals, at::Tensor& out_topk_idx,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, int64_t, int64_t, int64_t, int64_t,
    const std::string&, const std::optional<at::Tensor>&) {
  return {out_topk_vals, out_topk_idx};
}
at::Tensor& fp4_fake_quant_out_meta(const at::Tensor&, at::Tensor& out, int64_t) {
  return out;
}
void logits_bias_sample_partial_out_meta(const at::Tensor&, const std::optional<at::Tensor>&,
                                         const std::optional<at::Tensor>&,
                                         const std::optional<at::Tensor>&,
                                         const std::optional<at::Tensor>&,
                                         const std::optional<at::Tensor>&,
                                         int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {}
at::Tensor& logits_bias_sample_finish_out_meta(const at::Tensor&, at::Tensor& out,
                                               int64_t, int64_t, int64_t) {
  return out;
}
at::Tensor rms_norm_meta(const at::Tensor& x, const at::Tensor&, double, double) {
  return at::empty_symint(x.sym_sizes(), x.options());
}
std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm_meta(
    const at::Tensor& x, const at::Tensor&, const at::Tensor&, double, double) {
  return {at::empty_symint(x.sym_sizes(), x.options()),
          at::empty_symint(x.sym_sizes(), x.options())};
}
at::Tensor swiglu_meta(const at::Tensor& gate_up, double) {
  auto out_sizes = gate_up.sym_sizes().vec();
  TORCH_CHECK(!out_sizes.empty(), "gaudi::swiglu: expected >=1D tensor");
  out_sizes.back() = out_sizes.back() / 2;
  return at::empty_symint(out_sizes, gate_up.options());
}
at::Tensor gated_mul_add_meta(const at::Tensor& x, const at::Tensor&,
                              const std::optional<at::Tensor>&, bool, bool) {
  return at::empty_symint(x.sym_sizes(), x.options());
}
std::tuple<at::Tensor, at::Tensor> fp8_row_quant_meta(const at::Tensor& x, double) {
  TORCH_CHECK(x.dim() >= 2, "gaudi::fp8_row_quant: expected >=2D tensor");
  at::Tensor out_fp8 = at::empty_symint(x.sym_sizes(), x.options().dtype(at::kFloat8_e4m3fn));
  auto scale_sizes = x.sym_sizes().slice(0, x.dim() - 1);
  at::Tensor out_scale = at::empty_symint(scale_sizes, x.options().dtype(at::kFloat));
  return {out_fp8, out_scale};
}
at::Tensor fp8_linear_meta(const at::Tensor& x, const at::Tensor& w_fp8, const at::Tensor&,
                           const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
                           double, const std::optional<at::Tensor>&) {
  TORCH_CHECK(x.dim() >= 2 && w_fp8.dim() == 2, "gaudi::fp8_linear: expected >=2D x and 2D w_fp8");
  auto out_sizes = x.sym_sizes().vec();
  out_sizes.back() = w_fp8.sym_size(0);
  return at::empty_symint(out_sizes, x.options().dtype(at::kBFloat16));
}
at::Tensor block_fp8_linear_meta(const at::Tensor& x, const at::Tensor& w_fp8, const at::Tensor&,
                                 const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
                                 int64_t, int64_t, double) {
  TORCH_CHECK(x.dim() >= 2 && w_fp8.dim() == 2,
              "gaudi::block_fp8_linear: expected >=2D x and 2D w_fp8");
  auto out_sizes = x.sym_sizes().vec();
  out_sizes.back() = w_fp8.sym_size(0);
  return at::empty_symint(out_sizes, x.options().dtype(at::kBFloat16));
}

}  // namespace

TORCH_LIBRARY(gaudi, m) {
  m.def("gemm_out(Tensor a, Tensor b, Tensor(c!) out, bool trans_b=False, bool accumulate=False) -> Tensor(c!)");
  m.def("edma_copy_2d_(Tensor(d!) dst, Tensor src, int row_bytes, int rows, int dst_stride=0, int src_stride=0, int dst_byte_offset=0, int src_byte_offset=0) -> Tensor(d!)");
  m.def("rms_norm_out(Tensor x, Tensor gamma, Tensor(o!) out, float eps=1e-6, float weight_offset=0.0) -> Tensor(o!)");
  m.def("rms_norm(Tensor x, Tensor gamma, float eps=1e-6, float weight_offset=0.0) -> Tensor");
  m.def("rms_norm_(Tensor(x!) x, Tensor gamma, float eps=1e-6, float weight_offset=0.0) -> Tensor(x!)");
  m.def("fused_add_rms_norm_out(Tensor x, Tensor residual, Tensor gamma, Tensor(r!) residual_out, Tensor(n!) norm_out, float eps=1e-6, float weight_offset=0.0) -> ()");
  m.def("fused_add_rms_norm(Tensor x, Tensor residual, Tensor gamma, float eps=1e-6, float weight_offset=0.0) -> (Tensor, Tensor)");
  m.def("rms_norm_gated_out(Tensor x, Tensor gate, Tensor gamma, Tensor(o!) out, float eps=1e-6, bool sigmoid_gate=False, bool norm_before_gate=True) -> Tensor(o!)");
  m.def("rotary_pos_out(Tensor query, Tensor key, Tensor positions, Tensor cos_sin_cache, Tensor(qo!) query_out, Tensor(ko!) key_out, bool is_neox=True) -> ()");
  m.def("rotary_pos_(Tensor(q!) query, Tensor(k!) key, Tensor positions, Tensor cos_sin_cache, bool is_neox=True) -> ()");
  m.def("rotary_pos_tail_out(Tensor x, Tensor freqs_cos_sin, Tensor positions, Tensor(o!) out, bool inverse=False) -> Tensor(o!)");
  m.def("sparse_kv_attention_sram_out(Tensor q, Tensor? k_cache_a, Tensor? indices_a, Tensor(o!) out, Tensor? lengths_a=None, Tensor? k_cache_b=None, Tensor? indices_b=None, Tensor? lengths_b=None, Tensor? attn_sink=None, float? sm_scale=None, Tensor? out_lse=None, str kv_format='bf16', Tensor? k_scale_a=None, Tensor? k_scale_b=None) -> Tensor(o!)");
  m.def("sliding_window_attention_sram_out(Tensor q, Tensor k_cache, Tensor? kv_slots, int[] cu_seqlens_q, int[] cu_seqlens_kv, int window_size, Tensor(o!) out, Tensor? attn_sink=None, Tensor? out_lse=None, float? sm_scale=None, str kv_format='bf16', Tensor? k_scale=None) -> Tensor(o!)");
  m.def("merge_attention_outputs_out(Tensor out_a, Tensor lse_a, Tensor out_b, Tensor lse_b, Tensor(o!) out) -> Tensor(o!)");
  m.def("weighted_relu_reduce_out(Tensor scores, Tensor weights, Tensor(o!) out) -> Tensor(o!)");
  m.def("swiglu_out(Tensor gate_up, Tensor(o!) out, float clamp_limit=0.0) -> Tensor(o!)");
  m.def("swiglu(Tensor gate_up, float clamp_limit=0.0) -> Tensor");
  m.def("gated_mul_add_out(Tensor x, Tensor gate, Tensor(o!) out, Tensor? residual=None, bool sigmoid_gate=True, bool gate_is_row_scalar=False) -> Tensor(o!)");
  m.def("gated_mul_add(Tensor x, Tensor gate, Tensor? residual=None, bool sigmoid_gate=True, bool gate_is_row_scalar=False) -> Tensor");
  m.def("causal_conv1d_prefill_out(Tensor x, Tensor weight, Tensor? bias, Tensor query_start_loc, Tensor cache_indices, Tensor has_initial_state, Tensor(s!) conv_state, Tensor(o!) out, bool apply_silu=True, int pad_slot_id=-1) -> Tensor(o!)");
  m.def("causal_conv1d_update_out(Tensor x, Tensor weight, Tensor? bias, Tensor state_indices, Tensor(s!) conv_state, Tensor(o!) out, bool apply_silu=True, int pad_slot_id=-1) -> Tensor(o!)");
  m.def("causal_conv1d_verify_out(Tensor x, Tensor weight, Tensor? bias, Tensor state_indices, Tensor conv_state, Tensor(i!) inter_conv, Tensor(o!) out, Tensor? parent_idx=None, bool apply_silu=True, int pad_slot_id=-1) -> Tensor(o!)");
  m.def("delta_rule_prepare_gates_out(Tensor a_raw, Tensor b_raw, Tensor a_log, Tensor dt_bias, Tensor(g!) out_log_decay, Tensor(b!) out_beta) -> ()");
  m.def("delta_rule_recurrent_out(Tensor q, Tensor k, Tensor v, Tensor log_decay, Tensor beta, Tensor query_start_loc, Tensor cache_indices, Tensor has_initial_state, Tensor(s!) ssm_state, Tensor(o!) out, str decay_mode='scalar', bool l2_norm_qk=True, float? q_scale=None, int pad_slot_id=-1) -> Tensor(o!)");
  m.def("delta_rule_prefill_wy_out(Tensor q, Tensor k, Tensor v, Tensor log_decay, Tensor beta, Tensor query_start_loc, Tensor cache_indices, Tensor has_initial_state, Tensor(s!) ssm_state, Tensor(o!) out, bool l2_norm_qk=True, float? q_scale=None, int pad_slot_id=-1) -> Tensor(o!)");
  m.def("delta_rule_verify_out(Tensor q, Tensor k, Tensor v, Tensor log_decay, Tensor beta, Tensor cache_indices, Tensor ssm_state, Tensor(i!) inter_ssm, Tensor(o!) out, Tensor? parent_idx=None, str decay_mode='scalar', bool l2_norm_qk=True, float? q_scale=None, int pad_slot_id=-1) -> Tensor(o!)");
  m.def("state_pool_spec_commit_(Tensor(d!) dst_pool, Tensor src_inter, Tensor dst_slots, Tensor src_steps, Tensor? track_dst_slots=None, Tensor? track_src_steps=None, int pad_slot_id=-1) -> Tensor(d!)");
  m.def("moe_block_out(Tensor x, Tensor w_router, Tensor w13, Tensor w2, Tensor(o!) out, int top_k, Tensor? correction_bias=None, Tensor? w13_scale=None, Tensor? w2_scale=None, Tensor? residual=None, Tensor? hbm_workspace=None, int local_begin=0, int local_experts=0, str quant_mode='bf16', str scoring_mode='softmax', str act_mode='silu', str exec_mode='auto', int mme_capacity=0, bool renormalize=True, float routed_scale=1.0, float clamp_limit=0.0) -> Tensor(o!)");
  m.def("moe_router_topk_out(Tensor logits, Tensor(w!) out_weights, Tensor(i!) out_ids, int top_k, Tensor? correction_bias=None, str scoring_mode='softmax', bool renormalize=True, float routed_scale=1.0, Tensor? num_token_non_padded=None) -> (Tensor, Tensor)");
  m.def("moe_routed_experts_out(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor w13, Tensor w2, Tensor(o!) out, Tensor? w13_scale=None, Tensor? w2_scale=None, Tensor? hbm_workspace=None, int num_experts=0, int local_begin=0, int local_experts=0, str quant_mode='bf16', str act_mode='silu', str exec_mode='auto', int mme_capacity=0, float clamp_limit=0.0, int max_local_pairs=0) -> Tensor(o!)");
  m.def("moe_ep_dispatch_plan_out(Tensor topk_ids, Tensor(m!) send_meta, Tensor(s!) tok_rank_slot, int num_experts, int ep_size) -> (Tensor, Tensor)");
  m.def("moe_ep_dispatch_pack_out(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor send_meta, Tensor tok_rank_slot, Tensor(x!) packed_x, Tensor(i!) packed_ids, Tensor(w!) packed_weights, int num_experts, int ep_size) -> (Tensor, Tensor, Tensor)");
  m.def("moe_ep_combine_unpack_out(Tensor sent_out, Tensor send_meta, Tensor tok_rank_slot, Tensor(o!) out, int ep_size) -> Tensor(o!)");
  m.def("kv_store_rows_(Tensor src, Tensor slots, Tensor(d!) dst_data, Tensor(s!)? dst_scale=None, str kv_format='bf16') -> ()");
  m.def("kv_gather_rows_out(Tensor src_data, Tensor? src_scale, Tensor slots, Tensor(o!) dst, str kv_format='bf16') -> Tensor(o!)");
  m.def("kv_store_inplace_(Tensor key, Tensor value, Tensor slots, Tensor(k!) k_cache, Tensor(v!) v_cache, str kv_layout='nhd', bool logical_slots=False, str kv_format='bf16', Tensor(ks!)? k_scale_cache=None, Tensor(vs!)? v_scale_cache=None) -> ()");
  m.def("paged_attention_dynamic_out(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_tables, Tensor seq_lens, Tensor(o!) out, int kv_bucket_len=0, str kv_layout='nhd', bool causal=True, int window_left=-1, float softcap=0.0, float? sm_scale=None, int tile_q=0, int tile_k=0, bool derive_q_start=True, int q_start_offset=0, str kv_format='bf16', Tensor? k_scale_cache=None, Tensor? v_scale_cache=None) -> Tensor(o!)");
  m.def("embedding_out(Tensor weight, Tensor indices, Tensor(o!) out) -> Tensor(o!)");
  m.def("quantized_embedding_gather_out(Tensor? weight, Tensor? scale, Tensor indices, Tensor(o!) out, int num_rows, int dim, int row_lo=0, str quant_mode='fp8_e4m3_ue8m0', int block_size=32, int? weight_dev_addr=None, int? scale_dev_addr=None) -> Tensor(o!)");
  m.def("argmax_out(Tensor logits, Tensor(o!) out_indices, Tensor? workspace=None) -> Tensor(o!)");
  m.def("apply_vocab_bitmask_out(Tensor logits, Tensor bitmask, Tensor(o!) out, int active_cols=0, bool mask_tail=True) -> Tensor(o!)");
  m.def("sample_vocab_out(Tensor logits, Tensor temperatures, Tensor top_ps, Tensor top_ks, Tensor min_ps, Tensor seeds, Tensor(o!) out_ids, bool nan_to_neg_inf=True, Tensor(c!)? out_chosen_logit=None, Tensor(l!)? out_logsumexp=None, bool logprob_unscaled=False) -> Tensor(o!)");
  m.def("top_k_renorm_prob_out(Tensor probs, Tensor top_ks, Tensor(a!) out) -> Tensor(a!)");
  m.def("top_p_renorm_prob_out(Tensor probs, Tensor top_ps, Tensor(a!) out) -> Tensor(a!)");
  m.def("build_verify_tree_out(Tensor? top_scores_index, Tensor? parent_list, Tensor seq_lens, int topk, int spec_steps, int num_verify_tokens, Tensor(a!) out_positions, Tensor(b!) out_retrieve_index, Tensor(c!) out_retrieve_next, Tensor(d!) out_retrieve_sib, Tensor(e!)? out_tree_mask=None) -> ()");
  m.def("verify_tree_greedy_out(Tensor candidates, Tensor retrieve_index, Tensor retrieve_next_token, Tensor retrieve_next_sib, Tensor target_predict, Tensor(a!) out_predicts, Tensor(b!) out_accept_index, Tensor(c!) out_accept_num) -> ()");
  m.def("verify_tree_sample_out(Tensor candidates, Tensor retrieve_index, Tensor retrieve_next_token, Tensor retrieve_next_sib, Tensor uniform_samples, Tensor final_uniform, Tensor target_probs, Tensor? draft_probs, float threshold_single, float threshold_acc, bool use_rejection, Tensor(a!) out_predicts, Tensor(b!) out_accept_index, Tensor(c!) out_accept_num) -> ()");
  m.def("fp8_row_quant_out(Tensor x, Tensor(f!) out_fp8, Tensor(s!) out_scale, float fp8_max=240.0) -> (Tensor, Tensor)");
  m.def("fp8_row_quant(Tensor x, float fp8_max=240.0) -> (Tensor, Tensor)");
  m.def("fp8_linear_out(Tensor x, Tensor w_fp8, Tensor w_scale, Tensor(o!) out, Tensor? bias=None, Tensor? residual=None, float fp8_max=240.0, Tensor? input_scale=None) -> Tensor(o!)");
  m.def("fp8_linear(Tensor x, Tensor w_fp8, Tensor w_scale, Tensor? bias=None, Tensor? residual=None, float fp8_max=240.0, Tensor? input_scale=None) -> Tensor");
  m.def("block_fp8_linear_out(Tensor x, Tensor w_fp8, Tensor w_scale, Tensor(o!) out, Tensor? bias=None, Tensor? residual=None, int block_n=128, int block_k=128, float fp8_max=240.0) -> Tensor(o!)");
  m.def("block_fp8_linear(Tensor x, Tensor w_fp8, Tensor w_scale, Tensor? bias=None, Tensor? residual=None, int block_n=128, int block_k=128, float fp8_max=240.0) -> Tensor");
  m.def("stream_mix_combine_out(Tensor x, Tensor weights, Tensor(o!) out) -> Tensor(o!)");
  m.def("stream_mix_post_out(Tensor y, Tensor residual, Tensor post_weights, Tensor comb_matrix, Tensor(o!) out) -> Tensor(o!)");
  m.def("stream_mix_sinkhorn_out(Tensor mixes, Tensor scale, Tensor base, Tensor(p!) out_pre, Tensor(q!) out_post, Tensor(c!) out_comb, int sinkhorn_iters=20, float eps=1e-6) -> (Tensor, Tensor, Tensor)");
  m.def("stream_mix_stats_out(Tensor x, Tensor proj_weight, Tensor scale, Tensor base, Tensor(p!) out_pre, Tensor(q!) out_post, Tensor(c!) out_comb, int sinkhorn_iters=20, float rms_eps=1e-20, float eps=1e-6) -> (Tensor, Tensor, Tensor)");
  m.def("gated_norm_residual_out(Tensor x, Tensor kv, Tensor q_weight, Tensor k_weight, Tensor(o!) out, Tensor? mask_ids=None, float eps=1e-20, float clamp_value=1e-6, int skip_id=-1) -> Tensor(o!)");
  m.def("fp8_mlp_sram_out(Tensor x, Tensor gamma, Tensor w_gate_up_fp8, Tensor w_gate_up_scale, Tensor w_down_fp8, Tensor w_down_scale, Tensor(o!) out, Tensor? residual=None, float eps=1e-6, float weight_offset=0.0, float fp8_max=240.0) -> Tensor(o!)");
  m.def("row_gather_out(Tensor src, Tensor indices, Tensor(o!) out, bool skip_negative=False, int src_col_stride=1, int rshift_i32=0) -> Tensor(o!)");
  m.def("row_span_scatter_(Tensor src, Tensor rows, Tensor starts, Tensor ends, Tensor(d!) dst) -> Tensor(d!)");
  m.def("row_scatter_(Tensor? src, Tensor indices, Tensor(d!) dst, bool fill_zero=False) -> Tensor(d!)");
  m.def("repack_mxfp4_nk_to_kn_out(Tensor w_nk, Tensor s_nk, Tensor(w!) w_kn, Tensor(s!) s_kn, int block_k=32) -> (Tensor, Tensor)");
  m.def("pack_ue8m0_linear_out(Tensor weight, Tensor scale, Tensor(w!) out_weight, Tensor(s!) out_scale, int block_n=32, int block_k=32) -> (Tensor, Tensor)");
  m.def("slice_copy_dynamic_(Tensor(d!) dst, Tensor src, Tensor offset, Tensor size, bool offset_src=True) -> Tensor(d!)");
  m.def("scan_last_dim_out(Tensor input, int op, bool exclusive, Tensor(a!) out) -> Tensor(a!)");
  m.def("reduce_axis_out(Tensor input, int dim, int op, Tensor(a!) out) -> Tensor(a!)");
  m.def("gather_strided_2d_out(Tensor table, Tensor row_ids, Tensor col_ids, Tensor(o!) out, Tensor? row_lens=None, int col_stride=1, int val_shift=0) -> Tensor(o!)");
  m.def("paged_block_expand_2d_out(Tensor table, Tensor? row_ids, Tensor blocks, Tensor row_lens, Tensor(s!) out_slots, Tensor(c!) out_cols, Tensor(l!)? out_cand_lens=None, int max_cols=0, int block_size=8, int col_stride=1, int val_shift=0, int page_size=0, int invalid_col_val=-1) -> (Tensor, Tensor)");
  m.def("gather_sort_pairs_i32_out(Tensor keys, Tensor vals, Tensor? picks, Tensor(v!) out_vals, Tensor(k!)? out_keys=None, int invalid_key=2147483647) -> Tensor(v!)");
  m.def("row_topk_dynamic_out(Tensor input, Tensor row_lens, Tensor(v!) out_values, Tensor(i!) out_indices, bool sorted=False) -> (Tensor, Tensor)");
  m.def("paged_weighted_score_topk_out(Tensor q, Tensor weights, Tensor k_pool, Tensor slot_table, Tensor(v!)? out_topk_vals, Tensor(i!) out_topk_idx, Tensor? req_rows=None, Tensor? row_lens=None, Tensor(b!)? out_block_max=None, int max_cols=0, int slot_stride=1, int slot_shift=0, int block_size=0, str kv_format='bf16', Tensor? k_scale_pool=None) -> (Tensor?, Tensor)");
  m.def("fp4_fake_quant_out(Tensor src, Tensor(o!) out, int scale_mode=0) -> Tensor(o!)");
  m.def("logits_bias_sample_partial_out(Tensor base_logits, Tensor? bias, Tensor? temperatures, Tensor? offset_buf, Tensor(l!)? logits_out, Tensor(p!)? partials, int width, int vocab_start, int parts, int key, int step, int step_dtype_code=0) -> ()");
  m.def("logits_bias_sample_finish_out(Tensor gathered, Tensor(o!) out, int rows, int parts, int world) -> Tensor(o!)");
}

#if TORCH_GAUDIRT_WITH_DEVICE
TORCH_LIBRARY_IMPL(gaudi, PrivateUse1, m) {
  m.impl("gemm_out", TORCH_FN(gemm_out_impl));
  m.impl("edma_copy_2d_", TORCH_FN(edma_copy_2d_impl));
  m.impl("rms_norm_out", TORCH_FN(rms_norm_out_impl));
  m.impl("rms_norm", TORCH_FN(rms_norm_impl));
  m.impl("rms_norm_", TORCH_FN(rms_norm_inplace_impl));
  m.impl("fused_add_rms_norm_out", TORCH_FN(fused_add_rms_norm_out_impl));
  m.impl("fused_add_rms_norm", TORCH_FN(fused_add_rms_norm_impl));
  m.impl("rms_norm_gated_out", TORCH_FN(rms_norm_gated_out_impl));
  m.impl("rotary_pos_out", TORCH_FN(rotary_pos_out_impl));
  m.impl("rotary_pos_", TORCH_FN(rotary_pos_inplace_impl));
  m.impl("rotary_pos_tail_out", TORCH_FN(rotary_pos_tail_out_impl));
  m.impl("sparse_kv_attention_sram_out", TORCH_FN(sparse_kv_attention_sram_out_impl));
  m.impl("sliding_window_attention_sram_out", TORCH_FN(sliding_window_attention_sram_out_impl));
  m.impl("merge_attention_outputs_out", TORCH_FN(merge_attention_outputs_out_impl));
  m.impl("weighted_relu_reduce_out", TORCH_FN(weighted_relu_reduce_out_impl));
  m.impl("swiglu_out", TORCH_FN(swiglu_out_impl));
  m.impl("swiglu", TORCH_FN(swiglu_impl));
  m.impl("gated_mul_add_out", TORCH_FN(gated_mul_add_out_impl));
  m.impl("gated_mul_add", TORCH_FN(gated_mul_add_impl));
  m.impl("causal_conv1d_prefill_out", TORCH_FN(causal_conv1d_prefill_out_impl));
  m.impl("causal_conv1d_update_out", TORCH_FN(causal_conv1d_update_out_impl));
  m.impl("causal_conv1d_verify_out", TORCH_FN(causal_conv1d_verify_out_impl));
  m.impl("delta_rule_prepare_gates_out", TORCH_FN(delta_rule_prepare_gates_out_impl));
  m.impl("delta_rule_recurrent_out", TORCH_FN(delta_rule_recurrent_out_impl));
  m.impl("delta_rule_prefill_wy_out", TORCH_FN(delta_rule_prefill_wy_out_impl));
  m.impl("delta_rule_verify_out", TORCH_FN(delta_rule_verify_out_impl));
  m.impl("state_pool_spec_commit_", TORCH_FN(state_pool_spec_commit_impl));
  m.impl("moe_block_out", TORCH_FN(moe_block_out_impl));
  m.impl("moe_router_topk_out", TORCH_FN(moe_router_topk_out_impl));
  m.impl("moe_routed_experts_out", TORCH_FN(moe_routed_experts_out_impl));
  m.impl("moe_ep_dispatch_plan_out", TORCH_FN(moe_ep_dispatch_plan_out_impl));
  m.impl("moe_ep_dispatch_pack_out", TORCH_FN(moe_ep_dispatch_pack_out_impl));
  m.impl("moe_ep_combine_unpack_out", TORCH_FN(moe_ep_combine_unpack_out_impl));
  m.impl("kv_store_rows_", TORCH_FN(kv_store_rows_impl));
  m.impl("kv_gather_rows_out", TORCH_FN(kv_gather_rows_out_impl));
  m.impl("kv_store_inplace_", TORCH_FN(kv_store_inplace_impl));
  m.impl("paged_attention_dynamic_out", TORCH_FN(paged_attention_dynamic_out_impl));
  m.impl("embedding_out", TORCH_FN(embedding_out_impl));
  m.impl("quantized_embedding_gather_out", TORCH_FN(quantized_embedding_gather_out_impl));
  m.impl("argmax_out", TORCH_FN(argmax_out_impl));
  m.impl("apply_vocab_bitmask_out", TORCH_FN(apply_vocab_bitmask_out_impl));
  m.impl("sample_vocab_out", TORCH_FN(sample_vocab_out_impl));
  m.impl("top_k_renorm_prob_out", TORCH_FN(top_k_renorm_prob_out_impl));
  m.impl("top_p_renorm_prob_out", TORCH_FN(top_p_renorm_prob_out_impl));
  m.impl("build_verify_tree_out", TORCH_FN(build_verify_tree_out_impl));
  m.impl("verify_tree_greedy_out", TORCH_FN(verify_tree_greedy_out_impl));
  m.impl("verify_tree_sample_out", TORCH_FN(verify_tree_sample_out_impl));
  m.impl("fp8_row_quant_out", TORCH_FN(fp8_row_quant_out_impl));
  m.impl("fp8_row_quant", TORCH_FN(fp8_row_quant_impl));
  m.impl("fp8_linear_out", TORCH_FN(fp8_linear_out_impl));
  m.impl("fp8_linear", TORCH_FN(fp8_linear_impl));
  m.impl("block_fp8_linear_out", TORCH_FN(block_fp8_linear_out_impl));
  m.impl("block_fp8_linear", TORCH_FN(block_fp8_linear_impl));
  m.impl("stream_mix_combine_out", TORCH_FN(stream_mix_combine_out_impl));
  m.impl("stream_mix_post_out", TORCH_FN(stream_mix_post_out_impl));
  m.impl("stream_mix_sinkhorn_out", TORCH_FN(stream_mix_sinkhorn_out_impl));
  m.impl("stream_mix_stats_out", TORCH_FN(stream_mix_stats_out_impl));
  m.impl("gated_norm_residual_out", TORCH_FN(gated_norm_residual_out_impl));
  m.impl("fp8_mlp_sram_out", TORCH_FN(fp8_mlp_sram_out_impl));
  m.impl("row_gather_out", TORCH_FN(row_gather_out_impl));
  m.impl("row_span_scatter_", TORCH_FN(row_span_scatter_impl));
  m.impl("row_scatter_", TORCH_FN(row_scatter_inplace_impl));
  m.impl("repack_mxfp4_nk_to_kn_out", TORCH_FN(repack_mxfp4_nk_to_kn_out_impl));
  m.impl("pack_ue8m0_linear_out", TORCH_FN(pack_ue8m0_linear_out_impl));
  m.impl("slice_copy_dynamic_", TORCH_FN(slice_copy_dynamic_impl));
  m.impl("scan_last_dim_out", TORCH_FN(scan_last_dim_out_impl));
  m.impl("reduce_axis_out", TORCH_FN(reduce_axis_out_impl));
  m.impl("gather_strided_2d_out", TORCH_FN(gather_strided_2d_out_impl));
  m.impl("paged_block_expand_2d_out", TORCH_FN(paged_block_expand_2d_out_impl));
  m.impl("gather_sort_pairs_i32_out", TORCH_FN(gather_sort_pairs_i32_out_impl));
  m.impl("row_topk_dynamic_out", TORCH_FN(row_topk_dynamic_out_impl));
  m.impl("paged_weighted_score_topk_out", TORCH_FN(paged_weighted_score_topk_out_impl));
  m.impl("fp4_fake_quant_out", TORCH_FN(fp4_fake_quant_out_impl));
  m.impl("logits_bias_sample_partial_out", TORCH_FN(logits_bias_sample_partial_out_impl));
  m.impl("logits_bias_sample_finish_out", TORCH_FN(logits_bias_sample_finish_out_impl));
}
#endif  // TORCH_GAUDIRT_WITH_DEVICE

TORCH_LIBRARY_IMPL(gaudi, Meta, m) {
  m.impl("gemm_out", TORCH_FN(gemm_out_meta));
  m.impl("edma_copy_2d_", TORCH_FN(edma_copy_2d_meta));
  m.impl("rms_norm_out", TORCH_FN(rms_norm_out_meta));
  m.impl("rms_norm", TORCH_FN(rms_norm_meta));
  m.impl("rms_norm_", TORCH_FN(rms_norm_inplace_meta));
  m.impl("fused_add_rms_norm_out", TORCH_FN(fused_add_rms_norm_out_meta));
  m.impl("fused_add_rms_norm", TORCH_FN(fused_add_rms_norm_meta));
  m.impl("rms_norm_gated_out", TORCH_FN(rms_norm_gated_out_meta));
  m.impl("rotary_pos_out", TORCH_FN(rotary_pos_out_meta));
  m.impl("rotary_pos_", TORCH_FN(rotary_pos_inplace_meta));
  m.impl("rotary_pos_tail_out", TORCH_FN(rotary_pos_tail_out_meta));
  m.impl("sparse_kv_attention_sram_out", TORCH_FN(sparse_kv_attention_sram_out_meta));
  m.impl("sliding_window_attention_sram_out", TORCH_FN(sliding_window_attention_sram_out_meta));
  m.impl("merge_attention_outputs_out", TORCH_FN(merge_attention_outputs_out_meta));
  m.impl("weighted_relu_reduce_out", TORCH_FN(weighted_relu_reduce_out_meta));
  m.impl("swiglu_out", TORCH_FN(swiglu_out_meta));
  m.impl("swiglu", TORCH_FN(swiglu_meta));
  m.impl("gated_mul_add_out", TORCH_FN(gated_mul_add_out_meta));
  m.impl("gated_mul_add", TORCH_FN(gated_mul_add_meta));
  m.impl("causal_conv1d_prefill_out", TORCH_FN(causal_conv1d_prefill_out_meta));
  m.impl("causal_conv1d_update_out", TORCH_FN(causal_conv1d_update_out_meta));
  m.impl("causal_conv1d_verify_out", TORCH_FN(causal_conv1d_verify_out_meta));
  m.impl("delta_rule_prepare_gates_out", TORCH_FN(delta_rule_prepare_gates_out_meta));
  m.impl("delta_rule_recurrent_out", TORCH_FN(delta_rule_recurrent_out_meta));
  m.impl("delta_rule_prefill_wy_out", TORCH_FN(delta_rule_prefill_wy_out_meta));
  m.impl("delta_rule_verify_out", TORCH_FN(delta_rule_verify_out_meta));
  m.impl("state_pool_spec_commit_", TORCH_FN(state_pool_spec_commit_meta));
  m.impl("moe_block_out", TORCH_FN(moe_block_out_meta));
  m.impl("moe_router_topk_out", TORCH_FN(moe_router_topk_out_meta));
  m.impl("moe_routed_experts_out", TORCH_FN(moe_routed_experts_out_meta));
  m.impl("moe_ep_dispatch_plan_out", TORCH_FN(moe_ep_dispatch_plan_out_meta));
  m.impl("moe_ep_dispatch_pack_out", TORCH_FN(moe_ep_dispatch_pack_out_meta));
  m.impl("moe_ep_combine_unpack_out", TORCH_FN(moe_ep_combine_unpack_out_meta));
  m.impl("kv_store_rows_", TORCH_FN(kv_store_rows_meta));
  m.impl("kv_gather_rows_out", TORCH_FN(kv_gather_rows_out_meta));
  m.impl("kv_store_inplace_", TORCH_FN(kv_store_inplace_meta));
  m.impl("paged_attention_dynamic_out", TORCH_FN(paged_attention_dynamic_out_meta));
  m.impl("embedding_out", TORCH_FN(embedding_out_meta));
  m.impl("quantized_embedding_gather_out", TORCH_FN(quantized_embedding_gather_out_meta));
  m.impl("argmax_out", TORCH_FN(argmax_out_meta));
  m.impl("apply_vocab_bitmask_out", TORCH_FN(apply_vocab_bitmask_out_meta));
  m.impl("sample_vocab_out", TORCH_FN(sample_vocab_out_meta));
  m.impl("top_k_renorm_prob_out", TORCH_FN(top_k_renorm_prob_out_meta));
  m.impl("top_p_renorm_prob_out", TORCH_FN(top_p_renorm_prob_out_meta));
  m.impl("build_verify_tree_out", TORCH_FN(build_verify_tree_out_meta));
  m.impl("verify_tree_greedy_out", TORCH_FN(verify_tree_greedy_out_meta));
  m.impl("verify_tree_sample_out", TORCH_FN(verify_tree_sample_out_meta));
  m.impl("fp8_row_quant_out", TORCH_FN(fp8_row_quant_out_meta));
  m.impl("fp8_row_quant", TORCH_FN(fp8_row_quant_meta));
  m.impl("fp8_linear_out", TORCH_FN(fp8_linear_out_meta));
  m.impl("fp8_linear", TORCH_FN(fp8_linear_meta));
  m.impl("block_fp8_linear_out", TORCH_FN(block_fp8_linear_out_meta));
  m.impl("block_fp8_linear", TORCH_FN(block_fp8_linear_meta));
  m.impl("stream_mix_combine_out", TORCH_FN(stream_mix_combine_out_meta));
  m.impl("stream_mix_post_out", TORCH_FN(stream_mix_post_out_meta));
  m.impl("stream_mix_sinkhorn_out", TORCH_FN(stream_mix_sinkhorn_out_meta));
  m.impl("stream_mix_stats_out", TORCH_FN(stream_mix_stats_out_meta));
  m.impl("gated_norm_residual_out", TORCH_FN(gated_norm_residual_out_meta));
  m.impl("fp8_mlp_sram_out", TORCH_FN(fp8_mlp_sram_out_meta));
  m.impl("row_gather_out", TORCH_FN(row_gather_out_meta));
  m.impl("row_span_scatter_", TORCH_FN(row_span_scatter_meta));
  m.impl("row_scatter_", TORCH_FN(row_scatter_inplace_meta));
  m.impl("repack_mxfp4_nk_to_kn_out", TORCH_FN(repack_mxfp4_nk_to_kn_out_meta));
  m.impl("pack_ue8m0_linear_out", TORCH_FN(pack_ue8m0_linear_out_meta));
  m.impl("slice_copy_dynamic_", TORCH_FN(slice_copy_dynamic_meta));
  m.impl("scan_last_dim_out", TORCH_FN(scan_last_dim_out_meta));
  m.impl("reduce_axis_out", TORCH_FN(reduce_axis_out_meta));
  m.impl("gather_strided_2d_out", TORCH_FN(gather_strided_2d_out_meta));
  m.impl("paged_block_expand_2d_out", TORCH_FN(paged_block_expand_2d_out_meta));
  m.impl("gather_sort_pairs_i32_out", TORCH_FN(gather_sort_pairs_i32_out_meta));
  m.impl("row_topk_dynamic_out", TORCH_FN(row_topk_dynamic_out_meta));
  m.impl("paged_weighted_score_topk_out", TORCH_FN(paged_weighted_score_topk_out_meta));
  m.impl("fp4_fake_quant_out", TORCH_FN(fp4_fake_quant_out_meta));
  m.impl("logits_bias_sample_partial_out", TORCH_FN(logits_bias_sample_partial_out_meta));
  m.impl("logits_bias_sample_finish_out", TORCH_FN(logits_bias_sample_finish_out_meta));
}

}  // namespace torch_gaudirt
