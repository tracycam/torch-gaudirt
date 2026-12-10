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
#include <optional>
#include <string>

namespace torch_gaudirt {

namespace {

#if TORCH_GAUDIRT_WITH_DEVICE

std::string lower_str(const std::string& s) {
  std::string out = s;
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

gaudirt::ops::DeltaDecayMode parse_decay_mode(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "scalar") return gaudirt::ops::DeltaDecayMode::Scalar;
  if (k == "per_key" || k == "perkey") return gaudirt::ops::DeltaDecayMode::PerKey;
  TORCH_CHECK(false, "gaudi::delta_rule: invalid decay_mode '", s, "'");
}

gaudirt::ops::MoeQuantMode parse_moe_quant(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "bf16" || k == "bfloat16") return gaudirt::ops::MoeQuantMode::BF16;
  if (k == "block_fp8" || k == "block_fp8_128" || k == "blockfp8" || k == "fp8") {
    return gaudirt::ops::MoeQuantMode::BlockFP8_128;
  }
  if (k == "mxfp4") return gaudirt::ops::MoeQuantMode::MXFP4;
  TORCH_CHECK(false, "gaudi::moe_block: invalid quant_mode '", s, "'");
}

gaudirt::ops::MoeScoringMode parse_moe_scoring(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "softmax") return gaudirt::ops::MoeScoringMode::Softmax;
  if (k == "sigmoid") return gaudirt::ops::MoeScoringMode::Sigmoid;
  if (k == "sqrt_softplus" || k == "sqrtsoftplus") return gaudirt::ops::MoeScoringMode::SqrtSoftplus;
  TORCH_CHECK(false, "gaudi::moe_block: invalid scoring_mode '", s, "'");
}

gaudirt::ops::MoeActMode parse_moe_act(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "silu") return gaudirt::ops::MoeActMode::SiLU;
  if (k == "silu_oai") return gaudirt::ops::MoeActMode::SiLU_OAI;
  if (k == "gelu_tanh") return gaudirt::ops::MoeActMode::GeLU_Tanh;
  TORCH_CHECK(false, "gaudi::moe_block: invalid act_mode '", s, "'");
}

gaudirt::ops::MoeExecMode parse_moe_exec(const std::string& s) {
  const std::string k = lower_str(s);
  if (k == "auto") return gaudirt::ops::MoeExecMode::Auto;
  if (k == "vpu" || k == "vpu_streaming") return gaudirt::ops::MoeExecMode::VpuStreaming;
  if (k == "hybrid_mme" || k == "mme") return gaudirt::ops::MoeExecMode::HybridMme;
  TORCH_CHECK(false, "gaudi::moe_block: invalid exec_mode '", s, "'");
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

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t aa = resolve_tensor_addr(dev, a);
  const grt_addr_t ba = resolve_tensor_addr(dev, b);
  const grt_addr_t ca = resolve_tensor_addr(dev, out);

  gaudirt::GemmParams gp{};
  gp.addr_a = gaudirt::capi::to_addr_ref(aa);
  gp.addr_b = gaudirt::capi::to_addr_ref(ba);
  gp.addr_c = gaudirt::capi::to_addr_ref(ca);
  gp.M = M;
  gp.N = N;
  gp.K = K;
  gp.dtype_in = to_gaudirt_dtype(a.scalar_type(), "gemm_out");
  gp.dtype_out = to_gaudirt_dtype(out.scalar_type(), "gemm_out");
  gp.trans_b = trans_b;
  gp.accumulate = accumulate;
  gaudirt::capi::stream(ctx).gemm(gp);
  track_op(ctx, {{aa, tensor_nbytes(a)}, {ba, tensor_nbytes(b)}}, {{ca, tensor_nbytes(out)}});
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
  grt_context_t* ctx = get_context(dev);
  grt_addr_t da = resolve_tensor_addr(dev, dst);
  grt_addr_t sa = resolve_tensor_addr(dev, src);
  da.addr += static_cast<uint64_t>(dst_byte_offset);
  da.patch_offset += dst_byte_offset;
  sa.addr += static_cast<uint64_t>(src_byte_offset);
  sa.patch_offset += src_byte_offset;

  gaudirt::EdmaCopy2DParams ep{};
  ep.dst = gaudirt::capi::to_addr_ref(da);
  ep.src = gaudirt::capi::to_addr_ref(sa);
  ep.row_bytes = static_cast<uint32_t>(row_bytes);
  ep.rows = static_cast<uint32_t>(rows);
  ep.dst_stride = static_cast<uint32_t>(dst_stride);
  ep.src_stride = static_cast<uint32_t>(src_stride);
  gaudirt::capi::stream(ctx).edma_copy_2d(ep);

  const size_t eff_ss = (src_stride == 0) ? static_cast<size_t>(row_bytes) : static_cast<size_t>(src_stride);
  const size_t eff_ds = (dst_stride == 0) ? static_cast<size_t>(row_bytes) : static_cast<size_t>(dst_stride);
  const size_t s_nb = static_cast<size_t>(rows - 1) * eff_ss + static_cast<size_t>(row_bytes);
  const size_t d_nb = static_cast<size_t>(rows - 1) * eff_ds + static_cast<size_t>(row_bytes);
  track_op(ctx, {{sa, s_nb}}, {{da, d_nb}});
  return dst;
}

at::Tensor& rms_norm_out_impl(const at::Tensor& x, const at::Tensor& gamma, at::Tensor& out,
                              double eps, double weight_offset) {
  const int dev = require_gaudi_device(x, "rms_norm x");
  require_gaudi_device(gamma, "rms_norm gamma", dev);
  require_gaudi_device(out, "rms_norm out", dev);
  TORCH_CHECK(x.is_contiguous() && gamma.is_contiguous() && out.is_contiguous(),
              "gaudi::rms_norm: contiguous tensors required");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gamma.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              "gaudi::rms_norm: BF16 tensors required");
  const uint32_t cols = static_cast<uint32_t>(gamma.numel());
  TORCH_CHECK(cols > 0u && (x.numel() % cols) == 0 && out.numel() == x.numel(),
              "gaudi::rms_norm: shape mismatch");
  const uint32_t rows = static_cast<uint32_t>(x.numel() / cols);

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t ga = resolve_tensor_addr(dev, gamma);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  gaudirt::ops::rms_norm(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(xa), gaudirt::capi::to_addr_ref(ga),
      gaudirt::capi::to_addr_ref(oa), rows, cols,
      static_cast<float>(eps), static_cast<float>(weight_offset));
  track_op(ctx, {{xa, tensor_nbytes(x)}, {ga, tensor_nbytes(gamma)}}, {{oa, tensor_nbytes(out)}});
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

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t ra = resolve_tensor_addr(dev, residual);
  const grt_addr_t ga = resolve_tensor_addr(dev, gamma);
  const grt_addr_t roa = resolve_tensor_addr(dev, residual_out);
  const grt_addr_t noa = resolve_tensor_addr(dev, norm_out);
  gaudirt::ops::fused_add_rms_norm(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(xa), gaudirt::capi::to_addr_ref(ra),
      gaudirt::capi::to_addr_ref(ga), gaudirt::capi::to_addr_ref(roa),
      gaudirt::capi::to_addr_ref(noa), rows, cols,
      static_cast<float>(eps), static_cast<float>(weight_offset));
  const size_t xnb = tensor_nbytes(x);
  track_op(ctx, {{xa, xnb}, {ra, xnb}, {ga, tensor_nbytes(gamma)}}, {{roa, xnb}, {noa, xnb}});
}

at::Tensor& rms_norm_gated_out_impl(const at::Tensor& x, const at::Tensor& gate,
                                    const at::Tensor& gamma, at::Tensor& out,
                                    double eps, bool sigmoid_gate, bool norm_before_gate) {
  const int dev = require_gaudi_device(x, "rms_norm_gated x");
  require_gaudi_device(gate, "rms_norm_gated gate", dev);
  require_gaudi_device(gamma, "rms_norm_gated gamma", dev);
  require_gaudi_device(out, "rms_norm_gated out", dev);
  TORCH_CHECK(x.is_contiguous() && gate.is_contiguous() && gamma.is_contiguous() && out.is_contiguous(),
              "gaudi::rms_norm_gated: contiguous tensors required");
  const uint32_t cols = static_cast<uint32_t>(gamma.numel());
  TORCH_CHECK(cols > 0u && (x.numel() % cols) == 0 && gate.numel() == x.numel() && out.numel() == x.numel(),
              "gaudi::rms_norm_gated: shape mismatch");
  const uint32_t rows = static_cast<uint32_t>(x.numel() / cols);
  const bool gamma_f32 = (gamma.scalar_type() == at::kFloat);

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t gaa = resolve_tensor_addr(dev, gate);
  const grt_addr_t gma = resolve_tensor_addr(dev, gamma);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  gaudirt::ops::rms_norm_gated(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(xa), gaudirt::capi::to_addr_ref(gaa),
      gaudirt::capi::to_addr_ref(gma), gaudirt::capi::to_addr_ref(oa),
      rows, cols, static_cast<float>(eps), sigmoid_gate, norm_before_gate, gamma_f32);
  const size_t xnb = tensor_nbytes(x);
  track_op(ctx, {{xa, xnb}, {gaa, xnb}, {gma, tensor_nbytes(gamma)}}, {{oa, xnb}});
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
  TORCH_CHECK(query.is_contiguous() && key.is_contiguous() && positions.is_contiguous() &&
                  cos_sin_cache.is_contiguous() && query_out.is_contiguous() && key_out.is_contiguous(),
              "gaudi::rotary_pos: contiguous tensors required");
  const uint32_t T = static_cast<uint32_t>(query.size(0));
  const uint32_t Hq = static_cast<uint32_t>(query.size(1));
  const uint32_t D = static_cast<uint32_t>(query.size(2));
  const uint32_t Hkv = static_cast<uint32_t>(key.size(1));
  const uint32_t max_pos = static_cast<uint32_t>(cos_sin_cache.size(0));
  const uint32_t rd = static_cast<uint32_t>(cos_sin_cache.size(1));
  TORCH_CHECK(key.size(0) == T && key.size(2) == D && positions.size(0) == T &&
                  query_out.sizes() == query.sizes() && key_out.sizes() == key.sizes(),
              "gaudi::rotary_pos: shape mismatch");

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t qa = resolve_tensor_addr(dev, query);
  const grt_addr_t ka = resolve_tensor_addr(dev, key);
  const grt_addr_t pa = resolve_tensor_addr(dev, positions);
  const grt_addr_t csa = resolve_tensor_addr(dev, cos_sin_cache);
  const grt_addr_t qoa = resolve_tensor_addr(dev, query_out);
  const grt_addr_t koa = resolve_tensor_addr(dev, key_out);
  gaudirt::ops::rotary_pos(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(qa), gaudirt::capi::to_addr_ref(ka),
      gaudirt::capi::to_addr_ref(pa), gaudirt::capi::to_addr_ref(csa),
      gaudirt::capi::to_addr_ref(qoa), gaudirt::capi::to_addr_ref(koa),
      T, Hq, Hkv, D, rd, max_pos, is_neox);
  track_op(ctx,
           {{qa, tensor_nbytes(query)}, {ka, tensor_nbytes(key)},
            {pa, tensor_nbytes(positions)}, {csa, tensor_nbytes(cos_sin_cache)}},
           {{qoa, tensor_nbytes(query_out)}, {koa, tensor_nbytes(key_out)}});
}

void rotary_pos_inplace_impl(at::Tensor& query, at::Tensor& key,
                             const at::Tensor& positions, const at::Tensor& cos_sin_cache,
                             bool is_neox) {
  rotary_pos_out_impl(query, key, positions, cos_sin_cache, query, key, is_neox);
}

at::Tensor& swiglu_out_impl(const at::Tensor& gate_up, at::Tensor& out) {
  const int dev = require_gaudi_device(gate_up, "swiglu gate_up");
  require_gaudi_device(out, "swiglu out", dev);
  TORCH_CHECK(gate_up.is_contiguous() && out.is_contiguous(), "gaudi::swiglu: contiguous required");
  const uint32_t inter_dim = static_cast<uint32_t>(out.size(-1));
  TORCH_CHECK(inter_dim > 0u && gate_up.size(-1) == 2 * inter_dim &&
                  gate_up.numel() == 2 * out.numel(),
              "gaudi::swiglu: shape mismatch");
  const uint32_t rows = static_cast<uint32_t>(out.numel() / inter_dim);
  const auto dt = to_gaudirt_dtype(out.scalar_type(), "gaudi::swiglu");

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t gua = resolve_tensor_addr(dev, gate_up);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);
  gaudirt::ops::swiglu(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(gua), gaudirt::capi::to_addr_ref(oa),
      rows, inter_dim, dt);
  track_op(ctx, {{gua, tensor_nbytes(gate_up)}}, {{oa, tensor_nbytes(out)}});
  return out;
}

at::Tensor& gated_mul_add_out_impl(const at::Tensor& x, const at::Tensor& gate, at::Tensor& out,
                                   const std::optional<at::Tensor>& residual_opt,
                                   bool sigmoid_gate, bool gate_is_row_scalar) {
  const int dev = require_gaudi_device(x, "gated_mul_add x");
  require_gaudi_device(gate, "gated_mul_add gate", dev);
  require_gaudi_device(out, "gated_mul_add out", dev);
  TORCH_CHECK(x.is_contiguous() && gate.is_contiguous() && out.is_contiguous(),
              "gaudi::gated_mul_add: contiguous required");
  const uint32_t cols = static_cast<uint32_t>(x.size(-1));
  TORCH_CHECK(cols > 0u && (x.numel() % cols) == 0 && out.numel() == x.numel(),
              "gaudi::gated_mul_add: shape mismatch");
  const uint32_t rows = static_cast<uint32_t>(x.numel() / cols);
  TORCH_CHECK(gate.numel() == (gate_is_row_scalar ? static_cast<int64_t>(rows) : x.numel()),
              "gaudi::gated_mul_add: gate size mismatch");

  grt_context_t* ctx = get_context(dev);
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
  const auto dt = to_gaudirt_dtype(x.scalar_type(), "gaudi::gated_mul_add");
  const auto gdt = to_gaudirt_dtype(gate.scalar_type(), "gaudi::gated_mul_add");
  gaudirt::ops::gated_mul_add(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(xa), gaudirt::capi::to_addr_ref(ga),
      gaudirt::capi::to_addr_ref(ra), gaudirt::capi::to_addr_ref(oa),
      rows, cols, sigmoid_gate, gate_is_row_scalar, dt, gdt);
  track_op(ctx, {{xa, tensor_nbytes(x)}, {ga, tensor_nbytes(gate)}, {ra, rnb}},
           {{oa, tensor_nbytes(out)}});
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

  gaudirt::ops::CausalConv1dConfig ccfg{};
  ccfg.dim = static_cast<uint32_t>(x.size(1));
  ccfg.width = static_cast<uint32_t>(weight.size(0));
  ccfg.state_len = static_cast<uint32_t>(conv_state.size(1));
  ccfg.num_slots = static_cast<uint32_t>(conv_state.size(0));
  ccfg.apply_silu = apply_silu;
  ccfg.pad_slot_id = static_cast<int32_t>(pad_slot_id);
  ccfg.weight_dtype = to_gaudirt_dtype(weight.scalar_type(), "causal_conv1d_prefill");

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t wa = resolve_tensor_addr(dev, weight);
  grt_addr_t ba{0ull, 0ull, 0u, 0ll};
  size_t bnb = 0u;
  if (bias_opt.has_value() && bias_opt->defined()) {
    require_gaudi_device(*bias_opt, "causal_conv1d_prefill bias", dev);
    ba = resolve_tensor_addr(dev, *bias_opt);
    bnb = tensor_nbytes(*bias_opt);
  }
  const grt_addr_t qsla = resolve_tensor_addr(dev, query_start_loc);
  const grt_addr_t cia = resolve_tensor_addr(dev, cache_indices);
  const grt_addr_t hisa = resolve_tensor_addr(dev, has_initial_state);
  const grt_addr_t sta = resolve_tensor_addr(dev, conv_state);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  gaudirt::ops::causal_conv1d_prefill(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), ccfg,
      gaudirt::capi::to_addr_ref(xa), gaudirt::capi::to_addr_ref(wa), gaudirt::capi::to_addr_ref(ba),
      gaudirt::capi::to_addr_ref(qsla), gaudirt::capi::to_addr_ref(cia), gaudirt::capi::to_addr_ref(hisa),
      gaudirt::capi::to_addr_ref(sta), gaudirt::capi::to_addr_ref(oa),
      static_cast<uint32_t>(x.size(0)), static_cast<uint32_t>(cache_indices.size(0)));
  track_op(ctx,
           {{xa, tensor_nbytes(x)}, {wa, tensor_nbytes(weight)}, {ba, bnb},
            {qsla, tensor_nbytes(query_start_loc)}, {cia, tensor_nbytes(cache_indices)},
            {hisa, tensor_nbytes(has_initial_state)}},
           {{sta, tensor_nbytes(conv_state)}, {oa, tensor_nbytes(out)}});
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

  gaudirt::ops::CausalConv1dConfig ccfg{};
  ccfg.dim = static_cast<uint32_t>(x.size(1));
  ccfg.width = static_cast<uint32_t>(weight.size(0));
  ccfg.state_len = static_cast<uint32_t>(conv_state.size(1));
  ccfg.num_slots = static_cast<uint32_t>(conv_state.size(0));
  ccfg.apply_silu = apply_silu;
  ccfg.pad_slot_id = static_cast<int32_t>(pad_slot_id);
  ccfg.weight_dtype = to_gaudirt_dtype(weight.scalar_type(), "causal_conv1d_update");

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t xa = resolve_tensor_addr(dev, x);
  const grt_addr_t wa = resolve_tensor_addr(dev, weight);
  grt_addr_t ba{0ull, 0ull, 0u, 0ll};
  size_t bnb = 0u;
  if (bias_opt.has_value() && bias_opt->defined()) {
    require_gaudi_device(*bias_opt, "causal_conv1d_update bias", dev);
    ba = resolve_tensor_addr(dev, *bias_opt);
    bnb = tensor_nbytes(*bias_opt);
  }
  const grt_addr_t sia = resolve_tensor_addr(dev, state_indices);
  const grt_addr_t sta = resolve_tensor_addr(dev, conv_state);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  gaudirt::ops::causal_conv1d_update(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), ccfg,
      gaudirt::capi::to_addr_ref(xa), gaudirt::capi::to_addr_ref(wa), gaudirt::capi::to_addr_ref(ba),
      gaudirt::capi::to_addr_ref(sia), gaudirt::capi::to_addr_ref(sta), gaudirt::capi::to_addr_ref(oa),
      static_cast<uint32_t>(x.size(0)));
  track_op(ctx,
           {{xa, tensor_nbytes(x)}, {wa, tensor_nbytes(weight)}, {ba, bnb},
            {sia, tensor_nbytes(state_indices)}},
           {{sta, tensor_nbytes(conv_state)}, {oa, tensor_nbytes(out)}});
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

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t ara = resolve_tensor_addr(dev, a_raw);
  const grt_addr_t bra = resolve_tensor_addr(dev, b_raw);
  const grt_addr_t ala = resolve_tensor_addr(dev, a_log);
  const grt_addr_t dta = resolve_tensor_addr(dev, dt_bias);
  const grt_addr_t ga = resolve_tensor_addr(dev, out_log_decay);
  const grt_addr_t bea = resolve_tensor_addr(dev, out_beta);
  gaudirt::ops::delta_rule_prepare_gates(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(ara), gaudirt::capi::to_addr_ref(bra),
      gaudirt::capi::to_addr_ref(ala), gaudirt::capi::to_addr_ref(dta),
      gaudirt::capi::to_addr_ref(ga), gaudirt::capi::to_addr_ref(bea),
      static_cast<uint32_t>(a_raw.size(0)), static_cast<uint32_t>(a_raw.size(1)),
      to_gaudirt_dtype(a_raw.scalar_type(), "delta_rule_prepare_gates"),
      to_gaudirt_dtype(a_log.scalar_type(), "delta_rule_prepare_gates"));
  track_op(ctx,
           {{ara, tensor_nbytes(a_raw)}, {bra, tensor_nbytes(b_raw)},
            {ala, tensor_nbytes(a_log)}, {dta, tensor_nbytes(dt_bias)}},
           {{ga, tensor_nbytes(out_log_decay)}, {bea, tensor_nbytes(out_beta)}});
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

  gaudirt::ops::DeltaRuleConfig dcfg{};
  dcfg.num_k_heads = static_cast<uint32_t>(q.size(1));
  dcfg.num_v_heads = static_cast<uint32_t>(v.size(1));
  dcfg.head_k_dim = static_cast<uint32_t>(q.size(2));
  dcfg.head_v_dim = static_cast<uint32_t>(v.size(2));
  dcfg.num_slots = static_cast<uint32_t>(ssm_state.size(0));
  dcfg.decay_mode = parse_decay_mode(decay_mode);
  dcfg.state_dtype = to_gaudirt_dtype(ssm_state.scalar_type(), "delta_rule");
  dcfg.l2_norm_qk = l2_norm_qk;
  if (q_scale_opt.has_value()) dcfg.q_scale = static_cast<float>(*q_scale_opt);
  dcfg.pad_slot_id = static_cast<int32_t>(pad_slot_id);

  const uint32_t T = static_cast<uint32_t>(q.size(0));
  const uint32_t B = static_cast<uint32_t>(cache_indices.size(0));

  grt_context_t* ctx = get_context(dev);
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
  if (use_wy) {
    auto& sram = gaudirt::capi::sram_arena(ctx);
    const auto plan = gaudirt::ops::DeltaRulePlan::plan(dcfg, T, B, sram.remaining());
    gaudirt::ops::delta_rule_prefill_wy(
        gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), sram, plan,
        gaudirt::capi::to_addr_ref(qa), gaudirt::capi::to_addr_ref(ka), gaudirt::capi::to_addr_ref(va),
        gaudirt::capi::to_addr_ref(ga), gaudirt::capi::to_addr_ref(ba),
        gaudirt::capi::to_addr_ref(qsla), gaudirt::capi::to_addr_ref(cia), gaudirt::capi::to_addr_ref(hisa),
        gaudirt::capi::to_addr_ref(sta), gaudirt::capi::to_addr_ref(oa));
    sram_bytes = plan.sram_workspace_bytes;
  } else {
    gaudirt::ops::delta_rule_recurrent(
        gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), dcfg,
        gaudirt::capi::to_addr_ref(qa), gaudirt::capi::to_addr_ref(ka), gaudirt::capi::to_addr_ref(va),
        gaudirt::capi::to_addr_ref(ga), gaudirt::capi::to_addr_ref(ba),
        gaudirt::capi::to_addr_ref(qsla), gaudirt::capi::to_addr_ref(cia), gaudirt::capi::to_addr_ref(hisa),
        gaudirt::capi::to_addr_ref(sta), gaudirt::capi::to_addr_ref(oa), T, B);
  }
  track_op(ctx,
           {{qa, tensor_nbytes(q)}, {ka, tensor_nbytes(k)}, {va, tensor_nbytes(v)},
            {ga, tensor_nbytes(log_decay)}, {ba, tensor_nbytes(beta)},
            {qsla, tensor_nbytes(query_start_loc)}, {cia, tensor_nbytes(cache_indices)},
            {hisa, tensor_nbytes(has_initial_state)}},
           {{sta, tensor_nbytes(ssm_state)}, {oa, tensor_nbytes(out)}},
           sram_bytes);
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

  gaudirt::ops::MoeConfig mcfg{};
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
  mcfg.out_dtype = to_gaudirt_dtype(out.scalar_type(), "moe_block");

  grt_context_t* ctx = get_context(dev);
  auto& sram = gaudirt::capi::sram_arena(ctx);
  const size_t aligned_used = (sram.used() + 255u) & ~size_t(255u);
  const size_t aligned_rem = (aligned_used <= sram.capacity()) ? (sram.capacity() - aligned_used) : 0u;
  const auto plan = gaudirt::ops::MoePlan::plan(mcfg, aligned_rem);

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

  gaudirt::ops::moe_block(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), sram, plan,
      gaudirt::capi::to_addr_ref(xa),
      gaudirt::capi::to_addr_ref(wra), gaudirt::capi::to_addr_ref(cba),
      gaudirt::capi::to_addr_ref(w13a), gaudirt::capi::to_addr_ref(w13sa),
      gaudirt::capi::to_addr_ref(w2a), gaudirt::capi::to_addr_ref(w2sa),
      gaudirt::capi::to_addr_ref(resa), gaudirt::capi::to_addr_ref(oa),
      gaudirt::capi::to_addr_ref(wsa));

  track_op(ctx,
           {{xa, tensor_nbytes(x)}, {wra, tensor_nbytes(w_router)}, {cba, cb_nb},
            {w13a, tensor_nbytes(w13)}, {w13sa, w13s_nb},
            {w2a, tensor_nbytes(w2)}, {w2sa, w2s_nb}, {resa, res_nb}},
           {{oa, tensor_nbytes(out)}, {wsa, plan.fits_in_sram ? 0u : plan.workspace_bytes}},
           plan.sram_workspace_bytes);
  return out;
}

gaudirt::ops::KvLayout parse_kv_layout(const std::string& s, const char* op_name) {
  const std::string k = lower_str(s);
  if (k == "nhd") return gaudirt::ops::KvLayout::NHD;
  if (k == "hnd") return gaudirt::ops::KvLayout::HND;
  TORCH_CHECK(false, op_name, ": kv_layout must be 'nhd' or 'hnd', got '", s, "'");
}

void kv_store_inplace_impl(const at::Tensor& key, const at::Tensor& value,
                           const at::Tensor& slots,
                           at::Tensor& k_cache, at::Tensor& v_cache,
                           const std::string& kv_layout) {
  const int dev = require_gaudi_device(key, "kv_store_inplace key");
  require_gaudi_device(value, "kv_store_inplace value", dev);
  require_gaudi_device(slots, "kv_store_inplace slots", dev);
  require_gaudi_device(k_cache, "kv_store_inplace k_cache", dev);
  require_gaudi_device(v_cache, "kv_store_inplace v_cache", dev);
  TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes() && slots.dim() == 1 &&
                  k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes(),
              "gaudi::kv_store_inplace_: invalid tensor dimensions");
  TORCH_CHECK(key.is_contiguous() && value.is_contiguous() && slots.is_contiguous() &&
                  k_cache.is_contiguous() && v_cache.is_contiguous(),
              "gaudi::kv_store_inplace_: contiguous tensors required");
  TORCH_CHECK(key.scalar_type() == at::kBFloat16 && value.scalar_type() == at::kBFloat16 &&
                  k_cache.scalar_type() == at::kBFloat16 && v_cache.scalar_type() == at::kBFloat16 &&
                  slots.scalar_type() == at::kInt,
              "gaudi::kv_store_inplace_: expected BF16 key/value/cache and INT32 slots");
  const uint32_t nnz = static_cast<uint32_t>(key.size(0));
  if (nnz == 0u) return;
  TORCH_CHECK(static_cast<uint32_t>(slots.size(0)) == nnz,
              "gaudi::kv_store_inplace_: slots length mismatch");
  const auto lay = parse_kv_layout(kv_layout, "gaudi::kv_store_inplace_");
  const uint32_t num_kv_heads = static_cast<uint32_t>(key.size(1));
  const uint32_t head_dim = static_cast<uint32_t>(key.size(2));
  const uint32_t num_pages = static_cast<uint32_t>(k_cache.size(0));
  const uint32_t page_size = static_cast<uint32_t>(
      lay == gaudirt::ops::KvLayout::HND ? k_cache.size(2) : k_cache.size(1));
  const uint32_t cache_hkv = static_cast<uint32_t>(
      lay == gaudirt::ops::KvLayout::HND ? k_cache.size(1) : k_cache.size(2));
  TORCH_CHECK(cache_hkv == num_kv_heads && static_cast<uint32_t>(k_cache.size(3)) == head_dim,
              "gaudi::kv_store_inplace_: cache head/dim mismatch");
  const uint64_t max_slots64 = static_cast<uint64_t>(num_pages) * page_size;
  TORCH_CHECK(max_slots64 <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
              "gaudi::kv_store_inplace_: max_slots exceeds INT32_MAX");

  grt_context_t* ctx = get_context(dev);
  const grt_addr_t ka = resolve_tensor_addr(dev, key);
  const grt_addr_t va = resolve_tensor_addr(dev, value);
  const grt_addr_t sa = resolve_tensor_addr(dev, slots);
  const grt_addr_t kca = resolve_tensor_addr(dev, k_cache);
  const grt_addr_t vca = resolve_tensor_addr(dev, v_cache);

  gaudirt::ops::kv_store_inplace(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx),
      gaudirt::capi::to_addr_ref(ka), gaudirt::capi::to_addr_ref(va),
      gaudirt::capi::to_addr_ref(sa), gaudirt::capi::to_addr_ref(kca),
      gaudirt::capi::to_addr_ref(vca),
      nnz, num_kv_heads, head_dim, static_cast<uint32_t>(max_slots64), lay, page_size);

  track_op(ctx,
           {{ka, tensor_nbytes(key)}, {va, tensor_nbytes(value)}, {sa, tensor_nbytes(slots)}},
           {{kca, tensor_nbytes(k_cache)}, {vca, tensor_nbytes(v_cache)}});
}

at::Tensor& paged_attention_dynamic_out_impl(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    const at::Tensor& block_tables, const at::Tensor& seq_lens, at::Tensor& out,
    int64_t kv_bucket_len, const std::string& kv_layout, bool causal,
    int64_t window_left, double softcap, std::optional<double> sm_scale,
    int64_t tile_q, int64_t tile_k, bool derive_q_start, int64_t q_start_offset) {
  const int dev = require_gaudi_device(q, "paged_attention_dynamic q");
  require_gaudi_device(k_cache, "paged_attention_dynamic k_cache", dev);
  require_gaudi_device(v_cache, "paged_attention_dynamic v_cache", dev);
  require_gaudi_device(block_tables, "paged_attention_dynamic block_tables", dev);
  require_gaudi_device(seq_lens, "paged_attention_dynamic seq_lens", dev);
  require_gaudi_device(out, "paged_attention_dynamic out", dev);

  TORCH_CHECK(q.dim() == 3 && out.sizes() == q.sizes() &&
                  k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes() &&
                  block_tables.dim() == 2 && seq_lens.dim() == 1,
              "gaudi::paged_attention_dynamic_out: invalid tensor dimensions");
  TORCH_CHECK(q.is_contiguous() && out.is_contiguous() &&
                  k_cache.is_contiguous() && v_cache.is_contiguous() &&
                  block_tables.is_contiguous() && seq_lens.is_contiguous(),
              "gaudi::paged_attention_dynamic_out: contiguous tensors required");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
                  k_cache.scalar_type() == at::kBFloat16 && v_cache.scalar_type() == at::kBFloat16 &&
                  block_tables.scalar_type() == at::kInt && seq_lens.scalar_type() == at::kInt,
              "gaudi::paged_attention_dynamic_out: expected BF16 q/kv/out and INT32 block_tables/seq_lens");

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
  const auto lay = parse_kv_layout(kv_layout, "gaudi::paged_attention_dynamic_out");
  const uint32_t max_num_pages = static_cast<uint32_t>(k_cache.size(0));
  const uint32_t num_kv_heads = static_cast<uint32_t>(
      lay == gaudirt::ops::KvLayout::HND ? k_cache.size(1) : k_cache.size(2));
  const uint32_t page_size = static_cast<uint32_t>(
      lay == gaudirt::ops::KvLayout::HND ? k_cache.size(2) : k_cache.size(1));
  TORCH_CHECK(static_cast<uint32_t>(k_cache.size(3)) == head_dim,
              "gaudi::paged_attention_dynamic_out: head_dim mismatch");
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

  gaudirt::ops::AttentionConfig acfg{};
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
  acfg.q_layout = gaudirt::ops::KvLayout::NHD;
  acfg.kv_layout = lay;
  acfg.out_layout = gaudirt::ops::KvLayout::NHD;

  grt_context_t* ctx = get_context(dev);
  auto& sram = gaudirt::capi::sram_arena(ctx);
  const size_t rem_sram = sram.remaining();
  const size_t aligned_rem = (rem_sram >= 256u) ? (rem_sram & ~size_t{255u}) : 0u;
  const auto plan = gaudirt::ops::AttentionPlan::plan_auto(acfg, aligned_rem);

  const grt_addr_t qa = resolve_tensor_addr(dev, q);
  const grt_addr_t kca = resolve_tensor_addr(dev, k_cache);
  const grt_addr_t vca = resolve_tensor_addr(dev, v_cache);
  const grt_addr_t bta = resolve_tensor_addr(dev, block_tables);
  const grt_addr_t sla = resolve_tensor_addr(dev, seq_lens);
  const grt_addr_t oa = resolve_tensor_addr(dev, out);

  gaudirt::ops::paged_attention_dynamic_sram(
      gaudirt::capi::stream(ctx), gaudirt::capi::kernel_cache(ctx), sram,
      plan, batch_size,
      gaudirt::capi::to_addr_ref(qa),
      gaudirt::capi::to_addr_ref(kca), gaudirt::capi::to_addr_ref(vca),
      gaudirt::capi::to_addr_ref(bta), max_blocks,
      gaudirt::capi::to_addr_ref(sla),
      page_size, max_num_pages,
      gaudirt::capi::to_addr_ref(oa),
      derive_q_start);

  track_op(ctx,
           {{qa, tensor_nbytes(q)}, {kca, tensor_nbytes(k_cache)}, {vca, tensor_nbytes(v_cache)},
            {bta, tensor_nbytes(block_tables)}, {sla, tensor_nbytes(seq_lens)}},
           {{oa, tensor_nbytes(out)}},
           plan.sram_bytes_required);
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
at::Tensor& swiglu_out_meta(const at::Tensor&, at::Tensor& out) { return out; }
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
void kv_store_inplace_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                           at::Tensor&, at::Tensor&, const std::string&) {}
at::Tensor& paged_attention_dynamic_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, at::Tensor& out,
    int64_t, const std::string&, bool, int64_t, double, std::optional<double>,
    int64_t, int64_t, bool, int64_t) {
  return out;
}

}  // namespace

TORCH_LIBRARY(gaudi, m) {
  m.def("gemm_out(Tensor a, Tensor b, Tensor(c!) out, bool trans_b=False, bool accumulate=False) -> Tensor(c!)");
  m.def("edma_copy_2d_(Tensor(d!) dst, Tensor src, int row_bytes, int rows, int dst_stride=0, int src_stride=0, int dst_byte_offset=0, int src_byte_offset=0) -> Tensor(d!)");
  m.def("rms_norm_out(Tensor x, Tensor gamma, Tensor(o!) out, float eps=1e-6, float weight_offset=0.0) -> Tensor(o!)");
  m.def("rms_norm_(Tensor(x!) x, Tensor gamma, float eps=1e-6, float weight_offset=0.0) -> Tensor(x!)");
  m.def("fused_add_rms_norm_out(Tensor x, Tensor residual, Tensor gamma, Tensor(r!) residual_out, Tensor(n!) norm_out, float eps=1e-6, float weight_offset=0.0) -> ()");
  m.def("rms_norm_gated_out(Tensor x, Tensor gate, Tensor gamma, Tensor(o!) out, float eps=1e-6, bool sigmoid_gate=False, bool norm_before_gate=True) -> Tensor(o!)");
  m.def("rotary_pos_out(Tensor query, Tensor key, Tensor positions, Tensor cos_sin_cache, Tensor(qo!) query_out, Tensor(ko!) key_out, bool is_neox=True) -> ()");
  m.def("rotary_pos_(Tensor(q!) query, Tensor(k!) key, Tensor positions, Tensor cos_sin_cache, bool is_neox=True) -> ()");
  m.def("swiglu_out(Tensor gate_up, Tensor(o!) out) -> Tensor(o!)");
  m.def("gated_mul_add_out(Tensor x, Tensor gate, Tensor(o!) out, Tensor? residual=None, bool sigmoid_gate=True, bool gate_is_row_scalar=False) -> Tensor(o!)");
  m.def("causal_conv1d_prefill_out(Tensor x, Tensor weight, Tensor? bias, Tensor query_start_loc, Tensor cache_indices, Tensor has_initial_state, Tensor(s!) conv_state, Tensor(o!) out, bool apply_silu=True, int pad_slot_id=-1) -> Tensor(o!)");
  m.def("causal_conv1d_update_out(Tensor x, Tensor weight, Tensor? bias, Tensor state_indices, Tensor(s!) conv_state, Tensor(o!) out, bool apply_silu=True, int pad_slot_id=-1) -> Tensor(o!)");
  m.def("delta_rule_prepare_gates_out(Tensor a_raw, Tensor b_raw, Tensor a_log, Tensor dt_bias, Tensor(g!) out_log_decay, Tensor(b!) out_beta) -> ()");
  m.def("delta_rule_recurrent_out(Tensor q, Tensor k, Tensor v, Tensor log_decay, Tensor beta, Tensor query_start_loc, Tensor cache_indices, Tensor has_initial_state, Tensor(s!) ssm_state, Tensor(o!) out, str decay_mode='scalar', bool l2_norm_qk=True, float? q_scale=None, int pad_slot_id=-1) -> Tensor(o!)");
  m.def("delta_rule_prefill_wy_out(Tensor q, Tensor k, Tensor v, Tensor log_decay, Tensor beta, Tensor query_start_loc, Tensor cache_indices, Tensor has_initial_state, Tensor(s!) ssm_state, Tensor(o!) out, bool l2_norm_qk=True, float? q_scale=None, int pad_slot_id=-1) -> Tensor(o!)");
  m.def("moe_block_out(Tensor x, Tensor w_router, Tensor w13, Tensor w2, Tensor(o!) out, int top_k, Tensor? correction_bias=None, Tensor? w13_scale=None, Tensor? w2_scale=None, Tensor? residual=None, Tensor? hbm_workspace=None, int local_begin=0, int local_experts=0, str quant_mode='bf16', str scoring_mode='softmax', str act_mode='silu', str exec_mode='auto', int mme_capacity=0, bool renormalize=True, float routed_scale=1.0, float clamp_limit=0.0) -> Tensor(o!)");
  m.def("kv_store_inplace_(Tensor key, Tensor value, Tensor slots, Tensor(k!) k_cache, Tensor(v!) v_cache, str kv_layout='nhd') -> ()");
  m.def("paged_attention_dynamic_out(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_tables, Tensor seq_lens, Tensor(o!) out, int kv_bucket_len=0, str kv_layout='nhd', bool causal=True, int window_left=-1, float softcap=0.0, float? sm_scale=None, int tile_q=0, int tile_k=0, bool derive_q_start=True, int q_start_offset=0) -> Tensor(o!)");
}

#if TORCH_GAUDIRT_WITH_DEVICE
TORCH_LIBRARY_IMPL(gaudi, PrivateUse1, m) {
  m.impl("gemm_out", TORCH_FN(gemm_out_impl));
  m.impl("edma_copy_2d_", TORCH_FN(edma_copy_2d_impl));
  m.impl("rms_norm_out", TORCH_FN(rms_norm_out_impl));
  m.impl("rms_norm_", TORCH_FN(rms_norm_inplace_impl));
  m.impl("fused_add_rms_norm_out", TORCH_FN(fused_add_rms_norm_out_impl));
  m.impl("rms_norm_gated_out", TORCH_FN(rms_norm_gated_out_impl));
  m.impl("rotary_pos_out", TORCH_FN(rotary_pos_out_impl));
  m.impl("rotary_pos_", TORCH_FN(rotary_pos_inplace_impl));
  m.impl("swiglu_out", TORCH_FN(swiglu_out_impl));
  m.impl("gated_mul_add_out", TORCH_FN(gated_mul_add_out_impl));
  m.impl("causal_conv1d_prefill_out", TORCH_FN(causal_conv1d_prefill_out_impl));
  m.impl("causal_conv1d_update_out", TORCH_FN(causal_conv1d_update_out_impl));
  m.impl("delta_rule_prepare_gates_out", TORCH_FN(delta_rule_prepare_gates_out_impl));
  m.impl("delta_rule_recurrent_out", TORCH_FN(delta_rule_recurrent_out_impl));
  m.impl("delta_rule_prefill_wy_out", TORCH_FN(delta_rule_prefill_wy_out_impl));
  m.impl("moe_block_out", TORCH_FN(moe_block_out_impl));
  m.impl("kv_store_inplace_", TORCH_FN(kv_store_inplace_impl));
  m.impl("paged_attention_dynamic_out", TORCH_FN(paged_attention_dynamic_out_impl));
}
#endif  // TORCH_GAUDIRT_WITH_DEVICE

TORCH_LIBRARY_IMPL(gaudi, Meta, m) {
  m.impl("gemm_out", TORCH_FN(gemm_out_meta));
  m.impl("edma_copy_2d_", TORCH_FN(edma_copy_2d_meta));
  m.impl("rms_norm_out", TORCH_FN(rms_norm_out_meta));
  m.impl("rms_norm_", TORCH_FN(rms_norm_inplace_meta));
  m.impl("fused_add_rms_norm_out", TORCH_FN(fused_add_rms_norm_out_meta));
  m.impl("rms_norm_gated_out", TORCH_FN(rms_norm_gated_out_meta));
  m.impl("rotary_pos_out", TORCH_FN(rotary_pos_out_meta));
  m.impl("rotary_pos_", TORCH_FN(rotary_pos_inplace_meta));
  m.impl("swiglu_out", TORCH_FN(swiglu_out_meta));
  m.impl("gated_mul_add_out", TORCH_FN(gated_mul_add_out_meta));
  m.impl("causal_conv1d_prefill_out", TORCH_FN(causal_conv1d_prefill_out_meta));
  m.impl("causal_conv1d_update_out", TORCH_FN(causal_conv1d_update_out_meta));
  m.impl("delta_rule_prepare_gates_out", TORCH_FN(delta_rule_prepare_gates_out_meta));
  m.impl("delta_rule_recurrent_out", TORCH_FN(delta_rule_recurrent_out_meta));
  m.impl("delta_rule_prefill_wy_out", TORCH_FN(delta_rule_prefill_wy_out_meta));
  m.impl("moe_block_out", TORCH_FN(moe_block_out_meta));
  m.impl("kv_store_inplace_", TORCH_FN(kv_store_inplace_meta));
  m.impl("paged_attention_dynamic_out", TORCH_FN(paged_attention_dynamic_out_meta));
}

}  // namespace torch_gaudirt
