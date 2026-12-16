// SPDX-License-Identifier: Apache-2.0
// Header-only pure C11 ABI convenience wrapper for GaudiRT's declarative 0-LUT VLIW
// codegen builders (`grt_codegen_build` / `grt_codegen_launch` from `gaudirt/c_ops.h`).
// Imports ZERO C++ symbols from GaudiRT.
#pragma once

#include "gaudirt/c_ops.h"
#include "gaudi_runtime.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torch_gaudirt {

struct GrtCodegenSpecDeleter {
  void operator()(grt_codegen_spec_t* p) const noexcept {
    if (p) grt_codegen_spec_destroy(p);
  }
};
using CodegenSpecHandle = std::unique_ptr<grt_codegen_spec_t, GrtCodegenSpecDeleter>;

struct CgVal {
  enum class Kind : uint8_t { InputVal = 0, Srf = 1, Op = 2 };
  Kind kind = Kind::InputVal;
  int32_t idx = -1;
};

class CodegenBuilderBase {
 public:
  CodegenBuilderBase(std::string name, bool is_row_reduce)
      : name_(std::move(name)), is_row_reduce_(is_row_reduce) {}

  CgVal input(uint32_t dt, uint32_t bcast = GRT_CG_FULL_2D) {
    inputs_.push_back(grt_codegen_input_t{dt, bcast});
    const int32_t id = next_input_val_++;
    return CgVal{CgVal::Kind::InputVal, id};
  }

  std::pair<CgVal, CgVal> input_split_pair(uint32_t dt) {
    inputs_.push_back(grt_codegen_input_t{dt, GRT_CG_SPLIT_PAIR});
    const int32_t id0 = next_input_val_++;
    const int32_t id1 = next_input_val_++;
    return {CgVal{CgVal::Kind::InputVal, id0}, CgVal{CgVal::Kind::InputVal, id1}};
  }

  CgVal scalar_f32() {
    const int32_t id = static_cast<int32_t>(num_srfs_++);
    return CgVal{CgVal::Kind::Srf, id};
  }

  CgVal constant(float v) { return emit(GRT_CG_CONST, {}, {}, {}, v, 0); }
  CgVal add(CgVal a, CgVal b) { return emit(GRT_CG_ADD, a, b); }
  CgVal sub(CgVal a, CgVal b) { return emit(GRT_CG_SUB, a, b); }
  CgVal mul(CgVal a, CgVal b) { return emit(GRT_CG_MUL, a, b); }
  CgVal div(CgVal a, CgVal b) { return emit(GRT_CG_DIV, a, b); }
  CgVal min(CgVal a, CgVal b) { return emit(GRT_CG_MIN, a, b); }
  CgVal max(CgVal a, CgVal b) { return emit(GRT_CG_MAX, a, b); }
  CgVal neg(CgVal a) { return emit(GRT_CG_NEG, a); }
  CgVal abs(CgVal a) { return emit(GRT_CG_ABS, a); }
  CgVal exp(CgVal a) { return emit(GRT_CG_EXP, a); }
  CgVal log(CgVal a) { return emit(GRT_CG_LOG, a); }
  CgVal rcp(CgVal a) { return emit(GRT_CG_RCP, a); }
  CgVal rsqrt(CgVal a) { return emit(GRT_CG_RSQRT, a); }
  CgVal sqrt(CgVal a) { return emit(GRT_CG_SQRT, a); }
  CgVal sigmoid(CgVal a) { return emit(GRT_CG_SIGMOID, a); }
  CgVal tanh(CgVal a) { return emit(GRT_CG_TANH, a); }
  CgVal silu(CgVal a) { return emit(GRT_CG_SILU, a); }
  CgVal gelu_tanh(CgVal a) { return emit(GRT_CG_GELU_TANH, a); }
  CgVal gelu_erf(CgVal a) { return emit(GRT_CG_GELU_ERF, a); }
  CgVal relu(CgVal a) { return emit(GRT_CG_RELU, a); }
  CgVal softplus(CgVal a) { return emit(GRT_CG_SOFTPLUS, a); }
  CgVal sin(CgVal a) { return emit(GRT_CG_SIN, a); }
  CgVal cos(CgVal a) { return emit(GRT_CG_COS, a); }
  CgVal clamp(CgVal a, CgVal lo, CgVal hi) { return emit(GRT_CG_CLAMP, a, lo, hi); }
  CgVal cmp_eq(CgVal a, CgVal b) { return emit(GRT_CG_CMP_EQ, a, b); }
  CgVal cmp_ne(CgVal a, CgVal b) { return emit(GRT_CG_CMP_NE, a, b); }
  CgVal cmp_lt(CgVal a, CgVal b) { return emit(GRT_CG_CMP_LT, a, b); }
  CgVal cmp_le(CgVal a, CgVal b) { return emit(GRT_CG_CMP_LE, a, b); }
  CgVal cmp_gt(CgVal a, CgVal b) { return emit(GRT_CG_CMP_GT, a, b); }
  CgVal cmp_ge(CgVal a, CgVal b) { return emit(GRT_CG_CMP_GE, a, b); }
  CgVal where(CgVal cond, CgVal a, CgVal b) { return emit(GRT_CG_WHERE, cond, a, b); }
  CgVal cast(CgVal a, uint32_t dt) { return emit(GRT_CG_CAST, a, {}, {}, 0.0f, static_cast<int32_t>(dt)); }

  CodegenSpecHandle build(bool verify_vliw = false) const {
    const int32_t srf_base = next_input_val_;
    const int32_t op_base = next_input_val_ + static_cast<int32_t>(num_srfs_);
    auto resolve = [&](CgVal v) -> int32_t {
      if (v.idx < 0) return -1;
      switch (v.kind) {
        case CgVal::Kind::InputVal: return v.idx;
        case CgVal::Kind::Srf:      return srf_base + v.idx;
        case CgVal::Kind::Op:       return op_base + v.idx;
      }
      return -1;
    };

    std::vector<grt_codegen_op_t> flat_ops;
    flat_ops.reserve(ops_.size());
    for (const auto& op : ops_) {
      flat_ops.push_back(grt_codegen_op_t{
          op.kind, resolve(op.a), resolve(op.b), resolve(op.c), op.imm_f32, op.imm_i32});
    }
    std::vector<grt_codegen_output_t> flat_outs;
    flat_outs.reserve(outputs_.size());
    for (const auto& o : outputs_) {
      flat_outs.push_back(grt_codegen_output_t{resolve(o.val), o.dtype, o.is_row_scalar});
    }

    grt_codegen_spec_t* raw = nullptr;
    check_grt(grt_codegen_build(
                  name_.c_str(),
                  is_row_reduce_ ? 1u : 0u,
                  inputs_.empty() ? nullptr : inputs_.data(),
                  inputs_.size(),
                  num_srfs_,
                  flat_ops.empty() ? nullptr : flat_ops.data(),
                  flat_ops.size(),
                  flat_outs.data(),
                  flat_outs.size(),
                  verify_vliw ? 1u : 0u,
                  &raw),
              "grt_codegen_build");
    return CodegenSpecHandle(raw);
  }

 protected:
  struct PendingOp {
    uint32_t kind = 0;
    CgVal a{};
    CgVal b{};
    CgVal c{};
    float imm_f32 = 0.0f;
    int32_t imm_i32 = 0;
  };
  struct PendingOutput {
    CgVal val{};
    uint32_t dtype = GRT_DTYPE_BF16;
    uint32_t is_row_scalar = 0u;
  };

  CgVal emit(uint32_t kind,
             CgVal a = {},
             CgVal b = {},
             CgVal c = {},
             float imm_f32 = 0.0f,
             int32_t imm_i32 = 0) {
    const int32_t id = static_cast<int32_t>(ops_.size());
    ops_.push_back(PendingOp{kind, a, b, c, imm_f32, imm_i32});
    return CgVal{CgVal::Kind::Op, id};
  }

  std::string name_;
  bool is_row_reduce_ = false;
  int32_t next_input_val_ = 0;
  uint32_t num_srfs_ = 0;
  std::vector<grt_codegen_input_t> inputs_;
  std::vector<PendingOp> ops_;
  std::vector<PendingOutput> outputs_;
};

class PointwiseBuilderC : public CodegenBuilderBase {
 public:
  explicit PointwiseBuilderC(std::string name)
      : CodegenBuilderBase(std::move(name), false) {}

  void output(CgVal v, uint32_t dt) {
    outputs_.push_back(PendingOutput{v, dt, 0u});
  }
};

class RowReduceBuilderC : public CodegenBuilderBase {
 public:
  explicit RowReduceBuilderC(std::string name)
      : CodegenBuilderBase(std::move(name), true) {}

  CgVal cols_f32() { return emit(GRT_CG_COLS_F32); }
  CgVal inv_cols() { return emit(GRT_CG_INV_COLS); }
  CgVal reduce_sum(CgVal a) { return emit(GRT_CG_REDUCE_SUM, a); }
  CgVal reduce_sum_sq(CgVal a) { return emit(GRT_CG_REDUCE_SUM_SQ, a); }
  CgVal reduce_max(CgVal a) { return emit(GRT_CG_REDUCE_MAX, a); }
  CgVal reduce_min(CgVal a) { return emit(GRT_CG_REDUCE_MIN, a); }
  CgVal reduce_absmax(CgVal a) { return emit(GRT_CG_REDUCE_ABSMAX, a); }

  void output_2d(CgVal v, uint32_t dt) {
    outputs_.push_back(PendingOutput{v, dt, 0u});
  }
  void output_row_scalar(CgVal v, uint32_t dt) {
    outputs_.push_back(PendingOutput{v, dt, 1u});
  }
};

inline void launch_codegen_c(grt_context_t* ctx,
                             const grt_codegen_spec_t* spec,
                             const std::vector<grt_addr_t>& ins,
                             const std::vector<grt_addr_t>& outs,
                             uint32_t rows,
                             uint32_t cols,
                             const std::vector<float>& srfs = {}) {
  check_grt(grt_codegen_launch(
                ctx, spec,
                ins.empty() ? nullptr : ins.data(), ins.size(),
                outs.empty() ? nullptr : outs.data(), outs.size(),
                rows, cols,
                srfs.empty() ? nullptr : srfs.data(), srfs.size()),
            "grt_codegen_launch");
}

}  // namespace torch_gaudirt
