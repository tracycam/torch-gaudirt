// SPDX-License-Identifier: Apache-2.0
// Strongly-typed pybind11 bridge from FX-partitioned IR DAGs directly into GaudiRT's
// in-memory 0-LUT VLIW codegen compilers (PointwiseBuilder / RowReduceBuilder).
#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <torch/extension.h>

#if TORCH_GAUDIRT_WITH_DEVICE
#include "gaudi_runtime.hpp"
#endif

#include "gaudirt/ops/codegen.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace torch_gaudirt {

namespace {

enum class InputKind : uint8_t {
  Full2D = 0,
  RowVec = 1,
  ColVec = 2,
  SplitPair = 3,
};

struct ParsedDType {
  gaudirt::DType grt = gaudirt::DType::BF16;
  at::ScalarType torch_st = at::kBFloat16;
};

ParsedDType parse_dtype(const std::string& s) {
  if (s == "bf16") return {gaudirt::DType::BF16, at::kBFloat16};
  if (s == "fp16") return {gaudirt::DType::FP16, at::kHalf};
  if (s == "fp32") return {gaudirt::DType::FP32, at::kFloat};
  if (s == "fp8") return {gaudirt::DType::FP8_143, at::kFloat8_e4m3fn};
  if (s == "bool") return {gaudirt::DType::UINT8, at::kBool};
  if (s == "uint8") return {gaudirt::DType::UINT8, at::kByte};
  if (s == "int32") return {gaudirt::DType::INT32, at::kInt};
  throw std::invalid_argument("CodegenKernel: unsupported dtype '" + s + "'");
}

InputKind parse_input_kind(const std::string& s) {
  if (s == "full") return InputKind::Full2D;
  if (s == "row") return InputKind::RowVec;
  if (s == "col") return InputKind::ColVec;
  if (s == "split") return InputKind::SplitPair;
  throw std::invalid_argument("CodegenKernel: unsupported input kind '" + s + "'");
}

#if TORCH_GAUDIRT_WITH_DEVICE
template <typename Builder>
void emit_common_op(Builder& b,
                    const std::string& op,
                    int64_t a,
                    int64_t b_idx,
                    int64_t c,
                    float imm,
                    std::vector<gaudirt::ops::Val>& vals) {
  auto get = [&](int64_t idx) -> gaudirt::ops::Val {
    if (idx < 0 || static_cast<size_t>(idx) >= vals.size()) {
      throw std::invalid_argument("CodegenKernel: value index out of bounds for op '" + op + "'");
    }
    return vals[static_cast<size_t>(idx)];
  };

  if (op == "const") {
    vals.push_back(b.constant(imm));
  } else if (op == "add") {
    vals.push_back(b.add(get(a), get(b_idx)));
  } else if (op == "sub") {
    vals.push_back(b.sub(get(a), get(b_idx)));
  } else if (op == "mul") {
    vals.push_back(b.mul(get(a), get(b_idx)));
  } else if (op == "div") {
    vals.push_back(b.div(get(a), get(b_idx)));
  } else if (op == "min") {
    vals.push_back(b.min(get(a), get(b_idx)));
  } else if (op == "max") {
    vals.push_back(b.max(get(a), get(b_idx)));
  } else if (op == "neg") {
    vals.push_back(b.neg(get(a)));
  } else if (op == "abs") {
    vals.push_back(b.abs(get(a)));
  } else if (op == "exp") {
    vals.push_back(b.exp(get(a)));
  } else if (op == "log") {
    vals.push_back(b.log(get(a)));
  } else if (op == "rcp") {
    vals.push_back(b.rcp(get(a)));
  } else if (op == "rsqrt") {
    vals.push_back(b.rsqrt(get(a)));
  } else if (op == "sqrt") {
    vals.push_back(b.sqrt(get(a)));
  } else if (op == "sigmoid") {
    vals.push_back(b.sigmoid(get(a)));
  } else if (op == "tanh") {
    vals.push_back(b.tanh(get(a)));
  } else if (op == "silu") {
    vals.push_back(b.silu(get(a)));
  } else if (op == "gelu_tanh") {
    vals.push_back(b.gelu_tanh(get(a)));
  } else if (op == "gelu_erf") {
    vals.push_back(b.gelu_erf(get(a)));
  } else if (op == "relu") {
    vals.push_back(b.relu(get(a)));
  } else if (op == "softplus") {
    vals.push_back(b.softplus(get(a)));
  } else if (op == "sin") {
    vals.push_back(b.sin(get(a)));
  } else if (op == "cos") {
    vals.push_back(b.cos(get(a)));
  } else if (op == "clamp") {
    vals.push_back(b.clamp(get(a), get(b_idx), get(c)));
  } else if (op == "cmp_eq") {
    vals.push_back(b.cmp_eq(get(a), get(b_idx)));
  } else if (op == "cmp_ne") {
    vals.push_back(b.cmp_ne(get(a), get(b_idx)));
  } else if (op == "cmp_lt") {
    vals.push_back(b.cmp_lt(get(a), get(b_idx)));
  } else if (op == "cmp_le") {
    vals.push_back(b.cmp_le(get(a), get(b_idx)));
  } else if (op == "cmp_gt") {
    vals.push_back(b.cmp_gt(get(a), get(b_idx)));
  } else if (op == "cmp_ge") {
    vals.push_back(b.cmp_ge(get(a), get(b_idx)));
  } else if (op == "where") {
    vals.push_back(b.where(get(a), get(b_idx), get(c)));
  } else if (op == "cast_bf16") {
    vals.push_back(b.cast(get(a), gaudirt::DType::BF16));
  } else if (op == "cast_fp16") {
    vals.push_back(b.cast(get(a), gaudirt::DType::FP16));
  } else if (op == "cast_fp8") {
    vals.push_back(b.cast(get(a), gaudirt::DType::FP8_143));
  } else if (op == "cast_fp32") {
    vals.push_back(get(a));
  } else if (op == "cast_bool") {
    vals.push_back(b.cmp_ne(get(a), b.constant(0.0f)));
  } else {
    throw std::invalid_argument("CodegenKernel: unknown IR op '" + op + "'");
  }
}

template <typename Builder>
void add_inputs_and_srfs(
    Builder& b,
    const std::vector<std::pair<std::string, std::string>>& inputs,
    uint32_t num_srfs,
    std::vector<gaudirt::ops::Val>& vals) {
  for (const auto& [dt_s, kind_s] : inputs) {
    const auto pdt = parse_dtype(dt_s);
    const auto kind = parse_input_kind(kind_s);
    switch (kind) {
      case InputKind::Full2D:
        vals.push_back(b.input(pdt.grt, gaudirt::ops::Broadcast::Full2D));
        break;
      case InputKind::RowVec:
        vals.push_back(b.input(pdt.grt, gaudirt::ops::Broadcast::RowVec));
        break;
      case InputKind::ColVec:
        vals.push_back(b.input(pdt.grt, gaudirt::ops::Broadcast::ColVec));
        break;
      case InputKind::SplitPair: {
        auto [h0, h1] = b.input_split_pair(pdt.grt);
        vals.push_back(h0);
        vals.push_back(h1);
        break;
      }
    }
  }
  for (uint32_t i = 0u; i < num_srfs; ++i) {
    vals.push_back(b.scalar_f32());
  }
}
#endif

// Immutable compiled VLIW kernel handle owned directly by a compiled FX GraphModule.
// Built and VLIW-verified once at compile time; zero per-call IR parsing on hot path.
class CompiledCodegenKernel {
 public:
  using InputSpec = std::pair<std::string, std::string>;
  using OpSpec = std::tuple<std::string, int64_t, int64_t, int64_t, float>;
  using OutputSpec = std::tuple<int64_t, std::string, bool, bool>;

  CompiledCodegenKernel(const std::string& kind,
                        const std::string& name,
                        const std::vector<InputSpec>& inputs,
                        uint32_t num_srfs,
                        const std::vector<OpSpec>& ops,
                        const std::vector<OutputSpec>& outputs)
      : name_(name),
        prof_name_("gaudi::compiled_" + name),
        is_row_reduce_(kind == "row_reduce"),
        num_srfs_(num_srfs) {
    if (kind != "pointwise" && kind != "row_reduce") {
      throw std::invalid_argument("CodegenKernel: kind must be 'pointwise' or 'row_reduce'");
    }
    if (inputs.empty()) {
      throw std::invalid_argument("CodegenKernel: requires at least one input");
    }
    if (outputs.empty()) {
      throw std::invalid_argument("CodegenKernel: requires at least one output");
    }
    if (inputs.size() + outputs.size() > 16u) {
      throw std::invalid_argument("CodegenKernel: exceeds 16 Gaudi2 hardware tensors");
    }
    if (num_srfs_ > 20u) {
      throw std::invalid_argument("CodegenKernel: direct VLIW backend supports at most 20 SRFs");
    }

    in_dtypes_.reserve(inputs.size());
    in_kinds_.reserve(inputs.size());
    all_full2d_ = true;
    shape_ref_idx_ = SIZE_MAX;
    for (size_t i = 0u; i < inputs.size(); ++i) {
      const auto pdt = parse_dtype(inputs[i].first);
      const auto ik = parse_input_kind(inputs[i].second);
      in_dtypes_.push_back(pdt.torch_st);
      in_kinds_.push_back(ik);
      if (ik != InputKind::Full2D) all_full2d_ = false;
      if (shape_ref_idx_ == SIZE_MAX &&
          (ik == InputKind::Full2D || ik == InputKind::SplitPair)) {
        shape_ref_idx_ = i;
      }
    }
    if (shape_ref_idx_ == SIZE_MAX) {
      throw std::invalid_argument(
          "CodegenKernel: requires at least one 'full' or 'split' anchor input");
    }

    out_dtypes_.reserve(outputs.size());
    out_is_row_scalar_.reserve(outputs.size());
    out_keepdim_.reserve(outputs.size());
    for (const auto& [val_idx, dt_s, is_rs, keepdim] : outputs) {
      (void)val_idx;
      if (!is_row_reduce_ && is_rs) {
        throw std::invalid_argument("CodegenKernel: row_scalar output requires 'row_reduce'");
      }
      const auto pdt = parse_dtype(dt_s);
      out_dtypes_.push_back(pdt.torch_st);
      out_is_row_scalar_.push_back(is_rs);
      out_keepdim_.push_back(keepdim);
    }

#if TORCH_GAUDIRT_WITH_DEVICE
    std::vector<gaudirt::ops::Val> vals;
    vals.reserve(inputs.size() * 2u + num_srfs_ + ops.size());

    if (!is_row_reduce_) {
      gaudirt::ops::PointwiseBuilder b(name_);
      add_inputs_and_srfs(b, inputs, num_srfs_, vals);
      for (const auto& [op, a, b_idx, c, imm] : ops) {
        emit_common_op(b, op, a, b_idx, c, imm, vals);
      }
      for (const auto& [val_idx, dt_s, is_rs, keepdim] : outputs) {
        (void)is_rs;
        (void)keepdim;
        if (val_idx < 0 || static_cast<size_t>(val_idx) >= vals.size()) {
          throw std::invalid_argument("CodegenKernel: output val_idx out of bounds");
        }
        b.output(vals[static_cast<size_t>(val_idx)], parse_dtype(dt_s).grt);
      }
      spec_ = b.build();
    } else {
      gaudirt::ops::RowReduceBuilder b(name_);
      add_inputs_and_srfs(b, inputs, num_srfs_, vals);
      for (const auto& [op, a, b_idx, c, imm] : ops) {
        auto get = [&](int64_t idx) -> gaudirt::ops::Val {
          if (idx < 0 || static_cast<size_t>(idx) >= vals.size()) {
            throw std::invalid_argument("CodegenKernel: value index out of bounds for op '" + op + "'");
          }
          return vals[static_cast<size_t>(idx)];
        };
        if (op == "cols_f32") {
          vals.push_back(b.cols_f32());
        } else if (op == "inv_cols") {
          vals.push_back(b.inv_cols());
        } else if (op == "reduce_sum") {
          vals.push_back(b.reduce_sum(get(a)));
        } else if (op == "reduce_sum_sq") {
          vals.push_back(b.reduce_sum_sq(get(a)));
        } else if (op == "reduce_max") {
          vals.push_back(b.reduce_max(get(a)));
        } else if (op == "reduce_min") {
          vals.push_back(b.reduce_min(get(a)));
        } else if (op == "reduce_absmax") {
          vals.push_back(b.reduce_absmax(get(a)));
        } else {
          emit_common_op(b, op, a, b_idx, c, imm, vals);
        }
      }
      for (const auto& [val_idx, dt_s, is_rs, keepdim] : outputs) {
        (void)keepdim;
        if (val_idx < 0 || static_cast<size_t>(val_idx) >= vals.size()) {
          throw std::invalid_argument("CodegenKernel: output val_idx out of bounds");
        }
        const auto dt = parse_dtype(dt_s).grt;
        if (is_rs) {
          b.output_row_scalar(vals[static_cast<size_t>(val_idx)], dt);
        } else {
          b.output_2d(vals[static_cast<size_t>(val_idx)], dt);
        }
      }
      spec_ = b.build();
    }

    // Fail-fast compile-time VLIW verification: ensures every compiled FX cluster
    // lowers cleanly to 0-LUT Gaudi2 VLIW machine code before returning to Dynamo.
    const auto machine_code = gaudirt::ops::compile_codegen_vliw(spec_);
    vliw_bytes_ = machine_code.size();
    canonical_hash_ = spec_.canonical_hash;
#else
    (void)ops;
    vliw_bytes_ = 0u;
    canonical_hash_ = "host_stub:" + name_;
#endif
  }

  const std::string& name() const noexcept { return name_; }
  const std::string& canonical_hash() const noexcept { return canonical_hash_; }
  size_t vliw_bytes() const noexcept { return vliw_bytes_; }
  bool is_row_reduce() const noexcept { return is_row_reduce_; }
  size_t num_inputs() const noexcept { return in_dtypes_.size(); }
  size_t num_outputs() const noexcept { return out_dtypes_.size(); }
  uint32_t num_srfs() const noexcept { return num_srfs_; }

  py::object run(const std::vector<at::Tensor>& raw_inputs,
                 const std::vector<float>& raw_srfs) const {
#if !TORCH_GAUDIRT_WITH_DEVICE
    (void)raw_inputs;
    (void)raw_srfs;
    throw std::runtime_error(
        "CodegenKernel::run: torch-gaudirt built with TORCH_GAUDIRT_BUILD_DEVICE=OFF");
#else
    TORCH_CHECK(raw_inputs.size() == in_dtypes_.size(),
                "CodegenKernel(", name_, "): expected ", in_dtypes_.size(),
                " inputs, got ", raw_inputs.size());
    TORCH_CHECK(raw_srfs.size() == num_srfs_,
                "CodegenKernel(", name_, "): expected ", num_srfs_,
                " srfs, got ", raw_srfs.size());

    const int dev = require_gaudi_device(raw_inputs[shape_ref_idx_], prof_name_.c_str());

    const at::Tensor& ref = raw_inputs[shape_ref_idx_];
    std::vector<int64_t> out_2d_shape;
    int64_t rows64 = 0;
    int64_t cols64 = 0;
    if (in_kinds_[shape_ref_idx_] == InputKind::SplitPair) {
      TORCH_CHECK(ref.dim() >= 1 && (ref.size(-1) % 2) == 0,
                  "CodegenKernel(", name_, "): split anchor must have even last dim, got ",
                  ref.sizes());
      cols64 = ref.size(-1) / 2;
      out_2d_shape.assign(ref.sizes().begin(), ref.sizes().end());
      out_2d_shape.back() = cols64;
      rows64 = (cols64 == 0) ? 0 : (ref.numel() / (2 * cols64));
    } else if (ref.dim() == 0) {
      rows64 = 1;
      cols64 = 1;
    } else if (ref.dim() == 1 && !is_row_reduce_ && all_full2d_) {
      rows64 = 1;
      cols64 = ref.size(0);
      out_2d_shape.push_back(cols64);
    } else {
      cols64 = ref.size(-1);
      out_2d_shape.assign(ref.sizes().begin(), ref.sizes().end());
      rows64 = (cols64 == 0) ? 0 : (ref.numel() / cols64);
    }

    TORCH_CHECK(rows64 >= 0 && cols64 >= 0 &&
                    rows64 <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
                    cols64 <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                "CodegenKernel(", name_, "): shape exceeds uint32 bounds: rows=", rows64,
                " cols=", cols64);

    // Allocate outputs with exact PyTorch shapes (handles zero-length tensors cleanly).
    std::vector<at::Tensor> outs;
    outs.reserve(out_dtypes_.size());
    for (size_t oi = 0u; oi < out_dtypes_.size(); ++oi) {
      std::vector<int64_t> oshape;
      if (out_is_row_scalar_[oi]) {
        if (!out_2d_shape.empty()) {
          oshape.assign(out_2d_shape.begin(), out_2d_shape.end() - 1);
        }
        if (out_keepdim_[oi]) {
          oshape.push_back(1);
        }
      } else {
        oshape = out_2d_shape;
      }
      outs.push_back(at::empty(oshape, ref.options().dtype(out_dtypes_[oi])));
    }

    if (rows64 == 0 || cols64 == 0) {
      return pack_outputs(outs);
    }

    const uint32_t rows = static_cast<uint32_t>(rows64);
    const uint32_t cols = static_cast<uint32_t>(cols64);

    // Keep materialized contiguous views alive through launch.
    std::vector<at::Tensor> keep_alive;
    keep_alive.reserve(raw_inputs.size());
    for (size_t i = 0u; i < raw_inputs.size(); ++i) {
      require_gaudi_device(raw_inputs[i], prof_name_.c_str(), dev);
      TORCH_CHECK(raw_inputs[i].scalar_type() == in_dtypes_[i],
                  "CodegenKernel(", name_, "): input ", i, " dtype mismatch: expected ",
                  in_dtypes_[i], ", got ", raw_inputs[i].scalar_type());
      at::Tensor t = raw_inputs[i].is_contiguous() ? raw_inputs[i] : raw_inputs[i].contiguous();
      const int64_t expected_numel = [&]() -> int64_t {
        switch (in_kinds_[i]) {
          case InputKind::Full2D:    return rows64 * cols64;
          case InputKind::RowVec:    return rows64;
          case InputKind::ColVec:    return cols64;
          case InputKind::SplitPair: return rows64 * cols64 * 2;
        }
        return -1;
      }();
      TORCH_CHECK(t.numel() == expected_numel,
                  "CodegenKernel(", name_, "): input ", i, " numel mismatch (expected ",
                  expected_numel, ", got ", t.numel(), " for shape ", t.sizes(), ")");
      keep_alive.push_back(std::move(t));
    }

    RECORD_FUNCTION(prof_name_, std::vector<c10::IValue>{});
    ScopedContext sc(dev);
    auto& stream = gaudirt::capi::stream(sc.get());
    auto& kcache = gaudirt::capi::kernel_cache(sc.get());

    std::vector<gaudirt::AddrRef> in_addrs;
    in_addrs.reserve(keep_alive.size());
    for (const auto& t : keep_alive) {
      in_addrs.push_back(resolve_addr_ref(dev, t));
    }
    std::vector<gaudirt::AddrRef> out_addrs;
    out_addrs.reserve(outs.size());
    for (const auto& o : outs) {
      out_addrs.push_back(resolve_addr_ref(dev, o));
    }
    std::vector<gaudirt::SrfArg> srf_args;
    srf_args.reserve(raw_srfs.size());
    for (float v : raw_srfs) {
      srf_args.push_back(gaudirt::SrfArg::f32(v));
    }

    if (!is_row_reduce_) {
      gaudirt::ops::launch_pointwise(stream, kcache, spec_, in_addrs, out_addrs, rows, cols,
                                     srf_args);
    } else {
      gaudirt::ops::launch_row_reduce(stream, kcache, spec_, in_addrs, out_addrs, rows, cols,
                                      srf_args);
    }
    return pack_outputs(outs);
#endif
  }

 private:
  static py::object pack_outputs(const std::vector<at::Tensor>& outs) {
    if (outs.size() == 1u) {
      return py::cast(outs[0]);
    }
    py::tuple tup(outs.size());
    for (size_t i = 0u; i < outs.size(); ++i) {
      tup[i] = py::cast(outs[i]);
    }
    return tup;
  }

  std::string name_;
  std::string prof_name_;
  bool is_row_reduce_ = false;
  bool all_full2d_ = true;
  uint32_t num_srfs_ = 0u;
  size_t shape_ref_idx_ = 0u;
  size_t vliw_bytes_ = 0u;
  std::string canonical_hash_;
  std::vector<at::ScalarType> in_dtypes_;
  std::vector<InputKind> in_kinds_;
  std::vector<at::ScalarType> out_dtypes_;
  std::vector<bool> out_is_row_scalar_;
  std::vector<bool> out_keepdim_;
#if TORCH_GAUDIRT_WITH_DEVICE
  gaudirt::ops::CodegenKernelSpec spec_;
#endif
};

}  // namespace

void register_codegen_bindings(py::module_& m) {
  py::class_<CompiledCodegenKernel>(m, "CodegenKernel")
      .def(py::init<const std::string&,
                    const std::string&,
                    const std::vector<CompiledCodegenKernel::InputSpec>&,
                    uint32_t,
                    const std::vector<CompiledCodegenKernel::OpSpec>&,
                    const std::vector<CompiledCodegenKernel::OutputSpec>&>(),
           py::arg("kind"),
           py::arg("name"),
           py::arg("inputs"),
           py::arg("num_srfs"),
           py::arg("ops"),
           py::arg("outputs"))
      .def("run", &CompiledCodegenKernel::run,
           py::arg("inputs"),
           py::arg("srfs") = std::vector<float>{})
      .def("__call__", &CompiledCodegenKernel::run,
           py::arg("inputs"),
           py::arg("srfs") = std::vector<float>{})
      .def_property_readonly("name", &CompiledCodegenKernel::name)
      .def_property_readonly("canonical_hash", &CompiledCodegenKernel::canonical_hash)
      .def_property_readonly("vliw_bytes", &CompiledCodegenKernel::vliw_bytes)
      .def_property_readonly("is_row_reduce", &CompiledCodegenKernel::is_row_reduce)
      .def_property_readonly("num_inputs", &CompiledCodegenKernel::num_inputs)
      .def_property_readonly("num_outputs", &CompiledCodegenKernel::num_outputs)
      .def_property_readonly("num_srfs", &CompiledCodegenKernel::num_srfs);
}

}  // namespace torch_gaudirt
