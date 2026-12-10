// SPDX-License-Identifier: Apache-2.0
// Thin pybind11 control surface for torch-gaudirt (device registry, shared grt_context_t*
// peer interop, memory/SRAM telemetry, MoE planner query, and GaudiGraph capture/replay).
#include "gaudi_runtime.hpp"

#include <torch/extension.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>

namespace torch_gaudirt {

namespace {

int resolve_dev(int device_idx) {
  return (device_idx < 0) ? current_device() : device_idx;
}

std::string lower_str(const std::string& s) {
  std::string out = s;
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

}  // namespace

PYBIND11_MODULE(_C, m) {
  m.doc() = "torch-gaudirt native PrivateUse1 ('gaudi') extension over GaudiRT L3a libgaudirt_c.so";

  m.def("device_count", []() -> int { return kMaxGaudiDevices; });
  m.def("current_device", &current_device);
  m.def("set_device", &set_current_device, py::arg("device"));
  m.def("init_device", [](int dev) { (void)get_context(resolve_dev(dev)); }, py::arg("device") = -1);
  m.def("synchronize", [](int dev) { synchronize_device(resolve_dev(dev)); }, py::arg("device") = -1);
  m.def("shutdown", &shutdown_all_contexts);

  // Zero-copy peer frontend interop (share exact same grt_context_t* with FlashInferGaudi!)
  m.def("grt_context_handle", [](int dev) -> uint64_t {
    grt_context_t* ctx = get_context(resolve_dev(dev));
    return reinterpret_cast<uint64_t>(ctx);
  }, py::arg("device") = -1);

  m.def("borrow_grt_context", [](int dev, uint64_t raw_ptr) {
    borrow_context(resolve_dev(dev), reinterpret_cast<grt_context_t*>(raw_ptr));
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

  m.def("memory_allocated", [](int dev) -> uint64_t {
    grt_context_t* ctx = find_context(resolve_dev(dev));
    if (!ctx) return 0ull;
    (void)grt_context_poll_completed_seq(ctx);
    return grt_context_hbm_allocated_bytes(ctx);
  }, py::arg("device") = -1);

  m.def("max_memory_allocated", [](int dev) -> uint64_t {
    grt_context_t* ctx = find_context(resolve_dev(dev));
    return ctx ? grt_context_hbm_peak_bytes(ctx) : 0ull;
  }, py::arg("device") = -1);

  m.def("is_capturing", [](int dev) -> bool {
    grt_context_t* ctx = find_context(resolve_dev(dev));
    return ctx ? (grt_context_is_capturing(ctx) == 1) : false;
  }, py::arg("device") = -1);

  // Pure-host MoE planner query (for caller HBM scratch sizing).
  // sram_capacity_bytes=None defaults to 48 MiB; explicit 0 means 0 SRAM (pure-HBM plan).
  m.def("moe_plan", [](int num_tokens, int hidden_dim, int inter_dim, int num_experts, int top_k,
                       int local_begin, int local_experts,
                       const std::string& quant_mode, const std::string& scoring_mode,
                       const std::string& act_mode, const std::string& exec_mode,
                       int mme_capacity, bool renormalize, double routed_scale, double clamp_limit,
                       std::optional<int64_t> sram_cap) -> py::dict {
    if (sram_cap.has_value() && *sram_cap < 0) {
      throw std::invalid_argument("moe_plan: sram_capacity_bytes must be >= 0 or None");
    }
    gaudirt::ops::MoeConfig cfg{};
    cfg.num_tokens = static_cast<uint32_t>(num_tokens);
    cfg.hidden_dim = static_cast<uint32_t>(hidden_dim);
    cfg.inter_dim = static_cast<uint32_t>(inter_dim);
    cfg.num_experts = static_cast<uint32_t>(num_experts);
    cfg.top_k = static_cast<uint32_t>(top_k);
    cfg.local_begin = static_cast<uint32_t>(local_begin);
    cfg.local_experts = static_cast<uint32_t>(local_experts);
    const std::string qk = lower_str(quant_mode);
    cfg.quant_mode = (qk == "mxfp4") ? gaudirt::ops::MoeQuantMode::MXFP4
                                     : ((qk == "bf16" || qk == "bfloat16")
                                            ? gaudirt::ops::MoeQuantMode::BF16
                                            : gaudirt::ops::MoeQuantMode::BlockFP8_128);
    const std::string sk = lower_str(scoring_mode);
    cfg.scoring_mode = (sk == "sigmoid") ? gaudirt::ops::MoeScoringMode::Sigmoid
                                         : ((sk == "sqrt_softplus" || sk == "sqrtsoftplus")
                                                ? gaudirt::ops::MoeScoringMode::SqrtSoftplus
                                                : gaudirt::ops::MoeScoringMode::Softmax);
    const std::string ak = lower_str(act_mode);
    cfg.act_mode = (ak == "silu_oai") ? gaudirt::ops::MoeActMode::SiLU_OAI
                                      : ((ak == "gelu_tanh") ? gaudirt::ops::MoeActMode::GeLU_Tanh
                                                             : gaudirt::ops::MoeActMode::SiLU);
    const std::string ek = lower_str(exec_mode);
    cfg.exec_mode = (ek == "vpu" || ek == "vpu_streaming")
                        ? gaudirt::ops::MoeExecMode::VpuStreaming
                        : ((ek == "hybrid_mme" || ek == "mme")
                               ? gaudirt::ops::MoeExecMode::HybridMme
                               : gaudirt::ops::MoeExecMode::Auto);
    cfg.mme_capacity = static_cast<uint32_t>(mme_capacity);
    cfg.renormalize = renormalize;
    cfg.routed_scale = static_cast<float>(routed_scale);
    cfg.clamp_limit = static_cast<float>(clamp_limit);
    const size_t cap = sram_cap.has_value()
                           ? static_cast<size_t>(*sram_cap)
                           : (48ull * 1024ull * 1024ull);
    const auto plan = gaudirt::ops::MoePlan::plan(cfg, cap);
    py::dict d;
    d["resolved_mode"] = (plan.resolved_mode == gaudirt::ops::MoeExecMode::HybridMme)
                             ? "hybrid_mme" : "vpu_streaming";
    d["fits_in_sram"] = plan.fits_in_sram;
    d["uses_split_sram"] = plan.uses_split_sram;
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

  // Outer single-graph capture & replay over libgaudirt_c.so
  m.def("capture_begin", [](int dev) {
    const int d = resolve_dev(dev);
    clear_capture_params(d);
    check_grt(grt_capture_begin(get_context(d)), "grt_capture_begin");
  }, py::arg("device") = -1);

  m.def("capture_mark_param", [](int dev, const at::Tensor& proto) -> std::tuple<uint64_t, uint64_t, uint32_t, int64_t> {
    const int d = resolve_dev(dev);
    const grt_addr_t p = register_capture_param(d, proto);
    return {p.addr, p.graph_id, p.patch_id, p.patch_offset};
  }, py::arg("device"), py::arg("proto"));

  m.def("capture_end", [](int dev) -> uint64_t {
    const int d = resolve_dev(dev);
    grt_graph_t* g = nullptr;
    const int32_t rc = grt_capture_end(get_context(d), &g);
    clear_capture_params(d);
    check_grt(rc, "grt_capture_end");
    return reinterpret_cast<uint64_t>(g);
  }, py::arg("device") = -1);

  m.def("capture_abort", [](int dev) {
    const int d = resolve_dev(dev);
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
    check_grt(
        grt_graph_set_addr_checked(
            reinterpret_cast<grt_graph_t*>(g_ptr), p,
            reinterpret_cast<uint64_t>(tensor.data_ptr()),
            tensor_nbytes(tensor), nullptr, nullptr),
        "grt_graph_set_addr_checked");
  });

  m.def("graph_launch", [](int dev, uint64_t g_ptr) {
    TORCH_CHECK(g_ptr != 0ull, "graph_launch: null graph");
    check_grt(
        grt_graph_launch(get_context(resolve_dev(dev)), reinterpret_cast<grt_graph_t*>(g_ptr)),
        "grt_graph_launch");
  }, py::arg("device"), py::arg("graph_handle"));

  m.def("graph_stats", [](uint64_t g_ptr) -> py::dict {
    TORCH_CHECK(g_ptr != 0ull, "graph_stats: null graph");
    grt_graph_stats_t st{};
    check_grt(grt_graph_stats(reinterpret_cast<grt_graph_t*>(g_ptr), &st), "grt_graph_stats");
    py::dict d;
    d["num_mme_ops"] = st.num_mme_ops;
    d["num_tpc_ops"] = st.num_tpc_ops;
    d["num_edma_ops"] = st.num_edma_ops;
    d["num_virtual_sob_waits"] = st.num_virtual_sob_waits;
    d["immutable_blob_bytes"] = st.immutable_blob_bytes;
    d["patched_blob_bytes"] = st.patched_blob_bytes;
    d["peak_capture_sram_bytes"] = st.peak_capture_sram_bytes;
    return d;
  });

  m.def("graph_destroy", [](uint64_t g_ptr) {
    if (g_ptr != 0ull) {
      grt_graph_destroy(reinterpret_cast<grt_graph_t*>(g_ptr));
    }
  });
}

}  // namespace torch_gaudirt
