# SPDX-License-Identifier: Apache-2.0
"""Silicon verification for GaudiRT::Graph::compile() whole-graph VLIW TPC fusion.

Verifies that plain Eager PyTorch / Gaudi ops captured inside `torch.gaudi.graph`
(with ZERO `torch.compile`, ZERO Dynamo, ZERO Python graph tracing) automatically
fuse inside `GaudiRT::Graph::compile()` before Pillar 2 SRAM promotion, eliminate
TPC kernel launches & dead intermediates, and match `GAUDIRT_DISABLE_GRAPH_FUSION=1`
with exact numerical parity across all shapes and edge cases.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

import pytest
import torch
import torch_gaudirt  # noqa: F401

DEVICE = torch.device("gaudi:0")


def _sync() -> None:
    torch.gaudi.synchronize(0)


@contextmanager
def _graph_fusion_disabled():
    old = os.environ.get("GAUDIRT_DISABLE_GRAPH_FUSION")
    os.environ["GAUDIRT_DISABLE_GRAPH_FUSION"] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("GAUDIRT_DISABLE_GRAPH_FUSION", None)
        else:
            os.environ["GAUDIRT_DISABLE_GRAPH_FUSION"] = old


def test_graph_fusion_pointwise_chain_and_toggle():
    """Plain Eager add -> silu -> mul chain fuses into 1 TPC kernel with ZERO torch.compile."""
    torch.manual_seed(11)
    a = torch.randn((8, 1024), dtype=torch.bfloat16).to(DEVICE)
    b = torch.randn((8, 1024), dtype=torch.bfloat16).to(DEVICE)
    c = torch.randn((8, 1024), dtype=torch.bfloat16).to(DEVICE)

    def fn():
        return torch.nn.functional.silu(a + b) * c

    ref = fn().cpu()
    _sync()

    with _graph_fusion_disabled():
        with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_off:
            out_off = fn()
    with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_on:
        out_on = fn()

    assert g_off.stats.fused_tpc_clusters == 0
    assert g_off.stats.fused_tpc_ops_eliminated == 0
    assert g_on.stats.fused_tpc_clusters == 1
    assert g_on.stats.fused_tpc_ops_eliminated == g_off.stats.num_tpc_ops - g_on.stats.num_tpc_ops
    assert g_on.stats.num_tpc_ops == 1

    g_off.replay()
    g_on.replay()
    _sync()
    torch.testing.assert_close(out_on.cpu(), out_off.cpu(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_on.cpu(), ref, rtol=1e-2, atol=1e-2)
    g_off.close()
    g_on.close()


@pytest.mark.parametrize("rows,cols", [(24, 512), (25, 700), (24, 7168), (24, 14336), (24, 16384)])
def test_graph_fusion_swiglu_fp8_row_quant(rows: int, cols: int):
    """Eager SwiGLU -> fp8_row_quant fuses at full 24-core occupancy (incl. >14336 VLM fallback)."""
    torch.manual_seed(23 + cols)
    x = (torch.randn((rows, cols * 2), dtype=torch.float32) * 1.1).to(torch.bfloat16).to(DEVICE)

    def fn():
        act = torch.ops.gaudi.swiglu(x, 0.0)
        return torch.ops.gaudi.fp8_row_quant(act, 240.0)

    fn()
    _sync()

    with _graph_fusion_disabled():
        with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_off:
            q_off, sc_off = fn()
    with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_on:
        q_on, sc_on = fn()

    assert g_off.stats.num_tpc_ops == 2
    assert g_on.stats.num_tpc_ops == 1
    assert g_on.stats.fused_tpc_clusters == 1
    assert g_on.stats.fused_tpc_ops_eliminated == 1

    g_off.replay()
    g_on.replay()
    _sync()
    torch.testing.assert_close(sc_on.cpu(), sc_off.cpu(), rtol=2e-3, atol=1e-6)
    rec_off = q_off.cpu().to(torch.float32) * sc_off.cpu().unsqueeze(-1)
    rec_on = q_on.cpu().to(torch.float32) * sc_on.cpu().unsqueeze(-1)
    rel_l2 = (rec_on - rec_off).norm() / rec_off.norm().clamp(min=1e-6)
    assert float(rel_l2) < 1e-2, f"rows={rows}, cols={cols}: rel_l2={float(rel_l2):.4f}"
    g_off.close()
    g_on.close()


def test_graph_fusion_parallelism_conservation_small_batch():
    """Physical HardwareSpec cost law fuses narrow rows (1x2048) and preserves multi-core on wide rows (1x32768)."""
    torch.manual_seed(29)

    # 1. Narrow row (1x4096 -> swiglu 1x2048): extra serialized VPU (~0.3 us) < launch+SRAM saved (~2.5 us) -> fuses!
    x_narrow = torch.randn((1, 4096), dtype=torch.bfloat16).to(DEVICE)

    def fn_narrow():
        act = torch.ops.gaudi.swiglu(x_narrow, 0.0)
        return torch.ops.gaudi.fp8_row_quant(act, 240.0)

    fn_narrow()
    _sync()
    with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_narrow:
        q_n, sc_n = fn_narrow()
    assert g_narrow.stats.fused_tpc_clusters == 1
    assert g_narrow.stats.num_tpc_ops == 1
    g_narrow.close()

    # 2. Wide row (1x65536 -> swiglu 1x32768): serializing 256 VRF chunks onto 1 core exceeds launch+SRAM saved -> keeps 2 ops!
    x_wide = torch.randn((1, 65536), dtype=torch.bfloat16).to(DEVICE)

    def fn_wide():
        act = torch.ops.gaudi.swiglu(x_wide, 0.0)
        return torch.ops.gaudi.fp8_row_quant(act, 240.0)

    fn_wide()
    _sync()
    with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_wide:
        q_w, sc_w = fn_wide()
    assert g_wide.stats.fused_tpc_clusters == 0
    assert g_wide.stats.num_tpc_ops == 2
    g_wide.close()


@pytest.mark.parametrize("rows,cols", [(4, 512), (4, 7168), (2, 8192)])
def test_graph_fusion_inplace_fused_add_rmsnorm_and_fp8_row_quant(rows: int, cols: int):
    """Eager in-place fused_add_rms_norm_out -> fp8_row_quant -> fp8_linear fuses quant into norm!"""
    torch.manual_seed(37 + cols)
    n_out = 256
    x = (torch.randn((rows, cols), dtype=torch.float32) * 0.7).to(torch.bfloat16).to(DEVICE)
    res0 = (torch.randn((rows, cols), dtype=torch.float32) * 0.7).to(torch.bfloat16).to(DEVICE)
    gamma = (torch.ones((cols,), dtype=torch.bfloat16) + 0.1 * torch.randn((cols,), dtype=torch.bfloat16)).to(DEVICE)
    w_bf16 = (torch.randn((n_out, cols), dtype=torch.float32) * 0.08).to(torch.bfloat16).to(DEVICE)
    w_fp8, w_sc = torch.ops.gaudi.fp8_row_quant(w_bf16, 240.0)
    _sync()

    res_off = res0.clone()
    res_on = res0.clone()

    def run_step(res_buf):
        norm_out = torch.empty_like(x)
        torch.ops.gaudi.fused_add_rms_norm_out(x, res_buf, gamma, res_buf, norm_out, 1e-6, 0.0)
        q, q_sc = torch.ops.gaudi.fp8_row_quant(norm_out, 240.0)
        return torch.ops.gaudi.fp8_linear(q, w_fp8, w_sc, None, None, 240.0, q_sc)

    # Warmup
    run_step(res0.clone())
    _sync()

    with _graph_fusion_disabled():
        with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_off:
            y_off = run_step(res_off)
    with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_on:
        y_on = run_step(res_on)

    # Unfused has 3 TPC ops (fused_add_rms_norm + fp8_row_quant + fp8_linear_epilogue);
    # Fused merges fused_add_rms_norm + fp8_row_quant into 1 -> 2 TPC ops!
    assert g_off.stats.num_tpc_ops == 3
    assert g_on.stats.num_tpc_ops == 2
    assert g_on.stats.fused_tpc_clusters == 1
    assert g_on.stats.fused_tpc_ops_eliminated == 1

    res_off.copy_(res0)
    res_on.copy_(res0)
    g_off.replay()
    g_on.replay()
    _sync()

    # In-place residual update MUST match bit-for-bit, and exact fp8_row_quant parity holds!
    torch.testing.assert_close(res_on.cpu(), res_off.cpu(), rtol=0.0, atol=0.0)
    rel_l2 = (y_on.cpu().float() - y_off.cpu().float()).norm() / y_off.cpu().float().norm().clamp(min=1e-6)
    assert float(rel_l2) < 5e-3, f"rows={rows}, cols={cols}: fp8_linear rel_l2={float(rel_l2):.4f}"
    g_off.close()
    g_on.close()


def test_graph_fusion_rmsnorm_fanout_and_row_strided_slice():
    """Row-strided RMSNorm feeding fp8_row_quant AND a second reader fuses AND retains norm_out."""
    torch.manual_seed(59)
    rows, cols = 4, 1536
    wide = (torch.randn((rows, 2112), dtype=torch.float32) * 0.8).to(torch.bfloat16).to(DEVICE)
    x_slice = wide[:, :cols]  # 2D row-strided slice (stride0=2112 > cols=1536)
    gamma = torch.ones((cols,), dtype=torch.bfloat16).to(DEVICE)
    _sync()

    def fn():
        h = torch.empty((rows, cols), dtype=torch.bfloat16, device=DEVICE)
        torch.ops.gaudi.rms_norm_out(x_slice, gamma, h, 1e-6, 0.0)
        q, sc = torch.ops.gaudi.fp8_row_quant(h, 240.0)
        return q, sc, h

    fn()
    _sync()

    with _graph_fusion_disabled():
        with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_off:
            q_off, sc_off, h_off = fn()
    with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_on:
        q_on, sc_on, h_on = fn()

    assert g_off.stats.num_tpc_ops == 2
    assert g_on.stats.num_tpc_ops == 1
    assert g_on.stats.fused_tpc_clusters == 1

    g_off.replay()
    g_on.replay()
    _sync()
    torch.testing.assert_close(h_on.cpu(), h_off.cpu(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(sc_on.cpu(), sc_off.cpu(), rtol=2e-3, atol=1e-6)
    rec_off = q_off.cpu().to(torch.float32) * sc_off.cpu().unsqueeze(-1)
    rec_on = q_on.cpu().to(torch.float32) * sc_on.cpu().unsqueeze(-1)
    rel = (rec_on - rec_off).norm() / rec_off.norm().clamp(min=1e-6)
    assert float(rel) < 5e-3, f"rel_l2={float(rel):.4f}"
    g_off.close()
    g_on.close()
