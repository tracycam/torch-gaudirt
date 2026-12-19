# SPDX-License-Identifier: Apache-2.0
"""Silicon & compiler verification for Pillar 3: VLM-cached VLIW RowReduce + compile.py fusion."""

from __future__ import annotations

import time
import pytest
import torch
import torch_gaudirt  # noqa: F401
from torch_gaudirt.compile import get_compile_stats, reset_compile_stats

DEVICE = "gaudi:0"


def _sync() -> None:
    torch.gaudi.synchronize()


def _make_fp8_weight(n: int, k: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    w_bf16 = (torch.randn((n, k), generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16).to(DEVICE)
    w_fp8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=DEVICE)
    w_sc = torch.empty((n,), dtype=torch.float32, device=DEVICE)
    torch.ops.gaudi.fp8_row_quant_out(w_bf16, w_fp8, w_sc, 240.0)
    return w_fp8, w_sc


@pytest.mark.parametrize("rows,cols", [(4, 256), (5, 192), (3, 700), (8, 2048), (2, 14336), (2, 16384)])
def test_vlm_cached_swiglu_fp8_quant_and_fallback(rows: int, cols: int) -> None:
    """Fused SwiGLU + FP8RowQuant (1-bank VLM <= 14336 cols + streaming > 14336 cols + zero-row)."""
    torch._dynamo.reset()
    reset_compile_stats()

    g = torch.Generator().manual_seed(100 + cols)
    x = (torch.randn((rows, cols * 2), generator=g, dtype=torch.float32) * 1.5).to(torch.bfloat16).to(DEVICE)
    if rows >= 2:
        x[0].zero_()  # Explicit all-zero row: must produce scale=0.0, q=0.0, zero NaNs!

    def fn(gate_up: torch.Tensor):
        act = torch.ops.gaudi.swiglu(gate_up, 0.0)
        return torch.ops.gaudi.fp8_row_quant(act, 240.0)

    ref_q, ref_sc = fn(x)
    compiled = torch.compile(fn, backend="gaudi")
    got_q, got_sc = compiled(x)
    _sync()

    stats = get_compile_stats()
    assert stats["fused_kernels"] >= 1, f"Expected SwiGLU+FP8Quant to fuse, stats={stats}"
    assert stats["nodes_fused"] >= 2, f"Expected >=2 ops fused, stats={stats}"

    # Verify zero-row exactness (no NaN / Inf)
    if rows >= 2:
        assert float(got_sc[0].cpu().item()) == 0.0
        assert not torch.isnan(got_q[0].to(torch.float32).cpu()).any()
        assert float(got_q[0].to(torch.float32).cpu().abs().max().item()) == 0.0

    # Compare against exact FP32 mathematical reference (fused keeps `act` in FP32 inside VLM,
    # avoiding eager's intermediate BF16 truncation -> higher accuracy than eager!).
    x_f32 = x.to(torch.float32).cpu()
    act_f32 = torch.nn.functional.silu(x_f32[:, :cols]) * x_f32[:, cols:]
    exact_sc = torch.where(
        act_f32.abs().amax(dim=-1) > 0.0,
        (act_f32.abs().amax(dim=-1) / 240.0).clamp(min=1e-30),
        torch.zeros(rows, dtype=torch.float32),
    )
    got_dq = got_q.to(torch.float32).cpu() * got_sc.cpu().unsqueeze(-1)
    ref_dq = ref_q.to(torch.float32).cpu() * ref_sc.cpu().unsqueeze(-1)
    assert not torch.isnan(got_dq).any() and not torch.isinf(got_dq).any()
    torch.testing.assert_close(got_sc.cpu(), exact_sc, rtol=1e-4, atol=1e-6)
    # Cosine similarity & relative L2 vs exact FP32 ground truth (FP8 E4M3FN has 3 mantissa bits -> ~1% L2).
    rel_l2_fused = float((got_dq - act_f32).norm() / act_f32.norm().clamp(min=1e-12))
    rel_l2_eager = float((ref_dq - act_f32).norm() / act_f32.norm().clamp(min=1e-12))
    assert rel_l2_fused < 0.03 and rel_l2_fused <= rel_l2_eager + 2e-3, (
        f"rel_l2_fused={rel_l2_fused:.5f} vs rel_l2_eager={rel_l2_eager:.5f}"
    )


@pytest.mark.parametrize("rows,cols", [(4, 512), (5, 704), (4, 7168), (2, 8192)])
def test_vlm_cached_residual_rmsnorm_fp8_linear(rows: int, cols: int) -> None:
    """Residual + RMSNorm + FP8Linear producer-quantization fusion (2-bank VLM <= 7168 + fallback > 7168)."""
    torch._dynamo.reset()
    reset_compile_stats()

    g = torch.Generator().manual_seed(200 + cols)
    x = (torch.randn((rows, cols), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(DEVICE)
    res = (torch.randn((rows, cols), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(DEVICE)
    gamma = (torch.randn((cols,), generator=g, dtype=torch.float32) * 0.2 + 1.0).to(torch.bfloat16).to(DEVICE)
    out_n = 256
    w_fp8, w_sc = _make_fp8_weight(out_n, cols, seed=300 + cols)

    def fn(inp: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor):
        normed, new_res = torch.ops.gaudi.fused_add_rms_norm(inp, residual, weight, 1e-6, 0.0)
        y = torch.ops.gaudi.fp8_linear(normed, w_fp8, w_sc, None, None, 240.0, None)
        return y, new_res

    ref_y, ref_res = fn(x, res, gamma)
    compiled = torch.compile(fn, backend="gaudi")
    got_y, got_res = compiled(x, res, gamma)
    _sync()

    stats = get_compile_stats()
    assert stats["fused_kernels"] >= 1, f"Expected FusedAddRMSNorm+FP8Quant to fuse, stats={stats}"
    assert stats["nodes_fused"] >= 2, f"Expected >=2 ops fused, stats={stats}"

    torch.testing.assert_close(got_res.cpu(), ref_res.cpu(), rtol=1e-2, atol=1e-2)
    h_f32 = x.to(torch.float32).cpu() + res.to(torch.float32).cpu()
    norm_f32 = h_f32 * torch.rsqrt((h_f32 * h_f32).mean(dim=-1, keepdim=True) + 1e-6) * gamma.to(torch.float32).cpu()
    exact_y = norm_f32 @ (w_fp8.to(torch.float32).cpu() * w_sc.cpu().unsqueeze(-1)).T
    rel_l2_got = float((got_y.to(torch.float32).cpu() - exact_y).norm() / exact_y.norm())
    rel_l2_ref = float((ref_y.to(torch.float32).cpu() - exact_y).norm() / exact_y.norm())
    assert rel_l2_got < 0.04 and rel_l2_got <= rel_l2_ref + 5e-3, (
        f"rel_l2_got={rel_l2_got:.5f} vs rel_l2_ref={rel_l2_ref:.5f}"
    )


def test_rmsnorm_multi_fp8_linear_single_quant_fusion() -> None:
    """RMSNorm -> 2x FP8Linear (Q/KV or Gate/Up) fuses into 1 RMSNorm+FP8Quant kernel."""
    torch._dynamo.reset()
    reset_compile_stats()

    rows, cols, out_n = 8, 2048, 512
    g = torch.Generator().manual_seed(401)
    x = (torch.randn((rows, cols), generator=g, dtype=torch.float32) * 0.7).to(torch.bfloat16).to(DEVICE)
    gamma = (torch.randn((cols,), generator=g, dtype=torch.float32) * 0.2 + 1.0).to(torch.bfloat16).to(DEVICE)
    w1, ws1 = _make_fp8_weight(out_n, cols, seed=402)
    w2, ws2 = _make_fp8_weight(out_n, cols, seed=403)

    def fn(inp: torch.Tensor, weight: torch.Tensor):
        normed = torch.ops.gaudi.rms_norm(inp, weight, 1e-6, 1.0)  # Gemma weight_offset=1.0
        y1 = torch.ops.gaudi.fp8_linear(normed, w1, ws1, None, None, 240.0, None)
        y2 = torch.ops.gaudi.fp8_linear(normed, w2, ws2, None, None, 240.0, None)
        return y1, y2

    ref1, ref2 = fn(x, gamma)
    compiled = torch.compile(fn, backend="gaudi")
    got1, got2 = compiled(x, gamma)
    _sync()

    stats = get_compile_stats()
    assert stats["fused_kernels"] == 1, f"Expected exactly 1 fused kernel for RMSNorm+FP8Quant, stats={stats}"
    x_f32 = x.to(torch.float32).cpu()
    norm_f32 = x_f32 * torch.rsqrt((x_f32 * x_f32).mean(dim=-1, keepdim=True) + 1e-6) * (gamma.to(torch.float32).cpu() + 1.0)
    for got, ref, w_fp8, w_sc in ((got1, ref1, w1, ws1), (got2, ref2, w2, ws2)):
        exact = norm_f32 @ (w_fp8.to(torch.float32).cpu() * w_sc.cpu().unsqueeze(-1)).T
        rel_got = float((got.to(torch.float32).cpu() - exact).norm() / exact.norm())
        rel_ref = float((ref.to(torch.float32).cpu() - exact).norm() / exact.norm())
        assert rel_got < 0.04 and rel_got <= rel_ref + 5e-3, f"rel_got={rel_got:.5f} vs rel_ref={rel_ref:.5f}"


def test_slice_half_split_and_softmax_vlm_reuse() -> None:
    """Verify `aten.slice.Tensor` half-split fusion AND 2-stage Softmax VLM in-place bank reuse."""
    torch._dynamo.reset()
    reset_compile_stats()

    rows, cols = 6, 1024
    g = torch.Generator().manual_seed(501)
    x = (torch.randn((rows, cols * 2), generator=g, dtype=torch.float32)).to(torch.bfloat16).to(DEVICE)

    def slice_swiglu(inp: torch.Tensor):
        return torch.nn.functional.silu(inp[:, :cols]) * inp[:, cols:]

    ref = slice_swiglu(x)
    got = torch.compile(slice_swiglu, backend="gaudi")(x)
    _sync()
    assert get_compile_stats()["fused_kernels"] >= 1
    torch.testing.assert_close(got.cpu(), ref.cpu(), rtol=2e-2, atol=2e-2)

    # Softmax across both VLM-cached (cols=300, 7168, 14336) and streaming fallback (16384)
    for scols in (300, 7168, 14336, 16384):
        torch._dynamo.reset()
        reset_compile_stats()
        sx = (torch.randn((4, scols), generator=g, dtype=torch.float32) * 2.0).to(torch.bfloat16).to(DEVICE)

        def sm(t: torch.Tensor):
            return torch.softmax(t, dim=-1)

        sref = sm(sx)
        sgot = torch.compile(sm, backend="gaudi")(sx)
        _sync()
        assert get_compile_stats()["fused_kernels"] >= 1
        torch.testing.assert_close(sgot.cpu(), sref.cpu(), rtol=2e-2, atol=1e-2)


def test_24core_row_scalar_st_tnsr_coherency_and_pitfall18_perf() -> None:
    """Verify 24-core parallel row-scalar `st_tnsr` coherency AND VLM-cached SwiGLU+FP8Quant speedup."""
    torch._dynamo.reset()
    reset_compile_stats()

    def fn(gate_up: torch.Tensor):
        act = torch.ops.gaudi.swiglu(gate_up, 0.0)
        return torch.ops.gaudi.fp8_row_quant(act, 240.0)

    compiled = torch.compile(fn, backend="gaudi")

    # 1. Stress-test 24-core coherency across cacheline-straddling row counts (all 24 cores active!)
    for rows in (24, 25, 32, 63, 64, 65, 128, 256):
        cols = 512
        g = torch.Generator().manual_seed(700 + rows)
        x = (torch.randn((rows, cols * 2), generator=g, dtype=torch.float32) * 1.2).to(torch.bfloat16).to(DEVICE)
        x_f32 = x.to(torch.float32).cpu()
        act_f32 = torch.nn.functional.silu(x_f32[:, :cols]) * x_f32[:, cols:]
        exact_sc = (act_f32.abs().amax(dim=-1) / 240.0).clamp(min=1e-30)
        for _ in range(10):
            got_q, got_sc = compiled(x)
            _sync()
            torch.testing.assert_close(got_sc.cpu(), exact_sc, rtol=1e-4, atol=1e-6)

    # 2. Honest HW Graph Replay timing (zero Python/Dynamo overhead):
    #    1 VLM-cached kernel vs 2 Eager kernels (both HBM baseline and Pillar-2 SRAM-promoted)
    import os

    rows, cols = 128, 3072
    x = torch.randn((rows, cols * 2), dtype=torch.bfloat16, device="cpu").to(DEVICE)
    compiled(x)
    fn(x)
    _sync()

    old_disable = os.environ.get("TORCH_GAUDIRT_DISABLE_SRAM_PROMOTE")
    old_fusion = os.environ.get("GAUDIRT_DISABLE_GRAPH_FUSION")
    try:
        os.environ["GAUDIRT_DISABLE_GRAPH_FUSION"] = "1"
        os.environ["TORCH_GAUDIRT_DISABLE_SRAM_PROMOTE"] = "1"
        with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_eager_hbm:
            fn(x)
        if old_disable is None:
            os.environ.pop("TORCH_GAUDIRT_DISABLE_SRAM_PROMOTE", None)
        else:
            os.environ["TORCH_GAUDIRT_DISABLE_SRAM_PROMOTE"] = old_disable
        with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_eager_sram:
            fn(x)
    finally:
        if old_disable is None:
            os.environ.pop("TORCH_GAUDIRT_DISABLE_SRAM_PROMOTE", None)
        else:
            os.environ["TORCH_GAUDIRT_DISABLE_SRAM_PROMOTE"] = old_disable
        if old_fusion is None:
            os.environ.pop("GAUDIRT_DISABLE_GRAPH_FUSION", None)
        else:
            os.environ["GAUDIRT_DISABLE_GRAPH_FUSION"] = old_fusion

    with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g_fused:
        compiled(x)
    assert g_eager_hbm.stats.num_tpc_ops == 2 and g_eager_hbm.stats.promoted_ephemeral_count == 0
    assert g_eager_sram.stats.num_tpc_ops == 2 and g_eager_sram.stats.promoted_ephemeral_count >= 1
    assert g_fused.stats.num_tpc_ops == 1 and g_fused.stats.promoted_ephemeral_count == 0

    for _ in range(10):
        g_eager_hbm.replay()
        g_eager_sram.replay()
        g_fused.replay()
    _sync()

    iters = 100
    t0 = time.perf_counter()
    for _ in range(iters):
        g_eager_hbm.replay()
    _sync()
    eager_hbm_us = (time.perf_counter() - t0) * 1e6 / iters

    t1 = time.perf_counter()
    for _ in range(iters):
        g_eager_sram.replay()
    _sync()
    eager_sram_us = (time.perf_counter() - t1) * 1e6 / iters

    t2 = time.perf_counter()
    for _ in range(iters):
        g_fused.replay()
    _sync()
    fused_us = (time.perf_counter() - t2) * 1e6 / iters
    g_eager_hbm.close()
    g_eager_sram.close()
    g_fused.close()

    print(
        f"\n[Pitfall #18 Check] HW Graph Replay SwiGLU+FP8Quant (128x3072): "
        f"eager_hbm={eager_hbm_us:.2f}us, eager_sram={eager_sram_us:.2f}us, "
        f"fused_vlm={fused_us:.2f}us (vs HBM {eager_hbm_us / max(fused_us, 1e-6):.2f}x, "
        f"vs SRAM {eager_sram_us / max(fused_us, 1e-6):.2f}x)"
    )
    assert fused_us < eager_hbm_us, (
        f"Pitfall #18 regression vs HBM eager: fused={fused_us:.2f}us vs eager_hbm={eager_hbm_us:.2f}us"
    )
    assert fused_us <= eager_sram_us * 1.15, (
        f"Pitfall #18 regression vs SRAM eager: fused={fused_us:.2f}us vs eager_sram={eager_sram_us:.2f}us"
    )
