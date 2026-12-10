# SPDX-License-Identifier: Apache-2.0
"""Stage 4d: PyTorch PrivateUse1 ('gaudi') peer frontend validation on Gaudi2 Mod 2.

Validates:
  1. Core PrivateUse1 semantics (`to('gaudi:2')`, zero-copy `F.linear`/`mm`, auto-sync `.cpu()`,
     async temporary tensor GC safety, `FakeTensor` meta tracing, `torch.gaudi.graph` hot-patching).
  2. Zero-copy peer-frontend interop between `torch-gaudirt` and `FlashInferGaudi` sharing ONE
     native `grt_context_t*`, ONE `Stream`, and ONE `torch.gaudi.graph`.
  3. Exact Step 1 real-weight hybrid layers (Layer 0 `GDN + 512-Expert BF16 MoE + SharedExpert`
     and Layer 3 `FullAttn + HND Paged KV + 512-Expert BF16 MoE + SharedExpert`) driven purely
     through `torch.Tensor(..., device='gaudi:2')` + `torch.gaudi.graph`, matching the exact
     same independent FP64 pointwise + L2 gates and steady-state decode latency!
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
import time
from typing import List, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import torch_gaudirt  # noqa: F401  (registers PrivateUse1 -> 'gaudi' & torch.gaudi)
import flashinfer_gaudi as fig

MODULE_ID = int(os.environ.get("FLASHINFER_GAUDI_MODULE_ID", "2"))
HYBRID_MODEL_DIR_ENV = "GAUDI_REAL_LAYER_MODEL_DIR"
DEV = f"gaudi:{MODULE_ID}"


def _get_model_dir() -> Optional[Path]:
    raw = os.environ.get(HYBRID_MODEL_DIR_ENV, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


def _to_gaudi_bf16_from_bytes(raw: bytes, shape: Tuple[int, ...]) -> torch.Tensor:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
    t_cpu = torch.from_numpy(u16).view(torch.bfloat16)
    return t_cpu.to(DEV)


def _to_numpy_u16(t: torch.Tensor) -> np.ndarray:
    return t.cpu().contiguous().view(torch.uint16).numpy().copy()


def _to_numpy_f32(t: torch.Tensor) -> np.ndarray:
    return t.cpu().float().numpy().copy()


def _bench_torch_graph(g: torch_gaudirt.GaudiGraph, warmup: int = 5, iters: int = 25) -> Tuple[float, float]:
    for _ in range(warmup):
        g.replay()
    torch.gaudi.synchronize(MODULE_ID)

    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
        torch.gaudi.synchronize(MODULE_ID)
    sync_us = (time.perf_counter() - t0) * 1e6 / iters

    t1 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.gaudi.synchronize(MODULE_ID)
    amort_us = (time.perf_counter() - t1) * 1e6 / iters
    return sync_us, amort_us


@pytest.fixture(autouse=True)
def _reap_between_tests():
    yield
    gc.collect()


# =============================================================================
# 1. Core PrivateUse1 Semantics, Auto-Sync, Async Lifetime & FakeTensor Tracing
# =============================================================================


def test_privateuse1_core_semantics_and_fake_tensor():
    torch.gaudi.set_device(MODULE_ID)
    assert torch.gaudi.current_device() == MODULE_ID

    rng = torch.Generator().manual_seed(123)
    x_cpu = torch.randn(64, 256, dtype=torch.bfloat16, generator=rng)
    w_cpu = torch.randn(512, 256, dtype=torch.bfloat16, generator=rng) * 0.05
    b_cpu = torch.randn(64, 512, dtype=torch.bfloat16, generator=rng) * 0.1

    # Zero-copy F.linear (transposed w.t() view -> MME trans_b=True) + add + auto-sync .cpu()!
    x_g = x_cpu.to(DEV)
    w_g = w_cpu.to(DEV)
    b_g = b_cpu.to(DEV)
    y_g = F.linear(x_g, w_g) + b_g
    # Immediate .cpu() with ZERO manual synchronize()!
    y_got = y_g.cpu().float()
    y_ref = (x_cpu.float() @ w_cpu.float().t()) + b_cpu.float()
    assert torch.allclose(y_got, y_ref, atol=2.5e-2, rtol=2.5e-2)

    # Async temporary tensor GC safety: drop last Python ref right after async mm!
    tmp_x = x_cpu.to(DEV)
    out_tmp = torch.empty((64, 512), dtype=torch.bfloat16, device=DEV)
    torch.mm(tmp_x, w_g.t(), out=out_tmp)
    del tmp_x
    gc.collect()
    noise = torch.empty((64, 256), dtype=torch.bfloat16, device=DEV)
    noise.fill_(3.5)
    assert torch.allclose(out_tmp.cpu().float(), x_cpu.float() @ w_cpu.float().t(), atol=2.5e-2, rtol=2.5e-2)

    # D2D copy_ & zero_ & fill_
    z = torch.zeros((16, 64), dtype=torch.bfloat16, device=DEV)
    assert float(z.cpu().float().abs().max()) == 0.0
    z.fill_(2.5)
    z2 = torch.empty_like(z)
    z2.copy_(z)
    assert torch.equal(z2.cpu(), torch.full((16, 64), 2.5, dtype=torch.bfloat16))

    # Hot-patched torch.gaudi.graph (mark_param + set_tensor + undersized rejection)
    x2_cpu = torch.randn(64, 256, dtype=torch.bfloat16, generator=rng)
    x2_g = x2_cpu.to(DEV)
    y_out1 = torch.empty((64, 512), dtype=torch.bfloat16, device=DEV)
    y_out2 = torch.empty((64, 512), dtype=torch.bfloat16, device=DEV)
    with torch.gaudi.graph(device=MODULE_ID) as g:
        sx = g.mark_param(x_g)
        sy = g.mark_param(y_out1)
        torch.mm(x_g, w_g.t(), out=y_out1)
    g.replay()
    assert torch.allclose(y_out1.cpu().float(), x_cpu.float() @ w_cpu.float().t(), atol=2.5e-2, rtol=2.5e-2)

    # Reject undersized tensor on hot-patch; prior binding stays intact!
    too_small = torch.empty((8, 256), dtype=torch.bfloat16, device=DEV)
    with pytest.raises((ValueError, RuntimeError), match="too small"):
        g.set_tensor(sx, too_small)
    g.set_tensor(sx, x2_g)
    g.set_tensor(sy, y_out2)
    g.replay()
    assert torch.allclose(y_out2.cpu().float(), x2_cpu.float() @ w_cpu.float().t(), atol=2.5e-2, rtol=2.5e-2)
    g.close()

    # Capture-mode guards: zero_, fill_, CPU<->Gaudi copy_, and .item() MUST fail cleanly during capture
    # (never execute silently out-of-band on PDMA), and capture must abort cleanly afterwards.
    cap_buf = torch.full((16, 64), 3.0, dtype=torch.bfloat16, device=DEV)
    cap_cpu = torch.ones((16, 64), dtype=torch.bfloat16)
    cap_scalar = torch.ones((1,), dtype=torch.float32, device=DEV)
    with pytest.raises(RuntimeError, match="not supported during torch.gaudi.graph capture"):
        with torch.gaudi.graph(device=MODULE_ID):
            cap_buf.zero_()
    assert not torch.gaudi.is_capturing(MODULE_ID)
    assert torch.equal(cap_buf.cpu(), torch.full((16, 64), 3.0, dtype=torch.bfloat16))

    with pytest.raises(RuntimeError, match="not supported during torch.gaudi.graph capture"):
        with torch.gaudi.graph(device=MODULE_ID):
            cap_buf.fill_(7.0)
    assert not torch.gaudi.is_capturing(MODULE_ID)
    assert torch.equal(cap_buf.cpu(), torch.full((16, 64), 3.0, dtype=torch.bfloat16))

    with pytest.raises(RuntimeError, match="not supported during torch.gaudi.graph capture"):
        with torch.gaudi.graph(device=MODULE_ID):
            cap_buf.copy_(cap_cpu)
    assert not torch.gaudi.is_capturing(MODULE_ID)

    with pytest.raises(RuntimeError, match="not supported during torch.gaudi.graph capture"):
        with torch.gaudi.graph(device=MODULE_ID):
            cap_cpu.copy_(cap_buf)
    assert not torch.gaudi.is_capturing(MODULE_ID)

    with pytest.raises(RuntimeError, match="not supported during torch.gaudi.graph capture"):
        with torch.gaudi.graph(device=MODULE_ID):
            _ = cap_scalar.item()
    assert not torch.gaudi.is_capturing(MODULE_ID)

    # Gaudi->Gaudi copy_ IS captured via 5xEDMA and honors mark_param hot-patching!
    d2d_a = torch.full((16, 64), 1.5, dtype=torch.bfloat16, device=DEV)
    d2d_b = torch.full((16, 64), -4.25, dtype=torch.bfloat16, device=DEV)
    d2d_out1 = torch.empty_like(d2d_a)
    d2d_out2 = torch.empty_like(d2d_a)
    with torch.gaudi.graph(device=MODULE_ID) as g_d2d:
        s_src = g_d2d.mark_param(d2d_a)
        s_dst = g_d2d.mark_param(d2d_out1)
        d2d_out1.copy_(d2d_a)
    d2d_out1.fill_(float("nan"))
    g_d2d.replay()
    assert torch.equal(d2d_out1.cpu(), torch.full((16, 64), 1.5, dtype=torch.bfloat16))
    g_d2d.set_tensor(s_src, d2d_b)
    g_d2d.set_tensor(s_dst, d2d_out2)
    d2d_out2.fill_(float("nan"))
    g_d2d.replay()
    assert torch.equal(d2d_out2.cpu(), torch.full((16, 64), -4.25, dtype=torch.bfloat16))
    g_d2d.close()

    # MoE zero-SRAM accounting: explicit sram_capacity_bytes=0 MUST plan pure-HBM (0 SRAM),
    # while omitted / None defaults to 48 MiB SRAM.
    p_def = torch.gaudi.moe_plan(1, 2560, 640, 512, 10)
    assert p_def["fits_in_sram"] is True and p_def["sram_workspace_bytes"] > 0
    p_zero = torch.gaudi.moe_plan(1, 2560, 640, 512, 10, sram_capacity_bytes=0)
    assert p_zero["fits_in_sram"] is False
    assert p_zero["uses_split_sram"] is False
    assert p_zero["sram_workspace_bytes"] == 0
    assert p_zero["workspace_bytes"] > 0
    with pytest.raises((ValueError, RuntimeError)):
        torch.gaudi.moe_plan(1, 2560, 640, 512, 10, sram_capacity_bytes=-1)

    # FakeTensor / Meta tracing check across custom ops (torch.compile compatibility)
    xm = torch.empty((4, 256), dtype=torch.bfloat16, device="meta")
    gm = torch.empty((256,), dtype=torch.bfloat16, device="meta")
    om = torch.empty((4, 256), dtype=torch.bfloat16, device="meta")
    rm = torch.empty((4, 256), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.rms_norm_out(xm, gm, om).shape == (4, 256)
    assert torch.ops.gaudi.rms_norm_(xm, gm).shape == (4, 256)
    torch.ops.gaudi.fused_add_rms_norm_out(xm, rm, gm, rm, om)
    assert torch.ops.gaudi.swiglu_out(torch.empty((4, 512), dtype=torch.bfloat16, device="meta"), om).shape == (4, 256)
    assert torch.ops.gaudi.gated_mul_add_out(xm, xm, om, rm, True, False).shape == (4, 256)
    qm = torch.empty((4, 8, 256), dtype=torch.bfloat16, device="meta")
    km = torch.empty((4, 2, 256), dtype=torch.bfloat16, device="meta")
    pm = torch.empty((4,), dtype=torch.int32, device="meta")
    csm = torch.empty((64, 64), dtype=torch.bfloat16, device="meta")
    torch.ops.gaudi.rotary_pos_(qm, km, pm, csm, True)


# =============================================================================
# 2. Cross-Frontend Zero-Copy Interop (torch-gaudirt + FlashInferGaudi Peer)
# =============================================================================


def test_cross_frontend_shared_grt_context_and_single_graph():
    """Verify torch-gaudirt & FlashInferGaudi share ONE grt_context_t*, ONE Stream, and ONE Graph."""
    grt_ptr = torch.gaudi.grt_context_handle(MODULE_ID)
    assert grt_ptr != 0
    with fig.GaudiContext.from_grt_handle(grt_ptr) as fig_ctx:
        assert fig_ctx.context_id == torch.gaudi.context_id(MODULE_ID)
        assert torch.gaudi.handle_count(MODULE_ID) >= 2

        seq_q, h_q, h_kv, d, ps = 16, 16, 4, 128, 16
        hidden = h_q * d
        num_pages = 16

        rng = torch.Generator().manual_seed(2028)
        x = (torch.randn(seq_q, hidden, dtype=torch.bfloat16, generator=rng) * 0.5).to(DEV)
        gamma = (torch.ones(hidden, dtype=torch.bfloat16) + 0.1).to(DEV)
        wq = (torch.randn(hidden, hidden, dtype=torch.bfloat16, generator=rng) * 0.03).to(DEV)
        kc = (torch.randn(num_pages, ps, h_kv, d, dtype=torch.bfloat16, generator=rng) * 0.4).to(DEV)
        vc = (torch.randn(num_pages, ps, h_kv, d, dtype=torch.bfloat16, generator=rng) * 0.4).to(DEV)

        # Workspace allocated as an ordinary torch.Tensor on 'gaudi:2' and passed to FlashInferGaudi!
        ws = torch.empty((2 * 1024 * 1024,), dtype=torch.uint8, device=DEV)
        x_norm = torch.empty((seq_q, hidden), dtype=torch.bfloat16, device=DEV)
        q_buf = torch.empty((seq_q, hidden), dtype=torch.bfloat16, device=DEV)
        attn_out = torch.empty((seq_q, hidden), dtype=torch.bfloat16, device=DEV)
        y_eager = torch.empty((seq_q, hidden), dtype=torch.bfloat16, device=DEV)
        y_graph = torch.empty((seq_q, hidden), dtype=torch.bfloat16, device=DEV)

        w = fig.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD", ctx=fig_ctx)
        pages_1 = [0, 3, 5, 7]
        pages_2 = [1, 4, 6, 8]
        try:
            w.plan([0, seq_q], [0, 4], pages_1, [ps], h_q, h_kv, d, ps, causal=True, max_num_pages=num_pages)

            # Eager: PyTorch ops + FlashInferGaudi PagedAttn on the SAME stream (0 manual sync!)
            sub0 = torch.gaudi.last_submit_seq(MODULE_ID)
            torch.ops.gaudi.rms_norm_out(x, gamma, x_norm, 1e-6, 0.0)
            torch.mm(x_norm, wq.t(), out=q_buf)
            w.run(q_buf.view(seq_q, h_q, d), (kc, vc), out=attn_out.view(seq_q, h_q, d))
            torch.add(attn_out, x, out=y_eager)
            assert torch.gaudi.last_submit_seq(MODULE_ID) - sub0 == 4
            eager_u16 = _to_numpy_u16(y_eager)

            # ONE single `torch.gaudi.graph` capturing BOTH PyTorch ATen/custom ops AND FlashInferGaudi!
            with torch.gaudi.graph(device=MODULE_ID) as g:
                torch.ops.gaudi.rms_norm_out(x, gamma, x_norm, 1e-6, 0.0)
                torch.mm(x_norm, wq.t(), out=q_buf)
                w.record(q_buf.view(seq_q, h_q, d), (kc, vc), out=attn_out.view(seq_q, h_q, d))
                torch.add(attn_out, x, out=y_graph)

            y_graph.fill_(float("nan"))
            sub1 = torch.gaudi.last_submit_seq(MODULE_ID)
            g.replay()
            assert torch.gaudi.last_submit_seq(MODULE_ID) - sub1 == 1
            graph_u16 = _to_numpy_u16(y_graph)
            assert int(np.sum(eager_u16 != graph_u16)) == 0, "Cross-frontend Eager vs Graph bit mismatch!"

            # Metadata-only page-ID swap updates the live torch.gaudi.graph with ZERO recompile!
            w.plan([0, seq_q], [0, 4], pages_2, [ps], h_q, h_kv, d, ps, causal=True, max_num_pages=num_pages)
            assert w.last_plan_reused_graph is True
            g.replay()
            graph_p2_u16 = _to_numpy_u16(y_graph)
            assert int(np.sum(graph_p2_u16 != graph_u16)) > 0

            # Verify exact match with Eager on pages_2
            torch.ops.gaudi.rms_norm_out(x, gamma, x_norm, 1e-6, 0.0)
            torch.mm(x_norm, wq.t(), out=q_buf)
            w.run(q_buf.view(seq_q, h_q, d), (kc, vc), out=attn_out.view(seq_q, h_q, d))
            torch.add(attn_out, x, out=y_eager)
            assert int(np.sum(_to_numpy_u16(y_eager) != graph_p2_u16)) == 0
            g.close()
        finally:
            w.end_forward()


# =============================================================================
# 3 & 4. Exact Step 1 Real-Weight Hybrid Layers Driven Purely by PyTorch!
# =============================================================================


class TorchBf16MoeSharedBlock:
    """Pure PyTorch PrivateUse1 real-weight 512-Expert BF16 MoE + SharedExpert sublayer."""

    def __init__(self, moe_w, max_tokens: int) -> None:
        self.cfg = moe_w.cfg
        H, I, Ish, E = self.cfg.hidden_size, self.cfg.moe_inter_size, self.cfg.shared_inter_size, self.cfg.num_experts
        self.gamma_mlp = _to_gaudi_bf16_from_bytes(moe_w.gamma_mlp_bf16, (H,))
        self.w_router = _to_gaudi_bf16_from_bytes(moe_w.w_router_bf16, (E, H))
        self.w13 = torch.from_numpy(moe_w.w13_fcd_u16.copy()).view(torch.bfloat16).to(DEV)
        self.w2 = torch.from_numpy(moe_w.w2_fcd_u16.copy()).view(torch.bfloat16).to(DEV)
        self.w_sh_gu = _to_gaudi_bf16_from_bytes(moe_w.w_sh_gu_bf16, (2 * Ish, H))
        self.w_sh_down = _to_gaudi_bf16_from_bytes(moe_w.w_sh_down_bf16, (H, Ish))
        self.w_sh_gate = _to_gaudi_bf16_from_bytes(moe_w.w_sh_gate_bf16, (1, H))

        self._h_mid = torch.empty((max_tokens, H), dtype=torch.bfloat16, device=DEV)
        self._ffn_in = torch.empty((max_tokens, H), dtype=torch.bfloat16, device=DEV)
        self._moe_out = torch.empty((max_tokens, H), dtype=torch.bfloat16, device=DEV)
        self._sh_gu = torch.empty((max_tokens, 2 * Ish), dtype=torch.bfloat16, device=DEV)
        self._sh_act = torch.empty((max_tokens, Ish), dtype=torch.bfloat16, device=DEV)
        self._sh_down = torch.empty((max_tokens, H), dtype=torch.bfloat16, device=DEV)
        self._sh_gate = torch.empty((max_tokens, 1), dtype=torch.float32, device=DEV)

        p_max = torch.gaudi.moe_plan(
            max_tokens, H, I, E, self.cfg.top_k,
            quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
            sram_capacity_bytes=torch.gaudi.sram_capacity(MODULE_ID),
        )
        self._moe_ws = (
            torch.empty((p_max["workspace_bytes"],), dtype=torch.uint8, device=DEV)
            if not p_max["fits_in_sram"] else None
        )

    def forward(self, attn_out: torch.Tensor, residual_in: torch.Tensor, y_out: torch.Tensor) -> None:
        t = attn_out.size(0)
        h_mid = self._h_mid[:t]
        ffn_in = self._ffn_in[:t]
        moe_out = self._moe_out[:t]
        sh_gu = self._sh_gu[:t]
        sh_act = self._sh_act[:t]
        sh_down = self._sh_down[:t]
        sh_gate = self._sh_gate[:t]

        torch.ops.gaudi.fused_add_rms_norm_out(
            attn_out, residual_in, self.gamma_mlp, h_mid, ffn_in, self.cfg.rms_norm_eps, 0.0
        )
        plan = torch.gaudi.moe_plan(
            t, self.cfg.hidden_size, self.cfg.moe_inter_size, self.cfg.num_experts, self.cfg.top_k,
            quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
            sram_capacity_bytes=torch.gaudi.sram_capacity(MODULE_ID),
        )
        ws = None if plan["fits_in_sram"] else self._moe_ws
        torch.ops.gaudi.moe_block_out(
            ffn_in, self.w_router, self.w13, self.w2, moe_out, self.cfg.top_k,
            None, None, None, h_mid, ws, 0, 0, "bf16", "softmax", "silu", "auto", 0, True, 1.0, 0.0,
        )
        torch.mm(ffn_in, self.w_sh_gu.t(), out=sh_gu)
        torch.ops.gaudi.gemm_out(ffn_in, self.w_sh_gate, sh_gate, True, False)
        torch.ops.gaudi.swiglu_out(sh_gu, sh_act)
        torch.mm(sh_act, self.w_sh_down.t(), out=sh_down)
        torch.ops.gaudi.gated_mul_add_out(sh_down, sh_gate, y_out, moe_out, True, True)


@pytest.mark.skipif(
    _get_model_dir() is None,
    reason=f"Set {HYBRID_MODEL_DIR_ENV} to run PyTorch real-weight hybrid layer tests",
)
def test_torch_real_hybrid_linear_attn_plus_moe_layer():
    from test_real_qwen_linear_attn_layer import (
        linear_attn_forward_ref_f64,
        load_real_linear_attn_layer,
    )
    from test_real_hybrid_layers import (
        _assert_pointwise_and_l2,
        _bf16_bytes_to_f64,
        _load_bf16_moe_shared,
        _moe_shared_forward_ref_f64,
        _quantize_bf16_f32,
        _read_safetensors_raw,
        _rms_norm_f64,
    )

    mdir = _get_model_dir()
    assert mdir is not None

    lin_w = load_real_linear_attn_layer(mdir, layer_idx=0)
    moe_w = _load_bf16_moe_shared(mdir, layer_idx=0)
    cfg = lin_w.cfg
    H = cfg.hidden_size

    raw_hc = _read_safetensors_raw(mdir, ["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"])
    gamma_attn_bf16 = raw_hc["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"][2][: H * 2]
    gamma_attn_f64 = _bf16_bytes_to_f64(gamma_attn_bf16, (H,))

    rng = np.random.default_rng(4242)
    t_pre, n_dec = 128, 4
    x_pre_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(t_pre, H)).astype(np.float32))
    x_dec_h = [_quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, H)).astype(np.float32)) for _ in range(n_dec)]

    # Independent FP64 CPU reference (identical to Step 1!)
    cs_ref = np.zeros((cfg.conv_state_len, cfg.qkv_dim), dtype=np.float64)
    ss_ref = np.zeros((cfg.num_v_heads, cfg.head_v_dim, cfg.head_k_dim), dtype=np.float64)
    hn_pre = _rms_norm_f64(x_pre_h.astype(np.float64), gamma_attn_f64, cfg.rms_norm_eps)
    ao_pre_ref, cs_ref, ss_ref = linear_attn_forward_ref_f64(lin_w, hn_pre.astype(np.float32), cs_ref, ss_ref)
    y_pre_ref = _moe_shared_forward_ref_f64(moe_w, ao_pre_ref, x_pre_h.astype(np.float64))

    y_dec_refs: List[np.ndarray] = []
    for step in range(n_dec):
        hn = _rms_norm_f64(x_dec_h[step].astype(np.float64), gamma_attn_f64, cfg.rms_norm_eps)
        ao, cs_ref, ss_ref = linear_attn_forward_ref_f64(lin_w, hn.astype(np.float32), cs_ref, ss_ref)
        y_dec_refs.append(_moe_shared_forward_ref_f64(moe_w, ao, x_dec_h[step].astype(np.float64)))

    # Upload real weights as PyTorch PrivateUse1 tensors
    gamma_attn = _to_gaudi_bf16_from_bytes(gamma_attn_bf16, (H,))
    w_qkv = _to_gaudi_bf16_from_bytes(lin_w.in_proj_qkv_bf16, (cfg.qkv_dim, H))
    w_z = _to_gaudi_bf16_from_bytes(lin_w.in_proj_z_bf16, (cfg.v_dim, H))
    w_a = _to_gaudi_bf16_from_bytes(lin_w.in_proj_a_bf16, (cfg.num_v_heads, H))
    w_b = _to_gaudi_bf16_from_bytes(lin_w.in_proj_b_bf16, (cfg.num_v_heads, H))
    w_conv = _to_gaudi_bf16_from_bytes(lin_w.conv1d_weight_fcd_bf16, (cfg.conv_kernel_dim, cfg.qkv_dim))
    a_log = _to_gaudi_bf16_from_bytes(lin_w.a_log_bf16, (cfg.num_v_heads,))
    dt_bias = _to_gaudi_bf16_from_bytes(lin_w.dt_bias_bf16, (cfg.num_v_heads,))
    norm_w = _to_gaudi_bf16_from_bytes(lin_w.norm_weight_bf16, (cfg.head_v_dim,))
    w_out = _to_gaudi_bf16_from_bytes(lin_w.out_proj_bf16, (H, cfg.v_dim))
    moe_block = TorchBf16MoeSharedBlock(moe_w, max_tokens=t_pre)

    # Persistent states & scratch
    conv_state = torch.zeros((2, cfg.conv_state_len, cfg.qkv_dim), dtype=torch.bfloat16, device=DEV)
    ssm_state = torch.zeros((2, cfg.num_v_heads, cfg.head_v_dim, cfg.head_k_dim), dtype=torch.float32, device=DEV)
    hn_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=DEV)
    ao_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=DEV)
    qkv_buf = torch.empty((t_pre, cfg.qkv_dim), dtype=torch.bfloat16, device=DEV)
    qkv_c_buf = torch.empty((t_pre, cfg.qkv_dim), dtype=torch.bfloat16, device=DEV)
    z_buf = torch.empty((t_pre, cfg.v_dim), dtype=torch.bfloat16, device=DEV)
    a_raw_buf = torch.empty((t_pre, cfg.num_v_heads), dtype=torch.float32, device=DEV)
    b_raw_buf = torch.empty((t_pre, cfg.num_v_heads), dtype=torch.float32, device=DEV)
    g_buf = torch.empty((t_pre, cfg.num_v_heads), dtype=torch.float32, device=DEV)
    beta_buf = torch.empty((t_pre, cfg.num_v_heads), dtype=torch.float32, device=DEV)
    q_buf = torch.empty((t_pre, cfg.num_k_heads, cfg.head_k_dim), dtype=torch.bfloat16, device=DEV)
    k_buf = torch.empty((t_pre, cfg.num_k_heads, cfg.head_k_dim), dtype=torch.bfloat16, device=DEV)
    v_buf = torch.empty((t_pre, cfg.num_v_heads, cfg.head_v_dim), dtype=torch.bfloat16, device=DEV)
    attn_buf = torch.empty((t_pre, cfg.num_v_heads, cfg.head_v_dim), dtype=torch.bfloat16, device=DEV)
    norm_buf = torch.empty((t_pre, cfg.v_dim), dtype=torch.bfloat16, device=DEV)

    qsl_pre = torch.tensor([0, t_pre], dtype=torch.int32).to(DEV)
    qsl_dec = torch.tensor([0, 1], dtype=torch.int32).to(DEV)
    cache_idx = torch.tensor([1], dtype=torch.int32).to(DEV)
    his_false = torch.tensor([0], dtype=torch.int32).to(DEV)
    his_true = torch.tensor([1], dtype=torch.int32).to(DEV)

    x_pre_t = torch.from_numpy(x_pre_h).to(torch.bfloat16).to(DEV)
    y_pre_t = torch.empty((t_pre, H), dtype=torch.bfloat16, device=DEV)
    x_dec_ts = [torch.from_numpy(a).to(torch.bfloat16).to(DEV) for a in x_dec_h]
    y_dec_ts = [torch.empty((1, H), dtype=torch.bfloat16, device=DEV) for _ in range(n_dec)]

    def run_layer(x_in: torch.Tensor, y_out: torch.Tensor, is_prefill: bool) -> None:
        t = x_in.size(0)
        hn = hn_buf[:t]
        ao = ao_buf[:t]
        qkv = qkv_buf[:t]
        qkv_c = qkv_c_buf[:t]
        z = z_buf[:t]
        a_raw = a_raw_buf[:t]
        b_raw = b_raw_buf[:t]
        log_g = g_buf[:t]
        beta = beta_buf[:t]
        attn = attn_buf[:t]
        n_out = norm_buf[:t]

        torch.ops.gaudi.rms_norm_out(x_in, gamma_attn, hn, cfg.rms_norm_eps, 0.0)
        torch.mm(hn, w_qkv.t(), out=qkv)
        torch.ops.gaudi.gemm_out(hn, w_a, a_raw, True, False)
        torch.ops.gaudi.gemm_out(hn, w_b, b_raw, True, False)
        torch.mm(hn, w_z.t(), out=z)

        if is_prefill:
            torch.ops.gaudi.causal_conv1d_prefill_out(
                qkv, w_conv, None, qsl_pre, cache_idx, his_false, conv_state, qkv_c, True, -1
            )
            torch.ops.gaudi.delta_rule_prepare_gates_out(a_raw, b_raw, a_log, dt_bias, log_g, beta)
            qb, kb, vb = cfg.q_dim * 2, cfg.k_dim * 2, cfg.v_dim * 2
            rs = cfg.qkv_dim * 2
            torch.ops.gaudi.edma_copy_2d_(q_buf[:t], qkv_c, qb, t, qb, rs, 0, 0)
            torch.ops.gaudi.edma_copy_2d_(k_buf[:t], qkv_c, kb, t, kb, rs, 0, qb)
            torch.ops.gaudi.edma_copy_2d_(v_buf[:t], qkv_c, vb, t, vb, rs, 0, qb + kb)
            torch.ops.gaudi.delta_rule_prefill_wy_out(
                q_buf[:t], k_buf[:t], v_buf[:t], log_g, beta,
                qsl_pre, cache_idx, his_false, ssm_state, attn, True, None, -1,
            )
        else:
            torch.ops.gaudi.causal_conv1d_update_out(
                qkv, w_conv, None, cache_idx, conv_state, qkv_c, True, -1
            )
            torch.ops.gaudi.delta_rule_prepare_gates_out(a_raw, b_raw, a_log, dt_bias, log_g, beta)
            flat = qkv_c.view(-1)
            q_v = flat[: cfg.q_dim].view(1, cfg.num_k_heads, cfg.head_k_dim)
            k_v = flat[cfg.q_dim : cfg.q_dim + cfg.k_dim].view(1, cfg.num_k_heads, cfg.head_k_dim)
            v_v = flat[cfg.q_dim + cfg.k_dim :].view(1, cfg.num_v_heads, cfg.head_v_dim)
            torch.ops.gaudi.delta_rule_recurrent_out(
                q_v, k_v, v_v, log_g, beta,
                qsl_dec, cache_idx, his_true, ssm_state, attn, "scalar", True, None, -1,
            )

        torch.ops.gaudi.rms_norm_gated_out(
            attn.view(t * cfg.num_v_heads, cfg.head_v_dim),
            z.view(t * cfg.num_v_heads, cfg.head_v_dim),
            norm_w,
            n_out.view(t * cfg.num_v_heads, cfg.head_v_dim),
            cfg.rms_norm_eps, False, True,
        )
        torch.mm(n_out, w_out.t(), out=ao)
        moe_block.forward(ao, x_in, y_out)

    # --- Mode 1: PyTorch Eager ---
    conv_state.zero_()
    ssm_state.zero_()
    y_pre_t.fill_(float("nan"))
    s0 = torch.gaudi.last_submit_seq(MODULE_ID)
    run_layer(x_pre_t, y_pre_t, is_prefill=True)
    eager_pre_submits = torch.gaudi.last_submit_seq(MODULE_ID) - s0
    y_pre_eager_u16 = _to_numpy_u16(y_pre_t)
    y_pre_eager_f32 = _to_numpy_f32(y_pre_t)

    y_dec_eager_u16, y_dec_eager_f32 = [], []
    eager_dec_submits = 0
    for step in range(n_dec):
        y_dec_ts[step].fill_(float("nan"))
        sd0 = torch.gaudi.last_submit_seq(MODULE_ID)
        run_layer(x_dec_ts[step], y_dec_ts[step], is_prefill=False)
        eager_dec_submits = torch.gaudi.last_submit_seq(MODULE_ID) - sd0
        y_dec_eager_u16.append(_to_numpy_u16(y_dec_ts[step]))
        y_dec_eager_f32.append(_to_numpy_f32(y_dec_ts[step]))
    cs_eager_u16 = _to_numpy_u16(conv_state)[1]
    ss_eager_f32 = _to_numpy_f32(ssm_state)[1]

    # --- Mode 2: Whole-Layer Single `torch.gaudi.graph` with hot-patched input/output! ---
    with torch.gaudi.graph(device=MODULE_ID) as g_pre:
        sp_x = g_pre.mark_param(x_pre_t)
        sp_y = g_pre.mark_param(y_pre_t)
        run_layer(x_pre_t, y_pre_t, is_prefill=True)

    with torch.gaudi.graph(device=MODULE_ID) as g_dec:
        sd_x = g_dec.mark_param(x_dec_ts[0])
        sd_y = g_dec.mark_param(y_dec_ts[0])
        run_layer(x_dec_ts[0], y_dec_ts[0], is_prefill=False)

    try:
        conv_state.zero_()
        ssm_state.zero_()
        y_pre_t.fill_(float("nan"))
        g_pre.set_tensor(sp_x, x_pre_t)
        g_pre.set_tensor(sp_y, y_pre_t)
        sp0 = torch.gaudi.last_submit_seq(MODULE_ID)
        g_pre.replay()
        assert torch.gaudi.last_submit_seq(MODULE_ID) - sp0 == 1
        assert int(np.sum(y_pre_eager_u16 != _to_numpy_u16(y_pre_t))) == 0

        for step in range(n_dec):
            y_dec_ts[step].fill_(float("nan"))
            g_dec.set_tensor(sd_x, x_dec_ts[step])
            g_dec.set_tensor(sd_y, y_dec_ts[step])
            sd1 = torch.gaudi.last_submit_seq(MODULE_ID)
            g_dec.replay()
            assert torch.gaudi.last_submit_seq(MODULE_ID) - sd1 == 1
            assert int(np.sum(y_dec_eager_u16[step] != _to_numpy_u16(y_dec_ts[step]))) == 0

        assert int(np.sum(cs_eager_u16 != _to_numpy_u16(conv_state)[1])) == 0
        assert int(np.sum(ss_eager_f32.view(np.uint32) != _to_numpy_f32(ssm_state)[1].view(np.uint32))) == 0

        # Exact Step 1 FP64 Pointwise + L2 Gates!
        pre_max, pre_l2 = _assert_pointwise_and_l2(
            y_pre_eager_f32, y_pre_ref, atol=3.0e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
            label="PyTorch Hybrid Layer 0 (GDN+512MoE) prefill(T=128)",
        )
        dec_max, dec_l2 = 0.0, 0.0
        for step in range(n_dec):
            dm, dl = _assert_pointwise_and_l2(
                y_dec_eager_f32[step], y_dec_refs[step], atol=3.0e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
                label=f"PyTorch Hybrid Layer 0 decode[{step}]",
            )
            dec_max, dec_l2 = max(dec_max, dm), max(dec_l2, dl)
        ss_max, ss_l2 = _assert_pointwise_and_l2(
            ss_eager_f32, ss_ref, atol=1.5e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
            label="PyTorch Hybrid Layer 0 ssm_state",
        )

        pre_sync, pre_amort = _bench_torch_graph(g_pre, warmup=3, iters=10)
        dec_sync, dec_amort = _bench_torch_graph(g_dec, warmup=5, iters=30)
        print(
            f"\n  [PyTorch PrivateUse1 Real Hybrid Layer 0: GDN + 512-Expert BF16 MoE + SharedExpert]\n"
            f"    Eager vs torch.gaudi.graph      : 0 bit diffs (prefill, 4x decode, conv_state, ssm_state)\n"
            f"    Host submits (Eager -> Graph)   : prefill {eager_pre_submits} -> 1, decode {eager_dec_submits} -> 1\n"
            f"    Prefill(T=128) vs FP64          : max_abs={pre_max:.4e}, l2_rel={pre_l2:.4e}\n"
            f"    Decode(4 steps) vs FP64         : worst max_abs={dec_max:.4e}, l2_rel={dec_l2:.4e}\n"
            f"    Final ssm_state vs FP64         : max_abs={ss_max:.4e}, l2_rel={ss_l2:.4e}\n"
            f"    Prefill(T=128) Graph latency    : sync={pre_sync:.1f} us, amort={pre_amort:.1f} us\n"
            f"    Decode(T=1) Graph latency       : sync={dec_sync:.1f} us, amort={dec_amort:.1f} us"
        )
    finally:
        g_pre.close()
        g_dec.close()


@pytest.mark.skipif(
    _get_model_dir() is None,
    reason=f"Set {HYBRID_MODEL_DIR_ENV} to run PyTorch real-weight hybrid layer tests",
)
def test_torch_real_hybrid_full_attn_plus_moe_layer():
    from test_real_hybrid_layers import (
        _assert_pointwise_and_l2,
        _build_cos_sin_cache,
        _full_attn_step_ref_f64,
        _load_bf16_moe_shared,
        _load_real_full_attn_layer,
        _moe_shared_forward_ref_f64,
        _quantize_bf16_f32,
    )

    mdir = _get_model_dir()
    assert mdir is not None

    attn_w = _load_real_full_attn_layer(mdir, layer_idx=3)
    moe_w = _load_bf16_moe_shared(mdir, layer_idx=3)
    cfg = attn_w.cfg
    H, Hq, Hkv, D = cfg.hidden_size, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim

    rng = np.random.default_rng(3030)
    t_pre, n_dec = 128, 4
    page_size, max_pages, max_pos = 16, 32, 512

    cos_sin_bf16, cos_sin_f64 = _build_cos_sin_cache(max_pos, cfg.rotary_dim, cfg.rope_theta)
    x_pre_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(t_pre, H)).astype(np.float32))
    x_dec_h = [_quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, H)).astype(np.float32)) for _ in range(n_dec)]

    k_hist: List[np.ndarray] = []
    v_hist: List[np.ndarray] = []
    ao_pre_ref = _full_attn_step_ref_f64(
        attn_w, x_pre_h.astype(np.float64), np.arange(t_pre, dtype=np.int32), cos_sin_f64, k_hist, v_hist
    )
    y_pre_ref = _moe_shared_forward_ref_f64(moe_w, ao_pre_ref, x_pre_h.astype(np.float64))
    y_dec_refs: List[np.ndarray] = []
    for step in range(n_dec):
        ao_s = _full_attn_step_ref_f64(
            attn_w, x_dec_h[step].astype(np.float64), np.array([t_pre + step], dtype=np.int32),
            cos_sin_f64, k_hist, v_hist,
        )
        y_dec_refs.append(_moe_shared_forward_ref_f64(moe_w, ao_s, x_dec_h[step].astype(np.float64)))

    phys_pages = [11, 3, 27, 5, 19, 1, 24, 9, 14]
    pre_pages = phys_pages[:8]

    # Borrow PyTorch's native grt_context_t* directly into FlashInferGaudi (ZERO-COPY PEER INTEROP!)
    with fig.GaudiContext.from_grt_handle(torch.gaudi.grt_context_handle(MODULE_ID)) as fig_ctx:
        gamma_attn = _to_gaudi_bf16_from_bytes(attn_w.gamma_attn_bf16, (H,))
        w_q = _to_gaudi_bf16_from_bytes(attn_w.w_q_bf16, (Hq * D, H))
        w_gate = _to_gaudi_bf16_from_bytes(attn_w.w_gate_bf16, (Hq * D, H))
        w_k = _to_gaudi_bf16_from_bytes(attn_w.w_k_bf16, (Hkv * D, H))
        w_v = _to_gaudi_bf16_from_bytes(attn_w.w_v_bf16, (Hkv * D, H))
        w_o = _to_gaudi_bf16_from_bytes(attn_w.w_o_bf16, (H, Hq * D))
        q_norm = _to_gaudi_bf16_from_bytes(attn_w.q_norm_bf16, (D,))
        k_norm = _to_gaudi_bf16_from_bytes(attn_w.k_norm_bf16, (D,))
        cos_sin = _to_gaudi_bf16_from_bytes(cos_sin_bf16, (max_pos, cfg.rotary_dim))
        moe_block = TorchBf16MoeSharedBlock(moe_w, max_tokens=t_pre)

        k_cache = torch.zeros((max_pages, Hkv, page_size, D), dtype=torch.bfloat16, device=DEV)
        v_cache = torch.zeros((max_pages, Hkv, page_size, D), dtype=torch.bfloat16, device=DEV)
        ws_pre = torch.empty((1024 * 1024,), dtype=torch.uint8, device=DEV)
        ws_dec = torch.empty((1024 * 1024,), dtype=torch.uint8, device=DEV)
        w_pre = fig.BatchPrefillWithPagedKVCacheWrapper(ws_pre, kv_layout="HND", ctx=fig_ctx)
        w_dec = fig.BatchDecodeWithPagedKVCacheWrapper(ws_dec, kv_layout="HND", ctx=fig_ctx)

        hn_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=DEV)
        q_buf = torch.empty((t_pre, Hq, D), dtype=torch.bfloat16, device=DEV)
        g_buf = torch.empty((t_pre, Hq, D), dtype=torch.bfloat16, device=DEV)
        k_buf = torch.empty((t_pre, Hkv, D), dtype=torch.bfloat16, device=DEV)
        v_buf = torch.empty((t_pre, Hkv, D), dtype=torch.bfloat16, device=DEV)
        ao_buf = torch.empty((t_pre, Hq, D), dtype=torch.bfloat16, device=DEV)
        ag_buf = torch.empty((t_pre, Hq * D), dtype=torch.bfloat16, device=DEV)
        o_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=DEV)

        x_pre_t = torch.from_numpy(x_pre_h).to(torch.bfloat16).to(DEV)
        y_pre_t = torch.empty((t_pre, H), dtype=torch.bfloat16, device=DEV)
        x_dec_ts = [torch.from_numpy(a).to(torch.bfloat16).to(DEV) for a in x_dec_h]
        y_dec_ts = [torch.empty((1, H), dtype=torch.bfloat16, device=DEV) for _ in range(n_dec)]

        pre_slots = fig.build_append_slots(
            [0] * t_pre, list(range(t_pre)), [0, 8], pre_pages, [page_size],
            page_size=page_size, num_kv_heads=Hkv, max_num_pages=max_pages, kv_layout="HND",
        )
        pos_pre = torch.arange(t_pre, dtype=torch.int32).to(DEV)
        slots_pre = torch.tensor(pre_slots, dtype=torch.int32).to(DEV)

        def run_full_layer(x_in: torch.Tensor, y_out: torch.Tensor, pos_t: torch.Tensor,
                           slots_t: torch.Tensor, wrapper, *, use_record: bool) -> None:
            t = x_in.size(0)
            hn = hn_buf[:t]
            q = q_buf[:t]
            gate = g_buf[:t]
            k = k_buf[:t]
            v = v_buf[:t]
            ao = ao_buf[:t]
            ag = ag_buf[:t]
            o = o_buf[:t]

            torch.ops.gaudi.rms_norm_out(x_in, gamma_attn, hn, cfg.rms_norm_eps, 0.0)
            torch.mm(hn, w_q.t(), out=q.view(t, Hq * D))
            torch.mm(hn, w_gate.t(), out=gate.view(t, Hq * D))
            torch.mm(hn, w_k.t(), out=k.view(t, Hkv * D))
            torch.mm(hn, w_v.t(), out=v.view(t, Hkv * D))
            torch.ops.gaudi.rms_norm_(q.view(t * Hq, D), q_norm, cfg.rms_norm_eps, 1.0)
            torch.ops.gaudi.rms_norm_(k.view(t * Hkv, D), k_norm, cfg.rms_norm_eps, 1.0)
            torch.ops.gaudi.rotary_pos_(q, k, pos_t, cos_sin, True)
            fig.append_paged_kv_cache_with_slots(k, v, slots_t, (k_cache, v_cache), kv_layout="HND", ctx=fig_ctx)
            if use_record:
                wrapper.record(q, (k_cache, v_cache), out=ao)
            else:
                wrapper.run(q, (k_cache, v_cache), out=ao)
            torch.ops.gaudi.gated_mul_add_out(ao.view(t, Hq * D), gate.view(t, Hq * D), ag, None, True, False)
            torch.mm(ag, w_o.t(), out=o)
            moe_block.forward(o, x_in, y_out)

        try:
            w_pre.plan([0, t_pre], [0, 8], pre_pages, [page_size], Hq, Hkv, D, page_size, causal=True, max_num_pages=max_pages)

            # Eager: Prefill + 4 Decode steps
            k_cache.zero_()
            v_cache.zero_()
            y_pre_t.fill_(float("nan"))
            run_full_layer(x_pre_t, y_pre_t, pos_pre, slots_pre, w_pre, use_record=False)
            y_pre_eager_u16 = _to_numpy_u16(y_pre_t)
            y_pre_eager_f32 = _to_numpy_f32(y_pre_t)

            y_dec_eager_u16, y_dec_eager_f32 = [], []
            pos_dec_ts, slots_dec_ts = [], []
            for step in range(n_dec):
                pv = t_pre + step
                ll = step + 1
                ds = fig.build_append_slots(
                    [0], [pv], [0, 9], phys_pages, [ll],
                    page_size=page_size, num_kv_heads=Hkv, max_num_pages=max_pages, kv_layout="HND",
                )
                pt = torch.tensor([pv], dtype=torch.int32).to(DEV)
                st = torch.tensor(ds, dtype=torch.int32).to(DEV)
                pos_dec_ts.append(pt)
                slots_dec_ts.append(st)
                w_dec.plan([0, 9], phys_pages, [ll], Hq, Hkv, D, page_size, max_num_pages=max_pages)
                y_dec_ts[step].fill_(float("nan"))
                run_full_layer(x_dec_ts[step], y_dec_ts[step], pt, st, w_dec, use_record=False)
                y_dec_eager_u16.append(_to_numpy_u16(y_dec_ts[step]))
                y_dec_eager_f32.append(_to_numpy_f32(y_dec_ts[step]))

            # Whole-layer Single `torch.gaudi.graph` (PyTorch ATen + custom ops + FlashInferGaudi!)
            k_cache.zero_()
            v_cache.zero_()
            with torch.gaudi.graph(device=MODULE_ID) as g_pre:
                g_pre.mark_param(x_pre_t)
                g_pre.mark_param(y_pre_t)
                run_full_layer(x_pre_t, y_pre_t, pos_pre, slots_pre, w_pre, use_record=True)

            y_pre_t.fill_(float("nan"))
            g_pre.replay()
            assert int(np.sum(y_pre_eager_u16 != _to_numpy_u16(y_pre_t))) == 0

            for step in range(n_dec - 1):
                w_dec.plan([0, 9], phys_pages, [step + 1], Hq, Hkv, D, page_size, max_num_pages=max_pages)
                run_full_layer(x_dec_ts[step], y_dec_ts[step], pos_dec_ts[step], slots_dec_ts[step], w_dec, use_record=False)
            torch.gaudi.synchronize(MODULE_ID)

            w_dec.plan([0, 9], phys_pages, [n_dec], Hq, Hkv, D, page_size, max_num_pages=max_pages)
            with torch.gaudi.graph(device=MODULE_ID) as g_dec:
                g_dec.mark_param(x_dec_ts[-1])
                g_dec.mark_param(y_dec_ts[-1])
                run_full_layer(x_dec_ts[-1], y_dec_ts[-1], pos_dec_ts[-1], slots_dec_ts[-1], w_dec, use_record=True)

            try:
                y_dec_ts[-1].fill_(float("nan"))
                g_dec.replay()
                assert int(np.sum(y_dec_eager_u16[-1] != _to_numpy_u16(y_dec_ts[-1]))) == 0

                # Exact Step 1 FP64 Pointwise + L2 Gates!
                pre_max, pre_l2 = _assert_pointwise_and_l2(
                    y_pre_eager_f32, y_pre_ref, atol=3.0e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
                    label="PyTorch Hybrid Layer 3 (FullAttn+512MoE) prefill(T=128)",
                )
                dec_max, dec_l2 = 0.0, 0.0
                for step in range(n_dec):
                    dm, dl = _assert_pointwise_and_l2(
                        y_dec_eager_f32[step], y_dec_refs[step], atol=3.0e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
                        label=f"PyTorch Hybrid Layer 3 decode[{step}]",
                    )
                    dec_max, dec_l2 = max(dec_max, dm), max(dec_l2, dl)

                pre_sync, pre_amort = _bench_torch_graph(g_pre, warmup=3, iters=10)
                dec_sync, dec_amort = _bench_torch_graph(g_dec, warmup=5, iters=30)
                print(
                    f"\n  [PyTorch PrivateUse1 + FlashInferGaudi Peer Real Hybrid Layer 3: FullAttn(D=256) + 512-Expert MoE]\n"
                    f"    Eager vs torch.gaudi.graph      : 0 bit diffs (prefill T=128 & decode T=1)\n"
                    f"    Prefill(T=128) vs FP64          : max_abs={pre_max:.4e}, l2_rel={pre_l2:.4e}\n"
                    f"    Decode(4 steps) vs FP64         : worst max_abs={dec_max:.4e}, l2_rel={dec_l2:.4e}\n"
                    f"    Prefill(T=128) Graph latency    : sync={pre_sync:.1f} us, amort={pre_amort:.1f} us\n"
                    f"    Decode(T=1) Graph latency       : sync={dec_sync:.1f} us, amort={dec_amort:.1f} us"
                )
            finally:
                g_pre.close()
                g_dec.close()
        finally:
            w_pre.end_forward()
            w_dec.end_forward()
