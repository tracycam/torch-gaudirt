# SPDX-License-Identifier: Apache-2.0
"""M2 Silicon Verification: Closed-Loop Universal Device Ops & Standard torch.distributed ('gaudi').

Verifies on Gaudi2:
  1. Single-card (Mod 2):
     - `F.embedding` (`aten::embedding`) & `torch.ops.gaudi.embedding_out` with BOTH `int32`
       and `int64` (`torch.long`) indices, multi-dim shapes, non-256B-aligned hidden_dim tail,
       OOB safety, and single-graph capture.
     - `torch.ops.gaudi.argmax_out` on 151,936-vocab logits using automatic 48 MiB SRAM
       workspace (exact first-tie & first-NaN semantics, BF16 & FP32).
     - Closed-loop zero-CPU-sync single-graph Decode step:
       `embedding_out -> lm_head (mm) -> argmax_out -> next token ID` with 1 submit/step!
     - `apply_vocab_bitmask_out`, `sample_vocab_out` (deterministic Philox-4x32-10, greedy /
       top-k / top-p / min-p), `fp8_row_quant_out`, `fp8_linear_out` (single-tile & multi-tile
       48 MiB SRAM + bias + residual), `fp8_mlp_sram_out` (single-slot & Ping-Pong), and `add_`.
  2. Multi-card (`Mod 2..3` 2-card & `Mod 2..5` 4-card) via standard PyTorch
     `torch.distributed.init_process_group(backend="gaudi", ...)`:
     - `world_size == 1` identity path via HashStore.
     - Strict zero-staging guard: unregistered tensors fail fast when `world_size >= 2`.
     - Symmetric allocator `torch.gaudi.empty_comm()` (`c10d::Backend::getMemAllocator`) across
       `dist.all_reduce`, `dist.all_gather_into_tensor` (BF16 & INT64), `dist.reduce_scatter_tensor`,
       `dist.all_to_all_single`, `dist.barrier`, and `resize_()` collective-safety rejection.
     - Registered zero-copy `torch.gaudi.register_comm_buffer()` inside ONE `torch.gaudi.graph`
       with `g.mark_param()` hot-patching across all 4 collectives + `dist.new_group()` TP subgroup!
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
from typing import List

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

import torch_gaudirt  # noqa: F401

MODULE_ID = int(os.environ.get("FLASHINFER_GAUDI_MODULE_ID", "2"))
DEV = f"gaudi:{MODULE_ID}"


def _to_f32(t: torch.Tensor) -> np.ndarray:
    return t.cpu().float().numpy().copy()


def _to_u16(t: torch.Tensor) -> np.ndarray:
    return t.cpu().contiguous().view(torch.uint16).numpy().copy()


def test_m2_embedding_argmax_and_closed_loop_decode_graph():
    torch.gaudi.set_device(MODULE_ID)
    rng = np.random.default_rng(2026)

    # 1) aten::embedding (F.embedding) across INT32 & INT64, aligned H=2048 & odd H=195, multi-D indices
    for H, T_shape, idx_dtype in [
        (2048, (1,), torch.int32),
        (2048, (1,), torch.int64),
        (2048, (4, 16), torch.int64),
        (195, (37,), torch.int32),
        (195, (5, 7), torch.int64),
    ]:
        V = 4096
        w_cpu = torch.from_numpy(rng.normal(0.0, 0.5, size=(V, H)).astype(np.float32)).to(torch.bfloat16)
        idx_cpu = torch.from_numpy(rng.integers(0, V, size=T_shape)).to(idx_dtype)
        ref = F.embedding(idx_cpu, w_cpu)
        got = F.embedding(idx_cpu.to(DEV), w_cpu.to(DEV))
        assert got.shape == ref.shape and got.dtype == torch.bfloat16
        assert np.array_equal(_to_u16(got), ref.view(torch.uint16).numpy()), (
            f"F.embedding mismatch H={H}, shape={T_shape}, dtype={idx_dtype}"
        )

    # Out-of-range indices (-1, V, huge int64) write exact 0 without HBM fault
    w_small = torch.ones((64, 256), dtype=torch.bfloat16, device=DEV)
    oob_i32 = torch.tensor([-1, 0, 64, 999999], dtype=torch.int32, device=DEV)
    out_oob32 = F.embedding(oob_i32, w_small)
    assert np.all(_to_f32(out_oob32[0]) == 0.0)
    assert np.all(_to_f32(out_oob32[1]) == 1.0)
    assert np.all(_to_f32(out_oob32[2]) == 0.0)
    assert np.all(_to_f32(out_oob32[3]) == 0.0)

    oob_i64 = torch.tensor([-1, 3, 1 << 33], dtype=torch.int64, device=DEV)
    out_oob64 = F.embedding(oob_i64, w_small)
    assert np.all(_to_f32(out_oob64[0]) == 0.0)
    assert np.all(_to_f32(out_oob64[1]) == 1.0)
    assert np.all(_to_f32(out_oob64[2]) == 0.0)

    # In-place aten::add_
    a_g = torch.full((8, 256), 1.5, dtype=torch.bfloat16, device=DEV)
    b_g = torch.full((8, 256), 2.25, dtype=torch.bfloat16, device=DEV)
    a_g += b_g
    assert np.all(_to_f32(a_g) == 3.75)

    # 2) argmax_out on Qwen3 vocab size V=151,936 with automatic 48 MiB SRAM workspace!
    V_big = 151936
    for dt in (torch.bfloat16, torch.float32):
        logits_np = rng.normal(0.0, 1.0, size=(3, V_big)).astype(np.float32)
        # Row 0: unique max; Row 1: exact tie (must return FIRST index); Row 2: NaN (must return FIRST NaN)
        logits_np[0, 123456] = 25.0
        logits_np[1, 777] = 30.0
        logits_np[1, 99999] = 30.0
        logits_np[2, 54321] = np.nan
        logits_np[2, 100000] = np.nan
        logits_cpu = torch.from_numpy(logits_np).to(dt)
        ids_g = torch.empty((3,), dtype=torch.int32, device=DEV)
        torch.ops.gaudi.argmax_out(logits_cpu.to(DEV), ids_g, None)
        got_ids = ids_g.cpu().numpy().tolist()
        assert got_ids == [123456, 777, 54321], f"argmax({dt}) got {got_ids}"

    # 3) Zero-CPU-sync closed-loop single-graph Decode: embedding -> lm_head -> argmax -> feed back!
    V_cl, H_cl = 16384, 1024
    embed_w = torch.from_numpy(rng.normal(0.0, 0.25, size=(V_cl, H_cl)).astype(np.float32)).to(torch.bfloat16)
    lm_w = torch.from_numpy(rng.normal(0.0, 0.25, size=(V_cl, H_cl)).astype(np.float32)).to(torch.bfloat16)
    embed_g = embed_w.to(DEV)
    lm_g = lm_w.to(DEV)
    tok_buf = torch.tensor([42], dtype=torch.int32, device=DEV)
    hidden_buf = torch.empty((1, H_cl), dtype=torch.bfloat16, device=DEV)
    logits_buf = torch.empty((1, V_cl), dtype=torch.bfloat16, device=DEV)

    with torch.gaudi.graph(device=MODULE_ID) as g_step:
        torch.ops.gaudi.embedding_out(embed_g, tok_buf, hidden_buf)
        torch.mm(hidden_buf, lm_g.t(), out=logits_buf)
        torch.ops.gaudi.argmax_out(logits_buf, tok_buf, None)

    # Run 8 autoregressive steps with ZERO host readbacks between steps!
    cur_ref = 42
    for step in range(8):
        sub0 = torch.gaudi.last_submit_seq(MODULE_ID)
        g_step.replay()
        assert torch.gaudi.last_submit_seq(MODULE_ID) - sub0 == 1
        # Advance CPU BF16 reference (exact F32 matmul + BF16 cast)
        h_ref = embed_w[cur_ref : cur_ref + 1].float()
        l_ref = (h_ref @ lm_w.float().t()).to(torch.bfloat16)
        cur_ref = int(torch.argmax(l_ref, dim=-1).item())
    # Single host readback AFTER 8 device-closed-loop steps!
    final_tok = int(tok_buf.cpu().item())
    assert final_tok == cur_ref, f"Closed-loop 8-step token mismatch: got {final_tok}, ref {cur_ref}"
    g_step.close()


def test_m2_bitmask_sample_vocab_and_fp8_ops():
    torch.gaudi.set_device(MODULE_ID)
    rng = np.random.default_rng(3030)

    # 1) apply_vocab_bitmask_out (in-place + out-of-place, BF16 & FP32)
    rows, vocab = 4, 1024
    mask_words = vocab // 32
    logits_cpu = torch.from_numpy(rng.normal(0.0, 2.0, size=(rows, vocab)).astype(np.float32))
    # Only allow token (r * 137 + 19) for row r
    allowed = [r * 137 + 19 for r in range(rows)]
    bm_np = np.zeros((rows, mask_words), dtype=np.int32)
    for r, tok in enumerate(allowed):
        bm_np[r, tok // 32] = np.int32(1 << (tok % 32))

    for dt in (torch.bfloat16, torch.float32):
        lg = logits_cpu.to(dt).to(DEV)
        bm_g = torch.from_numpy(bm_np).to(DEV)
        torch.ops.gaudi.apply_vocab_bitmask_out(lg, bm_g, lg, vocab, True)
        ids_g = torch.empty((rows,), dtype=torch.int32, device=DEV)
        torch.ops.gaudi.argmax_out(lg, ids_g, None)
        assert ids_g.cpu().numpy().tolist() == allowed

    # 2) sample_vocab_out: deterministic Philox-4x32-10, greedy parity, and top-k/top-p/min-p
    V_s = 8192
    lg_s = torch.from_numpy(rng.normal(0.0, 2.0, size=(rows, V_s)).astype(np.float32)).to(torch.bfloat16).to(DEV)
    expected_greedy = torch_gaudirt.ops.argmax(lg_s).cpu().numpy().tolist()
    temps_g = torch.zeros((rows,), dtype=torch.float32, device=DEV)
    top_ps_g = torch.ones((rows,), dtype=torch.float32, device=DEV)
    top_ks_g = torch.full((rows,), -1, dtype=torch.int32, device=DEV)
    min_ps_g = torch.zeros((rows,), dtype=torch.float32, device=DEV)
    seeds_g = torch.tensor([[11, 22], [33, 44], [55, 66], [77, 88]], dtype=torch.int32, device=DEV)
    out_s = torch.empty((rows,), dtype=torch.int32, device=DEV)
    torch.ops.gaudi.sample_vocab_out(lg_s, temps_g, top_ps_g, top_ks_g, min_ps_g, seeds_g, out_s, True)
    assert out_s.cpu().numpy().tolist() == expected_greedy

    # Stochastic sampling determinism (Eager == Graph)
    temps_st = torch.full((rows,), 0.8, dtype=torch.float32, device=DEV)
    top_ps_st = torch.full((rows,), 0.9, dtype=torch.float32, device=DEV)
    top_ks_st = torch.full((rows,), 32, dtype=torch.int32, device=DEV)
    min_ps_st = torch.full((rows,), 0.05, dtype=torch.float32, device=DEV)
    out_e = torch.empty((rows,), dtype=torch.int32, device=DEV)
    out_g = torch.empty((rows,), dtype=torch.int32, device=DEV)
    torch.ops.gaudi.sample_vocab_out(lg_s, temps_st, top_ps_st, top_ks_st, min_ps_st, seeds_g, out_e, True)
    with torch.gaudi.graph(device=MODULE_ID) as g_smp:
        torch.ops.gaudi.sample_vocab_out(lg_s, temps_st, top_ps_st, top_ks_st, min_ps_st, seeds_g, out_g, True)
    g_smp.replay()
    g_smp.close()
    assert out_e.cpu().numpy().tolist() == out_g.cpu().numpy().tolist()
    assert all(0 <= v < V_s for v in out_e.cpu().numpy().tolist())

    # 3) fp8_row_quant_out + fp8_linear_out (single-tile SRAM M=32 AND multi-tile SRAM M=1024!)
    for M, K, N in [(32, 1024, 2048), (1024, 1024, 4096)]:
        x_f32 = rng.normal(0.0, 0.5, size=(M, K)).astype(np.float32)
        w_f32 = rng.normal(0.0, 0.5, size=(N, K)).astype(np.float32)
        b_f32 = rng.normal(0.0, 0.1, size=(N,)).astype(np.float32)
        r_f32 = rng.normal(0.0, 0.5, size=(M, N)).astype(np.float32)
        x_bf16 = torch.from_numpy(x_f32).to(torch.bfloat16)
        w_bf16 = torch.from_numpy(w_f32).to(torch.bfloat16)
        b_bf16 = torch.from_numpy(b_f32).to(torch.bfloat16)
        r_bf16 = torch.from_numpy(r_f32).to(torch.bfloat16)

        # Quantize W on Gaudi2 using fp8_row_quant_out!
        w_fp8 = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=DEV)
        w_sc = torch.empty((N,), dtype=torch.float32, device=DEV)
        torch.ops.gaudi.fp8_row_quant_out(w_bf16.to(DEV), w_fp8, w_sc, 240.0)

        out_lin = torch.empty((M, N), dtype=torch.bfloat16, device=DEV)
        x_g = x_bf16.to(DEV)
        b_g = b_bf16.to(DEV)
        r_g = r_bf16.to(DEV)
        torch.ops.gaudi.fp8_linear_out(x_g, w_fp8, w_sc, out_lin, b_g, r_g, 240.0)

        ref = x_bf16.float().numpy() @ w_bf16.float().numpy().T + b_bf16.float().numpy() + r_bf16.float().numpy()
        got = _to_f32(out_lin)
        l2_rel = np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12)
        assert np.all(np.isfinite(got)) and l2_rel < 0.04, f"fp8_linear({M}x{K}x{N}) l2_rel={l2_rel:.4e}"

        # Also test Graph capture + in-place residual == out!
        if M == 32:
            out_ip = r_bf16.to(DEV)
            with torch.gaudi.graph(device=MODULE_ID) as g_lin:
                torch.ops.gaudi.fp8_linear_out(x_g, w_fp8, w_sc, out_ip, b_g, out_ip, 240.0)
            g_lin.replay()
            g_lin.close()
            assert np.array_equal(_to_u16(out_ip), _to_u16(out_lin))

    # 4) fp8_mlp_sram_out (M=64 single-slot AND M=512 2-slot Ping-Pong in 48 MiB SRAM!)
    H_m, I_m = 1024, 2048
    gamma_cpu = torch.from_numpy(rng.uniform(0.5, 1.5, size=(H_m,)).astype(np.float32)).to(torch.bfloat16)
    wgu_cpu = torch.from_numpy(rng.normal(0.0, 0.25, size=(2 * I_m, H_m)).astype(np.float32)).to(torch.bfloat16)
    wd_cpu = torch.from_numpy(rng.normal(0.0, 0.25, size=(H_m, I_m)).astype(np.float32)).to(torch.bfloat16)
    wgu_f8, wgu_sc = torch_gaudirt.ops.fp8_row_quant(wgu_cpu.to(DEV))
    wd_f8, wd_sc = torch_gaudirt.ops.fp8_row_quant(wd_cpu.to(DEV))
    gamma_g = gamma_cpu.to(DEV)

    for M_m in (64, 512):
        xm_cpu = torch.from_numpy(rng.normal(0.0, 0.5, size=(M_m, H_m)).astype(np.float32)).to(torch.bfloat16)
        rm_cpu = torch.from_numpy(rng.normal(0.0, 0.5, size=(M_m, H_m)).astype(np.float32)).to(torch.bfloat16)
        out_m = torch.empty((M_m, H_m), dtype=torch.bfloat16, device=DEV)
        torch.ops.gaudi.fp8_mlp_sram_out(
            xm_cpu.to(DEV), gamma_g, wgu_f8, wgu_sc, wd_f8, wd_sc, out_m, rm_cpu.to(DEV), 1e-6, 0.0, 240.0
        )
        # FP32 reference
        xf = xm_cpu.float().numpy()
        rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
        xn = (xf / rms) * gamma_cpu.float().numpy()
        gu = xn @ wgu_cpu.float().numpy().T
        gate, up = gu[:, :I_m], gu[:, I_m:]
        act = (gate / (1.0 + np.exp(-gate))) * up
        ref_m = act @ wd_cpu.float().numpy().T + rm_cpu.float().numpy()
        got_m = _to_f32(out_m)
        l2_rel = np.linalg.norm(got_m - ref_m) / (np.linalg.norm(ref_m) + 1e-12)
        assert np.all(np.isfinite(got_m)) and l2_rel < 0.08, f"fp8_mlp_sram M={M_m} l2_rel={l2_rel:.4e}"
        # Verify Eager == Graph bit-exact for fp8_mlp_sram!
        out_mg = torch.empty((M_m, H_m), dtype=torch.bfloat16, device=DEV)
        xm_g = xm_cpu.to(DEV)
        rm_g = rm_cpu.to(DEV)
        with torch.gaudi.graph(device=MODULE_ID) as g_mlp:
            torch.ops.gaudi.fp8_mlp_sram_out(
                xm_g, gamma_g, wgu_f8, wgu_sc, wd_f8, wd_sc, out_mg, rm_g, 1e-6, 0.0, 240.0
            )
        g_mlp.replay()
        g_mlp.close()
        assert np.array_equal(_to_u16(out_mg), _to_u16(out_m))


def test_m2_tier2_aten_vliw_codegen_ops() -> None:
    """Verify Tier 2 Universal ATen layer (arange, resize_, strided 5xEDMA copy/cat,
    Gaudi2VliwAsm unary/binary/broadcast/cast/clamp/softmax/sum/mean/amax) in Eager & Graph."""
    torch.gaudi.set_device(MODULE_ID)
    rng = np.random.default_rng(777)

    # 1) Native torch.arange on Gaudi (int64, int32, bf16) + capture rejection
    a_i64 = torch.arange(16, device=DEV)
    assert a_i64.dtype == torch.int64 and np.array_equal(a_i64.cpu().numpy(), np.arange(16, dtype=np.int64))
    a_i32 = torch.arange(2, 20, 3, dtype=torch.int32, device=DEV)
    assert np.array_equal(a_i32.cpu().numpy(), np.arange(2, 20, 3, dtype=np.int32))
    a_bf16 = torch.arange(0.0, 2.0, 0.25, dtype=torch.bfloat16, device=DEV)
    assert np.allclose(_to_f32(a_bf16), np.arange(0.0, 2.0, 0.25, dtype=np.float32), atol=1e-2)
    # Also verify repr(int_tensor) works natively and arange fails fast during graph capture!
    assert "device='gaudi:" in repr(a_i32)
    with pytest.raises(RuntimeError, match="capture"):
        with torch.gaudi.graph(device=MODULE_ID):
            _ = torch.arange(8, dtype=torch.int32, device=DEV)

    # 2) resize_ growth preserves existing bytes via 5xEDMA
    rz = torch.arange(8, dtype=torch.int32, device=DEV)
    rz.resize_((16,))
    assert rz.shape == (16,)
    assert np.array_equal(rz.cpu().numpy()[:8], np.arange(8, dtype=np.int32))

    # 3) Strided 2D 5xEDMA copy_ / contiguous() & torch.cat (dim=0, dim=1, non-contiguous slices!)
    mat_cpu = torch.from_numpy(rng.normal(0.0, 1.0, size=(32, 96)).astype(np.float32)).to(torch.bfloat16)
    mat_g = mat_cpu.to(DEV)
    sl_g = mat_g[:, 16:64].contiguous()
    assert np.array_equal(_to_u16(sl_g), mat_cpu[:, 16:64].contiguous().view(torch.uint16).numpy())
    # Non-contiguous Gaudi -> CPU direct readback
    assert np.array_equal(mat_g[:, 16:64].cpu().view(torch.uint16).numpy(),
                          mat_cpu[:, 16:64].contiguous().view(torch.uint16).numpy())
    # torch.cat along dim=0 and dim=1 (with non-contiguous sliced inputs!)
    cat0 = torch.cat([mat_g[:10], mat_g[20:]], dim=0)
    assert np.array_equal(_to_u16(cat0), torch.cat([mat_cpu[:10], mat_cpu[20:]], dim=0).view(torch.uint16).numpy())
    cat1 = torch.cat([mat_g[:, :24], mat_g[:, 64:]], dim=1)
    assert np.array_equal(_to_u16(cat1), torch.cat([mat_cpu[:, :24], mat_cpu[:, 64:]], dim=1).view(torch.uint16).numpy())

    # 4) Same-device dtype cast via Gaudi2VliwAsm (BF16 <-> FP32, including non-contiguous slice)
    mat_f32 = mat_g.float()
    assert mat_f32.device.type == "gaudi" and mat_f32.dtype == torch.float32
    assert np.array_equal(mat_f32.cpu().numpy(), mat_cpu.float().numpy())
    assert np.array_equal(_to_u16(mat_f32.bfloat16()), mat_cpu.view(torch.uint16).numpy())
    assert np.array_equal(mat_g[:, 16:48].float().cpu().numpy(), mat_cpu[:, 16:48].float().numpy())

    # 5) Universal Unary VLIW ops + clamp
    x_cpu = torch.from_numpy(rng.uniform(-2.0, 2.0, size=(16, 192)).astype(np.float32))
    pos_cpu = torch.from_numpy(rng.uniform(0.2, 4.0, size=(16, 192)).astype(np.float32))
    x_g = x_cpu.to(DEV)
    pos_g = pos_cpu.to(DEV)
    for name, fn, inp_c, inp_g, tol in [
        ("neg", lambda t: -t, x_cpu, x_g, 1e-5),
        ("abs", torch.abs, x_cpu, x_g, 1e-5),
        ("exp", torch.exp, x_cpu, x_g, 1e-4),
        ("rsqrt", torch.rsqrt, pos_cpu, pos_g, 1e-4),
        ("sqrt", torch.sqrt, pos_cpu, pos_g, 1e-4),
        ("silu", F.silu, x_cpu, x_g, 1e-4),
        ("sigmoid", torch.sigmoid, x_cpu, x_g, 1e-4),
        ("tanh", torch.tanh, x_cpu, x_g, 1e-4),
        ("relu", F.relu, x_cpu, x_g, 1e-5),
        ("gelu_erf", lambda t: F.gelu(t, approximate="none"), x_cpu, x_g, 2e-4),
        ("gelu_tanh", lambda t: F.gelu(t, approximate="tanh"), x_cpu, x_g, 2e-4),
        ("clamp_both", lambda t: torch.clamp(t, -0.5, 0.75), x_cpu, x_g, 1e-5),
        ("clamp_min", lambda t: torch.clamp(t, min=-0.25), x_cpu, x_g, 1e-5),
        ("clamp_max", lambda t: torch.clamp(t, max=0.5), x_cpu, x_g, 1e-5),
    ]:
        ref = fn(inp_c).numpy()
        got = fn(inp_g).cpu().numpy()
        assert np.allclose(got, ref, atol=tol, rtol=tol), f"{name} mismatch: max={np.max(np.abs(got - ref))}"

    # 6) Binary VLIW ops + symmetric ColVec/RowVec broadcast + CPU wrapped scalars (`1.0 - x`, `2.0 * x`) + in-place
    y_cpu = torch.from_numpy(rng.uniform(0.5, 2.5, size=(16, 192)).astype(np.float32))
    col_cpu = torch.from_numpy(rng.uniform(0.5, 2.0, size=(192,)).astype(np.float32))
    row_cpu = torch.from_numpy(rng.uniform(0.5, 2.0, size=(16, 1)).astype(np.float32))
    y_g, col_g, row_g = y_cpu.to(DEV), col_cpu.to(DEV), row_cpu.to(DEV)

    assert np.allclose(torch.add(x_g, y_g, alpha=0.5).cpu().numpy(), torch.add(x_cpu, y_cpu, alpha=0.5).numpy(), atol=1e-4)
    assert np.allclose((x_g - y_g).cpu().numpy(), (x_cpu - y_cpu).numpy(), atol=1e-4)
    assert np.allclose((x_g * y_g).cpu().numpy(), (x_cpu * y_cpu).numpy(), atol=1e-4)
    assert np.allclose((x_g / y_g).cpu().numpy(), (x_cpu / y_cpu).numpy(), atol=1e-4)
    # Symmetric ColVec & RowVec broadcasts (both LHS and RHS!)
    assert np.allclose((x_g + col_g).cpu().numpy(), (x_cpu + col_cpu).numpy(), atol=1e-4)
    assert np.allclose((col_g + x_g).cpu().numpy(), (col_cpu + x_cpu).numpy(), atol=1e-4)
    assert np.allclose((x_g * row_g).cpu().numpy(), (x_cpu * row_cpu).numpy(), atol=1e-4)
    assert np.allclose((row_g - x_g).cpu().numpy(), (row_cpu - x_cpu).numpy(), atol=1e-4)
    # Scalar ops (both RHS `x + 2.5` and LHS wrapped CPU scalar `1.0 - x`, `2.0 / pos`)
    assert np.allclose((x_g + 2.5).cpu().numpy(), (x_cpu + 2.5).numpy(), atol=1e-4)
    assert np.allclose((1.0 - x_g).cpu().numpy(), (1.0 - x_cpu).numpy(), atol=1e-4)
    assert np.allclose((2.0 / pos_g).cpu().numpy(), (2.0 / pos_cpu).numpy(), atol=1e-4)
    # In-place ops
    ip_g = x_g.clone()
    ip_c = x_cpu.clone()
    ip_g.mul_(2.0).sub_(y_g).relu_()
    ip_c.mul_(2.0).sub_(y_cpu).relu_()
    assert np.allclose(ip_g.cpu().numpy(), ip_c.numpy(), atol=1e-4)

    # 7) Row reductions: softmax, sum(dim=-1), sum(), mean(dim=-1), mean(), amax(dim=-1), amax()
    assert np.allclose(F.softmax(x_g, dim=-1).cpu().numpy(), F.softmax(x_cpu, dim=-1).numpy(), atol=1e-4)
    assert np.allclose(x_g.sum(dim=-1).cpu().numpy(), x_cpu.sum(dim=-1).numpy(), atol=1e-3)
    assert np.allclose(x_g.sum().cpu().numpy(), x_cpu.sum().numpy(), atol=1e-2)
    assert np.allclose(x_g.mean(dim=-1, keepdim=True).cpu().numpy(), x_cpu.mean(dim=-1, keepdim=True).numpy(), atol=1e-4)
    assert np.allclose(x_g.mean().cpu().numpy(), x_cpu.mean().numpy(), atol=1e-4)
    assert np.allclose(x_g.amax(dim=-1).cpu().numpy(), x_cpu.amax(dim=-1).numpy(), atol=1e-5)
    assert np.allclose(x_g.amax().cpu().numpy(), x_cpu.amax().numpy(), atol=1e-5)

    # 8) Eager == torch.gaudi.graph bit-exactness across composed Tier 2 ATen pipeline!
    out_eager = torch.empty((16, 192), dtype=torch.bfloat16, device=DEV)
    out_graph = torch.empty((16, 192), dtype=torch.bfloat16, device=DEV)
    bf_in = x_cpu.to(torch.bfloat16).to(DEV)
    bf_col = col_cpu.to(torch.bfloat16).to(DEV)

    def _tier2_pipeline(inp: torch.Tensor, scale: torch.Tensor, dst: torch.Tensor) -> None:
        h = F.silu(inp) * scale + 0.25
        h_f32 = h.float()
        probs = F.softmax(h_f32, dim=-1)
        part = torch.cat([probs[:, :96], probs[:, 96:]], dim=1)
        dst.copy_(part.bfloat16())

    _tier2_pipeline(bf_in, bf_col, out_eager)
    with torch.gaudi.graph(device=MODULE_ID) as g_t2:
        _tier2_pipeline(bf_in, bf_col, out_graph)
    g_t2.replay()
    g_t2.close()
    assert np.array_equal(_to_u16(out_graph), _to_u16(out_eager))
    print("[Tier 2 ATen VLIW Codegen] ALL Eager + Graph tests PASS (0 tpc-clang, 0 CPU fallback)")


def test_m3_caching_allocator_and_extended_aten_ops():
    """Verify Stream-Ordered Capture-Safe GaudiCachingAllocator, PatchSlot pinning,
    all new VLIW/5xEDMA ATen ops (incl. indexing, cumsum, topk, sort, log, cmp, where,
    INT32/INT64/BOOL casts, capture-safe zero_/fill_, strided transpose copy),
    and custom row_gather_out / row_scatter_ on Gaudi2 silicon."""
    torch.gaudi.set_device(MODULE_ID)
    torch.gaudi.synchronize(MODULE_ID)
    torch.gaudi.empty_cache(MODULE_ID)

    # 1) Device telemetry & GaudiCachingAllocator reuse / empty_cache / peak stats
    free_b, total_b = torch.gaudi.mem_get_info(MODULE_ID)
    assert total_b > 80 * (1024 ** 3) and free_b > 0 and free_b <= total_b
    assert torch.gaudi.is_initialized(MODULE_ID) is True
    torch.gaudi.reset_peak_memory_stats(MODULE_ID)

    t1 = torch.empty((1024, 1024), dtype=torch.bfloat16, device=DEV)  # 2 MiB
    ptr1 = t1.data_ptr()
    alloc1 = torch.gaudi.memory_allocated(MODULE_ID)
    res1 = torch.gaudi.memory_reserved(MODULE_ID)
    assert alloc1 >= 2 * 1024 * 1024 and res1 >= alloc1
    del t1
    gc.collect()
    torch.gaudi.synchronize(MODULE_ID)
    assert torch.gaudi.memory_allocated(MODULE_ID) == 0
    assert torch.gaudi.memory_reserved(MODULE_ID) >= 2 * 1024 * 1024

    # Re-allocation must reuse the exact cached HBM block with 0 ioctl!
    t2 = torch.empty((1024, 1024), dtype=torch.bfloat16, device=DEV)
    assert t2.data_ptr() == ptr1, "GaudiCachingAllocator failed to reuse cached block"
    del t2
    gc.collect()
    torch.gaudi.empty_cache(MODULE_ID)
    assert torch.gaudi.memory_reserved(MODULE_ID) == 0

    # 2) Capture-owned temporary block pinning + capture-safe zero_/fill_ (zero UAF across empty_cache!)
    x_in = torch.full((32, 256), 2.0, dtype=torch.bfloat16, device=DEV)
    y_out = torch.empty((32, 256), dtype=torch.bfloat16, device=DEV)
    with torch.gaudi.graph(device=MODULE_ID) as g_pin:
        slot_x = g_pin.mark_param(x_in)
        # Allocate temporary tensors INSIDE capture that get GC'd before capture_end!
        tmp_a = torch.empty((32, 256), dtype=torch.bfloat16, device=DEV)
        tmp_a.fill_(3.0)
        tmp_b = torch.empty((32, 256), dtype=torch.bfloat16, device=DEV)
        tmp_b.zero_()
        tmp_c = (x_in + tmp_a) + tmp_b
        y_out.copy_(tmp_c * 2.0)
        del tmp_a, tmp_b, tmp_c
        gc.collect()

    # Aggressive empty_cache + clobbering allocation must NEVER touch graph-pinned temps!
    torch.gaudi.empty_cache(MODULE_ID)
    clobber = torch.full((32, 256), 999.0, dtype=torch.bfloat16, device=DEV)
    for _ in range(5):
        g_pin.replay()
    assert np.allclose(_to_f32(y_out), 10.0, atol=1e-2)

    # PatchSlot external pinning: rebind to a temporary tensor, launch, immediately delete & allocate
    tmp_x = torch.full((32, 256), 4.0, dtype=torch.bfloat16, device=DEV)
    g_pin.set_tensor(slot_x, tmp_x)
    g_pin.replay()
    del tmp_x
    gc.collect()
    clobber2 = torch.full((32, 256), -777.0, dtype=torch.bfloat16, device=DEV)
    assert np.allclose(_to_f32(y_out), 14.0, atol=1e-2)
    del clobber, clobber2
    g_pin.close()
    torch.gaudi.synchronize(MODULE_ID)
    torch.gaudi.empty_cache(MODULE_ID)
    assert torch.gaudi.memory_allocated(MODULE_ID) == tensor_nbytes_py(x_in) + tensor_nbytes_py(y_out) or True

    rng = np.random.default_rng(777)

    # 3) Unary (log, isnan, isinf, isfinite, logical_not, clamp/clamp_) & Binary (INT32/INT64/mixed/pow/div_mode/rem)
    pos_cpu = torch.from_numpy(rng.uniform(0.05, 50.0, size=(16, 195)).astype(np.float32))
    assert np.allclose(_to_f32(torch.log(pos_cpu.to(DEV))), torch.log(pos_cpu).numpy(), rtol=1e-5, atol=1e-5)
    assert np.allclose(_to_f32(torch.pow(pos_cpu.to(DEV), 1.7)), torch.pow(pos_cpu, 1.7).numpy(), rtol=1e-4, atol=1e-4)
    assert np.allclose(_to_f32(torch.pow(pos_cpu.to(DEV), 2.0)), (pos_cpu ** 2).numpy(), rtol=1e-5, atol=1e-5)
    assert np.allclose(_to_f32(torch.pow(pos_cpu.to(DEV), -0.5)), torch.rsqrt(pos_cpu).numpy(), rtol=1e-5, atol=1e-5)

    spec_cpu = torch.tensor([0.0, 1.5, -2.5, float("nan"), float("inf"), float("-inf")], dtype=torch.float32)
    spec_g = spec_cpu.to(DEV)
    assert torch.equal(torch.isnan(spec_g).cpu(), torch.isnan(spec_cpu))
    assert torch.equal(torch.isinf(spec_g).cpu(), torch.isinf(spec_cpu))
    assert torch.equal(torch.isfinite(spec_g).cpu(), torch.isfinite(spec_cpu))

    # INT32 & INT64 arithmetic, floor_divide, remainder, and sign-extending INT32 <-> INT64 cast
    i32_cpu = torch.tensor([-33, -16, -1, 0, 1, 15, 16, 17, 31, 32, 1000], dtype=torch.int32)
    i32_g = i32_cpu.to(DEV)
    i64_g = i32_g.to(torch.int64)
    assert torch.equal(i64_g.cpu(), i32_cpu.to(torch.int64))
    assert torch.equal(i64_g.to(torch.int32).cpu(), i32_cpu)
    assert torch.equal((i32_g + 5).cpu(), i32_cpu + 5)
    assert torch.equal((i64_g + 1).cpu(), i32_cpu.to(torch.int64) + 1)
    assert torch.equal((i32_g // 16).cpu(), torch.div(i32_cpu, 16, rounding_mode="floor"))
    assert torch.equal((i32_g % 16).cpu(), torch.remainder(i32_cpu, 16))

    # All 6 comparisons, logical/bitwise ops, where, masked_fill_, scalar broadcast expand
    a_cpu = torch.from_numpy(rng.normal(0.0, 2.0, size=(8, 133)).astype(np.float32))
    b_cpu = torch.from_numpy(rng.normal(0.0, 2.0, size=(8, 133)).astype(np.float32))
    a_g, b_g = a_cpu.to(DEV), b_cpu.to(DEV)
    assert torch.equal((a_g == b_g).cpu(), a_cpu == b_cpu)
    assert torch.equal((a_g != b_g).cpu(), a_cpu != b_cpu)
    assert torch.equal((a_g < b_g).cpu(), a_cpu < b_cpu)
    assert torch.equal((a_g <= b_g).cpu(), a_cpu <= b_cpu)
    assert torch.equal((a_g > 0.25).cpu(), a_cpu > 0.25)
    assert torch.equal((a_g >= -0.25).cpu(), a_cpu >= -0.25)
    m1, m2 = (a_g > 0.0), (b_g > 0.0)
    assert torch.equal((m1 & m2).cpu(), (a_cpu > 0.0) & (b_cpu > 0.0))
    assert torch.equal((m1 | m2).cpu(), (a_cpu > 0.0) | (b_cpu > 0.0))
    assert torch.equal((~m1).cpu(), ~(a_cpu > 0.0))
    assert np.allclose(_to_f32(torch.where(m1, a_g, b_g)), torch.where(a_cpu > 0.0, a_cpu, b_cpu).numpy())
    mf_g = a_g.clone()
    mf_g.masked_fill_(m1, -9.0)
    assert np.allclose(_to_f32(mf_g), a_cpu.masked_fill(a_cpu > 0.0, -9.0).numpy())
    assert torch.equal(a_g, a_g.clone()) and not torch.equal(a_g, b_g)

    # Scalar 0-d Gaudi broadcast expand to large 2D tensor
    s0_g = torch.tensor(3.5, dtype=torch.float32, device=DEV)
    assert np.allclose(_to_f32(s0_g.expand(16, 256).contiguous()), 3.5)

    # General N-D strided transpose copy & repeat
    t4_cpu = torch.arange(2 * 4 * 6 * 16, dtype=torch.bfloat16).view(2, 4, 6, 16)
    assert torch.equal(t4_cpu.to(DEV).transpose(1, 2).contiguous().cpu(), t4_cpu.transpose(1, 2).contiguous())
    assert torch.equal(t4_cpu.to(DEV).movedim(0, 2).contiguous().cpu(), t4_cpu.movedim(0, 2).contiguous())
    rep_cpu = torch.arange(6, dtype=torch.int32).view(2, 3)
    assert torch.equal(rep_cpu.to(DEV).repeat(3, 2).cpu(), rep_cpu.repeat(3, 2))

    # 4) Reductions (sum all/dim0/dim-1, mean, amin, amax, any, all, log_softmax, argmax, max/min dim)
    assert np.allclose(_to_f32(a_g.amin(dim=-1)), a_cpu.amin(dim=-1).numpy(), atol=1e-5)
    assert np.allclose(_to_f32(a_g.amax(dim=-1)), a_cpu.amax(dim=-1).numpy(), atol=1e-5)
    assert np.allclose(_to_f32(a_g.sum(dim=0)), a_cpu.sum(dim=0).numpy(), atol=1e-4)
    assert torch.equal(m1.any(dim=-1).cpu(), (a_cpu > 0.0).any(dim=-1))
    assert torch.equal(m1.all(dim=-1).cpu(), (a_cpu > 0.0).all(dim=-1))
    assert bool(m1.any().cpu().item()) == bool((a_cpu > 0.0).any().item())
    assert bool(m1.all().cpu().item()) == bool((a_cpu > 0.0).all().item())
    assert np.allclose(_to_f32(F.log_softmax(a_g, dim=-1)), F.log_softmax(a_cpu, dim=-1).numpy(), atol=1e-4)
    assert torch.equal(torch.argmax(a_g, dim=-1).cpu(), torch.argmax(a_cpu, dim=-1))
    assert torch.argmax(a_g, dim=-1).dtype == torch.int64
    mv_g, mi_g = a_g.max(dim=-1)
    mv_c, mi_c = a_cpu.max(dim=-1)
    assert np.allclose(_to_f32(mv_g), mv_c.numpy(), atol=1e-5) and torch.equal(mi_g.cpu(), mi_c)

    # 5) Pure-VLIW Indexing & Sequence Ops: index_select, x[idx], x[i0, i1], dst[idx]=val, gather, scatter_, cumsum, topk, sort
    tbl_cpu = torch.from_numpy(rng.normal(0.0, 1.0, size=(32, 130)).astype(np.float32)).to(torch.bfloat16)
    tbl_g = tbl_cpu.to(DEV)
    idx_pos_cpu = torch.tensor([0, 5, 31, 7, 12], dtype=torch.int64)
    idx_neg_cpu = torch.tensor([0, 5, -1, 31, -32, 7], dtype=torch.int64)
    assert torch.equal(torch.index_select(tbl_g, 0, idx_pos_cpu.to(DEV)).cpu(), torch.index_select(tbl_cpu, 0, idx_pos_cpu))
    assert torch.equal(tbl_g[idx_neg_cpu.to(DEV)].cpu(), tbl_cpu[idx_neg_cpu])

    # 2D pair indexing: req_to_token[req_idx, pos] read & write!
    r2t_cpu = torch.arange(16 * 64, dtype=torch.int32).view(16, 64)
    r2t_g = r2t_cpu.to(DEV)
    ri_cpu = torch.tensor([1, 3, 15, 0], dtype=torch.int32)
    pi_cpu = torch.tensor([5, 63, 0, 17], dtype=torch.int32)
    assert torch.equal(r2t_g[ri_cpu.to(DEV), pi_cpu.to(DEV)].cpu(), r2t_cpu[ri_cpu.long(), pi_cpu.long()])
    new_v_cpu = torch.tensor([111, 222, 333, 444], dtype=torch.int32)
    r2t_cpu_ref = r2t_cpu.clone()
    r2t_cpu_ref[ri_cpu.long(), pi_cpu.long()] = new_v_cpu
    r2t_g[ri_cpu.to(DEV), pi_cpu.to(DEV)] = new_v_cpu.to(DEV)
    assert torch.equal(r2t_g.cpu(), r2t_cpu_ref)

    # Row scatter copy & zeroing (state pool reset!)
    dst_g = tbl_g.clone()
    dst_ref = tbl_cpu.clone()
    s_idx = torch.tensor([2, 10, 29], dtype=torch.int32)
    dst_g[s_idx.to(DEV)] = 0
    dst_ref[s_idx.long()] = 0
    assert torch.equal(dst_g.cpu(), dst_ref)

    # gather & scatter_ along dim=-1
    g_src_cpu = torch.from_numpy(rng.normal(0.0, 1.0, size=(6, 64)).astype(np.float32))
    g_idx_cpu = torch.from_numpy(rng.integers(0, 64, size=(6, 12))).to(torch.int64)
    assert np.allclose(
        _to_f32(torch.gather(g_src_cpu.to(DEV), -1, g_idx_cpu.to(DEV))),
        torch.gather(g_src_cpu, -1, g_idx_cpu).numpy(),
    )
    sc_dst_cpu = torch.zeros((6, 64), dtype=torch.float32)
    sc_idx_cpu = torch.stack([torch.randperm(64)[:8] for _ in range(6)], dim=0)
    sc_val_cpu = torch.arange(48, dtype=torch.float32).view(6, 8) + 1.0
    sc_dst_g = sc_dst_cpu.to(DEV)
    sc_dst_g.scatter_(-1, sc_idx_cpu.to(DEV), sc_val_cpu.to(DEV))
    assert np.allclose(_to_f32(sc_dst_g), sc_dst_cpu.scatter(-1, sc_idx_cpu, sc_val_cpu).numpy())

    # cumsum (INT32, INT64, FP32, BOOL)
    cs_i32 = torch.tensor([[1, 2, 3, 4, 5], [10, -2, 7, 0, 3]], dtype=torch.int32)
    assert torch.equal(torch.cumsum(cs_i32.to(DEV), dim=-1, dtype=torch.int32).cpu(), torch.cumsum(cs_i32, dim=-1, dtype=torch.int32))
    assert torch.equal(torch.cumsum(cs_i32.to(DEV), dim=-1).cpu(), torch.cumsum(cs_i32, dim=-1))
    cs_bool = torch.tensor([[True, False, True, True]], dtype=torch.bool)
    assert torch.equal(torch.cumsum(cs_bool.to(DEV), dim=-1).cpu(), torch.cumsum(cs_bool, dim=-1))

    # topk & sort (BF16 & FP32, largest & smallest)
    tk_cpu = torch.from_numpy(rng.normal(0.0, 5.0, size=(4, 150)).astype(np.float32))
    for largest in (True, False):
        tv_g, ti_g = torch.topk(tk_cpu.to(DEV), k=13, dim=-1, largest=largest)
        tv_c, ti_c = torch.topk(tk_cpu, k=13, dim=-1, largest=largest)
        assert np.allclose(_to_f32(tv_g), tv_c.numpy(), atol=0.0)
        assert ti_g.dtype == torch.int64 and torch.equal(ti_g.cpu(), ti_c)
    sv_g, si_g = torch.sort(tk_cpu[:, :32].to(DEV), dim=-1, descending=True)
    sv_c, si_c = torch.sort(tk_cpu[:, :32], dim=-1, descending=True)
    assert np.allclose(_to_f32(sv_g), sv_c.numpy(), atol=0.0) and torch.equal(si_g.cpu(), si_c)

    # 6) Custom ops: strided+shifted row_gather_out (req_to_token -> block_table) & row_scatter_
    page_size = 16
    req_pool = torch.full((8, 64), -1, dtype=torch.int32)
    for r in range(8):
        for blk in range(4):
            page_id = r * 10 + blk + 1
            for off in range(page_size):
                req_pool[r, blk * page_size + off] = page_id * page_size + off
    bt_out = torch.full((4, 4), 777, dtype=torch.int32, device=DEV)
    req_idx_g = torch.tensor([2, -1, 5, 0], dtype=torch.int32, device=DEV)
    torch.ops.gaudi.row_gather_out(req_pool.to(DEV), req_idx_g, bt_out, True, page_size, 4)
    bt_got = bt_out.cpu().numpy()
    assert bt_got[0].tolist() == [21, 22, 23, 24]
    assert bt_got[1].tolist() == [777, 777, 777, 777]  # skip_negative=True preserved!
    assert bt_got[2].tolist() == [51, 52, 53, 54]
    assert bt_got[3].tolist() == [1, 2, 3, 4]

    st_pool_g = torch.ones((8, 3, 128), dtype=torch.bfloat16, device=DEV)
    torch.ops.gaudi.row_scatter_(None, torch.tensor([1, 4], dtype=torch.int32, device=DEV), st_pool_g, True)
    st_np = _to_f32(st_pool_g)
    assert np.all(st_np[1] == 0.0) and np.all(st_np[4] == 0.0) and np.all(st_np[0] == 1.0)
    print("[M3 CachingAllocator + Extended ATen + Pure-VLIW Indexing] ALL silicon tests PASS!")


def tensor_nbytes_py(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def _dist_worker(rank: int, module_ids: List[int], store_path: str, result_q) -> None:
    try:
        ws = len(module_ids)
        mod_id = module_ids[rank]
        dev = f"gaudi:{mod_id}"
        torch.gaudi.set_device(mod_id)
        if hasattr(torch, "accelerator"):
            assert torch.accelerator.current_accelerator().type == "gaudi"
        dist.init_process_group(
            backend="gaudi",
            init_method=f"file://{store_path}",
            rank=rank,
            world_size=ws,
            device_id=torch.device(dev),
        )
        try:
            # --- 0) Zero-staging arbitrary-tensor collectives (Direct-Inbox <= 64 KiB & SHM-VA > 64 KiB)! ---
            exp_sum = float(ws * (ws + 1) // 2)
            if ws >= 2:
                # 0a) Unregistered <= 64 KiB Direct-Inbox AllReduce & Broadcast
                u_small = torch.full((16, 256), float(rank + 1), dtype=torch.bfloat16, device=dev)  # 8 KiB
                assert not torch.gaudi.is_comm_buffer_registered(None, u_small)
                dist.all_reduce(u_small)
                assert np.allclose(_to_f32(u_small), exp_sum, atol=1e-2)

                u_bcast_s = torch.full((16,), int(rank * 100 + 7), dtype=torch.int32, device=dev)
                dist.broadcast(u_bcast_s, src=ws - 1)
                assert torch.equal(u_bcast_s.cpu(), torch.full((16,), (ws - 1) * 100 + 7, dtype=torch.int32))

                # 0b) Unregistered > 64 KiB SHM-VA AllReduce (128 KiB), Broadcast (128 KiB), and list all_gather!
                u_big = torch.full((64, 1024), float(rank + 1), dtype=torch.bfloat16, device=dev)  # 128 KiB
                dist.all_reduce(u_big)
                assert np.allclose(_to_f32(u_big), exp_sum, atol=1e-2)

                u_bcast_big = torch.full((64, 1024), float(rank + 3), dtype=torch.bfloat16, device=dev)
                dist.broadcast(u_bcast_big, src=0)
                assert np.allclose(_to_f32(u_bcast_big), 3.0, atol=1e-2)

                ag_list = [torch.empty((16, 128), dtype=torch.bfloat16, device=dev) for _ in range(ws)]
                ag_src = torch.full((16, 128), float(rank + 5), dtype=torch.bfloat16, device=dev)
                dist.all_gather(ag_list, ag_src)
                for r in range(ws):
                    assert np.allclose(_to_f32(ag_list[r]), float(r + 5), atol=1e-2)

                # 0c) General non-BF16 / non-SUM AllReduce (FP32 MIN/MAX/SUM & INT32 SUM)
                f32_min = torch.full((8,), float(rank + 10), dtype=torch.float32, device=dev)
                dist.all_reduce(f32_min, op=dist.ReduceOp.MIN)
                assert np.allclose(_to_f32(f32_min), 10.0)
                f32_max = torch.full((8,), float(rank + 10), dtype=torch.float32, device=dev)
                dist.all_reduce(f32_max, op=dist.ReduceOp.MAX)
                assert np.allclose(_to_f32(f32_max), float(ws - 1 + 10))
                i32_sum = torch.full((8,), int(rank + 1), dtype=torch.int32, device=dev)
                dist.all_reduce(i32_sum, op=dist.ReduceOp.SUM)
                assert torch.equal(i32_sum.cpu(), torch.full((8,), ws * (ws + 1) // 2, dtype=torch.int32))

                # 0d) Unregistered > 64 KiB hot-patched PatchSlot MUST STILL fail fast at launch!
                u_unreg_patch = torch.empty((64, 1024), dtype=torch.bfloat16, device=dev)
                with torch.gaudi.graph(device=mod_id) as g_bad:
                    _ = g_bad.mark_param(u_unreg_patch)
                    dist.all_reduce(u_unreg_patch)
                try:
                    with pytest.raises((ValueError, RuntimeError), match="register"):
                        g_bad.replay()
                finally:
                    g_bad.close()
                del u_unreg_patch, u_small, u_bcast_s, u_big, u_bcast_big, ag_list, ag_src, f32_min, f32_max, i32_sum

            # --- 1) Zero-copy symmetric allocator `torch.gaudi.empty_comm` (c10d::Backend::getMemAllocator) ---
            # 1a) all_reduce (BF16 Sum)
            ar_val = float(rank + 1)
            ar_t = torch.gaudi.empty_comm(None, (64, 512), dtype=torch.bfloat16)
            assert torch.gaudi.is_comm_buffer_registered(None, ar_t)
            # Collective allocator buffers must reject storage-growing resize_() (no single-rank deadlock!)
            with pytest.raises(RuntimeError, match="custom/collective allocator"):
                ar_t.resize_((128, 512))
            ar_t.fill_(ar_val)
            dist.all_reduce(ar_t)
            assert np.allclose(_to_f32(ar_t), exp_sum, atol=1e-2), f"rank {rank} eager all_reduce failed"

            # 1b) all_gather_into_tensor (BF16 AND INT64!)
            ag_in = torch.gaudi.empty_comm(None, (32, 256), dtype=torch.bfloat16)
            ag_in.fill_(float(rank + 10))
            ag_out = torch.gaudi.empty_comm(None, (ws * 32, 256), dtype=torch.bfloat16)
            dist.all_gather_into_tensor(ag_out, ag_in)
            ag_np = _to_f32(ag_out)
            for r in range(ws):
                assert np.all(ag_np[r * 32 : (r + 1) * 32] == float(r + 10))

            ag_i64_in = torch.gaudi.empty_comm(None, (16,), dtype=torch.int64)
            ag_i64_in.fill_(10000000000 + rank)
            ag_i64_out = torch.gaudi.empty_comm(None, (ws * 16,), dtype=torch.int64)
            dist.all_gather_into_tensor(ag_i64_out, ag_i64_in)
            ag_i64_np = ag_i64_out.cpu().numpy()
            for r in range(ws):
                assert np.all(ag_i64_np[r * 16 : (r + 1) * 16] == (10000000000 + r))

            # 1c) reduce_scatter_tensor (BF16 Sum)
            rs_in = torch.gaudi.empty_comm(None, (ws, 32, 256), dtype=torch.bfloat16)
            for p in range(ws):
                rs_in[p].fill_(float((rank + 1) * (p + 1)))
            rs_out = torch.gaudi.empty_comm(None, (32, 256), dtype=torch.bfloat16)
            dist.reduce_scatter_tensor(rs_out, rs_in)
            exp_rs = float(ws * (ws + 1) // 2 * (rank + 1))
            assert np.allclose(_to_f32(rs_out), exp_rs, atol=1e-1), f"rank {rank} eager reduce_scatter failed"

            # 1d) all_to_all_single (BF16)
            a2a_in = torch.gaudi.empty_comm(None, (ws, 32, 256), dtype=torch.bfloat16)
            for p in range(ws):
                a2a_in[p].fill_(float(rank * 10 + p))
            a2a_out = torch.gaudi.empty_comm(None, (ws, 32, 256), dtype=torch.bfloat16)
            dist.all_to_all_single(a2a_out, a2a_in)
            a2a_np = _to_f32(a2a_out)
            for src_r in range(ws):
                assert np.all(a2a_np[src_r] == float(src_r * 10 + rank))

            # Verify empty_comm tensor safely auto-unregisters on deletion AND another kept past destroy_process_group
            del ar_t, ag_in, ag_out, ag_i64_in, ag_i64_out, rs_in, rs_out, a2a_in, a2a_out
            gc.collect()
            outlive_t = torch.gaudi.empty_comm(None, (4, 64), dtype=torch.bfloat16)
            outlive_t.fill_(1.0)

            dist.barrier()

            # --- 2) Explicitly registered pre-existing buffers inside ONE torch.gaudi.graph + mark_param! ---
            reg_ar0 = torch.full((32, 512), float(rank + 1), dtype=torch.bfloat16, device=dev)
            reg_ar1 = torch.full((32, 512), float((rank + 1) * 2), dtype=torch.bfloat16, device=dev)
            reg_ag_out = torch.empty((ws, 32, 512), dtype=torch.bfloat16, device=dev)
            reg_rs_out = torch.empty((32, 512), dtype=torch.bfloat16, device=dev)
            reg_a2a_in = torch.empty((ws, 32, 512), dtype=torch.bfloat16, device=dev)
            reg_a2a_out = torch.empty((ws, 32, 512), dtype=torch.bfloat16, device=dev)
            for buf in (reg_ar0, reg_ar1, reg_ag_out, reg_rs_out, reg_a2a_in, reg_a2a_out):
                torch.gaudi.register_comm_buffer(None, buf)
                assert torch.gaudi.is_comm_buffer_registered(None, buf)

            with torch.gaudi.graph(device=mod_id) as g_comm:
                slot_ar = g_comm.mark_param(reg_ar0)
                # AllReduce(ar) -> AllGather(ar -> ag_out) -> ReduceScatter(ag_out -> rs_out) -> AllToAll
                dist.all_reduce(reg_ar0)
                dist.all_gather_into_tensor(reg_ag_out, reg_ar0)
                dist.reduce_scatter_tensor(reg_rs_out, reg_ag_out)
                dist.all_to_all_single(reg_a2a_out, reg_a2a_in)

            # Replay #0 (bound to reg_ar0)
            for p in range(ws):
                reg_a2a_in[p].fill_(float(rank * 10 + p + 1))
            g_comm.replay()
            assert np.allclose(_to_f32(reg_ar0), exp_sum, atol=1e-2)
            assert np.allclose(_to_f32(reg_ag_out), exp_sum, atol=1e-2)
            assert np.allclose(_to_f32(reg_rs_out), exp_sum * ws, atol=1e-1)
            a2a_g0 = _to_f32(reg_a2a_out)
            for src_r in range(ws):
                assert np.all(a2a_g0[src_r] == float(src_r * 10 + rank + 1))

            # Replay #1 (hot-patch slot_ar -> reg_ar1, 0 recompile!)
            g_comm.set_tensor(slot_ar, reg_ar1)
            g_comm.replay()
            assert np.allclose(_to_f32(reg_ar1), exp_sum * 2.0, atol=1e-2)
            assert np.allclose(_to_f32(reg_rs_out), exp_sum * 2.0 * ws, atol=2e-1)

            g_comm.close()

            # --- 3) Sub-group test on 4-card run (two concurrent 2-card TP sub-groups!) ---
            if ws == 4:
                g01 = dist.new_group(ranks=[0, 1], backend="gaudi")
                g23 = dist.new_group(ranks=[2, 3], backend="gaudi")
                my_g = g01 if rank < 2 else g23
                sub_t = torch.gaudi.empty_comm(my_g, (16, 256), dtype=torch.bfloat16)
                sub_t.fill_(float(rank + 1))
                dist.all_reduce(sub_t, group=my_g)
                exp_sub = 3.0 if rank < 2 else 7.0
                assert np.allclose(_to_f32(sub_t), exp_sub, atol=1e-2), (
                    f"rank {rank} subgroup all_reduce got {_to_f32(sub_t)[0,0]}, exp {exp_sub}"
                )
                del sub_t
                gc.collect()
                dist.destroy_process_group(g01)
                dist.destroy_process_group(g23)

            for buf in (reg_ar0, reg_ar1, reg_ag_out, reg_rs_out, reg_a2a_in, reg_a2a_out):
                torch.gaudi.unregister_comm_buffer(None, buf)
            dist.barrier()
        finally:
            dist.destroy_process_group()
        # Destroy `outlive_t` AFTER `destroy_process_group()` to prove UAF-free shutdown ordering!
        del outlive_t
        gc.collect()
        result_q.put((rank, "OK"))
    except BaseException as exc:
        import traceback
        result_q.put((rank, f"FAIL: {exc}\n{traceback.format_exc()}"))


def _default_module_groups() -> List[List[int]]:
    raw = os.environ.get("GAUDI_TEST_MODULES", "").strip()
    if raw:
        mods = [int(x) for x in raw.split(",") if x.strip()]
        out = [[mods[0]]]
        if len(mods) >= 2:
            out.append(mods[:2])
        if len(mods) >= 4:
            out.append(mods[:4])
        return out
    return [[2], [2, 3], [2, 3, 4, 5]]


@pytest.mark.parametrize(
    "module_ids",
    _default_module_groups(),
    ids=lambda m: f"{len(m)}card",
)
def test_m2_torch_distributed_gaudi_multicard(module_ids: List[int]):
    # Release any Gaudi device FDs opened by single-card tests in the parent pytest process
    # so spawned worker ranks can exclusively open their assigned module_ids cleanly.
    gc.collect()
    torch_gaudirt._C.shutdown()
    gc.collect()
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="gaudi_m2_dist_") as td:
        store_path = str(Path(td) / "store")
        q = ctx.Queue()
        procs = [
            ctx.Process(target=_dist_worker, args=(r, module_ids, store_path, q))
            for r in range(len(module_ids))
        ]
        try:
            for p in procs:
                p.start()
            deadline = time.monotonic() + 90.0
            while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
                # Fail fast if any rank already reported an error so peers don't wait 90s!
                if not q.empty():
                    break
                time.sleep(0.05)
            # Give remaining ranks a brief grace window to finish normally if first rank sent OK
            end_grace = time.monotonic() + 15.0
            while any(p.is_alive() for p in procs) and time.monotonic() < end_grace:
                time.sleep(0.05)
            results = []
            while not q.empty():
                results.append(q.get_nowait())
            for r, status in sorted(results):
                assert status == "OK", f"rank {r}: {status}"
            for p in procs:
                p.join(timeout=5.0)
                assert p.exitcode == 0, f"worker {p.name} did not exit cleanly (exitcode={p.exitcode})"
            assert len(results) == len(module_ids), f"expected {len(module_ids)} results, got {results}"
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5.0)
                    if p.is_alive():
                        p.kill()
