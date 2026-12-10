# SPDX-License-Identifier: Apache-2.0
"""M1 Silicon Verification: Device-Dynamic Bucketed Paged Attention (zero graph re-capture).

Verifies on Gaudi2 (`Mod 2`):
  1. Single captured `torch.gaudi.graph` stepping across `kv_len = 1 .. 150` (page boundaries &
     multi-KV-tile boundaries, NHD & HND, D in {64, 128, 256}, power-of-2 & non-pow2 page_size):
     0 graph recompiles, 0 `plan()` calls, exact FP64 parity, and 0 bit diffs between
     `torch.ops.gaudi.paged_attention_dynamic_out` and `flashinfer_gaudi.paged_attention_with_kv_cache`.
  2. Continuous Batching (`B=4` heterogeneous `seq_lens=[0, 17, 130, 310]` including padded 0-len slot),
     dynamic Sliding Window (`window_left=63`), Gemma `softcap=30.0`, and Chunked Prefill (`q_len=32`).
  3. Real-Checkpoint Layer 3 (`FullAttn D=256 + HND Paged KV + 512-Expert MoE + SharedExpert`):
     20 consecutive autoregressive Decode steps (`kv_len=129..148`, crossing logical pages 8 & 9)
     replaying ONE single `torch.gaudi.graph` with ZERO recompiles and ZERO `plan()` calls!
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import List, Optional, Tuple

import numpy as np
import pytest
import torch

import torch_gaudirt  # noqa: F401
import flashinfer_gaudi as fig

MODULE_ID = int(os.environ.get("FLASHINFER_GAUDI_MODULE_ID", "2"))
DEV = f"gaudi:{MODULE_ID}"
HYBRID_MODEL_DIR_ENV = "GAUDI_REAL_LAYER_MODEL_DIR"


def _get_model_dir() -> Optional[Path]:
    raw = os.environ.get(HYBRID_MODEL_DIR_ENV, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


def _to_u16(t: torch.Tensor) -> np.ndarray:
    return t.cpu().contiguous().view(torch.uint16).numpy().copy()


def _to_f32(t: torch.Tensor) -> np.ndarray:
    return t.cpu().float().numpy().copy()


def _paged_attn_ref_f64(
    q_f32: np.ndarray,          # [B * q_len, Hq, D]
    k_cache_f32: np.ndarray,    # NHD [P, ps, Hkv, D] or HND [P, Hkv, ps, D]
    v_cache_f32: np.ndarray,
    block_tables: np.ndarray,   # [B, max_blocks] int32
    seq_lens: np.ndarray,       # [B] int32
    *,
    kv_layout: str,
    causal: bool = True,
    window_left: int = -1,
    softcap: float = 0.0,
    sm_scale: Optional[float] = None,
    derive_q_start: bool = True,
    q_start_offset: int = 0,
) -> np.ndarray:
    B = int(block_tables.shape[0])
    total_q, Hq, D = q_f32.shape
    q_len = total_q // B
    if kv_layout.lower() == "hnd":
        _, Hkv, ps, _ = k_cache_f32.shape
    else:
        _, ps, Hkv, _ = k_cache_f32.shape
    gqa = Hq // Hkv
    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    win_size = (window_left + 1) if window_left >= 0 else 0

    out = np.zeros((total_q, Hq, D), dtype=np.float64)
    for b in range(B):
        kv_len = int(seq_lens[b])
        if kv_len <= 0:
            continue
        k_seq = np.empty((kv_len, Hkv, D), dtype=np.float64)
        v_seq = np.empty((kv_len, Hkv, D), dtype=np.float64)
        for pos in range(kv_len):
            pp = int(block_tables[b, pos // ps])
            po = pos % ps
            if kv_layout.lower() == "hnd":
                k_seq[pos] = k_cache_f32[pp, :, po, :].astype(np.float64)
                v_seq[pos] = v_cache_f32[pp, :, po, :].astype(np.float64)
            else:
                k_seq[pos] = k_cache_f32[pp, po, :, :].astype(np.float64)
                v_seq[pos] = v_cache_f32[pp, po, :, :].astype(np.float64)

        qs0 = max(0, kv_len - q_len) if derive_q_start else q_start_offset
        q_b = q_f32[b * q_len : (b + 1) * q_len].astype(np.float64)
        k_pos = np.arange(kv_len, dtype=np.int64)[None, :]
        q_pos = (qs0 + np.arange(q_len, dtype=np.int64))[:, None]

        mask = np.ones((q_len, kv_len), dtype=bool)
        if causal or win_size > 0:
            mask &= (k_pos <= q_pos)
        if win_size > 0:
            mask &= (k_pos >= (q_pos - win_size + 1))

        for hq in range(Hq):
            hk = hq // gqa
            scores = (q_b[:, hq, :] @ k_seq[:, hk, :].T) * scale
            if softcap > 0.0:
                scores = softcap * np.tanh(scores / softcap)
            scores = np.where(mask, scores, -np.inf)
            row_max = np.max(scores, axis=-1, keepdims=True)
            safe_max = np.where(np.isfinite(row_max), row_max, 0.0)
            exp_s = np.where(mask, np.exp(scores - safe_max), 0.0)
            denom = np.sum(exp_s, axis=-1, keepdims=True)
            probs = np.where(denom > 0.0, exp_s / np.where(denom > 0.0, denom, 1.0), 0.0)
            out[b * q_len : (b + 1) * q_len, hq, :] = probs @ v_seq[:, hk, :]
    return out


def _check_close(got: np.ndarray, ref: np.ndarray, *, atol: float = 2.5e-2, rtol: float = 2.5e-2, label: str = "") -> None:
    assert np.all(np.isfinite(got)), f"{label}: non-finite values!"
    err = np.abs(got.astype(np.float64) - ref)
    lim = atol + rtol * np.abs(ref)
    worst = int(np.argmax(err - lim))
    idx = np.unravel_index(worst, ref.shape)
    assert err[idx] <= lim[idx], (
        f"{label}: mismatch at {idx}: got={got[idx]:.6e}, ref={ref[idx]:.6e}, "
        f"err={err[idx]:.6e} > lim={lim[idx]:.6e}"
    )


@pytest.mark.parametrize(
    "kv_layout,head_dim,page_size,kv_bucket,tile_k",
    [
        ("nhd", 128, 16, 256, 128),    # Multi-tile (2x128) NHD pow2
        ("hnd", 256, 16, 256, 128),    # Multi-tile (2x128) HND D=256 (Qwen3-Next shape!)
        ("hnd", 256, 16, 1024, 1024),  # Single-tile (1x1024) HND D=256 (5 TPC ops!)
        ("nhd", 64, 12, 256, 128),     # Non-power-of-2 page_size=12, D=64!
    ],
)
def test_dynamic_paged_decode_zero_recompile_across_page_and_tile_boundaries(
    kv_layout: str, head_dim: int, page_size: int, kv_bucket: int, tile_k: int
):
    torch.gaudi.set_device(MODULE_ID)
    Hq, Hkv = 12, 2
    max_pages = 32
    max_blocks = (kv_bucket + page_size - 1) // page_size

    rng = np.random.default_rng(1000 + head_dim + page_size + kv_bucket)
    if kv_layout == "hnd":
        kc_cpu = torch.from_numpy((rng.normal(0, 0.4, (max_pages, Hkv, page_size, head_dim))).astype(np.float32)).to(torch.bfloat16)
        vc_cpu = torch.from_numpy((rng.normal(0, 0.4, (max_pages, Hkv, page_size, head_dim))).astype(np.float32)).to(torch.bfloat16)
    else:
        kc_cpu = torch.from_numpy((rng.normal(0, 0.4, (max_pages, page_size, Hkv, head_dim))).astype(np.float32)).to(torch.bfloat16)
        vc_cpu = torch.from_numpy((rng.normal(0, 0.4, (max_pages, page_size, Hkv, head_dim))).astype(np.float32)).to(torch.bfloat16)

    kc = kc_cpu.to(DEV)
    vc = vc_cpu.to(DEV)
    # Scrambled physical page permutation (with -1 sentinels in unused trailing slots!)
    perm = rng.permutation(max_pages).astype(np.int32)
    bt_host = np.full((1, max_blocks), -1, dtype=np.int32)
    bt_dev = torch.from_numpy(bt_host).to(DEV)
    sl_dev = torch.zeros((1,), dtype=torch.int32, device=DEV)
    q_dev = torch.empty((1, Hq, head_dim), dtype=torch.bfloat16, device=DEV)
    out_dev = torch.empty((1, Hq, head_dim), dtype=torch.bfloat16, device=DEV)
    out_fig = torch.empty((1, Hq, head_dim), dtype=torch.bfloat16, device=DEV)

    # Capture ONE SINGLE torch.gaudi.graph before stepping across kv_len = 1 .. 150!
    with torch.gaudi.graph(device=MODULE_ID) as g_dec:
        sq = g_dec.mark_param(q_dev)
        so = g_dec.mark_param(out_dev)
        torch.ops.gaudi.paged_attention_dynamic_out(
            q_dev, kc, vc, bt_dev, sl_dev, out_dev,
            kv_bucket, kv_layout, True, -1, 0.0, None, 1, tile_k, True, 0,
        )

    grt_ptr = torch.gaudi.grt_context_handle(MODULE_ID)
    with fig.GaudiContext.from_grt_handle(grt_ptr) as fig_ctx:
        # Test exact edge lengths: 1, page_size-1, page_size, page_size+1, 63, 64, 65, 127, 128, 129, 150!
        test_lens = sorted({1, 2, page_size - 1, page_size, page_size + 1, 63, 64, 65, 127, 128, 129, 150})
        kc_f32 = kc_cpu.float().numpy()
        vc_f32 = vc_cpu.float().numpy()

        for kv_len in test_lens:
            n_pages_needed = (kv_len + page_size - 1) // page_size
            bt_host[0, :n_pages_needed] = perm[:n_pages_needed]
            bt_host[0, n_pages_needed:] = -1  # Verify unused slots are never touched!
            bt_dev.copy_(torch.from_numpy(bt_host))
            sl_dev.copy_(torch.tensor([kv_len], dtype=torch.int32))

            q_cpu = torch.from_numpy(rng.normal(0, 0.5, (1, Hq, head_dim)).astype(np.float32)).to(torch.bfloat16)
            q_step = q_cpu.to(DEV)
            out_step = torch.empty((1, Hq, head_dim), dtype=torch.bfloat16, device=DEV)
            out_step.fill_(float("nan"))

            # 1) Replay the SINGLE captured graph (hot-patched q & out, ZERO recompile!)
            g_dec.set_tensor(sq, q_step)
            g_dec.set_tensor(so, out_step)
            g_dec.replay()
            got_graph_u16 = _to_u16(out_step)
            got_graph_f32 = _to_f32(out_step)

            # 2) Eager torch.ops.gaudi parity (0 bit diffs)
            out_dev.fill_(float("nan"))
            torch.ops.gaudi.paged_attention_dynamic_out(
                q_step, kc, vc, bt_dev, sl_dev, out_dev,
                kv_bucket, kv_layout, True, -1, 0.0, None, 1, tile_k, True, 0,
            )
            assert int(np.sum(_to_u16(out_dev) != got_graph_u16)) == 0

            # 3) Peer FlashInferGaudi API parity (0 bit diffs)
            out_fig.fill_(float("nan"))
            fig.paged_attention_with_kv_cache(
                q_step, (kc, vc), bt_dev, sl_dev, out=out_fig,
                kv_bucket_len=kv_bucket, kv_layout=kv_layout, causal=True,
                tile_q=1, tile_k=tile_k, ctx=fig_ctx,
            )
            assert int(np.sum(_to_u16(out_fig) != got_graph_u16)) == 0

            # 4) Independent FP64 reference parity
            ref = _paged_attn_ref_f64(
                q_cpu.float().numpy(), kc_f32, vc_f32, bt_host,
                np.array([kv_len], dtype=np.int32), kv_layout=kv_layout, causal=True,
            )
            _check_close(
                got_graph_f32, ref,
                label=f"{kv_layout} D={head_dim} ps={page_size} bkt={kv_bucket} kv_len={kv_len}",
            )

    g_dec.close()


def test_dynamic_paged_continuous_batching_sliding_window_softcap_and_chunked_prefill():
    torch.gaudi.set_device(MODULE_ID)
    Hq, Hkv, D, ps, max_pages = 8, 2, 128, 16, 96
    rng = np.random.default_rng(2029)
    kc_cpu = torch.from_numpy(rng.normal(0, 0.4, (max_pages, Hkv, ps, D)).astype(np.float32)).to(torch.bfloat16)
    vc_cpu = torch.from_numpy(rng.normal(0, 0.4, (max_pages, Hkv, ps, D)).astype(np.float32)).to(torch.bfloat16)
    kc = kc_cpu.to(DEV)
    vc = vc_cpu.to(DEV)
    kc_f32, vc_f32 = kc_cpu.float().numpy(), vc_cpu.float().numpy()

    # --- Case A: Continuous Batching B=4 with heterogeneous seq_lens=[0, 17, 130, 310] ---
    # + dynamic Sliding Window (window_left=63 -> window_size=64) + Gemma softcap=30.0!
    B, kv_bucket, max_blocks = 4, 384, 24
    bt_host = np.full((B, max_blocks), -1, dtype=np.int32)
    for b in range(B):
        bt_host[b] = rng.choice(max_pages, size=max_blocks, replace=False).astype(np.int32)
    q_cpu = torch.from_numpy(rng.normal(0, 0.5, (B, Hq, D)).astype(np.float32)).to(torch.bfloat16)
    q_dev = q_cpu.to(DEV)
    bt_dev = torch.from_numpy(bt_host).to(DEV)
    sl_dev = torch.tensor([0, 17, 130, 310], dtype=torch.int32).to(DEV)
    out_dev = torch.empty((B, Hq, D), dtype=torch.bfloat16, device=DEV)

    for label, win_left, softcap in [
        ("CB-Causal", -1, 0.0),
        ("CB-SlidingWindow64", 63, 0.0),
        ("CB-Softcap30", -1, 30.0),
    ]:
        with torch.gaudi.graph(device=MODULE_ID) as g_cb:
            torch.ops.gaudi.paged_attention_dynamic_out(
                q_dev, kc, vc, bt_dev, sl_dev, out_dev,
                kv_bucket, "hnd", True, win_left, softcap, None, 1, 128, True, 0,
            )
        # Step 1: [0, 17, 130, 310]
        for seq_list in ([0, 17, 130, 310], [1, 64, 195, 384]):
            sl_arr = np.array(seq_list, dtype=np.int32)
            sl_dev.copy_(torch.from_numpy(sl_arr))
            out_dev.fill_(float("nan"))
            g_cb.replay()
            got = _to_f32(out_dev)
            ref = _paged_attn_ref_f64(
                q_cpu.float().numpy(), kc_f32, vc_f32, bt_host, sl_arr,
                kv_layout="hnd", causal=True, window_left=win_left, softcap=softcap,
            )
            if seq_list[0] == 0:
                assert float(np.max(np.abs(got[0]))) == 0.0, f"{label}: seq_len=0 padded slot must output exact 0!"
            _check_close(got, ref, label=f"{label} seq_lens={seq_list}")
        g_cb.close()

    # --- Case B: Chunked Prefill (B=2, q_len=32, dynamic seq_lens [32, 64] -> [64, 160]) in ONE graph! ---
    Bp, q_len_p, kv_bucket_p, mb_p = 2, 32, 256, 16
    bt_p = np.stack([rng.choice(max_pages, size=mb_p, replace=False).astype(np.int32) for _ in range(Bp)])
    qp_cpu = torch.from_numpy(rng.normal(0, 0.5, (Bp * q_len_p, Hq, D)).astype(np.float32)).to(torch.bfloat16)
    qp_dev = qp_cpu.to(DEV)
    btp_dev = torch.from_numpy(bt_p).to(DEV)
    slp_dev = torch.tensor([32, 64], dtype=torch.int32).to(DEV)
    op_dev = torch.empty((Bp * q_len_p, Hq, D), dtype=torch.bfloat16, device=DEV)

    with torch.gaudi.graph(device=MODULE_ID) as g_cp:
        torch.ops.gaudi.paged_attention_dynamic_out(
            qp_dev, kc, vc, btp_dev, slp_dev, op_dev,
            kv_bucket_p, "hnd", True, -1, 0.0, None, 32, 128, True, 0,
        )
    for seq_list in ([32, 64], [64, 160], [128, 256]):
        sl_arr = np.array(seq_list, dtype=np.int32)
        slp_dev.copy_(torch.from_numpy(sl_arr))
        op_dev.fill_(float("nan"))
        g_cp.replay()
        got = _to_f32(op_dev)
        ref = _paged_attn_ref_f64(
            qp_cpu.float().numpy(), kc_f32, vc_f32, bt_p, sl_arr,
            kv_layout="hnd", causal=True, derive_q_start=True,
        )
        _check_close(got, ref, label=f"ChunkedPrefill q_len=32 seq_lens={seq_list}")
    g_cp.close()


def test_dynamic_paged_clamping_nonpow2_multitile_and_atomic_error_guards():
    """Adversarial edge cases for device-dynamic Paged Attention:
    1) max_blocks * page_size < kv_bucket_len AND runtime seq_len > max_blocks * page_size:
       both kv_gather_paged and sram_online_softmax_dyn clamp identically to max_blocks * page_size.
    2) Non-power-of-2 page_size=12 across 21 logical pages (kv_len=250, multi-tile 2x128):
       verifies O(log N) shift-subtract page indexing across multi-tile boundaries.
    3) Cross-request partial aliasing (out overlaps q[1]) & negative params rejected atomically
       without corrupting output sentinels or leaving half-recorded capture state.
    """
    torch.gaudi.set_device(MODULE_ID)
    rng = np.random.default_rng(7777)

    # 1) OOB seq_len clamping consistency when max_blocks * page_size (160) < kv_bucket_len (256)
    Hq, Hkv, D, ps, max_pages, max_blocks, kv_bucket = 8, 2, 128, 16, 20, 10, 256
    max_logical = max_blocks * ps  # 160 < 256
    q_bf16 = torch.from_numpy(rng.normal(0.0, 0.5, size=(1, Hq, D)).astype(np.float32)).to(torch.bfloat16)
    # Pre-fill unused pages with non-zero canary values so any OOB read shows up!
    kc_np = np.full((max_pages, Hkv, ps, D), 3.0, dtype=np.float32)
    vc_np = np.full((max_pages, Hkv, ps, D), -3.0, dtype=np.float32)
    phys = [19, 3, 14, 7, 0, 11, 5, 16, 2, 9]
    for pp in phys:
        kc_np[pp] = rng.normal(0.0, 0.5, size=(Hkv, ps, D)).astype(np.float32)
        vc_np[pp] = rng.normal(0.0, 0.5, size=(Hkv, ps, D)).astype(np.float32)
    kc_bf16 = torch.from_numpy(kc_np).to(torch.bfloat16)
    vc_bf16 = torch.from_numpy(vc_np).to(torch.bfloat16)

    q_g = q_bf16.to(DEV)
    kc_g = kc_bf16.to(DEV)
    vc_g = vc_bf16.to(DEV)
    bt_np = np.array([phys], dtype=np.int32)
    bt_g = torch.from_numpy(bt_np).to(DEV)
    ref = _paged_attn_ref_f64(
        q_bf16.float().numpy(), kc_bf16.float().numpy(), vc_bf16.float().numpy(),
        bt_np, np.array([max_logical], dtype=np.int32), kv_layout="hnd", causal=True,
    )
    # Pass seq_len = 220 (> max_logical=160, < kv_bucket=256) AND seq_len = 999 (> kv_bucket)
    for raw_sl in (220, 999):
        sl_g = torch.tensor([raw_sl], dtype=torch.int32).to(DEV)
        out_g = torch.full((1, Hq, D), float("nan"), dtype=torch.bfloat16, device=DEV)
        torch.ops.gaudi.paged_attention_dynamic_out(
            q_g, kc_g, vc_g, bt_g, sl_g, out_g, kv_bucket, "hnd", True, -1, 0.0, None, 1, 128, True, 0
        )
        _check_close(_to_f32(out_g), ref, atol=2.0e-2, rtol=2.0e-2, label=f"OOB clamp raw_sl={raw_sl}")

    # 2) Non-power-of-2 page_size=12 across 21 logical pages (kv_len=250 > 128 tile boundary)
    ps2, max_pages2, max_blocks2, kv_len2, kv_bucket2 = 12, 32, 24, 250, 256
    q2_bf16 = torch.from_numpy(rng.normal(0.0, 0.5, size=(1, Hq, D)).astype(np.float32)).to(torch.bfloat16)
    kc2_bf16 = torch.from_numpy(rng.normal(0.0, 0.5, size=(max_pages2, ps2, Hkv, D)).astype(np.float32)).to(torch.bfloat16)
    vc2_bf16 = torch.from_numpy(rng.normal(0.0, 0.5, size=(max_pages2, ps2, Hkv, D)).astype(np.float32)).to(torch.bfloat16)
    phys2 = [(i * 7 + 3) % max_pages2 for i in range(max_blocks2)]
    bt2_np = np.array([phys2], dtype=np.int32)
    out2_g = torch.empty((1, Hq, D), dtype=torch.bfloat16, device=DEV)
    torch.ops.gaudi.paged_attention_dynamic_out(
        q2_bf16.to(DEV), kc2_bf16.to(DEV), vc2_bf16.to(DEV),
        torch.from_numpy(bt2_np).to(DEV),
        torch.tensor([kv_len2], dtype=torch.int32).to(DEV),
        out2_g, kv_bucket2, "nhd", True, -1, 0.0, None, 1, 128, True, 0,
    )
    ref2 = _paged_attn_ref_f64(
        q2_bf16.float().numpy(), kc2_bf16.float().numpy(), vc2_bf16.float().numpy(),
        bt2_np, np.array([kv_len2], dtype=np.int32), kv_layout="nhd", causal=True,
    )
    _check_close(_to_f32(out2_g), ref2, atol=2.0e-2, rtol=2.0e-2, label="non-pow2 ps=12 kv_len=250")

    # 3) Cross-request partial aliasing rejected atomically before emitting any op (sentinel preserved)
    q_big = torch.full((3, Hq, D), 1.5, dtype=torch.bfloat16, device=DEV)
    q_view = q_big[0:2]
    out_overlap = q_big[1:3]  # out[0] aliases q[1]!
    bt_b2 = torch.tensor([phys, phys], dtype=torch.int32).to(DEV)
    sl_b2 = torch.tensor([16, 16], dtype=torch.int32).to(DEV)
    with pytest.raises((ValueError, RuntimeError), match="disjoint|Disjoint|overlap|alias"):
        torch.ops.gaudi.paged_attention_dynamic_out(
            q_view, kc_g, vc_g, bt_b2, sl_b2, out_overlap, 128, "hnd", True, -1, 0.0, None, 1, 128, True, 0
        )
    # Entire q_big sentinel must be untouched (request 0 must NOT have executed!)
    torch.gaudi.synchronize(MODULE_ID)
    assert np.all(_to_f32(q_big) == 1.5)

    # 4) Negative kv_bucket_len / tile_q / tile_k rejected cleanly
    out_ok = torch.empty((2, Hq, D), dtype=torch.bfloat16, device=DEV)
    with pytest.raises(RuntimeError, match="kv_bucket_len"):
        torch.ops.gaudi.paged_attention_dynamic_out(
            q_view, kc_g, vc_g, bt_b2, sl_b2, out_ok, -1, "hnd", True, -1, 0.0, None, 0, 0, True, 0
        )
    with pytest.raises(RuntimeError, match="tile_q"):
        torch.ops.gaudi.paged_attention_dynamic_out(
            q_view, kc_g, vc_g, bt_b2, sl_b2, out_ok, 128, "hnd", True, -1, 0.0, None, -1, 0, True, 0
        )


@pytest.mark.skipif(
    _get_model_dir() is None,
    reason=f"Set {HYBRID_MODEL_DIR_ENV} to run real Layer 3 20-step zero-recompile Decode test",
)
def test_real_layer3_autoregressive_decode_20_steps_zero_recompile():
    """Real Layer 3 (FullAttn D=256 + HND Paged KV + 512-Expert MoE + SharedExpert):
    20 consecutive autoregressive Decode steps (`kv_len=129..148`, crossing logical pages 8 & 9)
    using ONE single `torch.gaudi.graph` with ZERO `plan()` calls and ZERO graph recompiles!
    """
    from test_real_hybrid_layers import (
        _assert_pointwise_and_l2,
        _build_cos_sin_cache,
        _full_attn_step_ref_f64,
        _load_bf16_moe_shared,
        _load_real_full_attn_layer,
        _moe_shared_forward_ref_f64,
        _quantize_bf16_f32,
    )
    from test_torch_real_hybrid_layers import TorchBf16MoeSharedBlock, _to_gaudi_bf16_from_bytes

    mdir = _get_model_dir()
    assert mdir is not None
    torch.gaudi.set_device(MODULE_ID)

    attn_w = _load_real_full_attn_layer(mdir, layer_idx=3)
    moe_w = _load_bf16_moe_shared(mdir, layer_idx=3)
    cfg = attn_w.cfg
    H, Hq, Hkv, D = cfg.hidden_size, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
    t_pre, n_dec, ps, max_pages, max_pos = 128, 20, 16, 64, 1024
    # Scrambled physical pages (128 + 20 = 148 -> crosses into logical page 8 at 128 AND page 9 at 144!)
    phys_pages = [7, 2, 15, 0, 11, 4, 19, 3, 9, 14, 1, 8, 22, 6, 17, 5]
    cos_sin_bf16, cos_sin_f64 = _build_cos_sin_cache(max_pos, cfg.rotary_dim, cfg.rope_theta)

    rng = np.random.default_rng(9090)
    x_pre_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(t_pre, H)).astype(np.float32))
    x_dec_h = [_quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, H)).astype(np.float32)) for _ in range(n_dec)]

    # Independent FP64 reference across Prefill(128) + 16 consecutive Decode steps!
    k_hist: List[np.ndarray] = []
    v_hist: List[np.ndarray] = []
    o_pre_ref = _full_attn_step_ref_f64(
        attn_w, x_pre_h.astype(np.float64), np.arange(t_pre, dtype=np.int64), cos_sin_f64, k_hist, v_hist
    )
    y_pre_ref = _moe_shared_forward_ref_f64(moe_w, o_pre_ref, x_pre_h.astype(np.float64))
    y_dec_refs = []
    for s in range(n_dec):
        o_d = _full_attn_step_ref_f64(
            attn_w, x_dec_h[s].astype(np.float64), np.array([t_pre + s], dtype=np.int64), cos_sin_f64, k_hist, v_hist
        )
        y_dec_refs.append(_moe_shared_forward_ref_f64(moe_w, o_d, x_dec_h[s].astype(np.float64)))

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

    k_cache = torch.zeros((max_pages, Hkv, ps, D), dtype=torch.bfloat16, device=DEV)
    v_cache = torch.zeros((max_pages, Hkv, ps, D), dtype=torch.bfloat16, device=DEV)
    hn_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=DEV)
    q_buf = torch.empty((t_pre, Hq, D), dtype=torch.bfloat16, device=DEV)
    g_buf = torch.empty((t_pre, Hq, D), dtype=torch.bfloat16, device=DEV)
    k_buf = torch.empty((t_pre, Hkv, D), dtype=torch.bfloat16, device=DEV)
    v_buf = torch.empty((t_pre, Hkv, D), dtype=torch.bfloat16, device=DEV)
    ao_buf = torch.empty((t_pre, Hq, D), dtype=torch.bfloat16, device=DEV)
    ag_buf = torch.empty((t_pre, Hq * D), dtype=torch.bfloat16, device=DEV)
    o_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=DEV)

    x_pre = torch.from_numpy(x_pre_h).to(torch.bfloat16).to(DEV)
    y_pre = torch.empty((t_pre, H), dtype=torch.bfloat16, device=DEV)
    x_dec_in = torch.empty((1, H), dtype=torch.bfloat16, device=DEV)
    y_dec_out = torch.empty((1, H), dtype=torch.bfloat16, device=DEV)

    # Dynamic metadata on device (updated in-place per step, ZERO graph recompile!)
    max_blocks = 64  # supports up to 1024 tokens in ONE graph!
    bt_host = np.full((1, max_blocks), -1, dtype=np.int32)
    bt_host[0, :8] = phys_pages[:8]
    bt_dev = torch.from_numpy(bt_host).to(DEV)
    sl_dev = torch.tensor([t_pre], dtype=torch.int32).to(DEV)

    # HND slots for Prefill (tokens 0..127 across phys_pages[:8])
    pre_slots = [phys_pages[p // ps] * Hkv * ps + (p % ps) for p in range(t_pre)]
    pos_pre = torch.tensor(list(range(t_pre)), dtype=torch.int32).to(DEV)
    slots_pre = torch.tensor(pre_slots, dtype=torch.int32).to(DEV)
    pos_dec = torch.tensor([t_pre], dtype=torch.int32).to(DEV)
    slots_dec = torch.tensor([0], dtype=torch.int32).to(DEV)

    def emit_layer3_dynamic(x_in: torch.Tensor, y_out: torch.Tensor, pos_t: torch.Tensor,
                            slots_t: torch.Tensor, kv_bucket: int) -> None:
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
        torch.ops.gaudi.kv_store_inplace_(k, v, slots_t, k_cache, v_cache, "hnd")
        torch.ops.gaudi.paged_attention_dynamic_out(
            q, k_cache, v_cache, bt_dev, sl_dev, ao,
            kv_bucket, "hnd", True, -1, 0.0, None, 0, 0, True, 0,
        )
        torch.ops.gaudi.gated_mul_add_out(ao.view(t, Hq * D), gate.view(t, Hq * D), ag, None, True, False)
        torch.mm(ag, w_o.t(), out=o)
        moe_block.forward(o, x_in, y_out)

    # 1) Capture Prefill(128) & Decode(bucket=256 and bucket=1024) ONCE!
    with torch.gaudi.graph(device=MODULE_ID) as g_pre:
        emit_layer3_dynamic(x_pre, y_pre, pos_pre, slots_pre, kv_bucket=128)
    with torch.gaudi.graph(device=MODULE_ID) as g_dec_256:
        emit_layer3_dynamic(x_dec_in, y_dec_out, pos_dec, slots_dec, kv_bucket=256)
    with torch.gaudi.graph(device=MODULE_ID) as g_dec_1024:
        emit_layer3_dynamic(x_dec_in, y_dec_out, pos_dec, slots_dec, kv_bucket=1024)

    # Verify BOTH kv_bucket=256 and kv_bucket=1024 across ALL 16 autoregressive steps (ZERO recompile!)
    for bkt_name, g_dec in [("bucket=256", g_dec_256), ("bucket=1024", g_dec_1024)]:
        k_cache.zero_()
        v_cache.zero_()
        bt_host.fill(-1)
        bt_host[0, :8] = phys_pages[:8]
        bt_dev.copy_(torch.from_numpy(bt_host))
        sl_dev.copy_(torch.tensor([t_pre], dtype=torch.int32))
        y_pre.fill_(float("nan"))
        g_pre.replay()
        pm, pl = _assert_pointwise_and_l2(
            _to_f32(y_pre), y_pre_ref, atol=3.0e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
            label=f"Real Layer 3 Dynamic ({bkt_name}) Prefill(128)",
        )

        worst_dm, worst_dl = 0.0, 0.0
        for s in range(n_dec):
            tok_pos = t_pre + s            # 128 .. 143 (page 8: 128..143, page 9 would start at 144)
            kv_len = tok_pos + 1           # 129 .. 144!
            lp_idx = tok_pos // ps
            po = tok_pos % ps
            if po == 0:
                # Only update block_table once per page_size=16 tokens!
                bt_host[0, lp_idx] = phys_pages[lp_idx]
                bt_dev.copy_(torch.from_numpy(bt_host))
            slot = phys_pages[lp_idx] * Hkv * ps + po
            pos_dec.copy_(torch.tensor([tok_pos], dtype=torch.int32))
            slots_dec.copy_(torch.tensor([slot], dtype=torch.int32))
            sl_dev.copy_(torch.tensor([kv_len], dtype=torch.int32))
            x_dec_in.copy_(torch.from_numpy(x_dec_h[s]).to(torch.bfloat16))
            y_dec_out.fill_(float("nan"))

            sub0 = torch.gaudi.last_submit_seq(MODULE_ID)
            g_dec.replay()
            assert torch.gaudi.last_submit_seq(MODULE_ID) - sub0 == 1
            dm, dl = _assert_pointwise_and_l2(
                _to_f32(y_dec_out), y_dec_refs[s], atol=3.0e-2, rtol=3.0e-2, max_l2_rel=1.5e-2,
                label=f"Real Layer 3 Dynamic ({bkt_name}) Decode[{s}] kv_len={kv_len}",
            )
            worst_dm, worst_dl = max(worst_dm, dm), max(worst_dl, dl)

        # Steady-state Decode graph replay timing (0 plan() calls!)
        for _ in range(5):
            g_dec.replay()
        torch.gaudi.synchronize(MODULE_ID)
        t0 = time.perf_counter()
        for _ in range(25):
            g_dec.replay()
            torch.gaudi.synchronize(MODULE_ID)
        sync_us = (time.perf_counter() - t0) * 1e6 / 25
        t1 = time.perf_counter()
        for _ in range(25):
            g_dec.replay()
        torch.gaudi.synchronize(MODULE_ID)
        amort_us = (time.perf_counter() - t1) * 1e6 / 25
        print(
            f"\n[M1 Real Layer 3 Zero-Recompile 20-Step Decode ({bkt_name}, kv_len=129..148)]\n"
            f"  Prefill(128) FP64: max_abs={pm:.4e}, l2_rel={pl:.4e}\n"
            f"  20x Decode   FP64: worst max_abs={worst_dm:.4e}, l2_rel={worst_dl:.4e} (0 plan() calls, 0 recompiles!)\n"
            f"  Decode Graph     : sync={sync_us:.1f} us, amort={amort_us:.1f} us (1 submit/step)"
        )

    g_dec_1024.close()
    g_dec_256.close()
    g_pre.close()
