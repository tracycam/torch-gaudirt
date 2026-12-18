# SPDX-License-Identifier: Apache-2.0
"""In-repo parity and boundary gates for GaudiRT v30001 fused L2 primitives:
  1) torch.ops.gaudi.fp4_fake_quant_out (UE8M0-32 and E4M3FN-16, BF16 & FP32)
  2) Fused 2D checked indexing (flatten_2d_checked via aten::index & aten::index_put_)
  3) torch.ops.gaudi.logits_bias_sample_{partial,finish}_out (greedy, Philox4x32-10
     Gumbel-max, mixed batch, NaN tie-breaking, non-256B-aligned multi-row store).
"""

import pytest
import torch

import torch_gaudirt  # noqa: F401


def _has_gaudi() -> bool:
    return hasattr(torch, "gaudi") and bool(torch.gaudi.is_available())


pytestmark = pytest.mark.skipif(not _has_gaudi(), reason="Requires Gaudi device")


# ── Reference implementations (CPU exact) ────────────────────────────────────

def _ref_ceil_pow2(x: torch.Tensor) -> torch.Tensor:
    bits = x.contiguous().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127
    has_mant = (bits & 0x7FFFFF) != 0
    exp = exp + has_mant.to(torch.int32)
    return ((exp + 127) << 23).view(torch.float32)


def _ref_round_fp4(x: torch.Tensor) -> torch.Tensor:
    mag = x.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    return torch.round(mag / step) * step * torch.sign(x)


def _ref_fp4_fake_quant_ue8m0(x: torch.Tensor) -> torch.Tensor:
    xf = x.float().unflatten(-1, (-1, 32))
    amax = xf.abs().amax(dim=-1).clamp_min(6.0 * (2.0**-126))
    scale = _ref_ceil_pow2(amax * (1.0 / 6.0))
    scaled = (xf / scale.unsqueeze(-1)).clamp(-6.0, 6.0)
    return (_ref_round_fp4(scaled) * scale.unsqueeze(-1)).flatten(-2).to(x.dtype)


def _ref_fp4_fake_quant_e4m3(x: torch.Tensor) -> torch.Tensor:
    xf = x.float().unflatten(-1, (-1, 16))
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / 6.0)).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn).float()
    scaled = (xf / scale).clamp(-6.0, 6.0)
    return (_ref_round_fp4(scaled) * scale).flatten(-2).to(x.dtype)


def _ref_mul32(a: torch.Tensor, b: int):
    p_lo = a * (b & 0xFFFF)
    p_hi = a * (b >> 16)
    hi = (p_hi + (p_lo >> 16)) >> 16
    lo = (((p_hi & 0xFFFF) << 16) + p_lo) & 0xFFFFFFFF
    return hi, lo


def _ref_philox(key: int, c0, c1, c2, c3):
    k0, k1 = key & 0xFFFFFFFF, (key >> 32) & 0xFFFFFFFF
    for _ in range(10):
        hi_b, lo_b = _ref_mul32(c2, 0xCD9E8D57)
        hi_a, lo_a = _ref_mul32(c0, 0xD2511F53)
        c0, c1, c2, c3 = hi_b ^ c1 ^ k0, lo_b, hi_a ^ c3 ^ k1, lo_a
        k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
        k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return c0, c1, c2, c3


def _ref_markov_sample(base_logits, bias, temperatures, key, offset, step, step_dtype, vocab_start):
    rows, padded = base_logits.shape
    width = bias.shape[1] if bias is not None else padded
    val = base_logits.float().clone()
    if bias is not None:
        val[:, :width] += bias.float()
    val = val.to(step_dtype).float()
    logits_out = val.to(step_dtype)
    keys = val.clone()
    if temperatures is not None:
        quads = vocab_start // 4 + torch.arange((padded + 3) // 4, dtype=torch.int64)
        w = _ref_philox(
            key,
            quads[None, :],
            torch.arange(rows, dtype=torch.int64)[:, None],
            torch.full((1, 1), step, dtype=torch.int64),
            offset.reshape(1, 1) & 0xFFFFFFFF,
        )
        w = torch.broadcast_tensors(*w)
        bits = torch.stack(w, dim=-1).reshape(rows, -1)[:, :padded]
        u = (bits.float() + 0.5) * 2.3283064365386963e-10
        exp_noise = -torch.log1p(-u)
        sampled = temperatures != 0
        safe_t = torch.where(sampled, temperatures, 1.0)[:, None]
        noised = val / safe_t - torch.log(exp_noise)
        keys = torch.where(sampled[:, None], noised, val)
    cols = torch.arange(padded)
    keys = torch.where(cols[None, :] < width, keys, float("-inf"))
    # Lowest NaN index else lowest argmax index
    out = []
    for r in range(rows):
        row_k = keys[r, :width]
        nans = torch.isnan(row_k).nonzero(as_tuple=False)
        if nans.numel() > 0:
            out.append(int(nans[0].item()) + vocab_start)
        else:
            out.append(int(row_k.argmax().item()) + vocab_start)
    return torch.tensor(out, dtype=torch.int64), logits_out


# ── Tests ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale_mode,shapes", [
    (0, [(1, 32), (3, 128), (17, 512), (0, 32)]),
    (1, [(1, 16), (3, 48), (17, 512), (0, 16)]),
])
def test_fp4_fake_quant_parity(dtype, scale_mode, shapes):
    dev = torch.device("gaudi:0")
    gen = torch.Generator().manual_seed(42)
    ref_fn = _ref_fp4_fake_quant_ue8m0 if scale_mode == 0 else _ref_fp4_fake_quant_e4m3
    for shape in shapes:
        if shape[0] == 0:
            x = torch.empty(shape, dtype=dtype, device=dev)
            out = torch.empty_like(x)
            torch.ops.gaudi.fp4_fake_quant_out(x, out, scale_mode)
            assert out.shape == shape
            continue
        x_cpu = (torch.randn(shape, generator=gen) * 3.5).to(dtype)
        # Inject exact zero block + ties-to-even boundary block
        x_cpu[0, : (32 if scale_mode == 0 else 16)] = 0.0
        if shape[0] >= 2 and shape[1] >= 16:
            ties = torch.tensor(
                [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0,
                 -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -6.0],
                dtype=dtype,
            )
            x_cpu[1, :16] = ties
        ref = ref_fn(x_cpu)
        x_g = x_cpu.to(dev)
        out_g = torch.empty_like(x_g)
        torch.ops.gaudi.fp4_fake_quant_out(x_g, out_g, scale_mode)
        torch.gaudi.synchronize(0)
        got = out_g.cpu()
        assert torch.equal(got, ref), (
            f"fp4_fake_quant mismatch mode={scale_mode} dtype={dtype} shape={shape}: "
            f"max_diff={(got.float() - ref.float()).abs().max().item()}"
        )


@pytest.mark.parametrize("i0_dt,i1_dt", [
    (torch.int32, torch.int32),
    (torch.int32, torch.int64),
    (torch.int64, torch.int32),
    (torch.int64, torch.int64),
])
def test_flatten_2d_checked_index_and_put(i0_dt, i1_dt):
    dev = torch.device("gaudi:0")
    gen = torch.Generator().manual_seed(123)
    table_cpu = torch.randint(-10000, 10000, (13, 19), generator=gen, dtype=torch.int32)
    table_g = table_cpu.to(dev)

    # 1) 1D same-shape with negative wrapping
    r1 = torch.tensor([0, -1, 5, -13, 12], dtype=i0_dt)
    c1 = torch.tensor([0, -1, 10, -19, 18], dtype=i1_dt)
    ref1 = table_cpu[r1.long(), c1.long()]
    got1 = table_g[r1.to(dev), c1.to(dev)].cpu()
    assert torch.equal(got1, ref1)

    # 2) 2D broadcast [R, 1] x [R, C] (matches req_to_token[req[:, None], offsets])
    r2 = torch.tensor([[0], [3], [-1], [7]], dtype=i0_dt)
    c2 = torch.randint(-19, 19, (4, 17), generator=gen, dtype=i1_dt)
    ref2 = table_cpu[r2.long(), c2.long()]
    got2 = table_g[r2.to(dev), c2.to(dev)].cpu()
    assert torch.equal(got2, ref2)

    # 3) 2D index_put_
    vals = torch.randint(-999, 999, (5,), generator=gen, dtype=torch.int32)
    t_ref = table_cpu.clone()
    t_ref[r1.long(), c1.long()] = vals
    t_g = table_cpu.to(dev)
    t_g[r1.to(dev), c1.to(dev)] = vals.to(dev)
    assert torch.equal(t_g.cpu(), t_ref)

    # 4) High 32-bit OOB word in int64 must trip sticky OOB (never silently truncate)
    if i0_dt == torch.int64:
        bad_r = torch.tensor([1 << 32], dtype=torch.int64, device=dev)
        good_c = torch.tensor([0], dtype=i1_dt, device=dev)
        with pytest.raises((IndexError, RuntimeError)):
            _ = table_g[bad_r, good_c].cpu()


@pytest.mark.parametrize("base_dt,step_dt", [
    (torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32),
])
def test_logits_bias_sample_parity(base_dt, step_dt):
    dev = torch.device("gaudi:0")
    gen = torch.Generator().manual_seed(777)
    # Include non-256B-aligned BF16 row width (19008 * 2 % 256 == 128) across multi-row!
    rows, padded, width, vocab_start = 4, 19008, 19004, 19008
    base_cpu = (torch.randn((rows, padded), generator=gen) * 2.0).to(base_dt)
    bias_cpu = (torch.randn((rows, width), generator=gen) * 0.5).to(base_dt)
    # Row 0: greedy (temp=0), Row 1: sampled (temp=0.7), Row 2: greedy with NaN, Row 3: sampled (temp=1.3)
    temps_cpu = torch.tensor([0.0, 0.7, 0.0, 1.3], dtype=torch.float32)
    base_cpu[2, 1234] = float("nan")
    base_cpu[2, 5678] = float("nan")
    off_cpu = torch.tensor([17], dtype=torch.int64)
    key = 0x123456789ABCDEF0 & ((1 << 63) - 1)
    step = 3

    ref_toks, ref_logits = _ref_markov_sample(
        base_cpu, bias_cpu, temps_cpu, key, off_cpu, step, step_dt, vocab_start
    )

    parts = 8
    step_code = 1 if step_dt == torch.bfloat16 else 0
    logits_out_g = torch.empty((rows, padded), dtype=step_dt, device=dev)
    partials_g = torch.empty((rows, parts * 64), dtype=torch.float32, device=dev)
    out_g = torch.empty((rows,), dtype=torch.int64, device=dev)

    torch.ops.gaudi.logits_bias_sample_partial_out(
        base_cpu.to(dev),
        bias_cpu.to(dev),
        temps_cpu.to(dev),
        off_cpu.to(dev),
        logits_out_g,
        partials_g,
        width,
        vocab_start,
        parts,
        key,
        step,
        step_code,
    )
    torch.ops.gaudi.logits_bias_sample_finish_out(partials_g, out_g, rows, parts, 1)
    torch.gaudi.synchronize(0)

    got_toks = out_g.cpu()
    got_logits = logits_out_g.cpu()
    assert torch.equal(got_toks, ref_toks), f"token mismatch: got={got_toks.tolist()} ref={ref_toks.tolist()}"
    # Compare non-NaN logits bit-for-bit
    nan_mask = torch.isnan(ref_logits)
    assert torch.equal(torch.isnan(got_logits), nan_mask)
    assert torch.equal(got_logits[~nan_mask], ref_logits[~nan_mask])


@pytest.mark.parametrize("num_experts,scoring", [(256, "sigmoid"), (160, "sqrtsoftplus")])
@pytest.mark.parametrize("vr_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("valid_val", [0, 3, 8, 12, -5])
def test_moe_router_topk_masked_parity(num_experts, scoring, vr_dtype, valid_val):
    dev = torch.device("gaudi:0")
    gen = torch.Generator().manual_seed(42)
    T, K = 8, 8
    logits_cpu = torch.randn((T, num_experts), generator=gen, dtype=torch.float32)
    bias_cpu = torch.randn((num_experts,), generator=gen, dtype=torch.float32) * 0.1
    logits_g = logits_cpu.to(dev)
    bias_g = bias_cpu.to(dev)
    vr_g = torch.tensor([valid_val], dtype=vr_dtype, device=dev)

    ref_w = torch.empty((T, K), dtype=torch.float32, device=dev)
    ref_ids = torch.empty((T, K), dtype=torch.int32, device=dev)
    torch.ops.gaudi.moe_router_topk_out(
        logits_g, ref_w, ref_ids, K, bias_g, scoring, True, 2.5
    )
    got_w = torch.empty((T, K), dtype=torch.float32, device=dev)
    got_ids = torch.empty((T, K), dtype=torch.int32, device=dev)
    torch.ops.gaudi.moe_router_topk_out(
        logits_g, got_w, got_ids, K, bias_g, scoring, True, 2.5, vr_g
    )
    torch.gaudi.synchronize(0)

    eff = max(0, min(T, valid_val))
    rw, ri = ref_w.cpu(), ref_ids.cpu()
    gw, gi = got_w.cpu(), got_ids.cpu()
    if eff > 0:
        assert torch.equal(gw[:eff], rw[:eff])
        assert torch.equal(gi[:eff], ri[:eff])
    if eff < T:
        assert torch.equal(gw[eff:], torch.zeros((T - eff, K), dtype=torch.float32))
        assert torch.equal(gi[eff:], torch.full((T - eff, K), -1, dtype=torch.int32))


@pytest.mark.parametrize("dtype", [torch.int32, torch.bfloat16, torch.float32])
def test_sort_and_topk_direct_output_parity(dtype):
    dev = torch.device("gaudi:0")
    gen = torch.Generator().manual_seed(99)
    if dtype == torch.int32:
        x_cpu = torch.randint(-1000, 1000, (5, 37), generator=gen, dtype=torch.int32)
    else:
        x_cpu = torch.randn((5, 37), generator=gen, dtype=torch.float32).to(dtype)
    x_g = x_cpu.to(dev)
    sv_g, si_g = torch.sort(x_g, dim=-1, descending=False)
    tv_g, ti_g = torch.topk(x_g, k=8, dim=-1, largest=True, sorted=True)
    # 0-length boundary
    empty_g = torch.empty((0, 16), dtype=dtype, device=dev)
    ev_g, ei_g = torch.sort(empty_g, dim=-1)
    torch.gaudi.synchronize(0)

    sv_ref, _ = torch.sort(x_cpu, dim=-1, descending=False)
    tv_ref, _ = torch.topk(x_cpu, k=8, dim=-1, largest=True, sorted=True)
    assert torch.equal(sv_g.cpu(), sv_ref)
    assert torch.equal(x_cpu.gather(-1, si_g.cpu()), sv_ref)
    assert torch.equal(tv_g.cpu(), tv_ref)
    assert torch.equal(x_cpu.gather(-1, ti_g.cpu()), tv_ref)
    assert ev_g.shape == (0, 16) and ei_g.shape == (0, 16) and ei_g.dtype == torch.int64


@pytest.mark.parametrize("M,K,N,trans_b", [(1, 128, 64, True), (7, 20, 33, True), (4, 64, 48, False), (0, 64, 32, True)])
def test_mm_bf16_out_dtype_fp32_parity(M, K, N, trans_b):
    dev = torch.device("gaudi:0")
    gen = torch.Generator().manual_seed(123)
    a_cpu = torch.randn((M, K), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    b_raw = torch.randn((N, K) if trans_b else (K, N), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    a_g = a_cpu.to(dev)
    b_g = b_raw.to(dev).t() if trans_b else b_raw.to(dev)

    out_g = torch.mm(a_g, b_g, out_dtype=torch.float32)
    out_buf = torch.empty((M, N), dtype=torch.float32, device=dev)
    torch.mm(a_g, b_g, out_dtype=torch.float32, out=out_buf)
    torch.gaudi.synchronize(0)

    b_ref = b_raw.float().t() if trans_b else b_raw.float()
    ref = torch.mm(a_cpu.float(), b_ref)
    assert out_g.dtype == torch.float32
    assert out_buf.dtype == torch.float32
    if M > 0:
        torch.testing.assert_close(out_g.cpu(), ref, atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(out_buf.cpu(), ref, atol=2e-2, rtol=1e-2)
    else:
        assert out_g.shape == (0, N) and out_buf.shape == (0, N)
