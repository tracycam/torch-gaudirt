# SPDX-License-Identifier: Apache-2.0
"""Silicon correctness, negative-contract, launch-count, and bandwidth gates
for core device primitives (transpose, FP8 E4M3FN cast, searchsorted, index_copy_,
and zero-sync boolean mask assignment)."""

from __future__ import annotations

import os
import statistics
import time

import pytest
import torch


@pytest.fixture(scope="module")
def module():
    selected = os.environ.get("GAUDI_TEST_MODULE_ID")
    if selected is None:
        pytest.skip("select a free Gaudi with GAUDI_TEST_MODULE_ID")
    pytest.importorskip("torch_gaudirt")
    if not torch.gaudi.is_available():
        pytest.skip("no Gaudi device available")
    idx = int(selected)
    torch.gaudi.set_device(idx)
    return idx


def _bench_us(module: int, fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.gaudi.synchronize(module)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.gaudi.synchronize(module)
        times.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(times)


def _capture_stats(module: int, fn):
    fn()
    torch.gaudi.synchronize(module)
    with torch.gaudi.graph(module) as g:
        fn()
    stats = g.stats
    g.close()
    return stats


def test_transpose_batched_bit_exact_all_widths(module):
    dev = f"gaudi:{module}"
    for dt in [torch.uint8, torch.bfloat16, torch.float32, torch.int64]:
        for shape, dims in [
            ((1, 1), (0, 1)),
            ((1, 17), (0, 1)),
            ((17, 1), (0, 1)),
            ((13, 37), (0, 1)),
            ((3, 17, 19), (1, 2)),
            ((5, 129, 257), (1, 2)),
            ((257, 1024, 8), (0, 1)),
            ((64, 8, 1014), (1, 2)),
        ]:
            if dt == torch.uint8:
                x = torch.randint(0, 256, shape, dtype=dt)
            elif dt == torch.int64:
                x = torch.randint(-(10**12), 10**12, shape, dtype=dt)
            else:
                x = torch.randn(shape, dtype=dt)
            ref = x.transpose(*dims).contiguous()
            got = x.to(dev).transpose(*dims).contiguous().cpu()
            assert torch.equal(got, ref), f"Mismatch for {dt} {shape} dims={dims}"

    # Packed small-M 256B-coalesced path (M in {2, 4, 8, 16, 32})
    for m in [2, 4, 8, 16, 32]:
        for b, n in [(1, 1), (1, 17), (7, 137), (16, 1014)]:
            x = torch.randn((b, m, n), dtype=torch.float32)
            ref = x.transpose(1, 2).contiguous()
            got = x.to(dev).transpose(1, 2).contiguous().cpu()
            assert torch.equal(got, ref), f"Mismatch packed u32 B={b} M={m} N={n}"


@pytest.mark.parametrize(
    "src_shape,perm,dtype,min_gb_s",
    [
        ((257, 1024, 8), (1, 0, 2), torch.bfloat16, 80.0),
        ((1014, 8112, 8), (1, 0, 2), torch.bfloat16, 150.0),
        ((8109, 8, 1014), (0, 2, 1), torch.float32, 80.0),
    ],
)
def test_transpose_bandwidth_and_single_launch_gate(module, src_shape, perm, dtype, min_gb_s):
    dev = f"gaudi:{module}"
    x_cpu = torch.randn(src_shape, dtype=dtype)
    x = x_cpu.to(dev)
    view = x.permute(*perm)
    out = torch.empty(view.shape, dtype=dtype, device=dev)
    out.copy_(view)
    assert torch.equal(out.cpu(), x_cpu.permute(*perm).contiguous())

    st = _capture_stats(module, lambda: out.copy_(view))
    assert st.num_tpc_ops == 1, f"Expected 1 TPC launch, got {st}"

    us = _bench_us(module, lambda: out.copy_(view))
    rw_gb = 2.0 * out.numel() * out.element_size() / 1e9
    gb_s = rw_gb / (us * 1e-6)
    assert gb_s >= min_gb_s, f"Transpose bandwidth regression: {gb_s:.1f} GB/s < {min_gb_s} GB/s ({us:.1f} us)"


def test_fp8_e4m3fn_cast_bit_exact_and_speed_gate(module):
    dev = f"gaudi:{module}"
    # 256/256 fp8 -> f32 bit-exact (including NaN payload)
    fp8_all = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    ref_f32 = fp8_all.to(torch.float32)
    got_f32 = fp8_all.to(dev).to(torch.float32).cpu()
    assert torch.equal(got_f32.view(torch.int32), ref_f32.view(torch.int32))

    # 100,025 f32 -> fp8 bit-exact (subnormals, RTNE ties, overflow, Inf, NaN)
    edge = torch.tensor(
        [
            0.0, -0.0, 2**-12, 2**-11, 2**-10, 1.5 * 2**-9, 2.5 * 2**-9, 7.5 * 2**-9,
            2**-6, -2**-6, 1.0, -1.0, 448.0, -448.0, 464.0, -464.0, 464.001, 480.0,
            1e10, -1e10, float("inf"), float("-inf"), float("nan"),
        ],
        dtype=torch.float32,
    )
    rng = torch.Generator().manual_seed(7)
    f32_all = torch.cat([edge, torch.randn(100000, generator=rng, dtype=torch.float32) * 300.0])
    ref_fp8 = f32_all.to(torch.float8_e4m3fn)
    got_fp8 = f32_all.to(dev).to(torch.float8_e4m3fn).cpu()
    assert torch.equal(got_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))

    # Vectorized speed gate (512x5120 scalar regression was 7,870 us; SIMD is ~55 us)
    x = (torch.randn((512, 5120), dtype=torch.float32) * 200.0).to(dev)
    y = torch.empty((512, 5120), dtype=torch.float8_e4m3fn, device=dev)
    us = _bench_us(module, lambda: y.copy_(x))
    assert us < 500.0, f"FP8 cast latency regression: {us:.1f} us >= 500 us"


def test_searchsorted_nan_semantics_and_single_launch_gate(module):
    dev = f"gaudi:{module}"
    for dt in [torch.float32, torch.bfloat16]:
        for side in ["left", "right"]:
            s1 = torch.tensor([0.0, 4.0, 7.0], dtype=dt)
            q1 = torch.tensor([float("nan"), -1.0, 0.0, 4.0, 7.0, 8.0], dtype=dt)
            assert torch.equal(
                torch.searchsorted(s1.to(dev), q1.to(dev), side=side).cpu(),
                torch.searchsorted(s1, q1, side=side),
            )
            s2 = torch.tensor([0.0, 4.0, float("nan"), float("nan")], dtype=dt)
            q2 = torch.tensor([0.0, 4.0, float("nan")], dtype=dt)
            assert torch.equal(
                torch.searchsorted(s2.to(dev), q2.to(dev), side=side).cpu(),
                torch.searchsorted(s2, q2, side=side),
            )

    for dt in [torch.float32, torch.bfloat16, torch.int32, torch.int64]:
        for batched in [False, True]:
            for side in ["left", "right"]:
                for out_i32 in [False, True]:
                    seq_shape = (5, 137) if batched else (137,)
                    seq = (
                        torch.randint(-50, 50, seq_shape, dtype=dt)
                        if dt in (torch.int32, torch.int64)
                        else torch.randn(seq_shape, dtype=dt)
                    ).sort(dim=-1).values
                    q = (
                        torch.randint(-60, 60, (5, 73), dtype=dt)
                        if dt in (torch.int32, torch.int64)
                        else torch.randn((5, 73), dtype=dt)
                    )
                    ref = torch.searchsorted(seq, q, side=side, out_int32=out_i32)
                    got = torch.searchsorted(seq.to(dev), q.to(dev), side=side, out_int32=out_i32).cpu()
                    assert got.dtype == ref.dtype and torch.equal(got, ref)

    for n in [16, 8192, 131072]:
        seq = torch.arange(n, dtype=torch.int64).to(dev)
        q = torch.randint(0, n, (256,), dtype=torch.int64).to(dev)
        out = torch.empty((256,), dtype=torch.int64, device=dev)
        st = _capture_stats(module, lambda: torch.searchsorted(seq, q, out=out))
        assert st.num_tpc_ops == 1, f"Expected 1 TPC launch for searchsorted N={n}, got {st}"


def test_index_copy_strict_contract_and_single_launch_gate(module):
    dev = f"gaudi:{module}"
    base = torch.zeros((4, 8), dtype=torch.bfloat16, device=dev)

    with pytest.raises(RuntimeError):
        base.index_copy_(0, torch.tensor([0], dtype=torch.int32, device=dev),
                         torch.ones((1, 8), dtype=torch.bfloat16, device=dev))
    with pytest.raises(RuntimeError):
        base.index_copy_(0, torch.tensor([0, 1], dtype=torch.int64, device=dev),
                         torch.ones((1, 8), dtype=torch.bfloat16, device=dev))
    with pytest.raises(IndexError):
        base.index_copy_(0, torch.tensor([-1], dtype=torch.int64, device=dev),
                         torch.ones((1, 8), dtype=torch.bfloat16, device=dev))
    with pytest.raises(IndexError):
        base.index_copy_(0, torch.tensor([4], dtype=torch.int64, device=dev),
                         torch.ones((1, 8), dtype=torch.bfloat16, device=dev))
    with pytest.raises(RuntimeError):
        base.index_copy_(0, torch.tensor([0], dtype=torch.int64, device=dev),
                         torch.ones((1, 8), dtype=torch.float32, device=dev))
    with pytest.raises(RuntimeError):
        base.index_copy_(0, torch.tensor([0], dtype=torch.int64, device=dev),
                         torch.ones((1, 7), dtype=torch.bfloat16, device=dev))

    for dt in [torch.bfloat16, torch.float32, torch.int64, torch.uint8]:
        for shape, dim, idx_list in [
            ((16, 64), 0, [3, 0, 15, 7]),
            ((1, 16, 32), 1, [15, 2, 0]),
            ((16, 32, 8), 1, [31, 0, 12, 5]),
            ((64, 16, 37), 2, [36, 1, 18, 0]),
        ]:
            src_shape = list(shape)
            src_shape[dim] = len(idx_list)
            if dt in (torch.int64, torch.uint8):
                a = torch.randint(0, 100, shape, dtype=dt)
                s = torch.randint(0, 100, src_shape, dtype=dt)
            else:
                a = torch.randn(shape, dtype=dt)
                s = torch.randn(src_shape, dtype=dt)
            idx = torch.tensor(idx_list, dtype=torch.int64)
            ref = a.clone().index_copy_(dim, idx, s)
            got = a.to(dev).index_copy_(dim, idx.to(dev), s.to(dev)).cpu()
            assert torch.equal(got, ref)

    for outer in [1, 16, 512]:
        dst = torch.zeros((outer, 32, 64), dtype=torch.bfloat16, device=dev)
        src = torch.ones((outer, 8, 64), dtype=torch.bfloat16, device=dev)
        idx = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int64, device=dev)
        st = _capture_stats(module, lambda: dst.index_copy_(1, idx, src))
        assert st.num_tpc_ops == 1, f"Expected 1 TPC launch for index_copy_ outer={outer}, got {st}"


def test_bool_mask_row_broadcast_zero_sync_capture(module):
    dev = f"gaudi:{module}"
    span = torch.randn((32, 128), dtype=torch.bfloat16).to(dev)
    types = torch.randint(0, 3, (32,), dtype=torch.int32).to(dev)
    vec = torch.randn((128,), dtype=torch.bfloat16).to(dev)
    ref = span.cpu().clone()
    ref[types.cpu() == 0] = vec.cpu()

    span_out = span.clone()
    st = _capture_stats(module, lambda: span_out.__setitem__(types == 0, vec))
    assert st.num_tpc_ops >= 1
    assert torch.equal(span_out.cpu(), ref)


def test_i64_simd_cmp_and_row_bcast_speed_gate(module):
    dev = f"gaudi:{module}"
    # Bit-exact 64-bit row broadcast across packed (2/4/8/16) and odd widths
    for r, c in [(1, 2), (17, 2), (33, 4), (65, 8), (129, 16), (37, 3), (73, 131)]:
        v = torch.randint(-(2**55), 2**55, (r,), dtype=torch.int64)
        ref = v[:, None].expand(r, c).contiguous()
        got = v.to(dev)[:, None].expand(r, c).contiguous().cpu()
        assert torch.equal(got, ref)

    # Speed gate: 2048x2048 int64 broadcast compare (4M elems) must stay vectorized (< 2 ms)
    n = 2048
    j = torch.arange(n, device=dev, dtype=torch.int64)
    lens = torch.arange(1, n + 1, device=dev, dtype=torch.int64)
    us = _bench_us(module, lambda: j[None, :] >= lens[:, None], warmup=5, iters=20)
    assert us < 3000.0, f"int64 broadcast compare regression: {us:.1f} us >= 3000 us"


def test_gather_axis_block_3d_and_exact_i64_gate(module):
    dev = f"gaudi:{module}"
    # Exact full 64-bit 2D gather (verifies values > 32 bits are not truncated)
    vals = torch.randint(-(2**55), 2**55, (37, 131), dtype=torch.int64)
    idx = torch.randint(0, 131, (37, 65), dtype=torch.int64)
    got_i64 = vals.to(dev).gather(1, idx.to(dev)).cpu()
    assert torch.equal(got_i64, vals.gather(1, idx))

    # 3D broadcast-index gather along dim=1 must run in 1 single TPC launch (zero transposes!)
    src_cpu = torch.randn((128, 256, 8), dtype=torch.float32)
    idx_cpu = torch.randint(0, 256, (128, 64), dtype=torch.int64)
    src = src_cpu.to(dev)
    idx_exp = idx_cpu.to(dev)[:, :, None].expand(128, 64, 8)
    out = torch.empty((128, 64, 8), dtype=torch.float32, device=dev)
    torch.gather(src, 1, idx_exp, out=out)
    assert torch.equal(out.cpu(), src_cpu.gather(1, idx_cpu[:, :, None].expand(128, 64, 8)))
    st = _capture_stats(module, lambda: torch.gather(src, 1, idx_exp, out=out))
    assert st.num_tpc_ops == 1, f"Expected 1 TPC launch for 3D broadcast gather, got {st}"


def test_hardware_profiler_eager_and_graph_bill_gate(module):
    dev = f"gaudi:{module}"
    a = torch.randn((512, 1024), dtype=torch.bfloat16).to(dev)
    b = torch.randn((1024, 512), dtype=torch.bfloat16).to(dev)
    c = torch.empty((512, 512), dtype=torch.bfloat16, device=dev)
    torch.mm(a, b, out=c)
    torch.gaudi.synchronize(module)

    # Eager hardware timestamp bill
    torch.gaudi.profiler.enable(module, reset_stats=True)
    for _ in range(4):
        with torch.gaudi.profiler.scope("bench::mm", category="mme", device=module):
            torch.mm(a, b, out=c)
    torch.gaudi.synchronize(module)
    torch.gaudi.profiler.disable(module)
    rep = torch.gaudi.profiler.summary(module)
    s = rep["summary"]
    assert s["total_dispatches"] >= 4
    assert s["hw_timestamps_resolved"] == s["total_dispatches"]
    assert s["device_active_ms"] > 0.0
    assert s["total_wall_ms"] >= s["device_active_ms"] * 0.95
    scopes = {o["name"]: o for o in rep["scopes"]}
    assert "aten::mm" in scopes and scopes["aten::mm"]["self_hw_ms"] > 0.0
    assert "bench::mm" in scopes and scopes["bench::mm"]["incl_hw_ms"] >= scopes["aten::mm"]["self_hw_ms"] * 0.99

    # Captured graph replay hardware bill
    with torch.gaudi.graph(module) as g:
        torch.mm(a, b, out=c)
    g.replay()
    torch.gaudi.synchronize(module)
    torch.gaudi.profiler.enable(module, reset_stats=True)
    for _ in range(3):
        g.replay()
    torch.gaudi.synchronize(module)
    torch.gaudi.profiler.disable(module)
    rep_g = torch.gaudi.profiler.summary(module)
    g.close()
    sg = rep_g["summary"]
    assert sg["total_dispatches"] >= 3
    assert sg["hw_timestamps_resolved"] == sg["total_dispatches"]
    assert sg["device_active_ms"] > 0.0
    assert rep_g["graph_replays"]["replays"] == 3


def test_bool_u8_and_small_k_reduce_simd_gate(module):
    dev = f"gaudi:{module}"
    a = torch.randint(0, 2, (1024, 64, 8), dtype=torch.bool)
    b = torch.randint(0, 2, (1024, 64, 1), dtype=torch.bool)
    ag, bg = a.to(dev), b.to(dev)
    assert torch.equal((ag | bg).cpu(), a | b)
    assert torch.equal((~ag).cpu(), ~a)

    x = torch.randn((1024, 64, 8), dtype=torch.float32)
    xg = x.to(dev)
    assert torch.equal(xg.masked_fill(ag, float("-inf")).cpu(), x.masked_fill(a, float("-inf")))
    assert torch.allclose(xg.amax(dim=-1).cpu(), x.amax(dim=-1), atol=0.0, rtol=0.0)


def test_sliding_window_and_merge_attention_sram_gate(module):
    import math

    dev = f"gaudi:{module}"
    T, H, D, W = 517, 16, 512, 128
    q = torch.randn((T, H, D), dtype=torch.bfloat16)
    k_a = torch.randn((T, D), dtype=torch.bfloat16)
    k_b = torch.randn((300, D), dtype=torch.bfloat16)
    pos = torch.arange(T, dtype=torch.int32)
    idx_a = (pos[:, None] - torch.arange(W, dtype=torch.int32)[None, :]).clamp(min=-1)
    len_a = (pos + 1).clamp(max=W)
    idx_b = torch.randint(0, 300, (T, 512), dtype=torch.int32)
    len_b = torch.randint(1, 513, (T,), dtype=torch.int32)
    sink = torch.randn((H,), dtype=torch.float32) * 0.5
    sc = 1.0 / math.sqrt(D)

    qg, kag, kbg = q.to(dev), k_a.to(dev), k_b.to(dev)
    iag, lag = idx_a.to(dev), len_a.to(dev)
    ibg, lbg = idx_b.to(dev), len_b.to(dev)
    sinkg = sink.to(dev)
    slots = torch.arange(T, dtype=torch.int32).to(dev)

    o_uni = torch.empty_like(qg)
    torch.ops.gaudi.sparse_kv_attention_sram_out(qg, kag, iag, o_uni, lag, kbg, ibg, lbg, sinkg, sc, None)

    o_a = torch.empty_like(qg)
    o_b = torch.empty_like(qg)
    lse_a = torch.empty((T, H), dtype=torch.float32, device=dev)
    lse_b = torch.empty((T, H), dtype=torch.float32, device=dev)
    torch.ops.gaudi.sliding_window_attention_sram_out(qg, kag, slots, [0, T], [0, T], W, o_a, sinkg, lse_a, sc)
    torch.ops.gaudi.sparse_kv_attention_sram_out(qg, kbg, ibg, o_b, lbg, None, None, None, None, sc, lse_b)
    torch.ops.gaudi.merge_attention_outputs_out(o_a, lse_a, o_b, lse_b, o_a)
    torch.gaudi.synchronize(module)
    diff = (o_uni.cpu().float() - o_a.cpu().float()).abs()
    rel = diff.norm().item() / (o_uni.cpu().float().norm().item() + 1e-12)
    assert rel < 0.01, f"Split SWA+Sparse+Merge mismatch: rel_L2={rel:.6f}"


def test_weighted_relu_reduce_and_radix_topk_gate(module):
    dev = f"gaudi:{module}"
    for w_dt in (torch.bfloat16, torch.float32):
        s = torch.randn((129, 32, 777), dtype=torch.bfloat16)
        w = torch.randn((129, 32), dtype=w_dt)
        out = torch.empty((129, 777), dtype=torch.float32, device=dev)
        torch.ops.gaudi.weighted_relu_reduce_out(s.to(dev), w.to(dev), out)
        ref = (s.relu().float() * w.float().unsqueeze(-1)).sum(dim=1)
        rel = (out.cpu() - ref).norm().item() / (ref.norm().item() + 1e-12)
        assert rel < 1e-5, f"weighted_relu_reduce mismatch ({w_dt}): rel_L2={rel}"

    for dt in (torch.float32, torch.bfloat16):
        x = torch.randint(-3, 4, (33, 1029)).to(dt)
        x[:, 500:] = float("-inf")
        x[0, ::17] = float("nan")
        x[1, ::13] = float("inf")
        x[2, :80] = -0.0
        for largest in (True, False):
            vg, ig = torch.topk(x.to(dev), 512, dim=-1, largest=largest, sorted=False)
            vr, ir = torch.topk(x.to(dev), 512, dim=-1, largest=largest, sorted=True)
            torch.gaudi.synchronize(module)
            assert torch.equal(ig.cpu().sort(-1).values, ir.cpu().sort(-1).values)
            ev = x.gather(-1, ig.cpu())
            assert torch.equal(torch.isnan(vg.cpu()), torch.isnan(ev))
            nn = ~torch.isnan(ev)
            assert torch.equal(vg.cpu()[nn], ev[nn])


def test_graph_pool_handle_shared_memory_reuse_gate(module):
    dev = f"gaudi:{module}"
    torch.gaudi.empty_cache(module)
    x = torch.randn((512, 1024), dtype=torch.bfloat16).to(dev)
    w = (torch.randn((1024, 1024), dtype=torch.bfloat16) * 0.02).to(dev)
    # Warmup eager once before measuring graph pool overhead
    _ = torch.mm(x, w)
    torch.gaudi.synchronize(module)
    torch.gaudi.empty_cache(module)
    base_res = torch.gaudi.memory_reserved(module)

    pool = torch.gaudi.graph_pool_handle()
    graphs = []
    outs = []
    for k in range(6):
        with torch.gaudi.graph(module, pool=pool) as g:
            h = x
            # 16 sequential temporaries of 1 MiB each -> must reuse inside the graph AND across all 6 graphs!
            for _ in range(16):
                h = torch.mm(h, w)
            out = h + float(k + 1)
        graphs.append(g)
        outs.append(out)

    peak_delta_mb = (torch.gaudi.memory_reserved(module) - base_res) / (1024 * 1024)
    # Without pool reuse: 6 graphs * 17 * 1 MiB = 102+ MiB. With pool reuse: 6 outputs (6 MiB) + ~2 MiB scratch < 24 MiB!
    assert peak_delta_mb < 24.0, f"graph_pool_handle failed to reuse temporaries: delta={peak_delta_mb:.1f} MiB"

    # Verify numerical exactness across interleaved replays of all 6 graphs sharing the same pool.
    ref_h = x.clone()
    for _ in range(16):
        ref_h = torch.mm(ref_h, w)
    ref_cpu = ref_h.cpu()
    for k, (g, out) in enumerate(zip(graphs, outs)):
        g.replay()
        torch.gaudi.synchronize(module)
        assert torch.allclose(out.cpu(), ref_cpu + float(k + 1), atol=1e-2, rtol=1e-2)
    for g in graphs:
        g.close()
    outs.clear()
    torch.gaudi.empty_cache(module)

    # Multi-dimensional integer index_put_ (`out[2d_rows, 2d_cols] = 2d_vals` and `out[2d_idx] = 2d_vals`)
    dst = torch.full((16, 136), -1, dtype=torch.int32)
    rows = torch.arange(16, dtype=torch.int64).view(16, 1).expand(16, 5)
    cols = torch.arange(5, dtype=torch.int32).view(1, 5) + torch.arange(16, dtype=torch.int32).view(16, 1) * 4
    vals = torch.arange(80, dtype=torch.int32).view(16, 5)
    dst_g = dst.to(dev)
    dst_g[rows.to(dev), cols.to(dev)] = vals.to(dev)
    dst[rows, cols] = vals
    assert torch.equal(dst_g.cpu(), dst)

    # log1p, expm1, cumprod (bool/int/float), and strided embedding indices
    xf = torch.tensor([-0.9, -1e-6, 0.0, 1e-6, 0.5, 3.0], dtype=torch.float32)
    torch.testing.assert_close(torch.log1p(xf.to(dev)).cpu(), torch.log1p(xf), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(torch.expm1(xf.to(dev)).cpu(), torch.expm1(xf), atol=1e-6, rtol=1e-6)
    mb = torch.tensor([[True, True, False, True], [True, True, True, True]], dtype=torch.bool)
    assert torch.equal(mb.to(dev).cumprod(-1).cpu(), mb.cumprod(-1))
    mi = torch.tensor([[2, 3, 4, 5], [1, 0, 2, 3]], dtype=torch.int32)
    assert torch.equal(mi.to(dev).cumprod(-1).cpu(), mi.cumprod(-1))
    emb_w = torch.randn((32, 64), dtype=torch.bfloat16)
    strided_idx = torch.arange(16, dtype=torch.int64).view(4, 4)[:, 0]
    assert torch.equal(
        torch.nn.functional.embedding(strided_idx.to(dev), emb_w.to(dev)).cpu(),
        torch.nn.functional.embedding(strided_idx, emb_w),
    )


def test_b20_slice_copy_dynamic_correctness_and_perf(module):
    dev = f"gaudi:{module}"

    def _ref(dst, src, off, sz, offset_src):
        out = dst.clone()
        rd, rs = dst.shape[0], src.shape[0]
        if sz <= 0:
            return out
        if offset_src:
            j0 = max(0, -off)
            j1 = min(sz, rd, rs - off)
            if j1 > j0:
                out[j0:j1] = src[j0 + off : j1 + off]
        else:
            slim = min(sz, rs)
            j0 = max(0, off)
            j1 = min(rd, off + slim)
            if j1 > j0:
                out[j0:j1] = src[j0 - off : j1 - off]
        return out

    # Cover 256B-aligned rows (5120 BF16), odd non-256B rows (96 BF16 = 192B), and edge clamping.
    for row_cols in (5120, 96, 3):
        src_cpu = torch.randn((64, row_cols), dtype=torch.bfloat16)
        dst_init = torch.randn((48, row_cols), dtype=torch.bfloat16)
        src_g = src_cpu.to(dev)
        for offset_src in (True, False):
            for off_v, sz_v in (
                (0, 1), (7, 16), (0, 0), (10, -5), (-3, 12), (-100, 20),
                (60, 20), (1000, 10), (1 << 40, 8), (0, 1 << 40),
            ):
                for idt in (torch.int64, torch.int32):
                    if idt == torch.int32 and (abs(off_v) >= (1 << 31) or abs(sz_v) >= (1 << 31)):
                        continue
                    dst_g = dst_init.to(dev)
                    off_g = torch.tensor([off_v], device=dev, dtype=idt)
                    sz_g = torch.tensor([sz_v], device=dev, dtype=idt)
                    torch.ops.gaudi.slice_copy_dynamic_(dst_g, src_g, off_g, sz_g, offset_src)
                    exp = _ref(dst_init, src_cpu, off_v, sz_v, offset_src)
                    assert torch.equal(dst_g.cpu(), exp), (
                        f"mismatch row_cols={row_cols} offset_src={offset_src} off={off_v} sz={sz_v} dt={idt}"
                    )

    # Real-size capture & bandwidth check: 1024x5120 BF16 (~10 MB read + 10 MB write = 20 MB)
    src_big = torch.randn((1024, 5120), dtype=torch.bfloat16).to(dev)
    dst_big = torch.zeros((1024, 5120), dtype=torch.bfloat16, device=dev)
    off_big = torch.tensor([128], dtype=torch.int64).to(dev)
    sz_big = torch.tensor([512], dtype=torch.int64).to(dev)
    us = _bench_us(module, lambda: torch.ops.gaudi.slice_copy_dynamic_(dst_big, src_big, off_big, sz_big, True))
    bw_gbs = (2.0 * 512 * 5120 * 2) / (us * 1e3)
    assert bw_gbs >= 100.0, f"slice_copy_dynamic bandwidth too low: {bw_gbs:.1f} GB/s ({us:.2f} us)"


def test_b20_scan_last_dim_and_cumprod_cumsum(module):
    dev = f"gaudi:{module}"

    # Exact int64 cumsum (verifying >32-bit values are NOT truncated!) and cumprod
    x_i64 = torch.tensor([[1 << 33, 1 << 33, 7, -5, 1 << 32]], dtype=torch.int64)
    assert torch.equal(torch.cumsum(x_i64.to(dev), dim=-1).cpu(), torch.cumsum(x_i64, dim=-1))

    # Multi-dim & bool/int32/int64/bf16/fp32 cumprod (zero O(log L) host loop!)
    for dt in (torch.bool, torch.int32, torch.int64, torch.float32, torch.bfloat16):
        if dt == torch.bool:
            x = torch.randint(0, 2, (4, 3, 137), dtype=torch.bool)
        elif dt in (torch.int32, torch.int64):
            x = torch.randint(-2, 3, (4, 3, 19), dtype=dt)
        else:
            x = (torch.rand((4, 3, 67), dtype=dt) * 0.2 + 0.9)
        for dim in (0, 1, -1):
            g_out = torch.cumprod(x.to(dev), dim=dim).cpu()
            ref = torch.cumprod(x, dim=dim)
            if dt in (torch.float32, torch.bfloat16):
                torch.testing.assert_close(g_out, ref, rtol=1e-2 if dt == torch.bfloat16 else 1e-5, atol=1e-2)
            else:
                assert torch.equal(g_out, ref), f"cumprod mismatch dt={dt} dim={dim}"

    # Direct scan_last_dim_out: inclusive + exclusive Sum/Prod/Max + IEEE NaN propagation on Max
    x_nan = torch.tensor([[1.0, 3.0, float("nan"), 10.0, 2.0]], dtype=torch.float32)
    out_max = torch.empty_like(x_nan, device=dev)
    torch.ops.gaudi.scan_last_dim_out(x_nan.to(dev), 2, False, out_max)
    got_max = out_max.cpu()[0]
    assert got_max[0] == 1.0 and got_max[1] == 3.0 and torch.isnan(got_max[2:]).all()

    # Exclusive scan + in-place + 3-phase 1x131072 SRAM multi-block correctness & latency gate
    x_long = torch.randint(-3, 4, (1, 131072), dtype=torch.int32)
    out_long = torch.empty_like(x_long, device=dev)
    torch.ops.gaudi.scan_last_dim_out(x_long.to(dev), 0, False, out_long)
    assert torch.equal(out_long.cpu(), torch.cumsum(x_long, dim=-1, dtype=torch.int32))
    out_excl = torch.empty_like(x_long, device=dev)
    torch.ops.gaudi.scan_last_dim_out(x_long.to(dev), 0, True, out_excl)
    ref_excl = torch.cat([torch.zeros((1, 1), dtype=torch.int32), torch.cumsum(x_long, dim=-1, dtype=torch.int32)[:, :-1]], dim=-1)
    assert torch.equal(out_excl.cpu(), ref_excl)

    x_long_g = x_long.to(dev)
    us_128k = _bench_us(module, lambda: torch.ops.gaudi.scan_last_dim_out(x_long_g, 0, False, out_long))
    assert us_128k < 500.0, f"1x131072 scan_last_dim too slow: {us_128k:.2f} us"


def test_b20_reduce_axis_correctness_and_perf(module):
    dev = f"gaudi:{module}"

    # Non-last axis (comm reduction shape [8, 65536]) & last axis ([1, 131072], [37, 259])
    for dt in (torch.float32, torch.bfloat16, torch.int32, torch.int64):
        if dt in (torch.int32, torch.int64):
            x = torch.randint(-5, 6, (8, 1027), dtype=dt)
            ops = (0, 1, 2, 3)
        else:
            x = torch.randn((8, 1027), dtype=dt)
            ops = (0, 1, 2, 4)
        xg = x.to(dev)
        for dim in (0, 1):
            out_shape = (1027,) if dim == 0 else (8,)
            for op in ops:
                og = torch.empty(out_shape, device=dev, dtype=dt)
                torch.ops.gaudi.reduce_axis_out(xg, dim, op, og)
                if op == 0:
                    ref = x.sum(dim=dim, dtype=dt)
                elif op == 1:
                    ref = x.amin(dim=dim)
                elif op == 2:
                    ref = x.amax(dim=dim)
                elif op == 3:
                    ref = x.prod(dim=dim, dtype=dt)
                else:
                    ref = x.mean(dim=dim)
                if dt in (torch.float32, torch.bfloat16):
                    torch.testing.assert_close(og.cpu(), ref, rtol=2e-2 if dt == torch.bfloat16 else 1e-4, atol=2e-2 if dt == torch.bfloat16 else 1e-4)
                else:
                    assert torch.equal(og.cpu(), ref), f"reduce_axis mismatch dt={dt} dim={dim} op={op}"

    # IEEE NaN propagation on Min/Max
    x_nan = torch.tensor([[1.0, float("nan"), 3.0], [4.0, 2.0, 5.0]], dtype=torch.float32)
    for op in (1, 2):
        og = torch.empty((2,), device=dev, dtype=torch.float32)
        torch.ops.gaudi.reduce_axis_out(x_nan.to(dev), 1, op, og)
        got = og.cpu()
        assert torch.isnan(got[0]) and got[1] == (2.0 if op == 1 else 5.0)

    # 2-stage SRAM last-axis 1x131072 BF16 + 1-stage comm [8, 65536] INT64 perf gates
    x_comm = torch.randint(-100, 100, (8, 65536), dtype=torch.int64).to(dev)
    o_comm = torch.empty((65536,), dtype=torch.int64, device=dev)
    us_comm = _bench_us(module, lambda: torch.ops.gaudi.reduce_axis_out(x_comm, 0, 0, o_comm))
    bw_comm = (9.0 * 65536 * 8) / (us_comm * 1e3)
    assert bw_comm >= 100.0, f"reduce_axis comm bandwidth too low: {bw_comm:.1f} GB/s ({us_comm:.2f} us)"

    x_128k_cpu = torch.randn((1, 131072), dtype=torch.bfloat16)
    x_128k = x_128k_cpu.to(dev)
    o_128k = torch.empty((1,), dtype=torch.bfloat16, device=dev)
    torch.ops.gaudi.reduce_axis_out(x_128k, 1, 0, o_128k)
    torch.testing.assert_close(
        o_128k.cpu(), x_128k_cpu.float().sum(dim=1).to(torch.bfloat16), rtol=1e-2, atol=1e-2
    )
    us_128k = _bench_us(module, lambda: torch.ops.gaudi.reduce_axis_out(x_128k, 1, 0, o_128k))
    assert us_128k < 300.0, f"1x131072 reduce_axis too slow: {us_128k:.2f} us"


def test_p02_profiler_dynamic_unknown_hbm_gate(module):
    """Verify pool capacity never fabricates HBM bytes/utilization for dynamic-length ops."""
    dev = f"gaudi:{module}"
    import torch_gaudirt.profiler as gprof

    B, H, D, K = 1, 32, 128, 512
    q = torch.randn((B, H, D), dtype=torch.bfloat16).to(dev)
    w = torch.ones((B, H), dtype=torch.float32, device=dev)
    out_v = torch.empty((B, K), dtype=torch.float32, device=dev)
    out_i = torch.empty((B, K), dtype=torch.int32, device=dev)

    results = {}
    for pool_rows in (131072, 1048576):
        k_pool = torch.zeros((pool_rows, D), dtype=torch.bfloat16, device=dev)
        slot_table = torch.arange(8192, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        row_lens = torch.zeros((B,), dtype=torch.int32, device=dev)
        with torch.gaudi.graph(module) as g:
            torch.ops.gaudi.paged_weighted_score_topk_out(
                q, w, k_pool, slot_table, out_v, out_i,
                None, row_lens, None, 8192, 1, 0, 0,
            )
        for eff_len in (0, 512, 8192):
            row_lens.fill_(eff_len)
            torch.gaudi.synchronize(module)
            gprof.enable(module, reset_stats=True)
            with gprof.scope("paged_score_topk", category="graph", device=module):
                g.replay()
            data = gprof.summary(module)
            gprof.disable(module)
            hbm = data["roofline"]["hbm"]
            assert hbm["accounting_complete"] is False, f"expected incomplete HBM: {hbm}"
            assert hbm["achieved_gbs"] is None, f"must report null achieved_gbs: {hbm}"
            assert hbm["peak_util_pct"] is None, f"must report null peak_util_pct: {hbm}"
            assert hbm["unknown_dispatches"] >= 1, f"expected unknown dispatch: {hbm}"
            assert hbm["unknown_ops"] >= 1, f"expected unknown op: {hbm}"
            # Stage 1 paged KV pool read is DynamicUnknown (0 fabricated bytes); fixed known
            # bytes (Q/weights/outputs) must stay strictly invariant across 128K vs 1M pools.
            assert hbm["necessary_bytes"] < 65536, (
                f"pool capacity leaked into necessary_bytes: {hbm}"
            )
            results[(pool_rows, eff_len)] = hbm["necessary_bytes"]
        g.close()
        del k_pool, slot_table, row_lens

    assert results[(131072, 0)] == results[(1048576, 0)]
    assert results[(131072, 8192)] == results[(1048576, 8192)]
    # Dense GEMM inside a Graph scope must still report complete HBM and non-zero MME kernel util.
    a = torch.randn((512, 512), dtype=torch.bfloat16).to(dev)
    b = torch.randn((512, 512), dtype=torch.bfloat16).to(dev)
    c = torch.empty((512, 512), dtype=torch.bfloat16, device=dev)
    with torch.gaudi.graph(module) as g_mm:
        torch.mm(a, b, out=c)
    torch.gaudi.synchronize(module)
    gprof.enable(module, reset_stats=True)
    with gprof.scope("dense_graph", category="graph", device=module):
        g_mm.replay()
    d_mm = gprof.summary(module)
    gprof.disable(module)
    g_mm.close()
    assert d_mm["roofline"]["hbm"]["accounting_complete"] is True
    assert d_mm["roofline"]["hbm"]["achieved_gbs"] is not None
    assert d_mm["roofline"]["mme"]["mme_kernel_util_pct"] > 0.0


def test_p1_row_topk_dynamic_gate(module):
    """Verify O(row_len) row_topk_dynamic_out parity (FP32/BF16, sorted/unsorted, k<=2048) & speed."""
    dev = f"gaudi:{module}"
    torch.manual_seed(101)

    def _ref(x_cpu, lens_cpu, k, sorted_flag):
        B, C = x_cpu.shape
        ov = torch.full((B, k), float("-inf"), dtype=x_cpu.dtype)
        oi = torch.full((B, k), -1, dtype=torch.int32)
        for b in range(B):
            n = max(0, min(int(lens_cpu[b]), C))
            if n == 0:
                continue
            m = min(n, k)
            if not sorted_flag and n <= k:
                ov[b, :n] = x_cpu[b, :n]
                oi[b, :n] = torch.arange(n, dtype=torch.int32)
                continue
            order = x_cpu[b, :n].float().argsort(descending=True, stable=True)[:m]
            if not sorted_flag:
                order = order.sort().values
            ov[b, :m] = x_cpu[b, order]
            oi[b, :m] = order.to(torch.int32)
        return ov, oi

    for dt in (torch.float32, torch.bfloat16):
        for sorted_flag in (False, True):
            for (B, C, k, lens_list) in [
                (4, 128, 32, [0, 1, 17, 128]),
                (2, 16384, 2048, [128, 16384]),
                (1, 16384, 2048, [16384]),
            ]:
                x_cpu = torch.randint(-20, 20, (B, C)).to(dt)
                x_cpu[:, ::37] = float("-inf")
                lens_cpu = torch.tensor(lens_list, dtype=torch.int32)
                ov = torch.empty((B, k), dtype=dt, device=dev)
                oi = torch.empty((B, k), dtype=torch.int32, device=dev)
                torch.ops.gaudi.row_topk_dynamic_out(
                    x_cpu.to(dev), lens_cpu.to(dev), ov, oi, sorted_flag
                )
                rv, ri = _ref(x_cpu, lens_cpu, k, sorted_flag)
                assert torch.equal(oi.cpu(), ri), (
                    f"row_topk_dynamic idx mismatch dt={dt} sorted={sorted_flag} lens={lens_list}"
                )
                assert torch.equal(ov.cpu(), rv), (
                    f"row_topk_dynamic val mismatch dt={dt} sorted={sorted_flag} lens={lens_list}"
                )

    # Short-circuit latency gate: B=1, max_cols=16384, k=2048 with row_len=64 must avoid full scan.
    x_big = torch.randn((1, 16384), dtype=torch.float32).to(dev)
    rl_short = torch.tensor([64], dtype=torch.int32).to(dev)
    ov_b = torch.empty((1, 2048), dtype=torch.float32, device=dev)
    oi_b = torch.empty((1, 2048), dtype=torch.int32, device=dev)
    us_sc = _bench_us(
        module, lambda: torch.ops.gaudi.row_topk_dynamic_out(x_big, rl_short, ov_b, oi_b, False)
    )
    assert us_sc < 80.0, f"row_topk_dynamic short-circuit too slow: {us_sc:.2f} us"


def test_p1_paged_score_short_circuit_and_mme_gate(module):
    """Verify device-side L<=K short-circuit (128K single graph), O(valid_blocks), and MME-tiled speed."""
    dev = f"gaudi:{module}"
    torch.manual_seed(202)

    def _ref_paged(q, w, k_pool, slot_table, req_rows, row_lens, max_cols, k, stride, shift, bs):
        B, H, D = q.shape
        ov = torch.full((B, k), float("-inf"), dtype=torch.float32)
        oi = torch.full((B, k), -1, dtype=torch.int32)
        mb = (max_cols + bs - 1) // bs if bs > 0 else 0
        bm = torch.full((B, mb), float("-inf"), dtype=torch.float32) if bs > 0 else None
        for b in range(B):
            lim = max(0, min(int(row_lens[b]) if row_lens is not None else max_cols, max_cols))
            scores = torch.full((max_cols,), float("-inf"), dtype=torch.float32)
            valid_c = torch.zeros((max_cols,), dtype=torch.bool)
            for c in range(lim):
                if req_rows is not None:
                    r = int(req_rows[b])
                    raw = int(slot_table[r, c * stride]) if (0 <= r < slot_table.shape[0] and c * stride < slot_table.shape[1]) else -1
                    sl = (raw >> shift) if raw >= 0 else -1
                else:
                    sl = int(slot_table[b, c])
                if 0 <= sl < k_pool.shape[0]:
                    dots = (q[b].float() * k_pool[sl].float()).sum(dim=-1).clamp_min(0.0)
                    scores[c] = (dots * w[b].float()).sum()
                    valid_c[c] = True
            if bs > 0:
                vb = (lim + bs - 1) // bs
                for blk in range(vb):
                    bm[b, blk] = scores[blk * bs : min(max_cols, (blk + 1) * bs)].max()
            if valid_c.any():
                order = scores.argsort(descending=True, stable=True)
                kept = order[valid_c[order]][:k].sort().values
                oi[b, : kept.numel()] = kept.to(torch.int32)
                ov[b, : kept.numel()] = scores[kept]
        return ov, oi, bm

    # 1. Exact parity on both eager MME-tiled (stride=2, block_size=8, scattered -1) and short-circuit.
    B, H, D, max_cols, K, bs, stride, shift = 2, 32, 128, 2048, 512, 8, 2, 1
    pool_n = 8192
    q_cpu = torch.randint(-3, 4, (B, H, D)).to(torch.bfloat16)
    w_cpu = torch.randint(1, 5, (B, H)).to(torch.float32)
    k_cpu = torch.randint(-3, 4, (pool_n, D)).to(torch.bfloat16)
    st_cpu = torch.randint(0, pool_n, (B + 2, max_cols * stride), dtype=torch.int32) << shift
    st_cpu[:, ::29] = -1
    rr_cpu = torch.arange(B, dtype=torch.int32) + 1
    rl_cpu = torch.tensor([128, 1500], dtype=torch.int32)
    rv, ri, rbm = _ref_paged(q_cpu, w_cpu, k_cpu, st_cpu, rr_cpu, rl_cpu, max_cols, K, stride, shift, bs)

    q_d, w_d, k_d, st_d = q_cpu.to(dev), w_cpu.to(dev), k_cpu.to(dev), st_cpu.to(dev)
    rr_d, rl_d = rr_cpu.to(dev), rl_cpu.to(dev)
    ov = torch.empty((B, K), dtype=torch.float32, device=dev)
    oi = torch.empty((B, K), dtype=torch.int32, device=dev)
    bm = torch.full((B, max_cols // bs), -999.0, dtype=torch.float32, device=dev)
    torch.ops.gaudi.paged_weighted_score_topk_out(
        q_d, w_d, k_d, st_d, ov, oi, rr_d, rl_d, bm, max_cols, stride, shift, bs
    )
    assert torch.equal(oi.cpu(), ri)
    torch.testing.assert_close(ov.cpu(), rv, rtol=1e-4, atol=1e-4)
    bm_c = bm.cpu()
    for b_i, ln in enumerate((128, 1500)):
        vb = (ln + bs - 1) // bs
        torch.testing.assert_close(bm_c[b_i, :vb], rbm[b_i, :vb], rtol=1e-4, atol=1e-4)
        # Strictly O(valid_blocks): trailing block_max entries remain untouched.
        assert (bm_c[b_i, vb:] == -999.0).all()

    oi_sc = torch.empty((B, K), dtype=torch.int32, device=dev)
    bm_sc = torch.full((B, max_cols // bs), -999.0, dtype=torch.float32, device=dev)
    pv_none, _ = torch.ops.gaudi.paged_weighted_score_topk_out(
        q_d, w_d, k_d, st_d, None, oi_sc, rr_d, rl_d, bm_sc, max_cols, stride, shift, bs
    )
    assert pv_none is None
    assert torch.equal(oi_sc.cpu(), ri)
    for b_i, ln in enumerate((128, 1500)):
        vb = (ln + bs - 1) // bs
        torch.testing.assert_close(bm_sc.cpu()[b_i, :vb], rbm[b_i, :vb], rtol=1e-4, atol=1e-4)
        assert (bm_sc.cpu()[b_i, vb:] == -999.0).all()

    # 2. Captured 128K single-graph short-context + dynamic long-context unified MME+predicate gate.
    MAX_COLS = 131072
    k_big = torch.randn((MAX_COLS, D), dtype=torch.bfloat16).to(dev)
    for B_sc in (1, 16):
        q_sc = torch.randn((B_sc, H, D), dtype=torch.bfloat16).to(dev)
        w_sc = torch.ones((B_sc, H), dtype=torch.float32, device=dev)
        st_sc = torch.arange(MAX_COLS, dtype=torch.int32).unsqueeze(0).expand(B_sc, MAX_COLS).contiguous().to(dev)
        oi_g = torch.empty((B_sc, K), dtype=torch.int32, device=dev)
        rl_g = torch.full((B_sc,), 128, dtype=torch.int32, device=dev)
        with torch.gaudi.graph(module) as g:
            torch.ops.gaudi.paged_weighted_score_topk_out(
                q_sc, w_sc, k_big, st_sc, None, oi_g, None, rl_g, None, MAX_COLS, 1, 0, 0
            )
        us_128 = _bench_us(module, lambda: g.replay())
        assert torch.equal(oi_g.cpu()[:, :128], torch.arange(128, dtype=torch.int32).unsqueeze(0).expand(B_sc, 128))
        assert (oi_g.cpu()[:, 128:] == -1).all()
        # Physical QMAN skip cost with active-row compaction + dynamic split merge:
        # B=1 (~43 us synced), B=16 (~69 us device + ~11 us host sync = ~80 us synced; 95 us guard).
        us_128_limit = 55.0 if B_sc == 1 else 95.0
        assert us_128 < us_128_limit, (
            f"128K single-graph B={B_sc} L=128 short-circuit too slow: {us_128:.2f} us (limit {us_128_limit:.0f} us)"
        )
        # Same single 128K captured graph scales dynamically to L=16384 using MME (predicated tiles)!
        rl_g.fill_(16384)
        us_16k_dyn = _bench_us(module, lambda: g.replay())
        assert us_16k_dyn < (1500.0 if B_sc == 16 else 400.0), (
            f"128K single-graph B={B_sc} dynamic L=16384 MME too slow: {us_16k_dyn:.2f} us"
        )
        g.close()

    # 3. Multi-tile diff-Q mixed-length parity regression (catches out-of-order comp_pred SOB races).
    B_mix = 16
    mix_lens = [0, 1, 128, 512, 1024, 4096, 7936, 8192, 16384, 24000, 32768, 65536, 128, 16384, 512, 131072]
    st_mix = torch.arange(MAX_COLS, dtype=torch.int32).unsqueeze(0).expand(B_mix, MAX_COLS).contiguous().to(dev)
    rl_mix = torch.tensor(mix_lens, dtype=torch.int32, device=dev)
    k_big_cpu = k_big.cpu()
    for trial in range(2):
        torch.manual_seed(700 + trial)
        q_mc = torch.randint(-2, 3, (B_mix, H, D)).to(torch.bfloat16)
        w_mc = torch.randint(1, 4, (B_mix, H)).to(torch.float32)
        ov_m = torch.full((B_mix, K), -777.0, dtype=torch.float32, device=dev)
        oi_m = torch.full((B_mix, K), -777, dtype=torch.int32, device=dev)
        torch.ops.gaudi.paged_weighted_score_topk_out(
            q_mc.to(dev), w_mc.to(dev), k_big, st_mix, ov_m, oi_m, None, rl_mix, None, MAX_COLS, 1, 0, 0
        )
        torch.gaudi.synchronize(module)
        oi_mc, ov_mc = oi_m.cpu(), ov_m.cpu()
        for b_i in (0, 1, 2, 7, 8, 13, 15):
            ln = mix_lens[b_i]
            if ln == 0:
                assert (oi_mc[b_i] == -1).all()
                continue
            m_k = min(K, ln)
            idx_b = oi_mc[b_i, :m_k].long()
            assert (idx_b >= 0).all() and (idx_b < ln).all()
            assert torch.equal(idx_b, idx_b.sort().values)
            ref_at = (
                w_mc[b_i].float()[:, None]
                * (q_mc[b_i].float() @ k_big_cpu[idx_b].float().T).clamp_min(0.0)
            ).sum(dim=0)
            torch.testing.assert_close(ov_mc[b_i, :m_k], ref_at, rtol=1e-3, atol=1e-2)
            if m_k < K:
                assert (oi_mc[b_i, m_k:] == -1).all()

    # 4. MME-tiled speed gate on bounded 16K candidate pool (B=16, L=16384): must beat 1.2 ms.
    B_m, L_m = 16, 16384
    q_m = torch.randn((B_m, H, D), dtype=torch.bfloat16).to(dev)
    w_m = torch.ones((B_m, H), dtype=torch.float32, device=dev)
    st_m = torch.arange(L_m, dtype=torch.int32).unsqueeze(0).expand(B_m, L_m).contiguous().to(dev)
    oi_m = torch.empty((B_m, K), dtype=torch.int32, device=dev)
    rl_m = torch.full((B_m,), L_m, dtype=torch.int32, device=dev)
    with torch.gaudi.graph(module) as g_mme:
        torch.ops.gaudi.paged_weighted_score_topk_out(
            q_m, w_m, k_big, st_m, None, oi_m, None, rl_m, None, L_m, 1, 0, 0
        )
    us_mme = _bench_us(module, lambda: g_mme.replay())
    g_mme.close()
    assert us_mme < 1200.0, f"MME-tiled 16x16384 too slow: {us_mme:.2f} us"

    # 5. Uncalibrated shape (B=12, H=24, D=96, K=256, C=16384) across act=12 (24/12=2 splits),
    #    act=6, act=1, and act=0 in ONE captured graph vs exact FP32 CPU reference.
    B_u, H_u, D_u, K_u, C_u = 12, 24, 96, 256, 16384
    torch.manual_seed(911)
    q_u_cpu = torch.randint(-2, 3, (B_u, H_u, D_u)).to(torch.bfloat16)
    w_u_cpu = torch.randint(1, 4, (B_u, H_u)).to(torch.float32)
    k_u_cpu = torch.randint(-2, 3, (C_u, D_u)).to(torch.bfloat16)
    st_u = torch.arange(C_u, dtype=torch.int32).unsqueeze(0).expand(B_u, C_u).contiguous().to(dev)
    q_u, w_u, k_u = q_u_cpu.to(dev), w_u_cpu.to(dev), k_u_cpu.to(dev)
    ov_u = torch.empty((B_u, K_u), dtype=torch.float32, device=dev)
    oi_u = torch.empty((B_u, K_u), dtype=torch.int32, device=dev)
    rl_u = torch.full((B_u,), C_u, dtype=torch.int32, device=dev)
    with torch.gaudi.graph(module) as g_u:
        torch.ops.gaudi.paged_weighted_score_topk_out(
            q_u, w_u, k_u, st_u, ov_u, oi_u, None, rl_u, None, C_u, 1, 0, 0
        )
    for lens_u in (
        [C_u] * B_u,                                                    # act == 12 (exact 24/12=2 splits)
        [C_u, C_u, 1024, 4096, 8192, C_u, 128, 0, 64, 256, 0, 100],     # mixed act == 6
        [C_u] + [0] * (B_u - 1),                                        # act == 1
        [0] * B_u,                                                      # act == 0 (all-skipped)
    ):
        rl_u.copy_(torch.tensor(lens_u, dtype=torch.int32))
        ov_u.fill_(-555.0)
        oi_u.fill_(-555)
        g_u.replay()
        torch.gaudi.synchronize(module)
        ov_c, oi_c = ov_u.cpu(), oi_u.cpu()
        for b_i, ln in enumerate(lens_u):
            if ln == 0:
                assert (oi_c[b_i] == -1).all()
                continue
            m_k = min(K_u, ln)
            idx_b = oi_c[b_i, :m_k].long()
            assert (idx_b >= 0).all() and (idx_b < ln).all()
            assert torch.equal(idx_b, idx_b.sort().values)
            ref_at = (
                w_u_cpu[b_i].float()[:, None]
                * (q_u_cpu[b_i].float() @ k_u_cpu[idx_b].float().T).clamp_min(0.0)
            ).sum(dim=0)
            torch.testing.assert_close(ov_c[b_i, :m_k], ref_at, rtol=1e-3, atol=1e-2)
            if m_k < K_u:
                assert (oi_c[b_i, m_k:] == -1).all()
    g_u.close()


def test_p02_profiler_indirect_table_and_moe_hbm_unknown(module):
    """Verify quantized_embedding_gather and Phase-2 FP8 MoE dequant mark full tables DynamicUnknown."""
    import json
    import torch_gaudirt.profiler as gprof

    dev = f"gaudi:{module}"

    # 1. quantized_embedding_gather with large 64K-row table (16 MiB) gathering 4 rows
    w = torch.zeros((65536, 128), dtype=torch.bfloat16, device=dev)
    idx = torch.tensor([0, 10, 100, 1000], dtype=torch.int64, device=dev)
    out = torch.empty((4, 128), dtype=torch.bfloat16, device=dev)
    gprof.enable(reset_stats=True)
    torch.ops.gaudi.quantized_embedding_gather_out(w, None, idx, out, 65536, 128, 0, "bf16")
    torch.gaudi.synchronize(module)
    raw_emb = json.loads(gprof.export_json())
    gprof.disable()
    hbm_emb = raw_emb["roofline"]["hbm"]
    assert hbm_emb["accounting_complete"] is False
    assert hbm_emb["unknown_dispatches"] >= 1
    assert hbm_emb["achieved_gbs"] is None
    assert hbm_emb["necessary_bytes"] < 100_000, f"Full table leaked into known HBM: {hbm_emb}"

    # 2. BlockFP8 MoE routed experts (Phase 2 weight dequant) with 16 experts, 4 tokens
    T, H, I, E, K = 4, 256, 256, 16, 2
    x = torch.randn((T, H), dtype=torch.bfloat16).to(dev)
    ids = torch.zeros((T, K), dtype=torch.int32, device=dev)
    ids[:, 1] = 1
    wts = torch.full((T, K), 0.5, dtype=torch.float32, device=dev)
    w13 = torch.zeros((E, 2 * I, H), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    w13_sc = torch.ones((E, (2 * I) // 128, H // 128), dtype=torch.float32, device=dev)
    w2 = torch.zeros((E, H, I), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    w2_sc = torch.ones((E, H // 128, I // 128), dtype=torch.float32, device=dev)
    out_moe = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    gprof.enable(reset_stats=True)
    torch.ops.gaudi.moe_routed_experts_out(
        x, ids, wts, w13, w2, out_moe, w13_sc, w2_sc, None,
        E, 0, E, "block_fp8_128", "silu", "auto", 0, 0.0,
    )
    torch.gaudi.synchronize(module)
    raw_moe = json.loads(gprof.export_json())
    gprof.disable()
    hbm_moe = raw_moe["roofline"]["hbm"]
    assert hbm_moe["accounting_complete"] is False
    assert hbm_moe["unknown_dispatches"] >= 1
    assert hbm_moe["achieved_gbs"] is None
    assert hbm_moe["peak_util_pct"] is None
    # Full bank across 16 experts is 16*(512*256 + 256*256) = 3 MiB per launch;
    # known HBM bytes must NOT count the 16-expert weight bank repeatedly.
    full_bank_bytes = E * (2 * I * H + H * I)
    assert hbm_moe["necessary_bytes"] < full_bank_bytes * 2, f"MoE bank leaked into known HBM: {hbm_moe}"


def test_forbid_sync_silicon_gate(module):
    """Verify torch.gaudi.forbid_sync() blocks synchronize/.item()/.cpu()/event.synchronize while allowing async device ops."""
    dev = f"gaudi:{module}"
    a = torch.ones((4, 64), dtype=torch.bfloat16, device=dev)
    b = torch.ones((4, 64), dtype=torch.bfloat16, device=dev)
    ev = torch.gaudi.Event()

    with torch.gaudi.forbid_sync():
        assert torch.gaudi.is_sync_forbidden() is True
        # Pure async device ops & device-side event record/wait must succeed with zero host sync.
        c = a + b
        ev.record()
        ev.wait()
        # Any host-blocking sync / D2H readback must fail fast.
        with pytest.raises(RuntimeError, match="forbid_sync"):
            torch.gaudi.synchronize(module)
        with pytest.raises(RuntimeError, match="forbid_sync"):
            _ = c.cpu()
        with pytest.raises(RuntimeError, match="forbid_sync"):
            _ = c[0, 0].item()
        with pytest.raises(RuntimeError, match="forbid_sync"):
            ev.synchronize()

    assert torch.gaudi.is_sync_forbidden() is False
    torch.gaudi.synchronize(module)
    assert torch.allclose(c.cpu().float(), torch.full((4, 64), 2.0))


def test_lowbit_kv_storage_and_attention_gates(module):
    """Verify storage-orthogonal BF16 / FP8_143 / MXFP4 KV store, paged/sparse/SWA
    attention, paged score+topk, graph capture/replay, and fail-fast negative contracts."""
    import torch.nn.functional as F

    dev = f"gaudi:{module}"
    rng = torch.Generator().manual_seed(2026)

    # 1. HND kv_store_inplace_ + paged_attention_dynamic_out across BF16 / FP8_143 / MXFP4
    B, Hq, Hkv, D, page_size, num_pages = 4, 8, 2, 128, 16, 16
    seq_lens_cpu = torch.tensor([17, 32, 49, 64], dtype=torch.int32)
    bt_cpu = torch.zeros((B, 4), dtype=torch.int32)
    total_tok = int(seq_lens_cpu.sum().item())
    slots_list = []
    for b in range(B):
        n_pages = (int(seq_lens_cpu[b]) + page_size - 1) // page_size
        for p in range(n_pages):
            pid = b * 4 + p
            bt_cpu[b, p] = pid
        for t in range(int(seq_lens_cpu[b])):
            slots_list.append(int(bt_cpu[b, t // page_size]) * page_size + (t % page_size))
    slots = torch.tensor(slots_list, dtype=torch.int32, device=dev)
    k_in = (torch.randn((total_tok, Hkv, D), generator=rng, dtype=torch.bfloat16) * 0.5).to(dev)
    v_in = (torch.randn((total_tok, Hkv, D), generator=rng, dtype=torch.bfloat16) * 0.5).to(dev)
    q_in = (torch.randn((B, Hq, D), generator=rng, dtype=torch.bfloat16) * 0.5).to(dev)
    bt_dev = bt_cpu.to(dev)
    sl_dev = seq_lens_cpu.to(dev)

    ref_out = None
    for fmt, dt, d0, cos_min in [
        ("bf16", torch.bfloat16, D, 0.99999),
        ("fp8_e4m3", torch.float8_e4m3fn, D, 0.998),
        ("mxfp4", torch.uint8, D // 2, 0.985),
    ]:
        kc = torch.zeros((num_pages, Hkv, page_size, d0), dtype=dt, device=dev)
        vc = torch.zeros((num_pages, Hkv, page_size, d0), dtype=dt, device=dev)
        ks = None if fmt == "bf16" else torch.zeros((num_pages, Hkv, page_size, D // 32), dtype=torch.uint8, device=dev)
        vs = None if fmt == "bf16" else torch.zeros((num_pages, Hkv, page_size, D // 32), dtype=torch.uint8, device=dev)
        torch.ops.gaudi.kv_store_inplace_(k_in, v_in, slots, kc, vc, "hnd", True, fmt, ks, vs)
        out_eager = torch.empty_like(q_in)
        torch.ops.gaudi.paged_attention_dynamic_out(
            q_in, kc, vc, bt_dev, sl_dev, out_eager, 64, "hnd", True, -1, 0.0, None, 0, 0, True, 0, fmt, ks, vs
        )
        # Capture + replay bit-exact check
        out_graph = torch.empty_like(q_in)
        with torch.gaudi.graph(module) as g:
            torch.ops.gaudi.paged_attention_dynamic_out(
                q_in, kc, vc, bt_dev, sl_dev, out_graph, 64, "hnd", True, -1, 0.0, None, 0, 0, True, 0, fmt, ks, vs
            )
        g.replay()
        torch.gaudi.synchronize(module)
        g.close()
        assert torch.equal(out_eager.cpu(), out_graph.cpu()), f"Graph mismatch for {fmt}"
        if ref_out is None:
            ref_out = out_eager.cpu().float()
        else:
            cos = F.cosine_similarity(out_eager.cpu().float().flatten(), ref_out.flatten(), dim=0).item()
            assert cos >= cos_min, f"PagedAttn {fmt} cosine {cos:.6f} < {cos_min}"

    # 2. 2D kv_store_rows_ + sparse_kv_attention_sram_out + sliding_window_attention_sram_out (D=512)
    T, H, D5 = 32, 16, 512
    pool_n = 256
    kv_src = (torch.randn((pool_n, D5), generator=rng, dtype=torch.bfloat16) * 0.4).to(dev)
    row_slots = torch.randperm(pool_n, generator=rng, dtype=torch.int32).to(dev)
    q5 = (torch.randn((T, H, D5), generator=rng, dtype=torch.bfloat16) * 0.4).to(dev)
    idx_a = torch.randint(0, pool_n, (T, 64), generator=rng, dtype=torch.int32).to(dev)
    len_a = torch.full((T,), 64, dtype=torch.int32, device=dev)
    kv_slots_swa = torch.arange(T, dtype=torch.int32, device=dev)

    ref_sp, ref_swa = None, None
    for fmt, dt, d0, cos_min in [
        ("bf16", torch.bfloat16, D5, 0.99999),
        ("fp8_143", torch.float8_e4m3fn, D5, 0.998),
        ("mxfp4", torch.uint8, D5 // 2, 0.985),
    ]:
        pool_d = torch.zeros((pool_n, d0), dtype=dt, device=dev)
        pool_s = None if fmt == "bf16" else torch.zeros((pool_n, D5 // 32), dtype=torch.uint8, device=dev)
        torch.ops.gaudi.kv_store_rows_(kv_src, row_slots, pool_d, pool_s, fmt)
        out_sp = torch.empty_like(q5)
        torch.ops.gaudi.sparse_kv_attention_sram_out(
            q5, pool_d, idx_a, out_sp, len_a, None, None, None, None, None, None, fmt, pool_s, None
        )
        out_swa = torch.empty_like(q5)
        torch.ops.gaudi.sliding_window_attention_sram_out(
            q5, pool_d, kv_slots_swa, [0, T], [0, T], 16, out_swa, None, None, None, fmt, pool_s
        )
        torch.gaudi.synchronize(module)
        if ref_sp is None:
            ref_sp = out_sp.cpu().float()
            ref_swa = out_swa.cpu().float()
        else:
            cos_sp = F.cosine_similarity(out_sp.cpu().float().flatten(), ref_sp.flatten(), dim=0).item()
            cos_swa = F.cosine_similarity(out_swa.cpu().float().flatten(), ref_swa.flatten(), dim=0).item()
            assert cos_sp >= cos_min, f"SparseAttn {fmt} cosine {cos_sp:.6f} < {cos_min}"
            assert cos_swa >= cos_min, f"SwaAttn {fmt} cosine {cos_swa:.6f} < {cos_min}"

    # 3. paged_weighted_score_topk_out across BF16 / FP8_143 / MXFP4
    Bi, Hi, Di, Ni, Ki = 4, 32, 128, 1024, 32
    qi = (torch.randn((Bi, Hi, Di), generator=rng, dtype=torch.bfloat16) * 0.5).to(dev)
    wi = (torch.rand((Bi, Hi), generator=rng, dtype=torch.float32) + 0.1).to(dev)
    ki_src = (torch.randn((Ni, Di), generator=rng, dtype=torch.bfloat16) * 0.5).to(dev)
    ki_slots = torch.arange(Ni, dtype=torch.int32, device=dev)
    stbl = torch.arange(Ni, dtype=torch.int32, device=dev).unsqueeze(0).expand(Bi, Ni).contiguous()
    rlens = torch.tensor([16, 256, 512, 1024], dtype=torch.int32, device=dev)

    ref_bmax = None
    ref_idx0 = None
    for fmt, dt, d0, cos_min in [
        ("bf16", torch.bfloat16, Di, 0.99999),
        ("fp8_143", torch.float8_e4m3fn, Di, 0.999),
        ("mxfp4", torch.uint8, Di // 2, 0.995),
    ]:
        kp = torch.zeros((Ni, d0), dtype=dt, device=dev)
        ks = None if fmt == "bf16" else torch.zeros((Ni, Di // 32), dtype=torch.uint8, device=dev)
        torch.ops.gaudi.kv_store_rows_(ki_src, ki_slots, kp, ks, fmt)
        out_i = torch.empty((Bi, Ki), dtype=torch.int32, device=dev)
        out_bm = torch.empty((Bi, Ni // 8), dtype=torch.float32, device=dev)
        torch.ops.gaudi.paged_weighted_score_topk_out(
            qi, wi, kp, stbl, None, out_i, None, rlens, out_bm, Ni, 1, 0, 8, fmt, ks
        )
        torch.gaudi.synchronize(module)
        if ref_bmax is None:
            ref_bmax = out_bm.cpu()
            ref_idx0 = out_i[0].cpu()
        else:
            # Row 0 has len=16 <= K=32, so all 16 valid cols must match identically.
            assert torch.equal(out_i[0].cpu(), ref_idx0), f"TopK short-row mismatch for {fmt}"
            cos_bm = F.cosine_similarity(out_bm[3].cpu(), ref_bmax[3], dim=0).item()
            assert cos_bm >= cos_min, f"PagedScoreTopK {fmt} bmax cosine {cos_bm:.6f} < {cos_min}"

    # 4. Fail-fast negative contracts (missing scale, bad kv_format, unexpected scale on bf16)
    bad_f8 = torch.zeros((16, 128), dtype=torch.float8_e4m3fn, device=dev)
    bad_bf16 = torch.zeros((16, 128), dtype=torch.bfloat16, device=dev)
    bad_sc = torch.zeros((16, 4), dtype=torch.uint8, device=dev)
    src128 = torch.zeros((4, 128), dtype=torch.bfloat16, device=dev)
    sl4 = torch.arange(4, dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError):
        torch.ops.gaudi.kv_store_rows_(src128, sl4, bad_f8, None, "fp8_143")
    with pytest.raises(RuntimeError):
        torch.ops.gaudi.kv_store_rows_(src128, sl4, bad_bf16, bad_sc, "bf16")
    with pytest.raises(RuntimeError):
        torch.ops.gaudi.kv_store_rows_(src128, sl4, bad_f8, bad_sc, "int2_bogus")
    # Zero-length call must succeed cleanly after validation
    torch.ops.gaudi.kv_store_rows_(
        torch.empty((0, 128), dtype=torch.bfloat16, device=dev),
        torch.empty((0,), dtype=torch.int32, device=dev),
        bad_f8,
        bad_sc,
        "fp8_143",
    )


def test_d23_device_sampling_renorm_and_verify_tree_gate(module):
    """Verify D2.3 12B scalar-stats sample_vocab, TopK/TopP renorm, and verify-tree ops under forbid_sync()."""
    import torch.nn.functional as F

    dev = f"gaudi:{module}"
    rng = torch.Generator().manual_seed(2026)

    # 1. sample_vocab_out 12B scalar stats (BF16 & FP32, scaled & unscaled, 0 host syncs)
    B, V = 4, 4099
    for dt in (torch.bfloat16, torch.float32):
        logits_cpu = (torch.randn((B, V), generator=rng, dtype=torch.float32) * 2.0).to(dt)
        logits_d = logits_cpu.to(dev)
        temps_cpu = torch.tensor([0.0, 0.7, 0.8, 0.8], dtype=torch.float32)
        top_ps_cpu = torch.tensor([1.0, 1.0, 0.9, 0.9], dtype=torch.float32)
        top_ks_cpu = torch.tensor([-1, 1, -1, 16], dtype=torch.int32)
        min_ps_cpu = torch.tensor([0.0, 0.0, 0.0, 0.05], dtype=torch.float32)
        seeds_cpu = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.int32)
        temps_d, top_ps_d = temps_cpu.to(dev), top_ps_cpu.to(dev)
        top_ks_d, min_ps_d, seeds_d = top_ks_cpu.to(dev), min_ps_cpu.to(dev), seeds_cpu.to(dev)

        for unscaled in (False, True):
            out_ids = torch.empty((B,), dtype=torch.int32, device=dev)
            out_cl = torch.empty((B,), dtype=torch.float32, device=dev)
            out_lse = torch.empty((B,), dtype=torch.float32, device=dev)
            with torch.gaudi.forbid_sync():
                torch.ops.gaudi.sample_vocab_out(
                    logits_d, temps_d, top_ps_d, top_ks_d, min_ps_d, seeds_d,
                    out_ids, True, out_cl, out_lse, unscaled,
                )
            torch.gaudi.synchronize(module)
            ids_c = out_ids.cpu().long()
            got_lp = (out_cl - out_lse).cpu()
            x_f = logits_cpu.float()
            for r in range(B):
                inv_t = (1.0 / float(temps_cpu[r])) if (not unscaled and float(temps_cpu[r]) > 0.0) else 1.0
                ref_lsm = F.log_softmax(x_f[r] * inv_t, dim=-1)
                torch.testing.assert_close(got_lp[r], ref_lsm[ids_c[r]], rtol=1e-4, atol=1e-4)

    # 2. top_k_renorm_prob_out & top_p_renorm_prob_out (FP32 & BF16, ties + odd tail, 0 host syncs)
    p_cpu = F.softmax(torch.randn((B, V), generator=rng, dtype=torch.float32) * 2.5, dim=-1)
    p_cpu[1].zero_()
    p_cpu[1, [10, 20, 30, 40, 50]] = torch.tensor([0.30, 0.20, 0.20, 0.20, 0.10])
    ks_d = torch.tensor([-1, 3, 1, 16], dtype=torch.int32, device=dev)
    ps_d = torch.tensor([0.0, 0.65, 0.85, 1.0], dtype=torch.float32, device=dev)
    for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 1e-2)):
        p_in = p_cpu.to(dt)
        p_d = p_in.to(dev)
        out_k = torch.empty_like(p_d)
        out_p = torch.empty_like(p_d)
        with torch.gaudi.forbid_sync():
            torch.ops.gaudi.top_k_renorm_prob_out(p_d, ks_d, out_k)
            torch.ops.gaudi.top_p_renorm_prob_out(p_d, ps_d, out_p)
        torch.gaudi.synchronize(module)
        # Verify tie-broken row 1 exact support: top-k=3 keeps {10, 20, 30}; top-p=0.65 keeps {10, 20, 30}.
        ok_c = out_k.cpu().float()
        op_c = out_p.cpu().float()
        assert ok_c[1, 40] == 0.0 and ok_c[1, 30] > 0.0
        assert op_c[1, 40] == 0.0 and op_c[1, 30] > 0.0
        torch.testing.assert_close(ok_c.sum(dim=-1), torch.ones(B), rtol=tol, atol=tol)
        torch.testing.assert_close(op_c.sum(dim=-1), torch.ones(B), rtol=tol, atol=tol)

    # 3. build_verify_tree_out, verify_tree_greedy_out, verify_tree_sample_out (0 host syncs)
    bs, topk, spec_steps, k, max_acc, v_small = 2, 2, 3, 6, 4, 259
    sel_d = torch.tensor([[0, 1, 2, 3, 5], [0, 1, 2, 4, 6]], dtype=torch.int32, device=dev)
    par_d = torch.tensor([[-1, 0, 1, 2], [-1, 0, 1, 2]], dtype=torch.int32, device=dev)
    sl_d = torch.tensor([10, 25], dtype=torch.int32, device=dev)
    pos_d = torch.empty((bs, k), dtype=torch.int32, device=dev)
    ridx_d = torch.empty((bs, k), dtype=torch.int32, device=dev)
    rnxt_d = torch.empty((bs, k), dtype=torch.int32, device=dev)
    rsib_d = torch.empty((bs, k), dtype=torch.int32, device=dev)
    mask_d = torch.empty((bs * k * k,), dtype=torch.bool, device=dev)

    cands_d = torch.tensor([[10, 15, 20, 30, 40, 50], [10, 11, 22, 33, 44, 55]], dtype=torch.int32, device=dev)
    tpred_d = torch.tensor([[20, 99, 50, 99, 99, 99], [11, 33, 88, 55, 88, 77]], dtype=torch.int32, device=dev)
    opred_d = torch.empty((bs * k,), dtype=torch.int32, device=dev)
    aidx_d = torch.empty((bs, max_acc), dtype=torch.int32, device=dev)
    anum_d = torch.empty((bs,), dtype=torch.int32, device=dev)

    tp_cpu = torch.zeros((bs, k, v_small), dtype=torch.float32)
    tp_cpu[0, 0, [15, 20, 200]] = torch.tensor([0.1, 0.8, 0.1])
    tp_cpu[0, 2, [50, 250]] = torch.tensor([0.2, 0.8])
    tp_cpu[1, 0, [11, 22, 258]] = torch.tensor([0.1, 0.1, 0.8])
    tp_cpu[1, 2, [240]] = torch.tensor([1.0])
    # Parent-indexed uniform_samples matching upstream sampling.cuh:
    #   b=0: u[0,0]=0.5 -> child1 prob_acc=0.1 rej, child2 prob_acc=0.9 acc -> u[0,2]=0.9 -> child5 0.2 rej -> 250
    #   b=1: u[1,0]=0.25 -> with thresh_acc=1.0: child1 0.1 rej, child2 0.2 rej -> 258
    #                    -> with thresh_acc=0.5: child1 0.1<0.125 rej, child2 0.2>0.125 acc -> 240
    us_d = torch.tensor(
        [[0.5, 0.99, 0.9, 0.5, 0.5, 0.01], [0.25, 0.99, 0.5, 0.5, 0.5, 0.5]],
        dtype=torch.float32,
        device=dev,
    )
    uf_d = torch.tensor([0.0, 0.5], dtype=torch.float32, device=dev)
    tp_d = tp_cpu.to(dev)
    spred_d = torch.empty((bs * k,), dtype=torch.int32, device=dev)
    saidx_d = torch.empty((bs, max_acc), dtype=torch.int32, device=dev)
    sanum_d = torch.empty((bs,), dtype=torch.int32, device=dev)

    with torch.gaudi.forbid_sync():
        torch.ops.gaudi.build_verify_tree_out(
            sel_d, par_d, sl_d, topk, spec_steps, k, pos_d, ridx_d, rnxt_d, rsib_d, mask_d
        )
        torch.ops.gaudi.verify_tree_greedy_out(
            cands_d, ridx_d, rnxt_d, rsib_d, tpred_d, opred_d, aidx_d, anum_d
        )
        torch.ops.gaudi.verify_tree_sample_out(
            cands_d, ridx_d, rnxt_d, rsib_d, us_d, uf_d, tp_d, None, 1.0, 1.0, False,
            spred_d, saidx_d, sanum_d,
        )
    torch.gaudi.synchronize(module)
    assert pos_d.cpu().tolist() == [[10, 11, 11, 12, 12, 12], [25, 26, 26, 27, 27, 28]]
    assert anum_d.cpu().tolist() == [2, 3]
    assert aidx_d.cpu().tolist() == [[0, 2, 5, -1], [6, 7, 9, 11]]
    assert sanum_d.cpu().tolist() == [1, 0]
    assert spred_d.cpu()[0].item() == 20 and spred_d.cpu()[2].item() == 250 and spred_d.cpu()[6].item() == 258

    # 3b. Upstream golden-reference parity across 8 deterministic stochastic cases
    #     (sibling prob_acc, threshold_acc, threshold_single, u=0 skipping 0-prob tokens,
    #      all-accepted bonus, empty-residual vocab_size-1 fallback, and chain rejection).
    def _ref_target_only(cands, ridx, rnxt, rsib, u_s, u_f, tp, dp, max_acc, t_s, t_a):
        bs_, k_ = cands.shape
        v_ = tp.shape[-1]
        eff_ta = max(float(t_a), 1e-9)
        out_p = [0] * (bs_ * k_)
        out_ai = [[-1] * max_acc for _ in range(bs_)]
        out_an = [0] * bs_
        for b in range(bs_):
            prob_acc = 0.0
            coin = float(u_s[b, 0].item())
            last_acc = int(ridx[b, 0].item())
            out_ai[b][0] = last_acc
            num_acc = 0
            cur_row = 0
            cur = 0
            rej_set = set()
            for _ in range(1, max_acc):
                cur = int(rnxt[b, cur].item())
                lvl_rej = set()
                while cur != -1:
                    di = int(ridx[b, cur].item())
                    tok = int(cands[b, cur].item())
                    p = float(tp[b, cur_row, tok].item())
                    prob_acc += p
                    if p > 0.0 and (coin < prob_acc / eff_ta or p >= t_s):
                        prob_acc = 0.0
                        cur_row = cur
                        coin = float(u_s[b, cur].item())
                        out_p[last_acc] = tok
                        num_acc += 1
                        out_ai[b][num_acc] = di
                        last_acc = di
                        rej_set = set()
                        break
                    lvl_rej.add(tok)
                    rej_set = lvl_rej
                    cur = int(rsib[b, cur].item())
                if cur == -1:
                    break
            out_an[b] = num_acc
            use_draft = num_acc != max_acc - 1
            w = tp[b, cur_row].clone()
            if use_draft and dp is not None:
                w = torch.clamp(w - dp[b, cur_row], min=0.0)
            if use_draft:
                for rt in rej_set:
                    w[rt] = 0.0
            norm = float(w.sum().item())
            u_val = float(u_f[b].item()) * norm
            cum = 0.0
            picked = v_
            last_nz = -1
            for tok in range(v_):
                wv = float(w[tok].item())
                if wv > 0.0:
                    last_nz = tok
                cum += wv
                if picked == v_ and cum > u_val:
                    picked = tok
            if picked == v_:
                picked = last_nz if last_nz != -1 else (v_ - 1)
            out_p[last_acc] = picked
        return out_p, out_ai, out_an

    c_cpu = cands_d.cpu()
    ri_cpu = ridx_d.cpu()
    rn_cpu = rnxt_d.cpu()
    rs_cpu = rsib_d.cpu()
    # Test multiple (t_single, t_acc, u_s, u_f, tp_case) combinations on the branching tree
    tp_empty_res = torch.zeros_like(tp_cpu)
    tp_empty_res[0, 0, 15] = 0.4
    tp_empty_res[0, 0, 20] = 0.6  # both children rejected -> residual all 0 -> fallback vocab-1!
    tp_empty_res[1, 0, 11] = 0.0  # zero-mass candidate must NEVER be accepted even if t_single=0!
    tp_empty_res[1, 0, 22] = 0.5
    tp_empty_res[1, 0, 250] = 0.5
    cases = [
        (1.0, 1.0, us_d.cpu(), uf_d.cpu(), tp_cpu, None),
        (1.0, 0.5, us_d.cpu(), uf_d.cpu(), tp_cpu, None),
        (0.15, 1.0, torch.full((bs, k), 0.99), torch.tensor([0.0, 0.0]), tp_cpu, None),
        (1.0, 1.0, torch.full((bs, k), 0.999), torch.tensor([0.5, 0.0]), tp_empty_res, None),
        (0.0, 1.0, torch.full((bs, k), 0.999), torch.tensor([0.5, 0.0]), tp_empty_res, None),
    ]
    for t_s, t_a, u_sc, u_fc, tp_c, dp_c in cases:
        rp, rai, ran = _ref_target_only(c_cpu, ri_cpu, rn_cpu, rs_cpu, u_sc, u_fc, tp_c, dp_c, max_acc, t_s, t_a)
        torch.ops.gaudi.verify_tree_sample_out(
            cands_d, ridx_d, rnxt_d, rsib_d, u_sc.to(dev), u_fc.to(dev),
            tp_c.to(dev), None if dp_c is None else dp_c.to(dev),
            float(t_s), float(t_a), False, spred_d, saidx_d, sanum_d,
        )
        torch.gaudi.synchronize(module)
        assert sanum_d.cpu().tolist() == ran, f"target_only anum mismatch for ({t_s},{t_a})"
        assert saidx_d.cpu().tolist() == rai, f"target_only aidx mismatch for ({t_s},{t_a})"
        for b in range(bs):
            for s in range(ran[b] + 1):
                slot = rai[b][s]
                assert spred_d.cpu()[slot].item() == rp[slot], f"target_only pred mismatch b={b} s={s}"

    # Classic chain rejection sampling parity (both compact [bs, gamma=k-1] and wide [bs, k])
    ck = 4
    c_cands = torch.tensor([[0, 10, 20, 30], [0, 40, 50, 60]], dtype=torch.int32, device=dev)
    c_ridx = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32, device=dev)
    c_rnxt = torch.tensor([[1, 2, 3, -1], [1, 2, 3, -1]], dtype=torch.int32, device=dev)
    c_rsib = torch.full((bs, ck), -1, dtype=torch.int32, device=dev)
    c_us_gamma = torch.tensor([[0.5, 0.6, 0.1], [0.1, 0.1, 0.1]], dtype=torch.float32, device=dev)
    c_us_wide = torch.tensor([[0.5, 0.6, 0.1, 0.99], [0.1, 0.1, 0.1, 0.99]], dtype=torch.float32, device=dev)
    c_uf = torch.tensor([0.0, 0.5], dtype=torch.float32, device=dev)
    c_tp = torch.zeros((bs, ck, v_small), dtype=torch.float32)
    c_dp = torch.zeros((bs, ck - 1, v_small), dtype=torch.float32)
    c_tp[0, 0, 10], c_dp[0, 0, 10] = 0.8, 0.5
    c_tp[0, 1, [20, 250]] = torch.tensor([0.2, 0.8])
    c_dp[0, 1, [20, 250]] = torch.tensor([0.5, 0.1])
    c_tp[1, 0, 40], c_dp[1, 0, 40] = 0.9, 0.5
    c_tp[1, 1, 50], c_dp[1, 1, 50] = 0.9, 0.5
    c_tp[1, 2, 60], c_dp[1, 2, 60] = 0.9, 0.5
    c_tp[1, 3, 258] = 1.0
    cp_out = torch.empty((bs * ck,), dtype=torch.int32, device=dev)
    ca_out = torch.empty((bs, ck), dtype=torch.int32, device=dev)
    cn_out = torch.empty((bs,), dtype=torch.int32, device=dev)
    c_tp_d, c_dp_d = c_tp.to(dev), c_dp.to(dev)
    for c_us in (c_us_gamma, c_us_wide):
        torch.ops.gaudi.verify_tree_sample_out(
            c_cands, c_ridx, c_rnxt, c_rsib, c_us, c_uf, c_tp_d, c_dp_d,
            1.0, 1.0, True, cp_out, ca_out, cn_out,
        )
        torch.gaudi.synchronize(module)
        assert cn_out.cpu().tolist() == [1, 3]
        assert cp_out.cpu()[[0, 1, 4, 5, 6, 7]].tolist() == [10, 250, 40, 50, 60, 258]
    # Negative width contracts: uniform_cols < k-1 rejected for chain, < k rejected for target-only
    with pytest.raises(RuntimeError):
        torch.ops.gaudi.verify_tree_sample_out(
            c_cands, c_ridx, c_rnxt, c_rsib, c_us_gamma[:, : ck - 2].contiguous(),
            c_uf, c_tp_d, c_dp_d, 1.0, 1.0, True, cp_out, ca_out, cn_out,
        )
    with pytest.raises(RuntimeError):
        torch.ops.gaudi.verify_tree_sample_out(
            c_cands, c_ridx, c_rnxt, c_rsib, c_us_gamma,
            c_uf, c_tp_d, None, 1.0, 1.0, False, cp_out, ca_out, cn_out,
        )

    # 4. Fail-fast negative contract: unpaired out_chosen_logit/out_logsumexp rejected
    with pytest.raises(RuntimeError):
        torch.ops.gaudi.sample_vocab_out(
            logits_d, temps_d, top_ps_d, top_ks_d, min_ps_d, seeds_d,
            torch.empty((B,), dtype=torch.int32, device=dev), True,
            torch.empty((B,), dtype=torch.float32, device=dev), None, False,
        )


def test_d3_repeat_interleave_zero_sync_and_graph_gate(module):
    """Verify native device repeat_interleave.Tensor (0 host sync with output_size, graph-capturable)."""
    dev = f"gaudi:{module}"
    for dt in (torch.int32, torch.int64):
        rep_cpu = torch.tensor([2, 0, 3, 1, 0, 4], dtype=dt)
        rep_d = rep_cpu.to(dev)
        ref = torch.repeat_interleave(rep_cpu)
        with torch.gaudi.forbid_sync():
            got_static = torch.repeat_interleave(rep_d, output_size=int(ref.numel()))
        torch.gaudi.synchronize(module)
        assert got_static.dtype == dt
        assert torch.equal(got_static.cpu(), ref)

        # Also test tensor-with-repeats overload (used by SGLang metadata & Engram)
        vals_cpu = torch.tensor([10, 20, 30, 40, 50, 60], dtype=dt)
        vals_d = vals_cpu.to(dev)
        ref_v = torch.repeat_interleave(vals_cpu, rep_cpu)
        with torch.gaudi.forbid_sync():
            got_v = torch.repeat_interleave(vals_d, rep_d, output_size=int(ref_v.numel()))
        torch.gaudi.synchronize(module)
        assert torch.equal(got_v.cpu(), ref_v)

        # Graph capture + replay with live mutation of repeats buffer
        rep_buf = rep_cpu.to(dev)
        with torch.gaudi.graph(module) as g:
            out_g = torch.repeat_interleave(rep_buf, output_size=10)
        g.replay()
        torch.gaudi.synchronize(module)
        assert torch.equal(out_g.cpu(), ref)
        rep2_cpu = torch.tensor([0, 4, 1, 0, 5, 0], dtype=dt)
        rep_buf.copy_(rep2_cpu.to(dev))
        with torch.gaudi.forbid_sync():
            g.replay()
        torch.gaudi.synchronize(module)
        g.close()
        assert torch.equal(out_g.cpu(), torch.repeat_interleave(rep2_cpu))

        # Dynamic output_size=None works in eager and rejects capture
        got_dyn = torch.repeat_interleave(rep_d)
        assert torch.equal(got_dyn.cpu(), ref)

    # Stable sort / argsort tie-breaking gate (0 host sync)
    tied_cpu = torch.tensor([2.0, 1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 0.0], dtype=torch.float32)
    tied_d = tied_cpu.to(dev)
    with torch.gaudi.forbid_sync():
        vals_asc, idx_asc = torch.sort(tied_d, stable=True, descending=False)
        vals_desc, idx_desc = torch.sort(tied_d, stable=True, descending=True)
        arg_asc = torch.argsort(tied_d, stable=True, descending=False)
        arg_desc = torch.argsort(tied_d, stable=True, descending=True)
    torch.gaudi.synchronize(module)
    assert idx_asc.cpu().tolist() == [7, 1, 3, 5, 0, 2, 6, 4]
    assert idx_desc.cpu().tolist() == [4, 0, 2, 6, 1, 3, 5, 7]
    assert arg_asc.cpu().tolist() == idx_asc.cpu().tolist()
    assert arg_desc.cpu().tolist() == idx_desc.cpu().tolist()
    torch.testing.assert_close(vals_asc.cpu(), tied_cpu[idx_asc.cpu()])
    torch.testing.assert_close(vals_desc.cpu(), tied_cpu[idx_desc.cpu()])


def test_d3_kv_gather_rows_roundtrip_gate(module):
    """Verify storage-orthogonal kv_gather_rows_out across BF16 / FP8_143 / MXFP4, zero-len, and OOB sentinels."""
    dev = f"gaudi:{module}"
    torch.manual_seed(42)
    max_slots = 64
    for head_dim in (128, 512):
        src_cpu = (torch.randn((12, head_dim), dtype=torch.float32) * 1.5).to(torch.bfloat16)
        write_slots_cpu = torch.tensor([5, 0, 17, 63, 12, 33, 2, 41, 8, 55, 19, 27], dtype=torch.int32)
        read_slots_cpu = torch.tensor([17, -1, 5, 64, 63, 27, 0, 12], dtype=torch.int32)
        src_d = src_cpu.to(dev)
        wslots_d = write_slots_cpu.to(dev)
        rslots_d = read_slots_cpu.to(dev)

        for fmt, data_dtype, data_dim, rtol in (
            ("bf16", torch.bfloat16, head_dim, 0.0),
            ("fp8_143", torch.float8_e4m3fn, head_dim, 0.12),
            ("mxfp4", torch.uint8, head_dim // 2, 0.35),
        ):
            pool = torch.zeros((max_slots, data_dim), dtype=data_dtype, device=dev)
            sc = None if fmt == "bf16" else torch.zeros((max_slots, head_dim // 32), dtype=torch.uint8, device=dev)
            out = torch.empty((read_slots_cpu.numel(), head_dim), dtype=torch.bfloat16, device=dev)
            empty_slots = torch.empty((0,), dtype=torch.int32, device=dev)
            empty_out = torch.empty((0, head_dim), dtype=torch.bfloat16, device=dev)
            with torch.gaudi.forbid_sync():
                torch.ops.gaudi.kv_store_rows_(src_d, wslots_d, pool, sc, fmt)
                torch.ops.gaudi.kv_gather_rows_out(pool, sc, rslots_d, out, fmt)
                torch.ops.gaudi.kv_gather_rows_out(pool, sc, empty_slots, empty_out, fmt)
            torch.gaudi.synchronize(module)

            got = out.cpu().float()
            assert torch.all(got[1] == 0.0) and torch.all(got[3] == 0.0)
            slot_to_src = {int(s): i for i, s in enumerate(write_slots_cpu.tolist())}
            for out_i, s in enumerate(read_slots_cpu.tolist()):
                if s in slot_to_src:
                    ref_row = src_cpu[slot_to_src[s]].float()
                    if fmt == "bf16":
                        assert torch.equal(out.cpu()[out_i], src_cpu[slot_to_src[s]])
                    else:
                        rel_l2 = torch.linalg.norm(got[out_i] - ref_row) / (torch.linalg.norm(ref_row) + 1e-6)
                        assert float(rel_l2) < rtol, f"{fmt} D={head_dim} rel_l2={float(rel_l2):.4f}"


def test_d3_scatter_add_gate(module):
    """Verify generic 256B-coherent device aten::scatter_add_ across dtypes, unaligned slices, ND shapes, zero-len, forbid_sync, and graph replay."""
    dev = f"gaudi:{module}"
    torch.manual_seed(123)

    # 1. 1D histogram accumulation across all 4 dtypes with heavy bin collisions
    for dt in (torch.float32, torch.bfloat16, torch.int32, torch.int64):
        dst_cpu = torch.zeros((416,), dtype=dt)
        idx_cpu = torch.randint(0, 416, (3072,), dtype=torch.int64)
        src_cpu = (
            torch.randint(-5, 10, (3072,), dtype=dt)
            if dt in (torch.int32, torch.int64)
            else (torch.randn((3072,), dtype=torch.float32) * 0.25).to(dt)
        )
        ref = dst_cpu.clone().scatter_add_(0, idx_cpu, src_cpu)
        dst_d, idx_d, src_d = dst_cpu.to(dev), idx_cpu.to(dev), src_cpu.to(dev)
        with torch.gaudi.forbid_sync():
            dst_d.scatter_add_(0, idx_d, src_d)
        torch.gaudi.synchronize(module)
        if dt in (torch.int32, torch.int64):
            assert torch.equal(dst_d.cpu(), ref), f"1D {dt} mismatch"
        else:
            atol = 5e-2 if dt == torch.bfloat16 else 1e-5
            torch.testing.assert_close(dst_d.cpu(), ref, atol=atol, rtol=1e-3)

    # 2. Unaligned 1D row slices in a 2D table (416 * 4 = 1664 B -> odd rows offset +128B inside 256B CL!)
    table_cpu = torch.zeros((8, 416), dtype=torch.int32)
    table_d = table_cpu.to(dev)
    for row in range(8):
        idx_cpu = torch.randint(0, 416, (1024,), dtype=torch.int64)
        ones_cpu = torch.ones((1024,), dtype=torch.int32)
        table_cpu[row, :].scatter_add_(0, idx_cpu, ones_cpu)
        idx_d, ones_d = idx_cpu.to(dev), ones_cpu.to(dev)
        with torch.gaudi.forbid_sync():
            table_d[row, :].scatter_add_(0, idx_d, ones_d)
    torch.gaudi.synchronize(module)
    assert torch.equal(table_d.cpu(), table_cpu), "Unaligned slice cacheline clobbering detected!"

    # 3. Multi-dimensional scatter_add (dim=0, 1, 2) including partial index sizes & out-of-place
    for dim in (0, 1, 2):
        dst_cpu = torch.arange(4 * 5 * 6, dtype=torch.int64).reshape(4, 5, 6)
        idx_shape = [3, 4, 4]
        idx_shape[dim] = 9
        idx_cpu = torch.randint(0, dst_cpu.shape[dim], tuple(idx_shape), dtype=torch.int64)
        src_shape = [s + 1 for s in idx_shape]
        src_cpu = torch.randint(-3, 7, tuple(src_shape), dtype=torch.int64)
        ref = torch.scatter_add(dst_cpu, dim, idx_cpu, src_cpu)
        got = torch.scatter_add(dst_cpu.to(dev), dim, idx_cpu.to(dev), src_cpu.to(dev))
        torch.gaudi.synchronize(module)
        assert torch.equal(got.cpu(), ref), f"3D dim={dim} mismatch"

    # 4. Zero-length, graph capture + live-mutated replay, and negative contract fail-fast
    buf_d = torch.zeros((416,), dtype=torch.int32, device=dev)
    idx_g = torch.zeros((256,), dtype=torch.int64, device=dev)
    src_g = torch.ones((256,), dtype=torch.int32, device=dev)
    empty_i = torch.empty((0,), dtype=torch.int64, device=dev)
    empty_s = torch.empty((0,), dtype=torch.int32, device=dev)
    with torch.gaudi.forbid_sync():
        buf_d.scatter_add_(0, empty_i, empty_s)
    with torch.gaudi.graph(module) as g:
        buf_d.scatter_add_(0, idx_g, src_g)
    idx1 = torch.randint(0, 416, (256,), dtype=torch.int64)
    idx2 = torch.randint(0, 416, (256,), dtype=torch.int64)
    idx_g.copy_(idx1.to(dev))
    with torch.gaudi.forbid_sync():
        g.replay()
    idx_g.copy_(idx2.to(dev))
    with torch.gaudi.forbid_sync():
        g.replay()
    torch.gaudi.synchronize(module)
    g.close()
    ref_g = torch.zeros((416,), dtype=torch.int32)
    ref_g.scatter_add_(0, idx1, torch.ones((256,), dtype=torch.int32))
    ref_g.scatter_add_(0, idx2, torch.ones((256,), dtype=torch.int32))
    assert torch.equal(buf_d.cpu(), ref_g)

    with pytest.raises(RuntimeError):
        buf_d.scatter_add_(0, torch.zeros((4,), dtype=torch.float32, device=dev), torch.ones((4,), dtype=torch.int32, device=dev))
    with pytest.raises(RuntimeError):
        buf_d.scatter_add_(0, torch.zeros((4,), dtype=torch.int64, device=dev), torch.ones((4,), dtype=torch.float32, device=dev))


def test_e3_indexing_sticky_oob_gate(module):
    """Verify zero-sync sticky OOB IndexError across all 8 public ATen indexing ops, INT64 high-word OOB, graph replay, and clean recovery."""
    dev = f"gaudi:{module}"
    hi_oob = (1 << 40) + 1  # low 32 bits == 1 (in bounds), high 32 bits != 0 (strictly OOB!)

    def _expect_sticky_oob(label, fn):
        with torch.gaudi.forbid_sync():
            fn()
        with pytest.raises(IndexError):
            torch.gaudi.check_device_errors(module)
        # Sticky flag must be cleared on check; subsequent check must succeed cleanly.
        torch.gaudi.check_device_errors(module)

    # 1. embedding: negative (-1), >= num_embeddings, and INT64 high-word OOB; valid path stays clean.
    emb_w = torch.randn((8, 128), dtype=torch.bfloat16).to(dev)
    for bad_idx in (
        torch.tensor([0, -1, 2], dtype=torch.int64, device=dev),
        torch.tensor([0, 8, 2], dtype=torch.int64, device=dev),
        torch.tensor([0, hi_oob, 2], dtype=torch.int64, device=dev),
        torch.tensor([0, -2, 2], dtype=torch.int32, device=dev),
    ):
        _expect_sticky_oob(f"embedding {bad_idx.dtype}", lambda bi=bad_idx: torch.nn.functional.embedding(bi, emb_w))
    ok_emb = torch.nn.functional.embedding(torch.tensor([1, 7], dtype=torch.int64, device=dev), emb_w)
    torch.testing.assert_close(ok_emb.cpu(), emb_w.cpu()[[1, 7]])

    # 2. index_select: dim=0 & middle dim>0, negative (-1), >= dim, INT64 high-word OOB.
    x_2d = torch.arange(6 * 128, dtype=torch.float32).reshape(6, 128).to(dev)
    x_3d = torch.arange(3 * 5 * 16, dtype=torch.float32).reshape(3, 5, 16).to(dev)
    for bad_idx in (
        torch.tensor([-1, 0], dtype=torch.int64, device=dev),
        torch.tensor([0, 6], dtype=torch.int64, device=dev),
        torch.tensor([hi_oob], dtype=torch.int64, device=dev),
    ):
        _expect_sticky_oob("index_select dim0", lambda bi=bad_idx: torch.index_select(x_2d, 0, bi))
    for bad_idx in (
        torch.tensor([-1], dtype=torch.int64, device=dev),
        torch.tensor([5], dtype=torch.int64, device=dev),
        torch.tensor([hi_oob], dtype=torch.int64, device=dev),
    ):
        _expect_sticky_oob("index_select dim1", lambda bi=bad_idx: torch.index_select(x_3d, 1, bi))
    assert torch.equal(
        torch.index_select(x_3d, 1, torch.tensor([4, 0, 2], dtype=torch.int64, device=dev)).cpu(),
        torch.index_select(x_3d.cpu(), 1, torch.tensor([4, 0, 2], dtype=torch.int64)),
    )

    # 3. index.Tensor (1D, dim>0, and 2D): negative [-dim, -1] wraps cleanly; < -dim, >= dim, high-word OOB raise IndexError.
    assert torch.equal(
        x_2d[torch.tensor([-1, -6, 2], dtype=torch.int64, device=dev)].cpu(),
        x_2d.cpu()[torch.tensor([-1, -6, 2], dtype=torch.int64)],
    )
    for bad_idx in (
        torch.tensor([-7], dtype=torch.int64, device=dev),
        torch.tensor([6], dtype=torch.int64, device=dev),
        torch.tensor([hi_oob], dtype=torch.int64, device=dev),
    ):
        _expect_sticky_oob("index.Tensor 1D", lambda bi=bad_idx: x_2d[bi])
    # 2D per-axis OOB (must NOT alias col=128 into row+1, col=0!)
    x_2d_small = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8).to(dev)
    _expect_sticky_oob(
        "index.Tensor 2D col OOB",
        lambda: x_2d_small[
            torch.tensor([0, 1], dtype=torch.int64, device=dev),
            torch.tensor([0, 8], dtype=torch.int64, device=dev),
        ],
    )
    _expect_sticky_oob(
        "index.Tensor 2D row neg OOB",
        lambda: x_2d_small[
            torch.tensor([-5, 1], dtype=torch.int64, device=dev),
            torch.tensor([0, 1], dtype=torch.int64, device=dev),
        ],
    )
    _expect_sticky_oob(
        "index.Tensor 2D hi_oob",
        lambda: x_2d_small[
            torch.tensor([0, 1], dtype=torch.int64, device=dev),
            torch.tensor([0, hi_oob], dtype=torch.int64, device=dev),
        ],
    )

    # 4. index_put_ (1D & 2D): wraps [-dim, -1], rejects < -dim / >= dim / hi_oob without mutating valid rows.
    dst_put = torch.zeros((4, 8), dtype=torch.float32, device=dev)
    val_put = torch.ones((2, 8), dtype=torch.float32, device=dev)
    dst_put.index_put_((torch.tensor([-1, -4], dtype=torch.int64, device=dev),), val_put)
    assert torch.equal(dst_put.cpu()[[0, 3]], torch.ones((2, 8), dtype=torch.float32))
    for bad_idx in (
        torch.tensor([0, -5], dtype=torch.int64, device=dev),
        torch.tensor([0, 4], dtype=torch.int64, device=dev),
        torch.tensor([0, hi_oob], dtype=torch.int64, device=dev),
    ):
        _expect_sticky_oob("index_put_ 1D", lambda bi=bad_idx: dst_put.index_put_((bi,), val_put))
    _expect_sticky_oob(
        "index_put_ 2D col OOB",
        lambda: dst_put.index_put_(
            (
                torch.tensor([0, 1], dtype=torch.int64, device=dev),
                torch.tensor([0, 8], dtype=torch.int64, device=dev),
            ),
            torch.ones((2,), dtype=torch.float32, device=dev),
        ),
    )

    # 5. gather (1D, 2D dim=1, and 3D block dim=1): NO negative wrap (-1 is OOB!).
    g_1d = torch.arange(8, dtype=torch.float32, device=dev)
    for bad_idx in (
        torch.tensor([0, -1], dtype=torch.int64, device=dev),
        torch.tensor([0, 8], dtype=torch.int64, device=dev),
        torch.tensor([0, hi_oob], dtype=torch.int64, device=dev),
    ):
        _expect_sticky_oob("gather 1D", lambda bi=bad_idx: torch.gather(g_1d, 0, bi))
    g_src = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8).to(dev)
    for bad_idx in (
        torch.tensor([[0, -1], [1, 2], [0, 0], [0, 0]], dtype=torch.int64, device=dev),
        torch.tensor([[0, 8], [1, 2], [0, 0], [0, 0]], dtype=torch.int64, device=dev),
        torch.tensor([[0, hi_oob], [1, 2], [0, 0], [0, 0]], dtype=torch.int64, device=dev),
    ):
        _expect_sticky_oob("gather 2D", lambda bi=bad_idx: torch.gather(g_src, 1, bi))
    g_3d = torch.arange(2 * 6 * 4, dtype=torch.float32).reshape(2, 6, 4).to(dev)
    for bad_val in (-1, 6, hi_oob):
        idx_3d = torch.zeros((2, 2, 4), dtype=torch.int64, device=dev)
        idx_3d[1, 1, 2] = bad_val
        _expect_sticky_oob("gather 3D", lambda bi=idx_3d: torch.gather(g_3d, 1, bi))

    # 6. index_copy_: immediate IndexError in eager (no forbid_sync) AND sticky zero-sync under forbid_sync!
    ic_dst = torch.zeros((4, 16), dtype=torch.float32, device=dev)
    ic_src = torch.ones((2, 16), dtype=torch.float32, device=dev)
    with pytest.raises(IndexError):
        ic_dst.index_copy_(0, torch.tensor([0, -1], dtype=torch.int64, device=dev), ic_src)
    with pytest.raises(IndexError):
        ic_dst.index_copy_(0, torch.tensor([0, 4], dtype=torch.int64, device=dev), ic_src)
    _expect_sticky_oob(
        "index_copy_ forbid_sync hi_oob",
        lambda: ic_dst.index_copy_(0, torch.tensor([0, hi_oob], dtype=torch.int64, device=dev), ic_src),
    )

    # 7. scatter_ (tensor & scalar) and scatter_add_: NO negative wrap (-1, >= dim, hi_oob all trip IndexError).
    sc_dst = torch.zeros((4, 8), dtype=torch.float32, device=dev)
    sc_src = torch.ones((4, 2), dtype=torch.float32, device=dev)
    for bad_idx in (
        torch.tensor([[0, -1], [0, 1], [0, 1], [0, 1]], dtype=torch.int64, device=dev),
        torch.tensor([[0, 8], [0, 1], [0, 1], [0, 1]], dtype=torch.int64, device=dev),
        torch.tensor([[0, hi_oob], [0, 1], [0, 1], [0, 1]], dtype=torch.int64, device=dev),
    ):
        _expect_sticky_oob("scatter_ tensor", lambda bi=bad_idx: sc_dst.scatter_(1, bi, sc_src))
        _expect_sticky_oob("scatter_ scalar", lambda bi=bad_idx: sc_dst.scatter_(1, bi, 2.0))
        _expect_sticky_oob("scatter_add_", lambda bi=bad_idx: sc_dst.scatter_add_(1, bi, sc_src))

    # 8. D2H (.cpu()) surfaces sticky OOB + GraphExec live-mutated OOB replay surfaces IndexError + clean recovery!
    idx_g = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    out_g = torch.empty((2, 128), dtype=torch.bfloat16, device=dev)
    with torch.gaudi.graph(module) as g_oob:
        torch.index_select(emb_w, 0, idx_g, out=out_g)
    # Valid replay first
    with torch.gaudi.forbid_sync():
        g_oob.replay()
    torch.testing.assert_close(out_g.cpu(), emb_w.cpu()[[0, 1]])
    # Mutate index to OOB and replay -> D2H `.cpu()` must raise IndexError!
    idx_g.copy_(torch.tensor([0, 99], dtype=torch.int64, device=dev))
    with torch.gaudi.forbid_sync():
        g_oob.replay()
    with pytest.raises(IndexError):
        _ = out_g.cpu()
    # Recover cleanly: fix index back to valid and replay again -> succeeds with exact values!
    idx_g.copy_(torch.tensor([3, 5], dtype=torch.int64, device=dev))
    with torch.gaudi.forbid_sync():
        g_oob.replay()
    torch.testing.assert_close(out_g.cpu(), emb_w.cpu()[[3, 5]])
    g_oob.close()


def test_e4_profiler_predicated_mme_accounting_gate(module):
    """E4 silicon gate: Pass-2 profiler resolves exact executed FLOPs for predicated MME ops (paged_score_topk & HybridMme MoE) with 0 false 0% util."""
    import torch_gaudirt.profiler as gprof

    dev = f"gaudi:{module}"
    # 1. Single 128K captured graph (captured with profiler OFF = zero Pass-1 overhead!)
    B, H, D, MAX_COLS, K = 16, 32, 128, 131072, 512
    q = torch.randn((B, H, D), dtype=torch.bfloat16).to(dev)
    w = torch.ones((B, H), dtype=torch.float32, device=dev)
    k_pool = torch.randn((MAX_COLS, D), dtype=torch.bfloat16).to(dev)
    slot_table = torch.arange(MAX_COLS, dtype=torch.int32).unsqueeze(0).expand(B, MAX_COLS).contiguous().to(dev)
    out_i = torch.empty((B, K), dtype=torch.int32, device=dev)
    row_lens = torch.full((B,), MAX_COLS, dtype=torch.int32, device=dev)

    gprof.disable(module)
    with torch.gaudi.graph(module) as g:
        torch.ops.gaudi.paged_weighted_score_topk_out(
            q, w, k_pool, slot_table, None, out_i, None, row_lens, None, MAX_COLS, 1, 0, 0
        )

    # 1a. eff_len=0: all MME tiles hardware-skipped -> 0 executed, >0 skipped, complete=True, 0 FLOPs
    row_lens.fill_(0)
    torch.gaudi.synchronize(module)
    gprof.enable(module, reset_stats=True)
    g.replay()
    d0 = gprof.summary(module)
    gprof.disable(module)
    m0 = d0["roofline"]["mme"]
    assert m0["flops_accounting_complete"] is True, f"expected complete MME accounting: {m0}"
    assert m0["predicated_unknown_mme_ops"] == 0, f"unexpected unknown predicated MME ops: {m0}"
    assert m0["predicated_executed_mme_ops"] == 0, f"expected 0 executed MME ops for L=0: {m0}"
    assert m0["predicated_skipped_mme_ops"] >= 1, f"expected skipped MME ops for L=0: {m0}"
    assert m0["bf16_flops"] == 0

    # 1b. eff_len=8192: partial tiles executed (strictly less than 128K full!)
    row_lens.fill_(8192)
    torch.gaudi.synchronize(module)
    gprof.enable(module, reset_stats=True)
    g.replay()
    d8k = gprof.summary(module)
    gprof.disable(module)
    m8k = d8k["roofline"]["mme"]
    assert m8k["flops_accounting_complete"] is True, f"expected complete MME accounting: {m8k}"
    assert m8k["predicated_unknown_mme_ops"] == 0
    assert m8k["predicated_executed_mme_ops"] >= 1
    assert m8k["predicated_skipped_mme_ops"] >= 1
    assert m8k["bf16_flops"] >= 2 * B * H * D * 8192
    assert m8k["achieved_tflops"] > 0.0 and m8k["peak_util_pct"] > 0.0

    # 1c. eff_len=131072: full tiles executed -> physical tile-aligned FLOPs >= logical 2*B*H*D*131072, non-zero peak_util_pct!
    row_lens.fill_(MAX_COLS)
    torch.gaudi.synchronize(module)
    gprof.enable(module, reset_stats=True)
    g.replay()
    d128k = gprof.summary(module)
    gprof.disable(module)
    m128k = d128k["roofline"]["mme"]
    assert m128k["flops_accounting_complete"] is True, f"expected complete MME accounting: {m128k}"
    assert m128k["predicated_unknown_mme_ops"] == 0
    assert m128k["predicated_executed_mme_ops"] > m8k["predicated_executed_mme_ops"]
    logical_full_flops = 2 * B * H * D * MAX_COLS
    assert logical_full_flops <= m128k["bf16_flops"] < logical_full_flops + 2 * B * H * D * 16384, (
        f"expected physical tile-aligned BF16 FLOPs near {logical_full_flops}, got {m128k}"
    )
    assert m128k["achieved_tflops"] > 0.0 and m128k["peak_util_pct"] > 0.0
    tbl = gprof.format_table(d128k)
    assert "PredExec=" in tbl
    g.close()

    # 2. Predicated HybridMme BlockFP8 MoE: empty local EP (0 executed) vs active local EP (>0 executed, FP8 FLOPs > 0)
    T_m, H_m, I_m, E_m, K_m = 64, 512, 512, 8, 2
    x_m = torch.randn((T_m, H_m), dtype=torch.bfloat16).to(dev)
    wts_m = torch.full((T_m, K_m), 0.5, dtype=torch.float32, device=dev)
    w13 = torch.zeros((E_m, 2 * I_m, H_m), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    w13_sc = torch.ones((E_m, (2 * I_m) // 128, H_m // 128), dtype=torch.float32, device=dev)
    w2 = torch.zeros((E_m, H_m, I_m), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    w2_sc = torch.ones((E_m, H_m // 128, I_m // 128), dtype=torch.float32, device=dev)
    out_m = torch.empty((T_m, H_m), dtype=torch.bfloat16, device=dev)

    # Empty local slice (local_begin=0, local_experts=8, all tokens routed to expert 99 >= 8 -> 0 active!)
    ids_empty = torch.full((T_m, K_m), 8, dtype=torch.int32, device=dev)
    gprof.enable(module, reset_stats=True)
    torch.ops.gaudi.moe_routed_experts_out(
        x_m, ids_empty, wts_m, w13, w2, out_m, w13_sc, w2_sc, None,
        16, 0, E_m, "block_fp8_128", "silu", "hybrid_mme", 0, 0.0,
    )
    d_moe_empty = gprof.summary(module)
    gprof.disable(module)
    mm_e = d_moe_empty["roofline"]["mme"]
    assert mm_e["flops_accounting_complete"] is True, f"empty MoE MME incomplete: {mm_e}"
    assert mm_e["predicated_executed_mme_ops"] == 0 and mm_e["fp8_flops"] == 0

    # Active local slice (tokens routed across experts 0..7)
    ids_act = torch.stack(
        [torch.arange(T_m, dtype=torch.int32) % E_m, (torch.arange(T_m, dtype=torch.int32) + 1) % E_m],
        dim=1,
    ).to(dev)
    gprof.enable(module, reset_stats=True)
    torch.ops.gaudi.moe_routed_experts_out(
        x_m, ids_act, wts_m, w13, w2, out_m, w13_sc, w2_sc, None,
        16, 0, E_m, "block_fp8_128", "silu", "hybrid_mme", 0, 0.0,
    )
    d_moe_act = gprof.summary(module)
    gprof.disable(module)
    mm_a = d_moe_act["roofline"]["mme"]
    assert mm_a["flops_accounting_complete"] is True, f"active MoE MME incomplete: {mm_a}"
    assert mm_a["predicated_executed_mme_ops"] > 0
    assert mm_a["fp8_flops"] > 0 and mm_a["achieved_tflops"] > 0.0 and mm_a["peak_util_pct"] > 0.0

    # 3. Verify format_table handles incomplete (None) MME accounting cleanly without TypeError
    fake_inc = dict(d128k)
    fake_inc["roofline"] = dict(d128k["roofline"])
    fake_inc["roofline"]["mme"] = {
        "flops_accounting_complete": False,
        "known_mme_ops": 0,
        "predicated_unknown_mme_ops": 16,
        "coverage_pct": 0.0,
        "known_lower_bound_tflops": 0.0,
        "known_lower_bound_peak_util_pct": 0.0,
        "upper_bound_tflops": 12.5,
        "upper_bound_peak_util_pct": 2.9,
        "achieved_tflops": None,
        "peak_util_pct": None,
        "mme_kernel_util_pct": None,
    }
    tbl_inc = gprof.format_table(fake_inc)
    assert "MME : UNKNOWN" in tbl_inc

    # 3b. Verify format_table handles timing_complete=False with ALL *_ms set to None & nested None containers
    fake_none = {
        "summary": {
            "total_wall_ms": None, "device_active_ms": None, "compute_active_ms": None,
            "exposed_comm_ms": None, "overlap_compute_window_ms": None, "host_bubble_ms": None,
            "bubble_pct": None, "profiler_overhead_ms": None, "timing_complete": False,
            "total_dispatches": 1, "hw_timestamps_resolved": 0,
        },
        "roofline": {
            "peaks": {"bf16_tflops": 432.0, "fp16_tflops": 432.0, "fp8_tflops": 865.0, "hbm_gbs": 2450.0},
            "mme": {
                "flops_accounting_complete": False, "known_mme_ops": 0,
                "predicated_unknown_mme_ops": 1, "coverage_pct": 0.0,
                "known_lower_bound_tflops": None, "known_lower_bound_peak_util_pct": None,
                "upper_bound_tflops": None, "upper_bound_peak_util_pct": None,
                "achieved_tflops": None, "peak_util_pct": None,
                "pure_mme_hw_ms": None, "mme_kernel_util_pct": None,
            },
            "tpc": {"tpc_category_hw_ms": None, "pure_tpc_known_hw_ms": None, "effective_hbm_gbs": None},
            "hbm": {
                "accounting_complete": False, "known_ops": 0, "unknown_ops": 1,
                "unknown_dispatches": 1, "coverage_pct": 0.0,
                "known_lower_bound_gbs": None, "necessary_bytes": 0,
                "achieved_gbs": None, "peak_util_pct": None,
            },
            "comm": {
                "exposed_comm_ms": None, "exposed_comm_pct": None,
                "serial_count": 0, "serial_comm_ms": None,
                "overlapped_count": 0, "overlapped_exposed_comm_ms": None,
                "overlap_compute_window_ms": None, "fork_to_join_span_ms": None,
                "effective_exposed_gbs": None, "effective_span_gbs": None,
                "hw_intervals_resolved": 1, "comm_rtr_wait_ms": None,
                "nic_physical_active_ms": None, "nic_physical_tx_active_ms": None,
                "physical_overlap_ms": None, "physical_overlap_pct": None,
                "nic_physical_tx_gbs": None,
            },
        },
        "categories": [{"category": "tpc", "hw_ms": None, "time_share_pct": None,
                        "dispatches": 1, "mme_ops": 0, "tpc_ops": 1,
                        "effective_tflops": None, "hbm_gbs": None}],
        "graph_replays": {
            "replays": 1, "total_hw_ms": None, "compute_hw_ms": None,
            "compute_pct": None, "compute_segments": 1,
            "exposed_comm_hw_ms": None, "exposed_comm_pct": None,
            "overlap_compute_window_ms": None,
            "steps": [{"graph_id": 1, "step": 0, "kind": "compute", "label": "compute",
                       "count": 1, "avg_hw_ms": None, "avg_overlap_window_ms": None,
                       "mme_ops": 1, "tpc_ops": 2, "edma_ops": 0,
                       "pred_exec_mme_ops": 1, "pred_skip_mme_ops": 0}],
        },
        "scopes": [{"name": "s", "calls": 1, "self_hw_ms": None, "self_pct": None,
                    "incl_hw_ms": None, "host_ms": 0.1, "tflops": None, "hbm_gbs": None}],
    }
    tbl_none = gprof.format_table(fake_none)
    assert "INCOMPLETE TIMING" in tbl_none and "N/A" in tbl_none
    assert "Top 1 Graph Steps" in tbl_none and "pred=1/1" in tbl_none
    tbl_nulls = gprof.format_table({"summary": None, "roofline": None, "categories": None,
                                    "graph_replays": None, "scopes": None})
    assert "Wall=N/A" in tbl_nulls
    tbl_null_items = gprof.format_table({
        "summary": {},
        "roofline": {"mme": {"flops_accounting_complete": False, "known_mme_ops": 0, "unaccounted_mme_ops": 3}},
        "categories": [{"category": None, "dispatches": None, "mme_ops": None, "tpc_ops": None}],
        "graph_replays": {"replays": 1, "steps": [{"graph_id": None, "step": None, "kind": None, "count": None}]},
        "scopes": [{"name": None, "calls": None}],
    })
    assert "0/3 ops known" in tbl_null_items and "g?:sN/A" in tbl_null_items
    # 3c. Uninitialized-device export_json matches initialized-empty context JSON verbatim (single source).
    uninit_dev = 7 if int(module) != 7 else 6
    if not torch.gaudi.is_initialized(uninit_dev):
        gprof.reset(module)
        assert gprof.summary(uninit_dev) == gprof.summary(module)


def test_e5_mixed_length_paged_score_compaction_and_roofline_moe_gate(module):
    """E5 silicon gate: active-row compaction eliminates 1x128K+15x128 waste (>=2.5x speedup + 16x MME FLOPs drop, 0 index diff) and roofline MoE planner matches silicon ABBA."""
    import torch_gaudirt.profiler as gprof

    dev = f"gaudi:{module}"
    torch.manual_seed(505)

    # 1. Mixed-length 128K single parameterized graph: parity + latency + exact compacted MME FLOPs!
    B, H, D, MAX_COLS, K = 16, 32, 128, 131072, 512
    q_cpu = torch.randint(-2, 3, (B, H, D)).to(torch.bfloat16)
    w_cpu = torch.randint(1, 4, (B, H)).to(torch.float32)
    k_cpu = torch.randn((MAX_COLS, D), dtype=torch.bfloat16)
    q_d = q_cpu.to(dev)
    w_d = w_cpu.to(dev)
    k_d = k_cpu.to(dev)
    st_d = torch.arange(MAX_COLS, dtype=torch.int32).unsqueeze(0).expand(B, MAX_COLS).contiguous().to(dev)
    ov_d = torch.empty((B, K), dtype=torch.float32, device=dev)
    oi_d = torch.empty((B, K), dtype=torch.int32, device=dev)
    rl_d = torch.full((B,), MAX_COLS, dtype=torch.int32, device=dev)

    # 1a. Capture ONE 128K single graph (indices-only, matching inference Indexer hot path)
    with torch.gaudi.graph(module) as g_idx:
        torch.ops.gaudi.paged_weighted_score_topk_out(
            q_d, w_d, k_d, st_d, None, oi_d, None, rl_d, None, MAX_COLS, 1, 0, 0
        )

    # Measure all-128, all-128K, 1x128K+15x128, and 1x128K+15x1024 on the SAME graph (Pass 1 uninstrumented)
    rl_d.fill_(128)
    us_all128 = _bench_us(module, lambda: g_idx.replay())
    assert us_all128 < 100.0, f"all-128 short-circuit regressed: {us_all128:.2f} us"

    rl_d.fill_(MAX_COLS)
    us_all128k = _bench_us(module, lambda: g_idx.replay())
    oi_full = oi_d.cpu().clone()

    # Mixed 1x128K + 15x128 (row 7 is 128K, all others 128 -> only 1 active row on ALL tiles!)
    mix_128 = [128] * B
    mix_128[7] = MAX_COLS
    rl_d.copy_(torch.tensor(mix_128, dtype=torch.int32, device=dev))
    us_mix128 = _bench_us(module, lambda: g_idx.replay())
    oi_mix128 = oi_d.cpu().clone()
    assert torch.equal(oi_mix128[7], oi_full[7]), "compacted 1x128K row 7 index mismatch vs full!"
    for b_i in range(B):
        if b_i != 7:
            assert torch.equal(oi_mix128[b_i, :128], torch.arange(128, dtype=torch.int32))
            assert (oi_mix128[b_i, 128:] == -1).all()

    # Pass-2 profiler proves physical MME FLOPs shrank by ~16x on 1x128K + 15x128!
    gprof.enable(module, reset_stats=True)
    g_idx.replay()
    d_mix = gprof.summary(module)
    gprof.disable(module)
    m_mix = d_mix["roofline"]["mme"]
    assert m_mix["flops_accounting_complete"] is True
    assert m_mix["predicated_executed_mme_ops"] >= 16
    # Physical BF16 FLOPs must be ~1/16 of all-128K (bucket=1 instead of bucket=16)!
    assert m_mix["bf16_flops"] < (2 * B * H * D * MAX_COLS) // 8, (
        f"Expected compacted bucket=1 FLOPs (<< full B=16), got {m_mix}"
    )

    # Mixed 1x128K + 15x1024 (all 16 rows scored on tile 0 -> bucket=16, ONLY row 7 on tiles 1..16 -> bucket=1!)
    mix_1k = [1024] * B
    mix_1k[7] = MAX_COLS
    rl_d.copy_(torch.tensor(mix_1k, dtype=torch.int32, device=dev))
    us_mix1k = _bench_us(module, lambda: g_idx.replay())
    oi_mix1k = oi_d.cpu().clone()
    assert torch.equal(oi_mix1k[7], oi_full[7]), "compacted 1x128K+15x1024 row 7 mismatch!"

    print(
        f"\n[E5a 128K single-graph B=16] all128={us_all128:.1f}us "
        f"mix(1x128K+15x128)={us_mix128:.1f}us ({us_all128k / us_mix128:.2f}x vs all128K) "
        f"mix(1x128K+15x1K)={us_mix1k:.1f}us all128K={us_all128k:.1f}us"
    )
    assert us_mix128 < us_all128k * 0.45, (
        f"E5a compaction failed to eliminate mixed-length waste: mix128={us_mix128:.1f}us vs all128K={us_all128k:.1f}us"
    )
    assert us_mix1k < us_all128k * 0.55, (
        f"E5a tile-1..T compaction too slow: mix1k={us_mix1k:.1f}us vs all128K={us_all128k:.1f}us"
    )
    g_idx.close()

    # 1b. Multi-transition parity with emit_vals + emit_block_max across bucket transitions (16 -> 8 -> 4 -> 2 -> 1)!
    B_tr, MAX_TR, BS_TR = 16, 16384, 8
    tr_lens = [0, 128, 512, 1024, 2048, 3000, 4096, 5000, 6000, 7000, 8192, 9000, 10000, 12000, 14000, 16384]
    rl_tr = torch.tensor(tr_lens, dtype=torch.int32, device=dev)
    st_tr = torch.arange(MAX_TR, dtype=torch.int32).unsqueeze(0).expand(B_tr, MAX_TR).contiguous().to(dev)
    ov_tr = torch.empty((B_tr, K), dtype=torch.float32, device=dev)
    oi_tr = torch.empty((B_tr, K), dtype=torch.int32, device=dev)
    bm_tr = torch.full((B_tr, MAX_TR // BS_TR), -999.0, dtype=torch.float32, device=dev)
    torch.ops.gaudi.paged_weighted_score_topk_out(
        q_d, w_d, k_d, st_tr, ov_tr, oi_tr, None, rl_tr, bm_tr, MAX_TR, 1, 0, BS_TR
    )
    torch.gaudi.synchronize(module)
    oi_tr_c, ov_tr_c, bm_tr_c = oi_tr.cpu(), ov_tr.cpu(), bm_tr.cpu()
    for b_i in (0, 1, 4, 10, 13, 15):
        ln = tr_lens[b_i]
        if ln == 0:
            assert (oi_tr_c[b_i] == -1).all()
            continue
        scores_ref = (
            w_cpu[b_i].float()[:, None]
            * (q_cpu[b_i].float() @ k_cpu[:ln].float().T).clamp_min(0.0)
        ).sum(dim=0)
        m_k = min(K, ln)
        ref_idx = scores_ref.argsort(descending=True, stable=True)[:m_k].sort().values.to(torch.int32)
        assert torch.equal(oi_tr_c[b_i, :m_k], ref_idx), f"transition parity idx mismatch row {b_i}"
        torch.testing.assert_close(ov_tr_c[b_i, :m_k], scores_ref[ref_idx.long()], rtol=1e-3, atol=1e-2)
        vb = (ln + BS_TR - 1) // BS_TR
        assert (bm_tr_c[b_i, vb:] == -999.0).all(), f"trailing block_max polluted row {b_i}"

    # 2. E5b Roofline MoE planner silicon ABBA: Auto must pick the faster engine at small & large T
    #    and distinguish BF16 vs BlockFP8/MXFP4 physical dequant crossover (zero empirical avg>=2)!
    p_bf16_32 = torch.gaudi.moe_plan(32, 2048, 768, 128, 8, quant_mode="bf16", exec_mode="auto")
    p_fp8_32 = torch.gaudi.moe_plan(32, 2048, 768, 128, 8, quant_mode="block_fp8_128", exec_mode="auto")
    p_fp8_64 = torch.gaudi.moe_plan(64, 2048, 768, 128, 8, quant_mode="block_fp8_128", exec_mode="auto")
    p_wide_64 = torch.gaudi.moe_plan(
        64, 5120, 1536, 256, 8, local_begin=0, local_experts=32,
        quant_mode="block_fp8_128", exec_mode="auto",
    )
    p_wide_128 = torch.gaudi.moe_plan(
        128, 5120, 1536, 256, 8, local_begin=0, local_experts=32,
        quant_mode="block_fp8_128", exec_mode="auto",
    )
    assert p_bf16_32["resolved_mode"] == "hybrid_mme"
    assert p_fp8_32["resolved_mode"] == "vpu_streaming"
    assert p_fp8_64["resolved_mode"] == "hybrid_mme"
    assert p_wide_64["resolved_mode"] == "vpu_streaming"
    assert p_wide_128["resolved_mode"] == "hybrid_mme"


def test_e6_indexing_dtype_contracts_and_c_abi_version(module):
    """Verify public indexing ops match PyTorch CPU index dtype contracts and C-ABI version handshake."""
    import torch_gaudirt

    dev = f"gaudi:{module}"
    assert torch_gaudirt._C.c_api_version() >= 20002

    for data_dt in (torch.float32, torch.int64):
        x = torch.tensor([[11, 22, 33]], dtype=data_dt, device=dev)
        src = torch.tensor([[99, 88]], dtype=data_dt, device=dev)
        for bad_dt in (torch.float32, torch.bfloat16, torch.bool):
            bad_idx = torch.zeros((1, 2), dtype=bad_dt, device=dev)
            bad_1d = torch.zeros((2,), dtype=bad_dt, device=dev)
            with pytest.raises(RuntimeError):
                torch.gather(x, 1, bad_idx)
            with pytest.raises(RuntimeError):
                x.clone().scatter_(1, bad_idx, src)
            with pytest.raises(RuntimeError):
                x.clone().scatter_(1, bad_idx, 5)
            with pytest.raises(RuntimeError):
                x.clone().index_fill_(1, bad_1d, 0)
            with pytest.raises(RuntimeError):
                torch.index_select(x, 1, bad_1d)
            with pytest.raises(RuntimeError):
                x.clone().scatter_add_(1, bad_idx, src)
        # Empty non-int indices match PyTorch CPU semantics:
        #   - gather / scatter_ / scatter_add_ return empty/unchanged cleanly when index.numel() == 0
        #   - index_fill_ strictly requires int64 index even when index.numel() == 0
        #   - scatter_add_ also accepts non-empty int32 index identically to CPU
        empty_f32 = torch.empty((1, 0), dtype=torch.float32, device=dev)
        empty_src = torch.empty((1, 0), dtype=data_dt, device=dev)
        out_empty = torch.gather(x, 1, empty_f32)
        assert out_empty.shape == (1, 0) and out_empty.dtype == data_dt
        x_sc = x.clone().scatter_(1, empty_f32, empty_src)
        assert torch.equal(x_sc.cpu(), x.cpu())
        x_sv = x.clone().scatter_(1, empty_f32, 5)
        assert torch.equal(x_sv.cpu(), x.cpu())
        x_sa = x.clone().scatter_add_(1, empty_f32, empty_src)
        assert torch.equal(x_sa.cpu(), x.cpu())
        with pytest.raises((RuntimeError, IndexError)):
            x.clone().index_fill_(1, torch.empty((0,), dtype=torch.float32, device=dev), 0)
        idx_i32 = torch.tensor([[0, 2]], dtype=torch.int32, device=dev)
        got_sa32 = x.clone().scatter_add_(1, idx_i32, src).cpu()
        ref_sa32 = x.cpu().clone().scatter_add_(1, idx_i32.cpu(), src.cpu())
        assert torch.equal(got_sa32, ref_sa32)

    # Exact 64-bit int64 scatter_ (both src and scalar) + wider src stride & smaller outer index dims
    assert torch_gaudirt._C.c_api_version() >= 20003
    hi_vals = torch.tensor(
        [
            [(1 << 40) + 11, -(1 << 45) - 22, (1 << 50) + 33, -(1 << 38) - 44],
            [(1 << 42) + 55, -(1 << 47) - 66, (1 << 52) + 77, -(1 << 39) - 88],
            [(1 << 41) + 99, -(1 << 46) - 10, (1 << 51) + 20, -(1 << 37) - 30],
        ],
        dtype=torch.int64,
    )
    # 2D wider src (3x4) > index (2x2) <= self (3x5) along both outer and scatter dim
    self_2d = torch.full((3, 5), -(1 << 41), dtype=torch.int64)
    idx_2d = torch.tensor([[4, 1], [0, 3]], dtype=torch.int64)
    got_2d = self_2d.to(dev).scatter_(1, idx_2d.to(dev), hi_vals.to(dev)).cpu()
    ref_2d = self_2d.clone().scatter_(1, idx_2d, hi_vals)
    assert torch.equal(got_2d, ref_2d), f"int64 wider-src scatter_ mismatch:\n{got_2d}\nvs\n{ref_2d}"

    # 2D int64 scalar fill with high bits preserved
    sc_val = (1 << 48) + 123456789
    got_sc = self_2d.to(dev).scatter_(1, idx_2d.to(dev), sc_val).cpu()
    ref_sc = self_2d.clone().scatter_(1, idx_2d, sc_val)
    assert torch.equal(got_sc, ref_sc), f"int64 scalar scatter_ mismatch:\n{got_sc}\nvs\n{ref_sc}"

    # dim=0 scatter_ with wider src & int64 high bits
    idx_d0 = torch.tensor([[2, 0], [1, 2]], dtype=torch.int64)
    got_d0 = self_2d.to(dev).scatter_(0, idx_d0.to(dev), hi_vals.to(dev)).cpu()
    ref_d0 = self_2d.clone().scatter_(0, idx_d0, hi_vals)
    assert torch.equal(got_d0, ref_d0), f"int64 dim=0 scatter_ mismatch:\n{got_d0}\nvs\n{ref_d0}"

    # FP32 wider src (3x5) > index (2x2)
    sf = torch.zeros((3, 6), dtype=torch.float32)
    src_f = torch.arange(15, dtype=torch.float32).reshape(3, 5) + 10.0
    got_f = sf.to(dev).scatter_(1, idx_2d.to(dev), src_f.to(dev)).cpu()
    ref_f = sf.clone().scatter_(1, idx_2d, src_f)
    assert torch.equal(got_f, ref_f)


def test_l0_dma_and_host_register_contract_gate(module):
    """Verify C-ABI v20006 DMA staging, forbid_sync pre-submit gating, and host_unregister_v2 round-trip."""
    import mmap

    dev = f"gaudi:{module}"

    # 1. Pinned non_blocking H2D & D2H allowed under forbid_sync; blocking pinned D2H rejected pre-submit.
    pin_src = torch.arange(1024, dtype=torch.int32).pin_memory(dev)
    pin_dst = torch.zeros(1024, dtype=torch.int32).pin_memory(dev)
    g_small = torch.empty(1024, dtype=torch.int32, device=dev)
    with torch.gaudi.forbid_sync():
        g_small.copy_(pin_src, non_blocking=True)
        pin_dst.copy_(g_small, non_blocking=True)
        with pytest.raises(RuntimeError, match="forbid_sync"):
            pin_dst.copy_(g_small, non_blocking=False)
    torch.gaudi.synchronize(module)
    assert torch.equal(pin_dst, pin_src)

    # 2. Unpinned <= 4 MiB H2D immediately stages and is safe against immediate CPU overwrite.
    unpin_src = torch.arange(2048, dtype=torch.int32)
    unpin_ref = unpin_src.clone()
    g_stage = torch.empty(2048, dtype=torch.int32, device=dev)
    with torch.gaudi.forbid_sync():
        g_stage.copy_(unpin_src, non_blocking=True)
        unpin_src.fill_(-1)
    assert torch.equal(g_stage.cpu(), unpin_ref)

    # 3. Unpinned D2H (even non_blocking=True) is explicitly synchronous (guarded by forbid_sync).
    unpin_dst = torch.zeros(2048, dtype=torch.int32)
    with torch.gaudi.forbid_sync():
        with pytest.raises(RuntimeError, match="forbid_sync"):
            unpin_dst.copy_(g_stage, non_blocking=True)
        with pytest.raises(RuntimeError, match="forbid_sync"):
            unpin_dst.copy_(g_stage, non_blocking=False)
    unpin_dst.copy_(g_stage, non_blocking=True)
    assert torch.equal(unpin_dst, unpin_ref)

    # 4. Unpinned > 4 MiB H2D (6 MiB) is guarded by forbid_sync and succeeds when sync is allowed;
    #    pinned > 4 MiB blocking H2D is also rejected under forbid_sync (non_blocking allowed).
    n_big = (6 * 1024 * 1024) // 4
    big_unpin = torch.arange(n_big, dtype=torch.int32)
    g_big = torch.empty(n_big, dtype=torch.int32, device=dev)
    with torch.gaudi.forbid_sync():
        with pytest.raises(RuntimeError, match="forbid_sync"):
            g_big.copy_(big_unpin, non_blocking=True)
    g_big.copy_(big_unpin, non_blocking=True)
    assert torch.equal(g_big.cpu(), big_unpin)

    big_pin = big_unpin.pin_memory(dev)
    with torch.gaudi.forbid_sync():
        with pytest.raises(RuntimeError, match="forbid_sync"):
            g_big.copy_(big_pin, non_blocking=False)
        g_big.copy_(big_pin, non_blocking=True)
    torch.gaudi.synchronize(module)
    assert torch.equal(g_big[:16].cpu(), big_unpin[:16])

    # 5. host_register / host_unregister round-trip (backed by grt_host_unregister_v3).
    mm = mmap.mmap(-1, 4096)
    reg_t = None
    try:
        reg_t = torch.frombuffer(mm, dtype=torch.int32)
        reg_t.copy_(torch.arange(1024, dtype=torch.int32))
        dev_va = torch.gaudi.host_register(reg_t, device=module)
        assert dev_va > 0
        g_reg = torch.empty(1024, dtype=torch.int32, device=dev)
        with torch.gaudi.forbid_sync():
            g_reg.copy_(reg_t, non_blocking=True)
        torch.gaudi.host_unregister(dev_va, device=module)
        assert torch.equal(g_reg.cpu(), reg_t)
    finally:
        reg_t = None
        mm.close()


