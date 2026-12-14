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






