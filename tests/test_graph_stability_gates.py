"""Silicon stability gates for multi-graph replay, dynamic lengths, and 4 GiB recipe windows."""
from __future__ import annotations

import os
import pytest
import torch
import torch_gaudirt


def _dev() -> torch.device:
    return torch.device("gaudi:0")


def test_4gib_boundary_straddle_static_pred_and_dynamic_wd():
    """Pitfall #35 gate: Static-CQ and Dynamic-WD graphs captured across a 4 GiB HBM boundary."""
    dev = _dev()
    E, T, H, I = 48, 96, 256, 256
    torch.manual_seed(17)
    x = torch.randn(T, H, dtype=torch.bfloat16).to(dev)
    w13 = (torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.05).to(dev)
    w2 = (torch.randn(E, H, I, dtype=torch.bfloat16) * 0.05).to(dev)
    topk_ids = torch.randint(0, E, (T, 4), dtype=torch.int32).to(dev)
    topk_w = torch.full((T, 4), 0.25, dtype=torch.float32).to(dev)
    out_eager = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
    out_graph = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)

    # Warm kernel cache and establish eager reference.
    torch.ops.gaudi.moe_routed_experts_out(x, topk_ids, topk_w, w13, w2, out_eager, hbm_workspace=ws)
    torch.gaudi.synchronize()

    # Advance HBM frontier to ~64 KiB before a 4 GiB boundary whose (-4 GiB) predecessor is mapped,
    # and stamp 0x5A at (-4 GiB) so any 32-bit CQ_PTR_LO wraparound would fault immediately.
    probe = torch.empty(256, dtype=torch.uint8, device=dev)
    base = probe.data_ptr()
    prev_4g = ((base >> 32) + 1) << 32
    target_4g = prev_4g + (1 << 32)
    fillers = [probe]
    rem = (target_4g - 2 * 1024 * 1024) - base
    while rem > 0:
        sz = min(rem, 512 * 1024 * 1024)
        t = torch.empty(sz, dtype=torch.uint8, device=dev)
        if t.data_ptr() <= prev_4g < t.data_ptr() + sz:
            off = prev_4g - t.data_ptr()
            t[off : off + 4 * 1024 * 1024].fill_(0x5A)
        fillers.append(t)
        rem -= sz
    while True:
        t = torch.empty(32 * 1024, dtype=torch.uint8, device=dev)
        fillers.append(t)
        if t.data_ptr() + 32 * 1024 >= target_4g - 96 * 1024:
            break
    torch.gaudi.synchronize()

    # 1. Static-CQ graph (moe_routed_experts_out) straddling target_4g if unguarded.
    with torch.gaudi.graph(0) as g_moe:
        torch.ops.gaudi.moe_routed_experts_out(x, topk_ids, topk_w, w13, w2, out_graph, hbm_workspace=ws)
    for _ in range(5):
        out_graph.zero_()
        g_moe.replay()
    torch.gaudi.synchronize()
    torch.testing.assert_close(out_graph.cpu(), out_eager.cpu(), rtol=1e-2, atol=1e-2)

    # 2. Normal Dynamic-WD multi-op graph right at the same 4 GiB frontier (the straddling hole was freed).
    a = torch.randn(1024, 256, dtype=torch.bfloat16).to(dev)
    b = torch.randn(1024, 256, dtype=torch.bfloat16).to(dev)
    c = torch.empty_like(a)
    with torch.gaudi.graph(0) as g_dyn:
        tmp = a
        for _ in range(48):
            tmp = (tmp + b) * 0.5
        c.copy_(tmp)
    for _ in range(5):
        c.zero_()
        g_dyn.replay()
    torch.gaudi.synchronize()
    ref = a.cpu()
    b_cpu = b.cpu()
    for _ in range(48):
        ref = (ref + b_cpu) * 0.5
    torch.testing.assert_close(c.cpu(), ref, rtol=2e-2, atol=2e-2)


def test_continuous_multigraph_mixed_batch_dynamic_length():
    """Continuous interleaved replay across shared-pool mixed-batch graphs + dynamic lengths."""
    dev = _dev()
    torch.manual_seed(42)
    E, H, I = 32, 256, 256
    w13 = (torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.05).to(dev)
    w2 = (torch.randn(E, H, I, dtype=torch.bfloat16) * 0.05).to(dev)
    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)

    # Shared memory pool across all batch buckets (matches SGLang GaudiGraphRunner + MetadataGlueGraph).
    pool = torch.gaudi.graph_pool_handle()
    batch_sizes = [1, 6, 24, 48, 96]
    graphs = {}
    io_bufs = {}
    refs = {}

    for bs in batch_sizes:
        x = torch.randn(bs, H, dtype=torch.bfloat16).to(dev)
        topk_ids = torch.randint(0, E, (bs, 4), dtype=torch.int32).to(dev)
        topk_w = torch.full((bs, 4), 0.25, dtype=torch.float32).to(dev)
        out_ref = torch.empty(bs, H, dtype=torch.bfloat16, device=dev)
        out_g = torch.empty(bs, H, dtype=torch.bfloat16, device=dev)
        torch.ops.gaudi.moe_routed_experts_out(x, topk_ids, topk_w, w13, w2, out_ref, hbm_workspace=ws)
        torch.gaudi.synchronize()
        refs[bs] = out_ref.cpu()
        with torch.gaudi.graph(0, pool=pool) as g:
            torch.ops.gaudi.moe_routed_experts_out(x, topk_ids, topk_w, w13, w2, out_g, hbm_workspace=ws)
        graphs[bs] = g
        io_bufs[bs] = (x, topk_ids, topk_w, out_g)

    # Dynamic-length paged_weighted_score_topk graph sharing the exact same pool.
    B_dyn, H_idx, D_idx, K_top, max_cols = 8, 8, 128, 64, 512
    q_idx = torch.randn(B_dyn, H_idx, D_idx, dtype=torch.bfloat16).to(dev)
    w_idx = torch.rand(B_dyn, H_idx, dtype=torch.bfloat16).to(dev)
    k_pool = torch.randn(max_cols + 16, D_idx, dtype=torch.bfloat16).to(dev)
    req_slots = torch.arange(max_cols, dtype=torch.int32).unsqueeze(0).expand(B_dyn, -1).contiguous().to(dev)
    row_lens = torch.tensor([1, 16, 64, 128, 256, 512, 0, 33], dtype=torch.int32).to(dev)
    out_idx = torch.empty(B_dyn, K_top, dtype=torch.int32, device=dev)
    # Warm eager
    torch.ops.gaudi.paged_weighted_score_topk_out(
        q_idx, w_idx, k_pool, req_slots, None, out_idx, None, row_lens, None, max_cols
    )
    torch.gaudi.synchronize()
    with torch.gaudi.graph(0, pool=pool) as g_dyn_len:
        torch.ops.gaudi.paged_weighted_score_topk_out(
            q_idx, w_idx, k_pool, req_slots, None, out_idx, None, row_lens, None, max_cols
        )

    # Interleave 12 rounds of mixed-batch + dynamic-length replays with zero host sync inside loop.
    len_patterns = [
        [1, 16, 64, 128, 256, 512, 0, 33],
        [512, 0, 63, 64, 65, 200, 12, 512],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [128, 256, 512, 300, 100, 50, 25, 1],
    ]
    len_dev = [torch.tensor(p, dtype=torch.int32).to(dev) for p in len_patterns]
    torch.gaudi.synchronize()
    with torch_gaudirt.forbid_sync():
        for r in range(12):
            for bs in (96, 1, 48, 6, 24):
                graphs[bs].replay()
            row_lens.copy_(len_dev[r % len(len_dev)])
            g_dyn_len.replay()
    torch.gaudi.synchronize()

    for bs in batch_sizes:
        torch.testing.assert_close(io_bufs[bs][3].cpu(), refs[bs], rtol=1e-2, atol=1e-2)

    # Final dynamic-length parity check against eager for the last pattern.
    out_idx_ref = torch.empty_like(out_idx)
    torch.ops.gaudi.paged_weighted_score_topk_out(
        q_idx, w_idx, k_pool, req_slots, None, out_idx_ref, None, row_lens, None, max_cols
    )
    torch.gaudi.synchronize()
    torch.testing.assert_close(out_idx.cpu(), out_idx_ref.cpu())


def test_eager_moe_plan_cache_parity_eviction_and_rebind():
    """Verify device-scoped Eager MoE GraphExec cache: bit-parity, rebind, LRU eviction while in-flight, empty_cache."""
    import time

    dev = _dev()
    torch.manual_seed(77)
    E, H, I, K = 32, 256, 256, 4
    ws1 = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)
    ws2 = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)

    # 1. Rebind across 4 distinct layer weight sets + 2 distinct workspaces + in-place x==out -> bit-exact vs static graph.
    T = 512
    x_in = torch.randn(T, H, dtype=torch.bfloat16).to(dev)
    ids = torch.randint(0, E, (T, K), dtype=torch.int32).to(dev)
    tw = torch.full((T, K), 1.0 / K, dtype=torch.float32).to(dev)

    for layer in range(4):
        w13 = (torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.05).to(dev)
        w2 = (torch.randn(E, H, I, dtype=torch.bfloat16) * 0.05).to(dev)
        ws = ws1 if (layer % 2 == 0) else ws2
        out_graph = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
        with torch.gaudi.graph(0) as g:
            torch.ops.gaudi.moe_routed_experts_out(
                x_in, ids, tw, w13, w2, out_graph, hbm_workspace=ws, exec_mode="hybrid_mme"
            )
        g.replay()
        torch.gaudi.synchronize()

        out_eager = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
        torch.ops.gaudi.moe_routed_experts_out(
            x_in, ids, tw, w13, w2, out_eager, hbm_workspace=ws, exec_mode="hybrid_mme"
        )
        torch.gaudi.synchronize()
        assert torch.equal(out_eager.cpu(), out_graph.cpu()), f"layer {layer} eager plan diverged from static graph"

    # In-place x == out check
    w13 = (torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.05).to(dev)
    w2 = (torch.randn(E, H, I, dtype=torch.bfloat16) * 0.05).to(dev)
    x_ip = x_in.clone()
    out_ref = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
    with torch.gaudi.graph(0) as g_ref:
        torch.ops.gaudi.moe_routed_experts_out(
            x_in, ids, tw, w13, w2, out_ref, hbm_workspace=ws1, exec_mode="hybrid_mme"
        )
    g_ref.replay()
    torch.gaudi.synchronize()
    torch.ops.gaudi.moe_routed_experts_out(
        x_ip, ids, tw, w13, w2, x_ip, hbm_workspace=ws1, exec_mode="hybrid_mme"
    )
    torch.gaudi.synchronize()
    assert torch.equal(x_ip.cpu(), out_ref.cpu()), "in-place x==out eager plan diverged"

    # 2. LRU eviction (>16 distinct T shapes) submitted back-to-back while earlier replays are in-flight!
    shapes = [512 + 8 * i for i in range(20)]
    xs = [torch.randn(t, H, dtype=torch.bfloat16).to(dev) for t in shapes]
    idss = [torch.randint(0, E, (t, K), dtype=torch.int32).to(dev) for t in shapes]
    tws = [torch.full((t, K), 1.0 / K, dtype=torch.float32).to(dev) for t in shapes]
    outs = [torch.empty(t, H, dtype=torch.bfloat16, device=dev) for t in shapes]
    torch.gaudi.synchronize()
    with torch_gaudirt.forbid_sync():
        for i in range(len(shapes)):
            torch.ops.gaudi.moe_routed_experts_out(
                xs[i], idss[i], tws[i], w13, w2, outs[i], hbm_workspace=ws1, exec_mode="hybrid_mme"
            )
    torch.gaudi.synchronize()
    # Verify both evicted entry (i=0) and newest entry (i=19) against static graph
    for check_i in (0, 19):
        chk = torch.empty_like(outs[check_i])
        with torch.gaudi.graph(0) as gc:
            torch.ops.gaudi.moe_routed_experts_out(
                xs[check_i], idss[check_i], tws[check_i], w13, w2, chk, hbm_workspace=ws1, exec_mode="hybrid_mme"
            )
        gc.replay()
        torch.gaudi.synchronize()
        assert torch.equal(outs[check_i].cpu(), chk.cpu()), f"eviction stress shape idx={check_i} mismatch"

    # 3. empty_cache() clears plans cleanly and subsequent calls recompile & match bit-for-bit
    torch.gaudi.empty_cache()
    out_post = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
    torch.ops.gaudi.moe_routed_experts_out(
        x_in, ids, tw, w13, w2, out_post, hbm_workspace=ws1, exec_mode="hybrid_mme"
    )
    torch.gaudi.synchronize()
    assert torch.equal(out_post.cpu(), out_ref.cpu())

    # 4. Measure warm host submit speedup on T=4096 (must be < 0.6 ms/call)
    T4 = 4096
    x4 = torch.randn(T4, H, dtype=torch.bfloat16).to(dev)
    id4 = torch.randint(0, E, (T4, K), dtype=torch.int32).to(dev)
    tw4 = torch.full((T4, K), 1.0 / K, dtype=torch.float32).to(dev)
    o4 = torch.empty(T4, H, dtype=torch.bfloat16, device=dev)
    ws4 = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
    # Cold compile
    torch.ops.gaudi.moe_routed_experts_out(x4, id4, tw4, w13, w2, o4, hbm_workspace=ws4, exec_mode="hybrid_mme")
    torch.gaudi.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        torch.ops.gaudi.moe_routed_experts_out(x4, id4, tw4, w13, w2, o4, hbm_workspace=ws4, exec_mode="hybrid_mme")
    host_ms = (time.perf_counter() - t0) / 10.0 * 1000.0
    torch.gaudi.synchronize()
    assert host_ms < 0.6, f"warm Eager MoE host submit too slow: {host_ms:.3f} ms"
