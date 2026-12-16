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
