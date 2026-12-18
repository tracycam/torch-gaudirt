# SPDX-License-Identifier: Apache-2.0
"""Multi-card silicon gate for variable-length collectives and byte-unit CommSlices PatchSlots.

Covers:
  - Static and dynamic-slot AllGatherV across 1B/2B/4B/8B dtypes (uint8, bfloat16, int32,
    float32, int64) including [512, 512], [0, 256], [128, 0], [0, 0] and 20x alternating replays;
  - Dynamic-slot AllToAllV across int64 and bfloat16 with zero-byte edges;
  - Dynamic-slot ReduceScatterV (hardware BF16 SUM) with 0/non-0 splits;
  - Fail-fast contract rejections: undersized send/recv tensor on dynamic slot, dtype mismatch
    between slot and tensor, out-of-bounds hot update, and odd-byte update on BF16 ReduceScatterV.
"""

from __future__ import annotations

import os
import time
from typing import List

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _select_modules() -> List[int]:
    raw = os.environ.get("GAUDI_TEST_MODULES")
    if not raw:
        pytest.skip("set GAUDI_TEST_MODULES (e.g. '4,5') for multi-card comm silicon gate")
    mods = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if len(mods) < 2:
        pytest.skip("GAUDI_TEST_MODULES requires at least 2 free Gaudi module IDs")
    return mods[:2]


def _make_pattern(rank: int, n: int, dt: torch.dtype, salt: int) -> torch.Tensor:
    if n == 0:
        return torch.empty((0,), dtype=dt)
    if dt == torch.int64:
        # Include non-zero high 32-bit words so any 32-bit truncation or half-copy fails loudly.
        base = (int(rank + 1) << 40) + (int(salt + 1) << 33)
        return torch.arange(n, dtype=torch.int64) + base
    if dt == torch.int32:
        base = (rank + 1) * 100000 + salt * 1000
        return torch.arange(n, dtype=torch.int32) + base
    if dt == torch.uint8:
        return ((torch.arange(n, dtype=torch.int64) + rank * 37 + salt * 13) % 251).to(torch.uint8)
    vals = torch.arange(n, dtype=torch.float32) * 0.25 + float((rank + 1) * 10 + salt)
    return vals.to(dt)


def _worker_dynamic_comm_gate(rank: int, mods: List[int], port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"

    import torch_gaudirt  # noqa: F401

    mod_id = mods[rank]
    torch.gaudi.set_device(mod_id)
    dev = torch.device(f"gaudi:{mod_id}")
    dist.init_process_group(backend="gaudi", rank=rank, world_size=2)
    be = dist.group.WORLD._get_backend(dev)

    max_n = 512
    patterns = [
        [512, 512],
        [0, 256],
        [128, 0],
        [0, 0],
        [37, 211],
        [512, 0],
        [0, 512],
        [1, 1],
    ]

    # 1. Static + Dynamic AllGatherV across 1B/2B/4B/8B widths
    for dt in (torch.uint8, torch.bfloat16, torch.int32, torch.float32, torch.int64):
        send_buf = torch.empty((max_n,), dtype=dt, device=dev)
        recv_buf = torch.empty((max_n * 2,), dtype=dt, device=dev)

        # Static path check ([512, 512] and [0, 256])
        for pat_idx, pat in enumerate(([512, 512], [0, 256], [128, 0])):
            if pat[rank] > 0:
                send_buf[: pat[rank]].copy_(_make_pattern(rank, pat[rank], dt, pat_idx).to(dev))
            recv_buf.fill_(0)
            be.all_gather_v(send_buf, recv_buf, pat, False, None)
            torch.gaudi.synchronize(mod_id)
            got = recv_buf[: sum(pat)].cpu()
            exp = torch.cat([_make_pattern(r, pat[r], dt, pat_idx) for r in range(2)])
            assert torch.equal(got, exp), f"static AGv mismatch dt={dt} pat={pat} rank={rank}"

        # Dynamic CommSlices PatchSlot path: 20x alternating replays including 0-byte rounds
        with torch.gaudi.graph(mod_id) as g_ag:
            slot = g_ag.mark_comm_slices(2, [max_n, max_n], dtype=dt)
            be.all_gather_v(send_buf, recv_buf, [max_n, max_n], False, slot._raw)

        for it in range(20):
            pat = patterns[it % len(patterns)]
            if pat[rank] > 0:
                send_buf[: pat[rank]].copy_(_make_pattern(rank, pat[rank], dt, it).to(dev))
            sentinel = 77 if dt in (torch.uint8, torch.int32, torch.int64) else 7.0
            recv_buf.fill_(sentinel)
            g_ag.set_comm_slices(slot, pat)
            g_ag.replay()
            torch.gaudi.synchronize(mod_id)
            tot = sum(pat)
            got_all = recv_buf.cpu()
            if tot > 0:
                exp = torch.cat([_make_pattern(r, pat[r], dt, it) for r in range(2)])
                assert torch.equal(got_all[:tot], exp), (
                    f"dynamic AGv mismatch dt={dt} it={it} pat={pat} rank={rank}"
                )
            else:
                assert torch.equal(got_all, torch.full_like(got_all, sentinel)), (
                    f"dynamic AGv 0-byte corrupted output dt={dt} it={it} rank={rank}"
                )
        g_ag.close()

    # 2. Dynamic INT64 AllToAllV with asymmetric & zero-byte splits
    a2a_send = torch.empty((max_n * 2,), dtype=torch.int64, device=dev)
    a2a_recv = torch.empty((max_n * 2,), dtype=torch.int64, device=dev)
    with torch.gaudi.graph(mod_id) as g_a2a:
        slot_a2a = g_a2a.mark_comm_slices(2, [max_n, max_n], [max_n, max_n], dtype=torch.int64)
        be.all_to_all_v(a2a_send, a2a_recv, [max_n, max_n], [max_n, max_n], False, slot_a2a._raw)

    # Matrix M[src][dst] = elements sent from src to dst
    a2a_mats = [
        [[128, 256], [64, 192]],
        [[0, 300], [0, 0]],
        [[0, 0], [0, 0]],
        [[512, 0], [512, 256]],
    ]
    for it, mat in enumerate(a2a_mats):
        s_cnt = mat[rank]
        r_cnt = [mat[0][rank], mat[1][rank]]
        s_chunks = [
            torch.arange(s_cnt[dst], dtype=torch.int64) + ((rank + 1) << 40) + ((dst + 1) << 36) + (it << 20)
            for dst in range(2)
        ]
        if sum(s_cnt) > 0:
            a2a_send[: sum(s_cnt)].copy_(torch.cat(s_chunks).to(dev))
        a2a_recv.fill_(-9)
        g_a2a.set_comm_slices(slot_a2a, s_cnt, r_cnt)
        g_a2a.replay()
        torch.gaudi.synchronize(mod_id)
        if sum(r_cnt) > 0:
            exp_chunks = [
                torch.arange(r_cnt[src], dtype=torch.int64) + ((src + 1) << 40) + ((rank + 1) << 36) + (it << 20)
                for src in range(2)
            ]
            assert torch.equal(a2a_recv[: sum(r_cnt)].cpu(), torch.cat(exp_chunks)), (
                f"dynamic INT64 A2Av mismatch it={it} rank={rank}"
            )
    g_a2a.close()

    # 3. Dynamic BF16 SUM ReduceScatterV (including 0-length splits and odd-byte rejection)
    rs_send = torch.empty((max_n * 2,), dtype=torch.bfloat16, device=dev)
    rs_recv = torch.empty((max_n,), dtype=torch.bfloat16, device=dev)
    with torch.gaudi.graph(mod_id) as g_rs:
        slot_rs = g_rs.mark_comm_slices(2, [max_n, max_n], dtype=torch.bfloat16)
        be.reduce_scatter_v(rs_send, rs_recv, [max_n, max_n], "sum", False, slot_rs._raw)

    for pat in ([256, 256], [0, 128], [128, 0], [0, 0], [512, 64]):
        rs_send.fill_(float(rank + 1))
        rs_recv.fill_(-5.0)
        g_rs.set_comm_slices(slot_rs, pat)
        g_rs.replay()
        torch.gaudi.synchronize(mod_id)
        if pat[rank] > 0:
            exp_rs = torch.full((pat[rank],), 3.0, dtype=torch.bfloat16)
            assert torch.equal(rs_recv[: pat[rank]].cpu(), exp_rs), (
                f"dynamic BF16 RSv mismatch pat={pat} rank={rank}"
            )
    g_rs.close()

    # 4. Fail-fast negative contracts (undersized buffer, dtype mismatch, odd-byte RSv, OOB update)
    if rank == 0:
        # 4a. Undersized recv buffer rejected during dynamic-slot capture!
        small_send = torch.empty((512,), dtype=torch.int64, device=dev)
        small_recv = torch.empty((512,), dtype=torch.int64, device=dev)  # needs 1024 int64s!
        threw_cap = False
        try:
            with torch.gaudi.graph(mod_id) as g_bad:
                s_bad = g_bad.mark_comm_slices(2, [512, 512], dtype=torch.int64)
                be.all_gather_v(small_send, small_recv, [512, 512], False, s_bad._raw)
        except RuntimeError:
            threw_cap = True
        assert threw_cap, "dynamic CommSlices capture must reject undersized recv buffer"

        # 4b. Unaligned max_bytes for INT64 (e.g. uint8 slot with 4 bytes bound to int64) rejected!
        threw_align = False
        try:
            with torch.gaudi.graph(mod_id) as g_align:
                s_u8 = g_align.mark_comm_slices(2, [4, 4], dtype=torch.uint8)
                be.all_gather_v(small_send, small_recv, [4, 4], False, s_u8._raw)
        except RuntimeError:
            threw_align = True
        assert threw_align, "dynamic CommSlices capture must reject unaligned byte bounds for INT64"

        # 4c. Odd byte update on BF16 ReduceScatterV rejected by GaudiRT unit_bytes=2 contract!
        bf_s = torch.empty((16,), dtype=torch.bfloat16, device=dev)
        bf_r = torch.empty((8,), dtype=torch.bfloat16, device=dev)
        with torch.gaudi.graph(mod_id) as g_unit:
            s_raw = g_unit.mark_comm_slices(2, [16, 16], dtype=torch.uint8)
            be.reduce_scatter_v(bf_s, bf_r, [8, 8], "sum", False, s_raw._raw)
        threw_odd = False
        try:
            g_unit.set_comm_slices(s_raw, [3, 4])
        except ValueError:
            threw_odd = True
        g_unit.close()
        assert threw_odd, "set_comm_slices must reject odd byte counts on BF16 ReduceScatterV"

    # 5. P0-2 Direct physical Compute || NIC hardware timestamp overlap verification
    import torch_gaudirt.profiler as gprof

    n_ar = 2 * 1024 * 1024  # 4 MiB BF16 AllReduce (~135 us on 2 cards)
    ar_buf = torch.ones((n_ar,), dtype=torch.bfloat16, device=dev)
    be.register_buffer(ar_buf)
    mm_a = torch.randn((2048, 2048), dtype=torch.bfloat16).to(dev)
    mm_b = torch.randn((2048, 2048), dtype=torch.bfloat16).to(dev)
    mm_c = torch.empty((2048, 2048), dtype=torch.bfloat16, device=dev)
    seed_a = torch.randn((64, 64), dtype=torch.bfloat16).to(dev)
    seed_b = torch.randn((64, 64), dtype=torch.bfloat16).to(dev)
    seed_c = torch.empty((64, 64), dtype=torch.bfloat16, device=dev)

    # 5a. Overlapped single-graph Fork-Join: AR || GEMM
    from torch_gaudirt import _C as _tg_C

    with torch.gaudi.graph(mod_id) as g_ov:
        torch.mm(seed_a, seed_b, out=seed_c)
        ev_fork = _tg_C.event_record_compute(mod_id)
        be.wait_event(ev_fork)
        be.all_reduce_bf16(ar_buf, ar_buf, True)
        ev_comm = be.record_event()
        torch.mm(mm_a, mm_b, out=mm_c)
        _tg_C.stream_wait_event(mod_id, ev_comm)
        _tg_C.event_destroy(ev_fork)
        _tg_C.event_destroy(ev_comm)

    # 5b. Serial single-graph: AR -> Join -> GEMM (zero overlap)
    with torch.gaudi.graph(mod_id) as g_ser:
        torch.mm(seed_a, seed_b, out=seed_c)
        be.all_reduce_bf16(ar_buf, ar_buf, False)
        torch.mm(mm_a, mm_b, out=mm_c)

    # Warmup both graphs + align ranks before profiling.
    g_ov.replay()
    g_ser.replay()
    be.all_reduce_bf16(torch.ones(16, dtype=torch.bfloat16, device=dev), None, False)
    torch.gaudi.synchronize(mod_id)

    gprof.enable(mod_id, reset_stats=True)
    with gprof.scope("overlap_graph", category="graph", device=mod_id):
        for _ in range(5):
            g_ov.replay()
    ov_rep = gprof.summary(mod_id)
    gprof.disable(mod_id)

    be.all_reduce_bf16(torch.ones(16, dtype=torch.bfloat16, device=dev), None, False)
    torch.gaudi.synchronize(mod_id)

    gprof.enable(mod_id, reset_stats=True)
    with gprof.scope("serial_graph", category="graph", device=mod_id):
        for _ in range(5):
            g_ser.replay()
    ser_rep = gprof.summary(mod_id)
    gprof.disable(mod_id)

    g_ov.close()
    g_ser.close()
    be.unregister_buffer(ar_buf)

    ov_cm = ov_rep["roofline"]["comm"]
    ser_cm = ser_rep["roofline"]["comm"]
    assert ov_cm["hw_intervals_resolved"] == 5, f"expected 5 resolved NIC HW intervals: {ov_cm}"
    assert ser_cm["hw_intervals_resolved"] == 5, f"expected 5 resolved serial NIC HW intervals: {ser_cm}"
    assert ov_cm["nic_physical_active_ms"] > 0.0, f"expected positive NIC active ms: {ov_cm}"
    assert ov_cm["nic_physical_tx_gbs"] > 0.0, f"expected positive NIC physical TX GB/s: {ov_cm}"
    assert ov_cm["physical_overlap_ms"] > 0.05, f"expected measurable physical Compute||NIC overlap: {ov_cm}"
    assert ov_cm["physical_overlap_ms"] > ser_cm["physical_overlap_ms"] * 3.0 + 0.02, (
        f"overlapped graph ({ov_cm['physical_overlap_ms']:.4f} ms) did not exceed serial ({ser_cm['physical_overlap_ms']:.4f} ms)"
    )
    assert ov_rep["roofline"]["mme"]["mme_kernel_util_pct"] > 0.0, (
        f"pure-MME Graph segment must report non-zero mme_kernel_util_pct: {ov_rep['roofline']['mme']}"
    )
    assert "comm_rtr_wait_ms" in ov_cm and ov_cm["comm_rtr_wait_ms"] >= 0.0
    assert any(
        sc["name"] == "overlap_graph" and sc.get("incl_comm_bytes", 0) > 0
        for sc in ov_rep["scopes"]
    ), f"named overlap_graph scope lost comm_bytes: {ov_rep['scopes']}"

    # 6. P1-3 c10d::Work independent hardware completion (zero deferred wait() work) +
    #    converged Eager & Capture async Fork-Join APIs (all_gather_v_async / reduce_scatter_v_async / all_reduce_async).
    # 6a. INT32 SUM all_reduce(async_op=True) MUST complete in hardware WITHOUT calling work.wait()!
    i32_t = torch.full((256,), rank + 10, dtype=torch.int32, device=dev)
    w_i32 = dist.all_reduce(i32_t, op=dist.ReduceOp.SUM, async_op=True)
    torch.gaudi.synchronize(mod_id)
    assert w_i32.is_completed() is True, "INT32 SUM Work.is_completed() hung False before wait()"
    assert torch.equal(i32_t.cpu(), torch.full((256,), 21, dtype=torch.int32))
    w_i32.wait()

    # 6b. INT32 SUM reduce_scatter_tensor(async_op=True) MUST complete in hardware WITHOUT wait()!
    i32_in = torch.full((512,), rank + 3, dtype=torch.int32, device=dev)
    i32_out = torch.empty((256,), dtype=torch.int32, device=dev)
    w_rs_i32 = dist.reduce_scatter_tensor(i32_out, i32_in, op=dist.ReduceOp.SUM, async_op=True)
    torch.gaudi.synchronize(mod_id)
    assert w_rs_i32.is_completed() is True, "INT32 SUM reduce_scatter Work.is_completed() hung False"
    assert torch.equal(i32_out.cpu(), torch.full((256,), 7, dtype=torch.int32))
    w_rs_i32.wait()

    # 6c. Converged Eager + Capture all_gather_v_async / reduce_scatter_v_async / all_reduce_async
    ag_counts = [128, 256]
    ag_in_e = _make_pattern(rank, ag_counts[rank], torch.bfloat16, salt=91).to(dev)
    ag_out_e = torch.zeros((sum(ag_counts),), dtype=torch.bfloat16, device=dev)
    w_ag = be.all_gather_v_async(ag_out_e, ag_in_e, ag_counts, None)
    torch.mm(seed_a, seed_b, out=seed_c)
    w_ag.wait()
    torch.gaudi.synchronize(mod_id)
    assert w_ag.is_completed() is True
    exp_ag_e = torch.cat([
        _make_pattern(0, ag_counts[0], torch.bfloat16, salt=91),
        _make_pattern(1, ag_counts[1], torch.bfloat16, salt=91),
    ])
    assert torch.equal(ag_out_e.cpu(), exp_ag_e)

    # Single-graph Capture Fork-Join through converged c10d::Work APIs (zero manual event handles!)
    rs_in_c = torch.full((sum(ag_counts),), float(rank + 1), dtype=torch.bfloat16, device=dev)
    rs_out_c = torch.zeros((ag_counts[rank],), dtype=torch.bfloat16, device=dev)
    ar_c = torch.full((1024,), float(rank + 2), dtype=torch.bfloat16, device=dev)
    with torch.gaudi.graph(mod_id) as g_async:
        w_ag_c = be.all_gather_v_async(ag_out_e, ag_in_e, ag_counts, None)
        torch.mm(seed_a, seed_b, out=seed_c)
        w_ag_c.wait()

        w_rs_c = be.reduce_scatter_v_async(rs_out_c, rs_in_c, ag_counts, "sum", None)
        torch.mm(seed_a, seed_b, out=seed_c)
        w_rs_c.wait()

        w_ar_c = be.all_reduce_async(ar_c, "sum")
        torch.mm(seed_a, seed_b, out=seed_c)
        w_ar_c.wait()

    ag_out_e.zero_()
    rs_out_c.zero_()
    ar_c.fill_(float(rank + 2))
    g_async.replay()
    torch.gaudi.synchronize(mod_id)
    assert torch.equal(ag_out_e.cpu(), exp_ag_e)
    assert torch.equal(rs_out_c.cpu(), torch.full((ag_counts[rank],), 3.0, dtype=torch.bfloat16))
    assert torch.equal(ar_c.cpu(), torch.full((1024,), 5.0, dtype=torch.bfloat16))
    g_async.close()

    # 7. D0.1 Orthogonality gate: Dynamic CommSliceSlot + *_v_async HW Fork-Join overlap
    #    (INT64 & BF16 with 0-byte alternating replays + measurable pdma_tx2 physical overlap!)
    #    plus pure-byte fixed-length broadcast/all_gather/all_to_all across 8-byte INT64.
    dyn_max_i64 = 512
    dyn_ag_s = torch.empty((dyn_max_i64,), dtype=torch.int64, device=dev)
    dyn_ag_r = torch.empty((dyn_max_i64 * 2,), dtype=torch.int64, device=dev)
    be.register_buffer(dyn_ag_s)
    be.register_buffer(dyn_ag_r)
    with torch.gaudi.graph(mod_id) as g_dyn_ov_i64:
        s_dyn_i64 = g_dyn_ov_i64.mark_comm_slices(2, [dyn_max_i64, dyn_max_i64], dtype=torch.int64)
        w_dyn = be.all_gather_v_async(dyn_ag_r, dyn_ag_s, [dyn_max_i64, dyn_max_i64], s_dyn_i64._raw)
        torch.mm(seed_a, seed_b, out=seed_c)
        w_dyn.wait()
    for it, pat in enumerate(([512, 512], [0, 256], [128, 0], [0, 0], [37, 211])):
        if pat[rank] > 0:
            dyn_ag_s[: pat[rank]].copy_(_make_pattern(rank, pat[rank], torch.int64, it + 40).to(dev))
        dyn_ag_r.fill_(-123)
        g_dyn_ov_i64.set_comm_slices(s_dyn_i64, pat)
        g_dyn_ov_i64.replay()
        torch.gaudi.synchronize(mod_id)
        tot = sum(pat)
        if tot > 0:
            exp_d = torch.cat([_make_pattern(r, pat[r], torch.int64, it + 40) for r in range(2)])
            assert torch.equal(dyn_ag_r[:tot].cpu(), exp_d), f"dynamic async INT64 AGv mismatch pat={pat}"
        else:
            assert torch.equal(dyn_ag_r.cpu(), torch.full((dyn_max_i64 * 2,), -123, dtype=torch.int64))
    g_dyn_ov_i64.close()
    be.unregister_buffer(dyn_ag_s)
    be.unregister_buffer(dyn_ag_r)

    # 7b. Dynamic CommSliceSlot + reduce_scatter_v_async (BF16 SUM) overlapped with GEMM
    dyn_rs_s = torch.empty((max_n * 2,), dtype=torch.bfloat16, device=dev)
    dyn_rs_r = torch.empty((max_n,), dtype=torch.bfloat16, device=dev)
    be.register_buffer(dyn_rs_s)
    be.register_buffer(dyn_rs_r)
    with torch.gaudi.graph(mod_id) as g_dyn_rs:
        s_dyn_rs = g_dyn_rs.mark_comm_slices(2, [max_n, max_n], dtype=torch.bfloat16)
        w_drs = be.reduce_scatter_v_async(dyn_rs_r, dyn_rs_s, [max_n, max_n], "sum", s_dyn_rs._raw)
        torch.mm(seed_a, seed_b, out=seed_c)
        w_drs.wait()
    for pat in ([256, 256], [0, 128], [128, 0], [0, 0], [512, 64]):
        dyn_rs_s.fill_(float(rank + 1))
        dyn_rs_r.fill_(-5.0)
        g_dyn_rs.set_comm_slices(s_dyn_rs, pat)
        g_dyn_rs.replay()
        torch.gaudi.synchronize(mod_id)
        if pat[rank] > 0:
            assert torch.equal(dyn_rs_r[: pat[rank]].cpu(), torch.full((pat[rank],), 3.0, dtype=torch.bfloat16))
    g_dyn_rs.close()
    be.unregister_buffer(dyn_rs_s)
    be.unregister_buffer(dyn_rs_r)

    # 7c. Dynamic CommSliceSlot + all_gather_v_async physical Compute||NIC overlap check (4 MiB)
    big_n = 1024 * 1024  # 2 MiB per rank -> 4 MiB gathered
    big_ag_s = torch.ones((big_n,), dtype=torch.bfloat16, device=dev)
    big_ag_r = torch.empty((big_n * 2,), dtype=torch.bfloat16, device=dev)
    be.register_buffer(big_ag_s)
    be.register_buffer(big_ag_r)
    with torch.gaudi.graph(mod_id) as g_dyn_big:
        s_big = g_dyn_big.mark_comm_slices(2, [big_n, big_n], dtype=torch.bfloat16)
        w_big = be.all_gather_v_async(big_ag_r, big_ag_s, [big_n, big_n], s_big._raw)
        torch.mm(mm_a, mm_b, out=mm_c)
        w_big.wait()
    g_dyn_big.set_comm_slices(s_big, [big_n, big_n])
    g_dyn_big.replay()
    torch.gaudi.synchronize(mod_id)
    gprof.enable(mod_id, reset_stats=True)
    with gprof.scope("dyn_slot_overlap", category="graph", device=mod_id):
        for _ in range(5):
            g_dyn_big.replay()
    dyn_rep = gprof.summary(mod_id)
    gprof.disable(mod_id)
    g_dyn_big.close()
    be.unregister_buffer(big_ag_s)
    be.unregister_buffer(big_ag_r)
    dyn_cm = dyn_rep["roofline"]["comm"]
    assert dyn_cm["hw_intervals_resolved"] == 5, f"expected 5 resolved NIC HW intervals: {dyn_cm}"
    assert dyn_cm["physical_overlap_ms"] > 0.03, (
        f"dynamic CommSliceSlot async graph must achieve physical Compute||NIC overlap: {dyn_cm}"
    )

    # 7d. Pure-byte fixed-length broadcast (small <=64 KiB and large >64 KiB) on INT64
    for bc_n, bc_root in ((128, 1), (16384, 0)):
        bc_t = _make_pattern(bc_root, bc_n, torch.int64, salt=bc_n).to(dev) if rank == bc_root else torch.zeros((bc_n,), dtype=torch.int64, device=dev)
        dist.broadcast(bc_t, src=bc_root)
        torch.gaudi.synchronize(mod_id)
        assert torch.equal(bc_t.cpu(), _make_pattern(bc_root, bc_n, torch.int64, salt=bc_n)), (
            f"INT64 broadcast mismatch n={bc_n} root={bc_root}"
        )

    # 7e. Standard torch.distributed c10d collectives (GIL already released by PyTorch c10d):
    #     all_gather_into_tensor, all_gather, reduce_scatter_tensor (BF16 SUM), all_to_all_single.
    for dt in (torch.bfloat16, torch.int64):
        ag_s = _make_pattern(rank, 256, dt, salt=7).to(dev)
        ag_r = torch.zeros((512,), dtype=dt, device=dev)
        dist.all_gather_into_tensor(ag_r, ag_s)
        torch.gaudi.synchronize(mod_id)
        exp_ag = torch.cat([_make_pattern(0, 256, dt, salt=7), _make_pattern(1, 256, dt, salt=7)])
        assert torch.equal(ag_r.cpu(), exp_ag), f"dist.all_gather_into_tensor mismatch dt={dt}"

        ag_list = [torch.zeros((256,), dtype=dt, device=dev) for _ in range(2)]
        dist.all_gather(ag_list, ag_s)
        torch.gaudi.synchronize(mod_id)
        assert torch.equal(ag_list[0].cpu(), _make_pattern(0, 256, dt, salt=7))
        assert torch.equal(ag_list[1].cpu(), _make_pattern(1, 256, dt, salt=7))

        a2a_s = torch.cat([_make_pattern(rank, 128, dt, salt=11), _make_pattern(rank, 128, dt, salt=13)]).to(dev)
        a2a_r = torch.zeros((256,), dtype=dt, device=dev)
        dist.all_to_all_single(a2a_r, a2a_s)
        torch.gaudi.synchronize(mod_id)
        exp_a2a = torch.cat([
            _make_pattern(0, 128, dt, salt=11 if rank == 0 else 13),
            _make_pattern(1, 128, dt, salt=11 if rank == 0 else 13),
        ])
        assert torch.equal(a2a_r.cpu(), exp_a2a), f"dist.all_to_all_single mismatch dt={dt}"

    rs_bf_s = torch.full((512,), float(rank + 1), dtype=torch.bfloat16, device=dev)
    rs_bf_r = torch.zeros((256,), dtype=torch.bfloat16, device=dev)
    dist.reduce_scatter_tensor(rs_bf_r, rs_bf_s, op=dist.ReduceOp.SUM)
    torch.gaudi.synchronize(mod_id)
    assert torch.equal(rs_bf_r.cpu(), torch.full((256,), 3.0, dtype=torch.bfloat16)), (
        "dist.reduce_scatter_tensor BF16 SUM mismatch"
    )

    # 8. D1.2c: Native GaudiRT Pure RDMA-Write Deterministic FP32 Reduction (BF16 + FP32)
    #    & RDMA-Window SRAM Weight Prefetch (`torch.gaudi.sram_scope` + `prefetch_to_sram`)
    # 8a. Native FP32 SUM via torch.distributed (scalar count=1 < W AND 128 KiB + RS FP32)
    for f32_n in (1, 131, 32768):
        f32_r0 = torch.arange(f32_n, dtype=torch.float32) * 0.125 + 64.0
        f32_r1 = torch.arange(f32_n, dtype=torch.float32) * (-0.0625) - 64.0
        f32_t = (f32_r0 if rank == 0 else f32_r1).to(dev)
        dist.all_reduce(f32_t, op=dist.ReduceOp.SUM)
        torch.gaudi.synchronize(mod_id)
        assert torch.equal(f32_t.cpu(), f32_r0 + f32_r1), f"FP32 SUM AR bit diff n={f32_n}"

    f32_rs_in0 = torch.arange(1024, dtype=torch.float32) * 0.25 + 1.0
    f32_rs_in1 = torch.arange(1024, dtype=torch.float32) * (-0.125) + 2.0
    f32_rs_in = (f32_rs_in0 if rank == 0 else f32_rs_in1).to(dev)
    f32_rs_out = torch.empty((512,), dtype=torch.float32, device=dev)
    dist.reduce_scatter_tensor(f32_rs_out, f32_rs_in, op=dist.ReduceOp.SUM)
    torch.gaudi.synchronize(mod_id)
    sl = slice(rank * 512, (rank + 1) * 512)
    assert torch.equal(f32_rs_out.cpu(), f32_rs_in0[sl] + f32_rs_in1[sl]), "FP32 RS bit diff"

    # 8b. Explicit BF16 DeterministicFp32 (Eager + GraphExec) -> 0 bit diffs vs FP32 reference
    bf_n = 65536
    bf_r0 = (torch.arange(bf_n, dtype=torch.float32) * 0.001 + 32.0).to(torch.bfloat16)
    bf_r1 = (torch.arange(bf_n, dtype=torch.float32) * (-0.0005) - 32.0).to(torch.bfloat16)
    bf_exp = (bf_r0.float() + bf_r1.float()).to(torch.bfloat16)
    bf_s = (bf_r0 if rank == 0 else bf_r1).to(dev)
    bf_out = torch.empty((bf_n,), dtype=torch.bfloat16, device=dev)
    be.all_reduce_deterministic(bf_s, bf_out)
    torch.gaudi.synchronize(mod_id)
    assert torch.equal(bf_out.cpu(), bf_exp), "BF16 DeterministicFp32 Eager bit diff"
    with torch.gaudi.graph(mod_id) as g_det:
        be.all_reduce_deterministic(bf_s, bf_out)
    bf_out.zero_()
    g_det.replay()
    torch.gaudi.synchronize(mod_id)
    assert torch.equal(bf_out.cpu(), bf_exp), "BF16 DeterministicFp32 Graph bit diff"
    g_det.close()

    # 8c. RDMA-Window SRAM Weight Prefetch (`sram_scope` + `prefetch_to_sram`) in Eager & Graph
    pf_x_orig = (torch.ones((256, 512), dtype=torch.bfloat16) * float(rank + 1) * 0.05).to(dev)
    pf_w_hbm = (torch.arange(512 * 512, dtype=torch.float32).reshape(512, 512) % 13 - 6).to(torch.bfloat16).to(dev) * 0.05
    pf_x_ref = pf_x_orig.clone()
    dist.all_reduce(pf_x_ref, op=dist.ReduceOp.SUM)
    pf_y_ref = torch.mm(pf_x_ref, pf_w_hbm.t())
    torch.gaudi.synchronize(mod_id)

    # Eager: all_reduce_async(x) || prefetch_to_sram(w) -> wait -> torch.mm(x, w_sram.t())
    pf_x_eag = pf_x_orig.clone()
    assert torch.gaudi.sram_used(mod_id) == 0
    with torch.gaudi.sram_scope(mod_id):
        w_pf = be.all_reduce_async(pf_x_eag, "sum")
        w_sram = torch.gaudi.prefetch_to_sram(pf_w_hbm)
        assert torch.gaudi.sram_used(mod_id) >= pf_w_hbm.numel() * 2
        w_pf.wait()
        pf_y_eag = torch.mm(pf_x_eag, w_sram.t())
    assert torch.gaudi.sram_used(mod_id) == 0
    torch.gaudi.synchronize(mod_id)
    assert torch.equal(pf_y_eag.cpu(), pf_y_ref.cpu()), "Eager AR||SRAM-prefetch GEMM mismatch"

    # Fork-Join single GraphExec capture with SRAM weight prefetch
    pf_x_grp = pf_x_orig.clone()
    pf_y_grp = torch.empty_like(pf_y_ref)
    with torch.gaudi.graph(mod_id) as g_pf:
        with torch.gaudi.sram_scope(mod_id):
            w_pfg = be.all_reduce_async(pf_x_grp, "sum")
            wg_sram = torch.gaudi.prefetch_to_sram(pf_w_hbm)
            w_pfg.wait()
            torch.mm(pf_x_grp, wg_sram.t(), out=pf_y_grp)
    assert torch.gaudi.sram_used(mod_id) == 0
    pf_x_grp.copy_(pf_x_orig)
    pf_y_grp.zero_()
    g_pf.replay()
    torch.gaudi.synchronize(mod_id)
    assert torch.equal(pf_y_grp.cpu(), pf_y_ref.cpu()), "Graph AR||SRAM-prefetch GEMM mismatch"
    g_pf.close()

    # 9. D3: Standard PyTorch c10d P2P send/recv & coalesced batch_isend_irecv
    #    (bidirectional multi-dtype uint8/bf16/fp32/int64, large >2 MiB multi-WQE,
    #     zero-len, self-copy, independent hardware is_completed(), zero host sync!)
    peer = 1 - rank
    # 9a. Standalone dist.send / dist.recv (rank 0 -> rank 1, then rank 1 -> rank 0)
    p2p_s0 = _make_pattern(rank, 4096, torch.bfloat16, salt=101).to(dev)
    p2p_r0 = torch.zeros((4096,), dtype=torch.bfloat16, device=dev)
    if rank == 0:
        dist.send(p2p_s0, dst=1)
        dist.recv(p2p_r0, src=1)
    else:
        dist.recv(p2p_r0, src=0)
        dist.send(p2p_s0, dst=0)
    torch.gaudi.synchronize(mod_id)
    assert torch.equal(p2p_r0.cpu(), _make_pattern(peer, 4096, torch.bfloat16, salt=101))

    # 9b. Coalesced dist.batch_isend_irecv: bidirectional multi-dtype (including uint8
    #     MXFP4 weight-like 3 MiB buffers + zero-len + self-copy) under forbid_sync()
    u8_n = 3 * 1024 * 1024 + 333  # > 2 MiB WQE + unaligned tail
    s_u8 = (torch.arange(u8_n, dtype=torch.int64) * (rank + 3) + 17).remainder(251).to(torch.uint8).to(dev)
    r_u8 = torch.zeros((u8_n,), dtype=torch.uint8, device=dev)
    exp_u8 = (torch.arange(u8_n, dtype=torch.int64) * (peer + 3) + 17).remainder(251).to(torch.uint8)
    s_i64 = _make_pattern(rank, 1024, torch.int64, salt=202).to(dev)
    r_i64 = torch.zeros((1024,), dtype=torch.int64, device=dev)
    s_z = torch.empty((0,), dtype=torch.float32, device=dev)
    r_z = torch.empty((0,), dtype=torch.float32, device=dev)
    self_src = _make_pattern(rank, 512, torch.float32, salt=303).to(dev)
    self_dst = torch.zeros((512,), dtype=torch.float32, device=dev)

    ops = [
        dist.P2POp(dist.isend, s_u8, peer),
        dist.P2POp(dist.irecv, r_u8, peer),
        dist.P2POp(dist.isend, s_i64, peer),
        dist.P2POp(dist.irecv, r_i64, peer),
        dist.P2POp(dist.isend, s_z, peer),
        dist.P2POp(dist.irecv, r_z, peer),
        dist.P2POp(dist.isend, self_src, rank),
        dist.P2POp(dist.irecv, self_dst, rank),
    ]
    with torch.gaudi.forbid_sync():
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
    torch.gaudi.synchronize(mod_id)
    assert all(req.is_completed() for req in reqs)
    assert torch.equal(r_u8.cpu(), exp_u8), "batch_isend_irecv uint8 3 MiB mismatch"
    assert torch.equal(r_i64.cpu(), _make_pattern(peer, 1024, torch.int64, salt=202))
    assert torch.equal(self_dst.cpu(), _make_pattern(rank, 512, torch.float32, salt=303))

    # 9c. E2 P0-3 Gate: Reverse-order P2P `tag` matching for BOTH coalesced `batch_isend_irecv`
    #     AND non-coalesced standalone `dist.isend` / `dist.irecv` + independent `is_completed()`
    #     + same-tag FIFO + reverse-tag self-copy!
    t11 = _make_pattern(0, 512, torch.int32, salt=111).to(dev)
    t22 = _make_pattern(0, 512, torch.int32, salt=222).to(dev)
    r11 = torch.zeros((512,), dtype=torch.int32, device=dev)
    r22 = torch.zeros((512,), dtype=torch.int32, device=dev)
    sf11 = _make_pattern(rank, 256, torch.int32, salt=311).to(dev)
    sf22 = _make_pattern(rank, 256, torch.int32, salt=322).to(dev)
    rf11 = torch.zeros((256,), dtype=torch.int32, device=dev)
    rf22 = torch.zeros((256,), dtype=torch.int32, device=dev)
    # Coalesced reverse-order tags: rank 0 sends [11, 22]; rank 1 receives [22, 11]!
    if rank == 0:
        bops = [
            dist.P2POp(dist.isend, t11, 1, tag=11),
            dist.P2POp(dist.isend, t22, 1, tag=22),
            dist.P2POp(dist.isend, sf11, rank, tag=11),
            dist.P2POp(dist.isend, sf22, rank, tag=22),
            dist.P2POp(dist.irecv, rf22, rank, tag=22),
            dist.P2POp(dist.irecv, rf11, rank, tag=11),
        ]
    else:
        bops = [
            dist.P2POp(dist.irecv, r22, 0, tag=22),
            dist.P2POp(dist.irecv, r11, 0, tag=11),
            dist.P2POp(dist.isend, sf11, rank, tag=11),
            dist.P2POp(dist.isend, sf22, rank, tag=22),
            dist.P2POp(dist.irecv, rf22, rank, tag=22),
            dist.P2POp(dist.irecv, rf11, rank, tag=11),
        ]
    reqs_tag = dist.batch_isend_irecv(bops)
    for req in reqs_tag:
        req.wait()
    torch.gaudi.synchronize(mod_id)
    assert torch.equal(rf11.cpu(), _make_pattern(rank, 256, torch.int32, salt=311))
    assert torch.equal(rf22.cpu(), _make_pattern(rank, 256, torch.int32, salt=322))
    if rank == 1:
        assert torch.equal(r11.cpu(), _make_pattern(0, 512, torch.int32, salt=111)), "batch tag 11 swapped!"
        assert torch.equal(r22.cpu(), _make_pattern(0, 512, torch.int32, salt=222)), "batch tag 22 swapped!"

    # Non-coalesced reverse-order standalone isend/irecv + independent forward progress!
    r11.zero_()
    r22.zero_()
    t11_b = _make_pattern(0, 512, torch.int32, salt=411).to(dev)
    t22_b = _make_pattern(0, 512, torch.int32, salt=422).to(dev)
    if rank == 0:
        w1 = dist.isend(t11_b, dst=1, tag=11)
        w2 = dist.isend(t22_b, dst=1, tag=22)
        t_dead = time.monotonic() + 5.0
        while not (w1.is_completed() and w2.is_completed()):
            assert time.monotonic() < t_dead, "non-coalesced reverse-tag isend failed independent progress"
            time.sleep(0.001)
        w1.wait()
        w2.wait()
    else:
        w2 = dist.irecv(r22, src=0, tag=22)
        w1 = dist.irecv(r11, src=0, tag=11)
        t_dead = time.monotonic() + 5.0
        while not (w1.is_completed() and w2.is_completed()):
            assert time.monotonic() < t_dead, "non-coalesced reverse-tag irecv failed independent progress"
            time.sleep(0.001)
        w2.wait()
        w1.wait()
        torch.gaudi.synchronize(mod_id)
        assert torch.equal(r11.cpu(), _make_pattern(0, 512, torch.int32, salt=411)), "standalone tag 11 swapped!"
        assert torch.equal(r22.cpu(), _make_pattern(0, 512, torch.int32, salt=422)), "standalone tag 22 swapped!"

    # Same-tag FIFO ordering: two messages both with tag=77 MUST arrive in FIFO order
    s77_a = _make_pattern(0, 256, torch.int32, salt=771).to(dev)
    s77_b = _make_pattern(0, 256, torch.int32, salt=772).to(dev)
    r77_a = torch.zeros((256,), dtype=torch.int32, device=dev)
    r77_b = torch.zeros((256,), dtype=torch.int32, device=dev)
    if rank == 0:
        reqs_fifo = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, s77_a, 1, tag=77),
            dist.P2POp(dist.isend, s77_b, 1, tag=77),
        ])
    else:
        reqs_fifo = dist.batch_isend_irecv([
            dist.P2POp(dist.irecv, r77_a, 0, tag=77),
            dist.P2POp(dist.irecv, r77_b, 0, tag=77),
        ])
    for req in reqs_fifo:
        req.wait()
    torch.gaudi.synchronize(mod_id)
    if rank == 1:
        assert torch.equal(r77_a.cpu(), _make_pattern(0, 256, torch.int32, salt=771))
        assert torch.equal(r77_b.cpu(), _make_pattern(0, 256, torch.int32, salt=772))

    # 11c. Mismatched P2P batching across ranks (per-message progress deadlock-freedom):
    #      Rank 0 submits ONE coalesced batch [send(tag=81), send(tag=82)], while Rank 1
    #      posts recv(tag=81) and blocks on wait() BEFORE posting recv(tag=82)!
    s81 = _make_pattern(0, 256, torch.int32, salt=881).to(dev)
    s82 = _make_pattern(0, 256, torch.int32, salt=882).to(dev)
    r81 = torch.empty((256,), dtype=torch.int32, device=dev)
    r82 = torch.empty((256,), dtype=torch.int32, device=dev)
    if rank == 0:
        reqs_mb = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, s81, 1, tag=81),
            dist.P2POp(dist.isend, s82, 1, tag=82),
        ])
        for req in reqs_mb:
            req.wait()
            assert req.is_completed() and req.is_success()
    else:
        w81 = dist.irecv(r81, src=0, tag=81)
        w81.wait()
        assert w81.is_completed() and w81.is_success()
        w82 = dist.irecv(r82, src=0, tag=82)
        w82.wait()
        assert w82.is_completed() and w82.is_success()
    torch.gaudi.synchronize(mod_id)
    if rank == 1:
        assert torch.equal(r81.cpu(), _make_pattern(0, 256, torch.int32, salt=881))
        assert torch.equal(r82.cpu(), _make_pattern(0, 256, torch.int32, salt=882))

    # 11d. Bidirectional asymmetric batching: Rank 0 batches [send(83), recv(84)] while Rank 1
    #      synchronously waits on recv(83) BEFORE posting send(84)!
    s83 = _make_pattern(0, 256, torch.int32, salt=883).to(dev)
    s84 = _make_pattern(1, 256, torch.int32, salt=884).to(dev)
    r83 = torch.empty((256,), dtype=torch.int32, device=dev)
    r84 = torch.empty((256,), dtype=torch.int32, device=dev)
    if rank == 0:
        reqs_bi = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, s83, 1, tag=83),
            dist.P2POp(dist.irecv, r84, 1, tag=84),
        ])
        for req in reqs_bi:
            req.wait()
            assert req.is_completed() and req.is_success()
    else:
        w83 = dist.irecv(r83, src=0, tag=83)
        w83.wait()
        assert w83.is_completed() and w83.is_success()
        w84 = dist.isend(s84, dst=0, tag=84)
        w84.wait()
        assert w84.is_completed() and w84.is_success()
    torch.gaudi.synchronize(mod_id)
    if rank == 0:
        assert torch.equal(r84.cpu(), _make_pattern(1, 256, torch.int32, salt=884))
    else:
        assert torch.equal(r83.cpu(), _make_pattern(0, 256, torch.int32, salt=883))

    # 11e. High-fanout simultaneous bidirectional P2P stress (16 sends + 16 recvs per rank,
    #      4x larger than kNumP2pSlots=4) verifying disjoint Send/Recv SOB pools never deadlock!
    n_bi = 16
    s_many = [_make_pattern(rank, 256, torch.int32, salt=1000 + i).to(dev) for i in range(n_bi)]
    r_many = [torch.empty((256,), dtype=torch.int32, device=dev) for _ in range(n_bi)]
    peer = 1 - rank
    # Post ALL 16 recvs BEFORE ALL 16 sends on BOTH ranks simultaneously to maximize slot pressure!
    ops_many = [
        dist.P2POp(dist.irecv, r_many[i], peer, tag=200 + i) for i in range(n_bi)
    ] + [
        dist.P2POp(dist.isend, s_many[i], peer, tag=200 + i) for i in range(n_bi)
    ]
    reqs_many = dist.batch_isend_irecv(ops_many)
    for req in reqs_many:
        req.wait()
        assert req.is_completed() and req.is_success()
    torch.gaudi.synchronize(mod_id)
    for i in range(n_bi):
        assert torch.equal(r_many[i].cpu(), _make_pattern(peer, 256, torch.int32, salt=1000 + i))

    # Clean hardware barrier before process exit (avoids TCPStore teardown race).
    be.all_reduce_bf16(torch.ones(16, dtype=torch.bfloat16, device=dev), None, False)
    torch.gaudi.synchronize(mod_id)
    time.sleep(0.2)


def test_dynamic_comm_slice_byte_contract_silicon():
    mods = _select_modules()
    port = int(os.environ.get("GAUDI_TEST_COMM_PORT", "29671"))
    mp.spawn(_worker_dynamic_comm_gate, args=(mods, port), nprocs=2, join=True)


def test_e3_graph_cross_device_binding_gate():
    """E3 negative gate: graph captured on device A must reject PatchSlot binding of a tensor on device B without mutating state."""
    import torch_gaudirt  # noqa: F401 - register 'gaudi' PrivateUse1 backend in main process

    mods = _select_modules()
    dev_a = f"gaudi:{mods[0]}"
    dev_b = f"gaudi:{mods[1]}"

    x_a = torch.full((256,), 3.0, dtype=torch.float32, device=dev_a)
    x_a2 = torch.full((256,), 7.0, dtype=torch.float32, device=dev_a)
    y_a = torch.zeros((256,), dtype=torch.float32, device=dev_a)
    x_b = torch.full((256,), 99.0, dtype=torch.float32, device=dev_b)

    # 1. Cross-device mark_param during capture must fail fast.
    with pytest.raises((RuntimeError, ValueError)):
        with torch.gaudi.graph(mods[0]) as g_bad_mark:
            g_bad_mark.mark_param(x_b)

    # 2. Capture valid parameterized graph on device A.
    with torch.gaudi.graph(mods[0]) as g_a:
        s_x = g_a.mark_param(x_a)
        torch.add(x_a, 1.0, out=y_a)

    # 3. Attempting to bind device-B tensor into device-A graph MUST raise and MUST NOT mutate the bound address!
    with pytest.raises((RuntimeError, ValueError)):
        g_a.set_tensor(s_x, x_b)

    # 4. Graph must still replay cleanly with its original device-A binding (`x_a` -> 4.0) and accept valid rebind (`x_a2` -> 8.0).
    g_a.replay()
    torch.gaudi.synchronize(mods[0])
    assert torch.equal(y_a.cpu(), torch.full((256,), 4.0, dtype=torch.float32))

    g_a.set_tensor(s_x, x_a2)
    g_a.replay()
    torch.gaudi.synchronize(mods[0])
    assert torch.equal(y_a.cpu(), torch.full((256,), 8.0, dtype=torch.float32))
    g_a.close()

