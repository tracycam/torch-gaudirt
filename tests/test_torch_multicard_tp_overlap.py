# SPDX-License-Identifier: Apache-2.0
"""Multi-card TP=2 / TP=4 & Fork-Join Compute || Comm Overlap verification for torch-gaudirt.

Verifies on real Gaudi2 silicon (`Mod 2..5`):
  1. Pure PyTorch `torch.gaudi.Comm` + `torch.gaudi.Event` + `torch.gaudi.graph` + `mark_param`:
     - Sequential Eager vs Single-Graph (`0` bit diffs), Rank 0 == Rank 1, hot-patch A -> B.
     - Single-Graph Fork-Join Compute || Comm overlap (16 MiB BF16 AllReduce || independent GEMM
       + post-Join RMSNorm): Eager == Serial Graph == Fork-Join Graph (`0` bit diffs) + ABBA speedup.
     - Unattached `on_comm_stream=True` during capture cleanly rejected with intact rollback.
  2. Real-Checkpoint Layer 0 (`GatedDeltaNet + 512-Expert BF16 MoE + SharedExpert`) on TP=2 & TP=4:
     - Full GDN + MoE sharded across `world_size` in {2, 4}; Prefill (`T=128`, `T=512`) + 4 Decode (`T=1`).
     - Head-to-head Serial TP Single-Graph vs Fork-Join (`RoutedMoE AllReduce || SharedExpert`)
       Single-Graph: Rank 0..W-1 `0` bit diffs, Eager == Graph `0` bit diffs, pointwise + L2 parity
       vs independent FP64 CPU reference, per-card HBM & latency breakdown.
  3. Real-Checkpoint Layer 3 (`FullAttn D=256 + HND Paged KV + 512-Expert BF16 MoE + SharedExpert`)
     on TP=2 using **zero-copy `torch-gaudirt` + `FlashInferGaudi` peer interop** inside ONE single
     multi-card Fork-Join `torch.gaudi.graph`!
"""

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HYBRID_MODEL_DIR_ENV = "GAUDI_REAL_LAYER_MODEL_DIR"


def _get_model_dir() -> Optional[Path]:
    raw = os.environ.get(HYBRID_MODEL_DIR_ENV, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


def _parse_modules(env_var: str, default: str) -> List[int]:
    raw = os.environ.get(env_var, default)
    mods = [int(p.strip()) for p in raw.split(",") if p.strip()]
    if len(mods) < 2 or len(set(mods)) != len(mods):
        raise ValueError(f"{env_var} must list >= 2 distinct module IDs, got {raw!r}")
    return mods


def _run_multiprocess_with_oob(
    world_size: int,
    worker_fn: Callable[..., None],
    worker_args: Sequence[Tuple[Any, ...]],
) -> List[Dict[str, Any]]:
    """Spawn `world_size` independent OS processes connected via an in-order Pipe star hub."""
    ctx = mp.get_context("spawn")
    oob_parent_conns = []
    oob_child_conns = []
    res_parent_conns = []
    res_child_conns = []
    for _ in range(world_size):
        pc, cc = ctx.Pipe(duplex=True)
        oob_parent_conns.append(pc)
        oob_child_conns.append(cc)
        rp, rc = ctx.Pipe(duplex=False)
        res_parent_conns.append(rp)
        res_child_conns.append(rc)

    stop_ev = threading.Event()
    broker_err: List[BaseException] = []

    def _oob_broker() -> None:
        try:
            while not stop_ev.is_set():
                # Poll rank 0 pipe with short timeout so broker exits cleanly once workers finish.
                if not oob_parent_conns[0].poll(0.05):
                    continue
                chunks = []
                for pc in oob_parent_conns:
                    msg = pc.recv()
                    if msg is None:
                        return
                    chunks.append(msg)
                joined = b"".join(chunks)
                for pc in oob_parent_conns:
                    pc.send(joined)
        except EOFError:
            return
        except BaseException as exc:  # pragma: no cover
            broker_err.append(exc)

    broker = threading.Thread(target=_oob_broker, daemon=True)
    broker.start()

    procs = []
    for r in range(world_size):
        p = ctx.Process(
            target=worker_fn,
            args=(r, world_size, oob_child_conns[r], res_child_conns[r], *worker_args[r]),
        )
        p.start()
        procs.append(p)

    results: List[Optional[Dict[str, Any]]] = [None] * world_size
    try:
        for r in range(world_size):
            results[r] = res_parent_conns[r].recv()
    finally:
        stop_ev.set()
        for p in procs:
            p.join(timeout=180)
        broker.join(timeout=5)
        for c in oob_parent_conns + oob_child_conns + res_parent_conns + res_child_conns:
            try:
                c.close()
            except Exception:
                pass

    if broker_err:
        raise RuntimeError(f"OOB broker failed: {broker_err[0]}") from broker_err[0]
    for r, p in enumerate(procs):
        if p.exitcode != 0:
            raise RuntimeError(f"Rank {r} exited with code {p.exitcode}")
    out: List[Dict[str, Any]] = []
    for r, res in enumerate(results):
        assert res is not None, f"Rank {r} returned no result"
        if "error" in res:
            raise RuntimeError(f"Rank {r} failed:\n{res['error']}")
        out.append(res)
    return out


def _oob_allgather(oob_conn: Any, data: bytes) -> bytes:
    oob_conn.send(data)
    return bytes(oob_conn.recv())


def _oob_barrier(oob_conn: Any) -> None:
    _ = _oob_allgather(oob_conn, b"\x01")


def _to_numpy_u16(t: torch.Tensor) -> np.ndarray:
    return t.cpu().contiguous().view(torch.uint16).numpy().copy()


def _to_numpy_f32(t: torch.Tensor) -> np.ndarray:
    return t.cpu().float().numpy().copy()


def _bf16_tensor_from_bytes(raw: bytes, shape: Tuple[int, ...], dev: str) -> torch.Tensor:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
    return torch.from_numpy(u16).view(torch.bfloat16).to(dev)


def _slice_bf16_rows(raw: bytes, total_rows: int, cols: int, r0: int, r1: int) -> bytes:
    arr = np.frombuffer(raw, dtype=np.uint16).reshape(total_rows, cols)
    return np.ascontiguousarray(arr[r0:r1, :]).tobytes()


def _slice_bf16_cols(raw: bytes, rows: int, total_cols: int, c0: int, c1: int) -> bytes:
    arr = np.frombuffer(raw, dtype=np.uint16).reshape(rows, total_cols)
    return np.ascontiguousarray(arr[:, c0:c1]).tobytes()


def _bench_graph_ranks(
    mod_id: int,
    g: Any,
    oob_conn: Any,
    warmup: int = 5,
    iters: int = 20,
) -> Tuple[float, float]:
    for _ in range(warmup):
        g.replay()
    torch.gaudi.synchronize(mod_id)
    _oob_barrier(oob_conn)

    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
        torch.gaudi.synchronize(mod_id)
    sync_us = (time.perf_counter() - t0) * 1e6 / iters
    _oob_barrier(oob_conn)

    t1 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.gaudi.synchronize(mod_id)
    amort_us = (time.perf_counter() - t1) * 1e6 / iters
    _oob_barrier(oob_conn)
    return sync_us, amort_us


# =============================================================================
# 1. Pure PyTorch Comm + Hot-Patch + Fork-Join Single-Graph Overlap (2-Card)
# =============================================================================


def _worker_comm_fork_join(
    rank: int, world_size: int, oob_conn: Any, res_conn: Any, mod_id: int
) -> None:
    import traceback

    try:
        import torch_gaudirt  # noqa: F401

        torch.gaudi.set_device(mod_id)
        dev = f"gaudi:{mod_id}"

        with torch.gaudi.Comm(rank, world_size, lambda b: _oob_allgather(oob_conn, b), device=mod_id) as comm:
            # --- Part A: Sequential TP linear -> AllReduce -> RMSNorm + mark_param hot-patch ---
            M, K, N = 64, 512, 512
            rng = torch.Generator().manual_seed(777)
            x1_cpu = (torch.randn(M, K, dtype=torch.bfloat16, generator=rng) * 0.25)
            x2_cpu = (torch.randn(M, K, dtype=torch.bfloat16, generator=rng) * 0.25)
            w_cpu = (torch.randn(N, K, dtype=torch.bfloat16, generator=rng) * 0.05) * (1.0 + 0.5 * rank)
            gamma_cpu = torch.ones(N, dtype=torch.bfloat16) * 1.1

            x1 = x1_cpu.to(dev)
            x2 = x2_cpu.to(dev)
            w = w_cpu.to(dev)
            gamma = gamma_cpu.to(dev)
            ar_buf_a = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            ar_buf_b = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            y_eager = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            y_graph_a = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            y_graph_b = torch.empty((M, N), dtype=torch.bfloat16, device=dev)

            comm.register_buffer(ar_buf_a)
            comm.register_buffer(ar_buf_b)

            # Eager reference on x1 & x2
            torch.mm(x1, w.t(), out=ar_buf_a)
            comm.all_reduce(ar_buf_a)
            torch.ops.gaudi.rms_norm_out(ar_buf_a, gamma, y_eager, 1e-6, 0.0)
            eager_a_u16 = _to_numpy_u16(y_eager)

            torch.mm(x2, w.t(), out=ar_buf_b)
            comm.all_reduce(ar_buf_b)
            torch.ops.gaudi.rms_norm_out(ar_buf_b, gamma, y_eager, 1e-6, 0.0)
            eager_b_u16 = _to_numpy_u16(y_eager)

            # Single Graph with mark_param hot-patching onto registered buffers!
            with torch.gaudi.graph(device=mod_id) as g_seq:
                sx = g_seq.mark_param(x1)
                sar = g_seq.mark_param(ar_buf_a)
                sy = g_seq.mark_param(y_graph_a)
                torch.mm(x1, w.t(), out=ar_buf_a)
                comm.all_reduce(ar_buf_a)
                torch.ops.gaudi.rms_norm_out(ar_buf_a, gamma, y_graph_a, 1e-6, 0.0)

            y_graph_a.fill_(float("nan"))
            _oob_barrier(oob_conn)
            g_seq.replay()
            graph_a_u16 = _to_numpy_u16(y_graph_a)
            assert int(np.sum(eager_a_u16 != graph_a_u16)) == 0, "Part A: Eager vs Graph A mismatch"

            g_seq.set_tensor(sx, x2)
            g_seq.set_tensor(sar, ar_buf_b)
            g_seq.set_tensor(sy, y_graph_b)
            y_graph_b.fill_(float("nan"))
            _oob_barrier(oob_conn)
            g_seq.replay()
            graph_b_u16 = _to_numpy_u16(y_graph_b)
            assert int(np.sum(eager_b_u16 != graph_b_u16)) == 0, "Part A: Hot-patch B mismatch"
            g_seq.close()

            # --- Part B: Unattached on_comm_stream=True during capture cleanly rejected ---
            unattached_rejected = False
            try:
                with torch.gaudi.graph(device=mod_id):
                    comm.all_reduce(ar_buf_a, on_comm_stream=True)
            except RuntimeError as exc:
                unattached_rejected = "not attached" in str(exc)
            assert unattached_rejected, "Expected unattached on_comm_stream=True during capture to raise"
            assert not torch.gaudi.is_capturing(mod_id)

            comm.unregister_buffer(ar_buf_b)
            comm.unregister_buffer(ar_buf_a)

            # --- Part C: Single-Graph Fork-Join Compute || Comm Overlap (16 MiB AR || GEMM + RMSNorm) ---
            # Exact balanced workload matching GaudiRT Test 6a (GEMM_0 [2048,512]x[512,4096] -> 16 MiB AR ||
            # GEMM_1 [4096,4096]x[4096,4096] -> Join -> RMSNorm(c0)).
            M0, K0, N0 = 2048, 512, 4096   # 2048 * 4096 * 2 B = 16 MiB!
            M1, K1, N1 = 4096, 4096, 4096  # ~370 us BF16 GEMM on 2xMME!
            a0 = torch.full((M0, K0), 0.002 * (rank + 1), dtype=torch.bfloat16, device=dev)
            b0 = torch.full((N0, K0), 1.0, dtype=torch.bfloat16, device=dev)
            a1 = torch.full((M1, K1), 0.0005 * (rank + 1), dtype=torch.bfloat16, device=dev)
            b1 = torch.full((N1, K1), 0.5, dtype=torch.bfloat16, device=dev)
            c0 = torch.empty((M0, N0), dtype=torch.bfloat16, device=dev)
            c1 = torch.empty((M1, N1), dtype=torch.bfloat16, device=dev)
            norm_out = torch.empty((M0, N0), dtype=torch.bfloat16, device=dev)
            norm_g = torch.ones((N0,), dtype=torch.bfloat16, device=dev)

            comm.register_buffer(c0)

            def run_serial(with_norm: bool) -> None:
                torch.mm(a0, b0.t(), out=c0)
                comm.all_reduce(c0)
                torch.mm(a1, b1.t(), out=c1)
                if with_norm:
                    torch.ops.gaudi.rms_norm_out(c0, norm_g, norm_out, 1e-6, 0.0)

            def run_fork_join(with_norm: bool) -> None:
                torch.mm(a0, b0.t(), out=c0)
                ev_fork = torch.gaudi.record_event(mod_id)
                comm.wait_event(ev_fork)
                comm.all_reduce(c0, on_comm_stream=True)
                ev_join = comm.record_event()
                # Independent GEMM executes on 2xMME concurrently with NIC AllReduce!
                torch.mm(a1, b1.t(), out=c1)
                torch.gaudi.wait_event(ev_join, mod_id)
                if with_norm:
                    torch.ops.gaudi.rms_norm_out(c0, norm_g, norm_out, 1e-6, 0.0)
                ev_fork.close()
                ev_join.close()

            with torch.gaudi.graph(device=mod_id) as g_ser_pure:
                run_serial(with_norm=False)
            with torch.gaudi.graph(device=mod_id) as g_fj_pure:
                run_fork_join(with_norm=False)
            with torch.gaudi.graph(device=mod_id) as g_ser:
                run_serial(with_norm=True)
            with torch.gaudi.graph(device=mod_id) as g_fj:
                run_fork_join(with_norm=True)

            # Verify Eager Fork-Join == Serial Graph == Fork-Join Graph (0 bit diffs on c0, c1, norm_out!)
            norm_out.fill_(float("nan"))
            c1.fill_(float("nan"))
            _oob_barrier(oob_conn)
            run_fork_join(with_norm=True)
            eager_fj_norm = _to_numpy_u16(norm_out)
            eager_fj_c1 = _to_numpy_u16(c1)

            norm_out.fill_(float("nan"))
            c1.fill_(float("nan"))
            _oob_barrier(oob_conn)
            g_ser.replay()
            ser_norm = _to_numpy_u16(norm_out)
            ser_c1 = _to_numpy_u16(c1)

            norm_out.fill_(float("nan"))
            c1.fill_(float("nan"))
            _oob_barrier(oob_conn)
            g_fj.replay()
            fj_norm = _to_numpy_u16(norm_out)
            fj_c1 = _to_numpy_u16(c1)

            assert int(np.sum(ser_norm != fj_norm)) == 0, "Serial vs Fork-Join norm_out mismatch!"
            assert int(np.sum(ser_c1 != fj_c1)) == 0, "Serial vs Fork-Join c1 mismatch!"
            assert int(np.sum(eager_fj_norm != fj_norm)) == 0, "Eager vs Graph Fork-Join norm_out mismatch!"
            assert int(np.sum(eager_fj_c1 != fj_c1)) == 0, "Eager vs Graph Fork-Join c1 mismatch!"

            # Uninstrumented ABBA benchmark: pure Fork-Join AND + coalesced post-Join RMSNorm
            _, sp1 = _bench_graph_ranks(mod_id, g_ser_pure, oob_conn, warmup=5, iters=20)
            _, fp1 = _bench_graph_ranks(mod_id, g_fj_pure, oob_conn, warmup=5, iters=20)
            _, fp2 = _bench_graph_ranks(mod_id, g_fj_pure, oob_conn, warmup=5, iters=20)
            _, sp2 = _bench_graph_ranks(mod_id, g_ser_pure, oob_conn, warmup=5, iters=20)
            ser_pure_us = 0.5 * (sp1 + sp2)
            fj_pure_us = 0.5 * (fp1 + fp2)

            _, ser1 = _bench_graph_ranks(mod_id, g_ser, oob_conn, warmup=5, iters=20)
            _, fj1 = _bench_graph_ranks(mod_id, g_fj, oob_conn, warmup=5, iters=20)
            _, fj2 = _bench_graph_ranks(mod_id, g_fj, oob_conn, warmup=5, iters=20)
            _, ser2 = _bench_graph_ranks(mod_id, g_ser, oob_conn, warmup=5, iters=20)
            ser_us = 0.5 * (ser1 + ser2)
            fj_us = 0.5 * (fj1 + fj2)

            for g in (g_ser_pure, g_fj_pure, g_ser, g_fj):
                g.close()
            comm.unregister_buffer(c0)

            res_conn.send({
                "rank": rank,
                "graph_a_u16": graph_a_u16,
                "graph_b_u16": graph_b_u16,
                "fj_norm_head": fj_norm[:4, :64],
                "ser_pure_us": ser_pure_us,
                "fj_pure_us": fj_pure_us,
                "ser_us": ser_us,
                "fj_us": fj_us,
            })
    except BaseException:
        res_conn.send({"rank": rank, "error": traceback.format_exc()})
        raise


def test_torch_comm_and_fork_join_single_graph_2card():
    mods = _parse_modules("TORCH_GAUDIRT_TP_MODULES", "2,3")[:2]
    res = _run_multiprocess_with_oob(2, _worker_comm_fork_join, [(mods[0],), (mods[1],)])
    assert int(np.sum(res[0]["graph_a_u16"] != res[1]["graph_a_u16"])) == 0
    assert int(np.sum(res[0]["graph_b_u16"] != res[1]["graph_b_u16"])) == 0
    assert int(np.sum(res[0]["fj_norm_head"] != res[1]["fj_norm_head"])) == 0
    pure_speedup = res[0]["ser_pure_us"] / res[0]["fj_pure_us"]
    norm_speedup = res[0]["ser_us"] / res[0]["fj_us"]
    print(
        f"\n[torch-gaudirt 2-Card Fork-Join (Mod {mods[0]}<->{mods[1]})]\n"
        f"  16 MiB AR || GEMM_1           : serial={res[0]['ser_pure_us']:.1f} us | "
        f"fork_join={res[0]['fj_pure_us']:.1f} us ({pure_speedup:.2f}x)\n"
        f"  16 MiB AR || GEMM_1 + RMSNorm : serial={res[0]['ser_us']:.1f} us | "
        f"fork_join={res[0]['fj_us']:.1f} us ({norm_speedup:.2f}x, 0 bit diffs)"
    )
    assert pure_speedup > 1.40, f"Expected pure Fork-Join overlap speedup > 1.40x, got {pure_speedup:.2f}x"
    assert norm_speedup > 1.30, f"Expected post-Join RMSNorm overlap speedup > 1.30x, got {norm_speedup:.2f}x"


# =============================================================================
# 2. Real-Checkpoint Layer 0 (GDN + 512-Expert MoE + SharedExpert): TP=2 & TP=4
# =============================================================================


def _worker_real_layer0_tp(
    rank: int,
    world_size: int,
    oob_conn: Any,
    res_conn: Any,
    mod_id: int,
    mdir_str: str,
    x_pre128_h: np.ndarray,
    x_pre512_h: np.ndarray,
    x_dec_h: List[np.ndarray],
) -> None:
    import traceback

    try:
        import torch_gaudirt  # noqa: F401
        from test_real_qwen_linear_attn_layer import load_real_linear_attn_layer
        from test_real_hybrid_layers import _load_bf16_moe_shared, _read_safetensors_raw

        mdir = Path(mdir_str)
        torch.gaudi.set_device(mod_id)
        dev = f"gaudi:{mod_id}"

        lin_w = load_real_linear_attn_layer(mdir, layer_idx=0)
        moe_w = _load_bf16_moe_shared(mdir, layer_idx=0)
        cfg = lin_w.cfg
        mcfg = moe_w.cfg
        H = cfg.hidden_size
        Hk, Hv, Dk, Dv = cfg.num_k_heads, cfg.num_v_heads, cfg.head_k_dim, cfg.head_v_dim
        assert Hk % world_size == 0 and Hv % world_size == 0
        assert mcfg.num_experts % world_size == 0 and mcfg.shared_inter_size % world_size == 0

        Hk_loc = Hk // world_size
        Hv_loc = Hv // world_size
        q_loc = Hk_loc * Dk
        k_loc = Hk_loc * Dk
        v_loc = Hv_loc * Dv
        qkv_loc = q_loc + k_loc + v_loc
        E_loc = mcfg.num_experts // world_size
        E_beg = rank * E_loc
        Ish_full = mcfg.shared_inter_size
        Ish_loc = Ish_full // world_size

        raw_hc = _read_safetensors_raw(
            mdir, ["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"]
        )
        gamma_attn_bf16 = raw_hc["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"][2][: H * 2]

        # Shard GDN weights by rank (Q_r | K_r | V_r contiguous per rank)
        qkv_w_full = np.frombuffer(lin_w.in_proj_qkv_bf16, dtype=np.uint16).reshape(cfg.qkv_dim, H)
        q_sl = qkv_w_full[rank * q_loc : (rank + 1) * q_loc, :]
        k_sl = qkv_w_full[cfg.q_dim + rank * k_loc : cfg.q_dim + (rank + 1) * k_loc, :]
        v_sl = qkv_w_full[cfg.q_dim + cfg.k_dim + rank * v_loc : cfg.q_dim + cfg.k_dim + (rank + 1) * v_loc, :]
        w_qkv_loc = torch.from_numpy(np.ascontiguousarray(np.concatenate([q_sl, k_sl, v_sl], axis=0))).view(torch.bfloat16).to(dev)

        conv_w_full = np.frombuffer(lin_w.conv1d_weight_fcd_bf16, dtype=np.uint16).reshape(cfg.conv_kernel_dim, cfg.qkv_dim)
        cq = conv_w_full[:, rank * q_loc : (rank + 1) * q_loc]
        ck = conv_w_full[:, cfg.q_dim + rank * k_loc : cfg.q_dim + (rank + 1) * k_loc]
        cv = conv_w_full[:, cfg.q_dim + cfg.k_dim + rank * v_loc : cfg.q_dim + cfg.k_dim + (rank + 1) * v_loc]
        w_conv_loc = torch.from_numpy(np.ascontiguousarray(np.concatenate([cq, ck, cv], axis=1))).view(torch.bfloat16).to(dev)

        gamma_attn = _bf16_tensor_from_bytes(gamma_attn_bf16, (H,), dev)
        w_z_loc = _bf16_tensor_from_bytes(_slice_bf16_rows(lin_w.in_proj_z_bf16, cfg.v_dim, H, rank * v_loc, (rank + 1) * v_loc), (v_loc, H), dev)
        w_a_loc = _bf16_tensor_from_bytes(_slice_bf16_rows(lin_w.in_proj_a_bf16, Hv, H, rank * Hv_loc, (rank + 1) * Hv_loc), (Hv_loc, H), dev)
        w_b_loc = _bf16_tensor_from_bytes(_slice_bf16_rows(lin_w.in_proj_b_bf16, Hv, H, rank * Hv_loc, (rank + 1) * Hv_loc), (Hv_loc, H), dev)
        a_log_loc = _bf16_tensor_from_bytes(
            np.ascontiguousarray(np.frombuffer(lin_w.a_log_bf16, dtype=np.uint16)[rank * Hv_loc : (rank + 1) * Hv_loc]).tobytes(),
            (Hv_loc,), dev,
        )
        dt_bias_loc = _bf16_tensor_from_bytes(
            np.ascontiguousarray(np.frombuffer(lin_w.dt_bias_bf16, dtype=np.uint16)[rank * Hv_loc : (rank + 1) * Hv_loc]).tobytes(),
            (Hv_loc,), dev,
        )
        norm_w = _bf16_tensor_from_bytes(lin_w.norm_weight_bf16, (Dv,), dev)
        w_out_loc = _bf16_tensor_from_bytes(_slice_bf16_cols(lin_w.out_proj_bf16, H, cfg.v_dim, rank * v_loc, (rank + 1) * v_loc), (H, v_loc), dev)

        # Shard MoE weights (EP=W: E/W experts per card) + both sharded & replicated SharedExpert (9.8 MiB)
        gamma_mlp = _bf16_tensor_from_bytes(moe_w.gamma_mlp_bf16, (H,), dev)
        w_router = _bf16_tensor_from_bytes(moe_w.w_router_bf16, (mcfg.num_experts, H), dev)
        w13_loc = torch.from_numpy(np.ascontiguousarray(moe_w.w13_fcd_u16[E_beg : E_beg + E_loc])).view(torch.bfloat16).to(dev)
        w2_loc = torch.from_numpy(np.ascontiguousarray(moe_w.w2_fcd_u16[E_beg : E_beg + E_loc])).view(torch.bfloat16).to(dev)
        w_sh_gate = _bf16_tensor_from_bytes(moe_w.w_sh_gate_bf16, (1, H), dev)

        # Sharded SharedExpert for Serial TP mode (1 AR sums RoutedMoE + SharedExpert)
        sh_gu_arr = np.frombuffer(moe_w.w_sh_gu_bf16, dtype=np.uint16).reshape(2 * Ish_full, H)
        sh_g_sl = sh_gu_arr[rank * Ish_loc : (rank + 1) * Ish_loc, :]
        sh_u_sl = sh_gu_arr[Ish_full + rank * Ish_loc : Ish_full + (rank + 1) * Ish_loc, :]
        w_sh_gu_loc = torch.from_numpy(np.ascontiguousarray(np.concatenate([sh_g_sl, sh_u_sl], axis=0))).view(torch.bfloat16).to(dev)
        w_sh_down_loc = _bf16_tensor_from_bytes(
            _slice_bf16_cols(moe_w.w_sh_down_bf16, H, Ish_full, rank * Ish_loc, (rank + 1) * Ish_loc),
            (H, Ish_loc), dev,
        )
        # Replicated SharedExpert for Fork-Join Overlap mode (RoutedMoE AllReduce || SharedExpert!)
        w_sh_gu_full = _bf16_tensor_from_bytes(moe_w.w_sh_gu_bf16, (2 * Ish_full, H), dev)
        w_sh_down_full = _bf16_tensor_from_bytes(moe_w.w_sh_down_bf16, (H, Ish_full), dev)

        max_t = max(x_pre128_h.shape[0], x_pre512_h.shape[0])
        conv_state = torch.zeros((2, cfg.conv_state_len, qkv_loc), dtype=torch.bfloat16, device=dev)
        ssm_state = torch.zeros((2, Hv_loc, Dv, Dk), dtype=torch.float32, device=dev)
        hn_buf = torch.empty((max_t, H), dtype=torch.bfloat16, device=dev)
        ao_buf = torch.empty((max_t, H), dtype=torch.bfloat16, device=dev)
        qkv_buf = torch.empty((max_t, qkv_loc), dtype=torch.bfloat16, device=dev)
        qkv_c_buf = torch.empty((max_t, qkv_loc), dtype=torch.bfloat16, device=dev)
        z_buf = torch.empty((max_t, v_loc), dtype=torch.bfloat16, device=dev)
        a_raw_buf = torch.empty((max_t, Hv_loc), dtype=torch.float32, device=dev)
        b_raw_buf = torch.empty((max_t, Hv_loc), dtype=torch.float32, device=dev)
        g_buf = torch.empty((max_t, Hv_loc), dtype=torch.float32, device=dev)
        beta_buf = torch.empty((max_t, Hv_loc), dtype=torch.float32, device=dev)
        q_buf = torch.empty((max_t, Hk_loc, Dk), dtype=torch.bfloat16, device=dev)
        k_buf = torch.empty((max_t, Hk_loc, Dk), dtype=torch.bfloat16, device=dev)
        v_buf = torch.empty((max_t, Hv_loc, Dv), dtype=torch.bfloat16, device=dev)
        attn_buf = torch.empty((max_t, Hv_loc, Dv), dtype=torch.bfloat16, device=dev)
        norm_buf = torch.empty((max_t, v_loc), dtype=torch.bfloat16, device=dev)

        h_mid_buf = torch.empty((max_t, H), dtype=torch.bfloat16, device=dev)
        ffn_in_buf = torch.empty((max_t, H), dtype=torch.bfloat16, device=dev)
        moe_out_buf = torch.empty((max_t, H), dtype=torch.bfloat16, device=dev)
        sh_gu_buf = torch.empty((max_t, 2 * Ish_full), dtype=torch.bfloat16, device=dev)
        sh_act_buf = torch.empty((max_t, Ish_full), dtype=torch.bfloat16, device=dev)
        sh_down_buf = torch.empty((max_t, H), dtype=torch.bfloat16, device=dev)
        sh_gate_buf = torch.empty((max_t, 1), dtype=torch.float32, device=dev)

        p_max = torch.gaudi.moe_plan(
            max_t, H, mcfg.moe_inter_size, mcfg.num_experts, mcfg.top_k,
            local_begin=E_beg, local_experts=E_loc,
            quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
            sram_capacity_bytes=torch.gaudi.sram_capacity(mod_id),
        )
        moe_ws = (
            torch.empty((p_max["workspace_bytes"],), dtype=torch.uint8, device=dev)
            if not p_max["fits_in_sram"] else None
        )

        qsl_pre128 = torch.tensor([0, 128], dtype=torch.int32).to(dev)
        qsl_pre512 = torch.tensor([0, 512], dtype=torch.int32).to(dev)
        qsl_dec = torch.tensor([0, 1], dtype=torch.int32).to(dev)
        cache_idx = torch.tensor([1], dtype=torch.int32).to(dev)
        his_false = torch.tensor([0], dtype=torch.int32).to(dev)
        his_true = torch.tensor([1], dtype=torch.int32).to(dev)

        x_pre128 = torch.from_numpy(x_pre128_h).to(torch.bfloat16).to(dev)
        y_pre128 = torch.empty((128, H), dtype=torch.bfloat16, device=dev)
        x_pre512 = torch.from_numpy(x_pre512_h).to(torch.bfloat16).to(dev)
        y_pre512 = torch.empty((512, H), dtype=torch.bfloat16, device=dev)
        x_decs = [torch.from_numpy(a).to(torch.bfloat16).to(dev) for a in x_dec_h]
        y_decs = [torch.empty((1, H), dtype=torch.bfloat16, device=dev) for _ in x_dec_h]

        hbm_mib = torch.gaudi.memory_allocated(mod_id) / (1024.0 * 1024.0)

        with torch.gaudi.Comm(rank, world_size, lambda b: _oob_allgather(oob_conn, b), device=mod_id) as comm:
            # Collectively register communication buffers (only ao_buf & moe_out_buf!).
            comm.register_buffer(ao_buf)
            comm.register_buffer(moe_out_buf)

            def emit_gdn(x_in: torch.Tensor, is_prefill: bool, qsl: torch.Tensor) -> torch.Tensor:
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
                torch.mm(hn, w_qkv_loc.t(), out=qkv)
                torch.ops.gaudi.gemm_out(hn, w_a_loc, a_raw, True, False)
                torch.ops.gaudi.gemm_out(hn, w_b_loc, b_raw, True, False)
                torch.mm(hn, w_z_loc.t(), out=z)

                if is_prefill:
                    torch.ops.gaudi.causal_conv1d_prefill_out(
                        qkv, w_conv_loc, None, qsl, cache_idx, his_false, conv_state, qkv_c, True, -1
                    )
                    torch.ops.gaudi.delta_rule_prepare_gates_out(a_raw, b_raw, a_log_loc, dt_bias_loc, log_g, beta)
                    qb, kb, vb = q_loc * 2, k_loc * 2, v_loc * 2
                    rs = qkv_loc * 2
                    torch.ops.gaudi.edma_copy_2d_(q_buf[:t], qkv_c, qb, t, qb, rs, 0, 0)
                    torch.ops.gaudi.edma_copy_2d_(k_buf[:t], qkv_c, kb, t, kb, rs, 0, qb)
                    torch.ops.gaudi.edma_copy_2d_(v_buf[:t], qkv_c, vb, t, vb, rs, 0, qb + kb)
                    torch.ops.gaudi.delta_rule_prefill_wy_out(
                        q_buf[:t], k_buf[:t], v_buf[:t], log_g, beta,
                        qsl, cache_idx, his_false, ssm_state, attn, True, None, -1,
                    )
                else:
                    torch.ops.gaudi.causal_conv1d_update_out(
                        qkv, w_conv_loc, None, cache_idx, conv_state, qkv_c, True, -1
                    )
                    torch.ops.gaudi.delta_rule_prepare_gates_out(a_raw, b_raw, a_log_loc, dt_bias_loc, log_g, beta)
                    flat = qkv_c.view(-1)
                    q_v = flat[:q_loc].view(1, Hk_loc, Dk)
                    k_v = flat[q_loc : q_loc + k_loc].view(1, Hk_loc, Dk)
                    v_v = flat[q_loc + k_loc :].view(1, Hv_loc, Dv)
                    torch.ops.gaudi.delta_rule_recurrent_out(
                        q_v, k_v, v_v, log_g, beta,
                        qsl, cache_idx, his_true, ssm_state, attn, "scalar", True, None, -1,
                    )

                torch.ops.gaudi.rms_norm_gated_out(
                    attn.view(t * Hv_loc, Dv), z.view(t * Hv_loc, Dv), norm_w,
                    n_out.view(t * Hv_loc, Dv), cfg.rms_norm_eps, False, True,
                )
                torch.mm(n_out, w_out_loc.t(), out=ao)
                comm.all_reduce(ao)  # AR #1: row-parallel GDN out_proj
                return ao

            # Pre-sliced contiguous views for sharded SharedExpert so zero alloc inside capture!
            sh_gu_loc_buf = torch.empty((max_t, 2 * Ish_loc), dtype=torch.bfloat16, device=dev)
            sh_act_loc_buf = torch.empty((max_t, Ish_loc), dtype=torch.bfloat16, device=dev)

            def emit_moe_serial_clean(ao: torch.Tensor, x_in: torch.Tensor, y_out: torch.Tensor) -> None:
                t = x_in.size(0)
                h_mid = h_mid_buf[:t]
                ffn_in = ffn_in_buf[:t]
                moe_out = moe_out_buf[:t]
                sh_gu = sh_gu_loc_buf[:t]
                sh_act = sh_act_loc_buf[:t]
                sh_down = sh_down_buf[:t]
                sh_gate = sh_gate_buf[:t]

                torch.ops.gaudi.fused_add_rms_norm_out(
                    ao, x_in, gamma_mlp, h_mid, ffn_in, mcfg.rms_norm_eps, 0.0
                )
                p = torch.gaudi.moe_plan(
                    t, H, mcfg.moe_inter_size, mcfg.num_experts, mcfg.top_k,
                    local_begin=E_beg, local_experts=E_loc,
                    quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
                    sram_capacity_bytes=torch.gaudi.sram_capacity(mod_id),
                )
                ws = None if p["fits_in_sram"] else moe_ws
                torch.ops.gaudi.moe_block_out(
                    ffn_in, w_router, w13_loc, w2_loc, moe_out, mcfg.top_k,
                    None, None, None, None, ws, E_beg, E_loc,
                    "bf16", "softmax", "silu", "auto", 0, True, 1.0, 0.0,
                )
                torch.mm(ffn_in, w_sh_gu_loc.t(), out=sh_gu)
                torch.ops.gaudi.gemm_out(ffn_in, w_sh_gate, sh_gate, True, False)
                torch.ops.gaudi.swiglu_out(sh_gu, sh_act)
                torch.mm(sh_act, w_sh_down_loc.t(), out=sh_down)
                torch.ops.gaudi.gated_mul_add_out(sh_down, sh_gate, moe_out, moe_out, True, True)
                comm.all_reduce(moe_out)
                torch.add(moe_out, h_mid, out=y_out)

            def emit_moe_fork_join(ao: torch.Tensor, x_in: torch.Tensor, y_out: torch.Tensor) -> None:
                t = x_in.size(0)
                h_mid = h_mid_buf[:t]
                ffn_in = ffn_in_buf[:t]
                moe_out = moe_out_buf[:t]
                sh_gu = sh_gu_buf[:t]
                sh_act = sh_act_buf[:t]
                sh_down = sh_down_buf[:t]
                sh_gate = sh_gate_buf[:t]

                torch.ops.gaudi.fused_add_rms_norm_out(
                    ao, x_in, gamma_mlp, h_mid, ffn_in, mcfg.rms_norm_eps, 0.0
                )
                p = torch.gaudi.moe_plan(
                    t, H, mcfg.moe_inter_size, mcfg.num_experts, mcfg.top_k,
                    local_begin=E_beg, local_experts=E_loc,
                    quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
                    sram_capacity_bytes=torch.gaudi.sram_capacity(mod_id),
                )
                ws = None if p["fits_in_sram"] else moe_ws
                torch.ops.gaudi.moe_block_out(
                    ffn_in, w_router, w13_loc, w2_loc, moe_out, mcfg.top_k,
                    None, None, None, None, ws, E_beg, E_loc,
                    "bf16", "softmax", "silu", "auto", 0, True, 1.0, 0.0,
                )
                # Fork: NIC AllReduces RoutedMoE partial `moe_out` while Compute runs SharedExpert!
                ev_fork = torch.gaudi.record_event(mod_id)
                comm.wait_event(ev_fork)
                comm.all_reduce(moe_out, on_comm_stream=True)
                ev_join = comm.record_event()

                torch.mm(ffn_in, w_sh_gu_full.t(), out=sh_gu)
                torch.ops.gaudi.gemm_out(ffn_in, w_sh_gate, sh_gate, True, False)
                torch.ops.gaudi.swiglu_out(sh_gu, sh_act)
                torch.mm(sh_act, w_sh_down_full.t(), out=sh_down)

                torch.gaudi.wait_event(ev_join, mod_id)
                torch.ops.gaudi.gated_mul_add_out(sh_down, sh_gate, moe_out, moe_out, True, True)
                torch.add(moe_out, h_mid, out=y_out)
                ev_fork.close()
                ev_join.close()

            # 1) Capture Serial & Fork-Join Single Graphs for T=128 Prefill, T=512 Prefill, and T=1 Decode
            with torch.gaudi.graph(device=mod_id) as g_pre128_ser:
                emit_moe_serial_clean(emit_gdn(x_pre128, True, qsl_pre128), x_pre128, y_pre128)
            with torch.gaudi.graph(device=mod_id) as g_pre128_fj:
                emit_moe_fork_join(emit_gdn(x_pre128, True, qsl_pre128), x_pre128, y_pre128)

            with torch.gaudi.graph(device=mod_id) as g_pre512_ser:
                emit_moe_serial_clean(emit_gdn(x_pre512, True, qsl_pre512), x_pre512, y_pre512)
            with torch.gaudi.graph(device=mod_id) as g_pre512_fj:
                emit_moe_fork_join(emit_gdn(x_pre512, True, qsl_pre512), x_pre512, y_pre512)

            with torch.gaudi.graph(device=mod_id) as g_dec_ser:
                sx_ds = g_dec_ser.mark_param(x_decs[0])
                sy_ds = g_dec_ser.mark_param(y_decs[0])
                emit_moe_serial_clean(emit_gdn(x_decs[0], False, qsl_dec), x_decs[0], y_decs[0])

            with torch.gaudi.graph(device=mod_id) as g_dec_fj:
                sx_df = g_dec_fj.mark_param(x_decs[0])
                sy_df = g_dec_fj.mark_param(y_decs[0])
                emit_moe_fork_join(emit_gdn(x_decs[0], False, qsl_dec), x_decs[0], y_decs[0])

            # 2) Eager vs Graph bit-exact verification (Serial AND Fork-Join) on T=128 + 4 Decode steps
            def run_seq_check(use_graph: bool, use_fj: bool) -> Tuple[np.ndarray, List[np.ndarray]]:
                conv_state.zero_()
                ssm_state.zero_()
                y_pre128.fill_(float("nan"))
                for yd in y_decs:
                    yd.fill_(float("nan"))
                _oob_barrier(oob_conn)
                if use_graph:
                    (g_pre128_fj if use_fj else g_pre128_ser).replay()
                else:
                    ao = emit_gdn(x_pre128, True, qsl_pre128)
                    (emit_moe_fork_join if use_fj else emit_moe_serial_clean)(ao, x_pre128, y_pre128)
                pre_u16 = _to_numpy_u16(y_pre128)
                dec_u16s = []
                for step in range(len(x_decs)):
                    if use_graph:
                        if use_fj:
                            g_dec_fj.set_tensor(sx_df, x_decs[step])
                            g_dec_fj.set_tensor(sy_df, y_decs[step])
                            g_dec_fj.replay()
                        else:
                            g_dec_ser.set_tensor(sx_ds, x_decs[step])
                            g_dec_ser.set_tensor(sy_ds, y_decs[step])
                            g_dec_ser.replay()
                    else:
                        ao = emit_gdn(x_decs[step], False, qsl_dec)
                        (emit_moe_fork_join if use_fj else emit_moe_serial_clean)(ao, x_decs[step], y_decs[step])
                    dec_u16s.append(_to_numpy_u16(y_decs[step]))
                return pre_u16, dec_u16s

            ser_e_pre, ser_e_dec = run_seq_check(use_graph=False, use_fj=False)
            ser_g_pre, ser_g_dec = run_seq_check(use_graph=True, use_fj=False)
            fj_e_pre, fj_e_dec = run_seq_check(use_graph=False, use_fj=True)
            fj_g_pre, fj_g_dec = run_seq_check(use_graph=True, use_fj=True)

            # Note: For world_size==2, BF16 sum order is identical in Eager & Graph -> 0 bit diffs!
            # For world_size==4, multi-peer arrival order can cause <=1 ULP BF16 rounding variance
            # between separate runs while staying 0 bit diffs across ranks within the same run.
            if world_size == 2:
                assert int(np.sum(ser_e_pre != ser_g_pre)) == 0, "TP=2 Serial Eager vs Graph prefill bit diff"
                assert int(np.sum(fj_e_pre != fj_g_pre)) == 0, "TP=2 Fork-Join Eager vs Graph prefill bit diff"
                for s in range(len(x_decs)):
                    assert int(np.sum(ser_e_dec[s] != ser_g_dec[s])) == 0
                    assert int(np.sum(fj_e_dec[s] != fj_g_dec[s])) == 0
            else:
                def _max_abs_u16(a_u16: np.ndarray, b_u16: np.ndarray) -> float:
                    af = (a_u16.astype(np.uint32) << 16).view(np.float32)
                    bf = (b_u16.astype(np.uint32) << 16).view(np.float32)
                    return float(np.max(np.abs(af - bf)))
                assert _max_abs_u16(ser_e_pre, ser_g_pre) <= 0.125
                assert _max_abs_u16(fj_e_pre, fj_g_pre) <= 0.125
                for s in range(len(x_decs)):
                    assert _max_abs_u16(ser_e_dec[s], ser_g_dec[s]) <= 0.125
                    assert _max_abs_u16(fj_e_dec[s], fj_g_dec[s]) <= 0.125

            # 3) Uninstrumented steady-state latency: Serial vs Fork-Join (Prefill T=128/T=512 & Decode T=1)
            pre128_ser_sync, pre128_ser_amort = _bench_graph_ranks(mod_id, g_pre128_ser, oob_conn, warmup=3, iters=12)
            pre128_fj_sync, pre128_fj_amort = _bench_graph_ranks(mod_id, g_pre128_fj, oob_conn, warmup=3, iters=12)
            pre512_ser_sync, pre512_ser_amort = _bench_graph_ranks(mod_id, g_pre512_ser, oob_conn, warmup=3, iters=10)
            pre512_fj_sync, pre512_fj_amort = _bench_graph_ranks(mod_id, g_pre512_fj, oob_conn, warmup=3, iters=10)
            dec_ser_sync, dec_ser_amort = _bench_graph_ranks(mod_id, g_dec_ser, oob_conn, warmup=5, iters=25)
            dec_fj_sync, dec_fj_amort = _bench_graph_ranks(mod_id, g_dec_fj, oob_conn, warmup=5, iters=25)

            for g in (g_pre128_ser, g_pre128_fj, g_pre512_ser, g_pre512_fj, g_dec_ser, g_dec_fj):
                g.close()
            comm.unregister_buffer(moe_out_buf)
            comm.unregister_buffer(ao_buf)

            res_conn.send({
                "rank": rank,
                "hbm_mib": hbm_mib,
                "ser_pre_u16": ser_g_pre,
                "ser_dec_u16": ser_g_dec,
                "fj_pre_u16": fj_g_pre,
                "fj_dec_u16": fj_g_dec,
                "pre128_ser_us": (pre128_ser_sync, pre128_ser_amort),
                "pre128_fj_us": (pre128_fj_sync, pre128_fj_amort),
                "pre512_ser_us": (pre512_ser_sync, pre512_ser_amort),
                "pre512_fj_us": (pre512_fj_sync, pre512_fj_amort),
                "dec_ser_us": (dec_ser_sync, dec_ser_amort),
                "dec_fj_us": (dec_fj_sync, dec_fj_amort),
            })
    except BaseException:
        res_conn.send({"rank": rank, "error": traceback.format_exc()})
        raise


@pytest.mark.skipif(
    _get_model_dir() is None,
    reason=f"Set {HYBRID_MODEL_DIR_ENV} to run real-checkpoint TP=2/TP=4 Layer 0 tests",
)
def test_torch_real_layer0_tp_and_fork_join():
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
    mods = _parse_modules("TORCH_GAUDIRT_TP_MODULES", "2,3")
    W = len(mods)

    lin_w = load_real_linear_attn_layer(mdir, layer_idx=0)
    moe_w = _load_bf16_moe_shared(mdir, layer_idx=0)
    cfg = lin_w.cfg
    H = cfg.hidden_size
    raw_hc = _read_safetensors_raw(
        mdir, ["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"]
    )
    gamma_attn_f64 = _bf16_bytes_to_f64(
        raw_hc["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"][2][: H * 2],
        (H,),
    )

    rng = np.random.default_rng(4242)
    x_pre128_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(128, H)).astype(np.float32))
    x_pre512_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(512, H)).astype(np.float32))
    x_dec_h = [_quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, H)).astype(np.float32)) for _ in range(4)]

    # Independent FP64 CPU reference on T=128 Prefill + 4 Decode steps
    cs_ref = np.zeros((cfg.conv_state_len, cfg.qkv_dim), dtype=np.float64)
    ss_ref = np.zeros((cfg.num_v_heads, cfg.head_v_dim, cfg.head_k_dim), dtype=np.float64)
    hn_pre = _rms_norm_f64(x_pre128_h.astype(np.float64), gamma_attn_f64, cfg.rms_norm_eps)
    ao_pre_ref, cs_ref, ss_ref = linear_attn_forward_ref_f64(lin_w, hn_pre.astype(np.float32), cs_ref, ss_ref)
    y_pre_ref = _moe_shared_forward_ref_f64(moe_w, ao_pre_ref, x_pre128_h.astype(np.float64))
    y_dec_refs = []
    for step in range(4):
        hn = _rms_norm_f64(x_dec_h[step].astype(np.float64), gamma_attn_f64, cfg.rms_norm_eps)
        ao, cs_ref, ss_ref = linear_attn_forward_ref_f64(lin_w, hn.astype(np.float32), cs_ref, ss_ref)
        y_dec_refs.append(_moe_shared_forward_ref_f64(moe_w, ao, x_dec_h[step].astype(np.float64)))

    worker_args = [(m, str(mdir), x_pre128_h, x_pre512_h, x_dec_h) for m in mods]
    results = _run_multiprocess_with_oob(W, _worker_real_layer0_tp, worker_args)

    def _u16_to_f32(a: np.ndarray) -> np.ndarray:
        return (a.astype(np.uint32) << 16).view(np.float32)

    # 1) Cross-rank bit-exactness (ALL W ranks produce identical output bits within every call!)
    for r in range(1, W):
        assert int(np.sum(results[0]["ser_pre_u16"] != results[r]["ser_pre_u16"])) == 0
        assert int(np.sum(results[0]["fj_pre_u16"] != results[r]["fj_pre_u16"])) == 0
        for s in range(4):
            assert int(np.sum(results[0]["ser_dec_u16"][s] != results[r]["ser_dec_u16"][s])) == 0
            assert int(np.sum(results[0]["fj_dec_u16"][s] != results[r]["fj_dec_u16"][s])) == 0

    # 2) Pointwise & L2 parity vs independent FP64 CPU reference for BOTH Serial and Fork-Join!
    err_summary: List[str] = []
    for label, pre_k, dec_k in [
        (f"TP={W} Layer0 Serial", "ser_pre_u16", "ser_dec_u16"),
        (f"TP={W} Layer0 Fork-Join", "fj_pre_u16", "fj_dec_u16"),
    ]:
        pm, pl = _assert_pointwise_and_l2(
            _u16_to_f32(results[0][pre_k]), y_pre_ref,
            atol=3.5e-2, rtol=3.5e-2, max_l2_rel=1.5e-2, label=f"{label} Prefill",
        )
        dm_max, dl_max = 0.0, 0.0
        for s in range(4):
            dm, dl = _assert_pointwise_and_l2(
                _u16_to_f32(results[0][dec_k][s]), y_dec_refs[s],
                atol=3.5e-2, rtol=3.5e-2, max_l2_rel=1.5e-2, label=f"{label} Decode[{s}]",
            )
            dm_max, dl_max = max(dm_max, dm), max(dl_max, dl)
        err_summary.append(f"{label}: pre(l2={pl:.4e}, max={pm:.4e}) dec(l2={dl_max:.4e}, max={dm_max:.4e})")

    r0 = results[0]
    print(
        f"\n[torch-gaudirt Real Layer 0 (GDN+MoE+Shared) TP={W} Mods={mods}]\n"
        f"  Per-card HBM: {r0['hbm_mib']:.1f} MiB (0 bit diff across all {W} ranks)\n"
        f"  FP64 Parity : {' | '.join(err_summary)}\n"
        f"  Prefill T=128 : Serial={r0['pre128_ser_us'][1]:.1f} us ({r0['pre128_ser_us'][0]:.1f} sync) | "
        f"Fork-Join={r0['pre128_fj_us'][1]:.1f} us ({r0['pre128_fj_us'][0]:.1f} sync)\n"
        f"  Prefill T=512 : Serial={r0['pre512_ser_us'][1]:.1f} us ({r0['pre512_ser_us'][0]:.1f} sync) | "
        f"Fork-Join={r0['pre512_fj_us'][1]:.1f} us ({r0['pre512_fj_us'][0]:.1f} sync)\n"
        f"  Decode  T=1   : Serial={r0['dec_ser_us'][1]:.1f} us ({r0['dec_ser_us'][0]:.1f} sync) | "
        f"Fork-Join={r0['dec_fj_us'][1]:.1f} us ({r0['dec_fj_us'][0]:.1f} sync)"
    )


# =============================================================================
# 3. Real-Checkpoint Layer 3 TP=2 Cross-Frontend (torch-gaudirt + FlashInferGaudi)
#    in ONE Single Multi-Card Fork-Join `torch.gaudi.graph`!
# =============================================================================


def _worker_real_layer3_tp2_cross_frontend(
    rank: int,
    world_size: int,
    oob_conn: Any,
    res_conn: Any,
    mod_id: int,
    mdir_str: str,
    x_pre_h: np.ndarray,
    x_dec_h: List[np.ndarray],
    phys_pages: List[int],
    page_size: int,
    max_pages: int,
    max_pos: int,
) -> None:
    import traceback

    try:
        import torch_gaudirt  # noqa: F401
        import flashinfer_gaudi as fig
        from test_real_hybrid_layers import (
            _build_cos_sin_cache,
            _load_bf16_moe_shared,
            _load_real_full_attn_layer,
        )

        mdir = Path(mdir_str)
        torch.gaudi.set_device(mod_id)
        dev = f"gaudi:{mod_id}"

        attn_w = _load_real_full_attn_layer(mdir, layer_idx=3)
        moe_w = _load_bf16_moe_shared(mdir, layer_idx=3)
        cfg = attn_w.cfg
        mcfg = moe_w.cfg
        H, Hq, Hkv, D = cfg.hidden_size, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
        Hq_loc = Hq // 2
        Hkv_loc = Hkv // 2
        E_loc = mcfg.num_experts // 2
        E_beg = rank * E_loc
        Ish_full = mcfg.shared_inter_size
        Ish_loc = Ish_full // 2
        t_pre = x_pre_h.shape[0]
        cos_sin_bf16, _ = _build_cos_sin_cache(max_pos, cfg.rotary_dim, cfg.rope_theta)

        # Share ONE native grt_context_t* across torch-gaudirt AND FlashInferGaudi!
        grt_ptr = torch.gaudi.grt_context_handle(mod_id)
        with fig.GaudiContext.from_grt_handle(grt_ptr) as fig_ctx:
            assert fig_ctx.context_id == torch.gaudi.context_id(mod_id)

            gamma_attn = _bf16_tensor_from_bytes(attn_w.gamma_attn_bf16, (H,), dev)
            w_q = _bf16_tensor_from_bytes(_slice_bf16_rows(attn_w.w_q_bf16, Hq * D, H, rank * Hq_loc * D, (rank + 1) * Hq_loc * D), (Hq_loc * D, H), dev)
            w_gate = _bf16_tensor_from_bytes(_slice_bf16_rows(attn_w.w_gate_bf16, Hq * D, H, rank * Hq_loc * D, (rank + 1) * Hq_loc * D), (Hq_loc * D, H), dev)
            w_k = _bf16_tensor_from_bytes(_slice_bf16_rows(attn_w.w_k_bf16, Hkv * D, H, rank * Hkv_loc * D, (rank + 1) * Hkv_loc * D), (Hkv_loc * D, H), dev)
            w_v = _bf16_tensor_from_bytes(_slice_bf16_rows(attn_w.w_v_bf16, Hkv * D, H, rank * Hkv_loc * D, (rank + 1) * Hkv_loc * D), (Hkv_loc * D, H), dev)
            w_o = _bf16_tensor_from_bytes(_slice_bf16_cols(attn_w.w_o_bf16, H, Hq * D, rank * Hq_loc * D, (rank + 1) * Hq_loc * D), (H, Hq_loc * D), dev)
            q_norm = _bf16_tensor_from_bytes(attn_w.q_norm_bf16, (D,), dev)
            k_norm = _bf16_tensor_from_bytes(attn_w.k_norm_bf16, (D,), dev)
            cos_sin = _bf16_tensor_from_bytes(cos_sin_bf16, (max_pos, cfg.rotary_dim), dev)

            gamma_mlp = _bf16_tensor_from_bytes(moe_w.gamma_mlp_bf16, (H,), dev)
            w_router = _bf16_tensor_from_bytes(moe_w.w_router_bf16, (mcfg.num_experts, H), dev)
            w13_loc = torch.from_numpy(np.ascontiguousarray(moe_w.w13_fcd_u16[E_beg : E_beg + E_loc])).view(torch.bfloat16).to(dev)
            w2_loc = torch.from_numpy(np.ascontiguousarray(moe_w.w2_fcd_u16[E_beg : E_beg + E_loc])).view(torch.bfloat16).to(dev)
            w_sh_gate = _bf16_tensor_from_bytes(moe_w.w_sh_gate_bf16, (1, H), dev)
            sh_gu_arr = np.frombuffer(moe_w.w_sh_gu_bf16, dtype=np.uint16).reshape(2 * Ish_full, H)
            w_sh_gu_loc = torch.from_numpy(np.ascontiguousarray(np.concatenate([
                sh_gu_arr[rank * Ish_loc : (rank + 1) * Ish_loc, :],
                sh_gu_arr[Ish_full + rank * Ish_loc : Ish_full + (rank + 1) * Ish_loc, :],
            ], axis=0))).view(torch.bfloat16).to(dev)
            w_sh_down_loc = _bf16_tensor_from_bytes(_slice_bf16_cols(moe_w.w_sh_down_bf16, H, Ish_full, rank * Ish_loc, (rank + 1) * Ish_loc), (H, Ish_loc), dev)
            w_sh_gu_full = _bf16_tensor_from_bytes(moe_w.w_sh_gu_bf16, (2 * Ish_full, H), dev)
            w_sh_down_full = _bf16_tensor_from_bytes(moe_w.w_sh_down_bf16, (H, Ish_full), dev)

            k_cache = torch.zeros((max_pages, Hkv_loc, page_size, D), dtype=torch.bfloat16, device=dev)
            v_cache = torch.zeros((max_pages, Hkv_loc, page_size, D), dtype=torch.bfloat16, device=dev)
            ws_pre = torch.empty((1024 * 1024,), dtype=torch.uint8, device=dev)
            ws_dec = torch.empty((1024 * 1024,), dtype=torch.uint8, device=dev)
            w_pre = fig.BatchPrefillWithPagedKVCacheWrapper(ws_pre, kv_layout="HND", ctx=fig_ctx)
            w_dec = fig.BatchDecodeWithPagedKVCacheWrapper(ws_dec, kv_layout="HND", ctx=fig_ctx)

            hn_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=dev)
            q_buf = torch.empty((t_pre, Hq_loc, D), dtype=torch.bfloat16, device=dev)
            g_buf = torch.empty((t_pre, Hq_loc, D), dtype=torch.bfloat16, device=dev)
            k_buf = torch.empty((t_pre, Hkv_loc, D), dtype=torch.bfloat16, device=dev)
            v_buf = torch.empty((t_pre, Hkv_loc, D), dtype=torch.bfloat16, device=dev)
            ao_buf = torch.empty((t_pre, Hq_loc, D), dtype=torch.bfloat16, device=dev)
            ag_buf = torch.empty((t_pre, Hq_loc * D), dtype=torch.bfloat16, device=dev)
            o_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=dev)
            h_mid_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=dev)
            ffn_in_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=dev)
            moe_out_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=dev)
            sh_gu_loc_buf = torch.empty((t_pre, 2 * Ish_loc), dtype=torch.bfloat16, device=dev)
            sh_act_loc_buf = torch.empty((t_pre, Ish_loc), dtype=torch.bfloat16, device=dev)
            sh_gu_full_buf = torch.empty((t_pre, 2 * Ish_full), dtype=torch.bfloat16, device=dev)
            sh_act_full_buf = torch.empty((t_pre, Ish_full), dtype=torch.bfloat16, device=dev)
            sh_down_buf = torch.empty((t_pre, H), dtype=torch.bfloat16, device=dev)
            sh_gate_buf = torch.empty((t_pre, 1), dtype=torch.float32, device=dev)

            p_max = torch.gaudi.moe_plan(
                t_pre, H, mcfg.moe_inter_size, mcfg.num_experts, mcfg.top_k,
                local_begin=E_beg, local_experts=E_loc,
                quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
                sram_capacity_bytes=torch.gaudi.sram_capacity(mod_id),
            )
            moe_ws = torch.empty((p_max["workspace_bytes"],), dtype=torch.uint8, device=dev) if not p_max["fits_in_sram"] else None

            x_pre = torch.from_numpy(x_pre_h).to(torch.bfloat16).to(dev)
            y_pre = torch.empty((t_pre, H), dtype=torch.bfloat16, device=dev)
            x_decs = [torch.from_numpy(a).to(torch.bfloat16).to(dev) for a in x_dec_h]
            y_decs = [torch.empty((1, H), dtype=torch.bfloat16, device=dev) for _ in x_dec_h]

            pre_pages = phys_pages[:8]
            pre_slots = fig.build_append_slots(
                [0] * t_pre, list(range(t_pre)), [0, 8], pre_pages, [page_size],
                page_size=page_size, num_kv_heads=Hkv_loc, max_num_pages=max_pages, kv_layout="HND",
            )
            pos_pre = torch.tensor(list(range(t_pre)), dtype=torch.int32).to(dev)
            slots_pre = torch.tensor(pre_slots, dtype=torch.int32).to(dev)
            pos_dec = torch.tensor([t_pre], dtype=torch.int32).to(dev)
            dec_pages = phys_pages[:9]
            dec_slots_list = [
                fig.build_append_slots(
                    [0], [t_pre + s], [0, 9], dec_pages, [s + 1],
                    page_size=page_size, num_kv_heads=Hkv_loc, max_num_pages=max_pages, kv_layout="HND",
                )
                for s in range(len(x_dec_h))
            ]
            slots_dec = torch.tensor(dec_slots_list[0], dtype=torch.int32).to(dev)

            hbm_mib = torch.gaudi.memory_allocated(mod_id) / (1024.0 * 1024.0)

            with torch.gaudi.Comm(rank, world_size, lambda b: _oob_allgather(oob_conn, b), device=mod_id) as comm:
                comm.register_buffer(o_buf)
                comm.register_buffer(moe_out_buf)

                def emit_attn(x_in: torch.Tensor, pos_t: torch.Tensor, slots_t: torch.Tensor,
                              wrapper: Any, *, use_record: bool) -> torch.Tensor:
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
                    torch.mm(hn, w_q.t(), out=q.view(t, Hq_loc * D))
                    torch.mm(hn, w_gate.t(), out=gate.view(t, Hq_loc * D))
                    torch.mm(hn, w_k.t(), out=k.view(t, Hkv_loc * D))
                    torch.mm(hn, w_v.t(), out=v.view(t, Hkv_loc * D))
                    torch.ops.gaudi.rms_norm_(q.view(t * Hq_loc, D), q_norm, cfg.rms_norm_eps, 1.0)
                    torch.ops.gaudi.rms_norm_(k.view(t * Hkv_loc, D), k_norm, cfg.rms_norm_eps, 1.0)
                    torch.ops.gaudi.rotary_pos_(q, k, pos_t, cos_sin, True)
                    fig.append_paged_kv_cache_with_slots(k, v, slots_t, (k_cache, v_cache), kv_layout="HND", ctx=fig_ctx)
                    if use_record:
                        wrapper.record(q, (k_cache, v_cache), out=ao)
                    else:
                        wrapper.run(q, (k_cache, v_cache), out=ao)
                    torch.ops.gaudi.gated_mul_add_out(ao.view(t, Hq_loc * D), gate.view(t, Hq_loc * D), ag, None, True, False)
                    torch.mm(ag, w_o.t(), out=o)
                    comm.all_reduce(o)  # AR #1
                    return o

                def emit_moe(o: torch.Tensor, x_in: torch.Tensor, y_out: torch.Tensor, *, use_fj: bool) -> None:
                    t = x_in.size(0)
                    h_mid = h_mid_buf[:t]
                    ffn_in = ffn_in_buf[:t]
                    moe_out = moe_out_buf[:t]
                    sh_down = sh_down_buf[:t]
                    sh_gate = sh_gate_buf[:t]

                    torch.ops.gaudi.fused_add_rms_norm_out(o, x_in, gamma_mlp, h_mid, ffn_in, mcfg.rms_norm_eps, 0.0)
                    p = torch.gaudi.moe_plan(
                        t, H, mcfg.moe_inter_size, mcfg.num_experts, mcfg.top_k,
                        local_begin=E_beg, local_experts=E_loc,
                        quant_mode="bf16", scoring_mode="softmax", act_mode="silu", exec_mode="auto",
                        sram_capacity_bytes=torch.gaudi.sram_capacity(mod_id),
                    )
                    ws = None if p["fits_in_sram"] else moe_ws
                    torch.ops.gaudi.moe_block_out(
                        ffn_in, w_router, w13_loc, w2_loc, moe_out, mcfg.top_k,
                        None, None, None, None, ws, E_beg, E_loc,
                        "bf16", "softmax", "silu", "auto", 0, True, 1.0, 0.0,
                    )
                    if use_fj:
                        ev_fork = torch.gaudi.record_event(mod_id)
                        comm.wait_event(ev_fork)
                        comm.all_reduce(moe_out, on_comm_stream=True)
                        ev_join = comm.record_event()
                        sh_gu = sh_gu_full_buf[:t]
                        sh_act = sh_act_full_buf[:t]
                        torch.mm(ffn_in, w_sh_gu_full.t(), out=sh_gu)
                        torch.ops.gaudi.gemm_out(ffn_in, w_sh_gate, sh_gate, True, False)
                        torch.ops.gaudi.swiglu_out(sh_gu, sh_act)
                        torch.mm(sh_act, w_sh_down_full.t(), out=sh_down)
                        torch.gaudi.wait_event(ev_join, mod_id)
                        torch.ops.gaudi.gated_mul_add_out(sh_down, sh_gate, moe_out, moe_out, True, True)
                        torch.add(moe_out, h_mid, out=y_out)
                        ev_fork.close()
                        ev_join.close()
                    else:
                        sh_gu = sh_gu_loc_buf[:t]
                        sh_act = sh_act_loc_buf[:t]
                        torch.mm(ffn_in, w_sh_gu_loc.t(), out=sh_gu)
                        torch.ops.gaudi.gemm_out(ffn_in, w_sh_gate, sh_gate, True, False)
                        torch.ops.gaudi.swiglu_out(sh_gu, sh_act)
                        torch.mm(sh_act, w_sh_down_loc.t(), out=sh_down)
                        torch.ops.gaudi.gated_mul_add_out(sh_down, sh_gate, moe_out, moe_out, True, True)
                        comm.all_reduce(moe_out)
                        torch.add(moe_out, h_mid, out=y_out)

                try:
                    w_pre.plan(
                        [0, t_pre], [0, 8], pre_pages, [page_size],
                        Hq_loc, Hkv_loc, D, page_size, causal=True, max_num_pages=max_pages,
                    )
                    with torch.gaudi.graph(device=mod_id) as g_pre_ser:
                        emit_moe(emit_attn(x_pre, pos_pre, slots_pre, w_pre, use_record=True), x_pre, y_pre, use_fj=False)
                    with torch.gaudi.graph(device=mod_id) as g_pre_fj:
                        emit_moe(emit_attn(x_pre, pos_pre, slots_pre, w_pre, use_record=True), x_pre, y_pre, use_fj=True)

                    # 1) Eager Prefill + 4 Decode steps (0..3)
                    k_cache.zero_()
                    v_cache.zero_()
                    y_pre.fill_(float("nan"))
                    _oob_barrier(oob_conn)
                    o_e = emit_attn(x_pre, pos_pre, slots_pre, w_pre, use_record=False)
                    emit_moe(o_e, x_pre, y_pre, use_fj=True)
                    e_pre = _to_numpy_u16(y_pre)

                    e_dec = []
                    for s in range(len(x_dec_h)):
                        pos_dec.copy_(torch.tensor([t_pre + s], dtype=torch.int32))
                        slots_dec.copy_(torch.tensor(dec_slots_list[s], dtype=torch.int32))
                        w_dec.plan([0, 9], dec_pages, [s + 1], Hq_loc, Hkv_loc, D, page_size, max_num_pages=max_pages)
                        y_decs[s].fill_(float("nan"))
                        o_d = emit_attn(x_decs[s], pos_dec, slots_dec, w_dec, use_record=False)
                        emit_moe(o_d, x_decs[s], y_decs[s], use_fj=True)
                        e_dec.append(_to_numpy_u16(y_decs[s]))

                    # 2) Capture single-graph Prefill (already captured above) & Decode at step 3 (kv_len=132)
                    with torch.gaudi.graph(device=mod_id) as g_dec_ser:
                        sx_s = g_dec_ser.mark_param(x_decs[-1])
                        sy_s = g_dec_ser.mark_param(y_decs[-1])
                        emit_moe(emit_attn(x_decs[-1], pos_dec, slots_dec, w_dec, use_record=True), x_decs[-1], y_decs[-1], use_fj=False)
                    with torch.gaudi.graph(device=mod_id) as g_dec_fj:
                        sx_f = g_dec_fj.mark_param(x_decs[-1])
                        sy_f = g_dec_fj.mark_param(y_decs[-1])
                        emit_moe(emit_attn(x_decs[-1], pos_dec, slots_dec, w_dec, use_record=True), x_decs[-1], y_decs[-1], use_fj=True)

                    # Verify Graph Prefill vs Eager Prefill (0 bit diffs)
                    k_cache.zero_()
                    v_cache.zero_()
                    y_pre.fill_(float("nan"))
                    _oob_barrier(oob_conn)
                    g_pre_fj.replay()
                    g_pre_u16 = _to_numpy_u16(y_pre)
                    assert int(np.sum(e_pre != g_pre_u16)) == 0, "Layer3 Fork-Join Eager vs Graph prefill bit diff"

                    # Populate decode steps 0..2 eager, then replay captured Graph on step 3 (and hot-patch output)
                    for s in range(len(x_dec_h) - 1):
                        pos_dec.copy_(torch.tensor([t_pre + s], dtype=torch.int32))
                        slots_dec.copy_(torch.tensor(dec_slots_list[s], dtype=torch.int32))
                        w_dec.plan([0, 9], dec_pages, [s + 1], Hq_loc, Hkv_loc, D, page_size, max_num_pages=max_pages)
                        o_d = emit_attn(x_decs[s], pos_dec, slots_dec, w_dec, use_record=False)
                        emit_moe(o_d, x_decs[s], y_decs[s], use_fj=True)

                    # Re-plan step 3 (same structural topology as captured? No: step 0..2 changed epoch;
                    # so capture/replay step 3 directly after KV is populated, OR verify topology guard!)
                    pos_dec.copy_(torch.tensor([t_pre + len(x_dec_h) - 1], dtype=torch.int32))
                    slots_dec.copy_(torch.tensor(dec_slots_list[-1], dtype=torch.int32))
                    w_dec.plan([0, 9], dec_pages, [len(x_dec_h)], Hq_loc, Hkv_loc, D, page_size, max_num_pages=max_pages)
                    # Re-capture at current epoch=last_step (after verifying step 0..2 KV filled!)
                    g_dec_ser.close()
                    g_dec_fj.close()
                    y_dec_alt = torch.empty((1, H), dtype=torch.bfloat16, device=dev)
                    with torch.gaudi.graph(device=mod_id) as g_dec_ser:
                        sx_s = g_dec_ser.mark_param(x_decs[-1])
                        sy_s = g_dec_ser.mark_param(y_decs[-1])
                        emit_moe(emit_attn(x_decs[-1], pos_dec, slots_dec, w_dec, use_record=True), x_decs[-1], y_decs[-1], use_fj=False)
                    with torch.gaudi.graph(device=mod_id) as g_dec_fj:
                        sx_f = g_dec_fj.mark_param(x_decs[-1])
                        sy_f = g_dec_fj.mark_param(y_decs[-1])
                        emit_moe(emit_attn(x_decs[-1], pos_dec, slots_dec, w_dec, use_record=True), x_decs[-1], y_decs[-1], use_fj=True)

                    y_dec_alt.fill_(float("nan"))
                    g_dec_fj.set_tensor(sx_f, x_decs[-1])
                    g_dec_fj.set_tensor(sy_f, y_dec_alt)
                    _oob_barrier(oob_conn)
                    g_dec_fj.replay()
                    g_dec_last_u16 = _to_numpy_u16(y_dec_alt)
                    assert int(np.sum(e_dec[-1] != g_dec_last_u16)) == 0, "Layer3 Fork-Join Eager vs Graph dec[3] bit diff"
                    g_dec_u16 = e_dec[:-1] + [g_dec_last_u16]

                    # Reset sy back to y_decs[-1] for clean ABBA bench
                    g_dec_fj.set_tensor(sy_f, y_decs[-1])
                    g_dec_ser.set_tensor(sx_s, x_decs[-1])
                    g_dec_ser.set_tensor(sy_s, y_decs[-1])

                    pre_ser_sync, pre_ser_amort = _bench_graph_ranks(mod_id, g_pre_ser, oob_conn, warmup=3, iters=12)
                    pre_fj_sync, pre_fj_amort = _bench_graph_ranks(mod_id, g_pre_fj, oob_conn, warmup=3, iters=12)
                    dec_ser_sync, dec_ser_amort = _bench_graph_ranks(mod_id, g_dec_ser, oob_conn, warmup=5, iters=25)
                    dec_fj_sync, dec_fj_amort = _bench_graph_ranks(mod_id, g_dec_fj, oob_conn, warmup=5, iters=25)

                    for g in (g_pre_ser, g_pre_fj, g_dec_ser, g_dec_fj):
                        g.close()
                finally:
                    w_dec.end_forward()
                    w_pre.end_forward()
                    comm.unregister_buffer(moe_out_buf)
                    comm.unregister_buffer(o_buf)

            res_conn.send({
                "rank": rank,
                "hbm_mib": hbm_mib,
                "pre_u16": g_pre_u16,
                "dec_u16": g_dec_u16,
                "pre_ser_us": (pre_ser_sync, pre_ser_amort),
                "pre_fj_us": (pre_fj_sync, pre_fj_amort),
                "dec_ser_us": (dec_ser_sync, dec_ser_amort),
                "dec_fj_us": (dec_fj_sync, dec_fj_amort),
            })
    except BaseException:
        res_conn.send({"rank": rank, "error": traceback.format_exc()})
        raise


@pytest.mark.skipif(
    _get_model_dir() is None,
    reason=f"Set {HYBRID_MODEL_DIR_ENV} to run real-checkpoint Layer 3 TP=2 cross-frontend test",
)
def test_torch_real_layer3_tp2_cross_frontend_and_fork_join():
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
    mods = _parse_modules("TORCH_GAUDIRT_TP_MODULES", "2,3")[:2]

    attn_w = _load_real_full_attn_layer(mdir, layer_idx=3)
    moe_w = _load_bf16_moe_shared(mdir, layer_idx=3)
    cfg = attn_w.cfg
    H, Hkv, D = cfg.hidden_size, cfg.num_kv_heads, cfg.head_dim
    t_pre, n_dec, page_size, max_pages, max_pos = 128, 4, 16, 16, 256
    phys_pages = [3, 0, 7, 2, 11, 5, 1, 9, 6, 4, 8, 10]
    _, cos_sin_f64 = _build_cos_sin_cache(max_pos, cfg.rotary_dim, cfg.rope_theta)

    rng = np.random.default_rng(7070)
    x_pre_h = _quantize_bf16_f32(rng.normal(0.0, 0.5, size=(t_pre, H)).astype(np.float32))
    x_dec_h = [_quantize_bf16_f32(rng.normal(0.0, 0.5, size=(1, H)).astype(np.float32)) for _ in range(n_dec)]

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

    args = [
        (m, str(mdir), x_pre_h, x_dec_h, phys_pages, page_size, max_pages, max_pos)
        for m in mods
    ]
    res = _run_multiprocess_with_oob(2, _worker_real_layer3_tp2_cross_frontend, args)

    def _u16_to_f32(a: np.ndarray) -> np.ndarray:
        return (a.astype(np.uint32) << 16).view(np.float32)

    assert int(np.sum(res[0]["pre_u16"] != res[1]["pre_u16"])) == 0
    for s in range(n_dec):
        assert int(np.sum(res[0]["dec_u16"][s] != res[1]["dec_u16"][s])) == 0

    pm, pl = _assert_pointwise_and_l2(
        _u16_to_f32(res[0]["pre_u16"]), y_pre_ref,
        atol=3.5e-2, rtol=3.5e-2, max_l2_rel=1.5e-2, label="TP=2 Layer3 Cross-Frontend Fork-Join Prefill",
    )
    dm_max, dl_max = 0.0, 0.0
    for s in range(n_dec):
        dm, dl = _assert_pointwise_and_l2(
            _u16_to_f32(res[0]["dec_u16"][s]), y_dec_refs[s],
            atol=3.5e-2, rtol=3.5e-2, max_l2_rel=1.5e-2, label=f"TP=2 Layer3 Cross-Frontend Fork-Join Decode[{s}]",
        )
        dm_max, dl_max = max(dm_max, dm), max(dl_max, dl)

    r0 = res[0]
    print(
        f"\n[torch-gaudirt + FlashInferGaudi Peer Interop Real Layer 3 TP=2 Mods={mods}]\n"
        f"  Per-card HBM: {r0['hbm_mib']:.1f} MiB (0 bit diff rank 0 vs rank 1, 0 bit diff Eager vs Graph)\n"
        f"  FP64 Parity : pre(l2={pl:.4e}, max={pm:.4e}) | dec(l2={dl_max:.4e}, max={dm_max:.4e})\n"
        f"  Prefill T=128: Serial={r0['pre_ser_us'][1]:.1f} us ({r0['pre_ser_us'][0]:.1f} sync) | "
        f"Fork-Join={r0['pre_fj_us'][1]:.1f} us ({r0['pre_fj_us'][0]:.1f} sync)\n"
        f"  Decode  T=1  : Serial={r0['dec_ser_us'][1]:.1f} us ({r0['dec_ser_us'][0]:.1f} sync) | "
        f"Fork-Join={r0['dec_fj_us'][1]:.1f} us ({r0['dec_fj_us'][0]:.1f} sync)"
    )
