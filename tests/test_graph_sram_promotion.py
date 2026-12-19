# SPDX-License-Identifier: Apache-2.0
"""Silicon regression tests for Graph-level Ephemeral HBM -> 48 MiB SRAM promotion."""

import os
import torch
import torch_gaudirt as tg  # noqa: F401


def _run_chain(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    # 3-stage MME -> TPC -> MME -> TPC -> MME chain with ephemeral intermediates
    # that all die before returning `out`.
    h1 = torch.matmul(x, w1)
    h2 = torch.nn.functional.silu(h1)
    del h1
    h3 = torch.matmul(h2, w2)
    del h2
    h4 = h3 * 0.5 + 1.0
    del h3
    out = torch.matmul(h4, w3)
    del h4
    return out


def test_ephemeral_mme_tpc_chain_bit_exact_and_promoted():
    dev = torch.device("gaudi:0")
    torch.manual_seed(42)
    M, K, N = 128, 512, 512
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cpu").to(dev)
    w1 = (torch.randn(K, N, dtype=torch.bfloat16, device="cpu") * 0.05).to(dev)
    w2 = (torch.randn(N, N, dtype=torch.bfloat16, device="cpu") * 0.05).to(dev)
    w3 = (torch.randn(N, K, dtype=torch.bfloat16, device="cpu") * 0.05).to(dev)

    # Eager golden reference
    ref = _run_chain(x, w1, w2, w3).cpu()

    # Captured with GraphMemPool
    pool = torch.gaudi.graph_pool_handle()
    out_buf = torch.empty(M, K, dtype=torch.bfloat16, device=dev)
    with torch.gaudi.graph(pool=pool) as g:
        sx = g.mark_param(x)
        res = _run_chain(x, w1, w2, w3)
        out_buf.copy_(res)
        del res

    st = g.stats
    assert st.promoted_ephemeral_count >= 3, f"expected >=3 promoted ephemerals, got {st}"
    assert st.promoted_hbm_bytes_saved >= 3 * M * N * 2 * 2, f"unexpected bytes saved: {st}"
    assert st.promoted_peak_sram_bytes > 0, f"expected >0 peak SRAM, got {st}"

    # Replay 5 times including with a fresh input via PatchSlot
    g.replay()
    torch.gaudi.synchronize()
    assert torch.equal(out_buf.cpu(), ref), "bit-exact mismatch on initial replay"

    x2 = torch.randn(M, K, dtype=torch.bfloat16, device="cpu").to(dev)
    ref2 = _run_chain(x2, w1, w2, w3).cpu()
    g.set_tensor(sx, x2)
    for _ in range(4):
        out_buf.zero_()
        g.replay()
        torch.gaudi.synchronize()
        assert torch.equal(out_buf.cpu(), ref2), "bit-exact mismatch on patched replay"
    g.close()


def test_multigen_reuse_and_war_sob_replay():
    """Sequential same-shape temporaries reuse one HBM block and one SRAM slot via WAR SOBs."""
    dev = torch.device("gaudi:0")
    torch.manual_seed(7)
    M, D = 64, 1024
    x = torch.randn(M, D, dtype=torch.bfloat16, device="cpu").to(dev)
    w_list = [
        (torch.randn(D, D, dtype=torch.bfloat16, device="cpu") * 0.04).to(dev)
        for _ in range(6)
    ]

    def run_deep(inp: torch.Tensor) -> torch.Tensor:
        cur = inp
        for i, w in enumerate(w_list):
            nxt = torch.matmul(cur, w)
            act = torch.nn.functional.silu(nxt)
            del nxt
            if i > 0:
                del cur
            cur = act
        return cur

    ref = run_deep(x).cpu()
    pool = torch.gaudi.graph_pool_handle()
    out_buf = torch.empty(M, D, dtype=torch.bfloat16, device=dev)
    with torch.gaudi.graph(pool=pool) as g:
        res = run_deep(x)
        out_buf.copy_(res)
        del res

    st = g.stats
    # 6 layers x 2 temporaries = >= 10 ephemeral generations; peak SRAM stays tiny due to reuse!
    assert st.promoted_ephemeral_count >= 8, f"expected >=8 promoted gens, got {st}"
    assert st.promoted_peak_sram_bytes <= 4 * 1024 * 1024, (
        f"expected tight SRAM reuse <= 4 MiB, got {st}"
    )

    for _ in range(5):
        out_buf.zero_()
        g.replay()
        torch.gaudi.synchronize()
        assert torch.equal(out_buf.cpu(), ref), "WAR/WAW SRAM reuse mismatch"
    g.close()


def test_pre_capture_live_in_freed_mid_capture_not_corrupted():
    """Pre-capture tensor freed mid-capture must NOT be falsely promoted (alloc_capture_id != cap_id)."""
    dev = torch.device("gaudi:0")
    torch.manual_seed(11)
    M, D = 64, 256
    # Allocated BEFORE capture starts!
    live_in = torch.randn(M, D, dtype=torch.bfloat16, device="cpu").to(dev)
    w = (torch.randn(D, D, dtype=torch.bfloat16, device="cpu") * 0.05).to(dev)
    ref = torch.nn.functional.silu(torch.matmul(live_in, w)).cpu()

    pool = torch.gaudi.graph_pool_handle()
    out_buf = torch.empty(M, D, dtype=torch.bfloat16, device=dev)
    with torch.gaudi.graph(pool=pool) as g:
        h = torch.matmul(live_in, w)
        del live_in  # Freed mid-capture, but allocated pre-capture!
        res = torch.nn.functional.silu(h)
        del h
        out_buf.copy_(res)
        del res

    st = g.stats
    assert st.promoted_ephemeral_count >= 1, f"expected `h` promoted, got {st}"
    for _ in range(3):
        out_buf.zero_()
        g.replay()
        torch.gaudi.synchronize()
        assert torch.equal(out_buf.cpu(), ref), "live-in tensor freed mid-capture was corrupted!"
    g.close()


def test_escaped_output_not_promoted():
    """Tensors that escape capture must remain in HBM and be readable on host after replay."""
    dev = torch.device("gaudi:0")
    torch.manual_seed(19)
    M, D = 64, 256
    x = torch.randn(M, D, dtype=torch.bfloat16, device="cpu").to(dev)
    w1 = (torch.randn(D, D, dtype=torch.bfloat16, device="cpu") * 0.05).to(dev)
    w2 = (torch.randn(D, D, dtype=torch.bfloat16, device="cpu") * 0.05).to(dev)

    ref_h = torch.matmul(x, w1)
    ref_out = torch.matmul(torch.nn.functional.silu(ref_h), w2).cpu()
    ref_h_cpu = ref_h.cpu()

    pool = torch.gaudi.graph_pool_handle()
    with torch.gaudi.graph(pool=pool) as g:
        escaped_h = torch.matmul(x, w1)  # Kept alive past capture_end!
        tmp = torch.nn.functional.silu(escaped_h)
        escaped_out = torch.matmul(tmp, w2)
        del tmp

    st = g.stats
    assert st.promoted_ephemeral_count >= 1, f"expected `tmp` promoted, got {st}"
    escaped_h.zero_()
    escaped_out.zero_()
    g.replay()
    torch.gaudi.synchronize()
    assert torch.equal(escaped_h.cpu(), ref_h_cpu), "escaped intermediate was corrupted!"
    assert torch.equal(escaped_out.cpu(), ref_out), "escaped output was corrupted!"
    g.close()


def test_disable_env_ablation_works():
    dev = torch.device("gaudi:0")
    M, D = 64, 256
    x = torch.randn(M, D, dtype=torch.bfloat16, device="cpu").to(dev)
    w = (torch.randn(D, D, dtype=torch.bfloat16, device="cpu") * 0.05).to(dev)
    out_buf = torch.empty(M, D, dtype=torch.bfloat16, device=dev)
    old = os.environ.get("TORCH_GAUDIRT_DISABLE_SRAM_PROMOTE")
    try:
        os.environ["TORCH_GAUDIRT_DISABLE_SRAM_PROMOTE"] = "1"
        with torch.gaudi.graph(pool=torch.gaudi.graph_pool_handle()) as g:
            h = torch.matmul(x, w)
            res = torch.nn.functional.silu(h)
            del h
            out_buf.copy_(res)
            del res
        assert g.stats.promoted_ephemeral_count == 0
        g.close()
    finally:
        if old is None:
            os.environ.pop("TORCH_GAUDIRT_DISABLE_SRAM_PROMOTE", None)
        else:
            os.environ["TORCH_GAUDIRT_DISABLE_SRAM_PROMOTE"] = old
