# SPDX-License-Identifier: Apache-2.0
"""Silicon regression tests for generic EP deduplicated token-dispatch & combine primitives
and exact deterministic `max_local_pairs` zero-overflow MoE execution."""

import pytest
import torch
import torch_gaudirt  # noqa: F401


def _has_gaudi() -> bool:
    try:
        return torch.gaudi.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gaudi(), reason="Gaudi2 device required")


def _reference_ep_dispatch_and_combine(
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    num_experts: int,
    ep_size: int,
) -> torch.Tensor:
    """Simulated multi-rank EP dispatch -> local MoE(max_local_pairs=exact) -> combine on 1 card."""
    dev = x_bf16.device
    T, H = x_bf16.shape
    K = topk_ids.shape[1]
    E_loc = num_experts // ep_size

    send_meta = torch.empty((3, ep_size), dtype=torch.int32, device=dev)
    tok_rank_slot = torch.empty((T, ep_size), dtype=torch.int32, device=dev)
    torch.ops.gaudi.moe_ep_dispatch_plan_out(
        topk_ids, send_meta, tok_rank_slot, num_experts, ep_size
    )
    meta_cpu = send_meta.cpu().tolist()
    tok_counts, pair_counts, tok_offsets = meta_cpu[0], meta_cpu[1], meta_cpu[2]
    total_sent = sum(tok_counts)

    # Verify prefix sums match exactly.
    acc = 0
    for r in range(ep_size):
        assert tok_offsets[r] == acc
        acc += tok_counts[r]

    packed_x = torch.empty((total_sent, H), dtype=torch.bfloat16, device=dev)
    packed_ids = torch.empty((total_sent, K), dtype=torch.int32, device=dev)
    packed_weights = torch.empty((total_sent, K), dtype=torch.float32, device=dev)
    torch.ops.gaudi.moe_ep_dispatch_pack_out(
        x_bf16, topk_ids, topk_weights, send_meta, tok_rank_slot,
        packed_x, packed_ids, packed_weights, num_experts, ep_size,
    )

    sent_out = torch.empty((total_sent, H), dtype=torch.bfloat16, device=dev)
    for r in range(ep_size):
        cnt = tok_counts[r]
        if cnt == 0:
            continue
        off = tok_offsets[r]
        sub_x = packed_x[off : off + cnt].contiguous()
        sub_ids = packed_ids[off : off + cnt].contiguous()
        sub_w = packed_weights[off : off + cnt].contiguous()
        sub_w13 = w13[r * E_loc : (r + 1) * E_loc].contiguous()
        sub_w2 = w2[r * E_loc : (r + 1) * E_loc].contiguous()
        sub_out = torch.empty_like(sub_x)
        torch.ops.gaudi.moe_routed_experts_out(
            sub_x, sub_ids, sub_w, sub_w13, sub_w2, sub_out,
            None, None, None,
            num_experts, 0, E_loc, "bf16", "silu", "auto", 0, 0.0,
            pair_counts[r],
        )
        sent_out[off : off + cnt].copy_(sub_out)

    out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    torch.ops.gaudi.moe_ep_combine_unpack_out(
        sent_out, send_meta, tok_rank_slot, out, ep_size
    )
    return out


@pytest.mark.parametrize(
    "T,H,I,E,K,EP,mode",
    [
        (128, 512, 256, 32, 4, 8, "uniform"),
        (128, 512, 256, 32, 4, 8, "all_to_rank3"),
        (64, 320, 128, 24, 3, 3, "non_pow2_tail"),
        (32, 512, 256, 32, 4, 8, "all_pad_neg1"),
    ],
)
def test_moe_ep_dispatch_roundtrip_matches_single_rank(T, H, I, E, K, EP, mode):
    torch.manual_seed(42)
    dev = torch.device("gaudi:0")
    x = (torch.randn(T, H, dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)
    w13 = (torch.randn(E, H, 2 * I, dtype=torch.float32) * 0.05).to(torch.bfloat16).to(dev)
    w2 = (torch.randn(E, I, H, dtype=torch.float32) * 0.05).to(torch.bfloat16).to(dev)
    if mode == "all_to_rank3":
        e_loc = E // EP
        ids = torch.randint(3 * e_loc, 4 * e_loc, (T, K), dtype=torch.int32).to(dev)
        # Ensure distinct experts per token row so reference and EP match cleanly.
        for t in range(T):
            ids[t] = torch.arange(3 * e_loc, 3 * e_loc + K, dtype=torch.int32, device=dev)
    elif mode == "all_pad_neg1":
        ids = torch.full((T, K), -1, dtype=torch.int32, device=dev)
    else:
        perm = torch.stack([torch.randperm(E)[:K] for _ in range(T)]).to(torch.int32)
        if mode == "uniform":
            # Mask a few tail rows to -1 to exercise mixed pad + live tokens.
            perm[-4:] = -1
        ids = perm.to(dev)
    weights = torch.softmax(torch.randn(T, K, dtype=torch.float32), dim=-1).to(dev)

    ref = torch.empty_like(x)
    torch.ops.gaudi.moe_routed_experts_out(
        x, ids, weights, w13, w2, ref,
        None, None, None, E, 0, E, "bf16", "silu", "auto", 0, 0.0, 0
    )
    got = _reference_ep_dispatch_and_combine(x, ids, weights, w13, w2, E, EP)
    torch.gaudi.synchronize()

    if mode == "all_pad_neg1":
        assert torch.all(got.cpu() == 0), "All -1 pad tokens must produce exact zeros"
    else:
        max_err = (got.float().cpu() - ref.float().cpu()).abs().max().item()
        assert max_err < 2e-2, f"mode={mode}: max_err={max_err}"


def test_moe_ep_dispatch_zero_tokens():
    dev = torch.device("gaudi:0")
    E, EP, K, H = 32, 8, 4, 512
    ids = torch.empty((0, K), dtype=torch.int32, device=dev)
    send_meta = torch.full((3, EP), 99, dtype=torch.int32, device=dev)
    tok_rank_slot = torch.empty((0, EP), dtype=torch.int32, device=dev)
    torch.ops.gaudi.moe_ep_dispatch_plan_out(ids, send_meta, tok_rank_slot, E, EP)
    torch.gaudi.synchronize()
    assert torch.all(send_meta.cpu() == 0)

    x = torch.empty((0, H), dtype=torch.bfloat16, device=dev)
    w = torch.empty((0, K), dtype=torch.float32, device=dev)
    px = torch.empty((0, H), dtype=torch.bfloat16, device=dev)
    pi = torch.empty((0, K), dtype=torch.int32, device=dev)
    pw = torch.empty((0, K), dtype=torch.float32, device=dev)
    torch.ops.gaudi.moe_ep_dispatch_pack_out(
        x, ids, w, send_meta, tok_rank_slot, px, pi, pw, E, EP
    )
    out = torch.empty((0, H), dtype=torch.bfloat16, device=dev)
    torch.ops.gaudi.moe_ep_combine_unpack_out(px, send_meta, tok_rank_slot, out, EP)
    torch.gaudi.synchronize()
    assert out.shape == (0, H)
