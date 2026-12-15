# SPDX-License-Identifier: Apache-2.0
"""Ergonomic Python wrappers over `torch.ops.gaudi.*` custom ops."""

from __future__ import annotations

from typing import Optional

import torch


def gemm_out(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, *, trans_b: bool = False, accumulate: bool = False) -> torch.Tensor:
    return torch.ops.gaudi.gemm_out(a, b, out, trans_b, accumulate)


def edma_copy_2d_(
    dst: torch.Tensor,
    src: torch.Tensor,
    *,
    row_bytes: int,
    rows: int,
    dst_stride: int = 0,
    src_stride: int = 0,
    dst_byte_offset: int = 0,
    src_byte_offset: int = 0,
) -> torch.Tensor:
    return torch.ops.gaudi.edma_copy_2d_(
        dst, src, row_bytes, rows, dst_stride, src_stride, dst_byte_offset, src_byte_offset
    )


def rms_norm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    if out.data_ptr() == x.data_ptr():
        return torch.ops.gaudi.rms_norm_(x, gamma, eps, weight_offset)
    return torch.ops.gaudi.rms_norm_out(x, gamma, out, eps, weight_offset)


def fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    residual_out: torch.Tensor,
    norm_out: torch.Tensor,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.ops.gaudi.fused_add_rms_norm_out(x, residual, gamma, residual_out, norm_out, eps, weight_offset)
    return residual_out, norm_out


def rms_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    gamma: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    sigmoid_gate: bool = False,
    norm_before_gate: bool = True,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    return torch.ops.gaudi.rms_norm_gated_out(x, gate, gamma, out, eps, sigmoid_gate, norm_before_gate)


def rotary_pos(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    query_out: Optional[torch.Tensor] = None,
    key_out: Optional[torch.Tensor] = None,
    *,
    is_neox: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if query_out is None and key_out is None:
        torch.ops.gaudi.rotary_pos_(query, key, positions, cos_sin_cache, is_neox)
        return query, key
    qo = query if query_out is None else query_out
    ko = key if key_out is None else key_out
    torch.ops.gaudi.rotary_pos_out(query, key, positions, cos_sin_cache, qo, ko, is_neox)
    return qo, ko


def swiglu(gate_up: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    if out is None:
        out = torch.empty((*gate_up.shape[:-1], gate_up.shape[-1] // 2), dtype=gate_up.dtype, device=gate_up.device)
    return torch.ops.gaudi.swiglu_out(gate_up, out)


def gated_mul_add(
    x: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    residual: Optional[torch.Tensor] = None,
    sigmoid_gate: bool = True,
    gate_is_row_scalar: bool = False,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    return torch.ops.gaudi.gated_mul_add_out(x, gate, out, residual, sigmoid_gate, gate_is_row_scalar)


def causal_conv1d_prefill(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    out: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    apply_silu: bool = True,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    return torch.ops.gaudi.causal_conv1d_prefill_out(
        x, weight, bias, query_start_loc, cache_indices, has_initial_state, conv_state, out,
        apply_silu, pad_slot_id,
    )


def causal_conv1d_update(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    out: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    apply_silu: bool = True,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    return torch.ops.gaudi.causal_conv1d_update_out(
        x, weight, bias, state_indices, conv_state, out, apply_silu, pad_slot_id,
    )


def delta_rule_prepare_gates(
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    out_log_decay: torch.Tensor,
    out_beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.ops.gaudi.delta_rule_prepare_gates_out(a_raw, b_raw, a_log, dt_bias, out_log_decay, out_beta)
    return out_log_decay, out_beta


def delta_rule_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    ssm_state: torch.Tensor,
    out: torch.Tensor,
    *,
    decay_mode: str = "scalar",
    l2_norm_qk: bool = True,
    q_scale: Optional[float] = None,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    return torch.ops.gaudi.delta_rule_recurrent_out(
        q, k, v, log_decay, beta, query_start_loc, cache_indices, has_initial_state, ssm_state, out,
        decay_mode, l2_norm_qk, q_scale, pad_slot_id,
    )


def delta_rule_prefill_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    ssm_state: torch.Tensor,
    out: torch.Tensor,
    *,
    l2_norm_qk: bool = True,
    q_scale: Optional[float] = None,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    return torch.ops.gaudi.delta_rule_prefill_wy_out(
        q, k, v, log_decay, beta, query_start_loc, cache_indices, has_initial_state, ssm_state, out,
        l2_norm_qk, q_scale, pad_slot_id,
    )


def moe_block(
    x: torch.Tensor,
    w_router: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    out: torch.Tensor,
    *,
    top_k: int,
    correction_bias: Optional[torch.Tensor] = None,
    w13_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    hbm_workspace: Optional[torch.Tensor] = None,
    local_begin: int = 0,
    local_experts: int = 0,
    quant_mode: str = "bf16",
    scoring_mode: str = "softmax",
    act_mode: str = "silu",
    exec_mode: str = "auto",
    mme_capacity: int = 0,
    renormalize: bool = True,
    routed_scale: float = 1.0,
    clamp_limit: float = 0.0,
) -> torch.Tensor:
    return torch.ops.gaudi.moe_block_out(
        x, w_router, w13, w2, out, top_k,
        correction_bias, w13_scale, w2_scale, residual, hbm_workspace,
        local_begin, local_experts, quant_mode, scoring_mode, act_mode, exec_mode,
        mme_capacity, renormalize, routed_scale, clamp_limit,
    )


def kv_store_inplace_(
    key: torch.Tensor,
    value: torch.Tensor,
    slots: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    kv_layout: str = "nhd",
    logical_slots: bool = False,
) -> None:
    torch.ops.gaudi.kv_store_inplace_(
        key, value, slots, k_cache, v_cache, kv_layout, logical_slots
    )


def paged_attention_dynamic(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    kv_bucket_len: int = 0,
    kv_layout: str = "nhd",
    causal: bool = True,
    window_left: int = -1,
    softcap: float = 0.0,
    sm_scale: Optional[float] = None,
    tile_q: int = 0,
    tile_k: int = 0,
    derive_q_start: bool = True,
    q_start_offset: int = 0,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(q)
    return torch.ops.gaudi.paged_attention_dynamic_out(
        q, k_cache, v_cache, block_tables, seq_lens, out,
        kv_bucket_len, kv_layout, causal, window_left, softcap, sm_scale,
        tile_q, tile_k, derive_q_start, q_start_offset,
    )


def embedding_out(weight: torch.Tensor, indices: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    return torch.ops.gaudi.embedding_out(weight, indices, out)


def argmax(
    logits: torch.Tensor,
    out_indices: Optional[torch.Tensor] = None,
    *,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out_indices is None:
        out_indices = torch.empty(logits.shape[:-1], dtype=torch.int32, device=logits.device)
    return torch.ops.gaudi.argmax_out(logits, out_indices, workspace)


def apply_vocab_bitmask(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    active_cols: int = 0,
    mask_tail: bool = True,
) -> torch.Tensor:
    if out is None:
        out = logits
    return torch.ops.gaudi.apply_vocab_bitmask_out(logits, bitmask, out, active_cols, mask_tail)


def sample_vocab(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    min_ps: torch.Tensor,
    seeds: torch.Tensor,
    out_ids: Optional[torch.Tensor] = None,
    *,
    nan_to_neg_inf: bool = True,
    out_chosen_logit: Optional[torch.Tensor] = None,
    out_logsumexp: Optional[torch.Tensor] = None,
    logprob_unscaled: bool = False,
) -> torch.Tensor:
    if out_ids is None:
        out_ids = torch.empty((logits.shape[0],), dtype=torch.int32, device=logits.device)
    return torch.ops.gaudi.sample_vocab_out(
        logits,
        temperatures,
        top_ps,
        top_ks,
        min_ps,
        seeds,
        out_ids,
        nan_to_neg_inf,
        out_chosen_logit,
        out_logsumexp,
        logprob_unscaled,
    )


def top_k_renorm_prob(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(probs)
    return torch.ops.gaudi.top_k_renorm_prob_out(probs, top_ks, out)


def top_p_renorm_prob(
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(probs)
    return torch.ops.gaudi.top_p_renorm_prob_out(probs, top_ps, out)


def fp8_row_quant(
    x: torch.Tensor,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    *,
    fp8_max: float = 240.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if out_fp8 is None:
        out_fp8 = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    if out_scale is None:
        out_scale = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    return torch.ops.gaudi.fp8_row_quant_out(x, out_fp8, out_scale, fp8_max)


def fp8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    fp8_max: float = 240.0,
    input_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Use native FP8 with FP32 input_scale, or quantize BF16 directly into SRAM."""
    if out is None:
        out = torch.empty((*x.shape[:-1], w_fp8.shape[0]), dtype=torch.bfloat16, device=x.device)
    return torch.ops.gaudi.fp8_linear_out(x, w_fp8, w_scale, out, bias, residual, fp8_max, input_scale)


def fp8_mlp_sram(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w_gate_up_fp8: torch.Tensor,
    w_gate_up_scale: torch.Tensor,
    w_down_fp8: torch.Tensor,
    w_down_scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    residual: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    fp8_max: float = 240.0,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    return torch.ops.gaudi.fp8_mlp_sram_out(
        x, gamma, w_gate_up_fp8, w_gate_up_scale, w_down_fp8, w_down_scale, out,
        residual, eps, weight_offset, fp8_max,
    )


def row_gather(
    src: torch.Tensor,
    indices: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    skip_negative: bool = False,
    src_col_stride: int = 1,
    rshift_i32: int = 0,
) -> torch.Tensor:
    if out is None:
        if src_col_stride != 1:
            raise ValueError("row_gather: explicit `out` tensor required when src_col_stride != 1")
        out = torch.empty((indices.shape[0], *src.shape[1:]), dtype=src.dtype, device=src.device)
    return torch.ops.gaudi.row_gather_out(
        src, indices, out, skip_negative, src_col_stride, rshift_i32
    )


def row_scatter_(
    src: Optional[torch.Tensor],
    indices: torch.Tensor,
    dst: torch.Tensor,
    *,
    fill_zero: bool = False,
) -> torch.Tensor:
    return torch.ops.gaudi.row_scatter_(src, indices, dst, fill_zero)
