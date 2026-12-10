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
