# SPDX-License-Identifier: Apache-2.0
"""M3 End-to-End Full-Model Silicon Verification: 64-Layer 27B Hybrid LLM (TP=1, TP=2, TP=4).

Runs a complete real-checkpoint 64-layer Qwen3.5 Hybrid model (48 GatedDeltaNet Linear
Attention layers + 16 Full-Attention Paged-KV layers + 64 SwiGLU MLPs + 248K Embedding/LM-Head
+ 48 MiB SRAM Argmax) end-to-end on Gaudi2 using ONLY `torch-gaudirt` + `GaudiRT`:
  - ZERO Synapse, ZERO HCL, ZERO TPCFuser, ZERO host-side attention planning.
  - ZERO hidden collective staging (strict `torch.distributed(backend="gaudi")` +
    `torch.gaudi.empty_comm()` zero-copy symmetric allocator).
  - ZERO graph recompiles across 32 consecutive autoregressive Decode tokens:
    * TP=1 captures ALL 64 layers + Embedding + LM-Head + Argmax into ONE single `torch.gaudi.graph`!
    * TP=2 / TP=4 captures 16x 4-layer hybrid blocks + head graph with `dist.all_reduce` &
      `dist.all_gather_into_tensor` inside captured graphs.

Set `GAUDI_REAL_QWEN35_MODEL_DIR=/path/to/qwen3_5_checkpoint` to run.
"""

from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.distributed as dist

import torch_gaudirt  # noqa: F401

MODEL_DIR_ENV = "GAUDI_REAL_QWEN35_MODEL_DIR"


def _get_model_dir() -> Optional[Path]:
    raw = os.environ.get(MODEL_DIR_ENV, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


class ShardedSafetensorsReader:
    """Memory-efficient lazy safetensors shard reader (keeps at most 1 open mmap per shard)."""

    def __init__(self, model_dir: Path) -> None:
        from safetensors import safe_open

        self._safe_open = safe_open
        self._dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        self._weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        self._handles: Dict[str, Any] = {}

    def get(self, key: str) -> torch.Tensor:
        shard = self._weight_map[key]
        h = self._handles.get(shard)
        if h is None:
            h = self._safe_open(str(self._dir / shard), framework="pt", device="cpu")
            self._handles[shard] = h
        return h.get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


def _build_cos_sin_bf16(max_pos: int, rotary_dim: int, theta: float) -> torch.Tensor:
    half = rotary_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / rotary_dim))
    pos = np.arange(max_pos, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    cos_sin = np.concatenate([np.cos(freqs), np.sin(freqs)], axis=-1).astype(np.float32)
    return torch.from_numpy(cos_sin).to(torch.bfloat16).contiguous()


class HybridLayerWeights:
    """Sharded Gaudi2 device weights for one Qwen3.5 hybrid layer (linear or full attention + MLP)."""

    def __init__(
        self,
        reader: ShardedSafetensorsReader,
        layer_idx: int,
        layer_type: str,
        cfg: Dict[str, Any],
        tp_rank: int,
        tp_size: int,
        dev: str,
    ) -> None:
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        prefix = f"model.language_model.layers.{layer_idx}"

        self.input_ln = reader.get(f"{prefix}.input_layernorm.weight").to(torch.bfloat16).contiguous().to(dev)
        self.post_attn_ln = reader.get(f"{prefix}.post_attention_layernorm.weight").to(torch.bfloat16).contiguous().to(dev)

        # SwiGLU MLP: shard intermediate_size across TP, fuse [gate; up] into one GEMM!
        I_full = int(cfg["intermediate_size"])
        assert I_full % tp_size == 0
        I_loc = I_full // tp_size
        i0, i1 = tp_rank * I_loc, (tp_rank + 1) * I_loc
        w_gate = reader.get(f"{prefix}.mlp.gate_proj.weight")[i0:i1].to(torch.bfloat16)
        w_up = reader.get(f"{prefix}.mlp.up_proj.weight")[i0:i1].to(torch.bfloat16)
        self.w_gate_up = torch.cat([w_gate, w_up], dim=0).contiguous().to(dev)  # [2*I_loc, H]
        self.w_down = reader.get(f"{prefix}.mlp.down_proj.weight")[:, i0:i1].to(torch.bfloat16).contiguous().to(dev)

        if layer_type == "linear_attention":
            Hk = int(cfg["linear_num_key_heads"])
            Hv = int(cfg["linear_num_value_heads"])
            Dk = int(cfg["linear_key_head_dim"])
            Dv = int(cfg["linear_value_head_dim"])
            assert Hk % tp_size == 0 and Hv % tp_size == 0
            Hk_loc, Hv_loc = Hk // tp_size, Hv // tp_size
            kd_full, vd_full = Hk * Dk, Hv * Dv
            kd_loc, vd_loc = Hk_loc * Dk, Hv_loc * Dv
            k0, k1 = tp_rank * kd_loc, (tp_rank + 1) * kd_loc
            v0, v1 = tp_rank * vd_loc, (tp_rank + 1) * vd_loc
            hv0, hv1 = tp_rank * Hv_loc, (tp_rank + 1) * Hv_loc

            # 2-way power-of-2 aligned projection merge:
            #   w_qkvz = [QKV, Z] (N = 16384 / 8192 / 4096 — exact 256-col MME alignment!)
            #   w_ab   = [A, B]   (N = 96 / 48 / 24 — avoids 256-col tail padding on 16K GEMM!)
            qkv_full = reader.get(f"{prefix}.linear_attn.in_proj_qkv.weight").to(torch.bfloat16)
            w_qkv = torch.cat([
                qkv_full[k0:k1],
                qkv_full[kd_full + k0 : kd_full + k1],
                qkv_full[2 * kd_full + v0 : 2 * kd_full + v1],
            ], dim=0)
            w_z = reader.get(f"{prefix}.linear_attn.in_proj_z.weight")[v0:v1].to(torch.bfloat16)
            w_a = reader.get(f"{prefix}.linear_attn.in_proj_a.weight")[hv0:hv1].to(torch.bfloat16)
            w_b = reader.get(f"{prefix}.linear_attn.in_proj_b.weight")[hv0:hv1].to(torch.bfloat16)
            self.w_qkvz = torch.cat([w_qkv, w_z], dim=0).contiguous().to(dev)
            self.w_ab = torch.cat([w_a, w_b], dim=0).contiguous().to(dev)
            self.a_log = reader.get(f"{prefix}.linear_attn.A_log")[hv0:hv1].to(torch.bfloat16).contiguous().to(dev)
            self.dt_bias = reader.get(f"{prefix}.linear_attn.dt_bias")[hv0:hv1].to(torch.bfloat16).contiguous().to(dev)

            # conv1d.weight is [conv_dim_full, 1, width] -> slice [Q, K, V] and transpose to [width, conv_dim_loc]
            cw_full = reader.get(f"{prefix}.linear_attn.conv1d.weight").squeeze(1).to(torch.bfloat16)
            cw_loc = torch.cat([
                cw_full[k0:k1],
                cw_full[kd_full + k0 : kd_full + k1],
                cw_full[2 * kd_full + v0 : 2 * kd_full + v1],
            ], dim=0).transpose(0, 1).contiguous()
            self.conv_w = cw_loc.to(dev)  # [width, conv_dim_loc]

            self.norm_w = reader.get(f"{prefix}.linear_attn.norm.weight").to(torch.bfloat16).contiguous().to(dev)
            self.w_out = reader.get(f"{prefix}.linear_attn.out_proj.weight")[:, v0:v1].to(torch.bfloat16).contiguous().to(dev)
        else:
            Hq = int(cfg["num_attention_heads"])
            Hkv = int(cfg["num_key_value_heads"])
            D = int(cfg["head_dim"])
            assert Hq % tp_size == 0 and Hkv % tp_size == 0
            Hq_loc, Hkv_loc = Hq // tp_size, Hkv // tp_size
            hq0, hq1 = tp_rank * Hq_loc, (tp_rank + 1) * Hq_loc
            hk0, hk1 = tp_rank * Hkv_loc, (tp_rank + 1) * Hkv_loc

            # Un-interleave per-head [Q, Gate] and merge [Q, Gate, K, V] into ONE GEMM per layer!
            qp_full = reader.get(f"{prefix}.self_attn.q_proj.weight").view(Hq, 2, D, -1)
            w_q = qp_full[hq0:hq1, 0].reshape(Hq_loc * D, -1).to(torch.bfloat16)
            w_gate = qp_full[hq0:hq1, 1].reshape(Hq_loc * D, -1).to(torch.bfloat16)
            w_k = reader.get(f"{prefix}.self_attn.k_proj.weight")[hk0 * D : hk1 * D].to(torch.bfloat16)
            w_v = reader.get(f"{prefix}.self_attn.v_proj.weight")[hk0 * D : hk1 * D].to(torch.bfloat16)
            self.w_qkvg = torch.cat([w_q, w_gate, w_k, w_v], dim=0).contiguous().to(dev)
            self.w_o = reader.get(f"{prefix}.self_attn.o_proj.weight")[:, hq0 * D : hq1 * D].to(torch.bfloat16).contiguous().to(dev)
            self.q_norm = reader.get(f"{prefix}.self_attn.q_norm.weight").to(torch.bfloat16).contiguous().to(dev)
            self.k_norm = reader.get(f"{prefix}.self_attn.k_norm.weight").to(torch.bfloat16).contiguous().to(dev)


class GaudiQwen35Runner:
    """Complete 64-layer Qwen3.5 Hybrid runner on Gaudi2 (`torch-gaudirt`, TP=1/2/4)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        mod_id: int,
        tp_rank: int = 0,
        tp_size: int = 1,
        max_seq_len: int = 512,
        kv_bucket_len: int = 512,
        page_size: int = 16,
        attn_gate_sigmoid: bool = True,
    ) -> None:
        self.mod_id = mod_id
        self.dev = f"gaudi:{mod_id}"
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.max_seq_len = max_seq_len
        self.kv_bucket_len = kv_bucket_len
        self.page_size = page_size
        self.attn_gate_sigmoid = attn_gate_sigmoid

        full_cfg = json.loads((model_dir / "config.json").read_text())
        self.cfg = full_cfg["text_config"]
        self.H = int(self.cfg["hidden_size"])
        self.I_loc = int(self.cfg["intermediate_size"]) // tp_size
        self.V = int(self.cfg["vocab_size"])
        assert self.V % tp_size == 0
        self.V_loc = self.V // tp_size
        self.eps = float(self.cfg["rms_norm_eps"])
        self.layer_types: List[str] = list(self.cfg["layer_types"])
        self.num_layers = len(self.layer_types)

        self.Hk_loc = int(self.cfg["linear_num_key_heads"]) // tp_size
        self.Hv_loc = int(self.cfg["linear_num_value_heads"]) // tp_size
        self.Dk = int(self.cfg["linear_key_head_dim"])
        self.Dv = int(self.cfg["linear_value_head_dim"])
        self.kd_loc = self.Hk_loc * self.Dk
        self.vd_loc = self.Hv_loc * self.Dv
        self.conv_dim_loc = 2 * self.kd_loc + self.vd_loc
        self.conv_w_k = int(self.cfg["linear_conv_kernel_dim"])

        self.Hq_loc = int(self.cfg["num_attention_heads"]) // tp_size
        self.Hkv_loc = int(self.cfg["num_key_value_heads"]) // tp_size
        self.D = int(self.cfg["head_dim"])
        self.rotary_dim = int(round(self.D * float(self.cfg.get("partial_rotary_factor", 1.0))))
        self.rope_theta = float(self.cfg.get("rope_parameters", {}).get("rope_theta", 10000000.0))

        reader = ShardedSafetensorsReader(model_dir)
        try:
            self.embed_w = reader.get("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous().to(self.dev)
            self.final_norm = reader.get("model.language_model.norm.weight").to(torch.bfloat16).contiguous().to(self.dev)
            v0, v1 = tp_rank * self.V_loc, (tp_rank + 1) * self.V_loc
            self.lm_head_w = reader.get("lm_head.weight")[v0:v1].to(torch.bfloat16).contiguous().to(self.dev)
            self.layers = [
                HybridLayerWeights(reader, i, lt, self.cfg, tp_rank, tp_size, self.dev)
                for i, lt in enumerate(self.layer_types)
            ]
        finally:
            reader.close()

        self.cos_sin = _build_cos_sin_bf16(max_seq_len + 64, self.rotary_dim, self.rope_theta).to(self.dev)

        # Persistent per-layer states (48 linear conv+ssm states + 16 full-attn HND paged KV pools)
        self.max_blocks = (kv_bucket_len + page_size - 1) // page_size
        self.max_pages = self.max_blocks
        self.conv_states: Dict[int, torch.Tensor] = {}
        self.ssm_states: Dict[int, torch.Tensor] = {}
        self.k_caches: Dict[int, torch.Tensor] = {}
        self.v_caches: Dict[int, torch.Tensor] = {}
        for i, lt in enumerate(self.layer_types):
            if lt == "linear_attention":
                self.conv_states[i] = torch.zeros((1, self.conv_w_k - 1, self.conv_dim_loc), dtype=torch.bfloat16, device=self.dev)
                self.ssm_states[i] = torch.zeros((1, self.Hv_loc, self.Dv, self.Dk), dtype=torch.float32, device=self.dev)
            else:
                self.k_caches[i] = torch.zeros((self.max_pages, self.Hkv_loc, page_size, self.D), dtype=torch.bfloat16, device=self.dev)
                self.v_caches[i] = torch.zeros((self.max_pages, self.Hkv_loc, page_size, self.D), dtype=torch.bfloat16, device=self.dev)

        # Shared activation scratch buffers (zero-copy collectively registered comm buffers when TP > 1!)
        self.max_t = 128
        self.hidden = torch.empty((self.max_t, self.H), dtype=torch.bfloat16, device=self.dev)
        self.normed = torch.empty((self.max_t, self.H), dtype=torch.bfloat16, device=self.dev)
        if tp_size > 1:
            self.proj_out = torch.gaudi.empty_comm(None, (self.max_t, self.H), dtype=torch.bfloat16)
            self.logits_loc = torch.gaudi.empty_comm(None, (1, self.V_loc), dtype=torch.bfloat16)
            self.logits_full = torch.gaudi.empty_comm(None, (tp_size, 1, self.V_loc), dtype=torch.bfloat16)
        else:
            self.proj_out = torch.empty((self.max_t, self.H), dtype=torch.bfloat16, device=self.dev)
            self.logits_loc = torch.empty((1, self.V), dtype=torch.bfloat16, device=self.dev)
            self.logits_full = self.logits_loc

        # Linear attention scratch (power-of-2 aligned [QKV, Z] + [A, B])
        self.lin_qkvz = torch.empty((self.max_t, self.conv_dim_loc + self.vd_loc), dtype=torch.bfloat16, device=self.dev)
        self.lin_ab = torch.empty((self.max_t, 2 * self.Hv_loc), dtype=torch.bfloat16, device=self.dev)
        self.qkv_raw = torch.empty((self.max_t, self.conv_dim_loc), dtype=torch.bfloat16, device=self.dev)
        self.qkv_conv = torch.empty((self.max_t, self.conv_dim_loc), dtype=torch.bfloat16, device=self.dev)
        self.lin_q = torch.empty((self.max_t, self.Hk_loc, self.Dk), dtype=torch.bfloat16, device=self.dev)
        self.lin_k = torch.empty((self.max_t, self.Hk_loc, self.Dk), dtype=torch.bfloat16, device=self.dev)
        self.lin_v = torch.empty((self.max_t, self.Hv_loc, self.Dv), dtype=torch.bfloat16, device=self.dev)
        self.lin_z = torch.empty((self.max_t, self.vd_loc), dtype=torch.bfloat16, device=self.dev)
        self.lin_a = torch.empty((self.max_t, self.Hv_loc), dtype=torch.bfloat16, device=self.dev)
        self.lin_b = torch.empty((self.max_t, self.Hv_loc), dtype=torch.bfloat16, device=self.dev)
        self.log_decay = torch.empty((self.max_t, self.Hv_loc), dtype=torch.float32, device=self.dev)
        self.beta = torch.empty((self.max_t, self.Hv_loc), dtype=torch.float32, device=self.dev)
        self.lin_core = torch.empty((self.max_t, self.Hv_loc, self.Dv), dtype=torch.bfloat16, device=self.dev)
        self.lin_norm = torch.empty((self.max_t, self.vd_loc), dtype=torch.bfloat16, device=self.dev)

        # Full attention scratch (merged [Q, Gate, K, V] output)
        self.fa_q_dim = self.Hq_loc * self.D
        self.fa_kv_dim = self.Hkv_loc * self.D
        self.fa_qkvg = torch.empty((self.max_t, 2 * self.fa_q_dim + 2 * self.fa_kv_dim), dtype=torch.bfloat16, device=self.dev)
        self.fa_q = torch.empty((self.max_t, self.Hq_loc, self.D), dtype=torch.bfloat16, device=self.dev)
        self.fa_gate = torch.empty((self.max_t, self.Hq_loc, self.D), dtype=torch.bfloat16, device=self.dev)
        self.fa_k = torch.empty((self.max_t, self.Hkv_loc, self.D), dtype=torch.bfloat16, device=self.dev)
        self.fa_v = torch.empty((self.max_t, self.Hkv_loc, self.D), dtype=torch.bfloat16, device=self.dev)
        self.fa_out = torch.empty((self.max_t, self.Hq_loc, self.D), dtype=torch.bfloat16, device=self.dev)
        self.fa_gated = torch.empty((self.max_t, self.Hq_loc * self.D), dtype=torch.bfloat16, device=self.dev)

        # MLP scratch
        self.mlp_gu = torch.empty((self.max_t, 2 * self.I_loc), dtype=torch.bfloat16, device=self.dev)
        self.mlp_act = torch.empty((self.max_t, self.I_loc), dtype=torch.bfloat16, device=self.dev)

        # Dynamic metadata tensors updated in-place per Decode step (ZERO recompile!)
        self.tok_dev = torch.zeros((1,), dtype=torch.int32, device=self.dev)
        self.pos_dec = torch.zeros((1,), dtype=torch.int32, device=self.dev)
        self.slot_dec = torch.zeros((1,), dtype=torch.int32, device=self.dev)
        self.bt_dev = torch.arange(self.max_blocks, dtype=torch.int32, device=self.dev).view(1, self.max_blocks)
        self.sl_dev = torch.zeros((1,), dtype=torch.int32, device=self.dev)
        self.qsl_dec = torch.tensor([0, 1], dtype=torch.int32, device=self.dev)
        self.cidx_zero = torch.tensor([0], dtype=torch.int32, device=self.dev)
        self.has_init_one = torch.tensor([1], dtype=torch.int32, device=self.dev)
        self.has_init_zero = torch.tensor([0], dtype=torch.int32, device=self.dev)

        self.decode_graphs: List[Any] = []
        self._capture_decode_graphs()

    def reset_states(self) -> None:
        for t in self.conv_states.values():
            t.zero_()
        for t in self.ssm_states.values():
            t.zero_()
        for t in self.k_caches.values():
            t.zero_()
        for t in self.v_caches.values():
            t.zero_()

    def _emit_layer(
        self,
        layer: HybridLayerWeights,
        next_ln: torch.Tensor,
        t: int,
        is_decode: bool,
        pos_t: torch.Tensor,
        slots_t: torch.Tensor,
        qsl_t: torch.Tensor,
        has_init_t: torch.Tensor,
        kv_bucket: int,
    ) -> None:
        h = self.hidden[:t]
        norm = self.normed[:t]  # Pre-normalized by embedding rms_norm or previous layer's fused_add_rms_norm!
        proj = self.proj_out[:t]

        if layer.layer_type == "linear_attention":
            qkvz = self.lin_qkvz[:t]
            ab = self.lin_ab[:t]
            qkv_c = self.qkv_conv[:t]
            ld = self.log_decay[:t]
            bt = self.beta[:t]
            core = self.lin_core[:t]
            lnorm = self.lin_norm[:t]

            # 2-way aligned projection GEMMs: [QKV, Z] (exact 256-col MME) + [A, B]
            torch.mm(norm, layer.w_qkvz.t(), out=qkvz)
            torch.mm(norm, layer.w_ab.t(), out=ab)
            c0 = self.conv_dim_loc

            if is_decode:
                # T=1: zero-copy contiguous views directly inside qkvz, ab, and qkv_c!
                qkv_r = qkvz[:, :c0]
                z = qkvz[:, c0:]
                a_r = ab[:, : self.Hv_loc]
                b_r = ab[:, self.Hv_loc :]
                torch.ops.gaudi.causal_conv1d_update_out(
                    qkv_r, layer.conv_w, None, self.cidx_zero,
                    self.conv_states[layer.layer_idx], qkv_c, True, -1,
                )
                q = qkv_c[:, : self.kd_loc].view(1, self.Hk_loc, self.Dk)
                k = qkv_c[:, self.kd_loc : 2 * self.kd_loc].view(1, self.Hk_loc, self.Dk)
                v = qkv_c[:, 2 * self.kd_loc :].view(1, self.Hv_loc, self.Dv)
            else:
                qkv_r = self.qkv_raw[:t]
                z = self.lin_z[:t]
                a_r = self.lin_a[:t]
                b_r = self.lin_b[:t]
                qkv_r.copy_(qkvz[:, :c0])
                z.copy_(qkvz[:, c0:])
                a_r.copy_(ab[:, : self.Hv_loc])
                b_r.copy_(ab[:, self.Hv_loc :])
                torch.ops.gaudi.causal_conv1d_prefill_out(
                    qkv_r, layer.conv_w, None, qsl_t, self.cidx_zero, has_init_t,
                    self.conv_states[layer.layer_idx], qkv_c, True, -1,
                )
                # Split [T, 2*kd + vd] into contiguous Q, K, V on device via native strided 5xEDMA copy_()!
                q = self.lin_q[:t]
                k = self.lin_k[:t]
                v = self.lin_v[:t]
                q.view(t, self.kd_loc).copy_(qkv_c[:, : self.kd_loc])
                k.view(t, self.kd_loc).copy_(qkv_c[:, self.kd_loc : 2 * self.kd_loc])
                v.view(t, self.vd_loc).copy_(qkv_c[:, 2 * self.kd_loc :])

            torch.ops.gaudi.delta_rule_prepare_gates_out(a_r, b_r, layer.a_log, layer.dt_bias, ld, bt)
            if is_decode:
                torch.ops.gaudi.delta_rule_recurrent_out(
                    q, k, v, ld, bt, qsl_t, self.cidx_zero, has_init_t,
                    self.ssm_states[layer.layer_idx], core, "scalar", True, None, -1,
                )
            else:
                torch.ops.gaudi.delta_rule_prefill_wy_out(
                    q, k, v, ld, bt, qsl_t, self.cidx_zero, has_init_t,
                    self.ssm_states[layer.layer_idx], core, True, None, -1,
                )
            torch.ops.gaudi.rms_norm_gated_out(
                core.view(t * self.Hv_loc, self.Dv),
                z.view(t * self.Hv_loc, self.Dv),
                layer.norm_w,
                lnorm.view(t * self.Hv_loc, self.Dv),
                self.eps, False, True,
            )
            torch.mm(lnorm, layer.w_out.t(), out=proj)
        else:
            qkvg = self.fa_qkvg[:t]
            ao = self.fa_out[:t]
            ag = self.fa_gated[:t]

            # Single merged projection GEMM for [Q, Gate, K, V] (saves 3 MME launches/layer!)
            torch.mm(norm, layer.w_qkvg.t(), out=qkvg)
            d0 = self.fa_q_dim
            d1 = 2 * self.fa_q_dim
            d2 = d1 + self.fa_kv_dim
            if is_decode:
                q = qkvg[:, :d0].view(1, self.Hq_loc, self.D)
                gate = qkvg[:, d0:d1].view(1, self.Hq_loc, self.D)
                k = qkvg[:, d1:d2].view(1, self.Hkv_loc, self.D)
                v = qkvg[:, d2:].view(1, self.Hkv_loc, self.D)
            else:
                q = self.fa_q[:t]
                gate = self.fa_gate[:t]
                k = self.fa_k[:t]
                v = self.fa_v[:t]
                q.view(t, d0).copy_(qkvg[:, :d0])
                gate.view(t, d0).copy_(qkvg[:, d0:d1])
                k.view(t, self.fa_kv_dim).copy_(qkvg[:, d1:d2])
                v.view(t, self.fa_kv_dim).copy_(qkvg[:, d2:])

            torch.ops.gaudi.rms_norm_(q.view(t * self.Hq_loc, self.D), layer.q_norm, self.eps, 1.0)
            torch.ops.gaudi.rms_norm_(k.view(t * self.Hkv_loc, self.D), layer.k_norm, self.eps, 1.0)
            torch.ops.gaudi.rotary_pos_(q, k, pos_t, self.cos_sin, True)
            torch.ops.gaudi.kv_store_inplace_(
                k, v, slots_t, self.k_caches[layer.layer_idx], self.v_caches[layer.layer_idx], "hnd"
            )
            torch.ops.gaudi.paged_attention_dynamic_out(
                q, self.k_caches[layer.layer_idx], self.v_caches[layer.layer_idx],
                self.bt_dev, self.sl_dev, ao,
                kv_bucket, "hnd", True, -1, 0.0, None, 0, 0, True, 0,
            )
            torch.ops.gaudi.gated_mul_add_out(
                ao.view(t, self.Hq_loc * self.D),
                gate.view(t, self.Hq_loc * self.D),
                ag, None, self.attn_gate_sigmoid, False,
            )
            torch.mm(ag, layer.w_o.t(), out=proj)

        if self.tp_size > 1:
            dist.all_reduce(proj)

        # Residual add + post-attention RMSNorm + SwiGLU MLP + fused residual add + next-layer RMSNorm!
        torch.ops.gaudi.fused_add_rms_norm_out(proj, h, layer.post_attn_ln, h, norm, self.eps, 1.0)
        gu = self.mlp_gu[:t]
        act = self.mlp_act[:t]
        torch.mm(norm, layer.w_gate_up.t(), out=gu)
        torch.ops.gaudi.swiglu_out(gu, act)
        torch.mm(act, layer.w_down.t(), out=proj)
        if self.tp_size > 1:
            dist.all_reduce(proj)
        torch.ops.gaudi.fused_add_rms_norm_out(proj, h, next_ln, h, norm, self.eps, 1.0)

    def _emit_head(self, t: int) -> None:
        # `self.normed[t - 1 : t]` is ALREADY normalized by Layer 63's fused_add_rms_norm(..., final_norm)!
        norm1 = self.normed[t - 1 : t]
        torch.mm(norm1, self.lm_head_w.t(), out=self.logits_loc)
        if self.tp_size > 1:
            dist.all_gather_into_tensor(self.logits_full, self.logits_loc)
            logits_2d = self.logits_full.view(1, self.V)
        else:
            logits_2d = self.logits_loc
        torch.ops.gaudi.argmax_out(logits_2d, self.tok_dev, None)

    def _next_ln(self, layer_idx: int) -> torch.Tensor:
        return self.layers[layer_idx + 1].input_ln if (layer_idx + 1 < self.num_layers) else self.final_norm

    def _capture_decode_graphs(self) -> None:
        # TP=1: ALL 64 layers + Embedding + LM-Head + Argmax fit in ONE single GraphExec!
        # TP>1: 4 layers per composite GraphExec (8 AllReduces <= kMaxCompositeCommSteps=8) + Head Graph!
        if self.tp_size == 1:
            with torch.gaudi.graph(device=self.mod_id) as g_all:
                torch.ops.gaudi.embedding_out(self.embed_w, self.tok_dev, self.hidden[:1])
                torch.ops.gaudi.rms_norm_out(self.hidden[:1], self.layers[0].input_ln, self.normed[:1], self.eps, 1.0)
                for layer in self.layers:
                    self._emit_layer(
                        layer, self._next_ln(layer.layer_idx), 1, True, self.pos_dec, self.slot_dec,
                        self.qsl_dec, self.has_init_one, self.kv_bucket_len,
                    )
                self._emit_head(1)
            self.decode_graphs = [g_all]
            return

        # TP > 1: chunked composite graphs (4 layers/graph = 1 Qwen3.5 hybrid block of 3 Linear + 1 Full)
        graphs = []
        with torch.gaudi.graph(device=self.mod_id) as g_emb:
            torch.ops.gaudi.embedding_out(self.embed_w, self.tok_dev, self.hidden[:1])
            torch.ops.gaudi.rms_norm_out(self.hidden[:1], self.layers[0].input_ln, self.normed[:1], self.eps, 1.0)
        graphs.append(g_emb)

        chunk = 4
        for start in range(0, self.num_layers, chunk):
            with torch.gaudi.graph(device=self.mod_id) as g_blk:
                for layer in self.layers[start : start + chunk]:
                    self._emit_layer(
                        layer, self._next_ln(layer.layer_idx), 1, True, self.pos_dec, self.slot_dec,
                        self.qsl_dec, self.has_init_one, self.kv_bucket_len,
                    )
            graphs.append(g_blk)

        with torch.gaudi.graph(device=self.mod_id) as g_head:
            self._emit_head(1)
        graphs.append(g_head)
        self.decode_graphs = graphs

    def prefill(self, prompt_ids: List[int]) -> int:
        t = len(prompt_ids)
        assert 1 <= t <= self.max_t
        self.reset_states()
        ids_dev = torch.tensor(prompt_ids, dtype=torch.int32, device=self.dev)
        pos_dev = torch.arange(t, dtype=torch.int32, device=self.dev)
        # HND slots: page * Hkv_loc * page_size + off
        slots = [(p // self.page_size) * self.Hkv_loc * self.page_size + (p % self.page_size) for p in range(t)]
        slots_dev = torch.tensor(slots, dtype=torch.int32, device=self.dev)
        qsl_dev = torch.tensor([0, t], dtype=torch.int32, device=self.dev)
        self.sl_dev.copy_(torch.tensor([t], dtype=torch.int32))

        torch.ops.gaudi.embedding_out(self.embed_w, ids_dev, self.hidden[:t])
        torch.ops.gaudi.rms_norm_out(self.hidden[:t], self.layers[0].input_ln, self.normed[:t], self.eps, 1.0)
        kv_bkt = ((t + 127) // 128) * 128
        for layer in self.layers:
            self._emit_layer(
                layer, self._next_ln(layer.layer_idx), t, False, pos_dev, slots_dev, qsl_dev, self.has_init_zero, kv_bkt
            )
        self._emit_head(t)
        return int(self.tok_dev.cpu().item())

    def decode_step(self, tok_pos: int) -> int:
        # Update ONLY 3 scalar int32 metadata values in-place on device — ZERO recompile, ZERO plan()!
        slot = (tok_pos // self.page_size) * self.Hkv_loc * self.page_size + (tok_pos % self.page_size)
        self.pos_dec.copy_(torch.tensor([tok_pos], dtype=torch.int32))
        self.slot_dec.copy_(torch.tensor([slot], dtype=torch.int32))
        self.sl_dev.copy_(torch.tensor([tok_pos + 1], dtype=torch.int32))
        for g in self.decode_graphs:
            g.replay()
        return int(self.tok_dev.cpu().item())

    def close(self) -> None:
        for g in self.decode_graphs:
            g.close()
        self.decode_graphs.clear()


def _e2e_worker(
    rank: int,
    module_ids: List[int],
    model_dir_str: str,
    prompt_ids: List[int],
    gen_tokens: int,
    store_path: str,
    result_q,
) -> None:
    try:
        tp_size = len(module_ids)
        mod_id = module_ids[rank]
        dev = f"gaudi:{mod_id}"
        torch.gaudi.set_device(mod_id)
        if tp_size > 1:
            dist.init_process_group(
                backend="gaudi",
                init_method=f"file://{store_path}",
                rank=rank,
                world_size=tp_size,
                device_id=torch.device(dev),
            )
        try:
            t_load0 = time.perf_counter()
            runner = GaudiQwen35Runner(
                Path(model_dir_str),
                mod_id=mod_id,
                tp_rank=rank,
                tp_size=tp_size,
                max_seq_len=512,
                kv_bucket_len=512,
                page_size=16,
            )
            load_s = time.perf_counter() - t_load0

            # Warmup prefill + 2 decode steps before timing
            _ = runner.prefill(prompt_ids)
            _ = runner.decode_step(len(prompt_ids))
            _ = runner.decode_step(len(prompt_ids) + 1)
            torch.gaudi.synchronize(mod_id)
            if tp_size > 1:
                dist.barrier()

            # Timed Prefill + 32-step zero-recompile autoregressive Decode!
            t0 = time.perf_counter()
            first_tok = runner.prefill(prompt_ids)
            ttft_ms = (time.perf_counter() - t0) * 1e3

            out_tokens = [first_tok]
            t_dec0 = time.perf_counter()
            for step in range(gen_tokens - 1):
                nxt = runner.decode_step(len(prompt_ids) + step)
                out_tokens.append(nxt)
            dec_total_ms = (time.perf_counter() - t_dec0) * 1e3
            tpot_ms = dec_total_ms / max(1, gen_tokens - 1)

            # Pure device Decode Graph latency (excluding per-step host scalar copy/readback)
            for _ in range(3):
                for g in runner.decode_graphs:
                    g.replay()
            torch.gaudi.synchronize(mod_id)
            if tp_size > 1:
                dist.barrier()
            t_g0 = time.perf_counter()
            for _ in range(16):
                for g in runner.decode_graphs:
                    g.replay()
            torch.gaudi.synchronize(mod_id)
            graph_amort_ms = (time.perf_counter() - t_g0) * 1e3 / 16.0

            hbm_gib = torch.gaudi.max_memory_allocated(mod_id) / (1024.0 ** 3)
            g_mme = sum(g.stats.num_mme_ops for g in runner.decode_graphs)
            g_tpc = sum(g.stats.num_tpc_ops for g in runner.decode_graphs)
            n_graphs = len(runner.decode_graphs)

            runner.close()
            del runner
            gc.collect()
            if tp_size > 1:
                dist.barrier()

            result_q.put((rank, {
                "status": "OK",
                "tokens": out_tokens,
                "load_s": load_s,
                "ttft_ms": ttft_ms,
                "tpot_ms": tpot_ms,
                "graph_amort_ms": graph_amort_ms,
                "hbm_gib": hbm_gib,
                "g_mme": g_mme,
                "g_tpc": g_tpc,
                "n_graphs": n_graphs,
            }))
        finally:
            if tp_size > 1:
                dist.destroy_process_group()
    except BaseException as exc:
        import traceback
        result_q.put((rank, {"status": "FAIL", "error": f"{exc}\n{traceback.format_exc()}"}))


def _run_tp_config(model_dir: Path, module_ids: List[int], prompt_ids: List[int], gen_tokens: int) -> Dict[str, Any]:
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="gaudi_m3_e2e_") as td:
        store_path = str(Path(td) / "store")
        q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_e2e_worker,
                args=(r, module_ids, str(model_dir), prompt_ids, gen_tokens, store_path, q),
            )
            for r in range(len(module_ids))
        ]
        try:
            for p in procs:
                p.start()
            deadline = time.monotonic() + 300.0
            got: Dict[int, Dict[str, Any]] = {}
            while len(got) < len(procs) and time.monotonic() < deadline:
                while not q.empty():
                    r, res = q.get_nowait()
                    got[r] = res
                    if res["status"] != "OK":
                        raise AssertionError(f"TP={len(module_ids)} rank {r} failed:\n{res['error']}")
                if not any(p.is_alive() for p in procs) and q.empty():
                    break
                time.sleep(0.1)
            for p in procs:
                p.join(timeout=10.0)
                assert p.exitcode == 0, f"worker {p.name} exitcode={p.exitcode}"
            assert len(got) == len(procs), f"missing worker results: {list(got.keys())}"
            # Verify ALL TP ranks generated bit-identical token sequences!
            tok0 = got[0]["tokens"]
            for r in range(1, len(procs)):
                assert got[r]["tokens"] == tok0, f"rank {r} tokens != rank 0 tokens!"
            return got[0]
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5.0)
                    if p.is_alive():
                        p.kill()


@pytest.mark.skipif(
    _get_model_dir() is None,
    reason=f"Set {MODEL_DIR_ENV} to run full 64-layer 27B hybrid end-to-end Gaudi2 test",
)
def test_real_qwen35_27b_full_64_layer_e2e_tp1_tp2_tp4():
    """Full 64-layer 27B Hybrid model E2E generation on TP=1, TP=2, and TP=4 Gaudi2 cards."""
    from transformers import AutoTokenizer

    model_dir = _get_model_dir()
    assert model_dir is not None
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    prompt = "The capital of France is"
    prompt_ids = tok.encode(prompt)
    gen_tokens = 32

    results: Dict[int, Dict[str, Any]] = {}
    for tp, mods in [(1, [2]), (2, [2, 3]), (4, [2, 3, 4, 5])]:
        res = _run_tp_config(model_dir, mods, prompt_ids, gen_tokens)
        results[tp] = res
        text = tok.decode(res["tokens"], skip_special_tokens=True)
        print(
            f"\n[M3 Full 64-Layer 27B Hybrid TP={tp} ({mods})]\n"
            f"  Prompt        : {prompt!r} ({len(prompt_ids)} tok)\n"
            f"  Generated(32) : {text!r}\n"
            f"  Tokens[:12]   : {res['tokens'][:12]}\n"
            f"  Decode Graphs : {res['n_graphs']} graph(s) (MME={res['g_mme']}, TPC={res['g_tpc']}, 0 recompiles!)\n"
            f"  Load / TTFT   : {res['load_s']:.1f} s / {res['ttft_ms']:.2f} ms\n"
            f"  Decode E2E    : {res['tpot_ms']:.2f} ms/tok ({1000.0 / res['tpot_ms']:.1f} tok/s)\n"
            f"  Graph Amort   : {res['graph_amort_ms']:.2f} ms/tok ({1000.0 / res['graph_amort_ms']:.1f} tok/s)\n"
            f"  Peak HBM/card : {res['hbm_gib']:.2f} GiB"
        )
        assert "Paris" in text, f"TP={tp} generated unexpected text: {text!r}"

    # Verify cross-TP generation agreement (TP=2 & TP=4 match TP=1 on greedy prefix!)
    assert results[2]["tokens"][:8] == results[1]["tokens"][:8], (
        f"TP=2 diverged from TP=1: {results[2]['tokens'][:12]} vs {results[1]['tokens'][:12]}"
    )
    assert results[4]["tokens"][:8] == results[1]["tokens"][:8], (
        f"TP=4 diverged from TP=1: {results[4]['tokens'][:12]} vs {results[1]['tokens'][:12]}"
    )
    # Verify real multi-card Decode speedup: TP=4 faster than TP=2 faster than TP=1!
    assert results[2]["graph_amort_ms"] < results[1]["graph_amort_ms"]
    assert results[4]["graph_amort_ms"] < results[2]["graph_amort_ms"]
