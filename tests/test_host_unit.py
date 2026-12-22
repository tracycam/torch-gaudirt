# SPDX-License-Identifier: Apache-2.0
"""Pure-host unit tests for torch-gaudirt (zero Gaudi2 hardware / SDK required)."""

from __future__ import annotations

import importlib

import pytest
import torch

import torch_gaudirt
comm_mod = importlib.import_module("torch_gaudirt.comm")
dev_mod = importlib.import_module("torch_gaudirt.device")
graph_mod = importlib.import_module("torch_gaudirt.graph")


def test_privateuse1_registration_and_host_device_spec():
    assert hasattr(torch, "gaudi")
    assert torch.gaudi is dev_mod
    torch.gaudi.set_device(2)
    assert torch.gaudi.current_device() == 2
    torch.gaudi.set_device("gaudi:3")
    assert torch.gaudi.current_device() == 3
    torch.gaudi.set_device(torch.device("gaudi:0"))
    assert torch.gaudi.current_device() == 0
    with pytest.raises((ValueError, RuntimeError)):
        torch.gaudi.set_device(8)
    assert dev_mod._parse_cpulist("0-3,8,10-12") == {0, 1, 2, 3, 8, 10, 11, 12}
    assert dev_mod._parse_cpulist(" 42 \n") == {42}
    assert dev_mod._parse_cpulist("") == set()


def test_moe_plan_sram_budget_semantics():
    """Verify default None -> single-source data SRAM (46 MiB), explicit 0 -> pure-HBM, negative rejected."""
    if not torch.gaudi.has_device_support():
        assert torch.gaudi.sram_capacity() == 46 * 1024 * 1024
    cp_stats = torch.gaudi.sram_code_pool_stats()
    assert set(cp_stats.keys()) == {
        "capacity_bytes",
        "used_bytes",
        "peak_bytes",
        "live_unique_kernels",
        "live_hbm_spill_count",
        "live_hbm_spill_bytes",
        "total_hbm_spill_count",
        "total_hbm_spill_bytes",
        "dedup_hits",
    }
    p_def = torch.gaudi.moe_plan(1, 2560, 640, 512, 10)
    assert p_def["fits_in_sram"] is True
    assert p_def["sram_workspace_bytes"] > 0

    p_zero = torch.gaudi.moe_plan(1, 2560, 640, 512, 10, sram_capacity_bytes=0)
    assert p_zero["fits_in_sram"] is False
    assert p_zero["uses_split_sram"] is False
    assert p_zero["sram_workspace_bytes"] == 0
    assert p_zero["workspace_bytes"] > 0

    p_mxfp4 = torch.gaudi.moe_plan(
        512, 2048, 768, 128, 8, quant_mode="mxfp4", exec_mode="hybrid_mme"
    )
    assert p_mxfp4["resolved_mode"] == "hybrid_mme"
    assert p_mxfp4["fits_in_sram"] is True

    with pytest.raises((ValueError, RuntimeError)):
        torch.gaudi.moe_plan(1, 2560, 640, 512, 10, sram_capacity_bytes=-1)


def test_all_custom_ops_meta_fake_tensor_tracing():
    """Verify Meta / FakeTensor schema & registrations for every torch.ops.gaudi.* op."""
    xm = torch.empty((4, 256), dtype=torch.bfloat16, device="meta")
    wm = torch.empty((512, 256), dtype=torch.bfloat16, device="meta")
    om = torch.empty((4, 512), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.gemm_out(xm, wm, om, True, False).shape == (4, 512)

    d2 = torch.empty((4, 256), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.edma_copy_2d_(d2, xm, 512, 4).shape == (4, 256)

    gm = torch.empty((256,), dtype=torch.bfloat16, device="meta")
    o256 = torch.empty((4, 256), dtype=torch.bfloat16, device="meta")
    rm = torch.empty((4, 256), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.rms_norm_out(xm, gm, o256).shape == (4, 256)
    assert torch.ops.gaudi.rms_norm_(xm, gm).shape == (4, 256)
    torch.ops.gaudi.fused_add_rms_norm_out(xm, rm, gm, rm, o256)
    assert torch.ops.gaudi.rms_norm_gated_out(xm, xm, gm, o256).shape == (4, 256)

    qm = torch.empty((4, 8, 128), dtype=torch.bfloat16, device="meta")
    km = torch.empty((4, 2, 128), dtype=torch.bfloat16, device="meta")
    pm = torch.empty((4,), dtype=torch.int32, device="meta")
    csm = torch.empty((64, 128), dtype=torch.bfloat16, device="meta")
    torch.ops.gaudi.rotary_pos_out(qm, km, pm, csm, qm, km, True)
    torch.ops.gaudi.rotary_pos_(qm, km, pm, csm, True)

    assert torch.ops.gaudi.swiglu_out(om, o256).shape == (4, 256)
    assert torch.ops.gaudi.gated_mul_add_out(xm, xm, o256, rm, True, False).shape == (4, 256)

    # Conv1d prefill & update
    cw = torch.empty((4, 256), dtype=torch.bfloat16, device="meta")
    qsl = torch.empty((2,), dtype=torch.int32, device="meta")
    ci = torch.empty((1,), dtype=torch.int32, device="meta")
    his = torch.empty((1,), dtype=torch.int32, device="meta")
    cst = torch.empty((2, 3, 256), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.causal_conv1d_prefill_out(xm, cw, None, qsl, ci, his, cst, o256).shape == (4, 256)
    assert torch.ops.gaudi.causal_conv1d_update_out(xm[:1], cw, None, ci, cst, o256[:1]).shape == (1, 256)

    # DeltaRule gates, recurrent, WY prefill
    ar = torch.empty((4, 8), dtype=torch.bfloat16, device="meta")
    br = torch.empty((4, 8), dtype=torch.bfloat16, device="meta")
    al = torch.empty((8,), dtype=torch.float32, device="meta")
    db = torch.empty((8,), dtype=torch.bfloat16, device="meta")
    ld = torch.empty((4, 8), dtype=torch.float32, device="meta")
    bt = torch.empty((4, 8), dtype=torch.float32, device="meta")
    torch.ops.gaudi.delta_rule_prepare_gates_out(ar, br, al, db, ld, bt)

    dq = torch.empty((4, 4, 64), dtype=torch.bfloat16, device="meta")
    dk = torch.empty((4, 4, 64), dtype=torch.bfloat16, device="meta")
    dv = torch.empty((4, 8, 64), dtype=torch.bfloat16, device="meta")
    ds = torch.empty((2, 8, 64, 64), dtype=torch.float32, device="meta")
    do = torch.empty((4, 8, 64), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.delta_rule_recurrent_out(dq, dk, dv, ld, bt, qsl, ci, his, ds, do).shape == (4, 8, 64)
    assert torch.ops.gaudi.delta_rule_prefill_wy_out(dq, dk, dv, ld, bt, qsl, ci, his, ds, do).shape == (4, 8, 64)

    # MoE block
    wr = torch.empty((8, 256), dtype=torch.bfloat16, device="meta")
    w13 = torch.empty((8, 256, 256), dtype=torch.bfloat16, device="meta")
    w2 = torch.empty((8, 128, 256), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.moe_block_out(xm, wr, w13, w2, o256, 2).shape == (4, 256)

    # Device-dynamic paged KV store & bucketed Paged Attention (BF16 / FP8_143 / MXFP4)
    kc_m = torch.empty((16, 2, 16, 128), dtype=torch.bfloat16, device="meta")
    vc_m = torch.empty((16, 2, 16, 128), dtype=torch.bfloat16, device="meta")
    sl_m = torch.empty((4,), dtype=torch.int32, device="meta")
    bt_m = torch.empty((4, 8), dtype=torch.int32, device="meta")
    torch.ops.gaudi.kv_store_inplace_(km, km, sl_m, kc_m, vc_m, "hnd")
    torch.ops.gaudi.kv_store_inplace_(km, km, sl_m, kc_m, vc_m, "hnd", True)
    assert torch.ops.gaudi.paged_attention_dynamic_out(
        qm, kc_m, vc_m, bt_m, sl_m, qm, 128, "hnd", True, 63, 0.0, None
    ).shape == (4, 8, 128)
    kc_f8 = torch.empty((16, 2, 16, 128), dtype=torch.float8_e4m3fn, device="meta")
    kc_sc = torch.empty((16, 2, 16, 4), dtype=torch.uint8, device="meta")
    kc_fp4 = torch.empty((16, 2, 16, 64), dtype=torch.uint8, device="meta")
    torch.ops.gaudi.kv_store_inplace_(km, km, sl_m, kc_f8, kc_f8, "hnd", True, "fp8_143", kc_sc, kc_sc)
    torch.ops.gaudi.kv_store_inplace_(km, km, sl_m, kc_fp4, kc_fp4, "hnd", True, "mxfp4", kc_sc, kc_sc)
    assert torch.ops.gaudi.paged_attention_dynamic_out(
        qm, kc_f8, kc_f8, bt_m, sl_m, qm, 128, "hnd", True, -1, 0.0, None, 0, 0, True, 0, "fp8_143", kc_sc, kc_sc
    ).shape == (4, 8, 128)
    assert torch.ops.gaudi.paged_attention_dynamic_out(
        qm, kc_fp4, kc_fp4, bt_m, sl_m, qm, 128, "hnd", True, -1, 0.0, None, 0, 0, True, 0, "mxfp4", kc_sc, kc_sc
    ).shape == (4, 8, 128)
    kr_src = torch.empty((4, 512), dtype=torch.bfloat16, device="meta")
    kr_bf16 = torch.empty((64, 512), dtype=torch.bfloat16, device="meta")
    kr_f8 = torch.empty((64, 512), dtype=torch.float8_e4m3fn, device="meta")
    kr_fp4 = torch.empty((64, 256), dtype=torch.uint8, device="meta")
    kr_sc = torch.empty((64, 16), dtype=torch.uint8, device="meta")
    torch.ops.gaudi.kv_store_rows_(kr_src, sl_m, kr_bf16, None, "bf16")
    torch.ops.gaudi.kv_store_rows_(kr_src, sl_m, kr_f8, kr_sc, "fp8_143")
    torch.ops.gaudi.kv_store_rows_(kr_src, sl_m, kr_fp4, kr_sc, "mxfp4")

    # M2: Embedding, Quantized >4 GiB Gather, Argmax, Vocab Bitmask, SampleVocab, FP8
    ew_m = torch.empty((1024, 256), dtype=torch.bfloat16, device="meta")
    idx_m = torch.empty((4,), dtype=torch.int64, device="meta")
    assert torch.ops.gaudi.embedding_out(ew_m, idx_m, o256).shape == (4, 256)

    qgw_m = torch.empty((1024, 256), dtype=torch.float8_e4m3fn, device="meta")
    qgs_m = torch.empty((1024, 8), dtype=torch.uint8, device="meta")
    assert torch.ops.gaudi.quantized_embedding_gather_out(
        qgw_m, qgs_m, idx_m, o256, 1024, 256, 0, "fp8_e4m3_ue8m0", 32
    ).shape == (4, 256)
    assert torch.ops.gaudi.quantized_embedding_gather_out(
        None, None, idx_m, o256, 201326592, 256, 0, "mxfp4_ue8m0", 32, 0x1000, 0x2000
    ).shape == (4, 256)
    assert torch.ops.gaudi.quantized_embedding_gather_out(
        ew_m, None, idx_m, o256, 1024, 256, 0, "bf16"
    ).shape == (4, 256)

    logits_m = torch.empty((4, 1024), dtype=torch.bfloat16, device="meta")
    ids_m = torch.empty((4,), dtype=torch.int32, device="meta")
    assert torch.ops.gaudi.argmax_out(logits_m, ids_m, None).shape == (4,)

    mask_m = torch.empty((4, 32), dtype=torch.int32, device="meta")
    assert torch.ops.gaudi.apply_vocab_bitmask_out(logits_m, mask_m, logits_m, 1024, True).shape == (4, 1024)

    f4_m = torch.empty((4,), dtype=torch.float32, device="meta")
    seeds_m = torch.empty((4, 2), dtype=torch.int32, device="meta")
    assert torch.ops.gaudi.sample_vocab_out(logits_m, f4_m, f4_m, ids_m, f4_m, seeds_m, ids_m, True).shape == (4,)
    assert torch.ops.gaudi.sample_vocab_out(
        logits_m, f4_m, f4_m, ids_m, f4_m, seeds_m, ids_m, True, f4_m, f4_m, False
    ).shape == (4,)
    p_m = torch.empty((4, 1024), dtype=torch.float32, device="meta")
    assert torch.ops.gaudi.top_k_renorm_prob_out(p_m, ids_m, p_m).shape == (4, 1024)
    assert torch.ops.gaudi.top_p_renorm_prob_out(p_m, f4_m, p_m).shape == (4, 1024)
    tk_m = torch.empty((4, 5), dtype=torch.int32, device="meta")
    k6_m = torch.empty((4, 6), dtype=torch.int32, device="meta")
    u6_m = torch.empty((4, 6), dtype=torch.float32, device="meta")
    mask_u8_m = torch.empty((4, 36), dtype=torch.bool, device="meta")
    torch.ops.gaudi.build_verify_tree_out(tk_m, tk_m, ids_m, 2, 3, 6, k6_m, k6_m, k6_m, k6_m, mask_u8_m)
    pred_m = torch.empty((24,), dtype=torch.int32, device="meta")
    acc_m = torch.empty((4, 4), dtype=torch.int32, device="meta")
    torch.ops.gaudi.verify_tree_greedy_out(k6_m, k6_m, k6_m, k6_m, k6_m, pred_m, acc_m, ids_m)
    tp_m = torch.empty((4, 6, 32), dtype=torch.float32, device="meta")
    dp_m = torch.empty((4, 3, 32), dtype=torch.float32, device="meta")
    torch.ops.gaudi.verify_tree_sample_out(
        k6_m, k6_m, k6_m, k6_m, u6_m, f4_m, tp_m, dp_m, 1.0, 1.0, True, pred_m, acc_m, ids_m
    )

    fp8_x = torch.empty((4, 256), dtype=torch.float8_e4m3fn, device="meta")
    q_f8, q_sc = torch.ops.gaudi.fp8_row_quant_out(xm, fp8_x, f4_m, 240.0)
    assert q_f8.shape == (4, 256) and q_sc.shape == (4,)

    w_f8 = torch.empty((512, 256), dtype=torch.float8_e4m3fn, device="meta")
    ws_512 = torch.empty((512,), dtype=torch.float32, device="meta")
    assert torch.ops.gaudi.fp8_linear_out(xm, w_f8, ws_512, om, None, None, 240.0).shape == (4, 512)
    assert torch.ops.gaudi.fp8_linear_out(
        fp8_x, w_f8, ws_512, om, input_scale=f4_m
    ).shape == (4, 512)

    # Clamped SwiGLU + multi-stream residual mixing + normalized-dot gated residual
    assert torch.ops.gaudi.swiglu_out(om, o256, 10.0).shape == (4, 256)
    ms_x = torch.empty((4, 4, 256), dtype=torch.bfloat16, device="meta")
    ms_w = torch.empty((4, 4), dtype=torch.float32, device="meta")
    ms_comb = torch.empty((4, 4, 4), dtype=torch.float32, device="meta")
    assert torch.ops.gaudi.stream_mix_combine_out(ms_x, ms_w, o256).shape == (4, 256)
    ms_out = torch.empty((4, 4, 256), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.stream_mix_post_out(o256, ms_x, ms_w, ms_comb, ms_out).shape == (4, 4, 256)
    ms_mix = torch.empty((4, 24), dtype=torch.float32, device="meta")
    ms_sc = torch.empty((3,), dtype=torch.float32, device="meta")
    ms_bs = torch.empty((24,), dtype=torch.float32, device="meta")
    ms_fn = torch.empty((24, 1024), dtype=torch.float32, device="meta")
    p_m, q_m, c_m = torch.ops.gaudi.stream_mix_sinkhorn_out(
        ms_mix, ms_sc, ms_bs, ms_w, ms_w, ms_comb, 20, 1e-6
    )
    assert p_m.shape == (4, 4) and q_m.shape == (4, 4) and c_m.shape == (4, 4, 4)
    p2_m, q2_m, c2_m = torch.ops.gaudi.stream_mix_stats_out(
        ms_x, ms_fn, ms_sc, ms_bs, ms_w, ms_w, ms_comb, 20, 1e-20, 1e-6
    )
    assert p2_m.shape == (4, 4) and q2_m.shape == (4, 4) and c2_m.shape == (4, 4, 4)
    gn_kv = torch.empty((4, 5, 256), dtype=torch.bfloat16, device="meta")
    gn_qw = torch.empty((4, 256), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.gated_norm_residual_out(
        ms_x, gn_kv, gn_qw, gn_qw, ms_out, ids_m, 1e-20, 1e-6, 999
    ).shape == (4, 4, 256)
    assert torch.ops.gaudi.quantized_embedding_gather_out(
        ew_m, torch.empty((1024, 8), dtype=torch.uint8, device="meta"),
        idx_m, o256, 1024, 256, 0, "fp8_e4m3fn_ue8m0"
    ).shape == (4, 256)

    # Complex tail-slice RoPE + dual-source sparse indexed KV attention
    rt_x = torch.empty((4, 16, 512), dtype=torch.bfloat16, device="meta")
    rt_f = torch.empty((1024, 64), dtype=torch.float32, device="meta")
    rt_p = torch.empty((4,), dtype=torch.int64, device="meta")
    assert torch.ops.gaudi.rotary_pos_tail_out(rt_x, rt_f, rt_p, rt_x, True).shape == (4, 16, 512)
    sp_ka = torch.empty((256, 512), dtype=torch.bfloat16, device="meta")
    sp_ia = torch.empty((4, 128), dtype=torch.int32, device="meta")
    sp_la = torch.empty((4,), dtype=torch.int32, device="meta")
    sp_kb = torch.empty((1024, 512), dtype=torch.bfloat16, device="meta")
    sp_ib = torch.empty((4, 512), dtype=torch.int32, device="meta")
    sp_sink = torch.empty((16,), dtype=torch.float32, device="meta")
    sp_out = torch.empty((4, 16, 512), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.sparse_kv_attention_sram_out(
        rt_x, sp_ka, sp_ia, sp_out, sp_la, sp_kb, sp_ib, sp_la, sp_sink, None
    ).shape == (4, 16, 512)

    wd_f8 = torch.empty((256, 256), dtype=torch.float8_e4m3fn, device="meta")
    ws_256 = torch.empty((256,), dtype=torch.float32, device="meta")
    assert torch.ops.gaudi.fp8_mlp_sram_out(xm, gm, w_f8, ws_512, wd_f8, ws_256, o256, rm).shape == (4, 256)

    # Pure-VLIW row_gather_out & row_scatter_ (strided req_to_token -> block_table & state pools)
    r2t_m = torch.empty((16, 64), dtype=torch.int32, device="meta")
    ridx_m = torch.empty((4,), dtype=torch.int32, device="meta")
    bt4_m = torch.empty((4, 4), dtype=torch.int32, device="meta")
    assert torch.ops.gaudi.row_gather_out(r2t_m, ridx_m, bt4_m, True, 16, 4).shape == (4, 4)
    st_m = torch.empty((16, 3, 256), dtype=torch.bfloat16, device="meta")
    st_src_m = torch.empty((4, 3, 256), dtype=torch.bfloat16, device="meta")
    assert torch.ops.gaudi.row_scatter_(st_src_m, ridx_m, st_m, False).shape == (16, 3, 256)
    assert torch.ops.gaudi.row_scatter_(None, ridx_m, st_m, True).shape == (16, 3, 256)

    # B2.3 composable block-streaming paged score+block_max+topk & 2D strided gather
    gs_cols = torch.empty((4, 16), dtype=torch.int32, device="meta")
    gs_out = torch.empty((4, 16), dtype=torch.int32, device="meta")
    assert torch.ops.gaudi.gather_strided_2d_out(
        r2t_m, ridx_m, gs_cols, gs_out, ridx_m, 2, 1
    ).shape == (4, 16)
    ps_q = torch.empty((4, 32, 128), dtype=torch.bfloat16, device="meta")
    ps_w = torch.empty((4, 32), dtype=torch.float32, device="meta")
    ps_k = torch.empty((256, 128), dtype=torch.bfloat16, device="meta")
    ps_vals = torch.empty((4, 64), dtype=torch.float32, device="meta")
    ps_idx = torch.empty((4, 64), dtype=torch.int32, device="meta")
    ps_bmax = torch.empty((4, 8), dtype=torch.float32, device="meta")
    pv_o, pi_o = torch.ops.gaudi.paged_weighted_score_topk_out(
        ps_q, ps_w, ps_k, r2t_m, ps_vals, ps_idx, ridx_m, ridx_m, ps_bmax, 64, 1, 0, 8
    )
    assert pv_o.shape == (4, 64) and pi_o.shape == (4, 64)
    pv_n, pi_n = torch.ops.gaudi.paged_weighted_score_topk_out(
        ps_q, ps_w, ps_k, r2t_m, None, ps_idx, ridx_m, ridx_m, ps_bmax, 64, 1, 0, 8
    )
    assert pv_n is None and pi_n.shape == (4, 64)
    pv_d, pi_d = torch.ops.gaudi.paged_weighted_score_topk_out(
        ps_q, ps_w, ps_k, gs_cols, ps_vals, ps_idx
    )
    assert pv_d.shape == (4, 64) and pi_d.shape == (4, 64)
    rt_in = torch.empty((4, 128), dtype=torch.float32, device="meta")
    rt_v, rt_i = torch.ops.gaudi.row_topk_dynamic_out(rt_in, ridx_m, ps_vals, ps_idx, False)
    assert rt_v.shape == (4, 64) and rt_i.shape == (4, 64)

    # Device module PyTorch compatibility surface (including native torch.Stream on host-only builds)
    previous_device = torch.gaudi.current_device()
    s = torch.gaudi.current_stream(1)
    assert isinstance(s, torch.Stream)
    assert s.device == torch.device("gaudi:1")
    s_def = torch.gaudi.default_stream(2)
    assert isinstance(s_def, torch.Stream) and s_def.device == torch.device("gaudi:2")
    assert s.query() is True
    with torch.gaudi.stream(s):
        assert torch.gaudi.current_device() == 1
    with torch.gaudi.device(2):
        assert torch.gaudi.current_device() == 2
    assert torch.gaudi.current_device() == previous_device
    was_init = torch.gaudi.is_initialized(0)
    res_before = torch.gaudi.memory_reserved(0)
    assert torch.gaudi.get_device_name(0) == "Intel Gaudi 2 (HL-225)"
    props = torch.gaudi.get_device_properties(0)
    assert props.multi_processor_count == 24 and props.major == 2 and props.total_memory > 0
    assert torch.gaudi.memory_reserved(0) == res_before
    if not was_init:
        assert torch.gaudi.memory_reserved(0) == 0
        assert torch.gaudi.max_memory_reserved(0) == 0
        torch.gaudi.empty_cache(0)
        torch.gaudi.reset_peak_memory_stats(0)
    assert torch.gaudi.is_initialized(0) is was_init

    # Host PMMU registration validation (host-only build rejects device ioctl cleanly)
    with pytest.raises(ValueError):
        torch.gaudi.host_register(0x1000)  # missing nbytes for raw ptr
    with pytest.raises(ValueError):
        torch.gaudi.host_register(torch.empty((4, 4), dtype=torch.uint8).t())  # non-contiguous
    with pytest.raises(ValueError):
        torch.gaudi.host_unregister(0)
    with pytest.raises(ValueError):
        torch.gaudi.host_mapping_is_hugepage(0)
    if not torch.gaudi.has_device_support():
        with pytest.raises(RuntimeError):
            torch.gaudi.host_register(torch.empty((64,), dtype=torch.uint8))
        with pytest.raises(RuntimeError):
            torch.gaudi.host_unregister(0x1000)
        with pytest.raises(RuntimeError):
            torch.gaudi.host_mapping_is_hugepage(0x1000)

    # Verify standard torch.distributed 'gaudi' backend plugin is registered!
    if torch.distributed.is_available():
        assert "GAUDI" in torch.distributed.Backend._plugins


def test_recording_stub_graph_event_and_comm_fork_join(monkeypatch):
    """Pure-host recording stub verifying GaudiGraph, GaudiEvent, and GaudiComm Fork-Join."""
    calls = []
    next_id = [100]

    def alloc_id() -> int:
        v = next_id[0]
        next_id[0] += 1
        return v

    class StubCommHandle:
        def __init__(self, dev: int, rank: int, ws: int, oob_fn):
            self.device = dev
            self.rank = rank
            self.world_size = ws
            self.closed = False
            # Exercise OOB callback directly
            out = oob_fn(b"\x01\x02")
            assert len(out) == 2 * ws
            calls.append(("comm_create", dev, rank, ws, bytes(out)))

        def register_buffer(self, t):
            calls.append(("reg", self.device, id(t)))

        def unregister_buffer(self, t):
            calls.append(("unreg", self.device, id(t)))

        def record_event(self) -> int:
            h = alloc_id()
            calls.append(("comm_rec_ev", self.device, h))
            return h

        def wait_event(self, ev_h: int) -> None:
            calls.append(("comm_wait_ev", self.device, ev_h))

        def all_reduce(self, send, recv, on_comm_stream: bool, deterministic_fp32: bool = False):
            dst = send if recv is None else recv
            calls.append(("ar", self.device, id(send), id(dst), bool(on_comm_stream), bool(deterministic_fp32)))
            return dst

        def reduce_scatter(self, send, recv, on_comm_stream: bool, deterministic_fp32: bool = False):
            calls.append(("rs", self.device, id(send), id(recv), bool(on_comm_stream), bool(deterministic_fp32)))
            return recv

        def all_gather(self, send, recv, on_comm_stream: bool):
            calls.append(("ag", self.device, id(send), id(recv), bool(on_comm_stream)))
            return recv

        def all_to_all(self, send, recv):
            calls.append(("a2a", self.device, id(send), id(recv)))
            return recv

        def broadcast(self, tensor, root: int, on_comm_stream: bool):
            calls.append(("bcast", self.device, id(tensor), root, bool(on_comm_stream)))
            return tensor

        def is_registered(self, t) -> bool:
            calls.append(("is_reg", self.device, id(t)))
            return True

        def close(self) -> None:
            if not self.closed:
                self.closed = True
                calls.append(("comm_close", self.device))

    class StubC:
        def current_device(self) -> int:
            return 2

        def capture_begin(self, dev: int, pool_id: int = 0) -> None:
            calls.append(("cap_begin", dev))

        def capture_mark_param(self, dev: int, proto):
            calls.append(("mark_param", dev, id(proto)))
            return (0x1000, 1, 1, 0)

        def capture_end(self, dev: int) -> int:
            h = alloc_id()
            calls.append(("cap_end", dev, h))
            return h

        def capture_abort(self, dev: int) -> None:
            calls.append(("cap_abort", dev))

        def graph_set_tensor(self, g_h: int, raw, t) -> None:
            calls.append(("set_tensor", g_h, raw, id(t)))

        def graph_launch(self, dev: int, g_h: int) -> None:
            calls.append(("launch", dev, g_h))

        def graph_stats(self, g_h: int):
            return {
                "num_mme_ops": 2,
                "num_tpc_ops": 1,
                "num_edma_ops": 0,
                "num_virtual_sob_waits": 3,
                "immutable_blob_bytes": 1024,
                "patched_blob_bytes": 256,
                "peak_capture_sram_bytes": 0,
            }

        def graph_destroy(self, g_h: int) -> None:
            calls.append(("graph_destroy", g_h))

        def event_record_compute(self, dev: int) -> int:
            h = alloc_id()
            calls.append(("comp_rec_ev", dev, h))
            return h

        def stream_wait_event(self, dev: int, ev_h: int) -> None:
            calls.append(("comp_wait_ev", dev, ev_h))

        def event_sync(self, ev_h: int) -> None:
            calls.append(("ev_sync", ev_h))

        def event_destroy(self, ev_h: int) -> None:
            calls.append(("ev_destroy", ev_h))

        def comm_create(self, dev: int, rank: int, ws: int, oob_fn):
            return StubCommHandle(dev, rank, ws, oob_fn)

        def sram_mark(self, dev: int) -> int:
            calls.append(("sram_mark", dev))
            return 512

        def sram_restore(self, mark: int, dev: int) -> None:
            calls.append(("sram_restore", dev, mark))

        def prefetch_to_sram(self, tensor, alignment: int):
            calls.append(("prefetch_to_sram", id(tensor), alignment))
            return tensor

    stub = StubC()
    monkeypatch.setattr(graph_mod, "_C", stub)
    monkeypatch.setattr(comm_mod, "_C", stub)
    monkeypatch.setattr(dev_mod, "_C", stub)

    # Validation checks on Comm creation
    with pytest.raises(ValueError, match="world_size"):
        torch.gaudi.Comm(0, 1, lambda b: b)
    with pytest.raises(ValueError, match="rank"):
        torch.gaudi.Comm(2, 2, lambda b: b)
    with pytest.raises(TypeError, match="callable"):
        torch.gaudi.Comm(0, 2, "not_callable")  # type: ignore[arg-type]

    # Full Fork-Join Graph capture + replay + hot-patch sequence
    buf1 = torch.empty((4, 64), dtype=torch.bfloat16)
    buf2 = torch.empty((4, 64), dtype=torch.bfloat16)
    with torch.gaudi.Comm(0, 2, lambda b: b + b[::-1], device=2) as comm:
        assert comm.rank == 0 and comm.world_size == 2 and comm.device_index == 2
        comm.register_buffer(buf1)
        comm.register_buffer(buf2)

        with torch.gaudi.graph(device=2) as g:
            slot = g.mark_param(buf1)
            ev_fork = torch.gaudi.record_event(2)
            comm.wait_event(ev_fork)
            comm.all_reduce(buf1, on_comm_stream=True)
            ev_join = comm.record_event()
            torch.gaudi.wait_event(ev_join, 2)

        assert g.is_compiled
        assert g.stats.num_mme_ops == 2
        g.set_tensor(slot, buf2)
        g.replay()
        ev_join.synchronize()
        ev_fork.close()
        ev_join.close()

        # Closed event & wrong type rejected cleanly
        with pytest.raises(RuntimeError, match="closed"):
            torch.gaudi.wait_event(ev_join, 2)
        with pytest.raises(TypeError, match="GaudiEvent"):
            comm.wait_event(42)  # type: ignore[arg-type]

        # Capture rollback on exception
        with pytest.raises(RuntimeError, match="boom"):
            with torch.gaudi.graph(device=2):
                raise RuntimeError("boom")
        assert calls[-1] == ("cap_abort", 2)

        g.close()
        assert comm.is_registered(buf1) is True
        comm.all_reduce(buf1, deterministic_fp32=True)
        comm.reduce_scatter(buf1, buf2[:2], deterministic_fp32=True)
        comm.all_gather(buf2[:2], buf1)
        comm.all_to_all(buf1, buf2)
        comm.broadcast(buf1, root=1)
        with torch.gaudi.sram_scope(2) as m:
            assert m == 512
            pf = torch.gaudi.prefetch_to_sram(buf1, alignment=512)
            assert pf is buf1
        comm.unregister_buffer(buf2)
        comm.unregister_buffer(buf1)

    assert ("comm_close", 2) in calls
    assert any(c[0] == "ar" and c[4] is True and c[5] is False for c in calls)
    assert any(c[0] == "ar" and c[4] is False and c[5] is True for c in calls)
    assert any(c[0] == "rs" and c[5] is True for c in calls)
    assert any(c[0] == "ag" for c in calls)
    assert any(c[0] == "a2a" for c in calls)
    assert any(c[0] == "bcast" and c[3] == 1 for c in calls)
    assert ("sram_mark", 2) in calls
    assert ("prefetch_to_sram", id(buf1), 512) in calls
    assert ("sram_restore", 2, 512) in calls


def test_b20_streaming_meta_ops():
    """Verify Meta registrations for B2.0 streaming custom ops (zero device needed)."""
    dst = torch.empty((16, 128), device="meta", dtype=torch.bfloat16)
    src = torch.empty((32, 128), device="meta", dtype=torch.bfloat16)
    off = torch.empty((1,), device="meta", dtype=torch.int64)
    sz = torch.empty((1,), device="meta", dtype=torch.int64)
    r_sc = torch.ops.gaudi.slice_copy_dynamic_(dst, src, off, sz, True)
    assert r_sc.shape == dst.shape and r_sc.dtype == dst.dtype

    x = torch.empty((4, 1024), device="meta", dtype=torch.int64)
    y = torch.empty_like(x)
    r_scan = torch.ops.gaudi.scan_last_dim_out(x, 1, False, y)
    assert r_scan.shape == x.shape and r_scan.dtype == x.dtype

    rx = torch.empty((8, 65536), device="meta", dtype=torch.int64)
    ro = torch.empty((65536,), device="meta", dtype=torch.int64)
    r_red = torch.ops.gaudi.reduce_axis_out(rx, 0, 0, ro)
    assert r_red.shape == ro.shape and r_red.dtype == ro.dtype


def test_b21_dynamic_graph_slots_and_var_comm(monkeypatch):
    """Pure-host verification of B2.1 EdmaBytes/CommSlices/SRF PatchSlots and *_v collectives."""
    calls = []

    class StubCommV:
        def __init__(self, dev: int, rank: int, ws: int, _oob_fn):
            self.device = dev
            self.rank = rank
            self.world_size = ws

        def all_gather_v(self, send, recv, counts, on_comm_stream, slice_slot):
            calls.append(("ag_v", list(counts), bool(on_comm_stream), slice_slot))
            return recv

        def reduce_scatter_v(self, send, recv, recv_counts, reduce_op, on_comm_stream, slice_slot):
            calls.append(("rs_v", list(recv_counts), reduce_op, bool(on_comm_stream), slice_slot))
            return recv

        def all_to_all_v(self, send, recv, send_counts, recv_counts, on_comm_stream, slice_slot):
            calls.append(("a2a_v", list(send_counts), list(recv_counts), bool(on_comm_stream), slice_slot))
            return recv

        def close(self):
            pass

    class StubCV:
        def current_device(self) -> int:
            return 0

        def capture_begin(self, dev: int, pool_id: int = 0) -> None:
            calls.append(("cap_begin", dev, pool_id))

        def capture_param_srf(self, dev: int, val: int):
            calls.append(("param_srf", dev, val))
            return (11, 1)

        def capture_param_edma_bytes(self, dev: int, max_bytes: int):
            calls.append(("param_edma", dev, max_bytes))
            return (11, 2)

        def capture_edma_copy_dynamic(self, dev: int, dst, src, raw, max_bytes: int):
            calls.append(("edma_dyn", dev, raw, max_bytes))

        def capture_param_comm_slices(self, dev: int, ws: int, ms, mr):
            calls.append(("param_slices", dev, ws, list(ms), list(mr) if mr is not None else None))
            return (11, 3)

        def capture_end(self, dev: int) -> int:
            return 77

        def capture_abort(self, dev: int) -> None:
            pass

        def graph_set_srf(self, gh: int, raw, val: int) -> None:
            calls.append(("set_srf", gh, raw, val))

        def graph_set_edma_bytes(self, gh: int, raw, actual: int) -> None:
            calls.append(("set_edma", gh, raw, actual))

        def graph_set_comm_slices(self, gh: int, raw, sc, rc) -> None:
            calls.append(("set_slices", gh, raw, list(sc), list(rc) if rc is not None else None))

        def graph_launch(self, dev: int, gh: int) -> None:
            calls.append(("launch", dev, gh))

        def graph_destroy(self, gh: int) -> None:
            pass

        def comm_create(self, dev: int, rank: int, ws: int, oob_fn):
            return StubCommV(dev, rank, ws, oob_fn)

    stub = StubCV()
    monkeypatch.setattr(graph_mod, "_C", stub)
    monkeypatch.setattr(comm_mod, "_C", stub)
    monkeypatch.setattr(dev_mod, "_C", stub)

    a = torch.empty((16,), dtype=torch.bfloat16)
    b = torch.empty((16,), dtype=torch.bfloat16)
    a_i64 = torch.empty((16,), dtype=torch.int64)
    b_i64 = torch.empty((16,), dtype=torch.int64)
    with torch.gaudi.Comm(0, 4, lambda x: x * 4, device=0) as comm:
        with torch.gaudi.graph(device=0) as g:
            s_srf = g.mark_srf(42)
            s_edma = g.mark_edma_bytes(32)
            g.edma_copy_dynamic(b, a, s_edma)
            s_comm = g.mark_comm_slices(4, [4, 4, 4, 4], dtype=torch.bfloat16)
            s_comm_i64 = g.mark_comm_slices(4, [4, 4, 4, 4], dtype=torch.int64)
            comm.all_gather_v(a, b, [4, 4, 4, 4], slice_slot=s_comm)
            comm.all_gather_v(a_i64, b_i64, [4, 4, 4, 4], slice_slot=s_comm_i64)
            comm.reduce_scatter_v(b, a, [4, 4, 4, 4], reduce_op="sum", slice_slot=s_comm)
            comm.all_to_all_v(a, b, [4, 0, 0, 0], [4, 0, 0, 0], on_comm_stream=True, slice_slot=s_comm)
            # Dtype mismatch between CommSlices slot and tensor rejected fail-fast
            with pytest.raises(TypeError):
                comm.all_gather_v(a_i64, b_i64, [4, 4, 4, 4], slice_slot=s_comm)

        # Hot-patch including zero-byte / empty-edge updates in exact bytes!
        g.set_srf(s_srf, 7)
        g.set_edma_bytes(s_edma, 0)
        g.set_comm_slices(s_comm, [4, 0, 0, 0])
        g.set_comm_slices(s_comm_i64, [4, 0, 2, 0])
        g.replay()

        # Type mismatches rejected fail-fast
        with pytest.raises(TypeError):
            g.set_edma_bytes(s_srf, 0)
        with pytest.raises(TypeError):
            g.set_comm_slices(s_edma, [0, 0, 0, 0])
        g.close()

    assert ("param_slices", 0, 4, [8, 8, 8, 8], None) in calls
    assert ("param_slices", 0, 4, [32, 32, 32, 32], None) in calls
    assert ("set_srf", 77, (11, 1), 7) in calls
    assert ("set_edma", 77, (11, 2), 0) in calls
    assert ("set_slices", 77, (11, 3), [8, 0, 0, 0], None) in calls
    assert ("set_slices", 77, (11, 3), [32, 0, 16, 0], None) in calls
    assert ("ag_v", [4, 4, 4, 4], False, (11, 3)) in calls
    assert ("rs_v", [4, 4, 4, 4], "sum", False, (11, 3)) in calls
    assert ("a2a_v", [4, 0, 0, 0], [4, 0, 0, 0], True, (11, 3)) in calls


def test_forbid_sync_context_manager_host_guard():
    """Verify nested torch.gaudi.forbid_sync() guards host sync and unwinds cleanly on error."""
    assert torch.gaudi.is_sync_forbidden() is False
    torch.gaudi.synchronize(0)

    with torch.gaudi.forbid_sync():
        assert torch.gaudi.is_sync_forbidden() is True
        with pytest.raises(RuntimeError, match="forbid_sync"):
            torch.gaudi.synchronize(0)
        with torch.gaudi.forbid_sync():
            assert torch.gaudi.is_sync_forbidden() is True
            with pytest.raises(RuntimeError, match="forbid_sync"):
                torch.gaudi.synchronize(0)
        # Inner scope popped, outer scope still active
        assert torch.gaudi.is_sync_forbidden() is True
        with pytest.raises(RuntimeError, match="forbid_sync"):
            torch.gaudi.synchronize(0)

    assert torch.gaudi.is_sync_forbidden() is False
    torch.gaudi.synchronize(0)



