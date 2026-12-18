# SPDX-License-Identifier: Apache-2.0
"""Zero-stall hardware completion-group timestamp profiler for `torch.gaudi`."""

from __future__ import annotations

from contextlib import contextmanager
import json
from typing import Any, Dict, Iterator, Optional, Union

import torch

from . import _C

_CATEGORY_MAP = {
    "other": 0,
    "mme": 1,
    "tpc": 2,
    "edma": 3,
    "comm": 4,
    "graph": 5,
    "host": 6,
}

_ANY_ENABLED = False


def _norm_dev(device: Optional[Union[int, str, torch.device]]) -> int:
    if device is None:
        return -1
    if isinstance(device, int):
        return device
    if isinstance(device, torch.device):
        return -1 if device.index is None else int(device.index)
    if isinstance(device, str):
        if ":" in device:
            return int(device.split(":", 1)[1])
        return -1
    raise TypeError(f"Unsupported device specification: {device!r}")


def enable(device: Optional[Union[int, str, torch.device]] = None, *, reset_stats: bool = True) -> None:
    global _ANY_ENABLED
    idx = _norm_dev(device)
    if reset_stats:
        _C.profiler_reset(idx)
    _C.profiler_set_enabled(idx, True)
    _ANY_ENABLED = True


def disable(device: Optional[Union[int, str, torch.device]] = None) -> None:
    global _ANY_ENABLED
    idx = _norm_dev(device)
    _C.profiler_set_enabled(idx, False)
    _ANY_ENABLED = any(_C.profiler_is_enabled(i) for i in range(8))


def reset(device: Optional[Union[int, str, torch.device]] = None) -> None:
    _C.profiler_reset(_norm_dev(device))


def is_enabled(device: Optional[Union[int, str, torch.device]] = None) -> bool:
    if not _ANY_ENABLED:
        return False
    return bool(_C.profiler_is_enabled(_norm_dev(device)))


@contextmanager
def scope(
    name: str,
    *,
    category: str = "other",
    flops: int = 0,
    hbm_bytes: int = 0,
    comm_bytes: int = 0,
    device: Optional[Union[int, str, torch.device]] = None,
) -> Iterator[None]:
    if not _ANY_ENABLED:
        yield
        return
    idx = _norm_dev(device)
    cat = _CATEGORY_MAP.get(category, 0)
    handle = int(_C.profiler_scope_begin(idx, name, cat, int(flops), int(hbm_bytes), int(comm_bytes)))
    try:
        yield
    finally:
        if handle != 0:
            _C.profiler_scope_end(idx, handle)


def export_json(device: Optional[Union[int, str, torch.device]] = None) -> str:
    return str(_C.profiler_export_json(_norm_dev(device)))


def summary(device: Optional[Union[int, str, torch.device]] = None) -> Dict[str, Any]:
    return json.loads(export_json(device))


def _fmt(v: Any, spec: str, na: str = "N/A") -> str:
    if v is None:
        return na
    return format(v, spec)


def format_table(data: Optional[Dict[str, Any]] = None, *, top_k: int = 25) -> str:
    if data is None:
        data = summary()
    s = data.get("summary", {})
    ov_tag = ""
    ov_ms = s.get("profiler_overhead_ms")
    if ov_ms is not None and ov_ms > 0.0:
        ov_tag = f" | ProfOverhead={ov_ms:.3f} ms"
    tc_tag = "" if s.get("timing_complete", True) else " [INCOMPLETE TIMING]"
    lines = [
        (
            f"Wall={_fmt(s.get('total_wall_ms'), '.3f')} ms | "
            f"DeviceActive={_fmt(s.get('device_active_ms'), '.3f')} ms "
            f"(Compute={_fmt(s.get('compute_active_ms'), '.3f')} ms, "
            f"ExposedComm={_fmt(s.get('exposed_comm_ms'), '.3f')} ms, "
            f"OverlapWindow={_fmt(s.get('overlap_compute_window_ms'), '.3f')} ms) | "
            f"HostBubble={_fmt(s.get('host_bubble_ms'), '.3f')} ms ({_fmt(s.get('bubble_pct'), '.1f')}%)"
            f"{ov_tag} | "
            f"Dispatches={s.get('total_dispatches', 0)} (HW_TS={s.get('hw_timestamps_resolved', 0)}){tc_tag}"
        ),
    ]
    rf = data.get("roofline")
    if rf:
        mme = rf.get("mme", {})
        tpc = rf.get("tpc", {})
        hbm = rf.get("hbm", {})
        cm = rf.get("comm", {})
        lines.append("Roofline Hardware Utilization:")
        if mme.get("flops_accounting_complete", True):
            pred_exec = int(mme.get("predicated_executed_mme_ops", 0))
            pred_skip = int(mme.get("predicated_skipped_mme_ops", 0))
            pred_tag = (
                f", PredExec={pred_exec}/{pred_exec + pred_skip}"
                if (pred_exec + pred_skip) > 0
                else ""
            )
            fp16_f = mme.get("fp16_flops", 0) or 0
            fp16_tag = f", FP16={fp16_f/1e12:.3f} TF" if fp16_f > 0 else ""
            ku = mme.get("mme_kernel_util_pct")
            ku_str = f"{ku:5.2f}%" if ku is not None else "UNKNOWN"
            lines.append(
                f"  MME : {_fmt(mme.get('achieved_tflops'), '6.2f', 'UNKNOWN')} TFLOPS "
                f"(WeightedPeakUtil={_fmt(mme.get('peak_util_pct'), '5.2f', 'UNKNOWN')}%, "
                f"MmeKernelUtil={ku_str}, "
                f"BF16={(mme.get('bf16_flops', 0) or 0)/1e12:.3f} TF{fp16_tag}, "
                f"FP8={(mme.get('fp8_flops', 0) or 0)/1e12:.3f} TF{pred_tag})"
            )
        else:
            known_m = int(mme.get("known_mme_ops", 0))
            unk_m = int(mme.get("predicated_unknown_mme_ops", 0)) + int(mme.get("unknown_dtype_mme_ops", 0))
            lines.append(
                f"  MME : UNKNOWN (incomplete: {known_m}/{known_m + unk_m} ops known, "
                f"cov={_fmt(mme.get('coverage_pct'), '5.1f')}%; "
                f"KnownLowerBound={_fmt(mme.get('known_lower_bound_tflops'), '6.2f')} TFLOPS / "
                f"{_fmt(mme.get('known_lower_bound_peak_util_pct'), '5.2f')}%, "
                f"UpperBound={_fmt(mme.get('upper_bound_tflops'), '6.2f')} TFLOPS / "
                f"{_fmt(mme.get('upper_bound_peak_util_pct'), '5.2f')}%)"
            )
        if hbm.get("accounting_complete", True):
            lines.append(
                f"  HBM : {_fmt(hbm.get('achieved_gbps'), '7.1f', 'UNKNOWN')} GB/s "
                f"(PeakUtil={_fmt(hbm.get('peak_util_pct'), '5.2f', 'UNKNOWN')}% of 2450 GB/s, "
                f"Necessary={(hbm.get('necessary_bytes', 0) or 0)/1e9:.3f} GB) | "
                f"TPC_EffHBM={_fmt(tpc.get('effective_hbm_gbps'), '6.1f')} GB/s"
            )
        else:
            lines.append(
                f"  HBM : UNKNOWN (incomplete: {hbm.get('known_ops', 0)}/{hbm.get('known_ops', 0) + hbm.get('unknown_ops', 0)} ops known, "
                f"{hbm.get('unknown_dispatches', 0)} unknown dispatches, cov={_fmt(hbm.get('coverage_pct'), '5.1f')}%; "
                f"KnownLowerBound={_fmt(hbm.get('known_lower_bound_gbps'), '6.1f')} GB/s / {(hbm.get('necessary_bytes', 0) or 0)/1e9:.3f} GB) | "
                f"TPC_EffHBM(known)={_fmt(tpc.get('effective_hbm_gbps'), '6.1f')} GB/s"
            )
        phys_str = ""
        if cm.get("hw_intervals_resolved", 0) > 0:
            rtr_ms = cm.get("comm_rtr_wait_ms", 0.0) or 0.0
            rtr_tag = f", RTR={rtr_ms:.3f} ms" if rtr_ms > 0.0 else ""
            phys_str = (
                f", PhysNIC={_fmt(cm.get('nic_physical_active_ms'), '.3f')} ms{rtr_tag} "
                f"(PhysOverlap={_fmt(cm.get('physical_overlap_ms'), '.3f')} ms / "
                f"{_fmt(cm.get('physical_overlap_pct'), '4.1f')}%, "
                f"PhysTxBW={_fmt(cm.get('nic_physical_tx_gbs'), '.1f')} GB/s)"
            )
        lines.append(
            f"  NIC : ExposedComm={_fmt(cm.get('exposed_comm_ms'), '.3f')} ms "
            f"({_fmt(cm.get('exposed_comm_pct'), '4.1f')}% active; "
            f"Serial={cm.get('serial_count', 0)}/{_fmt(cm.get('serial_comm_ms'), '.3f')}ms, "
            f"Overlapped={cm.get('overlapped_count', 0)}/{_fmt(cm.get('overlapped_exposed_comm_ms'), '.3f')}ms), "
            f"OverlapWindow={_fmt(cm.get('overlap_compute_window_ms'), '.3f')} ms, "
            f"EffBW={_fmt(cm.get('effective_exposed_gbs'), '.1f')} GB/s (Span={_fmt(cm.get('effective_span_gbs'), '.1f')} GB/s)"
            f"{phys_str}"
        )
    cats = data.get("categories", [])
    if cats:
        lines.append("Category Time Shares (NOT compute utilization):")
        for c in cats:
            share = c.get("time_share_pct") if "time_share_pct" in c else c.get("active_pct")
            lines.append(
                f"  {c['category']:<8s} hw={_fmt(c.get('hw_ms'), '8.3f')} ms ({_fmt(share, '5.1f')}% time) "
                f"disp={c['dispatches']:5d} mme={c['mme_ops']:5d} tpc={c['tpc_ops']:5d} "
                f"eff_tf={_fmt(c.get('effective_tflops'), '6.2f')} hbm={_fmt(c.get('hbm_gbps'), '6.1f')} GB/s"
            )
    gr = data.get("graph_replays", {})
    if gr.get("replays", 0) > 0:
        lines.append(
            f"GraphReplays={gr['replays']}: total={_fmt(gr.get('total_hw_ms'), '.3f')} ms | "
            f"Compute={_fmt(gr.get('compute_hw_ms'), '.3f')} ms ({_fmt(gr.get('compute_pct'), '.1f')}%, {gr['compute_segments']} segs) | "
            f"ExposedComm={_fmt(gr.get('exposed_comm_hw_ms', gr.get('comm_hw_ms')), '.3f')} ms "
            f"({_fmt(gr.get('exposed_comm_pct', gr.get('comm_pct')), '.1f')}%, "
            f"serial={gr.get('serial_comm_steps', gr.get('comm_steps', 0))}, "
            f"overlapped={gr.get('overlapped_comm_steps', 0)}) | "
            f"OverlapWindow={_fmt(gr.get('overlap_compute_window_ms'), '.3f')} ms"
        )
    scopes = data.get("scopes", [])[:top_k]
    if scopes:
        lines.append(f"Top {len(scopes)} Scopes (by self_hw_ms):")
        lines.append(f"  {'Scope':<42s} {'Calls':>6s} {'Self ms':>9s} {'Time%':>6s} {'Incl ms':>9s} {'TFLOPS':>7s} {'HBM GB/s':>9s}")
        for sc in scopes:
            lines.append(
                f"  {sc['name'][:42]:<42s} {sc['calls']:6d} {_fmt(sc.get('self_hw_ms'), '9.3f')} "
                f"{_fmt(sc.get('self_pct'), '5.1f')}% {_fmt(sc.get('incl_hw_ms'), '9.3f')} "
                f"{_fmt(sc.get('tflops'), '7.2f')} {_fmt(sc.get('hbm_gbps'), '9.1f')}"
            )
    return "\n".join(lines)
