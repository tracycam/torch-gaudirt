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


def format_table(data: Optional[Dict[str, Any]] = None, *, top_k: int = 25) -> str:
    if data is None:
        data = summary()
    s = data.get("summary", {})
    lines = [
        (
            f"Wall={s.get('total_wall_ms', 0.0):.3f} ms | "
            f"DeviceActive={s.get('device_active_ms', 0.0):.3f} ms "
            f"(Compute={s.get('compute_active_ms', 0.0):.3f} ms, "
            f"ExposedComm={s.get('exposed_comm_ms', 0.0):.3f} ms, "
            f"OverlapWindow={s.get('overlap_compute_window_ms', 0.0):.3f} ms) | "
            f"HostBubble={s.get('host_bubble_ms', 0.0):.3f} ms ({s.get('bubble_pct', 0.0):.1f}%) | "
            f"Dispatches={s.get('total_dispatches', 0)} (HW_TS={s.get('hw_timestamps_resolved', 0)})"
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
            ku = mme.get("mme_kernel_util_pct")
            ku_str = f"{ku:5.2f}%" if ku is not None else "UNKNOWN"
            lines.append(
                f"  MME : {mme.get('achieved_tflops', 0.0):6.2f} TFLOPS "
                f"(WeightedPeakUtil={mme.get('peak_util_pct', 0.0):5.2f}%, "
                f"MmeKernelUtil={ku_str}, "
                f"BF16={mme.get('bf16_flops', 0)/1e12:.3f} TF, "
                f"FP8={mme.get('fp8_flops', 0)/1e12:.3f} TF{pred_tag})"
            )
        else:
            known_m = int(mme.get("known_mme_ops", 0))
            unk_m = int(mme.get("predicated_unknown_mme_ops", 0))
            lines.append(
                f"  MME : UNKNOWN (incomplete: {known_m}/{known_m + unk_m} ops known, "
                f"cov={mme.get('coverage_pct', 0.0):5.1f}%; "
                f"KnownLowerBound={mme.get('known_lower_bound_tflops', 0.0):6.2f} TFLOPS / "
                f"{mme.get('known_lower_bound_peak_util_pct', 0.0):5.2f}%, "
                f"UpperBound={mme.get('upper_bound_tflops', 0.0):6.2f} TFLOPS / "
                f"{mme.get('upper_bound_peak_util_pct', 0.0):5.2f}%)"
            )
        if hbm.get("accounting_complete", True):
            lines.append(
                f"  HBM : {hbm.get('achieved_gbps', 0.0):7.1f} GB/s "
                f"(PeakUtil={hbm.get('peak_util_pct', 0.0):5.2f}% of 2450 GB/s, "
                f"Necessary={hbm.get('necessary_bytes', 0)/1e9:.3f} GB) | "
                f"TPC_EffHBM={tpc.get('effective_hbm_gbps', 0.0):6.1f} GB/s"
            )
        else:
            lines.append(
                f"  HBM : UNKNOWN (incomplete: {hbm.get('known_ops', 0)}/{hbm.get('known_ops', 0) + hbm.get('unknown_ops', 0)} ops known, "
                f"{hbm.get('unknown_dispatches', 0)} unknown dispatches, cov={hbm.get('coverage_pct', 0.0):5.1f}%; "
                f"KnownLowerBound={hbm.get('known_lower_bound_gbps', 0.0):6.1f} GB/s / {hbm.get('necessary_bytes', 0)/1e9:.3f} GB) | "
                f"TPC_EffHBM(known)={tpc.get('effective_hbm_gbps', 0.0):6.1f} GB/s"
            )
        phys_str = ""
        if cm.get("hw_intervals_resolved", 0) > 0:
            phys_str = (
                f", PhysNIC={cm.get('nic_physical_active_ms', 0.0):.3f} ms "
                f"(PhysOverlap={cm.get('physical_overlap_ms', 0.0):.3f} ms / "
                f"{cm.get('physical_overlap_pct', 0.0):4.1f}%, "
                f"PhysTxBW={cm.get('nic_physical_tx_gbs', 0.0):.1f} GB/s)"
            )
        lines.append(
            f"  NIC : ExposedComm={cm.get('exposed_comm_ms', 0.0):.3f} ms "
            f"({cm.get('exposed_comm_pct', 0.0):4.1f}% active; "
            f"Serial={cm.get('serial_count', 0)}/{cm.get('serial_comm_ms', 0.0):.3f}ms, "
            f"Overlapped={cm.get('overlapped_count', 0)}/{cm.get('overlapped_exposed_comm_ms', 0.0):.3f}ms), "
            f"OverlapWindow={cm.get('overlap_compute_window_ms', 0.0):.3f} ms, "
            f"EffBW={cm.get('effective_exposed_gbs', 0.0):.1f} GB/s (Span={cm.get('effective_span_gbs', 0.0):.1f} GB/s)"
            f"{phys_str}"
        )
    cats = data.get("categories", [])
    if cats:
        lines.append("Category Time Shares (NOT compute utilization):")
        for c in cats:
            share = c.get("time_share_pct", c.get("active_pct", 0.0))
            lines.append(
                f"  {c['category']:<8s} hw={c['hw_ms']:8.3f} ms ({share:5.1f}% time) "
                f"disp={c['dispatches']:5d} mme={c['mme_ops']:5d} tpc={c['tpc_ops']:5d} "
                f"eff_tf={c.get('effective_tflops', 0.0):6.2f} hbm={c.get('hbm_gbps', 0.0):6.1f} GB/s"
            )
    gr = data.get("graph_replays", {})
    if gr.get("replays", 0) > 0:
        lines.append(
            f"GraphReplays={gr['replays']}: total={gr['total_hw_ms']:.3f} ms | "
            f"Compute={gr['compute_hw_ms']:.3f} ms ({gr['compute_pct']:.1f}%, {gr['compute_segments']} segs) | "
            f"ExposedComm={gr.get('exposed_comm_hw_ms', gr.get('comm_hw_ms', 0.0)):.3f} ms "
            f"({gr.get('exposed_comm_pct', gr.get('comm_pct', 0.0)):.1f}%, "
            f"serial={gr.get('serial_comm_steps', gr.get('comm_steps', 0))}, "
            f"overlapped={gr.get('overlapped_comm_steps', 0)}) | "
            f"OverlapWindow={gr.get('overlap_compute_window_ms', 0.0):.3f} ms"
        )
    scopes = data.get("scopes", [])[:top_k]
    if scopes:
        lines.append(f"Top {len(scopes)} Scopes (by self_hw_ms):")
        lines.append(f"  {'Scope':<42s} {'Calls':>6s} {'Self ms':>9s} {'Time%':>6s} {'Incl ms':>9s} {'TFLOPS':>7s} {'HBM GB/s':>9s}")
        for sc in scopes:
            lines.append(
                f"  {sc['name'][:42]:<42s} {sc['calls']:6d} {sc['self_hw_ms']:9.3f} "
                f"{sc['self_pct']:5.1f}% {sc['incl_hw_ms']:9.3f} "
                f"{sc.get('tflops', 0.0):7.2f} {sc.get('hbm_gbps', 0.0):9.1f}"
            )
    return "\n".join(lines)
