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
    idx = _norm_dev(device)
    if reset_stats:
        _C.profiler_reset(idx)
    _C.profiler_set_enabled(idx, True)


def disable(device: Optional[Union[int, str, torch.device]] = None) -> None:
    _C.profiler_set_enabled(_norm_dev(device), False)


def reset(device: Optional[Union[int, str, torch.device]] = None) -> None:
    _C.profiler_reset(_norm_dev(device))


def is_enabled(device: Optional[Union[int, str, torch.device]] = None) -> bool:
    if not _C.profiler_any_enabled():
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
    if not _C.profiler_any_enabled():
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
    if not isinstance(data, dict):
        data = {}
    s = data.get("summary") or {}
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
            f"Dispatches={s.get('total_dispatches') or 0} (HW_TS={s.get('hw_timestamps_resolved') or 0}){tc_tag}"
        ),
    ]
    rf = data.get("roofline") or {}
    if rf:
        peaks = rf.get("peaks") or {}
        mme = rf.get("mme") or {}
        tpc = rf.get("tpc") or {}
        hbm = rf.get("hbm") or {}
        cm = rf.get("comm") or {}
        peak_hbm_gbs = peaks.get("hbm_gbs")
        peak_hbm_str = f"{peak_hbm_gbs:.0f} GB/s" if peak_hbm_gbs is not None else "N/A"
        lines.append("Roofline Hardware Utilization:")
        if mme.get("flops_accounting_complete", True):
            pred_exec = int(mme.get("predicated_executed_mme_ops") or 0)
            pred_skip = int(mme.get("predicated_skipped_mme_ops") or 0)
            pred_tag = (
                f", PredExec={pred_exec}/{pred_exec + pred_skip}"
                if (pred_exec + pred_skip) > 0
                else ""
            )
            fp16_f = mme.get("fp16_flops") or 0
            fp16_tag = f", FP16={fp16_f/1e12:.3f} TF" if fp16_f > 0 else ""
            ku = mme.get("mme_kernel_util_pct")
            ku_str = f"{ku:5.2f}%" if ku is not None else "UNKNOWN"
            lines.append(
                f"  MME : {_fmt(mme.get('achieved_tflops'), '6.2f', 'UNKNOWN')} TFLOPS "
                f"(WeightedPeakUtil={_fmt(mme.get('peak_util_pct'), '5.2f', 'UNKNOWN')}%, "
                f"MmeKernelUtil={ku_str}, "
                f"BF16={(mme.get('bf16_flops') or 0)/1e12:.3f} TF{fp16_tag}, "
                f"FP8={(mme.get('fp8_flops') or 0)/1e12:.3f} TF{pred_tag})"
            )
        else:
            known_m = int(mme.get("known_mme_ops") or 0)
            unk_m = (
                int(mme.get("predicated_unknown_mme_ops") or 0)
                + int(mme.get("unknown_dtype_mme_ops") or 0)
                + int(mme.get("unaccounted_mme_ops") or 0)
            )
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
                f"  HBM : {_fmt(hbm.get('achieved_gbs'), '7.1f', 'UNKNOWN')} GB/s "
                f"(PeakUtil={_fmt(hbm.get('peak_util_pct'), '5.2f', 'UNKNOWN')}% of {peak_hbm_str}, "
                f"Necessary={(hbm.get('necessary_bytes') or 0)/1e9:.3f} GB) | "
                f"TPC_EffHBM={_fmt(tpc.get('effective_hbm_gbs'), '6.1f')} GB/s"
            )
        else:
            k_ops = int(hbm.get("known_ops") or 0)
            u_ops = int(hbm.get("unknown_ops") or 0)
            lines.append(
                f"  HBM : UNKNOWN (incomplete: {k_ops}/{k_ops + u_ops} ops known, "
                f"{hbm.get('unknown_dispatches') or 0} unknown dispatches, cov={_fmt(hbm.get('coverage_pct'), '5.1f')}%; "
                f"KnownLowerBound={_fmt(hbm.get('known_lower_bound_gbs'), '6.1f')} GB/s / {(hbm.get('necessary_bytes') or 0)/1e9:.3f} GB) | "
                f"TPC_EffHBM={_fmt(tpc.get('effective_hbm_gbs'), '6.1f')} GB/s"
            )
        phys_str = ""
        if (cm.get("hw_intervals_resolved") or 0) > 0:
            rtr_ms = cm.get("comm_rtr_wait_ms")
            rtr_tag = f", RTR={rtr_ms:.3f} ms" if (rtr_ms is not None and rtr_ms > 0.0) else ""
            phys_str = (
                f", PhysNIC={_fmt(cm.get('nic_physical_active_ms'), '.3f')} ms{rtr_tag} "
                f"(PhysOverlap={_fmt(cm.get('physical_overlap_ms'), '.3f')} ms / "
                f"{_fmt(cm.get('physical_overlap_pct'), '4.1f')}%, "
                f"PhysTxBW={_fmt(cm.get('nic_physical_tx_gbs'), '.1f')} GB/s)"
            )
        lines.append(
            f"  NIC : ExposedComm={_fmt(cm.get('exposed_comm_ms'), '.3f')} ms "
            f"({_fmt(cm.get('exposed_comm_pct'), '4.1f')}% active; "
            f"Serial={cm.get('serial_count') or 0}/{_fmt(cm.get('serial_comm_ms'), '.3f')}ms, "
            f"Overlapped={cm.get('overlapped_count') or 0}/{_fmt(cm.get('overlapped_exposed_comm_ms'), '.3f')}ms), "
            f"OverlapWindow={_fmt(cm.get('overlap_compute_window_ms'), '.3f')} ms, "
            f"EffBW={_fmt(cm.get('effective_exposed_gbs'), '.1f')} GB/s (Span={_fmt(cm.get('effective_span_gbs'), '.1f')} GB/s)"
            f"{phys_str}"
        )
    cats = data.get("categories") or []
    if cats:
        lines.append("Category Time Shares (NOT compute utilization):")
        for c in cats:
            if not c:
                continue
            cat_name = str(c.get("category") if c.get("category") is not None else "unknown")
            lines.append(
                f"  {cat_name:<8s} hw={_fmt(c.get('hw_ms'), '8.3f')} ms ({_fmt(c.get('time_share_pct'), '5.1f')}% time) "
                f"disp={int(c.get('dispatches') or 0):5d} mme={int(c.get('mme_ops') or 0):5d} tpc={int(c.get('tpc_ops') or 0):5d} "
                f"eff_tf={_fmt(c.get('effective_tflops'), '6.2f')} hbm={_fmt(c.get('hbm_gbs'), '6.1f')} GB/s"
            )
    gr = data.get("graph_replays") or {}
    if (gr.get("replays") or 0) > 0:
        lines.append(
            f"GraphReplays={gr['replays']}: total={_fmt(gr.get('total_hw_ms'), '.3f')} ms | "
            f"Compute={_fmt(gr.get('compute_hw_ms'), '.3f')} ms ({_fmt(gr.get('compute_pct'), '.1f')}%, {gr.get('compute_segments') or 0} segs) | "
            f"ExposedComm={_fmt(gr.get('exposed_comm_hw_ms'), '.3f')} ms "
            f"({_fmt(gr.get('exposed_comm_pct'), '.1f')}%, "
            f"serial={gr.get('serial_comm_steps') or 0}, "
            f"overlapped={gr.get('overlapped_comm_steps') or 0}) | "
            f"OverlapWindow={_fmt(gr.get('overlap_compute_window_ms'), '.3f')} ms"
        )
        steps = [st for st in (gr.get("steps") or []) if st]
        if steps:
            steps_sorted = sorted(
                steps,
                key=lambda st: st.get("avg_hw_ms") if st.get("avg_hw_ms") is not None else -1.0,
                reverse=True,
            )[: min(top_k, 16)]
            lines.append(f"  Top {len(steps_sorted)} Graph Steps (by avg_hw_ms):")
            for st in steps_sorted:
                lbl = st.get("label") or st.get("kind") or "step"
                pe = int(st.get("pred_exec_mme_ops") or 0)
                ps = int(st.get("pred_skip_mme_ops") or 0)
                ptag = f" pred={pe}/{pe + ps}" if (pe + ps) > 0 else ""
                gid = st.get("graph_id")
                gid_str = str(gid) if gid is not None else "?"
                step_val = st.get("step")
                step_str = f"{int(step_val):<3d}" if step_val is not None else "N/A"
                lines.append(
                    f"    g{gid_str}:s{step_str} {lbl[:24]:<24s} "
                    f"avg={_fmt(st.get('avg_hw_ms'), '7.3f')} ms x{int(st.get('count') or 0)} "
                    f"mme={int(st.get('mme_ops') or 0)} tpc={int(st.get('tpc_ops') or 0)} "
                    f"edma={int(st.get('edma_ops') or 0)}{ptag}"
                )
    scopes = (data.get("scopes") or [])[:top_k]
    if scopes:
        lines.append(f"Top {len(scopes)} Scopes (by self_hw_ms):")
        lines.append(f"  {'Scope':<42s} {'Calls':>6s} {'Self ms':>9s} {'Time%':>6s} {'Incl ms':>9s} {'TFLOPS':>7s} {'HBM GB/s':>9s}")
        for sc in scopes:
            if not sc:
                continue
            sc_name = str(sc.get("name") if sc.get("name") is not None else "unnamed")
            lines.append(
                f"  {sc_name[:42]:<42s} {int(sc.get('calls') or 0):6d} {_fmt(sc.get('self_hw_ms'), '9.3f')} "
                f"{_fmt(sc.get('self_pct'), '5.1f')}% {_fmt(sc.get('incl_hw_ms'), '9.3f')} "
                f"{_fmt(sc.get('tflops'), '7.2f')} {_fmt(sc.get('hbm_gbs'), '9.1f')}"
            )
    return "\n".join(lines)
