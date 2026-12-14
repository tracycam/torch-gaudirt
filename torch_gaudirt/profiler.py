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
            f"DeviceActive={s.get('device_active_ms', 0.0):.3f} ms | "
            f"HostBubble={s.get('host_bubble_ms', 0.0):.3f} ms ({s.get('bubble_pct', 0.0):.1f}%) | "
            f"Dispatches={s.get('total_dispatches', 0)} (HW_TS={s.get('hw_timestamps_resolved', 0)}) | "
            f"MME={s.get('total_mme_ops', 0)} TPC={s.get('total_tpc_ops', 0)} EDMA={s.get('total_edma_ops', 0)}"
        ),
    ]
    cats = data.get("categories", [])
    if cats:
        lines.append("Categories:")
        for c in cats:
            lines.append(
                f"  {c['category']:<8s} hw={c['hw_ms']:8.3f} ms ({c['active_pct']:5.1f}%) "
                f"disp={c['dispatches']:5d} mme={c['mme_ops']:5d} tpc={c['tpc_ops']:5d} edma={c['edma_ops']:4d}"
            )
    gr = data.get("graph_replays", {})
    if gr.get("replays", 0) > 0:
        lines.append(
            f"GraphReplays={gr['replays']}: total={gr['total_hw_ms']:.3f} ms | "
            f"Compute={gr['compute_hw_ms']:.3f} ms ({gr['compute_pct']:.1f}%, {gr['compute_segments']} segs) | "
            f"Comm={gr['comm_hw_ms']:.3f} ms ({gr['comm_pct']:.1f}%, {gr['comm_steps']} steps, "
            f"{gr['rdma_gbps']:.1f} Gbps)"
        )
    scopes = data.get("scopes", [])[:top_k]
    if scopes:
        lines.append(f"Top {len(scopes)} Scopes (by self_hw_ms):")
        lines.append(f"  {'Scope':<42s} {'Calls':>6s} {'Self ms':>9s} {'Pct':>6s} {'Incl ms':>9s} {'Host ms':>9s} {'MME':>5s} {'TPC':>5s}")
        for sc in scopes:
            lines.append(
                f"  {sc['name'][:42]:<42s} {sc['calls']:6d} {sc['self_hw_ms']:9.3f} "
                f"{sc['self_pct']:5.1f}% {sc['incl_hw_ms']:9.3f} {sc['host_ms']:9.3f} "
                f"{sc['mme_ops']:5d} {sc['tpc_ops']:5d}"
            )
    return "\n".join(lines)
