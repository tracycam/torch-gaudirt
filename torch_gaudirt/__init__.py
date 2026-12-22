# SPDX-License-Identifier: Apache-2.0
"""torch-gaudirt: Thin PyTorch PrivateUse1 ('gaudi') peer frontend over GaudiRT v2.0."""

from __future__ import annotations

import atexit
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType

import torch


def _load_ext() -> ModuleType:
    if "torch_gaudirt._C" in sys.modules:
        return sys.modules["torch_gaudirt._C"]
    pkg_dir = Path(__file__).resolve().parent
    search_dirs = []
    env_dir = os.environ.get("TORCH_GAUDIRT_BUILD_DIR", "").strip()
    if env_dir:
        search_dirs.append(Path(env_dir))
    search_dirs.extend([pkg_dir, pkg_dir.parent / "build"])
    for d in search_dirs:
        if not d.is_dir():
            continue
        for cand in sorted(d.glob("_C*.so")):
            spec = importlib.util.spec_from_file_location("torch_gaudirt._C", cand)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["torch_gaudirt._C"] = mod
                spec.loader.exec_module(mod)
                return mod
    raise RuntimeError(
        "torch_gaudirt._C extension not found; build with CMake or set TORCH_GAUDIRT_BUILD_DIR"
    )


_C = _load_ext()

from . import device as _device_mod  # noqa: E402
from .comm import (  # noqa: E402
    GaudiComm,
    GaudiEvent,
    _create_process_group_gaudi,
    empty_comm,
    is_comm_buffer_registered,
    register_comm_buffer,
    unregister_comm_buffer,
)
from .graph import GaudiGraph, GraphSlot, GraphStats, PatchSlotHandle  # noqa: E402
from . import compile  # noqa: E402
from . import ops  # noqa: E402
from . import profiler  # noqa: E402

_REGISTERED = False


def _register_backend() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    torch.utils.rename_privateuse1_backend("gaudi")
    torch._register_device_module("gaudi", _device_mod)
    torch.utils.generate_methods_for_privateuse1_backend(
        for_tensor=True, for_module=True, for_storage=True
    )
    if torch.distributed.is_available():
        torch.distributed.Backend.register_backend(
            "gaudi", _create_process_group_gaudi, extended_api=True, devices=["gaudi"]
        )
    compile.register_compile_backend()
    atexit.register(_C.shutdown)
    _REGISTERED = True


_register_backend()

# Re-export core device & graph APIs at top level as well as `torch.gaudi.*`
from .device import (  # noqa: E402
    Comm,
    DeviceProperties,
    Event,
    Stream,
    borrow_grt_context,
    check_device_errors,
    context_id,
    current_device,
    current_stream,
    default_stream,
    device,
    device_count,
    empty_cache,
    forbid_sync,
    get_device_capability,
    get_device_name,
    get_device_properties,
    graph,
    graph_pool_handle,
    grt_context_handle,
    handle_count,
    has_device_support,
    is_available,
    is_capturing,
    is_initialized,
    is_sync_forbidden,
    last_submit_seq,
    max_memory_allocated,
    max_memory_reserved,
    mem_get_info,
    memory_allocated,
    memory_reserved,
    moe_plan,
    prefetch_to_sram,
    record_event,
    reset_peak_memory_stats,
    set_device,
    sram_capacity,
    sram_code_pool_stats,
    sram_scope,
    sram_used,
    stream,
    synchronize,
    wait_event,
)

__all__ = [
    "Comm",
    "DeviceProperties",
    "Event",
    "GaudiComm",
    "GaudiEvent",
    "GaudiGraph",
    "GraphSlot",
    "GraphStats",
    "PatchSlotHandle",
    "Stream",
    "borrow_grt_context",
    "check_device_errors",
    "compile",
    "context_id",
    "current_device",
    "current_stream",
    "default_stream",
    "device",
    "device_count",
    "empty_cache",
    "empty_comm",
    "forbid_sync",
    "get_device_capability",
    "get_device_name",
    "get_device_properties",
    "graph",
    "graph_pool_handle",
    "grt_context_handle",
    "handle_count",
    "has_device_support",
    "is_available",
    "is_capturing",
    "is_comm_buffer_registered",
    "is_initialized",
    "is_sync_forbidden",
    "last_submit_seq",
    "max_memory_allocated",
    "max_memory_reserved",
    "mem_get_info",
    "memory_allocated",
    "memory_reserved",
    "moe_plan",
    "ops",
    "prefetch_to_sram",
    "profiler",
    "record_event",
    "register_comm_buffer",
    "reset_peak_memory_stats",
    "set_device",
    "sram_capacity",
    "sram_code_pool_stats",
    "sram_scope",
    "sram_used",
    "stream",
    "synchronize",
    "unregister_comm_buffer",
    "wait_event",
]
