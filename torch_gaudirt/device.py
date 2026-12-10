# SPDX-License-Identifier: Apache-2.0
"""`torch.gaudi` device module registered with PyTorch PrivateUse1."""

from __future__ import annotations

from typing import Optional, Union

import torch

from . import _C
from .comm import (
    GaudiComm,
    GaudiEvent,
    empty_comm,
    is_comm_buffer_registered,
    register_comm_buffer,
    unregister_comm_buffer,
)
from .graph import GaudiGraph

Comm = GaudiComm
Event = GaudiEvent


def _normalize_device_index(device: Optional[Union[int, str, torch.device]] = None) -> int:
    if device is None:
        return int(_C.current_device())
    if isinstance(device, int):
        return int(device)
    if isinstance(device, torch.device):
        return int(device.index) if device.index is not None else int(_C.current_device())
    if isinstance(device, str):
        d = torch.device(device)
        return int(d.index) if d.index is not None else int(_C.current_device())
    raise TypeError(f"Unsupported device specifier: {device!r}")


def has_device_support() -> bool:
    return bool(_C.has_device_support())


def is_available() -> bool:
    return has_device_support() and int(_C.device_count()) > 0


def device_count() -> int:
    return int(_C.device_count())


def current_device() -> int:
    return int(_C.current_device())


def set_device(device: Union[int, str, torch.device]) -> None:
    _C.set_device(_normalize_device_index(device))


def synchronize(device: Optional[Union[int, str, torch.device]] = None) -> None:
    _C.synchronize(_normalize_device_index(device))


def grt_context_handle(device: Optional[Union[int, str, torch.device]] = None) -> int:
    """Return the shared native GaudiRT L3a `grt_context_t*` handle for zero-copy peer interop."""
    return int(_C.grt_context_handle(_normalize_device_index(device)))


def borrow_grt_context(device: Union[int, str, torch.device], grt_handle: int) -> None:
    """Attach an existing `grt_context_t*` owned by a peer frontend (e.g. FlashInferGaudi)."""
    _C.borrow_grt_context(_normalize_device_index(device), int(grt_handle))


def context_id(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.context_id(_normalize_device_index(device)))


def handle_count(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.handle_count(_normalize_device_index(device)))


def last_submit_seq(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.last_submit_seq(_normalize_device_index(device)))


def sram_capacity(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.sram_capacity(_normalize_device_index(device)))


def sram_used(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.sram_used(_normalize_device_index(device)))


def memory_allocated(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.memory_allocated(_normalize_device_index(device)))


def max_memory_allocated(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.max_memory_allocated(_normalize_device_index(device)))


def is_capturing(device: Optional[Union[int, str, torch.device]] = None) -> bool:
    return bool(_C.is_capturing(_normalize_device_index(device)))


def moe_plan(
    num_tokens: int,
    hidden_dim: int,
    inter_dim: int,
    num_experts: int,
    top_k: int,
    *,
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
    sram_capacity_bytes: Optional[int] = None,
) -> dict:
    return dict(
        _C.moe_plan(
            num_tokens, hidden_dim, inter_dim, num_experts, top_k,
            local_begin, local_experts, quant_mode, scoring_mode, act_mode, exec_mode,
            mme_capacity, renormalize, routed_scale, clamp_limit, sram_capacity_bytes,
        )
    )


def graph(device: Optional[Union[int, str, torch.device]] = None) -> GaudiGraph:
    """Return a composable single-graph Stream Capture context manager (`with torch.gaudi.graph() as g:`)."""
    return GaudiGraph(_normalize_device_index(device))


def record_event(device: Optional[Union[int, str, torch.device]] = None) -> GaudiEvent:
    """Record a completion/capture event on `device`'s Compute Stream."""
    return GaudiEvent(int(_C.event_record_compute(_normalize_device_index(device))))


def wait_event(
    event: GaudiEvent,
    device: Optional[Union[int, str, torch.device]] = None,
) -> None:
    """Order `device`'s Compute Stream after `event` (Join edge in Eager & Graph)."""
    if not isinstance(event, GaudiEvent):
        raise TypeError("torch.gaudi.wait_event: event must be a GaudiEvent")
    _C.stream_wait_event(_normalize_device_index(device), event._require_handle())


# PyTorch PrivateUse1 hooks expected by `torch.cuda`-like device utilities
def _is_in_bad_fork() -> bool:
    return False


def manual_seed_all(seed: int) -> None:
    pass
