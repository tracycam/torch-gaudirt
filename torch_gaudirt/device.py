# SPDX-License-Identifier: Apache-2.0
"""`torch.gaudi` device module registered with PyTorch PrivateUse1."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import glob
import os
import threading
from typing import Any, Iterator, Optional, Tuple, Union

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


@dataclass(frozen=True)
class DeviceProperties:
    name: str
    major: int
    minor: int
    total_memory: int
    multi_processor_count: int
    uuid: str


class Stream(torch.Stream):
    """Logical execution stream bound to a Gaudi2 device's shared Compute Stream."""

    def __new__(
        cls,
        device: Optional[Union[int, str, torch.device]] = None,
        priority: int = 0,
    ) -> "Stream":
        idx = _normalize_device_index(device)
        obj = super().__new__(cls, device=f"gaudi:{idx}", priority=int(priority))
        obj._device_idx = idx
        obj._priority = int(priority)
        return obj

    def __init__(
        self,
        device: Optional[Union[int, str, torch.device]] = None,
        priority: int = 0,
    ) -> None:
        # Constructed in `__new__` for `torch.Stream` C-extension compatibility.
        pass

    @property
    def device_index(self) -> int:
        return self._device_idx

    @property
    def device(self) -> torch.device:
        return torch.device(f"gaudi:{self._device_idx}")

    def synchronize(self) -> None:
        _C.synchronize(self._device_idx)

    def wait_stream(self, other: "Stream") -> None:
        if other is not None and other.device_index != self._device_idx:
            _C.synchronize(other.device_index)

    def record_event(self, event: Optional[GaudiEvent] = None) -> GaudiEvent:
        if event is None:
            return GaudiEvent(int(_C.event_record_compute(self._device_idx)))
        event.record(self)
        return event

    def wait_event(self, event: GaudiEvent) -> None:
        wait_event(event, self._device_idx)

    def query(self) -> bool:
        return True

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Stream) and self._device_idx == other._device_idx

    def __hash__(self) -> int:
        return hash(("gaudi_stream", self._device_idx))

    def __repr__(self) -> str:
        return f"<torch.gaudi.Stream device='gaudi:{self._device_idx}'>"


class StreamContext:
    """Context manager switching the active Gaudi device to `stream.device`."""

    def __init__(self, stream: Optional[Stream]) -> None:
        self._stream = stream
        self._prev_device: Optional[int] = None

    def __enter__(self) -> Optional[Stream]:
        if self._stream is not None:
            self._prev_device = int(_C.current_device())
            _C.set_device(self._stream.device_index)
        return self._stream

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._prev_device is not None:
            _C.set_device(self._prev_device)
            self._prev_device = None


class _DeviceContext:
    """Context manager switching the current Gaudi device (`with torch.gaudi.device(idx):`)."""

    def __init__(self, device: Optional[Union[int, str, torch.device]]) -> None:
        self._target = _normalize_device_index(device) if device is not None else None
        self._prev: Optional[int] = None

    def __enter__(self) -> None:
        if self._target is not None:
            self._prev = int(_C.current_device())
            _C.set_device(self._target)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._prev is not None:
            _C.set_device(self._prev)
            self._prev = None


def stream(s: Optional[Stream]) -> StreamContext:
    return StreamContext(s)


def current_stream(device: Optional[Union[int, str, torch.device]] = None) -> Stream:
    return Stream(_normalize_device_index(device))


def default_stream(device: Optional[Union[int, str, torch.device]] = None) -> Stream:
    return Stream(_normalize_device_index(device))


def set_stream(s: Stream) -> None:
    if s is not None:
        _C.set_device(s.device_index)


def has_device_support() -> bool:
    return bool(_C.has_device_support())


def is_available() -> bool:
    return has_device_support() and int(_C.device_count()) > 0


def is_initialized(device: Optional[Union[int, str, torch.device]] = None) -> bool:
    idx = -1 if device is None else _normalize_device_index(device)
    return bool(_C.is_initialized(idx))


def device_count() -> int:
    return int(_C.device_count())


def current_device() -> int:
    return int(_C.current_device())


_NUMA_TLS = threading.local()
_INITIAL_CPU_AFFINITY: Optional[set[int]] = None
_INITIAL_CPU_AFFINITY_PID: int = -1


def _parse_cpulist(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.update(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _bind_device_numa_affinity(module_id: int) -> None:
    """Best-effort bind calling thread's CPU affinity to the card's local PCIe NUMA node."""
    global _INITIAL_CPU_AFFINITY, _INITIAL_CPU_AFFINITY_PID
    if os.environ.get("GAUDI_DISABLE_NUMA_AFFINITY") == "1":
        return
    if not hasattr(os, "sched_setaffinity") or not hasattr(os, "sched_getaffinity"):
        return
    pid = os.getpid()
    if getattr(_NUMA_TLS, "bound_pid", -1) == pid and getattr(_NUMA_TLS, "bound_device", None) == module_id:
        return
    try:
        if _INITIAL_CPU_AFFINITY is None or _INITIAL_CPU_AFFINITY_PID != pid:
            _INITIAL_CPU_AFFINITY = set(os.sched_getaffinity(0))
            _INITIAL_CPU_AFFINITY_PID = pid
        numa_node: Optional[int] = None
        for mod_path in sorted(glob.glob("/sys/class/accel/accel*/device/module_id")):
            with open(mod_path, "r", encoding="utf-8") as f:
                if int(f.read().strip()) != int(module_id):
                    continue
            numa_path = os.path.join(os.path.dirname(mod_path), "numa_node")
            if os.path.exists(numa_path):
                with open(numa_path, "r", encoding="utf-8") as nf:
                    val = int(nf.read().strip())
                if val >= 0:
                    numa_node = val
            break
        if numa_node is None:
            return
        cpulist_path = f"/sys/devices/system/node/node{numa_node}/cpulist"
        if not os.path.exists(cpulist_path):
            return
        with open(cpulist_path, "r", encoding="utf-8") as cf:
            numa_cpus = _parse_cpulist(cf.read())
        target = numa_cpus & _INITIAL_CPU_AFFINITY
        if target:
            os.sched_setaffinity(0, target)
            _NUMA_TLS.bound_pid = pid
            _NUMA_TLS.bound_device = module_id
    except (OSError, ValueError):
        pass


def set_device(device: Union[int, str, torch.device]) -> None:
    idx = _normalize_device_index(device)
    _C.set_device(idx)
    _bind_device_numa_affinity(idx)


def synchronize(device: Optional[Union[int, str, torch.device]] = None) -> None:
    _C.synchronize(_normalize_device_index(device))


def check_device_errors(device: Optional[Union[int, str, torch.device]] = None) -> None:
    """Synchronize and check/clear sticky device indexing OOB errors (raises IndexError if tripped)."""
    _C.check_device_errors(_normalize_device_index(device))


def is_sync_forbidden() -> bool:
    """Return True if the calling thread is inside a `torch.gaudi.forbid_sync()` scope."""
    return bool(_C.is_sync_forbidden())


@contextlib.contextmanager
def forbid_sync() -> Iterator[None]:
    """Forbid host-device synchronization (sync, D2H readback, .item(), event.synchronize) on this thread."""
    _C._push_forbid_sync()
    try:
        yield
    finally:
        _C._pop_forbid_sync()


def empty_cache(device: Optional[Union[int, str, torch.device]] = None) -> None:
    _C.empty_cache(_normalize_device_index(device))


def mem_get_info(device: Optional[Union[int, str, torch.device]] = None) -> Tuple[int, int]:
    free_b, total_b = _C.mem_get_info(_normalize_device_index(device))
    return int(free_b), int(total_b)


def get_device_name(device: Optional[Union[int, str, torch.device]] = None) -> str:
    _ = _normalize_device_index(device)
    return "Intel Gaudi 2 (HL-225)"


def get_device_capability(device: Optional[Union[int, str, torch.device]] = None) -> Tuple[int, int]:
    _ = _normalize_device_index(device)
    return (2, 0)


def get_device_properties(device: Optional[Union[int, str, torch.device]] = None) -> DeviceProperties:
    idx = _normalize_device_index(device)
    # Query live driver HBM total ONLY if this process already owns a compute context
    # on `idx`; never open an exclusive `/dev/accel/accel*` compute fd merely to inspect
    # static device properties (e.g. from a multi-process launcher parent).
    total_mem = 96 * 1024 * 1024 * 1024
    if has_device_support() and is_initialized(idx):
        try:
            _, total_mem = mem_get_info(idx)
        except Exception:
            pass
    return DeviceProperties(
        name=get_device_name(idx),
        major=2,
        minor=0,
        total_memory=int(total_mem),
        multi_processor_count=24,
        uuid=f"gaudi2-hl225-mod{idx}",
    )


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


def sram_code_pool_stats(device: Optional[Union[int, str, torch.device]] = None) -> dict[str, int]:
    """Return live on-chip SRAM TPC kernel code pool residency, dedup, and HBM spill stats."""
    return dict(_C.sram_code_pool_stats(_normalize_device_index(device)))


@contextlib.contextmanager
def sram_scope(device: Optional[Union[int, str, torch.device]] = None) -> Iterator[int]:
    """RAII scope for on-chip SRAM bump allocations (`prefetch_to_sram`); restores mark on exit."""
    idx = _normalize_device_index(device)
    mark = int(_C.sram_mark(idx))
    try:
        yield mark
    finally:
        _C.sram_restore(mark, idx)


def prefetch_to_sram(tensor: torch.Tensor, *, alignment: int = 256) -> torch.Tensor:
    """Asynchronously prefetch a contiguous HBM tensor into on-chip SRAM via 5x Compute EDMA.

    Overlaps concurrently with in-flight async RDMA collectives on `Comm::stream()`.
    Returns a non-owning Gaudi tensor view backed by the `SramArena` slice (valid until
    the enclosing `sram_scope()` exits). Fails fast on already-SRAM sources or SRAM OOM.
    """
    return _C.prefetch_to_sram(tensor, int(alignment))


def memory_allocated(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.memory_allocated(_normalize_device_index(device)))


def max_memory_allocated(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.max_memory_allocated(_normalize_device_index(device)))


def memory_reserved(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.memory_reserved(_normalize_device_index(device)))


def max_memory_reserved(device: Optional[Union[int, str, torch.device]] = None) -> int:
    return int(_C.max_memory_reserved(_normalize_device_index(device)))


def reset_peak_memory_stats(device: Optional[Union[int, str, torch.device]] = None) -> None:
    _C.reset_peak_memory_stats(_normalize_device_index(device))


def is_capturing(device: Optional[Union[int, str, torch.device]] = None) -> bool:
    return bool(_C.is_capturing(_normalize_device_index(device)))


def is_current_stream_capturing(device: Optional[Union[int, str, torch.device]] = None) -> bool:
    return is_capturing(device)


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


def graph_pool_handle() -> int:
    """Return a private capture-pool handle shared across non-overlapping `torch.gaudi.graph` captures."""
    return int(_C.graph_pool_handle())


def graph(
    device: Optional[Union[int, str, torch.device]] = None,
    pool: Optional[int] = None,
) -> GaudiGraph:
    """Return a composable single-graph Stream Capture context manager (`with torch.gaudi.graph() as g:`)."""
    return GaudiGraph(_normalize_device_index(device), pool=pool)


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


def host_register(
    ptr_or_tensor: Union[int, torch.Tensor],
    nbytes: Optional[int] = None,
    device: Optional[Union[int, str, torch.device]] = None,
) -> int:
    """Map caller-owned CPU memory into Gaudi2 PMMU VA space for zero-copy PDMA and TPC reads.

    Accepts either a contiguous CPU `torch.Tensor` (including zero-copy `torch.frombuffer(mmap, ...)`
    views) or a raw integer host pointer with explicit `nbytes`. Returns the mapped 64-bit Gaudi2
    PMMU device VA (`0xfff0_...`). Caller must keep the host memory mapped until `host_unregister()`.
    """
    if isinstance(ptr_or_tensor, torch.Tensor):
        if ptr_or_tensor.device.type != "cpu":
            raise ValueError(
                f"torch.gaudi.host_register: expected a CPU tensor, got {ptr_or_tensor.device}"
            )
        if not ptr_or_tensor.is_contiguous():
            raise ValueError("torch.gaudi.host_register: CPU tensor must be contiguous")
        host_ptr = int(ptr_or_tensor.data_ptr())
        size_b = (
            int(ptr_or_tensor.numel() * ptr_or_tensor.element_size())
            if nbytes is None
            else int(nbytes)
        )
    else:
        if nbytes is None:
            raise ValueError("torch.gaudi.host_register: nbytes is required for a raw host pointer")
        host_ptr = int(ptr_or_tensor)
        size_b = int(nbytes)
    if host_ptr <= 0 or size_b <= 0:
        raise ValueError("torch.gaudi.host_register: host_ptr and nbytes must be > 0")
    return int(_C.host_register(host_ptr, size_b, _normalize_device_index(device)))


def host_unregister(
    dev_addr: int,
    device: Optional[Union[int, str, torch.device]] = None,
) -> None:
    """Drain in-flight work on `device` and unmap a host region registered via `host_register()`."""
    addr = int(dev_addr)
    if addr <= 0:
        raise ValueError("torch.gaudi.host_unregister: dev_addr must be > 0")
    _C.host_unregister(addr, _normalize_device_index(device))


def host_mapping_is_hugepage(
    dev_addr: int,
    device: Optional[Union[int, str, torch.device]] = None,
) -> bool:
    """Return True iff `dev_addr` is mapped into Gaudi2's 2 MiB Host PMMU hugepage VA pool."""
    addr = int(dev_addr)
    if addr <= 0:
        raise ValueError("torch.gaudi.host_mapping_is_hugepage: dev_addr must be > 0")
    return bool(_C.host_mapping_is_hugepage(addr, _normalize_device_index(device)))


device = _DeviceContext


# PyTorch PrivateUse1 hooks expected by `torch.cuda`-like device utilities
def _is_in_bad_fork() -> bool:
    return False


def manual_seed(seed: int) -> None:
    pass


def manual_seed_all(seed: int) -> None:
    pass


from . import profiler  # noqa: E402, F401
