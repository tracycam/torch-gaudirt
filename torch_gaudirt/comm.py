# SPDX-License-Identifier: Apache-2.0
"""Multi-card Scale-Up Communicator (`torch.gaudi.Comm`) & Cross-Stream Events (`torch.gaudi.Event`)."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional, Sequence, Union

import torch

from . import _C


def _norm_dev(device: Optional[Union[int, str, torch.device]] = None) -> int:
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


class GaudiEvent:
    """RAII wrapper around GaudiRT `grt_event_t` for Eager, Fork-Join Graph, and PyTorch Stream timing."""

    def __init__(self, handle: Optional[int] = None, *, enable_timing: bool = False) -> None:
        self._enable_timing: bool = bool(enable_timing)
        self._timestamp: Optional[float] = None
        if handle is None:
            self._handle: int = 0
        else:
            h = int(handle)
            if h == 0:
                raise ValueError("GaudiEvent: null native event handle")
            self._handle = h

    def _require_handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("GaudiEvent is closed")
        return self._handle

    def record(self, stream: Any = None) -> None:
        self.close()
        dev = getattr(stream, "device_index", None) if stream is not None else None
        self._handle = int(_C.event_record_compute(_norm_dev(dev)))
        if self._enable_timing:
            _C.event_sync(self._handle)
            self._timestamp = time.perf_counter()

    def wait(self, stream: Any = None) -> None:
        if self._handle == 0:
            return
        dev = getattr(stream, "device_index", None) if stream is not None else None
        _C.stream_wait_event(_norm_dev(dev), self._handle)

    def synchronize(self) -> None:
        _C.event_sync(self._require_handle())

    def query(self) -> bool:
        if self._handle == 0:
            return True
        return bool(_C.event_query(self._handle))

    def elapsed_time(self, end_event: "GaudiEvent") -> float:
        if not self._enable_timing or not end_event._enable_timing:
            raise RuntimeError("GaudiEvent.elapsed_time requires enable_timing=True on both events")
        if self._timestamp is None or end_event._timestamp is None:
            raise RuntimeError("GaudiEvent.elapsed_time requires both events to have been recorded")
        return (end_event._timestamp - self._timestamp) * 1000.0

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            self._handle = 0
            try:
                _C.event_destroy(h)
            except Exception:
                pass

    def __enter__(self) -> "GaudiEvent":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class GaudiComm:
    """Thin RAII wrapper around GaudiRT `grt_comm_t` sharing `torch.gaudi`'s native `grt_context_t*`.

    Supports:
      - Collective buffer registration (`register_buffer` / `unregister_buffer`, zero hidden staging)
      - Sequential BF16 Sum `all_reduce(tensor)` on Compute Stream (Eager & `torch.gaudi.graph` + `mark_param`)
      - Fork-Join Compute || Comm overlap via `record_event()` / `wait_event()` + `all_reduce(..., on_comm_stream=True)`
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        oob_allgather: Callable[[bytes], bytes],
        *,
        device: Optional[Union[int, str, torch.device]] = None,
    ) -> None:
        r = int(rank)
        ws = int(world_size)
        if ws < 2 or ws > 8:
            raise ValueError(f"GaudiComm: world_size must be in [2, 8], got {ws}")
        if r < 0 or r >= ws:
            raise ValueError(f"GaudiComm: rank {r} out of [0, {ws})")
        if not callable(oob_allgather):
            raise TypeError("GaudiComm: oob_allgather must be callable(bytes) -> bytes")
        dev_idx = _norm_dev(device)
        self._device_idx: int = dev_idx
        self._rank: int = r
        self._world_size: int = ws
        self._handle: Any = _C.comm_create(dev_idx, r, ws, oob_allgather)

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def device_index(self) -> int:
        return self._device_idx

    @property
    def device(self) -> torch.device:
        return torch.device(f"gaudi:{self._device_idx}")

    def _require_handle(self) -> Any:
        if self._handle is None:
            raise RuntimeError("GaudiComm is closed")
        return self._handle

    def register_buffer(self, tensor: torch.Tensor) -> None:
        self._require_handle().register_buffer(tensor)

    def unregister_buffer(self, tensor: torch.Tensor) -> None:
        self._require_handle().unregister_buffer(tensor)

    def is_registered(self, tensor: torch.Tensor) -> bool:
        return bool(self._require_handle().is_registered(tensor))

    def record_event(self) -> GaudiEvent:
        """Record a completion/capture event on this Comm's logical Comm stream."""
        return GaudiEvent(int(self._require_handle().record_event()))

    def wait_event(self, event: GaudiEvent) -> None:
        """Order this Comm's logical Comm stream after `event` (Fork edge in Eager & Graph)."""
        if not isinstance(event, GaudiEvent):
            raise TypeError("GaudiComm.wait_event: event must be a GaudiEvent")
        self._require_handle().wait_event(event._require_handle())

    def all_reduce(
        self,
        send: torch.Tensor,
        recv: Optional[torch.Tensor] = None,
        *,
        on_comm_stream: bool = False,
        deterministic_fp32: bool = False,
    ) -> torch.Tensor:
        """Sum AllReduce (BF16 or FP32) on Compute Stream (`on_comm_stream=False`) or Comm stream.

        When `deterministic_fp32=True` (or `send.dtype == torch.float32`), uses pure RDMA-Write
        (`red_op=0`) + 24-TPC canonical ascending-rank FP32 reduction (bit-exact across all ranks,
        runs, Eager, GraphExec, and PatchSlot replays).
        When `recv is None`, executes in-place (`recv = send`).
        """
        return self._require_handle().all_reduce(
            send, recv, bool(on_comm_stream), bool(deterministic_fp32)
        )

    def reduce_scatter(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        *,
        on_comm_stream: bool = False,
        deterministic_fp32: bool = False,
    ) -> torch.Tensor:
        """Sum ReduceScatter (BF16 or FP32; `send`: world_size * recv_count, `recv`: recv_count)."""
        return self._require_handle().reduce_scatter(
            send, recv, bool(on_comm_stream), bool(deterministic_fp32)
        )

    def all_gather(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        *,
        on_comm_stream: bool = False,
    ) -> torch.Tensor:
        """Dtype-agnostic AllGather (`send`: send_count, `recv`: world_size * send_count)."""
        return self._require_handle().all_gather(send, recv, bool(on_comm_stream))

    def all_to_all(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
    ) -> torch.Tensor:
        """Dtype-agnostic equal-split AllToAll on Compute Stream (disjoint send != recv)."""
        return self._require_handle().all_to_all(send, recv)

    def broadcast(
        self,
        tensor: torch.Tensor,
        root: int = 0,
        *,
        on_comm_stream: bool = False,
    ) -> torch.Tensor:
        """Dtype-agnostic Broadcast from `root` rank into `tensor` on all ranks."""
        return self._require_handle().broadcast(tensor, int(root), bool(on_comm_stream))

    @staticmethod
    def _unwrap_slice_slot(slice_slot: Any, tensor: torch.Tensor, where: str) -> Any:
        if slice_slot is None:
            return None
        if hasattr(slice_slot, "_raw"):
            if getattr(slice_slot, "kind", None) != "comm_slices":
                raise TypeError(
                    f"{where}: expected 'comm_slices' PatchSlotHandle, got {getattr(slice_slot, 'kind', None)!r}"
                )
            slot_dtype = getattr(slice_slot, "dtype", None)
            if slot_dtype is not None and slot_dtype != tensor.dtype:
                raise TypeError(
                    f"{where}: CommSlices slot dtype ({slot_dtype}) != tensor dtype ({tensor.dtype})"
                )
            return slice_slot._raw
        return slice_slot

    def all_gather_v(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        counts: Sequence[int],
        *,
        on_comm_stream: bool = False,
        slice_slot: Any = None,
    ) -> torch.Tensor:
        """Descriptor-driven variable-length AllGatherV (zero max-size padding)."""
        raw_slot = self._unwrap_slice_slot(slice_slot, send, "GaudiComm.all_gather_v")
        return self._require_handle().all_gather_v(
            send, recv, [int(v) for v in counts], bool(on_comm_stream), raw_slot
        )

    def reduce_scatter_v(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        recv_counts: Sequence[int],
        *,
        reduce_op: str = "sum",
        on_comm_stream: bool = False,
        slice_slot: Any = None,
    ) -> torch.Tensor:
        """Descriptor-driven variable-length ReduceScatterV (BF16 SUM in-NIC; INT32/INT64/FP32 via explicit plan)."""
        raw_slot = self._unwrap_slice_slot(slice_slot, send, "GaudiComm.reduce_scatter_v")
        return self._require_handle().reduce_scatter_v(
            send, recv, [int(v) for v in recv_counts], str(reduce_op), bool(on_comm_stream), raw_slot
        )

    def all_to_all_v(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        send_counts: Sequence[int],
        recv_counts: Sequence[int],
        *,
        on_comm_stream: bool = False,
        slice_slot: Any = None,
    ) -> torch.Tensor:
        """Descriptor-driven variable-length AllToAllV (zero max-size padding, supports 0-byte edges)."""
        raw_slot = self._unwrap_slice_slot(slice_slot, send, "GaudiComm.all_to_all_v")
        return self._require_handle().all_to_all_v(
            send,
            recv,
            [int(v) for v in send_counts],
            [int(v) for v in recv_counts],
            bool(on_comm_stream),
            raw_slot,
        )

    def close(self) -> None:
        if self._handle is not None:
            h = self._handle
            self._handle = None
            try:
                h.close()
            except Exception:
                pass

    def __enter__(self) -> "GaudiComm":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _create_process_group_gaudi(dist_backend_opts: Any, backend_options: Any = None) -> Any:
    """Factory registered with `torch.distributed.Backend.register_backend('gaudi', ...)`."""
    dev_idx = int(_C.current_device())
    if backend_options is not None and hasattr(backend_options, "device"):
        dev_idx = _norm_dev(backend_options.device)
    elif isinstance(backend_options, dict) and "device" in backend_options:
        dev_idx = _norm_dev(backend_options["device"])
    return _C.create_process_group_gaudi(
        dist_backend_opts.store,
        int(dist_backend_opts.group_rank),
        int(dist_backend_opts.group_size),
        dev_idx,
    )


def _resolve_gaudi_backend(group: Any, device: Optional[Union[int, str, torch.device]] = None) -> Any:
    if isinstance(group, GaudiComm):
        return group
    import torch.distributed as dist

    pg = group if group is not None else dist.group.WORLD
    if pg is None:
        raise RuntimeError("torch.distributed default process group is not initialized")
    dev = torch.device(f"gaudi:{_norm_dev(device)}")
    return pg._get_backend(dev)


def empty_comm(
    group: Any,
    shape: Any,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: Optional[Union[int, str, torch.device]] = None,
) -> torch.Tensor:
    """Collectively allocate a zero-copy registered tensor from `ProcessGroupGaudi`'s
    symmetric communication allocator (`c10d::Backend::allocateTensor` / `getMemAllocator`).

    All ranks in `group` must call `empty_comm` in identical logical order with matching
    byte size. Automatically unregisters safely when the tensor is freed.
    """
    dims = tuple(int(s) for s in (shape if isinstance(shape, (tuple, list)) else (shape,)))
    numel = 1
    for d in dims:
        if d < 0:
            raise ValueError(f"empty_comm: negative dimension {d} in shape {dims}")
        numel *= d
    backend = _resolve_gaudi_backend(group, device)
    flat = backend.allocate_tensor(numel, dtype)
    return flat.view(dims)


def register_comm_buffer(group: Any, tensor: torch.Tensor) -> None:
    """Collectively register `tensor` on a `torch.distributed` Gaudi ProcessGroup or `GaudiComm`
    for zero-copy collectives in both Eager mode and `torch.gaudi.graph` capture."""
    _resolve_gaudi_backend(group, tensor.device).register_buffer(tensor)


def unregister_comm_buffer(group: Any, tensor: torch.Tensor) -> None:
    """Unregister a previously registered collective buffer after draining pending work."""
    _resolve_gaudi_backend(group, tensor.device).unregister_buffer(tensor)


def is_comm_buffer_registered(group: Any, tensor: torch.Tensor) -> bool:
    """Return True if `tensor` is collectively registered on `group`."""
    return bool(_resolve_gaudi_backend(group, tensor.device).is_registered(tensor))
