# SPDX-License-Identifier: Apache-2.0
"""Composable single-graph capture & replay (`torch.gaudi.graph`) over GaudiRT L3a libgaudirt_c.so."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import torch

from . import _C


@dataclass(frozen=True)
class GraphStats:
    num_mme_ops: int
    num_tpc_ops: int
    num_edma_ops: int
    num_virtual_sob_waits: int
    immutable_blob_bytes: int
    patched_blob_bytes: int
    peak_capture_sram_bytes: int
    promoted_ephemeral_count: int = 0
    promoted_hbm_bytes_saved: int = 0
    promoted_peak_sram_bytes: int = 0
    fused_tpc_clusters: int = 0
    fused_tpc_ops_eliminated: int = 0


@dataclass(frozen=True)
class GraphSlot:
    """Opaque handle for a hot-patchable tensor input/output registered via `g.mark_param(tensor)`."""

    _raw: Tuple[int, int, int, int]
    shape: Tuple[int, ...]
    dtype: torch.dtype
    nbytes: int


@dataclass(frozen=True)
class PatchSlotHandle:
    """Opaque handle for a hot-patchable scalar/length/slice slot (`srf`, `edma_bytes`, `comm_slices`)."""

    _raw: Tuple[int, int]
    kind: str
    max_bytes: int = 0
    world_size: int = 0
    dtype: Optional[torch.dtype] = None
    elem_bytes: int = 1


class GaudiGraph:
    """Captures PyTorch ATen ops, `torch.ops.gaudi.*`, and sibling peer-frontend ops
    (e.g. FlashInferGaudi `wrapper.record()`) on the shared `grt_context_t*` into ONE
    Gaudi2 `GraphExec` with optional zero-copy PatchSlot hot-patching.
    """

    def __init__(self, device_idx: int, pool: Optional[int] = None) -> None:
        self._device_idx = int(device_idx)
        self._pool_id: int = int(pool) if pool is not None else 0
        self._handle: int = 0
        self._capturing: bool = False
        self._stats: Optional[GraphStats] = None

    @property
    def is_compiled(self) -> bool:
        return self._handle != 0

    @property
    def stats(self) -> GraphStats:
        if self._handle == 0:
            raise RuntimeError("GaudiGraph is not compiled or has been closed")
        if self._stats is None:
            d = _C.graph_stats(self._handle)
            self._stats = GraphStats(
                num_mme_ops=int(d["num_mme_ops"]),
                num_tpc_ops=int(d["num_tpc_ops"]),
                num_edma_ops=int(d["num_edma_ops"]),
                num_virtual_sob_waits=int(d["num_virtual_sob_waits"]),
                immutable_blob_bytes=int(d["immutable_blob_bytes"]),
                patched_blob_bytes=int(d["patched_blob_bytes"]),
                peak_capture_sram_bytes=int(d["peak_capture_sram_bytes"]),
                promoted_ephemeral_count=int(d.get("promoted_ephemeral_count", 0)),
                promoted_hbm_bytes_saved=int(d.get("promoted_hbm_bytes_saved", 0)),
                promoted_peak_sram_bytes=int(d.get("promoted_peak_sram_bytes", 0)),
                fused_tpc_clusters=int(d.get("fused_tpc_clusters", 0)),
                fused_tpc_ops_eliminated=int(d.get("fused_tpc_ops_eliminated", 0)),
            )
        return self._stats

    def __enter__(self) -> "GaudiGraph":
        if self._handle != 0:
            raise RuntimeError("GaudiGraph has already been captured")
        _C.capture_begin(self._device_idx, self._pool_id)
        self._capturing = True
        return self

    def mark_param(self, proto: torch.Tensor) -> GraphSlot:
        """Mark a prototype Gaudi tensor as hot-patchable during capture.

        Subsequent PyTorch ops consuming `proto` (or contiguous slices of `proto`) transparently
        emit PatchSlot descriptors with zero user-code changes; call `g.set_tensor(slot, new_t)`
        before `g.replay()` to rebind with zero HBM copy and full capacity checking.
        """
        if not self._capturing:
            raise RuntimeError("mark_param() must be called inside `with torch.gaudi.graph() as g:`")
        raw = _C.capture_mark_param(self._device_idx, proto)
        return GraphSlot(
            _raw=tuple(int(v) for v in raw),
            shape=tuple(int(d) for d in proto.shape),
            dtype=proto.dtype,
            nbytes=int(proto.numel() * proto.element_size()),
        )

    def mark_srf(self, initial_val: int = 0) -> PatchSlotHandle:
        """Declare a hot-patchable 32-bit TPC scalar register parameter during capture."""
        if not self._capturing:
            raise RuntimeError("mark_srf() must be called inside `with torch.gaudi.graph() as g:`")
        raw = _C.capture_param_srf(self._device_idx, int(initial_val))
        return PatchSlotHandle(_raw=(int(raw[0]), int(raw[1])), kind="srf")

    def mark_edma_bytes(self, max_bytes: int) -> PatchSlotHandle:
        """Declare a hot-patchable EDMA linear transfer byte length slot in [0, max_bytes]."""
        if not self._capturing:
            raise RuntimeError("mark_edma_bytes() must be called inside `with torch.gaudi.graph() as g:`")
        mb = int(max_bytes)
        raw = _C.capture_param_edma_bytes(self._device_idx, mb)
        return PatchSlotHandle(_raw=(int(raw[0]), int(raw[1])), kind="edma_bytes", max_bytes=mb)

    def edma_copy_dynamic(
        self, dst: torch.Tensor, src: torch.Tensor, bytes_slot: PatchSlotHandle
    ) -> None:
        """Record a dynamic-length EDMA linear copy bound to `bytes_slot` (supports 0 bytes)."""
        if not self._capturing:
            raise RuntimeError("edma_copy_dynamic() must be called inside `with torch.gaudi.graph() as g:`")
        if bytes_slot.kind != "edma_bytes":
            raise TypeError(f"edma_copy_dynamic: expected 'edma_bytes' slot, got {bytes_slot.kind!r}")
        _C.capture_edma_copy_dynamic(self._device_idx, dst, src, bytes_slot._raw, bytes_slot.max_bytes)

    def mark_comm_slices(
        self,
        world_size: int,
        max_send_counts: Sequence[int],
        max_recv_counts: Optional[Sequence[int]] = None,
        *,
        dtype: torch.dtype,
    ) -> PatchSlotHandle:
        """Declare a hot-patchable variable-length collective slice slot during capture.

        `dtype` is mandatory and binds the element width once so `max_*_counts` and all
        subsequent `set_comm_slices()` updates convert deterministically to byte lengths.
        Use `dtype=torch.uint8` for raw byte-addressed slices.
        """
        if not self._capturing:
            raise RuntimeError("mark_comm_slices() must be called inside `with torch.gaudi.graph() as g:`")
        if not isinstance(dtype, torch.dtype):
            raise TypeError(f"mark_comm_slices: dtype must be a torch.dtype, got {dtype!r}")
        esz = int(dtype.itemsize)
        if esz <= 0:
            raise ValueError(f"mark_comm_slices: unsupported dtype {dtype!r}")
        ws = int(world_size)
        ms_bytes = [int(v) * esz for v in max_send_counts]
        mr_bytes = [int(v) * esz for v in max_recv_counts] if max_recv_counts is not None else None
        raw = _C.capture_param_comm_slices(self._device_idx, ws, ms_bytes, mr_bytes)
        return PatchSlotHandle(
            _raw=(int(raw[0]), int(raw[1])),
            kind="comm_slices",
            world_size=ws,
            dtype=dtype,
            elem_bytes=esz,
        )

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._capturing:
            return
        self._capturing = False
        if exc_type is not None:
            _C.capture_abort(self._device_idx)
            return
        try:
            self._handle = int(_C.capture_end(self._device_idx))
        except Exception:
            _C.capture_abort(self._device_idx)
            raise

    def set_tensor(self, slot: GraphSlot, tensor: torch.Tensor) -> None:
        if self._handle == 0:
            raise RuntimeError("GaudiGraph is not compiled or has been closed")
        _C.graph_set_tensor(self._handle, slot._raw, tensor)

    def set_srf(self, slot: PatchSlotHandle, value: int) -> None:
        if self._handle == 0:
            raise RuntimeError("GaudiGraph is not compiled or has been closed")
        if slot.kind != "srf":
            raise TypeError(f"set_srf: expected 'srf' slot, got {slot.kind!r}")
        _C.graph_set_srf(self._handle, slot._raw, int(value))

    def set_edma_bytes(self, slot: PatchSlotHandle, actual_bytes: int) -> None:
        if self._handle == 0:
            raise RuntimeError("GaudiGraph is not compiled or has been closed")
        if slot.kind != "edma_bytes":
            raise TypeError(f"set_edma_bytes: expected 'edma_bytes' slot, got {slot.kind!r}")
        _C.graph_set_edma_bytes(self._handle, slot._raw, int(actual_bytes))

    def set_comm_slices(
        self,
        slot: PatchSlotHandle,
        send_counts: Sequence[int],
        recv_counts: Optional[Sequence[int]] = None,
    ) -> None:
        if self._handle == 0:
            raise RuntimeError("GaudiGraph is not compiled or has been closed")
        if slot.kind != "comm_slices":
            raise TypeError(f"set_comm_slices: expected 'comm_slices' slot, got {slot.kind!r}")
        esz = int(slot.elem_bytes)
        sb = [int(v) * esz for v in send_counts]
        rb = [int(v) * esz for v in recv_counts] if recv_counts is not None else None
        _C.graph_set_comm_slices(self._handle, slot._raw, sb, rb)

    def replay(self) -> None:
        if self._handle == 0:
            raise RuntimeError("GaudiGraph is not compiled or has been closed")
        _C.graph_launch(self._device_idx, self._handle)

    def launch(self) -> None:
        self.replay()

    def close(self) -> None:
        if self._handle != 0:
            h = self._handle
            self._handle = 0
            self._stats = None
            _C.graph_destroy(h)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
