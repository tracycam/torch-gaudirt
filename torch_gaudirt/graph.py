# SPDX-License-Identifier: Apache-2.0
"""Composable single-graph capture & replay (`torch.gaudi.graph`) over GaudiRT L3a libgaudirt_c.so."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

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


@dataclass(frozen=True)
class GraphSlot:
    """Opaque handle for a hot-patchable tensor input/output registered via `g.mark_param(tensor)`."""

    _raw: Tuple[int, int, int, int]
    shape: Tuple[int, ...]
    dtype: torch.dtype
    nbytes: int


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
