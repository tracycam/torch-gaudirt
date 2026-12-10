# SPDX-License-Identifier: Apache-2.0
"""Multi-card Scale-Up Communicator (`torch.gaudi.Comm`) & Cross-Stream Events (`torch.gaudi.Event`)."""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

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
    """Thin RAII wrapper around GaudiRT `grt_event_t` for Eager & Fork-Join Graph synchronization."""

    def __init__(self, handle: int) -> None:
        h = int(handle)
        if h == 0:
            raise ValueError("GaudiEvent: null native event handle")
        self._handle: int = h

    def _require_handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("GaudiEvent is closed")
        return self._handle

    def synchronize(self) -> None:
        _C.event_sync(self._require_handle())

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
    ) -> torch.Tensor:
        """BF16 Sum AllReduce on Compute Stream (`on_comm_stream=False`) or logical Comm stream.

        Works identically in Eager mode and inside `with torch.gaudi.graph() as g:` capture
        (supporting transparent `g.mark_param()` hot-patching onto collectively registered buffers).
        When `recv is None`, executes in-place (`recv = send`).
        """
        return self._require_handle().all_reduce(send, recv, bool(on_comm_stream))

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
