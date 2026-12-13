# SPDX-License-Identifier: Apache-2.0
"""Eager and graph checks of the device indexing primitives."""
import os

import pytest
import torch
import torch_gaudirt  # noqa: F401

MODULE = int(os.environ.get("FLASHINFER_GAUDI_MODULE_ID", "2"))
DEVICE = f"gaudi:{MODULE}"


@pytest.mark.parametrize("dtype", [torch.int, torch.long])
def test_integer_arange(dtype):
    torch.gaudi.set_device(MODULE)
    cases = [(0, 131072, 1), (512, -1, -3), (-39, 1025, 7), (5, 6, 1)]
    if dtype == torch.long:
        cases.extend([(2**40, 2**40 + 1025, 3),
                      (2**45, -(2**42), -(2**32 + 17)),
                      (-(2**43), 2**44, 2**31 + 65535)])
    for args in cases:
        ref = torch.arange(*args, dtype=dtype)
        x = torch.arange(*args, device=DEVICE, dtype=dtype)
        assert torch.equal(x.cpu(), ref)
        with torch.gaudi.graph(MODULE) as graph:
            y = torch.arange(*args, device=DEVICE, dtype=dtype)
        graph.replay()
        assert torch.equal(y.cpu(), ref)
        graph.close()
