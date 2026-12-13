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


@pytest.mark.parametrize("cols,k,rows", [
    (65, 64, 3), (257, 127, 5), (512, 512, 1), (2048, 512, 8),
    (16384, 2048, 1), (9216, 4096, 1), (131072, 512, 1), (131073, 512, 25),
])
def test_stable_topk(cols, k, rows):
    torch.gaudi.set_device(MODULE)
    rng = torch.Generator().manual_seed(0)
    x = torch.randint(-30, 31, (rows, cols), generator=rng).float()
    x[:, ::11] = -torch.inf
    x[:, ::37] = torch.inf
    x[:, ::7] = -0.0
    if rows > 1:
        x[1] = -torch.inf
    src = x.to(DEVICE)
    for descending in [True, False]:
        ref = x.argsort(dim=-1, descending=descending, stable=True)[:, :k]
        with torch.gaudi.graph(MODULE) as graph:
            values, ids = src.topk(k, largest=descending)
        graph.replay()
        assert torch.equal(ids.cpu(), ref)
        assert torch.equal(values.cpu().view(torch.int), x.gather(1, ref).view(torch.int))
        graph.close()


@pytest.mark.parametrize("n", [1, 31, 32, 33, 63, 64, 65, 131073])
def test_index_cast(n):
    torch.gaudi.set_device(MODULE)
    rng = torch.Generator().manual_seed(41)
    x = torch.randint(-(2**55), 2**55, (n,), dtype=torch.long, generator=rng)
    x[0] = -(2**31)
    src = x.to(DEVICE)
    with torch.gaudi.graph(MODULE) as graph:
        narrow = src.int()
        wide = narrow.long()
    graph.replay()
    assert torch.equal(narrow.cpu(), x.int())
    assert torch.equal(wide.cpu(), x.int().long())
    graph.close()


@pytest.mark.parametrize("batch,width", [(1, 16384), (3, 1024), (37, 131)])
def test_gather_columns(batch, width):
    torch.gaudi.set_device(MODULE)
    rng = torch.Generator().manual_seed(13)
    table = torch.randint(0, 2**27, (batch, width * 3), dtype=torch.int, generator=rng)
    rows = torch.randperm(batch, generator=rng)
    cols = torch.randint(0, width, (batch, width), generator=rng)
    src, row_ids, col_ids = (x.to(DEVICE) for x in (table, rows, cols))
    selected = torch.empty((batch, width), device=DEVICE, dtype=torch.int)
    with torch.gaudi.graph(MODULE) as graph:
        torch.ops.gaudi.row_gather_out(src, row_ids, selected, False, 3, 1)
        result = selected.gather(1, col_ids)
    graph.replay()
    ref = table[rows, ::3] >> 1
    assert torch.equal(selected.cpu(), ref)
    assert torch.equal(result.cpu(), ref.gather(1, cols))
    graph.close()
