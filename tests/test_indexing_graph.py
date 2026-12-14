# SPDX-License-Identifier: Apache-2.0
"""Eager and graph checks of the device indexing primitives."""
import os

import pytest
import torch


@pytest.fixture(scope="module")
def module():
    selected = os.environ.get("GAUDI_TEST_MODULE_ID")
    if selected is None:
        pytest.skip("select a free Gaudi with GAUDI_TEST_MODULE_ID")
    pytest.importorskip("torch_gaudirt")
    if not torch.gaudi.is_available():
        pytest.skip("no Gaudi device available")
    idx = int(selected)
    torch.gaudi.set_device(idx)
    return idx


@pytest.mark.parametrize("dtype", [torch.int, torch.long])
def test_integer_arange(module, dtype):
    device = f"gaudi:{module}"
    cases = [(0, 131072, 1), (512, -1, -3), (-39, 1025, 7), (5, 6, 1)]
    if dtype == torch.long:
        cases.extend([(2**40, 2**40 + 1025, 3),
                      (2**45, -(2**42), -(2**32 + 17)),
                      (-(2**43), 2**44, 2**31 + 65535)])
    for args in cases:
        ref = torch.arange(*args, dtype=dtype)
        x = torch.arange(*args, device=device, dtype=dtype)
        assert torch.equal(x.cpu(), ref)
        with torch.gaudi.graph(module) as graph:
            y = torch.arange(*args, device=device, dtype=dtype)
        graph.replay()
        assert torch.equal(y.cpu(), ref)
        graph.close()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cols,k,rows", [
    (131072, 32, 1), (131073, 4, 1), (65, 64, 3), (257, 127, 5), (512, 512, 1), (2048, 512, 8),
    (16384, 2048, 1), (9216, 4096, 1), (131072, 512, 1), (131073, 512, 25),
])
def test_stable_topk(module, cols, k, rows, dtype):
    device = f"gaudi:{module}"
    rng = torch.Generator().manual_seed(0)
    x = torch.randint(-30, 31, (rows, cols), generator=rng).float()
    x[:, ::11] = -torch.inf
    x[:, ::37] = torch.inf
    x[:, ::7] = -0.0
    if rows > 1:
        x[1] = -torch.inf
    x = x.to(dtype)
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    src = x.to(device)
    for descending in [True, False]:
        ref = x.argsort(dim=-1, descending=descending, stable=True)[:, :k]
        with torch.gaudi.graph(module) as graph:
            values, ids = src.topk(k, largest=descending)
        graph.replay()
        assert torch.equal(ids.cpu(), ref)
        assert torch.equal(values.cpu().view(bits), x.gather(1, ref).view(bits))
        graph.close()


@pytest.mark.parametrize("n", [1, 31, 32, 33, 63, 64, 65, 131073])
def test_index_cast(module, n):
    device = f"gaudi:{module}"
    rng = torch.Generator().manual_seed(41)
    x = torch.randint(-(2**55), 2**55, (n,), dtype=torch.long, generator=rng)
    x[0] = -(2**31)
    src = x.to(device)
    with torch.gaudi.graph(module) as graph:
        narrow = src.int()
        wide = narrow.long()
    graph.replay()
    assert torch.equal(narrow.cpu(), x.int())
    assert torch.equal(wide.cpu(), x.int().long())
    graph.close()


@pytest.mark.parametrize("batch,width", [(1, 16384), (3, 1024), (37, 131)])
def test_gather_columns(module, batch, width):
    device = f"gaudi:{module}"
    rng = torch.Generator().manual_seed(13)
    table = torch.randint(0, 2**27, (batch, width * 3), dtype=torch.int, generator=rng)
    rows = torch.randperm(batch, generator=rng)
    cols = torch.randint(0, width, (batch, width), generator=rng)
    src, row_ids, col_ids = (x.to(device) for x in (table, rows, cols))
    selected = torch.empty((batch, width), device=device, dtype=torch.int)
    with torch.gaudi.graph(module) as graph:
        torch.ops.gaudi.row_gather_out(src, row_ids, selected, False, 3, 1)
        result = selected.gather(1, col_ids)
    graph.replay()
    ref = table[rows, ::3] >> 1
    assert torch.equal(selected.cpu(), ref)
    assert torch.equal(result.cpu(), ref.gather(1, cols))
    graph.close()

@pytest.mark.parametrize("dtype", [torch.int, torch.long])
def test_arange_strided_out(module, dtype):
    device = f"gaudi:{module}"
    ref = torch.full((259,), -37, dtype=dtype)
    dst = ref.to(device)
    view = dst[1::2]
    torch.arange(129, out=view)
    ref[1::2] = torch.arange(129, dtype=dtype)
    assert torch.equal(dst.cpu(), ref)
    with torch.gaudi.graph(module) as graph:
        torch.arange(129, 0, -1, out=view)
    graph.replay()
    ref[1::2] = torch.arange(129, 0, -1, dtype=dtype)
    assert torch.equal(dst.cpu(), ref)
    graph.close()


def test_rebind_index_output_unaligned(module):
    device = f"gaudi:{module}"
    n = 4097
    # 1. Capturing with a 256B-aligned prototype commits the 256B PatchSlot alignment
    #    contract (unlocking 24-TPC parallel arange); rebinding to an unaligned slice
    #    must be rejected atomically before replay can touch neighbor cache lines.
    prototype = torch.empty(n, dtype=torch.int32, device=device)
    backing = torch.full((n + 2,), -1, dtype=torch.int32, device=device)
    with torch.gaudi.graph(module) as aligned_graph:
        slot = aligned_graph.mark_param(prototype)
        torch.arange(n, out=prototype)
    with pytest.raises(ValueError, match="alignment contract"):
        aligned_graph.set_tensor(slot, backing[1:-1])
    aligned_graph.close()

    # 2. Capturing with an unaligned prototype selects the safe 1-TPC unaligned path,
    #    allowing subsequent rebinding to any other unaligned slice with intact sentinels.
    proto_backing = torch.full((n + 2,), -1, dtype=torch.int32, device=device)
    proto_unaligned = proto_backing[1:-1]
    with torch.gaudi.graph(module) as unaligned_graph:
        u_slot = unaligned_graph.mark_param(proto_unaligned)
        torch.arange(n, out=proto_unaligned)
    unaligned_graph.set_tensor(u_slot, backing[1:-1])
    unaligned_graph.replay()
    actual = backing.cpu()
    assert actual[0] == actual[-1] == -1
    assert torch.equal(actual[1:-1], torch.arange(n))
    unaligned_graph.close()


def test_topk_across_graph_segment(module):
    device = f"gaudi:{module}"
    x = torch.randperm(131072, generator=torch.Generator().manual_seed(16)).float()
    src = x.to(device)
    tmp = torch.empty(64, dtype=torch.int32, device=device)
    with torch.gaudi.graph(module) as graph:
        # The SRAM merge needs twelve TPC launches at a 1023-op boundary.
        for _ in range(1018):
            torch.arange(64, out=tmp)
        values, ids = src.topk(512)
    graph.replay()
    assert torch.equal(ids.cpu(), x.topk(512).indices)
    assert torch.equal(values.cpu(), x.topk(512).values)
    graph.close()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_argmax_workspace_and_width(module, dtype):
    device = f"gaudi:{module}"
    x = torch.zeros((3, 151936), dtype=dtype)
    x[0, -1] = 5
    x[1, 1000] = x[1, -3] = 1
    x[2, 111] = x[2, -5] = float("nan")
    xd = x.to(device)
    dst = torch.empty(3, dtype=torch.int, device=device)
    ws = torch.empty(768, dtype=torch.uint8, device=device)
    expected = x.argmax(-1)
    torch.ops.gaudi.argmax_out(xd, dst, ws)
    assert torch.equal(dst.cpu(), expected.int())
    with pytest.raises(RuntimeError, match="workspace"):
        torch.ops.gaudi.argmax_out(xd, dst, ws[:-1])
    with torch.gaudi.graph(module) as graph:
        torch.ops.gaudi.argmax_out(xd, dst)
        wide = xd.argmax(-1, keepdim=True)
    try:
        graph.replay()
        assert torch.equal(dst.cpu(), expected.int())
        assert wide.dtype == torch.long
        assert torch.equal(wide.cpu(), expected[:, None])
        xd.zero_()
        graph.replay()
        assert torch.equal(wide.cpu(), torch.zeros((3, 1), dtype=torch.long))
        assert torch.equal(dst.cpu(), torch.zeros(3, dtype=torch.int))
    finally:
        graph.close()


@pytest.mark.parametrize("dtype,width", [(torch.int32, 257), (torch.int64, 512)])
def test_row_span_scatter_replay(module, dtype, width):
    device = f"gaudi:{module}"
    op = torch.ops.gaudi.row_span_scatter_
    lengths = torch.tensor([0, 1, 63, 64, 65, 129, 7] * 10, dtype=torch.int32)
    rows = torch.arange(lengths.numel(), dtype=dtype).flip(0)
    values = torch.arange(int(lengths.sum()), dtype=dtype) - 128
    starts = torch.arange(rows.numel(), dtype=torch.int32)
    ref = torch.full((rows.numel(), width), -3, dtype=torch.int32)
    src, ids, begin, end, dst = (
        t.to(device) for t in (values, rows, starts, starts + lengths, ref)
    )
    with torch.gaudi.graph(module) as graph:
        op(src, ids, begin, end, dst)
    for offset in (0, 1):
        starts = starts + offset
        lengths = lengths.roll(offset)
        begin.copy_(starts)
        end.copy_(starts + lengths)
        graph.replay()
        base = 0
        for row, first, n in zip(rows.tolist(), starts.tolist(), lengths.tolist()):
            ref[row, first:first+n] = values[base:base+n]
            base += n
        assert torch.equal(dst.cpu(), ref)
    graph.close()
    with pytest.raises(RuntimeError, match="bounds"):
        op(src, ids, begin[:-1], end, dst)
