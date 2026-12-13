# SPDX-License-Identifier: Apache-2.0
"""Exact coordinate projections isolate FP8 rounding and scale application."""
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


@pytest.mark.parametrize("m,k,n", [(1, 5120, 512), (27, 272, 144), (513, 1280, 1280),
                                    (1537, 1024, 4096)])
def test_fp8_linear(module, m, k, n):
    # All 128 BF16 significands exercise E4M3 ties. The signed coordinate
    # projection has no reduction noise, including at tile and row edges.
    device = f"gaudi:{module}"
    r = torch.arange(m)[:, None]
    j = torch.arange(k)
    x = ((1 + ((r + j) % 128) / 128) * torch.exp2((r % 15 - 7).float())).bfloat16()
    if m > 1:
        x[::19] = 0
    col = torch.arange(n)
    w = torch.zeros(n, k)
    signs = (1 - 2 * (col % 2)).float()
    w[col, col % k] = signs
    scales = torch.exp2((col % 7 - 3).float())
    peak = x.float().abs().amax(1, keepdim=True)
    rs = torch.exp2(torch.ceil(torch.log2(peak / 240))).masked_fill_(peak == 0, 1)
    q = (x.float() / rs).to(torch.float8_e4m3fn)
    expected = (q.float()[:, col % k] * rs * signs * scales).bfloat16()
    args = (x.to(device), w.to(torch.float8_e4m3fn).to(device), scales.to(device))
    out = torch.empty_like(expected, device=device)
    torch.ops.gaudi.fp8_linear_out(*args, out)
    assert torch.equal(out.cpu(), expected)
    # The native producer and fused BF16 producer must agree bit for bit.
    qd, sd = q.to(device), rs.to(device)
    torch.ops.gaudi.fp8_linear_out(qd, *args[1:], out, input_scale=sd)
    assert torch.equal(out.cpu(), expected)
    bias = (col.float() / 16).to(device)
    res = torch.ones_like(out)
    with torch.gaudi.graph(module) as graph:
        torch.ops.gaudi.fp8_linear_out(qd, *args[1:], res, bias, res, input_scale=sd)
    try:
        res.fill_(1)
        graph.replay()
        expected = (expected.float() + col.float() / 16 + 1).bfloat16()
        assert torch.equal(res.cpu(), expected)
    finally:
        graph.close()


def test_native_scale_contract(module):
    device = f"gaudi:{module}"
    w = torch.eye(128).to(torch.float8_e4m3fn).to(device)
    ws = torch.ones(128, device=device)
    x = torch.full((513, 128), -3.5).to(torch.float8_e4m3fn).to(device)
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=device)
    scale = torch.tensor([0.125]).to(device)
    op = torch.ops.gaudi.fp8_linear_out
    with torch.gaudi.graph(module) as graph:
        op(x, w, ws, out, input_scale=scale)
    try:
        for value in [0.125, 2.0]:
            scale.fill_(value)
            graph.replay()
            assert torch.equal(out.cpu(), torch.full(x.shape, -3.5 * value, dtype=torch.bfloat16))
    finally:
        graph.close()
    with pytest.raises(RuntimeError, match="input_scale"):
        op(x, w, ws, out)
    with pytest.raises(RuntimeError, match="input_scale"):
        op(x, w, ws, out, input_scale=ws)
    with pytest.raises(RuntimeError, match="input_scale"):
        op(out, w, ws, out, input_scale=scale)


@pytest.mark.parametrize("m,n,k,bn", [(1, 257, 16, 32), (17, 257, 272, 73),
                                       (257, 4096, 4096, 128), (3, 64, 128, 1)])
def test_block_scale_geometry(module, m, n, k, bn):
    """Exactly representable contributions expose K tails and wrong block scales."""
    device = f"gaudi:{module}"
    op = torch.ops.gaudi.block_fp8_linear_out
    blocks = (k + 127) // 128
    rows = torch.arange(m)[:, None]
    cols = torch.arange(n)
    x = torch.zeros((m, k), dtype=torch.bfloat16)
    x[:, ::128] = ((rows % 2 + 1) * 240).bfloat16()
    weights = torch.zeros((n, k))
    weights[:, ::128] = (cols[:, None] % 3 - 1).float()
    scales = ((torch.arange((n + bn - 1) // bn)[:, None] + torch.arange(blocks)) % 4 + 1).float() / 16
    expected = x.float()[:, ::128] @ (weights[:, ::128] * scales[cols // bn]).T
    bias = (cols % 4).float()
    q = weights.to(torch.float8_e4m3fn).to(device)
    args = (x.to(device), q, scales.to(device))
    out = torch.ones(m, n, dtype=torch.bfloat16, device=device)
    b = bias.to(device)
    with torch.gaudi.graph(module) as graph:
        op(*args, out, b, out, bn, 128, 240.0)
    try:
        out.fill_(1)
        ref = torch.ones_like(expected).bfloat16()
        for _ in range(2):
            graph.replay()
            ref = (ref.float() + expected + bias).bfloat16()
            assert torch.equal(out.cpu(), ref)
    finally:
        graph.close()
