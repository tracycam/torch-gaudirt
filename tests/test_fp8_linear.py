# SPDX-License-Identifier: Apache-2.0
"""Native FP8 Linear must preserve BF16 low bits on the device."""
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
def test_fp8_linear_split(module, m, k, n):
    # A signed coordinate projection has no reduction noise. Every BF16
    # significand in [1,2) must survive both planes, even at tile edges.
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
    expected = (x[:, col % k].float() * signs * scales).bfloat16()
    args = (x.to(device), w.to(torch.float8_e4m3fn).to(device), scales.to(device))
    out = torch.empty_like(expected, device=device)
    torch.ops.gaudi.fp8_linear_out(*args, out)
    assert torch.equal(out.cpu(), expected)
    bias = (col.float() / 16).to(device)
    res = torch.ones_like(out)
    with torch.gaudi.graph(module) as graph:
        torch.ops.gaudi.fp8_linear_out(*args, res, bias, res)
    try:
        res.fill_(1)
        graph.replay()
        expected = (expected.float() + col.float() / 16 + 1).bfloat16()
        assert torch.equal(res.cpu(), expected)
    finally:
        graph.close()
