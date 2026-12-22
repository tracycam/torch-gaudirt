# SPDX-License-Identifier: Apache-2.0
"""Silicon & host verification gates for `torch.compile(backend="gaudi")`."""

from __future__ import annotations

import os
import time

import pytest
import torch
import torch.nn.functional as F

import torch_gaudirt


def _dev_idx() -> int:
    return int(os.environ.get("GAUDI_TEST_MODULE_ID", os.environ.get("GAUDI_MODULE_ID", "4")))


def _need_device() -> torch.device:
    if not torch_gaudirt.has_device_support():
        pytest.skip("torch-gaudirt built without device support")
    idx = _dev_idx()
    torch.gaudi.set_device(idx)
    return torch.device(f"gaudi:{idx}")


def _target_devices() -> list[object]:
    """Return `['cpu']` on host-only builds, or `['cpu', gaudi:N]` when device support is built."""
    if not torch_gaudirt.has_device_support():
        return ["cpu"]
    idx = _dev_idx()
    torch.gaudi.set_device(idx)
    return ["cpu", torch.device(f"gaudi:{idx}")]


def _randn(shape, dtype, dev: torch.device) -> torch.Tensor:
    return torch.randn(shape, dtype=dtype).to(dev)


def _capture_tpc_count(dev: torch.device, fn, *args, disable_graph_fusion: bool = False) -> tuple[object, int]:
    """Capture `fn(*args)` in a GaudiGraph and return (output, num_tpc_ops)."""
    # Warm up first so any lazy kernel compilation completes before capture.
    _ = fn(*args)
    torch.gaudi.synchronize(dev.index)
    pool = torch.gaudi.graph_pool_handle()
    prev = os.environ.get("GAUDIRT_DISABLE_GRAPH_FUSION")
    if disable_graph_fusion:
        os.environ["GAUDIRT_DISABLE_GRAPH_FUSION"] = "1"
    try:
        with torch.gaudi.graph(dev.index, pool=pool) as g:
            out = fn(*args)
    finally:
        if disable_graph_fusion:
            if prev is None:
                os.environ.pop("GAUDIRT_DISABLE_GRAPH_FUSION", None)
            else:
                os.environ["GAUDIRT_DISABLE_GRAPH_FUSION"] = prev
    stats = g.stats
    with torch.gaudi.forbid_sync():
        g.replay()
    torch.gaudi.synchronize(dev.index)
    tpc = int(stats.num_tpc_ops)
    g.close()
    return out, tpc


def test_backend_registered_and_cpu_passthrough():
    assert "gaudi" in torch._dynamo.list_backends()

    def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x.clone() + y) * 2.0

    torch._dynamo.reset()
    cf = torch.compile(f, backend="gaudi")
    x = torch.randn(4, 16)
    y = torch.randn(4, 16)
    out = cf(x, y)
    torch.testing.assert_close(out, f(x, y))


def test_clone_elimination_respects_mutation_safety():
    # Pure read-only clone is eliminated, while clone protecting a later in-place
    # mutation MUST be preserved!
    def safe_fn(x: torch.Tensor) -> torch.Tensor:
        y = x.clone()
        y.add_(1.0)
        return x + y

    torch._dynamo.reset()
    cf = torch.compile(safe_fn, backend="gaudi")
    x_ref = torch.tensor([1.0, 2.0, 3.0])
    x_test = x_ref.clone()
    out_ref = safe_fn(x_ref)
    out_test = cf(x_test)
    torch.testing.assert_close(out_test, out_ref)
    torch.testing.assert_close(x_test, torch.tensor([1.0, 2.0, 3.0]))


def test_identity_folding_respects_mutation_and_escape_safety():
    # Audit P0-1: `y = x + 0; y.add_(...)` MUST NOT alias `x` or corrupt `x`.
    def id_mutate_y(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = x + 0.0
        y.add_(5.0)
        return x, y

    def id_mutate_view(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = x * 1.0
        v = y.view(-1)
        v.mul_(3.0)
        return x, y

    def id_mutate_x(x: torch.Tensor) -> torch.Tensor:
        y = x - 0.0
        x.fill_(9.0)
        return y + 1.0

    def id_escaped_output(x: torch.Tensor) -> torch.Tensor:
        return x + 0.0

    for fn in (id_mutate_y, id_mutate_view):
        torch._dynamo.reset()
        cf = torch.compile(fn, backend="gaudi")
        x_ref = torch.tensor([1.0, 2.0, 3.0])
        x_tst = x_ref.clone()
        r0, r1 = fn(x_ref)
        t0, t1 = cf(x_tst)
        torch.testing.assert_close(t0, r0)
        torch.testing.assert_close(t1, r1)
        torch.testing.assert_close(x_tst, torch.tensor([1.0, 2.0, 3.0]))

    torch._dynamo.reset()
    cf_mx = torch.compile(id_mutate_x, backend="gaudi")
    xr = torch.tensor([1.0, 2.0, 3.0])
    xt = xr.clone()
    torch.testing.assert_close(cf_mx(xt), id_mutate_x(xr))
    torch.testing.assert_close(xt, xr)

    # Caller mutating the returned fresh tensor from `x + 0.0` must not corrupt `x`.
    torch._dynamo.reset()
    cf_esc = torch.compile(id_escaped_output, backend="gaudi")
    x_orig = torch.tensor([1.0, 2.0, 3.0])
    y_out = cf_esc(x_orig)
    y_out.add_(10.0)
    torch.testing.assert_close(x_orig, torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(y_out, torch.tensor([11.0, 12.0, 13.0]))


def test_out_kwarg_mutation_preserved_by_dce_and_alias_analysis():
    # Audit P0-2: `torch.add(a, b, out=dst)` with unused return value MUST NOT be erased!
    def out_write_only(a: torch.Tensor, b: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        torch.add(a, b, out=dst)
        return dst

    def out_write_no_return(a: torch.Tensor, b: torch.Tensor, dst: torch.Tensor) -> None:
        torch.add(a, b, out=dst)

    def out_write_into_identity_target(x: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = x + 0.0
        torch.add(x, b, out=y)
        return x, y

    a = torch.tensor([1.0, 3.0])
    b = torch.tensor([3.0, 3.0])

    torch._dynamo.reset()
    cf1 = torch.compile(out_write_only, backend="gaudi")
    dst1 = torch.tensor([1.0, 3.0])
    res1 = cf1(a, b, dst1)
    torch.testing.assert_close(res1, torch.tensor([4.0, 6.0]))
    torch.testing.assert_close(dst1, torch.tensor([4.0, 6.0]))

    torch._dynamo.reset()
    cf2 = torch.compile(out_write_no_return, backend="gaudi")
    dst2 = torch.tensor([1.0, 3.0])
    cf2(a, b, dst2)
    torch.testing.assert_close(dst2, torch.tensor([4.0, 6.0]))

    torch._dynamo.reset()
    cf3 = torch.compile(out_write_into_identity_target, backend="gaudi")
    x3 = torch.tensor([1.0, 3.0])
    rx, ry = cf3(x3, b)
    torch.testing.assert_close(rx, torch.tensor([1.0, 3.0]))
    torch.testing.assert_close(ry, torch.tensor([4.0, 6.0]))


def test_war_hazard_fusion_placement_before_mutation():
    # Fused cluster reading `x` BEFORE `x.zero_()` must be placed BEFORE `x.zero_()`,
    # never sunk past `x.zero_()` to `min_out_topo`!
    dev = _need_device()

    def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        a = x + 1.0
        b = a * 2.0
        x.zero_()
        return b + y

    torch._dynamo.reset()
    cfn = torch.compile(fn, backend="gaudi")

    x_ref = _randn((8, 64), torch.float32, dev)
    x_tst = x_ref.clone()
    y = _randn((8, 64), torch.float32, dev)
    ref = fn(x_ref, y)
    out = cfn(x_tst, y)
    torch.testing.assert_close(out.cpu(), ref.cpu(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x_tst.cpu(), torch.zeros_like(x_tst.cpu()))

    # Also verify `out=` and identity-alias safety on real Gaudi device.
    def dev_out_and_id(a: torch.Tensor, b: torch.Tensor, dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y0 = a + 0.0
        y0.add_(2.0)
        torch.add(a, b, out=dst)
        return a, y0

    torch._dynamo.reset()
    c_dev = torch.compile(dev_out_and_id, backend="gaudi")
    a_d = torch.tensor([1.0, 3.0], dtype=torch.float32, device=dev)
    b_d = torch.tensor([3.0, 3.0], dtype=torch.float32, device=dev)
    dst_d = torch.tensor([1.0, 3.0], dtype=torch.float32, device=dev)
    ra, ry0 = c_dev(a_d, b_d, dst_d)
    torch.testing.assert_close(ra.cpu(), torch.tensor([1.0, 3.0]))
    torch.testing.assert_close(ry0.cpu(), torch.tensor([3.0, 5.0]))
    torch.testing.assert_close(dst_d.cpu(), torch.tensor([4.0, 6.0]))


def test_pointwise_fusion_and_op_reduction():
    dev = _need_device()

    def fn(x, scale_row, bias_col, gate):
        y = x.clone().contiguous()
        y = (y * scale_row + bias_col) * F.silu(gate)
        mask = y > 0.0
        return torch.where(mask, y * 1.25, y * 0.25)

    torch._dynamo.reset()
    torch_gaudirt.compile.reset_compile_stats()
    cfn = torch.compile(fn, backend="gaudi")

    for dtype, atol, rtol in [(torch.bfloat16, 2e-2, 2e-2), (torch.float32, 1e-4, 1e-4)]:
        x = _randn((32, 256), dtype, dev)
        scale_row = _randn((32, 1), dtype, dev)
        bias_col = _randn((256,), dtype, dev)
        gate = _randn((32, 256), dtype, dev)

        ref, tpc_eager = _capture_tpc_count(dev, fn, x, scale_row, bias_col, gate)
        out, tpc_comp = _capture_tpc_count(dev, cfn, x, scale_row, bias_col, gate)

        torch.testing.assert_close(out.cpu(), ref.cpu(), atol=atol, rtol=rtol)
        assert tpc_comp == 1, f"expected 1 fused TPC op for {dtype}, got {tpc_comp} (eager={tpc_eager})"
        assert tpc_eager >= 5

    # Zero-length boundary check
    x0 = torch.empty(0, 256, dtype=torch.bfloat16, device=dev)
    s0 = torch.empty(0, 1, dtype=torch.bfloat16, device=dev)
    b0 = _randn((256,), torch.bfloat16, dev)
    g0 = torch.empty(0, 256, dtype=torch.bfloat16, device=dev)
    out0 = cfn(x0, s0, b0, g0)
    assert tuple(out0.shape) == (0, 256) and out0.dtype == torch.bfloat16


def test_split_pair_swiglu_single_kernel():
    dev = _need_device()

    def swiglu_fn(gate_up: torch.Tensor) -> torch.Tensor:
        g, u = gate_up.chunk(2, dim=-1)
        return F.silu(g) * u

    torch._dynamo.reset()
    cfn = torch.compile(swiglu_fn, backend="gaudi")

    x = _randn((64, 1024), torch.bfloat16, dev)
    ref, tpc_eager = _capture_tpc_count(dev, swiglu_fn, x)
    out, tpc_comp = _capture_tpc_count(dev, cfn, x)

    torch.testing.assert_close(out.cpu(), ref.cpu(), atol=2e-2, rtol=2e-2)
    assert tpc_comp == 1, f"expected 1 fused SplitPair SwiGLU op, got {tpc_comp} (eager={tpc_eager})"


def test_row_reduce_fusions_rmsnorm_softmax_layernorm():
    dev = _need_device()

    # 1. Pure PyTorch Residual + RMSNorm returning BOTH (normed, updated_residual) in 1 kernel!
    def resid_rmsnorm_py(x, r, w):
        h = x + r
        hf = h.float()
        var = hf.pow(2).mean(dim=-1, keepdim=True)
        y = (hf * torch.rsqrt(var + 1e-6)).to(x.dtype) * w
        return y, h

    torch._dynamo.reset()
    c_rms = torch.compile(resid_rmsnorm_py, backend="gaudi")
    x = _randn((16, 512), torch.bfloat16, dev)
    r = _randn((16, 512), torch.bfloat16, dev)
    w = _randn((512,), torch.bfloat16, dev)

    (ref_y, ref_h), tpc_eager = _capture_tpc_count(
        dev, resid_rmsnorm_py, x, r, w, disable_graph_fusion=True
    )
    (out_y, out_h), tpc_comp = _capture_tpc_count(dev, c_rms, x, r, w)
    torch.testing.assert_close(out_y.cpu(), ref_y.cpu(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_h.cpu(), ref_h.cpu(), atol=1e-2, rtol=1e-2)
    assert tpc_comp == 1, f"expected 1 fused Resid+RMSNorm kernel, got {tpc_comp} (eager={tpc_eager})"
    assert tpc_eager >= 6

    # 2. Residual + F.rms_norm -> fused 1 kernel
    def resid_f_rms(x, r, w):
        h = x + r
        y = F.rms_norm(h, (512,), w, 1e-6)
        return y, h

    torch._dynamo.reset()
    c_grms = torch.compile(resid_f_rms, backend="gaudi")
    (ref_y2, ref_h2), tpc_e2 = _capture_tpc_count(
        dev, resid_f_rms, x, r, w, disable_graph_fusion=True
    )
    (out_y2, out_h2), tpc_c2 = _capture_tpc_count(dev, c_grms, x, r, w)
    torch.testing.assert_close(out_y2.cpu(), ref_y2.cpu(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_h2.cpu(), ref_h2.cpu(), atol=1e-2, rtol=1e-2)
    assert tpc_c2 == 1 and tpc_e2 >= 2

    # 3. Scaled + Biased Softmax (2-stage RowReduce) -> 1 kernel
    def scaled_softmax(x, bias):
        return F.softmax(x * 0.125 + bias, dim=-1)

    torch._dynamo.reset()
    c_sm = torch.compile(scaled_softmax, backend="gaudi")
    bias = _randn((512,), torch.bfloat16, dev)
    ref_sm, tpc_es = _capture_tpc_count(
        dev, scaled_softmax, x, bias, disable_graph_fusion=True
    )
    out_sm, tpc_cs = _capture_tpc_count(dev, c_sm, x, bias)
    torch.testing.assert_close(out_sm.cpu(), ref_sm.cpu(), atol=1e-2, rtol=1e-2)
    assert tpc_cs == 1 and tpc_es >= 3

    # 4. Residual + LayerNorm (2-stage RowReduce) -> 1 kernel
    def resid_ln(x, r, w, b):
        return F.layer_norm(x + r, (512,), w, b, 1e-5)

    torch._dynamo.reset()
    c_ln = torch.compile(resid_ln, backend="gaudi")
    b = _randn((512,), torch.bfloat16, dev)
    ref_ln, tpc_el = _capture_tpc_count(
        dev, resid_ln, x, r, w, b, disable_graph_fusion=True
    )
    out_ln, tpc_cl = _capture_tpc_count(dev, c_ln, x, r, w, b)
    torch.testing.assert_close(out_ln.cpu(), ref_ln.cpu(), atol=2e-2, rtol=2e-2)
    assert tpc_cl == 1 and tpc_el >= 2


def test_dynamic_shapes_zero_recompiles():
    dev = _need_device()

    def dyn_fn(x, w):
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(var + 1e-6)).to(x.dtype) * w + x

    torch._dynamo.reset()
    torch_gaudirt.compile.reset_compile_stats()
    cfn = torch.compile(dyn_fn, backend="gaudi", dynamic=True)

    # All dims >= 2 avoid PyTorch Dynamo's built-in 0/1 dim specialization,
    # proving a single compiled GaudiRT VLIW kernel executes across varying (rows, cols).
    for rows, cols in [(7, 257), (64, 512), (128, 1024), (3, 128)]:
        x = _randn((rows, cols), torch.bfloat16, dev)
        w = _randn((cols,), torch.bfloat16, dev)
        out = cfn(x, w)
        ref = dyn_fn(x, w)
        torch.testing.assert_close(out.cpu(), ref.cpu(), atol=2e-2, rtol=2e-2)

    stats = torch_gaudirt.compile.get_compile_stats()
    assert stats["graphs_compiled"] == 1, f"expected 1 dynamic compilation, got {stats}"
    assert stats["fused_kernels"] == 1, f"expected 1 fused kernel, got {stats}"
    assert stats["vliw_compile_fallbacks"] == 0

    # Also verify rows=1 edge case produces exact parity.
    x1 = _randn((1, 128), torch.bfloat16, dev)
    w1 = _randn((128,), torch.bfloat16, dev)
    torch.testing.assert_close(cfn(x1, w1).cpu(), dyn_fn(x1, w1).cpu(), atol=2e-2, rtol=2e-2)


def test_mixed_mme_mutation_and_graph_capture():
    dev = _need_device()

    # Realistic transformer MLP block with opaque MME (`mm`), dead clone,
    # fusible SplitPair SwiGLU, residual + RMSNorm, and an in-place buffer update.
    def mlp_block(x, residual, norm_w, w_gate_up, w_down, cache_buf):
        h = x.clone() + residual
        normed = F.rms_norm(h, (H,), norm_w, 1e-6)
        gu = torch.mm(normed, w_gate_up)
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        down = torch.mm(act, w_down)
        out = down + h
        cache_buf.copy_(out)
        return out

    torch._dynamo.reset()
    cblock = torch.compile(mlp_block, backend="gaudi")

    T, H, I = 16, 512, 1024
    x = (_randn((T, H), torch.bfloat16, dev) * 0.2)
    residual = (_randn((T, H), torch.bfloat16, dev) * 0.2)
    norm_w = (_randn((H,), torch.bfloat16, dev) * 0.5 + 1.0)
    w_gu = (_randn((H, 2 * I), torch.bfloat16, dev) * 0.05)
    w_dn = (_randn((I, H), torch.bfloat16, dev) * 0.05)
    cache_e = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)
    cache_c = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)

    ref, tpc_eager = _capture_tpc_count(dev, mlp_block, x, residual, norm_w, w_gu, w_dn, cache_e)
    out, tpc_comp = _capture_tpc_count(dev, cblock, x, residual, norm_w, w_gu, w_dn, cache_c)

    torch.testing.assert_close(out.cpu(), ref.cpu(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(cache_c.cpu(), cache_e.cpu(), atol=5e-2, rtol=5e-2)
    assert tpc_comp < tpc_eager, f"expected fewer TPC ops: compiled={tpc_comp} vs eager={tpc_eager}"


def test_compiled_fusion_silicon_speedup_abba():
    dev = _need_device()

    def block(x, r, w):
        h = x + r
        hf = h.float()
        var = hf.pow(2).mean(dim=-1, keepdim=True)
        y = (hf * torch.rsqrt(var + 1e-6)).to(x.dtype) * w
        return y, h

    torch._dynamo.reset()
    cblock = torch.compile(block, backend="gaudi")

    x = _randn((1024, 5120), torch.bfloat16, dev)
    r = _randn((1024, 5120), torch.bfloat16, dev)
    w = _randn((5120,), torch.bfloat16, dev)

    # Capture both as graphs and compare pure HW replay latency (ABBA).
    # Disable whole-graph auto-fusion on the eager baseline so the benchmark isolates
    # torch.compile's fused RowReduce speedup over unfused eager ops.
    def bench_graph(fn, disable_graph_fusion: bool = False):
        for _ in range(3):
            fn(x, r, w)
        torch.gaudi.synchronize(dev.index)
        pool = torch.gaudi.graph_pool_handle()
        prev = os.environ.get("GAUDIRT_DISABLE_GRAPH_FUSION")
        if disable_graph_fusion:
            os.environ["GAUDIRT_DISABLE_GRAPH_FUSION"] = "1"
        try:
            with torch.gaudi.graph(dev.index, pool=pool) as g:
                fn(x, r, w)
        finally:
            if disable_graph_fusion:
                if prev is None:
                    os.environ.pop("GAUDIRT_DISABLE_GRAPH_FUSION", None)
                else:
                    os.environ["GAUDIRT_DISABLE_GRAPH_FUSION"] = prev
        for _ in range(5):
            g.replay()
        torch.gaudi.synchronize(dev.index)
        iters = 30
        t0 = time.perf_counter()
        with torch.gaudi.forbid_sync():
            for _ in range(iters):
                g.replay()
        torch.gaudi.synchronize(dev.index)
        us = (time.perf_counter() - t0) * 1e6 / iters
        g.close()
        return us

    a1 = bench_graph(block, disable_graph_fusion=True)
    b1 = bench_graph(cblock)
    b2 = bench_graph(cblock)
    a2 = bench_graph(block, disable_graph_fusion=True)
    eager_us = 0.5 * (a1 + a2)
    comp_us = 0.5 * (b1 + b2)
    speedup = eager_us / max(comp_us, 1e-6)
    print(f"[ABBA Resid+RMSNorm 1024x5120 BF16] eager={eager_us:.1f}us compiled={comp_us:.1f}us speedup={speedup:.2f}x")
    # Note: L0 SramPromote already keeps eager's ephemeral intermediates in 48 MiB on-chip SRAM,
    # so >=1.5x reflects the pure remaining kernel-launch + SRAM-traffic elimination speedup.
    assert speedup >= 1.5, f"expected >=1.5x speedup from fused VLIW RowReduce, got {speedup:.2f}x"


def test_detach_preserves_metadata_isolation():
    """Verify compiled detach()/alias() never aliases metadata on escaping or mutated wrappers."""
    def escaped_detach(x):
        return x.detach()

    def mutated_detach(x):
        y = x.detach()
        y.transpose_(0, 1)
        return y.contiguous()

    def pure_detach_compute(x):
        return x.detach() + 1.0

    for target_dev in _target_devices():
        torch._dynamo.reset()
        c_esc = torch.compile(escaped_detach, backend="gaudi", fullgraph=True)
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3).to(target_dev)
        y = c_esc(x)
        assert y is not x, f"compiled detach() must return distinct wrapper on {target_dev}"
        y.transpose_(0, 1)
        assert tuple(x.shape) == (2, 3), f"detach().transpose_() mutated input shape on {target_dev}"
        assert tuple(y.shape) == (3, 2)

        torch._dynamo.reset()
        c_mut = torch.compile(mutated_detach, backend="gaudi", fullgraph=True)
        x2 = torch.arange(6, dtype=torch.float32).reshape(2, 3).to(target_dev)
        y2 = c_mut(x2)
        assert tuple(x2.shape) == (2, 3), f"in-graph detach().transpose_() mutated input on {target_dev}"
        assert tuple(y2.shape) == (3, 2)

    # Non-escaping pure consumer still folds detach and produces exact output.
    for target_dev in _target_devices():
        torch._dynamo.reset()
        c_pure = torch.compile(pure_detach_compute, backend="gaudi", fullgraph=True)
        xp = torch.arange(6, dtype=torch.float32).reshape(2, 3).to(target_dev)
        torch.testing.assert_close(c_pure(xp).cpu(), xp.cpu() + 1.0)


def test_clone_followed_by_inplace_operator_preserves_input():
    """Regression: `y = x.clone(); y += 2; return y - x` must NOT fold clone or mutate x."""
    def fn_iadd(x):
        y = x.clone()
        y += 2.0
        return y - x

    def fn_imul_isub(x):
        y = x.clone()
        y *= 3.0
        y -= 1.0
        return y - x

    def fn_setitem(x):
        y = x.clone()
        y[0] = 99.0
        return y - x

    for target_dev in _target_devices():
        for fn, expected in (
            (fn_iadd, torch.tensor([2.0, 2.0, 2.0, 2.0])),
            (fn_imul_isub, torch.tensor([1.0, 3.0, 5.0, 7.0])),
            (fn_setitem, torch.tensor([98.0, 0.0, 0.0, 0.0])),
        ):
            torch._dynamo.reset()
            cfn = torch.compile(fn, backend="gaudi", fullgraph=True)
            x0 = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
            x = x0.clone().to(target_dev)
            out = cfn(x).cpu()
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(x.cpu(), x0)


def test_positional_copy_inplace_and_ieee754_signed_zero():
    """Regressions for positional copy/inplace args and IEEE-754 signed-zero preservation."""
    def fn_pos_to_copy(x):
        y = x.to(x.dtype, False, True)
        y += 1.0
        return y - x

    def fn_pos_relu_inplace(x):
        y = x.clone()
        F.relu(y, True)
        return y - x

    def fn_pos_silu_inplace(x):
        y = x.clone()
        F.silu(y, True)
        return y - x

    def fn_neg_zero_add(x):
        return 1.0 / (x + 0.0)

    for target_dev in _target_devices():
        # 1. Positional `to(dtype, False, True)` forces fresh copy
        torch._dynamo.reset()
        c_to = torch.compile(fn_pos_to_copy, backend="gaudi", fullgraph=True)
        x0 = torch.tensor([1.0, 2.0], dtype=torch.float32)
        x = x0.clone().to(target_dev)
        torch.testing.assert_close(c_to(x).cpu(), torch.tensor([1.0, 1.0]))
        torch.testing.assert_close(x.cpu(), x0)

        # 2. Positional `F.relu(y, True)` and `F.silu(y, True)` mutate `y` without folding `clone()`
        for fn in (fn_pos_relu_inplace, fn_pos_silu_inplace):
            torch._dynamo.reset()
            cfn = torch.compile(fn, backend="gaudi", fullgraph=True)
            xr0 = torch.tensor([-1.0, 4.0], dtype=torch.float32)
            xr = xr0.clone().to(target_dev)
            ref = fn(xr0.clone())
            torch.testing.assert_close(cfn(xr).cpu(), ref)
            torch.testing.assert_close(xr.cpu(), xr0)

        # 3. IEEE-754 signed zero: `1.0 / ((-0.0) + 0.0)` must be `+inf`, NEVER `-inf`!
        torch._dynamo.reset()
        c_nz = torch.compile(fn_neg_zero_add, backend="gaudi", fullgraph=True)
        xz = torch.tensor([-0.0, -0.0], dtype=torch.float32).to(target_dev)
        got_nz = c_nz(xz).cpu()
        assert torch.all(torch.isposinf(got_nz)), f"expected +inf, got {got_nz}"


def test_sound_by_default_alias_properties_and_indexing():
    """Verify getattr properties (.T, .real), getitem, and split preserve clone() isolation."""
    def fn_prop_T(x):
        y = x.clone()
        y.T.add_(2.0)
        return y - x

    def fn_getitem(x):
        y = x.clone()
        y[0].add_(5.0)
        return y - x

    def fn_split(x):
        y = x.clone()
        parts = torch.split(y, 2, dim=0)
        parts[0].add_(3.0)
        return y - x

    for target_dev in _target_devices():
        for fn, shape in (
            (fn_prop_T, (4, 3) if target_dev == "cpu" else (1, 6)),
            (fn_getitem, (4, 3)),
            (fn_split, (4, 3)),
        ):
            torch._dynamo.reset()
            cfn = torch.compile(fn, backend="gaudi", fullgraph=True)
            x0 = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
            x = x0.clone().to(target_dev)
            ref = fn(x0.clone())
            torch.testing.assert_close(cfn(x).cpu(), ref)
            torch.testing.assert_close(x.cpu(), x0)

    # Complex `.real` property mutation on CPU (sound-by-default getattr aliasing)
    def fn_real(x):
        y = x.clone()
        y.real.add_(2.0)
        return y - x

    torch._dynamo.reset()
    c_real = torch.compile(fn_real, backend="gaudi", fullgraph=True)
    xc0 = torch.tensor([1.0 + 2.0j, 3.0 + 4.0j], dtype=torch.complex64)
    xc = xc0.clone()
    torch.testing.assert_close(c_real(xc), torch.tensor([2.0 + 0.0j, 2.0 + 0.0j], dtype=torch.complex64))
    torch.testing.assert_close(xc, xc0)


def test_overlapping_inputs_aten_split_and_reshape_as():
    """Regressions for overlapping input storage, aten.split.Tensor, reshape_as, and returned views."""
    # 1. Overlapping inputs `f(x, x[:, 1:])` on CPU (and `f(x, x[1:])` on Gaudi2 when built)
    def fn_overlap(x, z):
        y = x.clone()
        z.add_(10.0)
        return y * 2.0

    for target_dev in _target_devices():
        torch._dynamo.reset()
        c_ov = torch.compile(fn_overlap, backend="gaudi", fullgraph=True)
        x_t = torch.arange(6.0).reshape(2, 3).to(target_dev)
        x_ref = x_t.clone()
        if target_dev == "cpu":
            ref_o = fn_overlap(x_ref, x_ref[:, 1:])
            got_o = c_ov(x_t, x_t[:, 1:])
        else:
            ref_o = fn_overlap(x_ref, x_ref[1:])
            got_o = c_ov(x_t, x_t[1:])
        torch.testing.assert_close(got_o.cpu(), ref_o.cpu())
        torch.testing.assert_close(x_t.cpu(), x_ref.cpu())

    # 2. Direct `torch.ops.aten.split.Tensor` + `reshape_as` + returned view alias preservation
    def fn_aten_split(x):
        y = x.clone()
        a, _b = torch.ops.aten.split.Tensor(y, 2, 0)
        a.add_(3.0)
        return y - x

    def fn_reshape_as(x, target):
        y = x.clone()
        y.reshape_as(target).add_(4.0)
        return y - x

    def fn_return_view(x):
        return x.view(-1)

    for target_dev in _target_devices():
        torch._dynamo.reset()
        c_sp = torch.compile(fn_aten_split, backend="gaudi", fullgraph=True)
        x0 = torch.arange(12.0).reshape(4, 3)
        x = x0.clone().to(target_dev)
        torch.testing.assert_close(c_sp(x).cpu(), fn_aten_split(x0.clone()))
        torch.testing.assert_close(x.cpu(), x0)

        torch._dynamo.reset()
        c_ra = torch.compile(fn_reshape_as, backend="gaudi", fullgraph=True)
        t0 = torch.empty(3, 4)
        x = x0.clone().to(target_dev)
        torch.testing.assert_close(c_ra(x, t0.to(target_dev)).cpu(), fn_reshape_as(x0.clone(), t0))
        torch.testing.assert_close(x.cpu(), x0)

        torch._dynamo.reset()
        c_rv = torch.compile(fn_return_view, backend="gaudi", fullgraph=True)
        x = x0.clone().to(target_dev)
        v = c_rv(x)
        v.add_(1.0)
        torch.testing.assert_close(x.cpu(), x0 + 1.0)


def test_fallback_returns_unmodified_graph_on_lowering_error(monkeypatch):
    """Verify an exception during VLIW lowering returns the untouched original GraphModule."""
    import torch.fx as fx
    import torch_gaudirt.compile as compile_mod

    def simple(x):
        return (x + 1.0) * 2.0

    gm = fx.symbolic_trace(simple)
    orig_code = gm.code
    orig_nodes = [n.name for n in gm.graph.nodes]

    def boom(read_only_gm):
        raise RuntimeError("injected lowering failure")

    monkeypatch.setattr(compile_mod, "_partition_and_lower_codegen", boom)
    compile_mod.reset_compile_stats()
    res = compile_mod._gaudi_fw_compiler(gm, [torch.randn(4, 8)])
    assert res is gm
    assert gm.code == orig_code
    assert [n.name for n in gm.graph.nodes] == orig_nodes
    assert all("poison" not in n.meta for n in gm.graph.nodes)
    stats = compile_mod.get_compile_stats()
    assert stats["graph_fallbacks"] == 1
    assert stats["compile_time_us"] >= 0


def test_square_matrix_broadcast_and_keepdim_false_reduction():
    """Audit P0-1: ATen right-aligned broadcasting on square [N, N] + [N] and x + x.sum(-1)."""
    dev = _need_device()

    def fn_col(x, b):
        return (x + b) * 2.0

    def fn_sum_nokeep(x):
        return x + x.sum(dim=-1)

    def fn_sum_keep(x):
        return x + x.sum(dim=-1, keepdim=True)

    # 1. Square [2, 2] + [2] MUST be ColVec -> [[2, 4], [2, 4]], NEVER RowVec [[2, 2], [4, 4]]!
    x = torch.zeros((2, 2), dtype=torch.float32, device=dev)
    b_1d = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev)
    b_row = torch.tensor([[1.0], [2.0]], dtype=torch.float32, device=dev)

    torch._dynamo.reset()
    cf_col = torch.compile(fn_col, backend="gaudi", fullgraph=True)
    out_col, tpc_col = _capture_tpc_count(dev, cf_col, x, b_1d)
    torch.testing.assert_close(out_col.cpu(), torch.tensor([[2.0, 4.0], [2.0, 4.0]]))
    assert tpc_col == 1

    # Explicit RowVec [2, 1] -> [[2, 2], [4, 4]]
    torch._dynamo.reset()
    cf_row = torch.compile(fn_col, backend="gaudi", fullgraph=True)
    out_row, tpc_row = _capture_tpc_count(dev, cf_row, x, b_row)
    torch.testing.assert_close(out_row.cpu(), torch.tensor([[2.0, 2.0], [4.0, 4.0]]))
    assert tpc_row == 1

    # 2. Square x + x.sum(-1) (keepdim=False): sum(-1) has shape [2], right-aligns to [1, 2] (ColVec)!
    xs = torch.tensor([[1.0, 2.0], [10.0, 20.0]], dtype=torch.float32, device=dev)
    ref_nokeep = fn_sum_nokeep(xs.cpu())
    torch._dynamo.reset()
    cf_nk = torch.compile(fn_sum_nokeep, backend="gaudi", fullgraph=True)
    torch.testing.assert_close(cf_nk(xs).cpu(), ref_nokeep, atol=1e-4, rtol=1e-4)

    # 3. Square x + x.sum(-1, keepdim=True): broadcasts along cols (RowVec), fuses into 1 TPC op!
    ref_keep = fn_sum_keep(xs.cpu())
    torch._dynamo.reset()
    cf_k = torch.compile(fn_sum_keep, backend="gaudi", fullgraph=True)
    out_k, tpc_k = _capture_tpc_count(dev, cf_k, xs)
    torch.testing.assert_close(out_k.cpu(), ref_keep, atol=1e-4, rtol=1e-4)
    assert tpc_k == 1


def test_empty_reduction_axis_zero_length_contract():
    """Audit P0-2: empty reduction axis (3, 0) must return exact 0/NaN/error, never garbage."""
    dev = _need_device()

    def fn_sum(x):
        return (x + 1.0).sum(dim=-1)

    def fn_mean(x):
        return (x + 1.0).mean(dim=-1)

    def fn_amax(x):
        return (x + 1.0).amax(dim=-1)

    x_empty = torch.empty((3, 0), dtype=torch.float32, device=dev)

    torch._dynamo.reset()
    out_sum = torch.compile(fn_sum, backend="gaudi")(x_empty).cpu()
    torch.testing.assert_close(out_sum, torch.zeros(3, dtype=torch.float32))

    torch._dynamo.reset()
    out_mean = torch.compile(fn_mean, backend="gaudi")(x_empty).cpu()
    assert tuple(out_mean.shape) == (3,) and torch.all(torch.isnan(out_mean))

    torch._dynamo.reset()
    with pytest.raises(RuntimeError):
        torch.compile(fn_amax, backend="gaudi")(x_empty)

    # Also verify direct CodegenKernel::run fails fast on cols==0 with non-empty row-scalar output.
    from torch_gaudirt import _C

    k = _C.CodegenKernel(
        "row_reduce",
        "test_empty_axis",
        [("fp32", "full")],
        0,
        [("reduce_sum", 0, 0, 0, 0.0)],
        [(1, "fp32", True, False)],
    )
    with pytest.raises(RuntimeError, match="empty reduction axis"):
        k.run([x_empty], [])


def test_dynamic_scalar_srf_topological_order_and_telemetry():
    """Audit P1-4: multiple dynamic SymInt SRFs (`x * x.size(0) + x.size(1)`) fuse cleanly."""
    dev = _need_device()

    def fn_sym(x):
        return x * x.size(0) + x.size(1)

    torch._dynamo.reset()
    torch_gaudirt.compile.reset_compile_stats()
    cfn = torch.compile(fn_sym, backend="gaudi", dynamic=True, fullgraph=True)

    for rows, cols in [(4, 16), (13, 64), (7, 128)]:
        x = _randn((rows, cols), torch.float32, dev)
        ref = fn_sym(x.cpu())
        out = cfn(x).cpu()
        torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)

    stats = torch_gaudirt.compile.get_compile_stats()
    assert stats["graphs_compiled"] == 1, f"expected 1 compiled graph, got {stats}"
    assert stats["fused_kernels"] == 1, f"expected 1 fused kernel with 2 SRFs, got {stats}"
    assert stats["graph_fallbacks"] == 0, f"unexpected graph fallback: {stats}"
    assert stats["vliw_compile_fallbacks"] == 0, f"unexpected vliw fallback: {stats}"
    assert stats["compile_time_us"] > 0


def test_partitioner_linear_scaling_on_long_chain():
    """Audit P1-3: incremental partitioner scales linearly (O(N)) on 1024-op chains."""
    import gc
    import torch.fx as fx
    import torch_gaudirt.compile as compile_mod

    def bench_chain(n_ops: int) -> float:
        g = fx.Graph()
        x = g.placeholder("x")
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            fx_t = torch.empty((16, 64), dtype=torch.bfloat16, device="gaudi:0")
        x.meta["val"] = fx_t
        cur = x
        for _ in range(n_ops):
            cur = g.call_function(torch.ops.aten.add.Scalar, args=(cur, 1.0))
            cur.meta["val"] = fx_t
        g.output(cur)
        gm = fx.GraphModule(torch.nn.Module(), g)

        # Monkey-skip C++ CodegenKernel creation to isolate pure Python partitioner complexity.
        orig_lower = compile_mod._lower_cluster_to_kernel

        def dummy_lower(sg, ordered, member_set, anchor_shape, is_rr, kname):
            return (None, [0], [], [ordered[-1]])

        compile_mod._lower_cluster_to_kernel = dummy_lower
        try:
            best = 1e9
            for _ in range(3):
                gc.collect()
                t0 = time.perf_counter()
                compile_mod._partition_and_lower_codegen(gm)
                best = min(best, (time.perf_counter() - t0) * 1e3)
            return best
        finally:
            compile_mod._lower_cluster_to_kernel = orig_lower

    # Warm up
    _ = bench_chain(64)
    t256 = bench_chain(256)
    t1024 = bench_chain(1024)
    ratio = t1024 / max(t256, 1e-3)
    print(f"[Incremental Partitioner] N=256: {t256:.2f}ms, N=1024: {t1024:.2f}ms, ratio={ratio:.2f}x")
    assert t1024 < 60.0, f"expected <60ms for 1024-op chain, got {t1024:.2f}ms"
    assert ratio < 8.5, f"expected linear (~4x) scaling, got {ratio:.2f}x (quadratic would be ~16x)"


def test_nested_reduction_depth_cross_cluster_merge():
    """Audit #1: `a = S(x); return a + S(a)` needs 4 dependent stages and must split into 2 kernels."""
    dev = _need_device()
    x = _randn((16, 256), torch.bfloat16, dev)

    def fn_seq(t):
        return F.softmax(F.softmax(t, dim=-1), dim=-1)

    def fn_par(t):
        return F.softmax(t, dim=-1) + F.softmax(-t, dim=-1)

    def fn_diamond_dep(t):
        a = F.softmax(t, dim=-1)
        return a + F.softmax(a, dim=-1)

    # 1. S(S(x)) -> 2 kernels, 0 fallbacks
    torch._dynamo.reset()
    torch_gaudirt.compile.reset_compile_stats()
    c_seq = torch.compile(fn_seq, backend="gaudi", fullgraph=True)
    out_seq, tpc_seq = _capture_tpc_count(dev, c_seq, x)
    torch.testing.assert_close(out_seq.cpu(), fn_seq(x).cpu(), atol=2e-2, rtol=2e-2)
    st_seq = torch_gaudirt.compile.get_compile_stats()
    assert tpc_seq == 2 and st_seq["vliw_compile_fallbacks"] == 0 and st_seq["graph_fallbacks"] == 0

    # 2. S(x) + S(-x) -> 1 fused kernel (2 parallel 2-stage reductions = depth 2)
    torch._dynamo.reset()
    torch_gaudirt.compile.reset_compile_stats()
    c_par = torch.compile(fn_par, backend="gaudi", fullgraph=True)
    out_par, tpc_par = _capture_tpc_count(dev, c_par, x)
    torch.testing.assert_close(out_par.cpu(), fn_par(x).cpu(), atol=2e-2, rtol=2e-2)
    st_par = torch_gaudirt.compile.get_compile_stats()
    assert tpc_par == 1 and st_par["vliw_compile_fallbacks"] == 0 and st_par["graph_fallbacks"] == 0

    # 3. a = S(x); a + S(a) -> 4 dependent stages -> MUST split cleanly into 2 kernels with 0 fallbacks!
    torch._dynamo.reset()
    torch_gaudirt.compile.reset_compile_stats()
    c_dep = torch.compile(fn_diamond_dep, backend="gaudi", fullgraph=True)
    out_dep, tpc_dep = _capture_tpc_count(dev, c_dep, x)
    torch.testing.assert_close(out_dep.cpu(), fn_diamond_dep(x).cpu(), atol=2e-2, rtol=2e-2)
    st_dep = torch_gaudirt.compile.get_compile_stats()
    assert tpc_dep == 2, f"expected 2 kernels for 4-stage dependent Softmax diamond, got {tpc_dep}"
    assert st_dep["vliw_compile_fallbacks"] == 0, f"planner must reject before VLIW build: {st_dep}"
    assert st_dep["graph_fallbacks"] == 0


def test_layernorm_residual_single_physical_output_zero_dead_hbm():
    """Audit #2: `h = x + r; return layer_norm(h)` must emit ONLY 1 physical output (never dead `h`)."""
    dev = _need_device()
    x = _randn((32, 512), torch.bfloat16, dev)
    r = _randn((32, 512), torch.bfloat16, dev)
    w = _randn((512,), torch.bfloat16, dev)
    b = _randn((512,), torch.bfloat16, dev)

    def fn_ln_only(x, r, w, b):
        h = x + r
        return F.layer_norm(h, (512,), w, b, 1e-5)

    def fn_ln_and_h(x, r, w, b):
        h = x + r
        return F.layer_norm(h, (512,), w, b, 1e-5), h

    captured_kernels = []
    orig_fw = torch_gaudirt.compile._gaudi_fw_compiler

    def spy_fw(gm, ex):
        res = orig_fw(gm, ex)
        for _name, mod in res.named_modules():
            if isinstance(mod, torch_gaudirt.compile._CodegenRunner):
                captured_kernels.append(mod._kernel)
        return res

    from torch._dynamo.backends.common import aot_autograd

    # 1. Only returning LayerNorm(h) -> MUST have num_outputs == 1 and eliminated_hbm_bytes >= 2 * 32 * 512 * 2!
    captured_kernels.clear()
    torch._dynamo.reset()
    torch_gaudirt.compile.reset_compile_stats()
    c_only = torch.compile(fn_ln_only, backend=aot_autograd(fw_compiler=spy_fw), fullgraph=True)
    out_only, tpc_only = _capture_tpc_count(dev, c_only, x, r, w, b)
    torch.testing.assert_close(out_only.cpu(), fn_ln_only(x, r, w, b).cpu(), atol=2e-2, rtol=2e-2)
    assert tpc_only == 1
    assert len(captured_kernels) == 1 and captured_kernels[0].num_outputs == 1, (
        f"expected 1 physical output for LayerNorm(x+r), got {[k.num_outputs for k in captured_kernels]}"
    )
    assert torch_gaudirt.compile.get_compile_stats()["estimated_eliminated_logical_bytes"] >= 2 * 32 * 512 * 2

    # 2. Returning BOTH (LayerNorm(h), h) -> MUST have num_outputs == 2!
    captured_kernels.clear()
    torch._dynamo.reset()
    c_both = torch.compile(fn_ln_and_h, backend=aot_autograd(fw_compiler=spy_fw), fullgraph=True)
    (out_y, out_h), tpc_both = _capture_tpc_count(dev, c_both, x, r, w, b)
    ref_y, ref_h = fn_ln_and_h(x, r, w, b)
    torch.testing.assert_close(out_y.cpu(), ref_y.cpu(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_h.cpu(), ref_h.cpu(), atol=1e-2, rtol=1e-2)
    assert tpc_both == 1
    assert len(captured_kernels) == 1 and captured_kernels[0].num_outputs == 2


def test_incremental_planner_matches_exact_oracle():
    """Verify incremental `_plan_partitions` matches `_verify_cluster_exact` oracle on all valid clusters."""
    dev = _need_device()
    import torch_gaudirt.compile as compile_mod
    from torch._dynamo.backends.common import aot_autograd

    checked_clusters = 0

    def verify_fw(gm, ex):
        nonlocal checked_clusters
        sg = compile_mod._build_semantic_graph(gm)
        _part, active = compile_mod._plan_partitions(sg)
        for cl in active.values():
            if not cl.valid:
                continue
            facts = compile_mod._verify_cluster_exact(sg, cl.member_set, cl.anchor_shape)
            assert facts is not None, f"incremental valid cluster rejected by exact oracle: {cl.members}"
            assert cl.max_stage == facts.max_stage
            assert cl.node_stage == facts.node_stage
            assert set(cl.ext_in_counts.keys()) == set(facts.ext_in_keys)
            assert set(cl.ext_srf_counts.keys()) == set(facts.ext_srfs)
            assert set(cl.ext_out_user_counts.keys()) == set(facts.ext_outs)
            assert cl.max_in_topo == facts.max_in_topo
            assert cl.min_out_topo == facts.min_out_topo
            checked_clusters += 1
        res = compile_mod._gaudi_fw_compiler(gm, ex)
        return res

    x = _randn((16, 256), torch.bfloat16, dev)
    r = _randn((16, 256), torch.bfloat16, dev)
    w = _randn((256,), torch.bfloat16, dev)
    b = _randn((256,), torch.bfloat16, dev)

    for fn, args in [
        (lambda t: F.softmax(t, dim=-1) + F.softmax(-t, dim=-1), (x,)),
        (lambda t: (lambda a: a + F.softmax(a, dim=-1))(F.softmax(t, dim=-1)), (x,)),
        (lambda t, u, wg, bs: F.layer_norm(t + u, (256,), wg, bs, 1e-5), (x, r, w, b)),
        (lambda t: (t * 2.0 + 1.0) * F.silu(t - 0.5), (x,)),
    ]:
        torch._dynamo.reset()
        torch.compile(fn, backend=aot_autograd(fw_compiler=verify_fw), fullgraph=True)(*args)

    assert checked_clusters >= 5


def test_escaping_split_half_views_zero_fallback():
    """Verify split-half views as edge AccessMaps never drop escaping views or trigger fallback."""
    dev = _need_device()
    import torch_gaudirt.compile as compile_mod
    from torch._dynamo.backends.common import aot_autograd

    x = _randn((16, 256), torch.bfloat16, dev)

    def fn_ret_view(t):
        a, b = t.chunk(2, dim=-1)
        return a * b, a

    def fn_ret_t(t):
        a, b = t.chunk(2, dim=-1)
        return a * b, a.T.contiguous()

    def fn_ret_mm(t):
        a, b = t.chunk(2, dim=-1)
        return a * b, torch.mm(a, b.T)

    def checked_fw(gm, ex):
        res = compile_mod._gaudi_fw_compiler(gm, ex)
        return res

    for fn in (fn_ret_view, fn_ret_t, fn_ret_mm):
        torch._dynamo.reset()
        compile_mod.reset_compile_stats()
        cfn = torch.compile(fn, backend=aot_autograd(fw_compiler=checked_fw), fullgraph=True)
        r0, r1 = fn(x)
        o0, o1 = cfn(x)
        torch.testing.assert_close(o0.cpu(), r0.cpu(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(o1.cpu(), r1.cpu(), atol=5e-2, rtol=5e-2)
        st = compile_mod.get_compile_stats()
        assert st["fused_kernels"] == 1, f"expected 1 SplitPair kernel for {fn.__name__}, got {st}"
        assert st["graph_fallbacks"] == 0 and st["vliw_compile_fallbacks"] == 0, f"fallback on {fn.__name__}: {st}"


def test_residual_mutable_op_ordering_preserved_in_emitted_graph():
    """Verify monotonic effect segment barriers isolate `copy_` while fusing pure segments on each side."""
    dev = _need_device()
    import torch.fx as fx
    import torch_gaudirt.compile as compile_mod

    # Segment 0 (pure): (-x) * 2  |  Segment 1 (barrier): z.copy_(w)  |  Segment 2 (pure): (a + z) * 3
    g = fx.Graph()
    x_n = g.placeholder("x")
    z_n = g.placeholder("z")
    w_n = g.placeholder("w")
    a0 = g.call_function(torch.ops.aten.neg.default, args=(x_n,))
    a1 = g.call_function(torch.ops.aten.mul.Scalar, args=(a0, 2.0))
    _c_n = g.call_function(torch.ops.aten.copy_.default, args=(z_n, w_n))
    o0 = g.call_function(torch.ops.aten.add.Tensor, args=(a1, z_n))
    o1 = g.call_function(torch.ops.aten.mul.Scalar, args=(o0, 3.0))
    g.output(o1)
    gm = fx.GraphModule(torch.nn.Module(), g)

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev)
    z = torch.zeros((2, 2), dtype=torch.float32, device=dev)
    w = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float32, device=dev)

    compile_mod.reset_compile_stats()
    new_gm = compile_mod._gaudi_fw_compiler(gm, [x, z, w])
    st = compile_mod.get_compile_stats()
    assert st["fused_kernels"] == 2 and st["graph_fallbacks"] == 0

    emitted_nodes = list(new_gm.graph.nodes)
    copy_pos = next(i for i, n in enumerate(emitted_nodes) if n.target is torch.ops.aten.copy_.default)
    fused_positions = [i for i, n in enumerate(emitted_nodes) if n.op == "call_module"]
    assert len(fused_positions) == 2 and fused_positions[0] < copy_pos < fused_positions[1]

    got = new_gm(x, z, w).cpu()
    torch.testing.assert_close(got, ((-x.cpu()) * 2.0 + w.cpu()) * 3.0)
    torch.testing.assert_close(z.cpu(), w.cpu())


def test_repeated_diamond_dag_merges_subquadratic():
    """Verify small-to-large heap merge eliminates O(N^2) heapify blowup on 512 repeated diamond merges."""
    import gc
    import torch.fx as fx
    import torch_gaudirt.compile as compile_mod
    from torch._subclasses.fake_tensor import FakeTensorMode

    def bench_diamonds(n_diamonds: int) -> float:
        g = fx.Graph()
        x = g.placeholder("x")
        with FakeTensorMode():
            fx_t = torch.empty((16, 64), dtype=torch.bfloat16, device="gaudi:0")
        x.meta["val"] = fx_t
        cur = x
        for _ in range(n_diamonds):
            l = g.call_function(torch.ops.aten.add.Scalar, args=(cur, 1.0))
            l.meta["val"] = fx_t
            r = g.call_function(torch.ops.aten.sub.Scalar, args=(cur, 1.0))
            r.meta["val"] = fx_t
            cur = g.call_function(torch.ops.aten.mul.Tensor, args=(l, r))
            cur.meta["val"] = fx_t
        g.output(cur)
        gm = fx.GraphModule(torch.nn.Module(), g)

        orig_lower = compile_mod._lower_cluster_to_kernel
        compile_mod._lower_cluster_to_kernel = lambda sg, ordered, mset, ash, rr, kn: (None, [0], [], [ordered[-1]])
        try:
            best = 1e9
            for _ in range(3):
                gc.collect()
                t0 = time.perf_counter()
                compile_mod._partition_and_lower_codegen(gm)
                best = min(best, (time.perf_counter() - t0) * 1e3)
            return best
        finally:
            compile_mod._lower_cluster_to_kernel = orig_lower

    _ = bench_diamonds(32)
    t128 = bench_diamonds(128)
    t512 = bench_diamonds(512)
    ratio = t512 / max(t128, 1e-3)
    print(f"[Diamond DAG Small-to-Large] D=128: {t128:.2f}ms, D=512: {t512:.2f}ms, ratio={ratio:.2f}x")
    assert t512 < 100.0, f"expected <100ms for 512 diamonds, got {t512:.2f}ms"
    assert ratio < 9.0, f"expected sub-quadratic (~4-5x) scaling, got {ratio:.2f}x"


def test_impure_assert_async_cpu_runtime():
    """Pure-host CPU runtime contract: `torch._assert_async` raises RuntimeError on false condition."""
    def checked(x: torch.Tensor) -> torch.Tensor:
        torch._assert_async((x > 0).all(), "values must be positive")
        return (-x) * 2.0

    torch._dynamo.reset()
    cfn_cpu = torch.compile(checked, backend="gaudi", fullgraph=True)
    torch.testing.assert_close(
        cfn_cpu(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)),
        torch.tensor([-2.0, -4.0, -6.0]),
    )
    with pytest.raises(RuntimeError, match="values must be positive"):
        cfn_cpu(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32))


def test_impure_assert_async_preserved_in_gaudi_emitted_graph():
    """Verify `_assert_async` survives in the Gaudi2 emitted graph alongside VLIW fusion;
    also explicitly record that ATen `aten::_assert_async.msg` is not yet implemented on `gaudi`."""
    dev = _need_device()
    import torch_gaudirt.compile as compile_mod
    from torch._dynamo.backends.common import aot_autograd

    def checked(x: torch.Tensor) -> torch.Tensor:
        torch._assert_async((x > 0).all(), "values must be positive")
        return (-x) * 2.0

    emitted_graphs = []

    def spy_fw(gm, ex):
        res = compile_mod._gaudi_fw_compiler(gm, ex)
        emitted_graphs.append(res)
        return res

    torch._dynamo.reset()
    compile_mod.reset_compile_stats()
    cfn_dev = torch.compile(checked, backend=aot_autograd(fw_compiler=spy_fw), fullgraph=True)
    x_dev = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev)
    with pytest.raises(NotImplementedError):
        cfn_dev(x_dev)
    assert len(emitted_graphs) == 1
    emitted_targets = [n.target for n in emitted_graphs[0].graph.nodes if n.op == "call_function"]
    assert any("_assert_async" in str(t) for t in emitted_targets), (
        f"_assert_async was dropped from emitted graph: {emitted_targets}"
    )
    st = compile_mod.get_compile_stats()
    assert st["fused_kernels"] >= 1 and st["graph_fallbacks"] == 0


def test_aliased_view_and_list_view_mutations_isolated_by_segment_barrier():
    """Verify segment barriers isolate `view_as`, `split`, and `unbind` aliased writes with zero alias guessing."""
    dev = _need_device()
    import operator
    import torch.fx as fx
    import torch_gaudirt.compile as compile_mod

    for mode in ("view_as", "split", "unbind"):
        g = fx.Graph()
        x_n = g.placeholder("x")
        z_n = g.placeholder("z")
        w_n = g.placeholder("w")
        a0 = g.call_function(torch.ops.aten.neg.default, args=(x_n,))
        a1 = g.call_function(torch.ops.aten.add.Scalar, args=(a0, 1.0))
        if mode == "view_as":
            v_n = g.call_function(torch.ops.aten.view_as.default, args=(z_n, z_n))
            w_val = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float32, device=dev)
        elif mode == "split":
            parts = g.call_function(torch.ops.aten.split.Tensor, args=(z_n, 1, 0))
            v_n = g.call_function(operator.getitem, args=(parts, 0))
            w_val = torch.tensor([[10.0, 20.0]], dtype=torch.float32, device=dev)
        else:
            parts = g.call_function(torch.ops.aten.unbind.int, args=(z_n, 0))
            v_n = g.call_function(operator.getitem, args=(parts, 0))
            w_val = torch.tensor([10.0, 20.0], dtype=torch.float32, device=dev)
        _c_n = g.call_function(torch.ops.aten.copy_.default, args=(v_n, w_n))
        o0 = g.call_function(torch.ops.aten.add.Tensor, args=(a1, z_n))
        o1 = g.call_function(torch.ops.aten.mul.Scalar, args=(o0, 2.0))
        g.output(o1)
        gm = fx.GraphModule(torch.nn.Module(), g)

        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev)
        z = torch.zeros((2, 2), dtype=torch.float32, device=dev)
        compile_mod.reset_compile_stats()
        new_gm = compile_mod._gaudi_fw_compiler(gm, [x, z, w_val])
        st = compile_mod.get_compile_stats()
        assert st["fused_kernels"] == 2 and st["graph_fallbacks"] == 0, f"mode={mode}: {st}"

        emitted = list(new_gm.graph.nodes)
        copy_pos = next(i for i, n in enumerate(emitted) if n.target is torch.ops.aten.copy_.default)
        fused_pos = [i for i, n in enumerate(emitted) if n.op == "call_module"]
        assert fused_pos[0] < copy_pos < fused_pos[1], f"mode={mode}: fused={fused_pos} copy={copy_pos}"

        got = new_gm(x, z, w_val).cpu()
        z_exp = torch.zeros((2, 2), dtype=torch.float32)
        if mode == "view_as":
            z_exp.copy_(w_val.cpu())
        else:
            z_exp[0].copy_(w_val.cpu().reshape(2))
        torch.testing.assert_close(got, (((-x.cpu()) + 1.0) + z_exp) * 2.0)


def test_high_fanout_shared_upstream_merges_linear():
    """Audit complexity: N multi-cluster merges on an N-fanout upstream node must stay O(N)."""
    import gc
    import torch.fx as fx
    import torch_gaudirt.compile as compile_mod
    from torch._subclasses.fake_tensor import FakeTensorMode

    def bench_shared_upstream(n_branches: int) -> tuple[float, int]:
        g = fx.Graph()
        x = g.placeholder("x")
        with FakeTensorMode():
            fx_t = torch.empty((16, 64), dtype=torch.bfloat16, device="gaudi:0")
        x.meta["val"] = fx_t
        # High-fanout upstream node `u` read by all N branches!
        u = g.call_function(torch.ops.aten.add.Scalar, args=(x, 1.0))
        u.meta["val"] = fx_t
        branches = []
        for i in range(n_branches):
            b = g.call_function(torch.ops.aten.add.Scalar, args=(u, float(i + 1)))
            b.meta["val"] = fx_t
            branches.append(b)
        acc = branches[0]
        for i in range(1, n_branches):
            acc = g.call_function(torch.ops.aten.add.Tensor, args=(acc, branches[i]))
            acc.meta["val"] = fx_t
        g.output(acc)
        gm = fx.GraphModule(torch.nn.Module(), g)

        merge_calls = [0]
        orig_merge = compile_mod._try_merge_clusters_with_node

        def counting_merge(sg, cl_group, vid):
            merge_calls[0] += 1
            return orig_merge(sg, cl_group, vid)

        orig_lower = compile_mod._lower_cluster_to_kernel
        compile_mod._try_merge_clusters_with_node = counting_merge
        compile_mod._lower_cluster_to_kernel = lambda sg, ordered, mset, ash, rr, kn: (None, [0], [], [ordered[-1]])
        try:
            best = 1e9
            for _ in range(3):
                merge_calls[0] = 0
                gc.collect()
                t0 = time.perf_counter()
                compile_mod._partition_and_lower_codegen(gm)
                best = min(best, (time.perf_counter() - t0) * 1e3)
            return best, merge_calls[0]
        finally:
            compile_mod._try_merge_clusters_with_node = orig_merge
            compile_mod._lower_cluster_to_kernel = orig_lower

    _ = bench_shared_upstream(32)
    t256, m256 = bench_shared_upstream(256)
    t1024, m1024 = bench_shared_upstream(1024)
    ratio = t1024 / max(t256, 1e-3)
    print(f"[High-Fanout Shared Upstream] N=256 ({m256} merges): {t256:.2f}ms, N=1024 ({m1024} merges): {t1024:.2f}ms, ratio={ratio:.2f}x")
    assert m1024 >= 500, f"expected >=500 multi-cluster merges, got {m1024}"
    assert t1024 < 120.0, f"expected <120ms for 1024 high-fanout merges, got {t1024:.2f}ms"
    assert ratio < 9.0, f"expected linear (~4-5x) scaling, got {ratio:.2f}x"


def test_consecutive_writes_linear_zero_ordering_edges():
    """R2: 1,024 consecutive writes on the same tensor build O(N) edges (not 523,776 pairwise edges)."""
    import gc
    import torch.fx as fx
    import torch_gaudirt.compile as compile_mod
    from torch._subclasses.fake_tensor import FakeTensorMode

    def bench_writes(n_writes: int) -> tuple[float, int]:
        g = fx.Graph()
        z = g.placeholder("z")
        w = g.placeholder("w")
        with FakeTensorMode():
            fx_t = torch.empty((16, 64), dtype=torch.bfloat16, device="gaudi:0")
        z.meta["val"] = fx_t
        w.meta["val"] = fx_t
        for _ in range(n_writes):
            c = g.call_function(torch.ops.aten.copy_.default, args=(z, w))
            c.meta["val"] = fx_t
        g.output(z)
        gm = fx.GraphModule(torch.nn.Module(), g)

        best = 1e9
        edge_count = 0
        for _ in range(3):
            gc.collect()
            t0 = time.perf_counter()
            sg = compile_mod._build_semantic_graph(gm)
            best = min(best, (time.perf_counter() - t0) * 1e3)
            edge_count = sum(len(ps) for ps in sg.data_preds)
        return best, edge_count

    _ = bench_writes(32)
    t256, e256 = bench_writes(256)
    t1024, e1024 = bench_writes(1024)
    ratio = t1024 / max(t256, 1e-3)
    print(f"[Consecutive Writes] N=256 ({e256} edges): {t256:.2f}ms, N=1024 ({e1024} edges): {t1024:.2f}ms, ratio={ratio:.2f}x")
    assert e1024 == 2 * 1024 + 1, f"expected strictly linear 2N+1 data edges, got {e1024}"
    assert t1024 < 60.0 and ratio < 9.0


def test_independent_verifier_catches_all_five_injected_faults():
    """R3 fault injection: independent post-emit verifier must reject all 5 injected corruptions."""
    import operator
    import types
    import torch.fx as fx
    import torch_gaudirt.compile as compile_mod
    from torch._subclasses.fake_tensor import FakeTensorMode

    def make_sample():
        g = fx.Graph()
        x = g.placeholder("x")
        cond = g.placeholder("cond")
        with FakeTensorMode():
            fx_t = torch.empty((4, 8), dtype=torch.float32, device="gaudi:0")
            fx_h = torch.empty((4, 4), dtype=torch.float32, device="gaudi:0")
            fx_c = torch.empty((), dtype=torch.bool, device="cpu")
        x.meta["val"] = fx_t
        cond.meta["val"] = fx_c
        sp = g.call_function(torch.ops.aten.split.Tensor, args=(x, 4, -1))
        a = g.call_function(operator.getitem, args=(sp, 0))
        b = g.call_function(operator.getitem, args=(sp, 1))
        a.meta["val"] = fx_h
        b.meta["val"] = fx_h
        p0 = g.call_function(torch.ops.aten.mul.Tensor, args=(a, b))
        p0.meta["val"] = fx_h
        aa = g.call_function(torch.ops.aten._assert_async.msg, args=(cond, "ok"))
        p1 = g.call_function(torch.ops.aten.add.Scalar, args=(p0, 1.0))
        p2 = g.call_function(torch.ops.aten.mul.Scalar, args=(p1, 2.0))
        p1.meta["val"] = fx_h
        p2.meta["val"] = fx_h
        g.output((p2, a))
        gm = fx.GraphModule(torch.nn.Module(), g)
        sg = compile_mod._build_semantic_graph(gm)
        _part, active = compile_mod._plan_partitions(sg)

        lowered = {}
        for cl in active.values():
            ext_out = sorted(cl.ext_out_user_counts.keys())
            is_prof, real_ops, _ = compile_mod._evaluate_cluster_profitability(sg, sorted(cl.members), set(ext_out))
            if not is_prof:
                continue
            fk = types.SimpleNamespace(num_inputs=len(cl.ext_in_counts), num_outputs=len(ext_out), num_srfs=0)
            in_ids = [pid for pid, _ in cl.ext_in_counts.keys()]
            lowered[cl.cid] = compile_mod._LoweredCluster(
                cid=cl.cid,
                seg_id=cl.seg_id,
                kernel=fk,
                in_ids=in_ids,
                srf_ids=[],
                out_ids=ext_out,
                member_set=cl.member_set,
                covered_ids=set(),
                first_topo=min(cl.members),
                real_ops=real_ops,
            )
        new_gm, orig_to_new = compile_mod._emit_execution_graph(sg, lowered)
        return sg, new_gm, orig_to_new

    # Sanity: clean emitted graph passes.
    sg, new_gm, o2n = make_sample()
    compile_mod._verify_emitted_graph(sg, new_gm, o2n)

    # Fault 1: delete `_assert_async`
    sg, new_gm, o2n = make_sample()
    aa_node = next(n for n in new_gm.graph.nodes if n.target is torch.ops.aten._assert_async.msg)
    new_gm.graph.erase_node(aa_node)
    with pytest.raises(AssertionError, match="dropped"):
        compile_mod._verify_emitted_graph(sg, new_gm, o2n)

    # Fault 2: swap `_assert_async` after segment-2 kernel (crosses barrier)
    sg, new_gm, o2n = make_sample()
    aa_node = next(n for n in new_gm.graph.nodes if n.target is torch.ops.aten._assert_async.msg)
    k_nodes = [n for n in new_gm.graph.nodes if n.op == "call_module"]
    k_nodes[-1].append(aa_node)
    with pytest.raises(AssertionError, match="crossed prior barrier"):
        compile_mod._verify_emitted_graph(sg, new_gm, o2n)

    # Fault 3: drop a live output from `output` node (replace `(p2, a)` with `(p2, p2)` -> provenance mismatch)
    sg, new_gm, o2n = make_sample()
    out_n = next(n for n in new_gm.graph.nodes if n.op == "output")
    p2_n, _a_n = out_n.args[0]
    out_n.args = ((p2_n, p2_n),)
    with pytest.raises(AssertionError, match="provenance mismatch"):
        compile_mod._verify_emitted_graph(sg, new_gm, o2n)

    # Fault 4: add an unused dummy output slot to a kernel
    sg, new_gm, o2n = make_sample()
    k0 = next(n for n in new_gm.graph.nodes if n.op == "call_module")
    new_gm.get_submodule(str(k0.target))._kernel.num_outputs = 2
    with pytest.raises(AssertionError, match="only .* live"):
        compile_mod._verify_emitted_graph(sg, new_gm, o2n)

    # Fault 5: alter escaping view source (`getitem(split, 0)` -> `getitem(split, 1)`)
    sg, new_gm, o2n = make_sample()
    gi_n = next(n for n in new_gm.graph.nodes if n.target is operator.getitem)
    gi_n.args = (gi_n.args[0], 1)
    with pytest.raises(AssertionError, match="literal arg changed"):
        compile_mod._verify_emitted_graph(sg, new_gm, o2n)


def test_rng_upstream_aot_autograd_contract():
    """Document upstream PyTorch `aot_autograd` RNG dead-op elimination: Gaudi matches AOTAutograd identically."""
    from torch._dynamo.backends.common import aot_autograd

    def fn(x):
        _unused = torch.rand(4)
        return x + 1.0

    x = torch.zeros(4)
    torch._dynamo.reset()
    torch.manual_seed(123)
    c_aot = torch.compile(fn, backend=aot_autograd(fw_compiler=lambda gm, ex: gm))
    c_aot(x)
    r_aot = torch.rand(1).item()

    torch._dynamo.reset()
    torch.manual_seed(123)
    c_gaudi = torch.compile(fn, backend="gaudi")
    c_gaudi(x)
    r_gaudi = torch.rand(1).item()

    assert r_gaudi == r_aot, f"Gaudi must match upstream AOTAutograd RNG contract: {r_gaudi} vs {r_aot}"


def test_randomized_dag_property_differential():
    """R3 property test: 150 randomized DAGs (broadcasts, square [N,N]+[N], reductions, softmax,
    chunk views, multi-outputs) verified against both eager execution and `_verify_cluster_exact` oracle."""
    dev = _need_device()
    import random
    import torch_gaudirt.compile as compile_mod
    from torch._dynamo.backends.common import aot_autograd

    rng = random.Random(20261216)

    def build_random_fn(seed: int):
        r = random.Random(seed)
        shape_mode = r.choice(["rect", "square"])
        n_steps = r.randint(3, 10)
        ops = []
        # Pool entries: (idx, kind) where kind in {"2d", "row_keep", "row_nokeep", "col"}
        for s in range(n_steps):
            choice = r.choice(["unary", "bin_2d", "bin_bcast", "reduce_sum", "softmax", "split_use"])
            ops.append((choice, r.randint(0, 100), r.randint(0, 100), r.choice([True, False]), r.uniform(-2.0, 2.0)))
        n_outs = r.randint(1, 3)

        def fn(x, b_col, b_row, gu):
            vals_2d = [x]
            vals_row_k = [b_row]
            vals_col = [b_col]
            all_outs = [x]
            for kind, i0, i1, flag, sc in ops:
                a = vals_2d[i0 % len(vals_2d)]
                if kind == "unary":
                    u = [lambda t: -t, lambda t: F.relu(t), lambda t: F.silu(t), lambda t: torch.sigmoid(t)][i1 % 4]
                    v = u(a)
                    vals_2d.append(v)
                    all_outs.append(v)
                elif kind == "bin_2d":
                    b = vals_2d[i1 % len(vals_2d)]
                    v = (a + b) if flag else (a - b * 0.5)
                    vals_2d.append(v)
                    all_outs.append(v)
                elif kind == "bin_bcast":
                    b = vals_col[i1 % len(vals_col)] if flag else vals_row_k[i1 % len(vals_row_k)]
                    v = (a + b) * 0.5 + sc * 0.1
                    vals_2d.append(v)
                    all_outs.append(v)
                elif kind == "reduce_sum":
                    rs = a.sum(dim=-1, keepdim=flag) * 0.125
                    all_outs.append(rs)
                    if flag:
                        vals_row_k.append(rs)
                    elif shape_mode == "square":
                        # Square [N, N] + [N] (`keepdim=False`) broadcasts along rows (ColVec)!
                        v_sq = a + rs
                        vals_2d.append(v_sq)
                        all_outs.append(v_sq)
                elif kind == "softmax":
                    sm = F.softmax(a, dim=-1)
                    vals_2d.append(sm)
                    all_outs.append(sm)
                elif kind == "split_use":
                    h0, h1 = gu.chunk(2, dim=-1)
                    v = h0 * h1 + a * 0.25
                    vals_2d.append(v)
                    all_outs.append(v)
                    if flag:
                        # Escaping split view alongside fused consumer!
                        all_outs.append(h0)
            chosen = tuple(all_outs[-(k % len(all_outs) + 1)] for k in range(n_outs))
            return chosen[0] if len(chosen) == 1 else chosen

        return fn, shape_mode

    def oracle_fw(gm, ex):
        sg = compile_mod._build_semantic_graph(gm)
        _part, active = compile_mod._plan_partitions(sg)
        for cl in active.values():
            if not cl.valid:
                continue
            facts = compile_mod._verify_cluster_exact(sg, cl.member_set, cl.anchor_shape)
            assert facts is not None
            assert cl.max_stage == facts.max_stage
            assert cl.node_stage == facts.node_stage
            assert set(cl.ext_in_counts.keys()) == set(facts.ext_in_keys)
            assert set(cl.ext_out_user_counts.keys()) == set(facts.ext_outs)
            assert cl.max_in_topo == facts.max_in_topo
            assert cl.min_out_topo == facts.min_out_topo
        return compile_mod._gaudi_fw_compiler(gm, ex)

    # Pre-allocate reusable input tensors for both rectangular and square shapes.
    inputs_map = {}
    for mode, (R, C) in [("rect", (6, 8)), ("square", (8, 8))]:
        inputs_map[mode] = (
            (_randn((R, C), torch.float32, dev) * 0.5),
            (_randn((C,), torch.float32, dev) * 0.5),
            (_randn((R, 1), torch.float32, dev) * 0.5),
            (_randn((R, 2 * C), torch.float32, dev) * 0.5),
        )

    total_fused = 0
    for trial in range(150):
        fn, mode = build_random_fn(rng.randint(0, 10_000_000))
        args = inputs_map[mode]
        ref = fn(*args)
        torch._dynamo.reset()
        compile_mod.reset_compile_stats()
        cfn = torch.compile(fn, backend=aot_autograd(fw_compiler=oracle_fw), fullgraph=True)
        got = cfn(*args)
        st = compile_mod.get_compile_stats()
        assert st["graph_fallbacks"] == 0, f"trial {trial} graph fallback: {st}"
        assert st["vliw_compile_fallbacks"] == 0, f"trial {trial} vliw fallback: {st}"
        total_fused += st["fused_kernels"]
        if isinstance(ref, tuple):
            assert isinstance(got, tuple) and len(got) == len(ref)
            for g_t, r_t in zip(got, ref):
                torch.testing.assert_close(g_t.cpu(), r_t.cpu(), atol=5e-3, rtol=5e-3)
        else:
            torch.testing.assert_close(got.cpu(), ref.cpu(), atol=5e-3, rtol=5e-3)
    assert total_fused > 0, "expected randomized DAG suite to exercise actual VLIW kernel fusion"
    print(f"[Randomized DAG Differential] 150 trials passed, total_fused_kernels={total_fused}")


def test_auto_functionalized_custom_op_reinplaced_zero_clone():
    """R4 regression: mutable custom ops (e.g. KV-pool writes) must be reinplaced with zero
    `auto_functionalized*` wrappers and zero full-tensor `clone()`/`copy_()` allocations."""
    import torch_gaudirt.compile as compile_mod
    from torch._dynamo.backends.common import aot_autograd

    @torch.library.custom_op("gaudi_test_r4::inplace_write", mutates_args={"dst"})
    def _inplace_write(src: torch.Tensor, dst: torch.Tensor) -> None:
        dst[: src.shape[0]].copy_(src)

    @_inplace_write.register_fake
    def _(src: torch.Tensor, dst: torch.Tensor) -> None:
        return None

    emitted: list[str] = []

    def spy_fw(gm, ex):
        out_gm = compile_mod._gaudi_fw_compiler(gm, ex)
        emitted.append(out_gm.code)
        return out_gm

    def fn_cpu(src, dst):
        h = (src + 1.0) * 2.0
        _inplace_write(h, dst)
        return (h - 0.5) * 3.0

    src = torch.randn(4, 16)
    dst = torch.zeros(1024, 16)
    dst_ref = dst.clone()
    ref = fn_cpu(src, dst_ref)
    torch._dynamo.reset()
    cfn = torch.compile(
        fn_cpu,
        backend=aot_autograd(fw_compiler=spy_fw, keep_inference_input_mutations=True),
        fullgraph=True,
    )
    got = cfn(src, dst)
    torch.testing.assert_close(got, ref)
    torch.testing.assert_close(dst, dst_ref)
    assert len(emitted) == 1
    assert "auto_functionalized" not in emitted[0], emitted[0]
    assert "clone" not in emitted[0], emitted[0]
    assert "copy_" not in emitted[0], emitted[0]

    # Also verify via formal `backend="gaudi"` on real Gaudi2 `kv_store_rows_` with zero KV-pool clone.
    if torch_gaudirt.has_device_support():
        dev = _need_device()

        def fn_kv(s, slots, kv):
            h = (s + 1.0) * 2.0
            torch.ops.gaudi.kv_store_rows_(h, slots.to(torch.int32), kv, None, "bf16")
            return (h - 0.5) * 3.0

        s_d = torch.randn(4, 128, dtype=torch.bfloat16).to(dev)
        slots_d = torch.tensor([0, 3, 7, 11], dtype=torch.int64).to(dev)
        kv_d = torch.zeros(65536, 128, dtype=torch.bfloat16).to(dev)  # 16 MiB pool
        kv_ref = kv_d.clone()
        ref_d = fn_kv(s_d, slots_d, kv_ref)
        torch.gaudi.synchronize(dev.index)

        torch._dynamo.reset()
        compile_mod.reset_compile_stats()
        base_mem = torch.gaudi.memory_allocated(dev.index)
        torch.gaudi.reset_peak_memory_stats(dev.index)
        got_d = torch.compile(fn_kv, backend="gaudi", fullgraph=True)(s_d, slots_d, kv_d)
        torch.gaudi.synchronize(dev.index)
        peak_delta = torch.gaudi.max_memory_allocated(dev.index) - base_mem
        st = compile_mod.get_compile_stats()
        assert st["fused_kernels"] == 2 and st["graph_fallbacks"] == 0, st
        assert peak_delta < kv_d.nbytes // 2, f"KV pool was unexpectedly cloned: peak_delta={peak_delta}"
        torch.testing.assert_close(got_d.cpu(), ref_d.cpu(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(kv_d.cpu(), kv_ref.cpu())


def test_fallback_preserves_original_graph_with_auto_functionalized(monkeypatch, caplog):
    """Transactional fallback contract: `gm` passed to `_gaudi_fw_compiler` is NEVER mutated,
    even when `auto_functionalized*` reinplacing runs before a failing VLIW lowering step."""
    import logging
    import torch_gaudirt.compile as compile_mod
    from torch._dynamo.backends.common import aot_autograd

    @torch.library.custom_op("gaudi_test_r4::inplace_write_tx", mutates_args={"dst"})
    def _inplace_write_tx(src: torch.Tensor, dst: torch.Tensor) -> None:
        dst[: src.shape[0]].copy_(src)

    @_inplace_write_tx.register_fake
    def _(src: torch.Tensor, dst: torch.Tensor) -> None:
        return None

    def fn(src, dst):
        h = (src + 1.0) * 2.0
        _inplace_write_tx(h, dst)
        return (h - 0.5) * 3.0

    # Case 1: reinplace succeeds, VLIW lowering fails -> `gm` untouched, returned graph reinplaced.
    observed = {}

    def spy_lowering_fail(gm, ex):
        before_code = gm.code
        assert "auto_functionalized" in before_code
        compile_mod.reset_compile_stats()
        with caplog.at_level(logging.WARNING, logger="torch_gaudirt.compile"):
            ret = compile_mod._gaudi_fw_compiler(gm, ex)
        observed["gm"] = gm
        observed["ret"] = ret
        observed["before_code"] = before_code
        observed["after_code"] = gm.code
        observed["stats"] = compile_mod.get_compile_stats()
        return ret

    def boom_lower(*_args, **_kwargs):
        raise RuntimeError("injected lowering failure")

    monkeypatch.setattr(compile_mod, "_partition_and_lower_codegen", boom_lower)
    src = torch.randn(4, 8)
    dst = torch.zeros(32, 8)
    dst_ref = dst.clone()
    ref = fn(src, dst_ref)
    caplog.clear()
    torch._dynamo.reset()
    got = torch.compile(
        fn,
        backend=aot_autograd(fw_compiler=spy_lowering_fail, keep_inference_input_mutations=True),
        fullgraph=True,
    )(src, dst)
    assert observed["ret"] is not observed["gm"]
    assert observed["after_code"] == observed["before_code"]
    assert "auto_functionalized" in observed["after_code"]
    assert "auto_functionalized" not in observed["ret"].code
    assert "clone" not in observed["ret"].code
    assert observed["stats"]["graph_fallbacks"] == 1
    assert "reinplaced (zero-clone)" in caplog.text
    torch.testing.assert_close(got, ref)
    torch.testing.assert_close(dst, dst_ref)

    # Case 2: reinplace itself fails -> `gm` untouched, returns `gm` with clone-risk warning.
    def boom_reinplace(*_args, **_kwargs):
        raise RuntimeError("injected reinplace failure")

    monkeypatch.setattr(compile_mod, "_reinplace_auto_functionalized", boom_reinplace)
    observed.clear()
    dst2 = torch.zeros(32, 8)
    caplog.clear()
    torch._dynamo.reset()
    got2 = torch.compile(
        fn,
        backend=aot_autograd(fw_compiler=spy_lowering_fail, keep_inference_input_mutations=True),
        fullgraph=True,
    )(src, dst2)
    assert observed["ret"] is observed["gm"]
    assert observed["after_code"] == observed["before_code"]
    assert "auto_functionalized" in observed["ret"].code
    assert observed["stats"]["graph_fallbacks"] == 1
    assert "may be cloned at runtime" in caplog.text
    torch.testing.assert_close(got2, ref)
    torch.testing.assert_close(dst2, dst_ref)
