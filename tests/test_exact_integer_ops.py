# SPDX-License-Identifier: Apache-2.0
"""Bit-exact silicon verification for 32-bit and 64-bit integer ATen ops (0-LUT, zero FP32 rounding)."""

from __future__ import annotations

import os
import pytest
import torch
import torch_gaudirt


def _gaudi_dev() -> torch.device:
    if not torch.gaudi.is_available():
        pytest.skip("Gaudi device not available")
    idx = int(os.environ.get("GAUDI_TEST_MODULE_ID", "0"))
    return torch.device(f"gaudi:{idx}")


def _assert_exact(got: torch.Tensor, ref: torch.Tensor, label: str = "") -> None:
    got_cpu = got.cpu()
    assert got_cpu.dtype == ref.dtype, f"{label}: dtype {got_cpu.dtype} != {ref.dtype}"
    assert got_cpu.shape == ref.shape, f"{label}: shape {got_cpu.shape} != {ref.shape}"
    assert torch.equal(got_cpu, ref), (
        f"{label}: mismatch!\n  got[:12]={got_cpu.flatten()[:12].tolist()}\n"
        f"  ref[:12]={ref.flatten()[:12].tolist()}"
    )


def test_i32_exact_above_2_24_and_2d_indexing() -> None:
    """Reproduces the exact >= 2^24 indexing pattern (16 * 1_048_576 + {0..7}) plus extremes."""
    dev = _gaudi_dev()

    # 2D indexing with stride 1_048_576 and row 16 -> linear offset 16_777_216 = 2^24!
    table_cpu = torch.arange(18 * 1_048_576, dtype=torch.int32).view(18, 1_048_576)
    table_g = table_cpu.to(dev)
    row_idx = torch.tensor([16, 16, 16, 16, 16, 17, 17, -1], dtype=torch.int32)
    col_idx = torch.tensor([0, 1, 2, 3, 4, 1, 3, -1], dtype=torch.int32)
    got = table_g[row_idx.to(dev), col_idx.to(dev)]
    ref = table_cpu[row_idx.long(), col_idx.long()]
    _assert_exact(got, ref, "2d_index_above_2_24")

    # 2D index_put_ at row 16 (linear offsets >= 2^24)
    dst_cpu = torch.zeros((18, 1_048_576), dtype=torch.int32)
    dst_g = dst_cpu.to(dev)
    vals = torch.tensor([256, 257, 258, 259, 260, 16777217, 16777219, 2147483647], dtype=torch.int32)
    dst_cpu[row_idx.long(), col_idx.long()] = vals
    dst_g[row_idx.to(dev), col_idx.to(dev)] = vals.to(dev)
    _assert_exact(dst_g[row_idx.to(dev), col_idx.to(dev)], vals, "2d_index_put_above_2_24")


@pytest.mark.parametrize("n", [1, 7, 63, 64, 65, 255, 256, 257, 1029])
def test_i32_all_ops_bit_exact(n: int) -> None:
    dev = _gaudi_dev()
    edge_a = [
        0, 1, -1, 16777215, 16777216, 16777217, 16777218, 16777219,
        -16777217, -16777219, 2147483647, -2147483648, 2147483646, -2147483647,
        123456789, -987654321,
    ]
    edge_b = [
        1, -1, 2, -2, 3, -3, 16777217, -16777217,
        1048576, 7, -7, 2147483647, -2147483648, 65537, -65537, 13,
    ]
    a_cpu = torch.tensor([edge_a[i % len(edge_a)] + (i if i % 2 else -i) for i in range(n)], dtype=torch.int32)
    b_cpu = torch.tensor([edge_b[i % len(edge_b)] for i in range(n)], dtype=torch.int32)
    # Keep b non-zero for div/rem and avoid INT32_MIN / -1 UB in CPU torch
    b_div_cpu = b_cpu.clone()
    b_div_cpu[(a_cpu == -2147483648) & (b_div_cpu == -1)] = 3
    b_div_cpu[b_div_cpu == 0] = 5

    a_g, b_g, b_div_g = a_cpu.to(dev), b_cpu.to(dev), b_div_cpu.to(dev)

    # Binary tensor-tensor
    _assert_exact(a_g + b_g, a_cpu + b_cpu, f"i32_add_{n}")
    _assert_exact(a_g - b_g, a_cpu - b_cpu, f"i32_sub_{n}")
    _assert_exact(a_g * b_g, a_cpu * b_cpu, f"i32_mul_{n}")
    _assert_exact(torch.minimum(a_g, b_g), torch.minimum(a_cpu, b_cpu), f"i32_min_{n}")
    _assert_exact(torch.maximum(a_g, b_g), torch.maximum(a_cpu, b_cpu), f"i32_max_{n}")
    _assert_exact(a_g & b_g, a_cpu & b_cpu, f"i32_and_{n}")
    _assert_exact(a_g | b_g, a_cpu | b_cpu, f"i32_or_{n}")
    _assert_exact(a_g ^ b_g, a_cpu ^ b_cpu, f"i32_xor_{n}")
    _assert_exact(torch.div(a_g, b_div_g, rounding_mode="floor"),
                  torch.div(a_cpu, b_div_cpu, rounding_mode="floor"), f"i32_fdiv_{n}")
    _assert_exact(torch.div(a_g, b_div_g, rounding_mode="trunc"),
                  torch.div(a_cpu, b_div_cpu, rounding_mode="trunc"), f"i32_tdiv_{n}")
    _assert_exact(torch.remainder(a_g, b_div_g), torch.remainder(a_cpu, b_div_cpu), f"i32_rem_{n}")

    # Scalar binary (including scalars > 2^24 and scalar-on-lhs)
    for sc in [16777217, -16777219, 1048576, -7, 3]:
        _assert_exact(a_g + sc, a_cpu + sc, f"i32_adds_{sc}_{n}")
        _assert_exact(sc + a_g, sc + a_cpu, f"i32_radds_{sc}_{n}")
        _assert_exact(a_g - sc, a_cpu - sc, f"i32_subs_{sc}_{n}")
        _assert_exact(sc - a_g, sc - a_cpu, f"i32_rsubs_{sc}_{n}")
        _assert_exact(a_g * sc, a_cpu * sc, f"i32_muls_{sc}_{n}")
        _assert_exact(torch.div(a_g, sc, rounding_mode="floor"),
                      torch.div(a_cpu, sc, rounding_mode="floor"), f"i32_fdivs_{sc}_{n}")
        _assert_exact(torch.div(a_g, sc, rounding_mode="trunc"),
                      torch.div(a_cpu, sc, rounding_mode="trunc"), f"i32_tdivs_{sc}_{n}")
        _assert_exact(torch.remainder(a_g, sc), torch.remainder(a_cpu, sc), f"i32_rems_{sc}_{n}")

    # Unary & Clamp & Fill
    _assert_exact(-a_g, -a_cpu, f"i32_neg_{n}")
    _assert_exact(a_g.abs(), a_cpu.abs(), f"i32_abs_{n}")
    _assert_exact(torch.relu(a_g), torch.relu(a_cpu), f"i32_relu_{n}")
    _assert_exact(torch.clamp(a_g, min=-16777217, max=16777219),
                  torch.clamp(a_cpu, min=-16777217, max=16777219), f"i32_clamp_{n}")
    filled = torch.empty(n, dtype=torch.int32, device=dev).fill_(16777217)
    _assert_exact(filled, torch.full((n,), 16777217, dtype=torch.int32), f"i32_fill_{n}")

    # Comparisons (tensor-tensor and tensor-scalar including >= 2^24 and out-of-i32 scalar)
    for fn_name, fn in [
        ("eq", torch.eq), ("ne", torch.ne), ("lt", torch.lt),
        ("le", torch.le), ("gt", torch.gt), ("ge", torch.ge),
    ]:
        _assert_exact(fn(a_g, b_g), fn(a_cpu, b_cpu), f"i32_{fn_name}_t_{n}")
        _assert_exact(fn(a_g, 16777217), fn(a_cpu, 16777217), f"i32_{fn_name}_s_{n}")
        _assert_exact(fn(a_g, -16777219), fn(a_cpu, -16777219), f"i32_{fn_name}_sneg_{n}")
        _assert_exact(fn(a_g, 2147483647), fn(a_cpu, 2147483647), f"i32_{fn_name}_smax_{n}")

    # Where & masked_fill_
    cond_cpu = (torch.arange(n) % 3) == 0
    cond_g = cond_cpu.to(dev)
    _assert_exact(torch.where(cond_g, a_g, b_g), torch.where(cond_cpu, a_cpu, b_cpu), f"i32_where_tt_{n}")
    _assert_exact(torch.where(cond_g, 16777217, b_g), torch.where(cond_cpu, 16777217, b_cpu), f"i32_where_st_{n}")
    mf_cpu = a_cpu.clone().masked_fill_(cond_cpu, 16777219)
    mf_g = a_g.clone().masked_fill_(cond_g, 16777219)
    _assert_exact(mf_g, mf_cpu, f"i32_masked_fill_{n}")


@pytest.mark.parametrize("n", [1, 31, 32, 33, 257])
def test_i64_all_ops_bit_exact(n: int) -> None:
    dev = _gaudi_dev()
    edge_a = [
        0, 1, -1, 1 << 40, -(1 << 40), (1 << 53) + 1, -((1 << 53) + 3),
        (1 << 62) - 17, -(1 << 62) + 19, 16777217, -16777219,
    ]
    edge_b = [1, -1, 3, -7, (1 << 35) + 5, -((1 << 35) + 9), 1048576, 16777217]
    a_cpu = torch.tensor([edge_a[i % len(edge_a)] + i for i in range(n)], dtype=torch.int64)
    b_cpu = torch.tensor([edge_b[i % len(edge_b)] for i in range(n)], dtype=torch.int64)
    a_g, b_g = a_cpu.to(dev), b_cpu.to(dev)

    _assert_exact(a_g + b_g, a_cpu + b_cpu, f"i64_add_{n}")
    _assert_exact(a_g - b_g, a_cpu - b_cpu, f"i64_sub_{n}")
    _assert_exact(a_g * b_g, a_cpu * b_cpu, f"i64_mul_{n}")
    _assert_exact(torch.minimum(a_g, b_g), torch.minimum(a_cpu, b_cpu), f"i64_min_{n}")
    _assert_exact(torch.maximum(a_g, b_g), torch.maximum(a_cpu, b_cpu), f"i64_max_{n}")
    _assert_exact(torch.div(a_g, b_g, rounding_mode="floor"),
                  torch.div(a_cpu, b_cpu, rounding_mode="floor"), f"i64_fdiv_{n}")
    _assert_exact(torch.div(a_g, b_g, rounding_mode="trunc"),
                  torch.div(a_cpu, b_cpu, rounding_mode="trunc"), f"i64_tdiv_{n}")
    _assert_exact(torch.remainder(a_g, b_g), torch.remainder(a_cpu, b_cpu), f"i64_rem_{n}")
    _assert_exact(-a_g, -a_cpu, f"i64_neg_{n}")
    _assert_exact(a_g.abs(), a_cpu.abs(), f"i64_abs_{n}")
    _assert_exact(torch.clamp(a_g, min=-(1 << 40), max=(1 << 40) + 1),
                  torch.clamp(a_cpu, min=-(1 << 40), max=(1 << 40) + 1), f"i64_clamp_{n}")

    big_c = (1 << 50) + 123456789
    _assert_exact(torch.empty(n, dtype=torch.int64, device=dev).fill_(big_c),
                  torch.full((n,), big_c, dtype=torch.int64), f"i64_fill_{n}")
    _assert_exact(big_c - a_g, big_c - a_cpu, f"i64_rsub_{n}")

    for fn_name, fn in [
        ("eq", torch.eq), ("ne", torch.ne), ("lt", torch.lt),
        ("le", torch.le), ("gt", torch.gt), ("ge", torch.ge),
    ]:
        _assert_exact(fn(a_g, b_g), fn(a_cpu, b_cpu), f"i64_{fn_name}_t_{n}")
        _assert_exact(fn(a_g, (1 << 40) + 1), fn(a_cpu, (1 << 40) + 1), f"i64_{fn_name}_s_{n}")

    # Upper-32-bit-only non-zero to bool!
    hi_only = torch.tensor([0, 1 << 32, -(1 << 32), 1 << 62], dtype=torch.int64)
    _assert_exact(hi_only.to(dev).bool(), hi_only.bool(), f"i64_to_bool_{n}")


def test_i32_i64_capture_replay_and_unaligned_slice() -> None:
    dev = _gaudi_dev()
    # Unaligned slice (offset by 3 int32 = 12 bytes, not 256B-aligned!) tests Pitfall #9 fallback.
    buf = torch.arange(300, dtype=torch.int32, device=dev) + 16777216
    s_in = buf[3:270]
    s_out = torch.zeros(300, dtype=torch.int32, device=dev)
    s_out_slice = s_out[5:272]
    torch.add(s_in, 1, out=s_out_slice)
    _assert_exact(s_out_slice, torch.arange(3, 270, dtype=torch.int32) + 16777217, "i32_unaligned_slice")

    # Graph capture/replay of exact int32 + int64 fills and arithmetic > 2^24
    x32 = torch.tensor([16777216, 16777217, 16777218, 16777219], dtype=torch.int32, device=dev)
    out32 = torch.empty_like(x32)
    out64 = torch.empty(4, dtype=torch.int64, device=dev)
    with torch.gaudi.graph(dev) as g:
        tmp = (x32 * 3 + 16777217) // 2
        out32.copy_(tmp)
        out64.fill_((1 << 50) + 77)
    g.replay()
    ref32 = (x32.cpu() * 3 + 16777217) // 2
    _assert_exact(out32, ref32, "i32_graph_replay")
    _assert_exact(out64, torch.full((4,), (1 << 50) + 77, dtype=torch.int64), "i64_graph_fill_replay")


def test_i64_to_float_ieee754_bit_exact() -> None:
    """Verify full 64-bit signed int64 -> float32/bf16/fp16 bit-exact IEEE-754 RNE parity."""
    dev = _gaudi_dev()
    edge_vals = [
        0, 1, -1, 2, -2,
        (1 << 24) - 1, 1 << 24, (1 << 24) + 1, (1 << 24) + 2, (1 << 24) + 3,
        -((1 << 24) + 1), -((1 << 24) + 3),
        (1 << 31) - 1, 1 << 31, (1 << 31) + 1, -(1 << 31), -(1 << 31) - 1,
        0xD0E266A9, 0xFEE4F8FF, 0xFFFFFFFF,  # unsigned 32-bit Philox words > INT32_MAX
        (1 << 32) - 1, 1 << 32, (1 << 32) + 1,
        (1 << 32) + 255, (1 << 32) + 256, (1 << 32) + 257,  # tie-to-even (even LSB)
        (1 << 32) + 767, (1 << 32) + 768, (1 << 32) + 769,  # tie-to-even (odd LSB)
        -((1 << 32) + 256), -((1 << 32) + 257), -((1 << 32) + 768),
        (1 << 40) + (1 << 16), (1 << 40) + (1 << 16) + 1,
        (1 << 53) - 1, 1 << 53, (1 << 53) + 1,
        (1 << 62) - 1, 1 << 62, -(1 << 62),
        (1 << 63) - 1, -(1 << 63),  # INT64_MAX and INT64_MIN
    ]
    g = torch.Generator().manual_seed(2026)
    rand_full = torch.randint(-(1 << 62), 1 << 62, (517,), dtype=torch.int64, generator=g)
    rand_u32 = torch.randint(0, 1 << 32, (513,), dtype=torch.int64, generator=g)
    x_cpu = torch.cat([torch.tensor(edge_vals, dtype=torch.int64), rand_full, rand_u32])
    x_dev = x_cpu.to(dev)

    # Bit-exact FP32 IEEE-754 RNE comparison (comparing raw uint32 bit patterns, incl. +0.0 vs -0.0)
    got_f32 = x_dev.float().cpu()
    ref_f32 = x_cpu.float()
    assert torch.equal(got_f32.view(torch.int32), ref_f32.view(torch.int32)), (
        "int64 -> float32 IEEE-754 bit mismatch"
    )

    # Also verify BF16 and FP16 paths preserve sign/magnitude above INT32_MAX
    u32_cpu = torch.tensor([0, 1 << 31, 0xD0E266A9, 0xFFFFFFFF, -(1 << 31) - 5], dtype=torch.int64)
    assert torch.equal(u32_cpu.to(dev).bfloat16().cpu(), u32_cpu.bfloat16())
    assert torch.equal(u32_cpu.to(dev).half().cpu(), u32_cpu.half())
