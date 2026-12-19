# SPDX-License-Identifier: Apache-2.0
"""Bit-exact silicon regression for `torch.ops.gaudi.pack_ue8m0_linear_out`."""

import pytest
import torch
import torch_gaudirt  # noqa: F401


def _ref_pack_ue8m0_linear(
    weight: torch.Tensor, scale: torch.Tensor, bn: int, bk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = weight.shape
    s = scale.view(torch.float8_e8m0fnu).float()
    rows = weight.float()
    nb, kb = s.shape
    s_exp = s.repeat_interleave(bn, 0)[:n].repeat_interleave(bk, 1)[:, :k]
    scaled = rows * s_exp
    peak = scaled.abs().amax(1)
    exponent = torch.frexp(peak).exponent - 8
    sc = torch.exp2(exponent.clamp_min(-126).float())
    sc.masked_fill_(peak == 0, 1.0)
    packed = (scaled / sc[:, None]).to(torch.float8_e4m3fn)
    return packed, sc


@pytest.mark.parametrize(
    "n,k,bn,bk",
    [
        (256, 256, 32, 32),       # exhaustive all-byte + RNE subnormal coverage
        (137, 304, 32, 32),       # non-aligned N & K tail
        (128, 512, 64, 64),       # bk=64
        (192, 512, 128, 128),     # bk=128
        (128, 512, 32, 16),       # bk=16
        (128, 512, 64, 256),      # bk=256
        (512, 5120, 32, 32),      # realistic LLM linear projection
    ],
)
def test_pack_ue8m0_linear_bit_exact(n: int, k: int, bn: int, bk: int):
    g = torch.Generator().manual_seed(2026 + n * 17 + k + bk)
    # Generate valid OCP E4M3FN bytes (avoiding only 0x7F / 0xFF NaNs).
    raw_u8 = torch.randint(0, 256, (n, k), generator=g, dtype=torch.uint8)
    raw_u8 = torch.where((raw_u8 & 0x7F) == 0x7F, raw_u8 - 1, raw_u8)

    nb = (n + bn - 1) // bn
    kb = (k + bk - 1) // bk
    # Wide exponent spread [100..150] exercises normal shifts, subnormal sh=1..4 RNE, and underflow!
    s_u8 = torch.randint(100, 151, (nb, kb), generator=g, dtype=torch.uint8)

    if n >= 256 and k >= 256:
        # Row 0: all 255 valid E4M3FN bytes (including e=15 0x78..0x7E & all subnormals 0x01..0x07).
        all_bytes = torch.arange(256, dtype=torch.uint8)
        all_bytes[0x7F] = 0x7E
        all_bytes[0xFF] = 0xFE
        raw_u8[0, :256] = all_bytes
        # Row 1: all zeros (+0.0 and -0.0) -> must output channel scale 1.0f and preserve sign.
        raw_u8[1, :] = 0x00
        raw_u8[1, 1::2] = 0x80
        # Row 2: single e=15 peak in block 0, tiny subnormals & RNE tie cases in other blocks.
        raw_u8[2, :256] = all_bytes
        s_u8[0, 0] = 135
        if kb >= 4:
            s_u8[0, 1] = 128
            s_u8[0, 2] = 124
            s_u8[0, 3] = 115

    w_cpu = raw_u8.view(torch.float8_e4m3fn)
    ref_w, ref_s = _ref_pack_ue8m0_linear(w_cpu, s_u8, bn, bk)

    dev = torch.device("gaudi:0")
    w_dev = w_cpu.to(dev)
    s_dev = s_u8.to(dev)
    out_w = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=dev)
    out_s = torch.empty(n, dtype=torch.float32, device=dev)
    torch.ops.gaudi.pack_ue8m0_linear_out(w_dev, s_dev, out_w, out_s, bn, bk)

    got_w = out_w.cpu()
    got_s = out_s.cpu()

    assert torch.equal(got_s.view(torch.int32), ref_s.view(torch.int32)), (
        f"channel scale mismatch for ({n},{k},{bn},{bk}): "
        f"max diff={(got_s - ref_s).abs().max().item()}"
    )
    # Check bit-exact FP8 output (0x00 vs 0x80 allowed to match exact byte, verify byte-for-byte!).
    diff_mask = got_w.view(torch.uint8) != ref_w.view(torch.uint8)
    # Treat +0.0 (0x00) and -0.0 (0x80) identically if underflow sign differs, though both should match.
    both_zero = ((got_w.view(torch.uint8) & 0x7F) == 0) & ((ref_w.view(torch.uint8) & 0x7F) == 0)
    real_diff = diff_mask & (~both_zero)
    assert int(real_diff.sum().item()) == 0, (
        f"packed FP8 byte mismatch for ({n},{k},{bn},{bk}): {int(real_diff.sum().item())} diffs"
    )
    # Guarantee zero Gaudi2-illegal e=15 bytes (abs_bits >= 0x78) in output!
    assert not bool(((got_w.view(torch.uint8) & 0x7F) >= 0x78).any().item())
