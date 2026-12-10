# torch-gaudirt

Thin PyTorch `PrivateUse1` (`"gaudi"`) frontend over bare-metal **GaudiRT v2.0** (`libgaudirt_c.so`, `libgaudirt_ops.so`, `libgaudirt.so`).

- **Zero Synapse / HCL / SCAL / hl-thunk direct linkage** (enforced by CTest ELF boundary guard).
- **Zero dependency on FlashInferGaudi**: `torch-gaudirt` and `FlashInferGaudi` are sibling peer frontends sharing the exact same GaudiRT L3a `grt_context_t*`, Compute Stream, 48 MiB SRAM Arena, async-deferred HBM allocator, and `GaudiGraph` capture state.
- **Zero-copy peer interop**: pass `torch.gaudi.grt_context_handle(dev)` to `flashinfer_gaudi.GaudiContext.from_grt_handle(...)` so PyTorch `nn.Module` / `torch.ops.gaudi.*` and FlashInferGaudi PagedAttention capture into **one single `torch.gaudi.graph`**.

## Quick Build & Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGAUDIRT_SOURCE_DIR=../GaudiRT \
  -DGAUDIRT_BUILD_DIR=../GaudiRT/build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Verified Gaudi2 Mod 2 Results

| Workload | Accuracy vs Independent FP64 | Eager vs `torch.gaudi.graph` | Steady-State T=1 Decode |
|---|---|---|---|
| Real Hybrid Layer 0 (GDN + 512-Expert BF16 MoE + SharedExpert) | `l2_rel = 4.08e-3` (prefill), `3.67e-3` (decode) | `0` bit diffs (`20 -> 1` / `17 -> 1` submits) | `200.9 us` (`229.5 us` sync) |
| Real Hybrid Layer 3 (FullAttn D=256 + HND Paged KV + 512-Expert MoE) | `l2_rel = 3.95e-3` (prefill), `3.70e-3` (decode) | `0` bit diffs (PyTorch + FlashInferGaudi in 1 graph) | `207.4 us` (`236.9 us` sync) |

## License

Apache-2.0
