# torch-gaudirt

[![Host CI](https://github.com/tracycam/torch-gaudirt/actions/workflows/ci.yml/badge.svg)](https://github.com/tracycam/torch-gaudirt/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hardware: Intel Gaudi2](https://img.shields.io/badge/Hardware-Intel_Gaudi2_(HL--225)-0071C5.svg)](https://github.com/tracycam/GaudiRT)
[![Runtime: GaudiRT v2.0](https://img.shields.io/badge/Runtime-GaudiRT_v2.0-2ea44f.svg)](https://github.com/tracycam/GaudiRT)

**A thin PyTorch `PrivateUse1` (`"gaudi"`) backend over bare-metal [GaudiRT v2.0](https://github.com/tracycam/GaudiRT) — zero `libSynapse`, zero `libhcl`, zero `tpc-clang`, native `torch.distributed` `"gaudi"` collectives, and single-graph multi-card Fork-Join Compute ‖ Comm overlap.**

## Key Properties

- **Zero vendor graph stack**: Direct `PrivateUse1` dispatch over `libgaudirt_c.so`, `libgaudirt_ops.so`, and `libgaudirt.so` — enforced by CTest ELF boundary guard (`test_00_ldd_peer_boundary`: zero `libSynapse`, `libhcl`, `libTPCFuser`, `libComplexGuid`, `libscal`, `libhl-thunk`, or `libflashinfer_gaudi`).
- **Two-tier native ATen & custom-op coverage**:
  - *Tier 1 (MME / 5xEDMA / Curated AOT / 48 MiB SRAM)*: `mm`/`bmm`/`addmm` (zero-copy `w.t()`), `embedding` (INT32 & INT64), 2D strided 5xEDMA `_copy_from` (including zero-allocation `int64 -> int32` narrowing)/`cat`/`resize_`, `arange`, fused RMSNorm / RoPE / SwiGLU / GatedDeltaNet / CausalConv1d / 512-Expert MoE / FP8 SRAM Linear & MLP / 48 MiB SRAM Argmax / Bitmask / Philox Sampler (consuming native hardware-strided 2D/3D input views directly without `.contiguous()` copies), and **Device-Dynamic Bucketed Paged Attention** (zero host `plan()`, zero graph re-capture across decode steps).
  - *Tier 2 (Zero-`tpc-clang` `Gaudi2VliwAsm` JIT)*: Universal in-memory VLIW codegen for unary (`neg`/`abs`/`exp`/`sin`/`cos`/`reciprocal`/`rsqrt`/`sqrt`/`silu`/`sigmoid`/`tanh`/`relu`/`gelu`/`clamp` with 4-part Cody-Waite `sin`/`cos` accurate to ~1 ULP across ±262K RoPE positions), symmetric broadcast binary (`add`/`sub`/`mul`/`div` with Full2D/ColVec/RowVec + scalars), same-device dtype casts (`_to_copy`), and reductions (`_softmax`, `sum`, `mean`, `amax`) — working identically in Eager and `torch.gaudi.graph`.
- **Automatic PCIe NUMA affinity**: `torch.gaudi.set_device(idx)` binds the calling thread to the selected Gaudi2 card's local PCIe NUMA socket (intersected with initial affinity / `numactl`; opt-out via `GAUDI_DISABLE_NUMA_AFFINITY=1`), eliminating cross-socket DMA and control-plane snoop overhead automatically in `torchrun` and SGLang workers.
- **Native `torch.distributed` (`backend="gaudi"`) + strict zero-staging**: `ProcessGroupGaudi` (`c10d::Backend`) supports `all_reduce`, `all_gather_into_tensor`, `reduce_scatter_tensor`, `all_to_all_single`, `barrier`, and `dist.new_group()` over bare-metal HLS2 Scale-Up NICs. Uses PyTorch's symmetric allocator (`c10d::Backend::getMemAllocator()` / `torch.gaudi.empty_comm()`) or explicit `register_comm_buffer()` — zero hidden staging copies on the hot path.
- **Single-graph capture + Fork-Join overlap (`torch.gaudi.graph`)**: Capture standard PyTorch Eager code + `torch.distributed` / `torch.gaudi.Comm` + sibling [FlashInferGaudi](https://github.com/tracycam/FlashInferGaudi) peer contexts into one replayable `GraphExec` with hot-patchable `g.mark_param()` slots and hardware Compute ‖ Comm overlap via `record_event()` / `wait_event()`.
- **Native Host PMMU Pinned Memory & `>4 GiB` Direct-PCIe Gather**: Real `GaudiPinnedMemoryAllocator` wired into PyTorch `pin_memory=True` / `.is_pinned()` with true zero-copy stream-ordered PDMA (`24.68 GB/s` H2D / `25.89 GB/s` D2H on 32 MiB, `8.5×` vs pageable), `torch.gaudi.host_register()` / `host_unregister()` for arbitrary `mmap`/THP host regions, and `torch.ops.gaudi.quantized_embedding_gather_out` supporting `BF16` / `FP8_E4M3_UE8M0` / `MXFP4_UE8M0` across both HBM and `48+ GiB` Host PMMU tables (`5.37 µs` for 8 rows / `99.0 µs` for 4,096 rows inside hot-patched `torch.gaudi.graph`).
- **Meta / `FakeTensor` schemas**: All 34 `torch.ops.gaudi.*` custom ops register `Meta` implementations for `torch.compile` / Dynamo tracing and pure-host CI without Gaudi2 hardware.

---

## Single-Graph Fork-Join Example

```python
import torch
import torch_gaudirt  # registers PrivateUse1 -> "gaudi" and torch.gaudi

dev = 2
torch.gaudi.set_device(dev)

with torch.gaudi.Comm(rank, world_size, oob_allgather, device=dev) as comm:
    comm.register_buffer(moe_out)

    with torch.gaudi.graph(device=dev) as g:
        # 1. Routed MoE produces local partial sum on Compute Stream
        torch.ops.gaudi.moe_block_out(..., out=moe_out, ...)

        # 2. Fork: NIC executes AllReduce concurrently with Compute!
        ev_fork = torch.gaudi.record_event(dev)
        comm.wait_event(ev_fork)
        comm.all_reduce(moe_out, on_comm_stream=True)
        ev_join = comm.record_event()

        # 3. Independent SharedExpert executes on 2xMME + 24xTPC in parallel with NIC
        torch.mm(ffn_in, w_sh_gu.t(), out=sh_gu)
        torch.ops.gaudi.swiglu_out(sh_gu, sh_act)
        torch.mm(sh_act, w_sh_down.t(), out=sh_down)

        # 4. Join before consuming reduced `moe_out`
        torch.gaudi.wait_event(ev_join, dev)
        torch.ops.gaudi.gated_mul_add_out(sh_down, sh_gate, moe_out, moe_out, True, True)

    g.replay()
```

---

## Verified Intel Gaudi2 (HL-225) Silicon Results

Measured on Gaudi2 (`Mod 2..5`) in Release mode against independent FP64 CPU references (`0` bit diffs across all ranks; `0` bit diffs Eager vs `torch.gaudi.graph` on 1-card, TP=2, and TP=4 deterministic FP32-accumulated 1-RTT small-message AllReduce):

### 1. Single-Graph Fork-Join Compute ‖ Comm Overlap (`Mod 2 <-> 3`)

| Workload (Uninstrumented ABBA, 16 MiB BF16 AllReduce ‖ `4096×4096` BF16 GEMM) | Serial Graph | Fork-Join Graph | Speedup |
| :--- | ---: | ---: | ---: |
| `GEMM_0` → `16 MiB AR` ‖ `GEMM_1` | `882.6 µs` | **`551.3 µs`** | **1.60×** |
| `GEMM_0` → `16 MiB AR` ‖ `GEMM_1` → Join → `RMSNorm` | `942.7 µs` | **`632.3 µs`** | **1.49×** *(0 bit diffs)* |

### 2. Full 64-Layer 27B Hybrid Transformer End-to-End (TP=1 → TP=2 → TP=4)

Full 64-layer 27B BF16 Hybrid model (`48` GatedDeltaNet + `16` Full GQA Paged-KV Attention + `64` SwiGLU MLPs + `248,320`-vocab Embedding/LM-Head + 48 MiB SRAM Argmax), using **Device-Dynamic Bucketed Paged Attention** (zero host `plan()`, zero graph re-capture across decode steps), native `torch.distributed` (`backend="gaudi"` + `torch.gaudi.empty_comm()`), **1-RTT Direct-Inbox FP32-Accumulated Small-Message AllReduce** (`18.3 µs/AR` on 4 cards), persistent 1 MiB pre-mapped pinned DMA staging (`29 µs` 4B H2D), and power-of-2 aligned projection merging + fused residual/input-LN:

| Parallelism (`Mod 2..5`) | Decode Graphs (`0` Recompiles) | Per-Card HBM | TTFT (`5` tok) | Decode E2E | Pure Graph Amort | Effective HBM BW / Scaling |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **TP=1** (`Mod 2`) | **1 single graph** (`338` MME, `548` TPC) | `50.31 GiB` | `185.29 ms` | `26.62 ms/tok` (`37.6 tok/s`) | **`25.63 ms/tok` (`39.0 tok/s`)** | **`~2.11 TB/s`** (`86.0%` of 2.45 TB/s peak) |
| **TP=2** (`Mod 2,3`) | `18` graphs (`337` MME, `676` TPC) | `26.34 GiB` | `169.42 ms` | **`17.30 ms/tok` (`57.8 tok/s`)** | **`17.22 ms/tok` (`58.1 tok/s`)** | **`1.49×`** graph / **`1.54×`** E2E (`32/32` identical tokens) |
| **TP=4** (`Mod 2..5`) | `18` graphs (`337` MME, `676` TPC) | **`14.36 GiB`** | `161.78 ms` | **`12.28 ms/tok` (`81.4 tok/s`)** | **`11.22 ms/tok` (`89.1 tok/s`)** | **`2.28×`** graph / **`2.17×`** E2E (`32/32` identical tokens) |

### 3. Real-Checkpoint Hybrid MoE Transformer Layers (1-Card → TP=2 → TP=4)

Checkpoint: real Hybrid MoE Transformer layers (Layer 0: `GatedDeltaNet` + 512-Expert BF16 MoE + SharedExpert; Layer 3: Full GQA Attention `D=256` + HND Paged KV via peer FlashInferGaudi + 512-Expert BF16 MoE + SharedExpert).

| Layer & Parallelism | Per-Card HBM | Accuracy vs FP64 (`l2_rel`) | Prefill `T=128` (Amort) | Prefill `T=512` (Amort) | Decode `T=1` (Amort / Sync) |
| :--- | ---: | :--- | ---: | ---: | ---: |
| **Layer 0** · 1-Card (`Mod 2`) | `~4.9 GiB` | `4.08e-3` pre / `3.67e-3` dec | `4,283.2 µs` | — | `198.8 µs` / `228.3 µs` |
| **Layer 0** · **TP=2** (`Mod 2,3`, Fork-Join) | **`2,584.8 MiB`** | `3.73e-3` pre / `2.98e-3` dec | **`2,340.6 µs`** *(1.83×)* | `6,411.6 µs` | **`211.0 µs`** / `241.2 µs` |
| **Layer 0** · **TP=4** (`Mod 2..5`, Fork-Join) | **`1,341.2 MiB`** | `3.69e-3` pre / `3.07e-3` dec | **`1,365.5 µs`** *(3.14×)* | **`3,896.5 µs`** | **`201.0 µs`** / `244.1 µs` |
| **Layer 3** · 1-Card (`Mod 2`, Peer Interop) | `~4.9 GiB` | `3.95e-3` pre / `3.70e-3` dec | `3,664.0 µs` | — | `207.3 µs` / `244.7 µs` |
| **Layer 3** · **TP=2** (`Mod 2,3`, Peer Interop Fork-Join) | **`2,475.2 MiB`** | `3.77e-3` pre / `3.65e-3` dec | **`2,128.0 µs`** *(1.72×)* | — | **`221.5 µs`** / `253.6 µs` |

*(On TP=4 Layer 0 Decode, Fork-Join cuts steady-state latency from `216.1 -> 201.0 µs` and per-step sync from `334.1 -> 244.1 µs`, keeping 4-card decode essentially on par with 1-card while cutting HBM by ~4×. On TP=2 Layer 3 Decode, Fork-Join cuts `236.3 -> 221.5 µs` steady-state and `371.2 -> 253.6 µs` sync.)*

---

## Build & Test

### Device Build (Intel Gaudi2)

Requires a built [GaudiRT](https://github.com/tracycam/GaudiRT) tree and PyTorch (`>= 2.4`, CPU or any wheel):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGAUDIRT_SOURCE_DIR=../GaudiRT \
  -DGAUDIRT_BUILD_DIR=../GaudiRT/build \
  -DPython3_EXECUTABLE="$(which python3)"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Pure-Host Build & CI (Zero Gaudi2 Hardware Required)

Compiles `Meta`/`FakeTensor` custom ops and the exact `GaudiRT` C++ MoE planner for CPU-only CI:

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DTORCH_GAUDIRT_BUILD_DEVICE=OFF \
  -DGAUDIRT_SOURCE_DIR=../GaudiRT \
  -DPython3_EXECUTABLE="$(which python3)"
cmake --build build-host -j
TORCH_GAUDIRT_BUILD_DIR="$PWD/build-host" PYTHONPATH="$PWD" pytest -v tests/test_host_unit.py
```

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and trademark notices.
