// SPDX-License-Identifier: Apache-2.0
// Per-device shared GaudiRT L3a (`grt_context_t*`) registry, PrivateUse1 DeviceGuard,
// async-deferred HBM c10::Allocator, and active-capture PatchParam tensor address resolver.
#pragma once

#include <ATen/ATen.h>
#include <c10/core/Allocator.h>
#include <c10/core/Device.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/ScalarType.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/ArrayRef.h>

#include "gaudirt/c_api.h"
#include "gaudirt/c_ops.h"

#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

namespace torch_gaudirt {

constexpr c10::DeviceType kGaudiDeviceType = c10::DeviceType::PrivateUse1;
constexpr int kMaxGaudiDevices = 8;

// Checked grt_* C API call -> throws c10::Error / std::runtime_error on failure.
void check_grt(int32_t rc, const char* what);

// Thread-local current Gaudi device index (inherits process default until explicitly set).
int current_device() noexcept;
void set_current_device(int device_idx);
void set_default_device(int device_idx);

// Returns the shared native `grt_context_t*` for `device_idx` (lazily opening via grt_context_create).
grt_context_t* get_context(int device_idx);

// Reentrant RAII handle returning a `grt_context_t*` while holding its native ContextLock
// across C11 ABI submissions and `PreparedOpScope`.
class ScopedContext {
 public:
  explicit ScopedContext(int device_idx)
      : ctx_(get_context(device_idx)) {
    grt_context_lock(ctx_);
  }
  ~ScopedContext() noexcept {
    if (ctx_) grt_context_unlock(ctx_);
  }
  ScopedContext(const ScopedContext&) = delete;
  ScopedContext& operator=(const ScopedContext&) = delete;
  operator grt_context_t*() const noexcept { return ctx_; }
  grt_context_t* get() const noexcept { return ctx_; }

 private:
  grt_context_t* ctx_;
};
// Returns existing context without opening (nullptr if device_idx has not been initialized).
grt_context_t* find_context(int device_idx);

// Shared-reader lease preventing `shutdown_all_contexts()` from closing `ctx_` while a
// concurrent callback or profiler call holds it (eliminates find_context -> shutdown UAF).
class ContextLease {
 public:
  ContextLease() noexcept = default;
  ContextLease(std::shared_lock<std::shared_mutex> lk, grt_context_t* ctx) noexcept
      : lock_(std::move(lk)), ctx_(ctx) {}
  grt_context_t* get() const noexcept { return ctx_; }
  explicit operator bool() const noexcept { return ctx_ != nullptr; }

 private:
  std::shared_lock<std::shared_mutex> lock_;
  grt_context_t* ctx_ = nullptr;
};
ContextLease acquire_context_lease(int device_idx);
ContextLease acquire_or_create_context_lease(int device_idx);
// Attaches an existing `grt_context_t*` owned by a sibling peer frontend (retaining a ref).
void borrow_context(int device_idx, grt_context_t* external_ctx);
// Releases all held `grt_context_t*` handles cleanly (called on module exit).
void shutdown_all_contexts();

// Explicit teardown hooks for device-scoped parameterized Eager GraphExec plan caches
// (cleared on empty_cache() and before grt_context_destroy() during shutdown).
void clear_eager_op_plans(int device_idx);
void clear_all_eager_op_plans();

// Synchronizes `device_idx` if initialized (and checks sticky device OOB error flag).
void synchronize_device(int device_idx);
// Explicitly synchronizes & checks/clears the sticky device OOB error flag on `device_idx`,
// throwing c10::IndexError if any checked indexing op observed an out-of-bounds index.
void check_device_errors(int device_idx);

// Thread-local host-device synchronization guard (`torch.gaudi.forbid_sync()`).
void push_forbid_sync() noexcept;
void pop_forbid_sync() noexcept;
bool is_sync_forbidden() noexcept;
void check_sync_allowed(const char* op_name);

// Device HBM & Caching Allocator telemetry / control.
bool is_device_initialized(int device_idx);
void empty_cache(int device_idx);
std::pair<uint64_t, uint64_t> mem_get_info(int device_idx);
uint64_t memory_allocated(int device_idx);
uint64_t max_memory_allocated(int device_idx);
uint64_t memory_reserved(int device_idx);
uint64_t max_memory_reserved(int device_idx);
void reset_peak_memory_stats(int device_idx);

// Pins a cached HBM block to the active capture (no-op if not capturing or not a cached block).
void pin_addr_for_capture(int device_idx, uint64_t addr);
// Marks a cached block non-cacheable (bypass pool on free) when explicitly RDMA-registered.
void mark_block_bypass_cache(int device_idx, uint64_t addr);
// Marks a cached block as touched by a secondary stream (e.g. Comm::stream()) so
// freeing it defers reuse until hardware completion rather than Compute-stream FIFO reuse.
void mark_block_deferred_free(int device_idx, uint64_t addr);
// Acquires an optional external pin token `(opaque, release_fn)` for binding a tensor to a
// GraphExec PatchSlot via `grt_graph_set_addr_checked` so cached blocks cannot be recycled
// while bound to the slot or referenced by in-flight graph replays.
void acquire_patch_pin(int device_idx,
                       uint64_t addr,
                       void** out_opaque,
                       grt_release_fn_t* out_release_fn);

// Capture-time tensor PatchParam registration: maps `[base_addr, base_addr + nbytes)` to a
// `grt_addr_t` PatchSlot so ordinary PyTorch tensors/slices transparently emit hot-patchable ops.
grt_addr_t register_capture_param(int device_idx, const at::Tensor& proto);
void clear_capture_params(int device_idx);

// Private capture-scoped HBM pool (mirrors PyTorch `graph_pool_handle`): temporaries freed
// during capture return to the graph pool for intra-graph reuse and cross-graph reuse across
// non-overlapping graphs sharing the same pool handle, while remaining isolated from eager.
uint64_t create_graph_pool_handle();
void begin_capture_mem_pool(int device_idx, uint64_t pool_id);
void flush_capture_ephemerals(int device_idx);
void end_capture_mem_pool(int device_idx);

// Resolves a Gaudi tensor's current `data_ptr()` to either a registered PatchSlot+offset
// (during active capture) or a fixed `grt_addr_t`.
grt_addr_t resolve_tensor_addr(int device_idx, const at::Tensor& t);

constexpr grt_addr_t kNullGrtAddr{0ull, 0ull, 0u, 0ll};

inline grt_addr_t grt_addr_offset(grt_addr_t a, int64_t delta_bytes) noexcept {
  a.addr = static_cast<uint64_t>(static_cast<int64_t>(a.addr) + delta_bytes);
  if (a.patch_id != 0u) {
    a.patch_offset += delta_bytes;
  }
  return a;
}

// Validates tensor is on PrivateUse1 and returns its device index (requiring match if expected >= 0).
int require_gaudi_device(const at::Tensor& t, const char* name, int expected_dev = -1);

// Maps PyTorch ScalarType <-> GaudiRT C11 ABI grt_dtype_t.
uint32_t to_grt_dtype(at::ScalarType st, const char* op_name);

// Tracks read/write tensor spans on `ctx` (captures PatchSlot min-bytes / records eager Event).
struct TensorSpan {
  grt_addr_t addr{};
  size_t bytes = 0;
};

using TensorSpanList = c10::ArrayRef<TensorSpan>;

// Unified RAII Prepare -> Submit -> Commit/Abort scope over GaudiRT v20007
// `grt_context_{prepare,commit,abort}_op`. Acquires `grt_context_lock(ctx)` (reentrant),
// pins capture-mode fixed blocks, and pre-allocates in-flight buffer retention BEFORE any
// hardware command is emitted (stack-buffered for <= 16 spans per side).
// In Eager mode, `commit()` and `abort()` are strictly zero-alloc and non-throwing.
// Any scope exit without `commit()` calls `grt_context_abort_op(ctx)` before unlocking.
class PreparedOpScope {
 public:
  PreparedOpScope(grt_context_t* ctx,
                  TensorSpanList reads,
                  TensorSpanList writes,
                  size_t op_sram_bytes = 0u);
  ~PreparedOpScope() noexcept {
    if (ctx_ != nullptr) {
      if (active_) {
        grt_context_abort_op(ctx_);
      }
      grt_context_unlock(ctx_);
    }
  }
  PreparedOpScope(const PreparedOpScope&) = delete;
  PreparedOpScope& operator=(const PreparedOpScope&) = delete;
  PreparedOpScope(PreparedOpScope&&) = delete;
  PreparedOpScope& operator=(PreparedOpScope&&) = delete;

  // Publishes the prepared op. `extra_capture_sram_bytes` is only consumed in capture mode
  // for ops whose scratch SRAM size is returned as an output parameter of the C-API call.
  void commit(size_t extra_capture_sram_bytes = 0u);

  // Resolves a single C-API launch return code: commits on GRT_OK, or aborts before throwing.
  void finish(int32_t rc, const char* what, size_t extra_capture_sram_bytes = 0u) {
    if (rc == GRT_OK) {
      commit(extra_capture_sram_bytes);
      return;
    }
    abort();
    check_grt(rc, what);
  }

  void abort() noexcept {
    if (!active_) return;
    active_ = false;
    grt_context_abort_op(ctx_);
  }

 private:
  grt_context_t* ctx_ = nullptr;
  bool active_ = false;
  bool capturing_ = false;
};

// Shared 24-core 256B-SIMD axis reduction helper backed by `grt_op_reduce_axis`
// (used by both ATen / custom ops and ProcessGroupGaudi collectives with zero host loops).
void launch_reduce_axis_tensor(int dev,
                               const at::Tensor& src,
                               at::Tensor& out,
                               int64_t dim,
                               uint32_t op);

// Convenience: contiguous byte span for a tensor.
inline size_t tensor_nbytes(const at::Tensor& t) noexcept {
  return static_cast<size_t>(t.numel()) * static_cast<size_t>(t.element_size());
}

// Singleton PrivateUse1 allocator backed by `grt_buffer_alloc` / `grt_buffer_free`.
c10::Allocator* get_gaudi_allocator();

// Real Gaudi2 PMMU pinned host memory allocator (`grt_host_alloc_pinned` / `grt_host_free_pinned`)
// wired into PyTorch's `PrivateUse1HooksInterface::{getPinnedMemoryAllocator, isPinnedPtr}`.
c10::Allocator* get_gaudi_pinned_allocator();
bool is_gaudi_pinned_ptr(const void* data) noexcept;

// Resolves a CPU pointer [ptr, ptr + nbytes) to its Gaudi2 PMMU device VA on `device_idx`
// if it belongs to a GaudiPinnedMemoryAllocator allocation or a `host_register_memory` mapping.
bool lookup_pinned_host_dev_addr(int device_idx,
                                 const void* ptr,
                                 size_t nbytes,
                                 uint64_t* out_dev_va) noexcept;

// Maps caller-owned host memory [host_ptr, host_ptr + nbytes) into Gaudi2 PMMU VA space on
// `device_idx` (also registering in the pinned-range table so `is_pinned()` and zero-copy
// PDMA / direct TPC gathers recognize it automatically). Returns device VA.
uint64_t host_register_memory(int device_idx, uintptr_t host_ptr, size_t nbytes);
void host_unregister_memory(int device_idx, uint64_t dev_addr);
bool host_mapping_is_hugepage(int device_idx, uint64_t dev_addr);

// Zero-overhead-when-disabled RAII hardware profiler scope.
class ScopedProfScope {
 public:
  ScopedProfScope(grt_context_t* ctx,
                  const char* name,
                  uint32_t category = GRT_PROF_OTHER,
                  uint64_t flops = 0,
                  uint64_t hbm_bytes = 0,
                  uint64_t comm_bytes = 0) noexcept
      : ctx_(ctx),
        handle_((ctx != nullptr && grt_profiler_is_enabled(ctx) != 0)
                    ? grt_profiler_scope_begin(ctx, name, category, flops, hbm_bytes, comm_bytes)
                    : 0ull) {}
  ~ScopedProfScope() noexcept {
    if (handle_ != 0ull && ctx_ != nullptr) {
      grt_profiler_scope_end(ctx_, handle_);
    }
  }
  ScopedProfScope(const ScopedProfScope&) = delete;
  ScopedProfScope& operator=(const ScopedProfScope&) = delete;

 private:
  grt_context_t* ctx_ = nullptr;
  uint64_t handle_ = 0;
};

}  // namespace torch_gaudirt
