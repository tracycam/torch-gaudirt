// SPDX-License-Identifier: Apache-2.0
// Per-device shared GaudiRT L3a (`grt_context_t*`) registry, PrivateUse1 DeviceGuardImpl,
// and stream-ordered capture-safe HBM Caching Allocator.
#include "gaudi_runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace torch_gaudirt {

namespace {

// Size-bucket alignment for HBM caching allocator: balances >99% reuse rate across
// dynamic inference shapes with minimal internal fragmentation.
size_t round_cache_size(size_t n) noexcept {
  if (n == 0u) return 0u;
  auto align_up = [](size_t v, size_t a) noexcept -> size_t {
    return (v + a - 1u) & ~(a - 1u);
  };
  if (n <= 4096u) return align_up(n, 256u);
  if (n <= 262144u) return align_up(n, 4096u);
  if (n <= 16u * 1024u * 1024u) return align_up(n, 262144u);
  return align_up(n, 2u * 1024u * 1024u);
}

struct DeviceCachePool;

struct CachedBlock {
  std::weak_ptr<DeviceCachePool> pool;
  grt_buffer_t* buf = nullptr;
  uint64_t addr = 0;
  size_t size = 0;
  // All fields below are guarded by `DeviceCachePool::mu`.
  uint32_t pin_count = 0;
  uint64_t graph_pool_id = 0;
  uint64_t last_free_seq = 0;
  bool freed_by_torch = false;
  bool bypass_cache = false;
  bool require_hw_drain_on_free = false;
};

struct GraphMemPool {
  uint64_t id = 0;
  std::weak_ptr<DeviceCachePool> device_pool;
  std::multimap<size_t, std::shared_ptr<CachedBlock>> ready_pool;
  std::unordered_set<std::shared_ptr<CachedBlock>> owned_blocks;
  size_t ready_bytes = 0;
  uint64_t active_graphs = 0;
};

struct PendingBlock {
  std::shared_ptr<CachedBlock> block;
  uint64_t free_seq = 0;
};

// Invariant: NEVER invoke any `grt_*` function that can trigger completion reaping /
// ExternalPin destruction (`grt_context_poll_completed_seq`, `grt_context_sync`,
// `grt_buffer_alloc`, `grt_buffer_free`, `grt_context_pin_external`) while holding `mu`.
struct DeviceCachePool {
  int device_idx = 0;
  std::mutex mu;
  bool alive = true;
  grt_context_t* ctx = nullptr;

  // All blocks currently backing a live Tensor OR pinned by a live GraphExec/in-flight launch.
  std::map<uint64_t, std::shared_ptr<CachedBlock>> live_by_addr;
  // Re-usable blocks whose prior GPU uses have already completed on hardware.
  std::multimap<size_t, std::shared_ptr<CachedBlock>> ready_pool;
  // Freed blocks waiting for hardware `completed_seq >= free_seq` before moving to `ready_pool`
  // (used for blocks touched by secondary streams or released from captured graphs).
  std::deque<PendingBlock> deferred_queue;
  std::atomic<bool> has_deferred{false};
  // Private capture-scoped graph pools keyed by pool handle (`graph_pool_handle`).
  std::unordered_map<uint64_t, std::shared_ptr<GraphMemPool>> graph_pools;
  std::shared_ptr<GraphMemPool> active_capture_pool;
  // Deduplicates `grt_context_pin_external` per capture session.
  std::unordered_set<uint64_t> pinned_this_capture;

  size_t ready_bytes = 0;
  size_t deferred_bytes = 0;
  uint64_t peak_allocated_bytes = 0;
  uint64_t peak_reserved_bytes = 0;

  explicit DeviceCachePool(int dev) : device_idx(dev) {}

  std::shared_ptr<CachedBlock> find_containing_locked(uint64_t addr) const {
    if (addr == 0ull || live_by_addr.empty()) return nullptr;
    auto it = live_by_addr.upper_bound(addr);
    if (it == live_by_addr.begin()) return nullptr;
    --it;
    const auto& blk = it->second;
    if (blk && addr >= blk->addr && addr < blk->addr + blk->size) {
      return blk;
    }
    return nullptr;
  }

  void promote_completed_locked(uint64_t done_seq) {
    while (!deferred_queue.empty() && deferred_queue.front().free_seq <= done_seq) {
      auto blk = std::move(deferred_queue.front().block);
      deferred_queue.pop_front();
      if (!blk) continue;
      deferred_bytes = (deferred_bytes >= blk->size) ? (deferred_bytes - blk->size) : 0u;
      blk->require_hw_drain_on_free = false;
      blk->last_free_seq = done_seq;
      ready_bytes += blk->size;
      ready_pool.emplace(blk->size, std::move(blk));
    }
    has_deferred.store(!deferred_queue.empty(), std::memory_order_relaxed);
  }

  void update_peaks_locked(uint64_t hbm_total_ctx) {
    const uint64_t cached = static_cast<uint64_t>(ready_bytes + deferred_bytes);
    const uint64_t alloc = (hbm_total_ctx >= cached) ? (hbm_total_ctx - cached) : 0ull;
    if (alloc > peak_allocated_bytes) peak_allocated_bytes = alloc;
    if (hbm_total_ctx > peak_reserved_bytes) peak_reserved_bytes = hbm_total_ctx;
  }
};

struct CaptureParamRange {
  uint64_t base_addr = 0;
  size_t size = 0;
  grt_addr_t param{};
};

struct DeviceSlot {
  grt_context_t* ctx = nullptr;
  std::shared_ptr<DeviceCachePool> pool;
  std::vector<CaptureParamRange> capture_params;
};

std::mutex g_ctx_mu;
std::unordered_map<int, DeviceSlot> g_devices;
std::atomic<uint64_t> g_next_graph_pool_id{1ull};
std::atomic<int> g_default_device{[]() {
  if (const char* env = std::getenv("TORCH_GAUDIRT_DEFAULT_DEVICE")) {
    const int v = std::atoi(env);
    if (v >= 0 && v < kMaxGaudiDevices) return v;
  }
  return 0;
}()};
thread_local int g_current_device = -1;
thread_local int g_forbid_sync_depth = 0;

const char* env_or_empty(const char* name) noexcept {
  const char* v = std::getenv(name);
  return v ? v : "";
}

std::shared_ptr<DeviceCachePool> find_device_pool(int device_idx) {
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto it = g_devices.find(device_idx);
  return (it != g_devices.end()) ? it->second.pool : nullptr;
}

std::shared_ptr<DeviceCachePool> find_device_pool_by_ctx(grt_context_t* ctx) {
  if (!ctx) return nullptr;
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  for (const auto& kv : g_devices) {
    if (kv.second.ctx == ctx) return kv.second.pool;
  }
  return nullptr;
}

std::shared_ptr<DeviceCachePool> get_device_pool(int device_idx, grt_context_t* ctx) {
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto& slot = g_devices[device_idx];
  if (!slot.pool) {
    slot.pool = std::make_shared<DeviceCachePool>(device_idx);
  }
  {
    std::lock_guard<std::mutex> plk(slot.pool->mu);
    slot.pool->ctx = ctx;
    slot.pool->alive = true;
  }
  return slot.pool;
}

// Release callback invoked by GaudiRT's `~ExternalPin()` once a captured graph (or aborted
// capture) sharing a `GraphMemPool` is destroyed AND all in-flight replays have completed.
void release_graph_pool_pin(void* opaque) {
  auto* sp = static_cast<std::shared_ptr<GraphMemPool>*>(opaque);
  if (!sp) return;
  std::shared_ptr<GraphMemPool> gp = std::move(*sp);
  delete sp;
  if (!gp) return;

  std::vector<grt_buffer_t*> to_free;
  auto pool = gp->device_pool.lock();
  if (!pool) {
    for (const auto& blk : gp->owned_blocks) {
      if (blk && blk->freed_by_torch && blk->pin_count == 0u && blk->buf != nullptr) {
        to_free.push_back(blk->buf);
        blk->buf = nullptr;
      }
    }
    gp->owned_blocks.clear();
    gp->ready_pool.clear();
    for (grt_buffer_t* b : to_free) {
      if (b != nullptr) grt_buffer_free(b);
    }
    return;
  }

  {
    std::lock_guard<std::mutex> lk(pool->mu);
    if (gp->active_graphs > 0ull) --gp->active_graphs;
    if (gp->active_graphs == 0ull) {
      if (pool->active_capture_pool && pool->active_capture_pool.get() == gp.get()) {
        pool->active_capture_pool.reset();
      }
      auto it = pool->graph_pools.find(gp->id);
      if (it != pool->graph_pools.end() && it->second.get() == gp.get()) {
        pool->graph_pools.erase(it);
      }
      const uint64_t seq =
          (pool->alive && pool->ctx != nullptr) ? grt_context_last_submit_seq(pool->ctx) : 0ull;
      gp->ready_pool.clear();
      gp->ready_bytes = 0u;
      for (const auto& blk : gp->owned_blocks) {
        if (!blk) continue;
        blk->graph_pool_id = 0ull;
        if (blk->freed_by_torch && blk->pin_count == 0u) {
          pool->live_by_addr.erase(blk->addr);
          if (!pool->alive || pool->ctx == nullptr || blk->bypass_cache) {
            if (blk->buf != nullptr) {
              to_free.push_back(blk->buf);
              blk->buf = nullptr;
            }
          } else {
            blk->last_free_seq = seq;
            pool->deferred_bytes += blk->size;
            pool->deferred_queue.push_back(PendingBlock{blk, seq});
            pool->has_deferred.store(true, std::memory_order_relaxed);
          }
        }
      }
      gp->owned_blocks.clear();
    }
  }
  for (grt_buffer_t* b : to_free) {
    if (b != nullptr) grt_buffer_free(b);
  }
}

// Release callback invoked by GaudiRT's `~ExternalPin()` once a captured graph is destroyed
// (or aborted) AND all in-flight replays of that graph have completed on hardware.
void release_pinned_block(void* opaque) {
  auto* sp = static_cast<std::shared_ptr<CachedBlock>*>(opaque);
  if (!sp) return;
  std::shared_ptr<CachedBlock> blk = std::move(*sp);
  delete sp;
  if (!blk) return;

  auto pool = blk->pool.lock();
  if (!pool) {
    if (blk->freed_by_torch && blk->buf != nullptr) {
      grt_buffer_free(blk->buf);
      blk->buf = nullptr;
    }
    return;
  }

  grt_buffer_t* to_free = nullptr;
  {
    std::lock_guard<std::mutex> lk(pool->mu);
    if (blk->pin_count > 0u) --blk->pin_count;
    if (blk->pin_count == 0u && blk->freed_by_torch) {
      if (blk->graph_pool_id != 0ull && pool->alive && !blk->bypass_cache) {
        auto gpit = pool->graph_pools.find(blk->graph_pool_id);
        if (gpit != pool->graph_pools.end() && gpit->second->active_graphs > 0ull) {
          if (!blk->require_hw_drain_on_free) {
            pool->live_by_addr.erase(blk->addr);
            gpit->second->ready_bytes += blk->size;
            gpit->second->ready_pool.emplace(blk->size, std::move(blk));
          }
          return;
        }
        blk->graph_pool_id = 0ull;
      }
      pool->live_by_addr.erase(blk->addr);
      if (!pool->alive || pool->ctx == nullptr || blk->bypass_cache) {
        to_free = blk->buf;
        blk->buf = nullptr;
      } else {
        const uint64_t seq = grt_context_last_submit_seq(pool->ctx);
        blk->last_free_seq = seq;
        pool->deferred_bytes += blk->size;
        pool->deferred_queue.push_back(PendingBlock{std::move(blk), seq});
        pool->has_deferred.store(true, std::memory_order_relaxed);
      }
    }
  }
  if (to_free != nullptr) {
    grt_buffer_free(to_free);
  }
}

void cached_block_deleter(void* opaque) {
  auto* sp = static_cast<std::shared_ptr<CachedBlock>*>(opaque);
  if (!sp) return;
  std::shared_ptr<CachedBlock> blk = std::move(*sp);
  delete sp;
  if (!blk) return;

  auto pool = blk->pool.lock();
  if (!pool) {
    if (blk->buf != nullptr) {
      grt_buffer_free(blk->buf);
      blk->buf = nullptr;
    }
    return;
  }

  grt_buffer_t* to_free = nullptr;
  grt_context_t* pin_ctx = nullptr;
  uint64_t pin_cap_id = 0ull;
  std::shared_ptr<CachedBlock> pin_blk;

  {
    std::lock_guard<std::mutex> lk(pool->mu);
    if (!pool->alive || pool->ctx == nullptr || blk->bypass_cache) {
      pool->live_by_addr.erase(blk->addr);
      to_free = blk->buf;
      blk->buf = nullptr;
    } else {
      blk->freed_by_torch = true;
      if (blk->pin_count > 0u) {
        // Pinned by >= 1 live captured GraphExec or in-flight graph replay;
        // release_pinned_block() will reclaim it when pin_count reaches 0.
        return;
      }
      if (blk->graph_pool_id != 0ull) {
        auto gpit = pool->graph_pools.find(blk->graph_pool_id);
        if (gpit != pool->graph_pools.end() && gpit->second->active_graphs > 0ull) {
          // Return to this graph pool's private free list for intra-graph and shared-pool
          // cross-graph scratch reuse, completely isolated from eager allocations.
          if (!blk->require_hw_drain_on_free) {
            pool->live_by_addr.erase(blk->addr);
            gpit->second->ready_bytes += blk->size;
            gpit->second->ready_pool.emplace(blk->size, std::move(blk));
          }
          return;
        }
        blk->graph_pool_id = 0ull;
      }
      // Const getters on grt_context_t never reap or invoke callbacks.
      const uint64_t cap_id = grt_context_capture_id(pool->ctx);
      if (cap_id != 0ull) {
        // Pre-capture eager block freed mid-capture: pin to this capture so neither this
        // capture nor subsequent eager allocations / empty_cache() can reuse or unmap it.
        blk->pin_count += 1u;
        pool->pinned_this_capture.insert(blk->addr);
        pin_ctx = pool->ctx;
        pin_cap_id = cap_id;
        pin_blk = blk;
      } else {
        pool->live_by_addr.erase(blk->addr);
        const uint64_t seq = grt_context_last_submit_seq(pool->ctx);
        blk->last_free_seq = seq;
        if (blk->require_hw_drain_on_free) {
          try {
            pool->deferred_queue.push_back(PendingBlock{blk, seq});
            pool->deferred_bytes += blk->size;
            pool->has_deferred.store(true, std::memory_order_relaxed);
          } catch (const std::bad_alloc&) {
            to_free = blk->buf;
            blk->buf = nullptr;
          }
        } else {
          // Stream-ordered FIFO reuse on the Compute Stream (matching PyTorch
          // CUDACachingAllocator): subsequent Compute ops are strictly ordered
          // after prior Compute/DMA uses without waiting for hardware drain.
          // Unmapping via `grt_buffer_free` still enforces `last_free_seq <= done_seq`.
          try {
            pool->ready_pool.emplace(blk->size, blk);
            pool->ready_bytes += blk->size;
          } catch (const std::bad_alloc&) {
            to_free = blk->buf;
            blk->buf = nullptr;
          }
        }
      }
    }
  }

  if (to_free != nullptr) {
    grt_buffer_free(to_free);
    return;
  }

  if (pin_ctx != nullptr && pin_blk) {
    auto* heap_sp = new (std::nothrow) std::shared_ptr<CachedBlock>(pin_blk);
    const int32_t rc = heap_sp
        ? grt_context_pin_external(pin_ctx, pin_cap_id, heap_sp, &release_pinned_block)
        : GRT_ERR_RUNTIME;
    if (rc != GRT_OK) {
      delete heap_sp;
      grt_buffer_t* fallback_free = nullptr;
      {
        std::lock_guard<std::mutex> lk(pool->mu);
        if (pin_blk->pin_count > 0u) --pin_blk->pin_count;
        pool->pinned_this_capture.erase(pin_blk->addr);
        if (pin_blk->pin_count == 0u) {
          pool->live_by_addr.erase(pin_blk->addr);
          fallback_free = pin_blk->buf;
          pin_blk->buf = nullptr;
        }
      }
      if (fallback_free != nullptr) {
        grt_buffer_free(fallback_free);
      }
    }
  }
}

void drain_buffers_unlocked(std::vector<grt_buffer_t*>& bufs) {
  for (grt_buffer_t* b : bufs) {
    if (b != nullptr) grt_buffer_free(b);
  }
  bufs.clear();
}

class GaudiCachingAllocator final : public c10::Allocator {
 public:
  c10::DataPtr allocate(size_t n) override {
    const int dev = current_device();
    const c10::Device device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(dev));
    if (n == 0u) {
      return c10::DataPtr(nullptr, nullptr, nullptr, device);
    }

    grt_context_t* ctx = get_context(dev);
    auto pool = get_device_pool(dev, ctx);
    const size_t bucket = round_cache_size(n);

    // 1. Poll hardware completions outside `pool->mu` only when deferred secondary-stream
    //    blocks exist (zero SCAL poll overhead on the common Compute-stream hit fast path).
    uint64_t done_seq = 0ull;
    const bool polled = pool->has_deferred.load(std::memory_order_relaxed);
    if (polled) {
      done_seq = grt_context_poll_completed_seq(ctx);
    }

    std::shared_ptr<CachedBlock> hit;
    std::shared_ptr<GraphMemPool> active_gp;
    {
      std::lock_guard<std::mutex> lk(pool->mu);
      if (polled) {
        pool->promote_completed_locked(done_seq);
      }
      active_gp = pool->active_capture_pool;
      const size_t max_accept = std::max(bucket * 2u, bucket + 65536u);
      if (active_gp) {
        auto it = active_gp->ready_pool.lower_bound(bucket);
        if (it != active_gp->ready_pool.end() && it->first <= max_accept) {
          hit = std::move(it->second);
          active_gp->ready_pool.erase(it);
          active_gp->ready_bytes = (active_gp->ready_bytes >= hit->size)
                                       ? (active_gp->ready_bytes - hit->size)
                                       : 0u;
          hit->freed_by_torch = false;
          pool->live_by_addr[hit->addr] = hit;
          pool->update_peaks_locked(grt_context_hbm_allocated_bytes(ctx));
        }
      } else {
        auto it = pool->ready_pool.lower_bound(bucket);
        if (it != pool->ready_pool.end() && it->first <= max_accept) {
          hit = std::move(it->second);
          pool->ready_pool.erase(it);
          pool->ready_bytes = (pool->ready_bytes >= hit->size) ? (pool->ready_bytes - hit->size) : 0u;
          hit->freed_by_torch = false;
          pool->live_by_addr[hit->addr] = hit;
          pool->update_peaks_locked(grt_context_hbm_allocated_bytes(ctx));
        }
      }
    }

    if (hit) {
      void* ptr = reinterpret_cast<void*>(hit->addr);
      auto* dctx = new (std::nothrow) std::shared_ptr<CachedBlock>(hit);
      if (!dctx) {
        grt_buffer_t* drop_buf = nullptr;
        {
          std::lock_guard<std::mutex> lk(pool->mu);
          pool->live_by_addr.erase(hit->addr);
          if (hit->graph_pool_id != 0ull) {
            auto gpit = pool->graph_pools.find(hit->graph_pool_id);
            if (gpit != pool->graph_pools.end()) gpit->second->owned_blocks.erase(hit);
          }
          drop_buf = hit->buf;
          hit->buf = nullptr;
        }
        if (drop_buf) grt_buffer_free(drop_buf);
        throw std::bad_alloc();
      }
      return c10::DataPtr(ptr, dctx, &cached_block_deleter, device);
    }

    // 2. Cache miss -> allocate fresh HBM block (with 2-stage OOM cache-drain retry).
    grt_buffer_t* raw_buf = nullptr;
    int32_t rc = grt_buffer_alloc(ctx, bucket, &raw_buf);
    if (rc != GRT_OK) {
      // Stage 1: release only hardware-completed ready blocks back to driver (no host sync).
      const uint64_t stage1_done = grt_context_poll_completed_seq(ctx);
      std::vector<grt_buffer_t*> to_free;
      {
        std::lock_guard<std::mutex> lk(pool->mu);
        pool->promote_completed_locked(stage1_done);
        for (auto it = pool->ready_pool.begin(); it != pool->ready_pool.end();) {
          auto& blk = it->second;
          if (blk && blk->buf && blk->last_free_seq <= stage1_done) {
            pool->ready_bytes = (pool->ready_bytes >= blk->size) ? (pool->ready_bytes - blk->size) : 0u;
            to_free.push_back(blk->buf);
            blk->buf = nullptr;
            it = pool->ready_pool.erase(it);
          } else {
            ++it;
          }
        }
      }
      drain_buffers_unlocked(to_free);
      rc = grt_buffer_alloc(ctx, bucket, &raw_buf);
    }
    if (rc != GRT_OK && grt_context_is_capturing(ctx) == 0) {
      // Stage 2: synchronize Compute Stream to drain all in-flight cached & deferred blocks.
      (void)grt_context_sync(ctx);
      std::vector<grt_buffer_t*> to_free;
      {
        std::lock_guard<std::mutex> lk(pool->mu);
        to_free.reserve(pool->ready_pool.size() + pool->deferred_queue.size());
        for (auto& kv : pool->ready_pool) {
          if (kv.second && kv.second->buf) {
            to_free.push_back(kv.second->buf);
            kv.second->buf = nullptr;
          }
        }
        pool->ready_pool.clear();
        pool->ready_bytes = 0u;
        for (auto& pb : pool->deferred_queue) {
          if (pb.block && pb.block->buf) {
            to_free.push_back(pb.block->buf);
            pb.block->buf = nullptr;
          }
        }
        pool->deferred_queue.clear();
        pool->deferred_bytes = 0u;
        pool->has_deferred.store(false, std::memory_order_relaxed);
      }
      drain_buffers_unlocked(to_free);
      rc = grt_buffer_alloc(ctx, bucket, &raw_buf);
    }
    check_grt(rc, "grt_buffer_alloc");

    std::shared_ptr<CachedBlock> blk;
    bool inserted = false;
    try {
      blk = std::make_shared<CachedBlock>();
      blk->pool = pool;
      blk->buf = raw_buf;
      blk->addr = grt_buffer_addr(raw_buf);
      blk->size = grt_buffer_size(raw_buf);

      {
        std::lock_guard<std::mutex> lk(pool->mu);
        if (active_gp && active_gp->active_graphs > 0ull) {
          blk->graph_pool_id = active_gp->id;
          active_gp->owned_blocks.insert(blk);
        }
        pool->live_by_addr[blk->addr] = blk;
        inserted = true;
        pool->update_peaks_locked(grt_context_hbm_allocated_bytes(ctx));
      }

      void* ptr = reinterpret_cast<void*>(blk->addr);
      auto* dctx = new std::shared_ptr<CachedBlock>(blk);
      return c10::DataPtr(ptr, dctx, &cached_block_deleter, device);
    } catch (...) {
      if (blk) {
        std::lock_guard<std::mutex> lk(pool->mu);
        if (inserted) pool->live_by_addr.erase(blk->addr);
        if (active_gp && blk->graph_pool_id == active_gp->id) {
          active_gp->owned_blocks.erase(blk);
        }
        blk->buf = nullptr;
      }
      grt_buffer_free(raw_buf);
      throw;
    }
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return &cached_block_deleter;
  }

  void copy_data(void* dest, const void* src, std::size_t count) const override {
    if (count == 0u || dest == src) return;
    grt_context_t* ctx = get_context(current_device());
    check_grt(
        grt_copy_d2d(ctx, reinterpret_cast<uint64_t>(dest),
                     reinterpret_cast<uint64_t>(src), count),
        "GaudiCachingAllocator::copy_data");
  }
};

GaudiCachingAllocator g_gaudi_allocator;

// -----------------------------------------------------------------------------
// Native Host PMMU Pinned Allocator & External Host Memory Registration Table
// -----------------------------------------------------------------------------
struct PinnedHostRange {
  uintptr_t host_base = 0;
  size_t nbytes = 0;
  uint64_t dev_addr = 0;
  int device_idx = 0;
  grt_host_mapping_t* mapping = nullptr;
  bool owned = false;  // true: GaudiPinnedMemoryAllocator, false: host_register_memory
};

struct PinnedAllocDeleterCtx {
  int device_idx = 0;
  uintptr_t host_base = 0;
  grt_host_mapping_t* mapping = nullptr;
};

std::mutex g_pinned_mu;
std::array<std::map<uintptr_t, PinnedHostRange>, kMaxGaudiDevices> g_pinned_by_dev;
std::array<std::unordered_map<uint64_t, uintptr_t>, kMaxGaudiDevices> g_host_reg_by_dev_va;

bool range_contains_locked(const std::map<uintptr_t, PinnedHostRange>& table,
                           uintptr_t ptr,
                           size_t nbytes,
                           uint64_t* out_dev_va) noexcept {
  if (ptr == 0u || table.empty()) return false;
  auto it = table.upper_bound(ptr);
  if (it == table.begin()) return false;
  --it;
  const PinnedHostRange& r = it->second;
  if (ptr < r.host_base) return false;
  const size_t off = static_cast<size_t>(ptr - r.host_base);
  if (off >= r.nbytes) return false;
  if (nbytes > 0u && nbytes > r.nbytes - off) return false;
  if (out_dev_va) {
    *out_dev_va = r.dev_addr + static_cast<uint64_t>(off);
  }
  return true;
}

bool ranges_overlap_locked(const std::map<uintptr_t, PinnedHostRange>& table,
                           uintptr_t base,
                           size_t nbytes) noexcept {
  if (nbytes == 0u || table.empty()) return false;
  const uintptr_t end = (nbytes > std::numeric_limits<uintptr_t>::max() - base)
                            ? std::numeric_limits<uintptr_t>::max()
                            : (base + nbytes);
  auto it = table.upper_bound(base);
  if (it != table.begin()) {
    auto prev = std::prev(it);
    const uintptr_t pe = (prev->second.nbytes > std::numeric_limits<uintptr_t>::max() - prev->first)
                             ? std::numeric_limits<uintptr_t>::max()
                             : (prev->first + prev->second.nbytes);
    if (base < pe) return true;
  }
  if (it != table.end() && it->first < end) {
    return true;
  }
  return false;
}

void pinned_alloc_deleter(void* opaque) {
  auto* ctx = static_cast<PinnedAllocDeleterCtx*>(opaque);
  if (!ctx) return;
  grt_host_mapping_t* mapping = ctx->mapping;
  const int dev = ctx->device_idx;
  const uintptr_t base = ctx->host_base;
  delete ctx;
  {
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    if (dev >= 0 && dev < kMaxGaudiDevices) {
      auto& tbl = g_pinned_by_dev[static_cast<size_t>(dev)];
      auto it = tbl.find(base);
      if (it != tbl.end() && it->second.mapping == mapping) {
        tbl.erase(it);
      }
    }
  }
  if (mapping) {
    grt_host_free_pinned(mapping);
  }
}

class GaudiPinnedMemoryAllocator final : public c10::Allocator {
 public:
  c10::DataPtr allocate(size_t n) override {
    const c10::Device cpu_dev(c10::DeviceType::CPU);
    if (n == 0u) {
      return c10::DataPtr(nullptr, nullptr, nullptr, cpu_dev);
    }
    const int dev = current_device();
    grt_context_t* ctx = get_context(dev);
    void* host_ptr = nullptr;
    uint64_t dev_va = 0ull;
    grt_host_mapping_t* mapping = nullptr;
    check_grt(grt_host_alloc_pinned(ctx, n, &host_ptr, &dev_va, &mapping),
              "grt_host_alloc_pinned");
    const uintptr_t base = reinterpret_cast<uintptr_t>(host_ptr);
    try {
      auto* dctx = new PinnedAllocDeleterCtx{dev, base, mapping};
      {
        std::lock_guard<std::mutex> lk(g_pinned_mu);
        g_pinned_by_dev[static_cast<size_t>(dev)][base] = PinnedHostRange{
            base, n, dev_va, dev, mapping, /*owned=*/true};
      }
      return c10::DataPtr(host_ptr, dctx, &pinned_alloc_deleter, cpu_dev);
    } catch (...) {
      grt_host_free_pinned(mapping);
      throw;
    }
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return &pinned_alloc_deleter;
  }

  void copy_data(void* dest, const void* src, std::size_t count) const override {
    if (count > 0u && dest != src) {
      std::memcpy(dest, src, count);
    }
  }
};

GaudiPinnedMemoryAllocator g_gaudi_pinned_allocator;

struct GaudiDeviceGuardImpl final : public c10::impl::DeviceGuardImplInterface {
  GaudiDeviceGuardImpl() = default;

  c10::DeviceType type() const override {
    return kGaudiDeviceType;
  }

  c10::Device exchangeDevice(c10::Device d) const override {
    TORCH_CHECK(d.type() == kGaudiDeviceType, "GaudiDeviceGuardImpl: unexpected device type");
    const int prev = current_device();
    if (d.has_index()) {
      set_current_device(static_cast<int>(d.index()));
    }
    return c10::Device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(prev));
  }

  c10::Device getDevice() const override {
    return c10::Device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(current_device()));
  }

  void setDevice(c10::Device d) const override {
    TORCH_CHECK(d.type() == kGaudiDeviceType, "GaudiDeviceGuardImpl: unexpected device type");
    if (d.has_index()) {
      set_current_device(static_cast<int>(d.index()));
    }
  }

  void uncheckedSetDevice(c10::Device d) const noexcept override {
    if (d.type() == kGaudiDeviceType && d.has_index()) {
      const int idx = static_cast<int>(d.index());
      if (idx >= 0 && idx < kMaxGaudiDevices) {
        g_current_device = idx;
      }
    }
  }

  c10::Stream getStream(c10::Device d) const noexcept override {
    const c10::DeviceIndex idx =
        d.has_index() ? d.index() : static_cast<c10::DeviceIndex>(current_device());
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(kGaudiDeviceType, idx));
  }

  c10::Stream getDefaultStream(c10::Device d) const override {
    return getStream(d);
  }

  c10::Stream getNewStream(c10::Device d, int /*priority*/ = 0) const override {
    return getStream(d);
  }

  c10::Stream exchangeStream(c10::Stream s) const noexcept override {
    return s;
  }

  bool queryStream(const c10::Stream& /*stream*/) const override {
    return true;
  }

  c10::DeviceIndex deviceCount() const noexcept override {
    return static_cast<c10::DeviceIndex>(kMaxGaudiDevices);
  }

  void synchronizeDevice(const c10::DeviceIndex device_index) const override {
    torch_gaudirt::synchronize_device(static_cast<int>(device_index));
  }

  void synchronizeStream(const c10::Stream& stream) const override {
    torch_gaudirt::synchronize_device(static_cast<int>(stream.device_index()));
  }
};

}  // namespace

REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_gaudi_allocator);
C10_REGISTER_GUARD_IMPL(PrivateUse1, GaudiDeviceGuardImpl);

c10::Allocator* get_gaudi_allocator() {
  return &g_gaudi_allocator;
}

c10::Allocator* get_gaudi_pinned_allocator() {
  return &g_gaudi_pinned_allocator;
}

bool is_gaudi_pinned_ptr(const void* data) noexcept {
  if (!data) return false;
  const uintptr_t p = reinterpret_cast<uintptr_t>(data);
  const int cur = current_device();
  std::lock_guard<std::mutex> lk(g_pinned_mu);
  if (cur >= 0 && cur < kMaxGaudiDevices &&
      range_contains_locked(g_pinned_by_dev[static_cast<size_t>(cur)], p, 1u, nullptr)) {
    return true;
  }
  for (int d = 0; d < kMaxGaudiDevices; ++d) {
    if (d == cur) continue;
    if (range_contains_locked(g_pinned_by_dev[static_cast<size_t>(d)], p, 1u, nullptr)) {
      return true;
    }
  }
  return false;
}

bool lookup_pinned_host_dev_addr(int device_idx,
                                 const void* ptr,
                                 size_t nbytes,
                                 uint64_t* out_dev_va) noexcept {
  if (!ptr || device_idx < 0 || device_idx >= kMaxGaudiDevices) return false;
  const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
  std::lock_guard<std::mutex> lk(g_pinned_mu);
  return range_contains_locked(
      g_pinned_by_dev[static_cast<size_t>(device_idx)], p, nbytes, out_dev_va);
}

uint64_t host_register_memory(int device_idx, uintptr_t host_ptr, size_t nbytes) {
  TORCH_CHECK(device_idx >= 0 && device_idx < kMaxGaudiDevices,
              "torch_gaudirt::host_register: device index ", device_idx, " out of range");
  TORCH_CHECK(host_ptr != 0u && nbytes > 0u,
              "torch_gaudirt::host_register: host_ptr and nbytes must be non-zero");
  {
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    TORCH_CHECK(!ranges_overlap_locked(g_pinned_by_dev[static_cast<size_t>(device_idx)],
                                       host_ptr, nbytes),
                "torch_gaudirt::host_register: host range overlaps an already registered/pinned mapping on gaudi:",
                device_idx);
  }
  grt_context_t* ctx = get_context(device_idx);
  uint64_t dev_va = 0ull;
  grt_host_mapping_t* mapping = nullptr;
  check_grt(grt_host_register(ctx, reinterpret_cast<void*>(host_ptr), nbytes, &dev_va, &mapping),
            "grt_host_register");
  try {
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    auto& tbl = g_pinned_by_dev[static_cast<size_t>(device_idx)];
    if (ranges_overlap_locked(tbl, host_ptr, nbytes)) {
      throw std::invalid_argument(
          "torch_gaudirt::host_register: concurrent overlapping host mapping");
    }
    tbl[host_ptr] = PinnedHostRange{
        host_ptr, nbytes, dev_va, device_idx, mapping, /*owned=*/false};
    g_host_reg_by_dev_va[static_cast<size_t>(device_idx)][dev_va] = host_ptr;
  } catch (...) {
    const int32_t urc = grt_host_unregister_v2(mapping);
    if (urc == GRT_ERR_INFLIGHT) {
      const char* msg = grt_last_error();
      throw std::runtime_error(
          std::string("torch_gaudirt::host_register rollback: grt_host_unregister_v2 returned "
                      "GRT_ERR_INFLIGHT (host memory is NOT safe to free until context close): ") +
          (msg ? msg : ""));
    }
    throw;
  }
  return dev_va;
}

void host_unregister_memory(int device_idx, uint64_t dev_addr) {
  TORCH_CHECK(device_idx >= 0 && device_idx < kMaxGaudiDevices,
              "torch_gaudirt::host_unregister: device index ", device_idx, " out of range");
  TORCH_CHECK(dev_addr != 0ull, "torch_gaudirt::host_unregister: dev_addr must be non-zero");
  grt_host_mapping_t* mapping = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    auto& va_map = g_host_reg_by_dev_va[static_cast<size_t>(device_idx)];
    auto vit = va_map.find(dev_addr);
    TORCH_CHECK(vit != va_map.end(),
                "torch_gaudirt::host_unregister: dev_addr is not registered on gaudi:", device_idx);
    const uintptr_t host_base = vit->second;
    va_map.erase(vit);
    auto& tbl = g_pinned_by_dev[static_cast<size_t>(device_idx)];
    auto it = tbl.find(host_base);
    if (it != tbl.end() && !it->second.owned && it->second.dev_addr == dev_addr) {
      mapping = it->second.mapping;
      tbl.erase(it);
    }
  }
  if (mapping) {
    check_grt(grt_host_unregister_v2(mapping), "grt_host_unregister_v2");
  }
}

bool host_mapping_is_hugepage(int device_idx, uint64_t dev_addr) {
  TORCH_CHECK(device_idx >= 0 && device_idx < kMaxGaudiDevices,
              "torch_gaudirt::host_mapping_is_hugepage: device index ", device_idx, " out of range");
  TORCH_CHECK(dev_addr != 0ull,
              "torch_gaudirt::host_mapping_is_hugepage: dev_addr must be non-zero");
  std::lock_guard<std::mutex> lk(g_pinned_mu);
  const auto& tbl = g_pinned_by_dev[static_cast<size_t>(device_idx)];
  const auto& va_map = g_host_reg_by_dev_va[static_cast<size_t>(device_idx)];
  auto vit = va_map.find(dev_addr);
  if (vit != va_map.end()) {
    auto it = tbl.find(vit->second);
    if (it != tbl.end() && it->second.mapping && it->second.dev_addr == dev_addr) {
      return grt_host_mapping_is_hugepage(it->second.mapping) == 1;
    }
  }
  for (const auto& kv : tbl) {
    if (kv.second.mapping && kv.second.dev_addr == dev_addr) {
      return grt_host_mapping_is_hugepage(kv.second.mapping) == 1;
    }
  }
  TORCH_CHECK(false,
              "torch_gaudirt::host_mapping_is_hugepage: dev_addr is not registered on gaudi:",
              device_idx);
}

void check_grt(int32_t rc, const char* what) {
  if (rc == GRT_OK) return;
  const char* msg = grt_last_error();
  std::ostringstream oss;
  oss << what << ": " << (msg && msg[0] != '\0' ? msg : "GaudiRT error");
  if (rc == GRT_ERR_OUT_OF_RANGE) {
    TORCH_CHECK_INDEX(false, oss.str());
  }
  if (rc == GRT_ERR_INVALID_ARG) {
    throw std::invalid_argument(oss.str());
  }
  throw std::runtime_error(oss.str());
}

int current_device() noexcept {
  const int cur = g_current_device;
  return (cur >= 0) ? cur : g_default_device.load(std::memory_order_relaxed);
}

void set_current_device(int device_idx) {
  TORCH_CHECK(device_idx >= 0 && device_idx < kMaxGaudiDevices,
              "torch_gaudirt: device index ", device_idx, " out of [0, ", kMaxGaudiDevices, ")");
  g_current_device = device_idx;
}

void set_default_device(int device_idx) {
  set_current_device(device_idx);
  g_default_device.store(device_idx, std::memory_order_relaxed);
}

grt_context_t* find_context(int device_idx) {
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto it = g_devices.find(device_idx);
  return (it != g_devices.end()) ? it->second.ctx : nullptr;
}

grt_context_t* get_context(int device_idx) {
  TORCH_CHECK(device_idx >= 0 && device_idx < kMaxGaudiDevices,
              "torch_gaudirt: device index ", device_idx, " out of range");
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto& slot = g_devices[device_idx];
  if (!slot.ctx) {
    grt_context_t* raw = nullptr;
    check_grt(
        grt_context_create(static_cast<uint32_t>(device_idx),
                           env_or_empty("GAUDIRT_AOT_DIR"),
                           env_or_empty("GAUDIRT_INCLUDE_DIR"),
                           env_or_empty("GAUDIRT_CACHE_DIR"),
                           &raw),
        "grt_context_create");
    slot.ctx = raw;
  }
  if (!slot.pool) {
    slot.pool = std::make_shared<DeviceCachePool>(device_idx);
  }
  {
    std::lock_guard<std::mutex> plk(slot.pool->mu);
    slot.pool->ctx = slot.ctx;
    slot.pool->alive = true;
  }
  return slot.ctx;
}

void borrow_context(int device_idx, grt_context_t* external_ctx) {
  TORCH_CHECK(device_idx >= 0 && device_idx < kMaxGaudiDevices,
              "torch_gaudirt: device index ", device_idx, " out of range");
  TORCH_CHECK(external_ctx != nullptr, "torch_gaudirt: null external grt_context_t*");
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto& slot = g_devices[device_idx];
  if (slot.ctx) {
    if (grt_context_id(slot.ctx) == grt_context_id(external_ctx)) {
      return;
    }
    TORCH_CHECK(false,
                "torch_gaudirt: device ", device_idx,
                " already has a different active native GaudiRT context");
  }
  grt_context_t* retained = nullptr;
  check_grt(grt_context_retain(external_ctx, &retained), "grt_context_retain");
  slot.ctx = retained;
  if (!slot.pool) {
    slot.pool = std::make_shared<DeviceCachePool>(device_idx);
  }
  {
    std::lock_guard<std::mutex> plk(slot.pool->mu);
    slot.pool->ctx = slot.ctx;
    slot.pool->alive = true;
  }
}

void shutdown_all_contexts() {
  // Unregister any externally registered host mappings (non-owning) before tearing down contexts.
  std::vector<grt_host_mapping_t*> borrowed_mappings;
  {
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    for (size_t d = 0; d < static_cast<size_t>(kMaxGaudiDevices); ++d) {
      g_host_reg_by_dev_va[d].clear();
      auto& tbl = g_pinned_by_dev[d];
      for (auto it = tbl.begin(); it != tbl.end();) {
        if (!it->second.owned) {
          if (it->second.mapping) borrowed_mappings.push_back(it->second.mapping);
          it = tbl.erase(it);
        } else {
          ++it;
        }
      }
    }
  }
  for (grt_host_mapping_t* m : borrowed_mappings) {
    const int32_t urc = grt_host_unregister_v2(m);
    if (urc != GRT_OK) {
      const char* msg = grt_last_error();
      std::fprintf(stderr,
                   "[torch_gaudirt WARN] shutdown_all_contexts: grt_host_unregister_v2 "
                   "returned %d (%s)\n",
                   urc, msg ? msg : "unknown");
    }
  }

  std::vector<std::pair<grt_context_t*, std::shared_ptr<DeviceCachePool>>> slots;
  {
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    for (auto& kv : g_devices) {
      kv.second.capture_params.clear();
      slots.emplace_back(kv.second.ctx, std::move(kv.second.pool));
      kv.second.ctx = nullptr;
    }
    g_devices.clear();
  }
  for (auto& [ctx, pool] : slots) {
    if (ctx != nullptr) {
      (void)grt_context_sync(ctx);
    }
  }
  clear_all_eager_op_plans();
  for (auto& [ctx, pool] : slots) {
    std::vector<grt_buffer_t*> to_free;
    if (pool) {
      std::lock_guard<std::mutex> plk(pool->mu);
      pool->alive = false;
      pool->ctx = nullptr;
      pool->active_capture_pool.reset();
      pool->pinned_this_capture.clear();
      for (auto& gpkv : pool->graph_pools) {
        auto& gp = gpkv.second;
        if (!gp) continue;
        gp->ready_pool.clear();
        gp->ready_bytes = 0u;
        for (const auto& blk : gp->owned_blocks) {
          if (blk) {
            blk->graph_pool_id = 0ull;
            if (blk->freed_by_torch && blk->buf != nullptr) {
              to_free.push_back(blk->buf);
              blk->buf = nullptr;
            }
          }
        }
        gp->owned_blocks.clear();
      }
      pool->graph_pools.clear();
      for (auto& kv : pool->ready_pool) {
        if (kv.second && kv.second->buf) {
          to_free.push_back(kv.second->buf);
          kv.second->buf = nullptr;
        }
      }
      pool->ready_pool.clear();
      pool->ready_bytes = 0u;
      for (auto& pb : pool->deferred_queue) {
        if (pb.block && pb.block->buf) {
          to_free.push_back(pb.block->buf);
          pb.block->buf = nullptr;
        }
      }
      pool->deferred_queue.clear();
      pool->deferred_bytes = 0u;
    }
    drain_buffers_unlocked(to_free);
    if (ctx != nullptr) {
      uint32_t close_state = 0u;
      const int32_t crc = grt_context_close_v2(ctx, &close_state);
      if (crc == GRT_ERR_INFLIGHT) {
        const char* msg = grt_last_error();
        std::fprintf(stderr,
                     "[torch_gaudirt WARN] shutdown_all_contexts: grt_context_close_v2 "
                     "returned GRT_ERR_INFLIGHT (state=%u: %s)\n",
                     close_state, msg ? msg : "hardware stop not confirmed");
      }
    }
  }
}

void push_forbid_sync() noexcept {
  ++g_forbid_sync_depth;
}

void pop_forbid_sync() noexcept {
  if (g_forbid_sync_depth > 0) --g_forbid_sync_depth;
}

bool is_sync_forbidden() noexcept {
  return g_forbid_sync_depth > 0;
}

void check_sync_allowed(const char* op_name) {
  if (g_forbid_sync_depth > 0) {
    throw std::runtime_error(
        std::string("torch.gaudi.forbid_sync: forbidden host-device synchronization in ") +
        (op_name ? op_name : "unknown"));
  }
}

void synchronize_device(int device_idx) {
  check_sync_allowed("synchronize_device");
  if (grt_context_t* ctx = find_context(device_idx)) {
    check_grt(grt_context_sync(ctx), "grt_context_sync");
    check_grt(grt_context_check_and_clear_oob(ctx), "grt_context_check_and_clear_oob");
  }
}

void check_device_errors(int device_idx) {
  check_sync_allowed("check_device_errors");
  if (grt_context_t* ctx = find_context(device_idx)) {
    check_grt(grt_context_check_and_clear_oob(ctx), "grt_context_check_and_clear_oob");
  }
}

bool is_device_initialized(int device_idx) {
  std::lock_guard<std::mutex> lk(g_ctx_mu);
  if (device_idx < 0) {
    for (const auto& kv : g_devices) {
      if (kv.second.ctx != nullptr) return true;
    }
    return false;
  }
  auto it = g_devices.find(device_idx);
  return it != g_devices.end() && it->second.ctx != nullptr;
}

void empty_cache(int device_idx) {
  grt_context_t* ctx = find_context(device_idx);
  auto pool = find_device_pool(device_idx);
  if (!ctx || !pool) return;

  const bool capturing = (grt_context_is_capturing(ctx) == 1);
  if (!capturing) {
    clear_eager_op_plans(device_idx);
  }
  uint64_t done_seq = grt_context_poll_completed_seq(ctx);
  if (!capturing) {
    bool needs_sync = false;
    {
      std::lock_guard<std::mutex> lk(pool->mu);
      needs_sync = !pool->deferred_queue.empty();
      if (!needs_sync) {
        for (const auto& kv : pool->ready_pool) {
          if (kv.second && kv.second->last_free_seq > done_seq) {
            needs_sync = true;
            break;
          }
        }
      }
    }
    if (needs_sync) {
      check_sync_allowed("empty_cache");
      check_grt(grt_context_sync(ctx), "empty_cache grt_context_sync");
      done_seq = grt_context_last_submit_seq(ctx);
    }
  }

  std::vector<grt_buffer_t*> to_free;
  {
    std::lock_guard<std::mutex> lk(pool->mu);
    to_free.reserve(pool->ready_pool.size() + (capturing ? 0u : pool->deferred_queue.size()));
    for (auto it = pool->ready_pool.begin(); it != pool->ready_pool.end();) {
      auto& blk = it->second;
      if (blk && blk->buf && (!capturing || blk->last_free_seq <= done_seq)) {
        pool->ready_bytes = (pool->ready_bytes >= blk->size) ? (pool->ready_bytes - blk->size) : 0u;
        to_free.push_back(blk->buf);
        blk->buf = nullptr;
        it = pool->ready_pool.erase(it);
      } else {
        ++it;
      }
    }
    if (!capturing) {
      for (auto& pb : pool->deferred_queue) {
        if (pb.block && pb.block->buf) {
          to_free.push_back(pb.block->buf);
          pb.block->buf = nullptr;
        }
      }
      pool->deferred_queue.clear();
      pool->deferred_bytes = 0u;
      pool->has_deferred.store(false, std::memory_order_relaxed);
    }
  }
  drain_buffers_unlocked(to_free);
  (void)grt_context_poll_completed_seq(ctx);
}

std::pair<uint64_t, uint64_t> mem_get_info(int device_idx) {
  grt_context_t* ctx = get_context(device_idx);
  uint64_t free_b = 0ull, total_b = 0ull;
  check_grt(grt_context_hbm_mem_info(ctx, &free_b, &total_b), "grt_context_hbm_mem_info");
  return {free_b, total_b};
}

uint64_t memory_reserved(int device_idx) {
  grt_context_t* ctx = find_context(device_idx);
  if (!ctx) return 0ull;
  (void)grt_context_poll_completed_seq(ctx);
  const uint64_t res = grt_context_hbm_allocated_bytes(ctx);
  if (auto pool = find_device_pool(device_idx)) {
    std::lock_guard<std::mutex> lk(pool->mu);
    pool->update_peaks_locked(res);
  }
  return res;
}

uint64_t memory_allocated(int device_idx) {
  grt_context_t* ctx = find_context(device_idx);
  if (!ctx) return 0ull;
  (void)grt_context_poll_completed_seq(ctx);
  const uint64_t res = grt_context_hbm_allocated_bytes(ctx);
  uint64_t cached = 0ull;
  if (auto pool = find_device_pool(device_idx)) {
    std::lock_guard<std::mutex> lk(pool->mu);
    pool->update_peaks_locked(res);
    cached = static_cast<uint64_t>(pool->ready_bytes + pool->deferred_bytes);
  }
  return (res >= cached) ? (res - cached) : 0ull;
}

uint64_t max_memory_allocated(int device_idx) {
  grt_context_t* ctx = find_context(device_idx);
  if (!ctx) return 0ull;
  (void)grt_context_poll_completed_seq(ctx);
  const uint64_t res = grt_context_hbm_allocated_bytes(ctx);
  if (auto pool = find_device_pool(device_idx)) {
    std::lock_guard<std::mutex> lk(pool->mu);
    pool->update_peaks_locked(res);
    return pool->peak_allocated_bytes;
  }
  return grt_context_hbm_peak_bytes(ctx);
}

uint64_t max_memory_reserved(int device_idx) {
  grt_context_t* ctx = find_context(device_idx);
  if (!ctx) return 0ull;
  (void)grt_context_poll_completed_seq(ctx);
  const uint64_t res = grt_context_hbm_allocated_bytes(ctx);
  if (auto pool = find_device_pool(device_idx)) {
    std::lock_guard<std::mutex> lk(pool->mu);
    pool->update_peaks_locked(res);
    return pool->peak_reserved_bytes;
  }
  return grt_context_hbm_peak_bytes(ctx);
}

void reset_peak_memory_stats(int device_idx) {
  grt_context_t* ctx = find_context(device_idx);
  auto pool = find_device_pool(device_idx);
  if (!ctx || !pool) return;
  (void)grt_context_poll_completed_seq(ctx);
  const uint64_t res = grt_context_hbm_allocated_bytes(ctx);
  std::lock_guard<std::mutex> lk(pool->mu);
  const uint64_t cached = static_cast<uint64_t>(pool->ready_bytes + pool->deferred_bytes);
  pool->peak_reserved_bytes = res;
  pool->peak_allocated_bytes = (res >= cached) ? (res - cached) : 0ull;
}

static void pin_addr_with_pool(grt_context_t* ctx,
                               const std::shared_ptr<DeviceCachePool>& pool,
                               uint64_t addr) {
  if (!ctx || !pool || addr == 0ull) return;
  const uint64_t cap_id = grt_context_capture_id(ctx);
  if (cap_id == 0ull) return;

  std::shared_ptr<CachedBlock> blk;
  {
    std::lock_guard<std::mutex> lk(pool->mu);
    blk = pool->find_containing_locked(addr);
    if (!blk || blk->bypass_cache) return;
    if (pool->active_capture_pool && blk->graph_pool_id == pool->active_capture_pool->id) {
      // Already protected for the entire graph lifetime by the pool's ExternalPin.
      return;
    }
    if (!pool->pinned_this_capture.insert(blk->addr).second) return;
    blk->pin_count += 1u;
  }

  auto* heap_sp = new (std::nothrow) std::shared_ptr<CachedBlock>(blk);
  const int32_t rc = heap_sp
      ? grt_context_pin_external(ctx, cap_id, heap_sp, &release_pinned_block)
      : GRT_ERR_RUNTIME;
  if (rc != GRT_OK) {
    delete heap_sp;
    {
      std::lock_guard<std::mutex> lk(pool->mu);
      if (blk->pin_count > 0u) --blk->pin_count;
      pool->pinned_this_capture.erase(blk->addr);
    }
    if (!heap_sp) throw std::bad_alloc();
    check_grt(rc, "grt_context_pin_external");
  }
}

void pin_addr_for_capture(int device_idx, uint64_t addr) {
  if (addr == 0ull) return;
  grt_context_t* ctx = find_context(device_idx);
  auto pool = find_device_pool(device_idx);
  pin_addr_with_pool(ctx, pool, addr);
}

void mark_block_bypass_cache(int device_idx, uint64_t addr) {
  if (addr == 0ull) return;
  auto pool = find_device_pool(device_idx);
  if (!pool) return;
  std::lock_guard<std::mutex> lk(pool->mu);
  if (auto blk = pool->find_containing_locked(addr)) {
    blk->bypass_cache = true;
  }
}

void mark_block_deferred_free(int device_idx, uint64_t addr) {
  if (addr == 0ull) return;
  auto pool = find_device_pool(device_idx);
  if (!pool) return;
  std::lock_guard<std::mutex> lk(pool->mu);
  if (auto blk = pool->find_containing_locked(addr)) {
    blk->require_hw_drain_on_free = true;
  }
}

void acquire_patch_pin(int device_idx,
                       uint64_t addr,
                       void** out_opaque,
                       grt_release_fn_t* out_release_fn) {
  *out_opaque = nullptr;
  *out_release_fn = nullptr;
  if (addr == 0ull) return;
  auto pool = find_device_pool(device_idx);
  if (!pool) return;
  std::shared_ptr<CachedBlock> blk;
  {
    std::lock_guard<std::mutex> lk(pool->mu);
    blk = pool->find_containing_locked(addr);
    if (!blk || blk->bypass_cache) return;
    blk->pin_count += 1u;
  }
  *out_opaque = new std::shared_ptr<CachedBlock>(std::move(blk));
  *out_release_fn = &release_pinned_block;
}

grt_addr_t register_capture_param(int device_idx, const at::Tensor& proto) {
  require_gaudi_device(proto, "proto", device_idx);
  TORCH_CHECK(proto.is_contiguous(), "register_capture_param: proto tensor must be contiguous");
  grt_context_t* ctx = get_context(device_idx);
  const uint64_t base = reinterpret_cast<uint64_t>(proto.data_ptr());
  const size_t nbytes = tensor_nbytes(proto);
  TORCH_CHECK(base != 0ull && nbytes > 0u, "register_capture_param: empty or null proto tensor");

  grt_addr_t param{};
  check_grt(grt_capture_param_addr(ctx, base, &param), "grt_capture_param_addr");
  // Pin proto's cached block to the capture so the initial default binding cannot be recycled
  // even if the user never rebinds this PatchSlot before dropping `proto`.
  pin_addr_for_capture(device_idx, base);

  std::lock_guard<std::mutex> lk(g_ctx_mu);
  auto& vec = g_devices[device_idx].capture_params;
  for (const auto& existing : vec) {
    const uint64_t e0 = existing.base_addr;
    const uint64_t e1 = e0 + existing.size;
    const uint64_t n1 = base + nbytes;
    TORCH_CHECK(!(base < e1 && e0 < n1),
                "register_capture_param: prototype tensor overlaps an already-registered graph parameter");
  }
  vec.push_back(CaptureParamRange{base, nbytes, param});
  return param;
}

void clear_capture_params(int device_idx) {
  std::shared_ptr<DeviceCachePool> pool;
  {
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    auto it = g_devices.find(device_idx);
    if (it != g_devices.end()) {
      it->second.capture_params.clear();
      pool = it->second.pool;
    }
  }
  if (pool) {
    std::lock_guard<std::mutex> plk(pool->mu);
    pool->pinned_this_capture.clear();
  }
}

uint64_t create_graph_pool_handle() {
  return g_next_graph_pool_id.fetch_add(1ull, std::memory_order_relaxed);
}

void begin_capture_mem_pool(int device_idx, uint64_t pool_id) {
  grt_context_t* ctx = get_context(device_idx);
  const uint64_t cap_id = grt_context_capture_id(ctx);
  TORCH_CHECK(cap_id != 0ull, "begin_capture_mem_pool: capture is not active");
  auto pool = get_device_pool(device_idx, ctx);
  const uint64_t resolved_id = (pool_id != 0ull) ? pool_id : create_graph_pool_handle();

  std::shared_ptr<GraphMemPool> gp;
  {
    std::lock_guard<std::mutex> lk(pool->mu);
    auto& entry = pool->graph_pools[resolved_id];
    if (!entry) {
      entry = std::make_shared<GraphMemPool>();
      entry->id = resolved_id;
      entry->device_pool = pool;
    }
    entry->active_graphs += 1ull;
    pool->active_capture_pool = entry;
    pool->pinned_this_capture.clear();
    gp = entry;
  }

  auto* heap_gp = new std::shared_ptr<GraphMemPool>(gp);
  const int32_t rc =
      grt_context_pin_external(ctx, cap_id, heap_gp, &release_graph_pool_pin);
  if (rc != GRT_OK) {
    delete heap_gp;
    {
      std::lock_guard<std::mutex> lk(pool->mu);
      pool->active_capture_pool.reset();
    }
    release_graph_pool_pin(new std::shared_ptr<GraphMemPool>(std::move(gp)));
    check_grt(rc, "begin_capture_mem_pool::grt_context_pin_external");
  }
}

void end_capture_mem_pool(int device_idx) {
  if (auto pool = find_device_pool(device_idx)) {
    std::lock_guard<std::mutex> lk(pool->mu);
    pool->active_capture_pool.reset();
    pool->pinned_this_capture.clear();
  }
}

grt_addr_t resolve_tensor_addr(int device_idx, const at::Tensor& t) {
  if (!t.defined() || t.numel() == 0) {
    return grt_addr_t{0ull, 0ull, 0u, 0ll};
  }
  const uint64_t ptr = reinterpret_cast<uint64_t>(t.data_ptr());
  grt_context_t* ctx = get_context(device_idx);
  if (grt_context_is_capturing(ctx) == 1) {
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    auto it = g_devices.find(device_idx);
    if (it != g_devices.end()) {
      for (const auto& r : it->second.capture_params) {
        if (ptr >= r.base_addr && ptr < r.base_addr + r.size) {
          grt_addr_t out = r.param;
          out.addr = ptr;
          out.patch_offset = static_cast<int64_t>(ptr - r.base_addr);
          return out;
        }
      }
    }
  }
  return grt_addr_t{ptr, 0ull, 0u, 0ll};
}

int require_gaudi_device(const at::Tensor& t, const char* name, int expected_dev) {
  TORCH_CHECK(t.defined(), name, ": undefined tensor");
  TORCH_CHECK(t.device().type() == kGaudiDeviceType,
              name, ": expected tensor on 'gaudi' device, got ", t.device());
  const int dev = static_cast<int>(t.device().index());
  if (expected_dev >= 0) {
    TORCH_CHECK(dev == expected_dev,
                name, ": tensor on gaudi:", dev, " does not match expected gaudi:", expected_dev);
  }
  return dev;
}

uint32_t to_grt_dtype(at::ScalarType st, const char* op_name) {
  switch (st) {
    case at::kBFloat16:
      return GRT_DTYPE_BF16;
    case at::kFloat:
      return GRT_DTYPE_FP32;
    case at::kHalf:
      return GRT_DTYPE_FP16;
    case at::kInt:
      return GRT_DTYPE_INT32;
    case at::kByte:
    case at::kBool:
      return GRT_DTYPE_UINT8;
    case at::kFloat8_e4m3fn:
      return GRT_DTYPE_FP8_143;
    case at::kFloat8_e5m2:
      return GRT_DTYPE_FP8_152;
    default:
      TORCH_CHECK(false, op_name, ": unsupported Gaudi dtype ", st);
  }
}

namespace {

constexpr size_t kPreparedOpStackSpans = 16u;

void pack_and_pin_spans(grt_context_t* ctx,
                        bool capturing,
                        const std::shared_ptr<DeviceCachePool>& pool,
                        TensorSpanList src,
                        grt_operand_span_t* stack_buf,
                        std::vector<grt_operand_span_t>& heap_buf,
                        const grt_operand_span_t** out_ptr,
                        size_t* out_len) {
  size_t count = 0u;
  for (const TensorSpan& s : src) {
    if (s.bytes > 0u) ++count;
  }
  grt_operand_span_t* dst = stack_buf;
  if (count > kPreparedOpStackSpans) {
    heap_buf.resize(count);
    dst = heap_buf.data();
  }
  size_t k = 0u;
  for (const TensorSpan& s : src) {
    if (s.bytes == 0u) continue;
    dst[k++] = grt_operand_span_t{s.addr, s.bytes};
    if (capturing && pool && s.addr.patch_id == 0u && s.addr.addr != 0ull) {
      pin_addr_with_pool(ctx, pool, s.addr.addr);
    }
  }
  *out_ptr = (k > 0u) ? dst : nullptr;
  *out_len = k;
}

}  // namespace

PreparedOpScope::PreparedOpScope(grt_context_t* ctx,
                                 TensorSpanList reads,
                                 TensorSpanList writes,
                                 size_t op_sram_bytes)
    : ctx_(ctx) {
  TORCH_CHECK(ctx != nullptr, "PreparedOpScope: ctx is null");
  grt_context_lock(ctx);
  try {
    capturing_ = (grt_context_capture_id(ctx) != 0ull);
    std::shared_ptr<DeviceCachePool> pool = capturing_ ? find_device_pool_by_ctx(ctx) : nullptr;
    grt_operand_span_t r_stack[kPreparedOpStackSpans];
    grt_operand_span_t w_stack[kPreparedOpStackSpans];
    std::vector<grt_operand_span_t> r_heap;
    std::vector<grt_operand_span_t> w_heap;
    const grt_operand_span_t* r_ptr = nullptr;
    const grt_operand_span_t* w_ptr = nullptr;
    size_t r_len = 0u;
    size_t w_len = 0u;
    pack_and_pin_spans(ctx, capturing_, pool, reads, r_stack, r_heap, &r_ptr, &r_len);
    pack_and_pin_spans(ctx, capturing_, pool, writes, w_stack, w_heap, &w_ptr, &w_len);
    check_grt(grt_context_prepare_op(ctx, r_ptr, r_len, w_ptr, w_len, op_sram_bytes),
              "grt_context_prepare_op");
    active_ = true;
  } catch (...) {
    grt_context_unlock(ctx);
    ctx_ = nullptr;
    throw;
  }
}

void PreparedOpScope::commit(size_t extra_capture_sram_bytes) {
  if (!active_) return;
  active_ = false;
  const int32_t rc = grt_context_commit_op(ctx_);
  if (rc != GRT_OK) {
    check_grt(rc, "grt_context_commit_op");
  }
  if (capturing_ && extra_capture_sram_bytes > 0u) {
    // Capture mode emits zero hardware commands. Frozen GaudiRT v20007
    // `grt_context_commit_op` takes no sram_bytes parameter, so report out-param
    // scratch SRAM usage via capture-only zero-span `grt_context_track_op`.
    check_grt(grt_context_track_op(ctx_, nullptr, 0u, nullptr, 0u, extra_capture_sram_bytes),
              "grt_context_track_op");
  }
}

void track_op(grt_context_t* ctx,
              const std::vector<TensorSpan>& reads,
              const std::vector<TensorSpan>& writes,
              size_t op_sram_bytes) {
  const bool capturing = (grt_context_is_capturing(ctx) == 1);
  std::shared_ptr<DeviceCachePool> pool = capturing ? find_device_pool_by_ctx(ctx) : nullptr;
  grt_operand_span_t r_stack[kPreparedOpStackSpans];
  grt_operand_span_t w_stack[kPreparedOpStackSpans];
  std::vector<grt_operand_span_t> r_heap;
  std::vector<grt_operand_span_t> w_heap;
  const grt_operand_span_t* r_ptr = nullptr;
  const grt_operand_span_t* w_ptr = nullptr;
  size_t r_len = 0u;
  size_t w_len = 0u;
  pack_and_pin_spans(ctx, capturing, pool, reads, r_stack, r_heap, &r_ptr, &r_len);
  pack_and_pin_spans(ctx, capturing, pool, writes, w_stack, w_heap, &w_ptr, &w_len);
  check_grt(grt_context_track_op(ctx, r_ptr, r_len, w_ptr, w_len, op_sram_bytes),
            "grt_context_track_op");
}

}  // namespace torch_gaudirt
