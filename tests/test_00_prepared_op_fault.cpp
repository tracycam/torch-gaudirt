// SPDX-License-Identifier: Apache-2.0
// Cross-boundary fault-injection regression suite against the UNMODIFIED `_C.so` and
// `libgaudirt_c.so` under `LD_PRELOAD=libgaudirt_test_mock_scal.so` (zero real HW needed,
// zero test-only production branches).
#include "gaudi_runtime.hpp"
#include "gaudirt/c_api.h"
#include "test_mock_scal.h"

#include <ATen/ATen.h>
#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
thread_local int g_alloc_fail_countdown = -1;
thread_local const volatile uint32_t* g_alloc_trigger_ptr = nullptr;
thread_local uint32_t g_alloc_trigger_val = 0u;
thread_local int g_alloc_injected = 0;

bool should_fail_alloc() noexcept {
  if (g_alloc_fail_countdown < 0) return false;
  if (g_alloc_trigger_ptr != nullptr && *g_alloc_trigger_ptr < g_alloc_trigger_val) {
    return false;
  }
  if (g_alloc_fail_countdown == 0) {
    g_alloc_fail_countdown = -1;
    ++g_alloc_injected;
    return true;
  }
  --g_alloc_fail_countdown;
  return false;
}

struct AllocFaultScope {
  explicit AllocFaultScope(int countdown,
                           const volatile uint32_t* trigger_ptr = nullptr,
                           uint32_t trigger_val = 0u) noexcept {
    g_alloc_injected = 0;
    g_alloc_trigger_ptr = trigger_ptr;
    g_alloc_trigger_val = trigger_val;
    g_alloc_fail_countdown = countdown;
  }
  ~AllocFaultScope() noexcept {
    g_alloc_fail_countdown = -1;
    g_alloc_trigger_ptr = nullptr;
    g_alloc_trigger_val = 0u;
  }
};
}  // namespace

#if defined(__GNUC__) || defined(__clang__)
#define TG_TEST_ALLOC_ATTR __attribute__((noinline, visibility("default")))
#else
#define TG_TEST_ALLOC_ATTR
#endif

TG_TEST_ALLOC_ATTR void* operator new(std::size_t sz) {
  if (should_fail_alloc()) throw std::bad_alloc();
  if (void* p = std::malloc(sz ? sz : 1u)) return p;
  throw std::bad_alloc();
}
TG_TEST_ALLOC_ATTR void* operator new[](std::size_t sz) { return ::operator new(sz); }
TG_TEST_ALLOC_ATTR void* operator new(std::size_t sz, std::align_val_t al) {
  if (should_fail_alloc()) throw std::bad_alloc();
  std::size_t a = static_cast<std::size_t>(al);
  if (a < sizeof(void*)) a = sizeof(void*);
  void* p = nullptr;
  if (::posix_memalign(&p, a, sz ? sz : 1u) == 0) return p;
  throw std::bad_alloc();
}
TG_TEST_ALLOC_ATTR void* operator new[](std::size_t sz, std::align_val_t al) {
  return ::operator new(sz, al);
}
TG_TEST_ALLOC_ATTR void operator delete(void* p) noexcept { std::free(p); }
TG_TEST_ALLOC_ATTR void operator delete(void* p, std::size_t) noexcept { std::free(p); }
TG_TEST_ALLOC_ATTR void operator delete[](void* p) noexcept { std::free(p); }
TG_TEST_ALLOC_ATTR void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
TG_TEST_ALLOC_ATTR void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
TG_TEST_ALLOC_ATTR void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
TG_TEST_ALLOC_ATTR void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
TG_TEST_ALLOC_ATTR void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
#undef TG_TEST_ALLOC_ATTR

#define TG_CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "FAIL at %s:%d: %s (last_error='%s')\n", __FILE__, __LINE__,     \
                   #cond, grt_last_error() ? grt_last_error() : "");                        \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

namespace {

constexpr uint32_t kFakeMod = 99u;

struct MockApi {
  grt_mock_scal_ctrl_t* (*control)(void) = nullptr;
  void (*reset)(void) = nullptr;
};

MockApi load_mock_api() {
  MockApi api{};
  api.control = reinterpret_cast<grt_mock_scal_ctrl_t* (*)(void)>(
      ::dlsym(RTLD_DEFAULT, "grt_mock_scal_control"));
  api.reset = reinterpret_cast<void (*)(void)>(
      ::dlsym(RTLD_DEFAULT, "grt_mock_scal_reset"));
  TG_CHECK(api.control != nullptr && api.reset != nullptr);
  TG_CHECK(api.control()->active == 1u);
  return api;
}

void assert_context_unlocked_cross_thread(grt_context_t* ctx) {
  std::atomic<bool> acquired{false};
  std::thread t([&]() {
    grt_context_lock(ctx);
    acquired.store(true, std::memory_order_release);
    grt_context_unlock(ctx);
  });
  t.join();
  TG_CHECK(acquired.load(std::memory_order_acquire));
}

c10::TensorOptions gaudi_i32_opts() {
  return c10::TensorOptions().dtype(at::kInt).device(
      c10::Device(torch_gaudirt::kGaudiDeviceType, 0));
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const MockApi api = load_mock_api();
  grt_mock_scal_ctrl_t* ctrl = api.control();

  using torch_gaudirt::PreparedOpScope;
  using torch_gaudirt::TensorSpan;
  using torch_gaudirt::check_grt;

  // =========================================================================
  // 1. PreparedOpScope pre- and post-submit bad_alloc sweep (<=16 and >16 spans).
  // =========================================================================
  for (int big = 0; big <= 1; ++big) {
    const size_t n_reads = big ? 20u : 1u;
    for (int phase = 0; phase < 2; ++phase) {
      for (int n = 0; n <= 16; ++n) {
        api.reset();
        grt_context_t* ctx = nullptr;
        TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
        std::vector<grt_buffer_t*> rbufs(n_reads, nullptr);
        std::vector<TensorSpan> rspans;
        rspans.reserve(n_reads);
        for (size_t i = 0; i < n_reads; ++i) {
          TG_CHECK(grt_buffer_alloc(ctx, 4096u, &rbufs[i]) == GRT_OK);
          rspans.push_back({grt_addr_t{grt_buffer_addr(rbufs[i]), 0ull, 0u, 0ll}, 4096u});
        }
        grt_buffer_t* dst = nullptr;
        TG_CHECK(grt_buffer_alloc(ctx, 4096u, &dst) == GRT_OK);
        const grt_addr_t da{grt_buffer_addr(dst), 0ull, 0u, 0ll};
        const grt_addr_t sa = rspans[0].addr;
        const uint32_t total_bufs = static_cast<uint32_t>(n_reads + 1u);

        ctrl->hold_completions = 1;
        const uint32_t sub0 = ctrl->compute_submit_calls;
        const uint64_t seq0 = grt_context_last_submit_seq(ctx);
        bool threw = false;
        int injected = 0;
        {
          AllocFaultScope af(n, phase == 1 ? &ctrl->compute_submit_calls : nullptr, sub0 + 1u);
          try {
            if (big) {
              PreparedOpScope op(ctx, rspans, {{da, 4096u}});
              check_grt(grt_stream_edma_copy(ctx, da, sa, 4096u), "grt_stream_edma_copy");
              op.commit();
            } else {
              PreparedOpScope op(ctx, {{sa, 4096u}}, {{da, 4096u}});
              check_grt(grt_stream_edma_copy(ctx, da, sa, 4096u), "grt_stream_edma_copy");
              op.commit();
            }
          } catch (...) {
            threw = true;
          }
          injected = g_alloc_injected;
        }
        // Context lock MUST be released on both normal and throwing exits.
        assert_context_unlocked_cross_thread(ctx);

        const uint32_t sub_d = ctrl->compute_submit_calls - sub0;
        const uint32_t f0 = ctrl->free_buf_calls;
        for (grt_buffer_t* b : rbufs) grt_buffer_free(b);
        grt_buffer_free(dst);

        if (phase == 1) {
          // Post-submit: ZERO heap allocations permitted; commit published retention.
          TG_CHECK(!threw);
          TG_CHECK(injected == 0);
          TG_CHECK(sub_d == 1u);
          TG_CHECK(grt_context_last_submit_seq(ctx) == seq0 + 1ull);
          TG_CHECK(ctrl->free_buf_calls - f0 == 0u);
          ctrl->hold_completions = 0;
          TG_CHECK(grt_context_sync(ctx) == GRT_OK);
          TG_CHECK(ctrl->free_buf_calls - f0 == total_bufs);
        } else if (sub_d == 0u) {
          // Pre-submit OOM: 0 submits, Device stays Healthy, buffers freed immediately.
          TG_CHECK(threw);
          TG_CHECK(ctrl->free_buf_calls - f0 == total_bufs);
          ctrl->hold_completions = 0;
          TG_CHECK(grt_context_sync(ctx) == GRT_OK);
        } else {
          // Pre-submit survived into submit: buffers retained until sync.
          TG_CHECK(ctrl->free_buf_calls - f0 == 0u);
          ctrl->hold_completions = 0;
          TG_CHECK(grt_context_sync(ctx) == GRT_OK);
          TG_CHECK(ctrl->free_buf_calls - f0 == total_bufs);
        }
        uint32_t cs = 0u;
        TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
        TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
      }
    }
  }
  std::printf("  PASS [1]: PreparedOpScope bad_alloc sweep (stack<=16 & heap>16, pre & post-submit)\n");

  // =========================================================================
  // 2. PreparedOpScope abort/error paths + capture extra_capture_sram_bytes.
  // =========================================================================
  {
    // 2a. Throw before submit -> discard, Device stays Healthy.
    api.reset();
    grt_context_t* ctx = nullptr;
    TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    grt_buffer_t *a = nullptr, *b = nullptr;
    TG_CHECK(grt_buffer_alloc(ctx, 4096u, &a) == GRT_OK);
    TG_CHECK(grt_buffer_alloc(ctx, 4096u, &b) == GRT_OK);
    const grt_addr_t sa{grt_buffer_addr(a), 0ull, 0u, 0ll};
    const grt_addr_t da{grt_buffer_addr(b), 0ull, 0u, 0ll};
    ctrl->hold_completions = 1;
    const uint32_t sub0 = ctrl->compute_submit_calls;
    const uint64_t seq0 = grt_context_last_submit_seq(ctx);
    bool caught = false;
    try {
      PreparedOpScope op(ctx, {{sa, 4096u}}, {{da, 4096u}});
      throw std::runtime_error("pre-submit failure");
    } catch (const std::runtime_error&) {
      caught = true;
    }
    TG_CHECK(caught);
    TG_CHECK(ctrl->compute_submit_calls == sub0);
    TG_CHECK(grt_context_last_submit_seq(ctx) == seq0);
    const uint32_t f0 = ctrl->free_buf_calls;
    grt_buffer_free(a);
    grt_buffer_free(b);
    TG_CHECK(ctrl->free_buf_calls - f0 == 2u);
    ctrl->hold_completions = 0;
    TG_CHECK(grt_context_sync(ctx) == GRT_OK);

    // 2b. Multi-op partial submit (1st succeeds, 2nd throws while Healthy) -> retains buffers.
    TG_CHECK(grt_buffer_alloc(ctx, 4096u, &a) == GRT_OK);
    TG_CHECK(grt_buffer_alloc(ctx, 4096u, &b) == GRT_OK);
    const grt_addr_t sa2{grt_buffer_addr(a), 0ull, 0u, 0ll};
    const grt_addr_t da2{grt_buffer_addr(b), 0ull, 0u, 0ll};
    ctrl->hold_completions = 1;
    const uint64_t seq1 = grt_context_last_submit_seq(ctx);
    caught = false;
    try {
      PreparedOpScope op(ctx, {{sa2, 4096u}}, {{da2, 4096u}});
      check_grt(grt_stream_edma_copy(ctx, da2, sa2, 4096u), "grt_stream_edma_copy");
      throw std::runtime_error("second op failed");
    } catch (const std::runtime_error&) {
      caught = true;
    }
    TG_CHECK(caught);
    TG_CHECK(grt_context_last_submit_seq(ctx) == seq1 + 1ull);
    const uint32_t f1 = ctrl->free_buf_calls;
    grt_buffer_free(a);
    grt_buffer_free(b);
    TG_CHECK(ctrl->free_buf_calls - f1 == 0u);
    ctrl->hold_completions = 0;
    TG_CHECK(grt_context_sync(ctx) == GRT_OK);
    TG_CHECK(ctrl->free_buf_calls - f1 == 2u);

    // 2c. Capture mode commit(extra_capture_sram_bytes) & abort().
    TG_CHECK(grt_buffer_alloc(ctx, 4096u, &a) == GRT_OK);
    TG_CHECK(grt_buffer_alloc(ctx, 4096u, &b) == GRT_OK);
    const grt_addr_t sa3{grt_buffer_addr(a), 0ull, 0u, 0ll};
    const grt_addr_t da3{grt_buffer_addr(b), 0ull, 0u, 0ll};
    TG_CHECK(grt_capture_begin(ctx) == GRT_OK);
    {
      PreparedOpScope aborted(ctx, {{sa3, 4096u}}, {{da3, 4096u}}, 999999u);
      aborted.abort();
    }
    {
      PreparedOpScope op(ctx, {{sa3, 4096u}}, {{da3, 4096u}});
      check_grt(grt_stream_edma_copy(ctx, da3, sa3, 4096u), "grt_stream_edma_copy");
      op.commit(65536u);
    }
    grt_graph_t* g = nullptr;
    TG_CHECK(grt_capture_end(ctx, &g) == GRT_OK);
    grt_graph_stats_t gs{};
    TG_CHECK(grt_graph_stats(g, &gs) == GRT_OK);
    TG_CHECK(gs.peak_capture_sram_bytes >= 65536u);
    TG_CHECK(gs.peak_capture_sram_bytes < 999999u);
    grt_graph_destroy(g);
    grt_buffer_free(a);
    grt_buffer_free(b);

    // 2d. Submit fault -> quarantined until close (0 early frees).
    TG_CHECK(grt_buffer_alloc(ctx, 4096u, &a) == GRT_OK);
    TG_CHECK(grt_buffer_alloc(ctx, 4096u, &b) == GRT_OK);
    const grt_addr_t sa4{grt_buffer_addr(a), 0ull, 0u, 0ll};
    const grt_addr_t da4{grt_buffer_addr(b), 0ull, 0u, 0ll};
    ctrl->hold_completions = 1;
    std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "compute");
    ctrl->fail_submit_after = 0;
    caught = false;
    try {
      PreparedOpScope op(ctx, {{sa4, 4096u}}, {{da4, 4096u}});
      check_grt(grt_stream_edma_copy(ctx, da4, sa4, 4096u), "grt_stream_edma_copy");
      op.commit();
    } catch (...) {
      caught = true;
    }
    TG_CHECK(caught);
    const uint32_t f2 = ctrl->free_buf_calls;
    grt_buffer_free(a);
    grt_buffer_free(b);
    TG_CHECK(ctrl->free_buf_calls - f2 == 0u);
    uint32_t cs = 0u;
    TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_ERR_RUNTIME);
    TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_AFTER_FAULT);
  }
  std::printf("  PASS [2]: PreparedOpScope abort/partial/fault/capture SRAM paths\n");

  // =========================================================================
  // 3. Real ATen ops + real GaudiCachingAllocator release, empty_cache, reuse.
  // =========================================================================
  {
    // 3a. Real resize_() with post-submit bad_alloc sweep (including inside cached_block_deleter).
    for (int n = 0; n <= 10; ++n) {
      api.reset();
      grt_context_t* ctx = nullptr;
      TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      torch_gaudirt::borrow_context(0, ctx);
      {
        at::Tensor t = at::empty({256}, gaudi_i32_opts());  // 1 KiB
        ctrl->hold_completions = 1;
        const uint32_t sub0 = ctrl->compute_submit_calls;
        const uint64_t seq0 = grt_context_last_submit_seq(ctx);
        const uint32_t f0 = ctrl->free_buf_calls;
        bool threw = false;
        {
          AllocFaultScope af(n, &ctrl->compute_submit_calls, sub0 + 1u);
          try {
            t.resize_({65536});  // 256 KiB -> forces realloc + EDMA copy + old block release
          } catch (...) {
            threw = true;
          }
        }
        TG_CHECK(!threw);
        TG_CHECK(ctrl->compute_submit_calls == sub0 + 1u);
        TG_CHECK(grt_context_last_submit_seq(ctx) == seq0 + 1ull);
        // Old block MUST NOT have been freed to driver before hardware completion!
        TG_CHECK(ctrl->free_buf_calls - f0 == 0u);

        // empty_cache under forbid_sync must reject hidden sync if old block stayed cached.
        if (torch_gaudirt::memory_reserved(0) > torch_gaudirt::memory_allocated(0)) {
          torch_gaudirt::push_forbid_sync();
          bool blocked = false;
          try {
            torch_gaudirt::empty_cache(0);
          } catch (const std::runtime_error&) {
            blocked = true;
          }
          torch_gaudirt::pop_forbid_sync();
          TG_CHECK(blocked);
          TG_CHECK(ctrl->free_buf_calls - f0 == 0u);
        }

        ctrl->hold_completions = 0;
        torch_gaudirt::synchronize_device(0);
        torch_gaudirt::empty_cache(0);
        TG_CHECK(ctrl->free_buf_calls - f0 >= 1u);
      }
      torch_gaudirt::shutdown_all_contexts();
      uint32_t cs = 0u;
      TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
      TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
    }

    // 3b. Real clone() + cat() + deferred_free allocator reuse gating & empty_cache.
    {
      api.reset();
      grt_context_t* ctx = nullptr;
      TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      torch_gaudirt::borrow_context(0, ctx);
      {
        at::Tensor t1 = at::empty({1024}, gaudi_i32_opts());
        at::Tensor t2 = at::empty({1024}, gaudi_i32_opts());
        const uint64_t t1_addr = reinterpret_cast<uint64_t>(t1.data_ptr());
        torch_gaudirt::mark_block_deferred_free(0, t1_addr);

        ctrl->hold_completions = 1;
        const uint32_t sub0 = ctrl->compute_submit_calls;
        const uint64_t seq0 = grt_context_last_submit_seq(ctx);
        at::Tensor c = at::cat({t1, t2}, 0);
        TG_CHECK(ctrl->compute_submit_calls == sub0 + 2u);
        TG_CHECK(grt_context_last_submit_seq(ctx) == seq0 + 1ull);

        const uint32_t sub1 = ctrl->compute_submit_calls;
        at::Tensor cl = c.clone();
        TG_CHECK(ctrl->compute_submit_calls == sub1 + 1u);
        TG_CHECK(grt_context_last_submit_seq(ctx) == seq0 + 2ull);
        (void)cl;

        // Release deferred-free t1 while cat is still in flight -> must NOT be reused yet.
        const uint32_t f0 = ctrl->free_buf_calls;
        t1.reset();
        TG_CHECK(ctrl->free_buf_calls - f0 == 0u);
        at::Tensor t3 = at::empty({1024}, gaudi_i32_opts());
        TG_CHECK(reinterpret_cast<uint64_t>(t3.data_ptr()) != t1_addr);

        // Once hardware completes, t1 is promoted for reuse and then released by empty_cache.
        ctrl->hold_completions = 0;
        torch_gaudirt::synchronize_device(0);
        {
          at::Tensor t4 = at::empty({1024}, gaudi_i32_opts());
          TG_CHECK(reinterpret_cast<uint64_t>(t4.data_ptr()) == t1_addr);
        }
        torch_gaudirt::empty_cache(0);
        TG_CHECK(ctrl->free_buf_calls - f0 >= 1u);
      }
      torch_gaudirt::shutdown_all_contexts();
      uint32_t cs = 0u;
      TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
      TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
    }

    // 3c. Submit fault during real at::cat() -> allocator release does not free HBM early,
    //     and non-final shutdown_all_contexts + final close_v2 report faulted close cleanly.
    {
      api.reset();
      grt_context_t* ctx = nullptr;
      TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      torch_gaudirt::borrow_context(0, ctx);
      const uint32_t f0 = ctrl->free_buf_calls;
      {
        at::Tensor t1 = at::empty({1024}, gaudi_i32_opts());
        at::Tensor t2 = at::empty({1024}, gaudi_i32_opts());
        ctrl->hold_completions = 1;
        std::snprintf(ctrl->submit_filter, sizeof(ctrl->submit_filter), "compute");
        ctrl->fail_submit_after = 1;  // slice 0 submits, slice 1 faults
        bool caught = false;
        try {
          (void)at::cat({t1, t2}, 0);
        } catch (...) {
          caught = true;
        }
        TG_CHECK(caught);
        TG_CHECK(ctrl->free_buf_calls - f0 == 0u);
      }
      TG_CHECK(ctrl->free_buf_calls - f0 == 0u);
      torch_gaudirt::shutdown_all_contexts();
      TG_CHECK(ctrl->close_ok_calls == 0u);
      TG_CHECK(ctrl->free_buf_calls - f0 == 0u);
      uint32_t cs = 0u;
      TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_ERR_RUNTIME);
      TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_AFTER_FAULT);
      TG_CHECK(ctrl->close_ok_calls == 1u);
    }
  }
  std::printf("  PASS [3]: Real ATen resize_/clone/cat + GaudiCachingAllocator release/empty_cache/reuse/fault\n");

  // =========================================================================
  // 4. Legacy torch_gaudirt::track_op ABI symbol remains exported & functional.
  // =========================================================================
  {
    api.reset();
    grt_context_t* ctx = nullptr;
    TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
    grt_buffer_t *a = nullptr, *b = nullptr;
    TG_CHECK(grt_buffer_alloc(ctx, 4096u, &a) == GRT_OK);
    TG_CHECK(grt_buffer_alloc(ctx, 4096u, &b) == GRT_OK);
    const grt_addr_t sa{grt_buffer_addr(a), 0ull, 0u, 0ll};
    const grt_addr_t da{grt_buffer_addr(b), 0ull, 0u, 0ll};
    ctrl->hold_completions = 1;
    grt_context_lock(ctx);
    TG_CHECK(grt_stream_edma_copy(ctx, da, sa, 4096u) == GRT_OK);
    torch_gaudirt::track_op(ctx, {{sa, 4096u}}, {{da, 4096u}});
    grt_context_unlock(ctx);
    const uint32_t f0 = ctrl->free_buf_calls;
    grt_buffer_free(a);
    grt_buffer_free(b);
    TG_CHECK(ctrl->free_buf_calls - f0 == 0u);
    ctrl->hold_completions = 0;
    TG_CHECK(grt_context_sync(ctx) == GRT_OK);
    TG_CHECK(ctrl->free_buf_calls - f0 == 2u);
    TG_CHECK(grt_context_close(ctx) == GRT_OK);
  }
  std::printf("  PASS [4]: Legacy torch_gaudirt::track_op ABI symbol preserved\n");

  std::printf("=== TEST 00 PREPARED OP FAULT (TORCH-GAUDIRT) PASSED ===\n");
  return 0;
}
