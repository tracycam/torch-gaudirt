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
    {
      torch_gaudirt::PreparedOpScope op(ctx, {{sa, 4096u}}, {{da, 4096u}});
      TG_CHECK(grt_stream_edma_copy(ctx, da, sa, 4096u) == GRT_OK);
      op.commit();
    }
    TG_CHECK(grt_capture_record_sram_bytes(ctx, 256u) == GRT_ERR_INVALID_ARG);
    const uint32_t f0 = ctrl->free_buf_calls;
    grt_buffer_free(a);
    grt_buffer_free(b);
    TG_CHECK(ctrl->free_buf_calls - f0 == 0u);
    ctrl->hold_completions = 0;
    TG_CHECK(grt_context_sync(ctx) == GRT_OK);
    TG_CHECK(ctrl->free_buf_calls - f0 == 2u);
    TG_CHECK(grt_context_close_v2(ctx, nullptr) == GRT_OK);
  }
  std::printf("  PASS [4]: PreparedOpScope + grt_capture_record_sram_bytes + close_v2\n");

  // =========================================================================
  // 5. Capture-time & graph-pool allocator release OOM / zero-alloc regressions.
  // =========================================================================
  {
    auto emit_dummy_copy = [&](grt_context_t* ctx, const at::Tensor& src, const at::Tensor& dst) {
      const grt_addr_t sa{reinterpret_cast<uint64_t>(src.data_ptr()), 0ull, 0u, 0ll};
      const grt_addr_t da{reinterpret_cast<uint64_t>(dst.data_ptr()), 0ull, 0u, 0ll};
      PreparedOpScope op(ctx, {{sa, 4096u}}, {{da, 4096u}});
      check_grt(grt_stream_edma_copy(ctx, da, sa, 4096u), "grt_stream_edma_copy");
      op.commit();
    };

    // 5a. In-capture graph-pool tensor (pre=0) and 5b. unreferenced pre-capture tensor (pre=1)
    //     across both normal grt_capture_end + grt_graph_destroy and grt_capture_abort.
    for (int pre = 0; pre <= 1; ++pre) {
      for (int do_abort = 0; do_abort <= 1; ++do_abort) {
        for (int n = 0; n <= 4; ++n) {
          api.reset();
          grt_context_t* ctx = nullptr;
          TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
          torch_gaudirt::borrow_context(0, ctx);
          {
            at::Tensor src = at::empty({1024}, gaudi_i32_opts());  // 4 KiB
            at::Tensor dst = at::empty({1024}, gaudi_i32_opts());  // 4 KiB
            const uint64_t res_base = torch_gaudirt::memory_reserved(0);
            TG_CHECK(res_base >= 8192ull);

            at::Tensor t;
            uint64_t t_addr = 0ull;
            if (pre) {
              t = at::empty({256}, gaudi_i32_opts());  // 1 KiB
              t_addr = reinterpret_cast<uint64_t>(t.data_ptr());
            }

            TG_CHECK(grt_capture_begin(ctx) == GRT_OK);
            torch_gaudirt::begin_capture_mem_pool(0, 0ull);
            if (!pre) {
              t = at::empty({256}, gaudi_i32_opts());  // 1 KiB inside graph pool
              t_addr = reinterpret_cast<uint64_t>(t.data_ptr());
            }
            const uint32_t f_before_reset = ctrl->free_buf_calls;

            // Release under active AllocFaultScope: strictly zero host allocations.
            {
              AllocFaultScope af(n);
              t.reset();
              TG_CHECK(g_alloc_injected == 0);
            }
            TG_CHECK(ctrl->free_buf_calls == f_before_reset);
            TG_CHECK(torch_gaudirt::memory_allocated(0) <= torch_gaudirt::memory_reserved(0));

            // pre=0 MUST be reusable inside the graph pool; pre=1 MUST NOT be reused early.
            {
              at::Tensor probe = at::empty({256}, gaudi_i32_opts());
              const uint64_t p_addr = reinterpret_cast<uint64_t>(probe.data_ptr());
              if (!pre) {
                TG_CHECK(p_addr == t_addr);
              } else {
                TG_CHECK(p_addr != t_addr);
              }
              AllocFaultScope af(0);
              probe.reset();
              TG_CHECK(g_alloc_injected == 0);
            }

            // empty_cache during capture must not free graph-pool or capture-pinned blocks.
            const uint32_t f_mid = ctrl->free_buf_calls;
            torch_gaudirt::empty_cache(0);
            TG_CHECK(ctrl->free_buf_calls == f_mid);

            if (!do_abort) {
              emit_dummy_copy(ctx, src, dst);
              torch_gaudirt::end_capture_mem_pool(0);
              grt_graph_t* g = nullptr;
              TG_CHECK(grt_capture_end(ctx, &g) == GRT_OK);
              TG_CHECK(g != nullptr);

              // While `g` is live, neither `pre=0` (private graph pool) nor `pre=1` (pinned)
              // may be handed out to eager allocations or freed by empty_cache.
              {
                at::Tensor eager_probe = at::empty({256}, gaudi_i32_opts());
                TG_CHECK(reinterpret_cast<uint64_t>(eager_probe.data_ptr()) != t_addr);
              }
              const uint64_t res_while_live = torch_gaudirt::memory_reserved(0);
              TG_CHECK(torch_gaudirt::memory_allocated(0) <= res_while_live);
              torch_gaudirt::empty_cache(0);
              TG_CHECK(torch_gaudirt::memory_reserved(0) >= res_base + 1024ull);

              {
                AllocFaultScope af(n);
                grt_graph_destroy(g);
              }
            } else {
              torch_gaudirt::end_capture_mem_pool(0);
              {
                AllocFaultScope af(n);
                grt_capture_abort(ctx);
              }
            }

            src.reset();
            dst.reset();
            torch_gaudirt::synchronize_device(0);
            {
              AllocFaultScope af(0);
              torch_gaudirt::empty_cache(0);
              TG_CHECK(g_alloc_injected == 0);
            }
            TG_CHECK(torch_gaudirt::memory_allocated(0) == 0ull);
            TG_CHECK(torch_gaudirt::memory_reserved(0) == 0ull);
            TG_CHECK(ctrl->free_buf_calls > f_before_reset);
          }
          torch_gaudirt::shutdown_all_contexts();
          uint32_t cs = 0u;
          TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
          TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
        }
      }
    }

    // 5c. Pre-capture tensor referenced by a captured op (pin_count >= 1):
    //     reset mid-capture under OOM, then grt_graph_destroy / abort exercises release_pinned_block.
    for (int do_abort = 0; do_abort <= 1; ++do_abort) {
      for (int n = 0; n <= 4; ++n) {
        api.reset();
        grt_context_t* ctx = nullptr;
        TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
        torch_gaudirt::borrow_context(0, ctx);
        {
          at::Tensor src = at::empty({1024}, gaudi_i32_opts());  // 4 KiB
          at::Tensor dst = at::empty({1024}, gaudi_i32_opts());  // 4 KiB
          const uint64_t src_addr = reinterpret_cast<uint64_t>(src.data_ptr());
          TG_CHECK(grt_capture_begin(ctx) == GRT_OK);
          torch_gaudirt::begin_capture_mem_pool(0, 0ull);
          emit_dummy_copy(ctx, src, dst);
          const uint32_t f0 = ctrl->free_buf_calls;
          {
            AllocFaultScope af(0);
            src.reset();
            TG_CHECK(g_alloc_injected == 0);
          }
          TG_CHECK(ctrl->free_buf_calls == f0);
          {
            at::Tensor probe = at::empty({1024}, gaudi_i32_opts());
            TG_CHECK(reinterpret_cast<uint64_t>(probe.data_ptr()) != src_addr);
          }
          torch_gaudirt::end_capture_mem_pool(0);
          if (!do_abort) {
            grt_graph_t* g = nullptr;
            TG_CHECK(grt_capture_end(ctx, &g) == GRT_OK);
            torch_gaudirt::empty_cache(0);
            TG_CHECK(torch_gaudirt::memory_reserved(0) >= 8192ull);
            {
              AllocFaultScope af(n);
              grt_graph_destroy(g);
            }
          } else {
            {
              AllocFaultScope af(n);
              grt_capture_abort(ctx);
            }
          }
          dst.reset();
          torch_gaudirt::synchronize_device(0);
          torch_gaudirt::empty_cache(0);
          TG_CHECK(torch_gaudirt::memory_allocated(0) == 0ull);
          TG_CHECK(torch_gaudirt::memory_reserved(0) == 0ull);
        }
        torch_gaudirt::shutdown_all_contexts();
        uint32_t cs = 0u;
        TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
        TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
      }
    }

    // 5d. Repeated reclaim & shared graph_pool_handle across two captures.
    {
      api.reset();
      grt_context_t* ctx = nullptr;
      TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      torch_gaudirt::borrow_context(0, ctx);
      {
        at::Tensor src = at::empty({1024}, gaudi_i32_opts());
        at::Tensor dst = at::empty({1024}, gaudi_i32_opts());
        at::Tensor pre = at::empty({256}, gaudi_i32_opts());
        const uint64_t pre_addr = reinterpret_cast<uint64_t>(pre.data_ptr());
        const uint64_t pool_id = torch_gaudirt::create_graph_pool_handle();

        uint64_t scratch_addr = 0ull;
        grt_graph_t* g1 = nullptr;
        grt_graph_t* g2 = nullptr;

        TG_CHECK(grt_capture_begin(ctx) == GRT_OK);
        torch_gaudirt::begin_capture_mem_pool(0, pool_id);
        for (int iter = 0; iter < 4; ++iter) {
          at::Tensor tmp = at::empty({256}, gaudi_i32_opts());
          const uint64_t a = reinterpret_cast<uint64_t>(tmp.data_ptr());
          TG_CHECK(a != pre_addr);
          if (iter == 0) {
            scratch_addr = a;
          } else {
            TG_CHECK(a == scratch_addr);
          }
          AllocFaultScope af(0);
          tmp.reset();
          TG_CHECK(g_alloc_injected == 0);
        }
        {
          AllocFaultScope af(0);
          pre.reset();
          TG_CHECK(g_alloc_injected == 0);
        }
        emit_dummy_copy(ctx, src, dst);
        torch_gaudirt::end_capture_mem_pool(0);
        TG_CHECK(grt_capture_end(ctx, &g1) == GRT_OK);

        // Second capture sharing `pool_id` reuses `scratch_addr`, never `pre_addr`.
        TG_CHECK(grt_capture_begin(ctx) == GRT_OK);
        torch_gaudirt::begin_capture_mem_pool(0, pool_id);
        {
          at::Tensor tmp2 = at::empty({256}, gaudi_i32_opts());
          const uint64_t a2 = reinterpret_cast<uint64_t>(tmp2.data_ptr());
          TG_CHECK(a2 == scratch_addr);
          TG_CHECK(a2 != pre_addr);
          AllocFaultScope af(0);
          tmp2.reset();
          TG_CHECK(g_alloc_injected == 0);
        }
        emit_dummy_copy(ctx, src, dst);
        torch_gaudirt::end_capture_mem_pool(0);
        TG_CHECK(grt_capture_end(ctx, &g2) == GRT_OK);

        // Destroying g1 while g2 is alive keeps both `scratch_addr` and `pre_addr` pinned.
        {
          AllocFaultScope af(0);
          grt_graph_destroy(g1);
        }
        {
          at::Tensor probe = at::empty({256}, gaudi_i32_opts());
          const uint64_t pa = reinterpret_cast<uint64_t>(probe.data_ptr());
          TG_CHECK(pa != scratch_addr && pa != pre_addr);
        }
        torch_gaudirt::empty_cache(0);
        TG_CHECK(torch_gaudirt::memory_reserved(0) >= 8192ull + 2048ull);

        // Destroying g2 drains both to deferred_queue; subsequent allocations reclaim them.
        {
          AllocFaultScope af(0);
          grt_graph_destroy(g2);
        }
        torch_gaudirt::synchronize_device(0);
        {
          at::Tensor r1 = at::empty({256}, gaudi_i32_opts());
          at::Tensor r2 = at::empty({256}, gaudi_i32_opts());
          const uint64_t a1 = reinterpret_cast<uint64_t>(r1.data_ptr());
          const uint64_t a2 = reinterpret_cast<uint64_t>(r2.data_ptr());
          TG_CHECK((a1 == scratch_addr && a2 == pre_addr) ||
                   (a1 == pre_addr && a2 == scratch_addr));
        }
        src.reset();
        dst.reset();
        torch_gaudirt::empty_cache(0);
        TG_CHECK(torch_gaudirt::memory_allocated(0) == 0ull);
        TG_CHECK(torch_gaudirt::memory_reserved(0) == 0ull);
      }
      torch_gaudirt::shutdown_all_contexts();
      uint32_t cs = 0u;
      TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
      TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
    }

    // 5e. begin_capture_mem_pool OOM rollback, acquire_patch_pin OOM rollback,
    //     capture-without-mem-pool release OOM fallback, and allocate()-hit OOM rollback.
    for (int n = 0; n <= 5; ++n) {
      api.reset();
      grt_context_t* ctx = nullptr;
      TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      torch_gaudirt::borrow_context(0, ctx);
      {
        TG_CHECK(grt_capture_begin(ctx) == GRT_OK);
        bool threw = false;
        {
          AllocFaultScope af(n);
          try {
            torch_gaudirt::begin_capture_mem_pool(0, 0ull);
          } catch (...) {
            threw = true;
          }
        }
        if (!threw) {
          torch_gaudirt::end_capture_mem_pool(0);
        }
        grt_capture_abort(ctx);
        // Subsequent capture must still succeed cleanly even after a failed pool begin.
        TG_CHECK(grt_capture_begin(ctx) == GRT_OK);
        torch_gaudirt::begin_capture_mem_pool(0, 0ull);
        at::Tensor ok_t = at::empty({256}, gaudi_i32_opts());
        ok_t.reset();
        torch_gaudirt::end_capture_mem_pool(0);
        grt_capture_abort(ctx);
        torch_gaudirt::empty_cache(0);
        TG_CHECK(torch_gaudirt::memory_reserved(0) == 0ull);
      }
      torch_gaudirt::shutdown_all_contexts();
      uint32_t cs = 0u;
      TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
      TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
    }

    {
      api.reset();
      grt_context_t* ctx = nullptr;
      TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      torch_gaudirt::borrow_context(0, ctx);
      {
        // acquire_patch_pin OOM must restore pin_count so tensor release is not leaked.
        at::Tensor t = at::empty({256}, gaudi_i32_opts());
        const uint64_t addr = reinterpret_cast<uint64_t>(t.data_ptr());
        void* opaque = nullptr;
        grt_release_fn_t rel = nullptr;
        bool threw = false;
        {
          AllocFaultScope af(0);
          try {
            torch_gaudirt::acquire_patch_pin(0, addr, &opaque, &rel);
          } catch (const std::bad_alloc&) {
            threw = true;
          }
        }
        TG_CHECK(threw && opaque == nullptr && rel == nullptr);
        t.reset();
        TG_CHECK(torch_gaudirt::memory_allocated(0) == 0ull);

        // allocate()-hit OOM rollback must return the extracted block to ready_pool without leak.
        for (int n = 0; n <= 4; ++n) {
          AllocFaultScope af(n);
          try {
            at::Tensor hit = at::empty({256}, gaudi_i32_opts());
            (void)hit;
          } catch (const std::bad_alloc&) {
          }
        }
        TG_CHECK(torch_gaudirt::memory_allocated(0) == 0ull);
        torch_gaudirt::empty_cache(0);
        TG_CHECK(torch_gaudirt::memory_reserved(0) == 0ull);
      }
      torch_gaudirt::shutdown_all_contexts();
      uint32_t cs = 0u;
      TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
      TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
    }

    for (int n = 0; n <= 3; ++n) {
      api.reset();
      grt_context_t* ctx = nullptr;
      TG_CHECK(grt_context_create(kFakeMod, nullptr, nullptr, nullptr, &ctx) == GRT_OK);
      torch_gaudirt::borrow_context(0, ctx);
      {
        // Capture WITHOUT begin_capture_mem_pool: exercises sp_owner reuse and
        // grt_context_pin_external failure rollback without std::terminate.
        at::Tensor t = at::empty({256}, gaudi_i32_opts());
        TG_CHECK(grt_capture_begin(ctx) == GRT_OK);
        {
          AllocFaultScope af(n);
          t.reset();
        }
        grt_capture_abort(ctx);
        torch_gaudirt::empty_cache(0);
        TG_CHECK(torch_gaudirt::memory_allocated(0) == 0ull);
        TG_CHECK(torch_gaudirt::memory_reserved(0) == 0ull);
      }
      torch_gaudirt::shutdown_all_contexts();
      uint32_t cs = 0u;
      TG_CHECK(grt_context_close_v2(ctx, &cs) == GRT_OK);
      TG_CHECK(cs == GRT_CLOSE_STATE_CLOSED_CLEAN);
    }
  }
  std::printf("  PASS [5]: Capture/graph-pool release zero-alloc & OOM regressions\n");

  std::printf("=== TEST 00 PREPARED OP FAULT (TORCH-GAUDIRT) PASSED ===\n");
  return 0;
}
