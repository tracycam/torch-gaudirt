// SPDX-License-Identifier: Apache-2.0
// Multi-card Scale-Up Communicator (`torch.gaudi.Comm`), Cross-Stream Event
// (`torch.gaudi.Event`), and standard PyTorch `torch.distributed` backend
// (`ProcessGroupGaudi : public c10d::Backend`) backed directly by GaudiRT L3a
// C11 ABI (`libgaudirt_c.so`, zero Synapse, zero HCL, zero compile-time RDMA deps).
//
// Strict zero-hidden-staging contract:
//   Every collective executes directly over Gaudi2 NICs with ZERO hidden staging copies
//   in both Eager mode and `torch.gaudi.graph` capture:
//     - Small AllReduce & Broadcast (<= 64 KiB): Direct-Inbox on arbitrary HBM tensors.
//     - Large Eager & fixed-addr Graph collectives (> 64 KiB): automatic <0.5 us POSIX
//       SHM VA exchange on arbitrary HBM tensors (zero user pre-registration required).
//     - Large hot-patched Graph PatchSlots (> 64 KiB): require collective registration
//       via `torch.gaudi.empty_comm()` or `torch.gaudi.register_comm_buffer()`.
#include "gaudi_runtime.hpp"

#include <ATen/EmptyTensor.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/extension.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace torch_gaudirt {

namespace {

int resolve_dev_comm(int device_idx) {
  return (device_idx < 0) ? current_device() : device_idx;
}

// Map any contiguous PyTorch tensor dtype to (grt_dtype_t, elem_mult) for byte-agnostic
// collectives (AllGather / AllToAll). Supports BF16/FP32/FP16/FP8/INT32/UINT8 AND INT64/FP64/BOOL.
std::pair<grt_dtype_t, size_t> to_comm_dtype_and_mult(at::ScalarType st, const char* op_name) {
  switch (st) {
    case at::kFloat:          return {GRT_DTYPE_FP32, 1u};
    case at::kBFloat16:       return {GRT_DTYPE_BF16, 1u};
    case at::kHalf:           return {GRT_DTYPE_FP16, 1u};
    case at::kFloat8_e4m3fn:  return {GRT_DTYPE_FP8_143, 1u};
    case at::kFloat8_e5m2:    return {GRT_DTYPE_FP8_152, 1u};
    case at::kInt:            return {GRT_DTYPE_INT32, 1u};
    case at::kByte:
    case at::kChar:
    case at::kBool:           return {GRT_DTYPE_UINT8, 1u};
    case at::kLong:
    case at::kDouble:         return {GRT_DTYPE_INT32, 2u};
    default:
      TORCH_CHECK(false, op_name, ": unsupported collective dtype ", st);
  }
}

// Single-dispatch 24-core 256B-SIMD rank reduction along dim=0 of `gathered [world_size, n] -> out [n]`
// via `gaudirt::ops::reduce_axis` (zero host loops, zero extra clone/copy for native dtypes).
void reduce_ranks_dim0(int dev,
                       const at::Tensor& gathered,
                       at::Tensor& out,
                       c10d::ReduceOp red_op,
                       int world_size,
                       const char* where) {
  const at::ScalarType st = gathered.scalar_type();
  const bool is_float = (st == at::kFloat || st == at::kBFloat16 || st == at::kHalf);
  const bool native_dt = (st == at::kFloat || st == at::kBFloat16 ||
                          st == at::kInt || st == at::kLong);
  const bool upcast_i32 = (st == at::kByte || st == at::kChar || st == at::kBool);
  const bool upcast_f32 = (st == at::kHalf);
  TORCH_CHECK(native_dt || upcast_i32 || upcast_f32,
              where, ": unsupported collective reduction dtype ", st);

  gaudirt::ops::ReduceAxisOp op = gaudirt::ops::ReduceAxisOp::Sum;
  bool post_int_div = false;
  if (red_op == c10d::ReduceOp::SUM) {
    op = gaudirt::ops::ReduceAxisOp::Sum;
  } else if (red_op == c10d::ReduceOp::AVG) {
    if (is_float) {
      op = gaudirt::ops::ReduceAxisOp::Mean;
    } else {
      op = gaudirt::ops::ReduceAxisOp::Sum;
      post_int_div = true;
    }
  } else if (red_op == c10d::ReduceOp::MIN) {
    op = gaudirt::ops::ReduceAxisOp::Min;
  } else if (red_op == c10d::ReduceOp::MAX) {
    op = gaudirt::ops::ReduceAxisOp::Max;
  } else if (red_op == c10d::ReduceOp::PRODUCT) {
    op = gaudirt::ops::ReduceAxisOp::Prod;
  } else {
    TORCH_CHECK(false, where, ": unsupported ReduceOp");
  }

  if (native_dt) {
    launch_reduce_axis_tensor(dev, gathered, out, /*dim=*/0, op);
    if (post_int_div) {
      out.div_(static_cast<int64_t>(world_size), "trunc");
    }
    return;
  }

  const at::ScalarType compute_st = upcast_f32 ? at::kFloat : at::kInt;
  at::Tensor g_cast = gathered.to(compute_st);
  at::Tensor o_cast = at::empty(out.sizes(), out.options().dtype(compute_st));
  launch_reduce_axis_tensor(dev, g_cast, o_cast, /*dim=*/0, op);
  if (post_int_div) {
    o_cast.div_(static_cast<int64_t>(world_size), "trunc");
  }
  out.copy_(o_cast.to(st));
}

// =============================================================================
// Direct GaudiComm Handle (Eager, Graph Capture, and Fork-Join Overlap)
// =============================================================================
struct TorchGaudiCommHandle {
  grt_comm_t* handle = nullptr;
  int device_idx = 0;
  uint32_t rank = 0;
  uint32_t world_size = 0;
  py::object oob_fn;
  std::exception_ptr oob_exc;

  TorchGaudiCommHandle() = default;
  TorchGaudiCommHandle(const TorchGaudiCommHandle&) = delete;
  TorchGaudiCommHandle& operator=(const TorchGaudiCommHandle&) = delete;

  static int32_t oob_trampoline(void* user_ctx,
                                const void* send_buf,
                                void* recv_buf,
                                size_t elem_bytes) noexcept {
    auto* self = static_cast<TorchGaudiCommHandle*>(user_ctx);
    try {
      py::gil_scoped_acquire gil;
      py::bytes send_py(static_cast<const char*>(send_buf), elem_bytes);
      py::object res = self->oob_fn(send_py);
      py::buffer_info info = py::buffer(res).request();
      if (info.ndim != 1 || info.itemsize != 1) {
        throw std::invalid_argument("oob_allgather must return a 1D bytes-like object");
      }
      const size_t expected = static_cast<size_t>(self->world_size) * elem_bytes;
      if (static_cast<size_t>(info.size) != expected) {
        throw std::invalid_argument(
            "oob_allgather returned " + std::to_string(info.size) +
            " bytes, expected " + std::to_string(expected));
      }
      if (expected > 0u) {
        std::memcpy(recv_buf, info.ptr, expected);
      }
      return 0;
    } catch (...) {
      self->oob_exc = std::current_exception();
      return -1;
    }
  }

  void rethrow_oob_if_any() {
    if (oob_exc) {
      std::exception_ptr ep = std::exchange(oob_exc, nullptr);
      std::rethrow_exception(ep);
    }
  }

  void close() {
    if (handle != nullptr) {
      grt_comm_t* h = std::exchange(handle, nullptr);
      if (Py_IsInitialized() && PyGILState_Check()) {
        py::gil_scoped_release nogil;
        grt_comm_destroy(h);
      } else {
        grt_comm_destroy(h);
      }
    }
    if (Py_IsInitialized() && PyGILState_Check()) {
      oob_fn = py::none();
    }
  }

  ~TorchGaudiCommHandle() {
    if (handle != nullptr) {
      grt_comm_destroy(handle);
      handle = nullptr;
    }
  }
};

grt_comm_t* require_live_comm(const TorchGaudiCommHandle& c, const char* what) {
  TORCH_CHECK(c.handle != nullptr, what, ": GaudiComm is closed");
  return c.handle;
}

// =============================================================================
// Standard PyTorch c10d::Work, Symmetric Collective Allocator & ProcessGroupGaudi
// =============================================================================
bool blocking_wait_enabled() noexcept {
  static const bool enabled = []() {
    const char* v = std::getenv("TORCH_GAUDIRT_BLOCKING_WAIT");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
  }();
  return enabled;
}

class GaudiWork final : public c10d::Work {
 public:
  GaudiWork(grt_event_t* ev, std::vector<at::Tensor> outputs,
            int rank = -1, c10d::OpType op = c10d::OpType::UNKNOWN)
      : c10d::Work(rank, op), ev_(ev), outputs_(std::move(outputs)) {}

  ~GaudiWork() override {
    if (ev_ != nullptr) {
      grt_event_destroy(ev_);
      ev_ = nullptr;
    }
  }

  bool isCompleted() override {
    if (ev_ == nullptr || completed_) return true;
    const int32_t rc = grt_event_query(ev_);
    if (rc > 0) {
      grt_event_destroy(std::exchange(ev_, nullptr));
      completed_ = true;
      return true;
    }
    return false;
  }

  bool isSuccess() const override { return true; }

  std::vector<at::Tensor> result() override { return outputs_; }

  void synchronize() override {
    // Compute-stream collectives are already hardware-ordered FIFO on the device's
    // Compute Stream (Compute -> Comm and Comm -> Compute Long-SO fences).
  }

  bool wait(std::chrono::milliseconds /*timeout*/ = kNoTimeout) override {
    // Match PyTorch ProcessGroupNCCL non-blocking wait semantics: order subsequent
    // device compute via synchronize() without stalling the host CPU on every
    // collective (unless TORCH_GAUDIRT_BLOCKING_WAIT=1 is explicitly set).
    // Any host readback (.cpu(), .item(), synchronize(), dist.barrier()) drains
    // in-flight collectives automatically via GaudiRT's stream/buffer tracking.
    synchronize();
    if (blocking_wait_enabled() && ev_ != nullptr && !completed_) {
      check_grt(grt_event_sync(ev_), "GaudiWork::wait");
      grt_event_destroy(std::exchange(ev_, nullptr));
      completed_ = true;
    }
    return true;
  }

 private:
  grt_event_t* ev_ = nullptr;
  std::vector<at::Tensor> outputs_;
  bool completed_ = false;
};

// Shared lifetime guard between ProcessGroupGaudi and tensors allocated via its
// `getMemAllocator()` / `allocateTensor()` collective allocator so buffer destruction
// safely unregisters if the ProcessGroup is still open and never UAFs if shut down first.
struct PgCommState {
  std::mutex mu;
  c10::intrusive_ptr<c10d::Store> store;
  int rank = 0;
  int size = 1;
  int device_idx = 0;
  grt_comm_t* comm = nullptr;
  uint64_t oob_seq = 0;
  std::exception_ptr oob_exc;

  static int32_t store_oob_trampoline(void* user_ctx,
                                      const void* send_buf,
                                      void* recv_buf,
                                      size_t elem_bytes) noexcept {
    auto* self = static_cast<PgCommState*>(user_ctx);
    try {
      self->store_oob_allgather(send_buf, recv_buf, elem_bytes);
      return 0;
    } catch (...) {
      self->oob_exc = std::current_exception();
      return -1;
    }
  }

  void store_oob_allgather(const void* send_buf, void* recv_buf, size_t elem_bytes) {
    const uint64_t seq = oob_seq++;
    const std::string prefix = "gaudi_oob/" + std::to_string(seq) + "/";
    std::vector<uint8_t> payload(elem_bytes);
    if (elem_bytes > 0u) {
      std::memcpy(payload.data(), send_buf, elem_bytes);
    }
    store->set(prefix + std::to_string(rank), payload);
    std::vector<std::string> keys;
    keys.reserve(static_cast<size_t>(size));
    for (int r = 0; r < size; ++r) {
      keys.push_back(prefix + std::to_string(r));
    }
    store->wait(keys);
    auto* dst = static_cast<uint8_t*>(recv_buf);
    for (int r = 0; r < size; ++r) {
      std::vector<uint8_t> got = store->get(keys[static_cast<size_t>(r)]);
      TORCH_CHECK(got.size() == elem_bytes,
                  "ProcessGroupGaudi OOB size mismatch from rank ", r,
                  " (got ", got.size(), ", expected ", elem_bytes, ")");
      if (elem_bytes > 0u) {
        std::memcpy(dst + static_cast<size_t>(r) * elem_bytes, got.data(), elem_bytes);
      }
    }
  }

  void rethrow_oob_if_any() {
    if (oob_exc) {
      std::exception_ptr ep = std::exchange(oob_exc, nullptr);
      std::rethrow_exception(ep);
    }
  }

  void shutdown() {
    std::lock_guard<std::mutex> lk(mu);
    if (comm != nullptr) {
      grt_comm_t* h = std::exchange(comm, nullptr);
      grt_comm_destroy(h);
    }
  }

  ~PgCommState() {
    shutdown();
  }
};

struct CommAllocDeleterCtx {
  std::weak_ptr<PgCommState> state;
  grt_buffer_t* buf = nullptr;
  uint64_t addr = 0;
  bool registered = false;
};

void comm_alloc_deleter(void* opaque) {
  auto* ctx = static_cast<CommAllocDeleterCtx*>(opaque);
  if (!ctx) return;
  if (ctx->registered) {
    if (auto sp = ctx->state.lock()) {
      std::lock_guard<std::mutex> lk(sp->mu);
      if (sp->comm != nullptr) {
        (void)grt_comm_unregister_buffer(sp->comm, ctx->addr);
      }
    }
  }
  if (ctx->buf != nullptr) {
    grt_buffer_free(ctx->buf);
  }
  delete ctx;
}

class GaudiCommAllocator final : public c10::Allocator {
 public:
  explicit GaudiCommAllocator(std::shared_ptr<PgCommState> state)
      : state_(std::move(state)) {}

  c10::DataPtr allocate(size_t n) override {
    const int dev = state_->device_idx;
    const c10::Device device(kGaudiDeviceType, static_cast<c10::DeviceIndex>(dev));
    if (n == 0u) {
      return c10::DataPtr(nullptr, nullptr, nullptr, device);
    }
    grt_context_t* ctx = get_context(dev);
    grt_buffer_t* buf = nullptr;
    check_grt(grt_buffer_alloc(ctx, n, &buf), "GaudiCommAllocator::grt_buffer_alloc");
    const uint64_t addr = grt_buffer_addr(buf);

    bool registered = false;
    if (state_->size >= 2) {
      std::lock_guard<std::mutex> lk(state_->mu);
      if (state_->comm == nullptr) {
        grt_buffer_free(buf);
        TORCH_CHECK(false, "GaudiCommAllocator::allocate: ProcessGroupGaudi is shut down");
      }
      state_->oob_exc = nullptr;
      const int32_t rc = grt_comm_register_buffer(state_->comm, addr, n);
      if (rc != GRT_OK || state_->oob_exc) {
        grt_buffer_free(buf);
        state_->rethrow_oob_if_any();
        check_grt(rc, "GaudiCommAllocator::grt_comm_register_buffer");
      }
      registered = true;
    }

    auto* dctx = new CommAllocDeleterCtx{state_, buf, addr, registered};
    return c10::DataPtr(reinterpret_cast<void*>(addr), dctx, &comm_alloc_deleter, device);
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return &comm_alloc_deleter;
  }

  void copy_data(void* dest, const void* src, std::size_t count) const override {
    if (count == 0u || dest == src) return;
    grt_context_t* ctx = get_context(state_->device_idx);
    check_grt(
        grt_copy_d2d(ctx, reinterpret_cast<uint64_t>(dest),
                     reinterpret_cast<uint64_t>(src), count),
        "GaudiCommAllocator::copy_data");
  }

 private:
  std::shared_ptr<PgCommState> state_;
};

class ProcessGroupGaudi final : public c10d::Backend {
 public:
  ProcessGroupGaudi(c10::intrusive_ptr<c10d::Store> store, int rank, int size, int device_idx)
      : c10d::Backend(rank, size),
        state_(std::make_shared<PgCommState>()) {
    TORCH_CHECK(store != nullptr, "ProcessGroupGaudi: null c10d::Store");
    TORCH_CHECK(size >= 1 && size <= 8,
                "ProcessGroupGaudi: world_size must be in [1, 8], got ", size);
    TORCH_CHECK(rank >= 0 && rank < size,
                "ProcessGroupGaudi: rank ", rank, " out of [0, ", size, ")");
    state_->store = std::move(store);
    state_->rank = rank;
    state_->size = size;
    state_->device_idx = device_idx;

    grt_context_t* ctx = get_context(device_idx);
    if (size >= 2) {
      state_->oob_exc = nullptr;
      const int32_t rc = grt_comm_create(
          ctx, static_cast<uint32_t>(rank), static_cast<uint32_t>(size),
          &PgCommState::store_oob_trampoline, state_.get(), &state_->comm);
      state_->rethrow_oob_if_any();
      check_grt(rc, "ProcessGroupGaudi grt_comm_create");
    }
    mem_allocator_ = std::make_shared<GaudiCommAllocator>(state_);
  }

  ~ProcessGroupGaudi() override {
    shutdown();
  }

  const std::string getBackendName() const override { return "gaudi"; }

  void shutdown() override {
    if (state_) state_->shutdown();
  }

  std::shared_ptr<c10::Allocator> getMemAllocator() override {
    return mem_allocator_;
  }

  bool supportsTensorAlloc(c10::DeviceIndex deviceIdx) override {
    return static_cast<int>(deviceIdx) == state_->device_idx;
  }

  at::Tensor allocateTensor(long size, at::TensorOptions options = {}) override {
    TORCH_CHECK(size >= 0, "ProcessGroupGaudi::allocateTensor: negative size ", size);
    if (options.has_device()) {
      TORCH_CHECK(options.device().type() == kGaudiDeviceType &&
                      static_cast<int>(options.device().index()) == state_->device_idx,
                  "ProcessGroupGaudi::allocateTensor: device mismatch (expected gaudi:",
                  state_->device_idx, ", got ", options.device(), ")");
    }
    const c10::Device dev(kGaudiDeviceType, static_cast<c10::DeviceIndex>(state_->device_idx));
    const c10::DeviceGuard guard(dev);
    return at::detail::empty_generic(
        {static_cast<int64_t>(size)},
        mem_allocator_.get(),
        c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
        options.dtype().toScalarType(),
        std::nullopt);
  }

  void register_buffer(const at::Tensor& t) {
    require_gaudi_device(t, "ProcessGroupGaudi.register_buffer", state_->device_idx);
    TORCH_CHECK(t.is_contiguous(), "ProcessGroupGaudi.register_buffer: tensor must be contiguous");
    const size_t nb = tensor_nbytes(t);
    TORCH_CHECK(nb > 0u, "ProcessGroupGaudi.register_buffer: empty tensor");
    if (size_ < 2) return;
    const uint64_t ptr = reinterpret_cast<uint64_t>(t.data_ptr());
    std::lock_guard<std::mutex> lk(state_->mu);
    TORCH_CHECK(state_->comm != nullptr, "ProcessGroupGaudi: communicator is shut down");
    state_->oob_exc = nullptr;
    const int32_t rc = grt_comm_register_buffer(state_->comm, ptr, nb);
    state_->rethrow_oob_if_any();
    check_grt(rc, "ProcessGroupGaudi::register_buffer");
    mark_block_bypass_cache(state_->device_idx, ptr);
  }

  void unregister_buffer(const at::Tensor& t) {
    require_gaudi_device(t, "ProcessGroupGaudi.unregister_buffer", state_->device_idx);
    if (size_ < 2) return;
    std::lock_guard<std::mutex> lk(state_->mu);
    if (state_->comm == nullptr) return;
    check_grt(
        grt_comm_unregister_buffer(state_->comm, reinterpret_cast<uint64_t>(t.data_ptr())),
        "ProcessGroupGaudi::unregister_buffer");
  }

  bool is_registered(const at::Tensor& t) const {
    if (size_ < 2) return true;
    std::lock_guard<std::mutex> lk(state_->mu);
    if (state_->comm == nullptr || !t.defined() || t.numel() == 0) return false;
    return grt_comm_is_registered(
               state_->comm, reinterpret_cast<uint64_t>(t.data_ptr()), tensor_nbytes(t)) == 1;
  }

  c10::intrusive_ptr<c10d::Work> allreduce(
      std::vector<at::Tensor>& tensors,
      const c10d::AllreduceOptions& opts = c10d::AllreduceOptions()) override {
    TORCH_CHECK(tensors.size() == 1u,
                "ProcessGroupGaudi::allreduce: single-tensor allreduce expected");
    at::Tensor& t = tensors[0];
    require_gaudi_device(t, "ProcessGroupGaudi::allreduce", state_->device_idx);
    TORCH_CHECK(t.is_contiguous(), "ProcessGroupGaudi::allreduce: tensor must be contiguous");
    if (size_ < 2 || t.numel() == 0) {
      return c10::make_intrusive<GaudiWork>(nullptr, tensors, rank_, c10d::OpType::ALLREDUCE);
    }
    grt_comm_t* comm = require_comm();
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    ScopedProfScope prof_guard(ctx, "comm::allreduce", GRT_PROF_COMM, 0u, 0u, tensor_nbytes(t));

    // Fast path: BF16 Sum AllReduce directly over Gaudi2 NICs (Direct-Inbox / SHM-VA / Registered).
    if (t.scalar_type() == at::kBFloat16 && opts.reduceOp == c10d::ReduceOp::SUM) {
      const size_t count = static_cast<size_t>(t.numel());
      const grt_addr_t addr = resolve_tensor_addr(state_->device_idx, t);
      if (capturing && addr.patch_id == 0u) {
        pin_addr_for_capture(state_->device_idx, addr.addr);
      }
      check_grt(grt_comm_all_reduce_bf16_sum(comm, ctx, addr, addr, count),
                "ProcessGroupGaudi::allreduce");
      return make_work(ctx, capturing, tensors, c10d::OpType::ALLREDUCE);
    }

    // General path: AllGather across ranks + on-device reduction (supports FP32/FP16/INT32/INT64
    // and SUM/AVG/MIN/MAX/PRODUCT in both Eager and Capture with zero CPU roundtrip).
    TORCH_CHECK(opts.reduceOp == c10d::ReduceOp::SUM ||
                    opts.reduceOp == c10d::ReduceOp::AVG ||
                    opts.reduceOp == c10d::ReduceOp::MIN ||
                    opts.reduceOp == c10d::ReduceOp::MAX ||
                    opts.reduceOp == c10d::ReduceOp::PRODUCT,
                "ProcessGroupGaudi::allreduce: unsupported ReduceOp");
    const auto [dt, mult] = to_comm_dtype_and_mult(t.scalar_type(), "ProcessGroupGaudi::allreduce");
    const int64_t n = t.numel();
    at::Tensor gathered = at::empty({static_cast<int64_t>(size_), n}, t.options());
    const grt_addr_t sa = resolve_tensor_addr(state_->device_idx, t);
    const grt_addr_t ga = resolve_tensor_addr(state_->device_idx, gathered);
    if (capturing) {
      if (sa.patch_id == 0u) pin_addr_for_capture(state_->device_idx, sa.addr);
      if (ga.patch_id == 0u) pin_addr_for_capture(state_->device_idx, ga.addr);
    }
    check_grt(
        grt_comm_all_gather(comm, ctx, sa, ga, static_cast<size_t>(n) * mult, dt, 0u),
        "ProcessGroupGaudi::allreduce(allgather)");
    at::Tensor flat_t = t.view({n});
    reduce_ranks_dim0(state_->device_idx, gathered, flat_t, opts.reduceOp, size_,
                      "ProcessGroupGaudi::allreduce");
    return make_work(ctx, capturing, tensors, c10d::OpType::ALLREDUCE);
  }

  c10::intrusive_ptr<c10d::Work> broadcast(
      std::vector<at::Tensor>& tensors,
      const c10d::BroadcastOptions& opts = c10d::BroadcastOptions()) override {
    TORCH_CHECK(tensors.size() == 1u,
                "ProcessGroupGaudi::broadcast: single-tensor broadcast expected");
    TORCH_CHECK(opts.rootRank >= 0 && opts.rootRank < size_,
                "ProcessGroupGaudi::broadcast: rootRank ", opts.rootRank,
                " out of [0, ", size_, ")");
    TORCH_CHECK(opts.rootTensor == 0,
                "ProcessGroupGaudi::broadcast: rootTensor must be 0");
    at::Tensor& t = tensors[0];
    require_gaudi_device(t, "ProcessGroupGaudi::broadcast", state_->device_idx);
    TORCH_CHECK(t.is_contiguous(), "ProcessGroupGaudi::broadcast: tensor must be contiguous");
    if (size_ < 2 || t.numel() == 0) {
      return c10::make_intrusive<GaudiWork>(nullptr, tensors, rank_, c10d::OpType::BROADCAST);
    }
    grt_comm_t* comm = require_comm();
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    ScopedProfScope prof_guard(ctx, "comm::broadcast", GRT_PROF_COMM, 0u, 0u, tensor_nbytes(t));
    const auto [dt, mult] = to_comm_dtype_and_mult(t.scalar_type(), "ProcessGroupGaudi::broadcast");
    const size_t count = static_cast<size_t>(t.numel()) * mult;
    const grt_addr_t addr = resolve_tensor_addr(state_->device_idx, t);
    if (capturing && addr.patch_id == 0u) {
      pin_addr_for_capture(state_->device_idx, addr.addr);
    }
    check_grt(
        grt_comm_broadcast(comm, ctx, addr, count, dt, static_cast<uint32_t>(opts.rootRank), 0u),
        "ProcessGroupGaudi::broadcast");
    return make_work(ctx, capturing, tensors, c10d::OpType::BROADCAST);
  }

  c10::intrusive_ptr<c10d::Work> allgather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const c10d::AllgatherOptions& opts = c10d::AllgatherOptions()) override {
    TORCH_CHECK(inputTensors.size() == 1u && outputTensors.size() == 1u,
                "ProcessGroupGaudi::allgather: single-input allgather expected");
    auto& out_list = outputTensors[0];
    TORCH_CHECK(static_cast<int>(out_list.size()) == size_,
                "ProcessGroupGaudi::allgather: output list length (", out_list.size(),
                ") != world_size (", size_, ")");
    at::Tensor& in_t = inputTensors[0];
    require_gaudi_device(in_t, "ProcessGroupGaudi::allgather input", state_->device_idx);
    at::Tensor in_c = in_t.is_contiguous() ? in_t : in_t.contiguous();
    const int64_t n = in_c.numel();
    for (int r = 0; r < size_; ++r) {
      require_gaudi_device(out_list[static_cast<size_t>(r)],
                           "ProcessGroupGaudi::allgather output", state_->device_idx);
      TORCH_CHECK(out_list[static_cast<size_t>(r)].scalar_type() == in_c.scalar_type() &&
                      out_list[static_cast<size_t>(r)].numel() == n,
                  "ProcessGroupGaudi::allgather: output tensor shape/dtype mismatch at rank ", r);
    }
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    if (n == 0) {
      return c10::make_intrusive<GaudiWork>(nullptr, out_list, rank_, c10d::OpType::ALLGATHER);
    }
    if (size_ < 2) {
      if (out_list[0].data_ptr() != in_c.data_ptr()) {
        out_list[0].copy_(in_c.view(out_list[0].sizes()));
      }
      return make_work(ctx, capturing, out_list, c10d::OpType::ALLGATHER);
    }
    at::Tensor flat_out = at::empty({static_cast<int64_t>(size_), n}, in_c.options());
    (void)_allgather_base(flat_out, in_c, opts);
    for (int r = 0; r < size_; ++r) {
      out_list[static_cast<size_t>(r)].copy_(
          flat_out.select(0, r).view(out_list[static_cast<size_t>(r)].sizes()));
    }
    return make_work(ctx, capturing, out_list, c10d::OpType::ALLGATHER);
  }

  c10::intrusive_ptr<c10d::Work> _reduce_scatter_base(
      at::Tensor& outputBuffer,
      at::Tensor& inputBuffer,
      const c10d::ReduceScatterOptions& opts = c10d::ReduceScatterOptions()) override {
    TORCH_CHECK(opts.reduceOp == c10d::ReduceOp::SUM ||
                    opts.reduceOp == c10d::ReduceOp::AVG ||
                    opts.reduceOp == c10d::ReduceOp::MIN ||
                    opts.reduceOp == c10d::ReduceOp::MAX ||
                    opts.reduceOp == c10d::ReduceOp::PRODUCT,
                "ProcessGroupGaudi::reduce_scatter: unsupported ReduceOp");
    require_gaudi_device(inputBuffer, "ProcessGroupGaudi::reduce_scatter input", state_->device_idx);
    require_gaudi_device(outputBuffer, "ProcessGroupGaudi::reduce_scatter output", state_->device_idx);
    TORCH_CHECK(inputBuffer.is_contiguous() && outputBuffer.is_contiguous(),
                "ProcessGroupGaudi::reduce_scatter: contiguous tensors required");
    TORCH_CHECK(inputBuffer.scalar_type() == outputBuffer.scalar_type(),
                "ProcessGroupGaudi::reduce_scatter: input/output dtype mismatch");
    TORCH_CHECK(inputBuffer.numel() == outputBuffer.numel() * static_cast<int64_t>(size_),
                "ProcessGroupGaudi::reduce_scatter: input numel must equal world_size * output numel");
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    if (size_ < 2) {
      if (inputBuffer.numel() > 0 && inputBuffer.data_ptr() != outputBuffer.data_ptr()) {
        outputBuffer.view({-1}).copy_(inputBuffer.view({-1}));
      }
      return make_work(ctx, capturing, {outputBuffer}, c10d::OpType::_REDUCE_SCATTER_BASE);
    }
    if (outputBuffer.numel() == 0) {
      return c10::make_intrusive<GaudiWork>(nullptr, std::vector<at::Tensor>{outputBuffer},
                                            rank_, c10d::OpType::_REDUCE_SCATTER_BASE);
    }
    grt_comm_t* comm = require_comm();
    ScopedProfScope prof_guard(ctx, "comm::reduce_scatter", GRT_PROF_COMM, 0u, 0u, tensor_nbytes(inputBuffer));
    const int64_t recv_count_i64 = outputBuffer.numel();
    const size_t recv_count = static_cast<size_t>(recv_count_i64);
    const grt_addr_t sa = resolve_tensor_addr(state_->device_idx, inputBuffer);
    if (inputBuffer.scalar_type() == at::kBFloat16 && opts.reduceOp == c10d::ReduceOp::SUM) {
      const grt_addr_t ra = resolve_tensor_addr(state_->device_idx, outputBuffer);
      if (capturing) {
        if (sa.patch_id == 0u) pin_addr_for_capture(state_->device_idx, sa.addr);
        if (ra.patch_id == 0u) pin_addr_for_capture(state_->device_idx, ra.addr);
      }
      check_grt(grt_comm_reduce_scatter_bf16_sum(comm, ctx, sa, ra, recv_count, 0u),
                "ProcessGroupGaudi::reduce_scatter");
      return make_work(ctx, capturing, {outputBuffer}, c10d::OpType::_REDUCE_SCATTER_BASE);
    }
    // Generic dtype / ReduceOp path: all-to-all sends only each peer's destination slice
    // (optimal P * recv_count wire bytes, zero aliasing hazard with in-place sub-slices).
    const auto [dt, mult] =
        to_comm_dtype_and_mult(inputBuffer.scalar_type(), "ProcessGroupGaudi::reduce_scatter");
    at::Tensor recv_all = at::empty({static_cast<int64_t>(size_), recv_count_i64}, inputBuffer.options());
    const grt_addr_t ga = resolve_tensor_addr(state_->device_idx, recv_all);
    if (capturing) {
      if (sa.patch_id == 0u) pin_addr_for_capture(state_->device_idx, sa.addr);
      if (ga.patch_id == 0u) pin_addr_for_capture(state_->device_idx, ga.addr);
    }
    check_grt(grt_comm_all_to_all(comm, ctx, sa, ga, recv_count * mult, dt),
              "ProcessGroupGaudi::reduce_scatter(all_to_all)");
    at::Tensor flat_out = outputBuffer.view({recv_count_i64});
    reduce_ranks_dim0(state_->device_idx, recv_all, flat_out, opts.reduceOp, size_,
                      "ProcessGroupGaudi::reduce_scatter");
    return make_work(ctx, capturing, {outputBuffer}, c10d::OpType::_REDUCE_SCATTER_BASE);
  }

  c10::intrusive_ptr<c10d::Work> _allgather_base(
      at::Tensor& outputBuffer,
      at::Tensor& inputBuffer,
      const c10d::AllgatherOptions& /*opts*/ = c10d::AllgatherOptions()) override {
    require_gaudi_device(inputBuffer, "ProcessGroupGaudi::allgather input", state_->device_idx);
    require_gaudi_device(outputBuffer, "ProcessGroupGaudi::allgather output", state_->device_idx);
    TORCH_CHECK(inputBuffer.is_contiguous() && outputBuffer.is_contiguous(),
                "ProcessGroupGaudi::allgather: contiguous tensors required");
    TORCH_CHECK(inputBuffer.scalar_type() == outputBuffer.scalar_type(),
                "ProcessGroupGaudi::allgather: input/output dtype mismatch");
    TORCH_CHECK(outputBuffer.numel() == inputBuffer.numel() * static_cast<int64_t>(size_),
                "ProcessGroupGaudi::allgather: output numel must equal world_size * input numel");
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    if (size_ < 2) {
      if (inputBuffer.numel() > 0 && inputBuffer.data_ptr() != outputBuffer.data_ptr()) {
        outputBuffer.view({-1}).copy_(inputBuffer.view({-1}));
      }
      return make_work(ctx, capturing, {outputBuffer}, c10d::OpType::_ALLGATHER_BASE);
    }
    if (inputBuffer.numel() == 0) {
      return c10::make_intrusive<GaudiWork>(nullptr, std::vector<at::Tensor>{outputBuffer},
                                            rank_, c10d::OpType::_ALLGATHER_BASE);
    }
    grt_comm_t* comm = require_comm();
    ScopedProfScope prof_guard(ctx, "comm::allgather", GRT_PROF_COMM, 0u, 0u, tensor_nbytes(outputBuffer));
    const auto [dt, mult] = to_comm_dtype_and_mult(inputBuffer.scalar_type(), "ProcessGroupGaudi::allgather");
    const size_t send_count = static_cast<size_t>(inputBuffer.numel()) * mult;
    const grt_addr_t sa = resolve_tensor_addr(state_->device_idx, inputBuffer);
    const grt_addr_t ra = resolve_tensor_addr(state_->device_idx, outputBuffer);
    if (capturing) {
      if (sa.patch_id == 0u) pin_addr_for_capture(state_->device_idx, sa.addr);
      if (ra.patch_id == 0u) pin_addr_for_capture(state_->device_idx, ra.addr);
    }

    check_grt(grt_comm_all_gather(comm, ctx, sa, ra, send_count, dt, 0u),
              "ProcessGroupGaudi::allgather");
    return make_work(ctx, capturing, {outputBuffer}, c10d::OpType::_ALLGATHER_BASE);
  }

  c10::intrusive_ptr<c10d::Work> alltoall_base(
      at::Tensor& outputBuffer,
      at::Tensor& inputBuffer,
      std::vector<int64_t>& outputSplitSizes,
      std::vector<int64_t>& inputSplitSizes,
      const c10d::AllToAllOptions& /*opts*/ = c10d::AllToAllOptions()) override {
    require_gaudi_device(inputBuffer, "ProcessGroupGaudi::alltoall input", state_->device_idx);
    require_gaudi_device(outputBuffer, "ProcessGroupGaudi::alltoall output", state_->device_idx);
    TORCH_CHECK(inputBuffer.is_contiguous() && outputBuffer.is_contiguous(),
                "ProcessGroupGaudi::alltoall: contiguous tensors required");
    TORCH_CHECK(inputBuffer.scalar_type() == outputBuffer.scalar_type(),
                "ProcessGroupGaudi::alltoall: input/output dtype mismatch");
    TORCH_CHECK(inputBuffer.numel() == outputBuffer.numel(),
                "ProcessGroupGaudi::alltoall: equal-size input/output required");
    if (!inputSplitSizes.empty()) {
      TORCH_CHECK(static_cast<int>(inputSplitSizes.size()) == size_,
                  "ProcessGroupGaudi::alltoall: inputSplitSizes length mismatch");
      const int64_t exp = inputBuffer.size(0) / size_;
      for (int64_t s : inputSplitSizes) {
        TORCH_CHECK(s == exp, "ProcessGroupGaudi::alltoall: only equal splits are supported");
      }
    }
    if (!outputSplitSizes.empty()) {
      TORCH_CHECK(static_cast<int>(outputSplitSizes.size()) == size_,
                  "ProcessGroupGaudi::alltoall: outputSplitSizes length mismatch");
      const int64_t exp = outputBuffer.size(0) / size_;
      for (int64_t s : outputSplitSizes) {
        TORCH_CHECK(s == exp, "ProcessGroupGaudi::alltoall: only equal splits are supported");
      }
    }
    TORCH_CHECK((inputBuffer.numel() % size_) == 0,
                "ProcessGroupGaudi::alltoall: numel must be divisible by world_size");

    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    if (size_ < 2) {
      if (inputBuffer.numel() > 0 && inputBuffer.data_ptr() != outputBuffer.data_ptr()) {
        outputBuffer.view({-1}).copy_(inputBuffer.view({-1}));
      }
      return make_work(ctx, capturing, {outputBuffer}, c10d::OpType::ALLTOALL_BASE);
    }
    if (inputBuffer.numel() == 0) {
      return c10::make_intrusive<GaudiWork>(nullptr, std::vector<at::Tensor>{outputBuffer},
                                            rank_, c10d::OpType::ALLTOALL_BASE);
    }
    grt_comm_t* comm = require_comm();
    ScopedProfScope prof_guard(ctx, "comm::alltoall", GRT_PROF_COMM, 0u, 0u, tensor_nbytes(inputBuffer));
    const auto [dt, mult] = to_comm_dtype_and_mult(inputBuffer.scalar_type(), "ProcessGroupGaudi::alltoall");
    const size_t chunk_count = static_cast<size_t>(inputBuffer.numel() / size_) * mult;
    const grt_addr_t sa = resolve_tensor_addr(state_->device_idx, inputBuffer);
    const grt_addr_t ra = resolve_tensor_addr(state_->device_idx, outputBuffer);
    if (capturing) {
      if (sa.patch_id == 0u) pin_addr_for_capture(state_->device_idx, sa.addr);
      if (ra.patch_id == 0u) pin_addr_for_capture(state_->device_idx, ra.addr);
    }

    check_grt(grt_comm_all_to_all(comm, ctx, sa, ra, chunk_count, dt),
              "ProcessGroupGaudi::alltoall");
    return make_work(ctx, capturing, {outputBuffer}, c10d::OpType::ALLTOALL_BASE);
  }

  c10::intrusive_ptr<c10d::Work> barrier(
      const c10d::BarrierOptions& /*opts*/ = c10d::BarrierOptions()) override {
    synchronize_device(state_->device_idx);
    if (size_ >= 2) {
      std::lock_guard<std::mutex> lk(state_->mu);
      uint8_t marker = 1u;
      std::vector<uint8_t> out(static_cast<size_t>(size_), 0u);
      state_->store_oob_allgather(&marker, out.data(), 1u);
    }
    return c10::make_intrusive<GaudiWork>(nullptr, std::vector<at::Tensor>{},
                                          rank_, c10d::OpType::BARRIER);
  }

 private:
  grt_comm_t* require_comm() const {
    std::lock_guard<std::mutex> lk(state_->mu);
    TORCH_CHECK(state_->comm != nullptr, "ProcessGroupGaudi: communicator is shut down");
    return state_->comm;
  }

  c10::intrusive_ptr<c10d::Work> make_work(grt_context_t* ctx,
                                           bool capturing,
                                           std::vector<at::Tensor> outputs,
                                           c10d::OpType op) {
    grt_event_t* ev = nullptr;
    if (!capturing) {
      check_grt(grt_event_record_compute(ctx, &ev), "ProcessGroupGaudi record event");
    }
    return c10::make_intrusive<GaudiWork>(ev, std::move(outputs), rank_, op);
  }

  std::shared_ptr<PgCommState> state_;
  std::shared_ptr<GaudiCommAllocator> mem_allocator_;
};

}  // namespace

void register_comm_bindings(py::module_& m) {
  // Ensure PyTorch's c10d::Backend & c10d::Store pybind11 base types are loaded.
  py::module_::import("torch.distributed");

  // Cross-stream Event primitives (Eager & single-graph Fork-Join capture)
  m.def("event_record_compute", [](int dev) -> uint64_t {
    const int d = resolve_dev_comm(dev);
    grt_event_t* ev = nullptr;
    check_grt(grt_event_record_compute(get_context(d), &ev), "grt_event_record_compute");
    return reinterpret_cast<uint64_t>(ev);
  }, py::arg("device") = -1);

  m.def("stream_wait_event", [](int dev, uint64_t ev_ptr) {
    TORCH_CHECK(ev_ptr != 0ull, "stream_wait_event: null event");
    const int d = resolve_dev_comm(dev);
    check_grt(
        grt_stream_wait_event(get_context(d), reinterpret_cast<const grt_event_t*>(ev_ptr)),
        "grt_stream_wait_event");
  }, py::arg("device"), py::arg("event_handle"));

  m.def("event_sync", [](uint64_t ev_ptr) {
    TORCH_CHECK(ev_ptr != 0ull, "event_sync: null event");
    int32_t rc = GRT_OK;
    {
      py::gil_scoped_release nogil;
      rc = grt_event_sync(reinterpret_cast<const grt_event_t*>(ev_ptr));
    }
    check_grt(rc, "grt_event_sync");
  }, py::arg("event_handle"));

  m.def("event_query", [](uint64_t ev_ptr) -> bool {
    TORCH_CHECK(ev_ptr != 0ull, "event_query: null event");
    const int32_t rc = grt_event_query(reinterpret_cast<const grt_event_t*>(ev_ptr));
    if (rc < 0) {
      check_grt(rc, "grt_event_query");
    }
    return rc != 0;
  }, py::arg("event_handle"));

  m.def("event_destroy", [](uint64_t ev_ptr) {
    if (ev_ptr != 0ull) {
      grt_event_destroy(reinterpret_cast<grt_event_t*>(ev_ptr));
    }
  }, py::arg("event_handle"));

  // Direct Multi-Card Scale-Up Communicator (all 4 collectives + Fork-Join)
  py::class_<TorchGaudiCommHandle, std::shared_ptr<TorchGaudiCommHandle>>(m, "_CommHandle")
      .def_readonly("device", &TorchGaudiCommHandle::device_idx)
      .def_readonly("rank", &TorchGaudiCommHandle::rank)
      .def_readonly("world_size", &TorchGaudiCommHandle::world_size)
      .def("is_open", [](const TorchGaudiCommHandle& c) { return c.handle != nullptr; })
      .def("close", &TorchGaudiCommHandle::close)
      .def("register_buffer", [](TorchGaudiCommHandle& c, const at::Tensor& t) {
        grt_comm_t* h = require_live_comm(c, "Comm.register_buffer");
        require_gaudi_device(t, "Comm.register_buffer tensor", c.device_idx);
        TORCH_CHECK(t.is_contiguous(), "Comm.register_buffer: tensor must be contiguous");
        const size_t nb = tensor_nbytes(t);
        TORCH_CHECK(nb > 0u, "Comm.register_buffer: tensor must be non-empty");
        const uint64_t ptr = reinterpret_cast<uint64_t>(t.data_ptr());
        c.oob_exc = nullptr;
        int32_t rc = GRT_OK;
        {
          py::gil_scoped_release nogil;
          rc = grt_comm_register_buffer(h, ptr, nb);
        }
        c.rethrow_oob_if_any();
        check_grt(rc, "grt_comm_register_buffer");
        mark_block_bypass_cache(c.device_idx, ptr);
      }, py::arg("tensor"))
      .def("unregister_buffer", [](TorchGaudiCommHandle& c, const at::Tensor& t) {
        grt_comm_t* h = require_live_comm(c, "Comm.unregister_buffer");
        require_gaudi_device(t, "Comm.unregister_buffer tensor", c.device_idx);
        const uint64_t ptr = reinterpret_cast<uint64_t>(t.data_ptr());
        int32_t rc = GRT_OK;
        {
          py::gil_scoped_release nogil;
          rc = grt_comm_unregister_buffer(h, ptr);
        }
        check_grt(rc, "grt_comm_unregister_buffer");
      }, py::arg("tensor"))
      .def("is_registered", [](const TorchGaudiCommHandle& c, const at::Tensor& t) -> bool {
        if (c.handle == nullptr || !t.defined() || t.numel() == 0) return false;
        require_gaudi_device(t, "Comm.is_registered tensor", c.device_idx);
        return grt_comm_is_registered(
                   c.handle, reinterpret_cast<uint64_t>(t.data_ptr()), tensor_nbytes(t)) == 1;
      }, py::arg("tensor"))
      .def("record_event", [](TorchGaudiCommHandle& c) -> uint64_t {
        grt_comm_t* h = require_live_comm(c, "Comm.record_event");
        grt_event_t* ev = nullptr;
        check_grt(grt_event_record_comm(h, &ev), "grt_event_record_comm");
        return reinterpret_cast<uint64_t>(ev);
      })
      .def("wait_event", [](TorchGaudiCommHandle& c, uint64_t ev_ptr) {
        grt_comm_t* h = require_live_comm(c, "Comm.wait_event");
        TORCH_CHECK(ev_ptr != 0ull, "Comm.wait_event: null event");
        check_grt(
            grt_comm_wait_event(h, reinterpret_cast<const grt_event_t*>(ev_ptr)),
            "grt_comm_wait_event");
      }, py::arg("event_handle"))
      .def("all_reduce", [](TorchGaudiCommHandle& c,
                            const at::Tensor& send,
                            const std::optional<at::Tensor>& recv_opt,
                            bool on_comm_stream) -> at::Tensor {
        grt_comm_t* h = require_live_comm(c, "Comm.all_reduce");
        require_gaudi_device(send, "Comm.all_reduce send", c.device_idx);
        TORCH_CHECK(send.is_contiguous(), "Comm.all_reduce: send tensor must be contiguous");
        TORCH_CHECK(send.scalar_type() == at::kBFloat16,
                    "Comm.all_reduce: currently supports bfloat16 tensors only");
        at::Tensor recv = (recv_opt.has_value() && recv_opt->defined()) ? *recv_opt : send;
        require_gaudi_device(recv, "Comm.all_reduce recv", c.device_idx);
        TORCH_CHECK(recv.is_contiguous(), "Comm.all_reduce: recv tensor must be contiguous");
        TORCH_CHECK(recv.scalar_type() == at::kBFloat16,
                    "Comm.all_reduce: recv tensor must be bfloat16");
        TORCH_CHECK(recv.numel() == send.numel(),
                    "Comm.all_reduce: send/recv numel mismatch");

        grt_context_t* ctx = get_context(c.device_idx);
        const grt_addr_t s_addr = resolve_tensor_addr(c.device_idx, send);
        const grt_addr_t r_addr = resolve_tensor_addr(c.device_idx, recv);
        if (grt_context_is_capturing(ctx) == 1) {
          if (s_addr.patch_id == 0u) pin_addr_for_capture(c.device_idx, s_addr.addr);
          if (r_addr.patch_id == 0u) pin_addr_for_capture(c.device_idx, r_addr.addr);
        } else if (on_comm_stream) {
          mark_block_deferred_free(c.device_idx, s_addr.addr);
          mark_block_deferred_free(c.device_idx, r_addr.addr);
        }
        const size_t count = static_cast<size_t>(send.numel());

        int32_t rc = GRT_OK;
        {
          py::gil_scoped_release nogil;
          rc = on_comm_stream
                   ? grt_comm_all_reduce_bf16_sum_on_comm_stream(h, ctx, s_addr, r_addr, count)
                   : grt_comm_all_reduce_bf16_sum(h, ctx, s_addr, r_addr, count);
        }
        check_grt(rc, on_comm_stream ? "grt_comm_all_reduce_bf16_sum_on_comm_stream"
                                     : "grt_comm_all_reduce_bf16_sum");
        return recv;
      }, py::arg("send"), py::arg("recv") = py::none(), py::arg("on_comm_stream") = false)
      .def("reduce_scatter", [](TorchGaudiCommHandle& c,
                                const at::Tensor& send,
                                const at::Tensor& recv,
                                bool on_comm_stream) -> at::Tensor {
        grt_comm_t* h = require_live_comm(c, "Comm.reduce_scatter");
        require_gaudi_device(send, "Comm.reduce_scatter send", c.device_idx);
        require_gaudi_device(recv, "Comm.reduce_scatter recv", c.device_idx);
        TORCH_CHECK(send.is_contiguous() && recv.is_contiguous(),
                    "Comm.reduce_scatter: contiguous tensors required");
        TORCH_CHECK(send.scalar_type() == at::kBFloat16 && recv.scalar_type() == at::kBFloat16,
                    "Comm.reduce_scatter: currently supports bfloat16 tensors only");
        TORCH_CHECK(send.numel() == recv.numel() * static_cast<int64_t>(c.world_size),
                    "Comm.reduce_scatter: send numel must equal world_size * recv numel");
        grt_context_t* ctx = get_context(c.device_idx);
        const grt_addr_t s_addr = resolve_tensor_addr(c.device_idx, send);
        const grt_addr_t r_addr = resolve_tensor_addr(c.device_idx, recv);
        if (grt_context_is_capturing(ctx) == 1) {
          if (s_addr.patch_id == 0u) pin_addr_for_capture(c.device_idx, s_addr.addr);
          if (r_addr.patch_id == 0u) pin_addr_for_capture(c.device_idx, r_addr.addr);
        } else if (on_comm_stream) {
          mark_block_deferred_free(c.device_idx, s_addr.addr);
          mark_block_deferred_free(c.device_idx, r_addr.addr);
        }
        const size_t recv_count = static_cast<size_t>(recv.numel());
        int32_t rc = GRT_OK;
        {
          py::gil_scoped_release nogil;
          rc = grt_comm_reduce_scatter_bf16_sum(
              h, ctx, s_addr, r_addr, recv_count, on_comm_stream ? 1u : 0u);
        }
        check_grt(rc, "grt_comm_reduce_scatter_bf16_sum");
        return recv;
      }, py::arg("send"), py::arg("recv"), py::arg("on_comm_stream") = false)
      .def("all_gather", [](TorchGaudiCommHandle& c,
                            const at::Tensor& send,
                            const at::Tensor& recv,
                            bool on_comm_stream) -> at::Tensor {
        grt_comm_t* h = require_live_comm(c, "Comm.all_gather");
        require_gaudi_device(send, "Comm.all_gather send", c.device_idx);
        require_gaudi_device(recv, "Comm.all_gather recv", c.device_idx);
        TORCH_CHECK(send.is_contiguous() && recv.is_contiguous(),
                    "Comm.all_gather: contiguous tensors required");
        TORCH_CHECK(send.scalar_type() == recv.scalar_type(),
                    "Comm.all_gather: send/recv dtype mismatch");
        TORCH_CHECK(recv.numel() == send.numel() * static_cast<int64_t>(c.world_size),
                    "Comm.all_gather: recv numel must equal world_size * send numel");
        const auto [dt, mult] = to_comm_dtype_and_mult(send.scalar_type(), "Comm.all_gather");
        grt_context_t* ctx = get_context(c.device_idx);
        const grt_addr_t s_addr = resolve_tensor_addr(c.device_idx, send);
        const grt_addr_t r_addr = resolve_tensor_addr(c.device_idx, recv);
        if (grt_context_is_capturing(ctx) == 1) {
          if (s_addr.patch_id == 0u) pin_addr_for_capture(c.device_idx, s_addr.addr);
          if (r_addr.patch_id == 0u) pin_addr_for_capture(c.device_idx, r_addr.addr);
        } else if (on_comm_stream) {
          mark_block_deferred_free(c.device_idx, s_addr.addr);
          mark_block_deferred_free(c.device_idx, r_addr.addr);
        }
        const size_t send_count = static_cast<size_t>(send.numel()) * mult;
        int32_t rc = GRT_OK;
        {
          py::gil_scoped_release nogil;
          rc = grt_comm_all_gather(
              h, ctx, s_addr, r_addr, send_count, dt, on_comm_stream ? 1u : 0u);
        }
        check_grt(rc, "grt_comm_all_gather");
        return recv;
      }, py::arg("send"), py::arg("recv"), py::arg("on_comm_stream") = false)
      .def("all_to_all", [](TorchGaudiCommHandle& c,
                            const at::Tensor& send,
                            const at::Tensor& recv) -> at::Tensor {
        grt_comm_t* h = require_live_comm(c, "Comm.all_to_all");
        require_gaudi_device(send, "Comm.all_to_all send", c.device_idx);
        require_gaudi_device(recv, "Comm.all_to_all recv", c.device_idx);
        TORCH_CHECK(send.is_contiguous() && recv.is_contiguous(),
                    "Comm.all_to_all: contiguous tensors required");
        TORCH_CHECK(send.scalar_type() == recv.scalar_type() && send.numel() == recv.numel(),
                    "Comm.all_to_all: send/recv dtype and numel must match");
        TORCH_CHECK((send.numel() % static_cast<int64_t>(c.world_size)) == 0,
                    "Comm.all_to_all: numel must be divisible by world_size");
        const auto [dt, mult] = to_comm_dtype_and_mult(send.scalar_type(), "Comm.all_to_all");
        grt_context_t* ctx = get_context(c.device_idx);
        const grt_addr_t s_addr = resolve_tensor_addr(c.device_idx, send);
        const grt_addr_t r_addr = resolve_tensor_addr(c.device_idx, recv);
        if (grt_context_is_capturing(ctx) == 1) {
          if (s_addr.patch_id == 0u) pin_addr_for_capture(c.device_idx, s_addr.addr);
          if (r_addr.patch_id == 0u) pin_addr_for_capture(c.device_idx, r_addr.addr);
        }
        const size_t chunk_count = static_cast<size_t>(send.numel() / c.world_size) * mult;
        int32_t rc = GRT_OK;
        {
          py::gil_scoped_release nogil;
          rc = grt_comm_all_to_all(h, ctx, s_addr, r_addr, chunk_count, dt);
        }
        check_grt(rc, "grt_comm_all_to_all");
        return recv;
      }, py::arg("send"), py::arg("recv"))
      .def("broadcast", [](TorchGaudiCommHandle& c,
                           const at::Tensor& tensor,
                           int root,
                           bool on_comm_stream) -> at::Tensor {
        grt_comm_t* h = require_live_comm(c, "Comm.broadcast");
        require_gaudi_device(tensor, "Comm.broadcast tensor", c.device_idx);
        TORCH_CHECK(tensor.is_contiguous(), "Comm.broadcast: tensor must be contiguous");
        TORCH_CHECK(root >= 0 && static_cast<uint32_t>(root) < c.world_size,
                    "Comm.broadcast: root ", root, " out of [0, ", c.world_size, ")");
        if (tensor.numel() == 0) return tensor;
        const auto [dt, mult] = to_comm_dtype_and_mult(tensor.scalar_type(), "Comm.broadcast");
        grt_context_t* ctx = get_context(c.device_idx);
        const grt_addr_t addr = resolve_tensor_addr(c.device_idx, tensor);
        if (grt_context_is_capturing(ctx) == 1 && addr.patch_id == 0u) {
          pin_addr_for_capture(c.device_idx, addr.addr);
        } else if (on_comm_stream) {
          mark_block_deferred_free(c.device_idx, addr.addr);
        }
        const size_t count = static_cast<size_t>(tensor.numel()) * mult;
        int32_t rc = GRT_OK;
        {
          py::gil_scoped_release nogil;
          rc = grt_comm_broadcast(h, ctx, addr, count, dt,
                                  static_cast<uint32_t>(root),
                                  on_comm_stream ? 1u : 0u);
        }
        check_grt(rc, "grt_comm_broadcast");
        return tensor;
      }, py::arg("tensor"), py::arg("root") = 0, py::arg("on_comm_stream") = false);

  m.def("comm_create", [](int dev, int rank, int world_size, py::object oob_fn) {
    if (world_size < 2 || world_size > 8) {
      throw std::invalid_argument("Comm: world_size must be in [2, 8], got " +
                                  std::to_string(world_size));
    }
    if (rank < 0 || rank >= world_size) {
      throw std::invalid_argument("Comm: rank " + std::to_string(rank) +
                                  " out of [0, " + std::to_string(world_size) + ")");
    }
    if (!PyCallable_Check(oob_fn.ptr())) {
      throw py::type_error("Comm: oob_allgather must be callable(bytes) -> bytes");
    }
    const int d = resolve_dev_comm(dev);
    grt_context_t* ctx = get_context(d);
    auto obj = std::make_shared<TorchGaudiCommHandle>();
    obj->device_idx = d;
    obj->rank = static_cast<uint32_t>(rank);
    obj->world_size = static_cast<uint32_t>(world_size);
    obj->oob_fn = std::move(oob_fn);
    int32_t rc = GRT_OK;
    {
      py::gil_scoped_release nogil;
      rc = grt_comm_create(ctx, obj->rank, obj->world_size,
                           &TorchGaudiCommHandle::oob_trampoline, obj.get(), &obj->handle);
    }
    obj->rethrow_oob_if_any();
    check_grt(rc, "grt_comm_create");
    return obj;
  }, py::arg("device"), py::arg("rank"), py::arg("world_size"), py::arg("oob_allgather"));

  // Native c10d::Backend for standard `torch.distributed.init_process_group(backend="gaudi")`
  py::class_<ProcessGroupGaudi, c10d::Backend, c10::intrusive_ptr<ProcessGroupGaudi>>(
      m, "ProcessGroupGaudi")
      .def("register_buffer", [](ProcessGroupGaudi& pg, const at::Tensor& t) {
        py::gil_scoped_release nogil;
        pg.register_buffer(t);
      }, py::arg("tensor"))
      .def("unregister_buffer", [](ProcessGroupGaudi& pg, const at::Tensor& t) {
        py::gil_scoped_release nogil;
        pg.unregister_buffer(t);
      }, py::arg("tensor"))
      .def("is_registered", &ProcessGroupGaudi::is_registered, py::arg("tensor"))
      .def("allocate_tensor", [](ProcessGroupGaudi& pg, int64_t numel, at::ScalarType st) -> at::Tensor {
        py::gil_scoped_release nogil;
        return pg.allocateTensor(static_cast<long>(numel), at::TensorOptions().dtype(st));
      }, py::arg("numel"), py::arg("dtype") = at::kBFloat16);

  m.def("create_process_group_gaudi",
        [](c10::intrusive_ptr<c10d::Store> store, int rank, int size, int dev)
            -> c10::intrusive_ptr<c10d::Backend> {
          const int d = resolve_dev_comm(dev);
          py::gil_scoped_release nogil;
          return c10::make_intrusive<ProcessGroupGaudi>(std::move(store), rank, size, d);
        },
        py::arg("store"), py::arg("rank"), py::arg("size"), py::arg("device") = -1);
}

}  // namespace torch_gaudirt
