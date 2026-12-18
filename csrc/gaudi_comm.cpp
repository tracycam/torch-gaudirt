// SPDX-License-Identifier: Apache-2.0
// Multi-card Scale-Up Communicator (`torch.gaudi.Comm`), Cross-Stream Event
// (`torch.gaudi.Event`), and standard PyTorch `torch.distributed` backend
// (`ProcessGroupGaudi : public c10d::Backend`) backed directly by GaudiRT L1
// C11 ABI (`libgaudirt_c.so`, zero Synapse, zero HCL, zero compile-time RDMA deps).
//
// Single-source L1 contracts:
//   - All pure-movement collectives (fixed and variable-length) cross the ABI in exact
//     bytes converted once at the bridge boundary (zero dtype emulation multipliers).
//   - Transport selection (Direct-Inbox vs comm.stream()), local self-slice copies
//     (including CommSlice-linked dynamic copies), and Compute <-> Comm hardware Fork
//     live in GaudiRT L1; this bridge only translates PyTorch Tensor / c10d semantics.
#include "gaudi_runtime.hpp"

#include <ATen/EmptyTensor.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/extension.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace torch_gaudirt {

namespace {

int resolve_dev_comm(int device_idx) {
  return (device_idx < 0) ? current_device() : device_idx;
}

grt_addr_t resolve_optional_addr(int device_idx, const at::Tensor& t) {
  return (t.numel() > 0) ? resolve_tensor_addr(device_idx, t) : grt_addr_t{0ull, 0ull, 0u, 0ll};
}

void pin_or_defer_addr(int device_idx, bool capturing, bool on_comm_stream, const grt_addr_t& a) {
  if (a.addr == 0ull) return;
  if (capturing) {
    if (a.patch_id == 0u) pin_addr_for_capture(device_idx, a.addr);
  } else if (on_comm_stream) {
    mark_block_deferred_free(device_idx, a.addr);
  }
}

grt_patch_slot_t parse_slice_slot(
    const std::optional<std::tuple<uint64_t, uint32_t>>& slot_opt) noexcept {
  if (!slot_opt.has_value()) return grt_patch_slot_t{0ull, 0u, 0u};
  return grt_patch_slot_t{std::get<0>(*slot_opt), std::get<1>(*slot_opt), 0u};
}

c10d::ReduceOp parse_reduce_op_str(const std::string& s, const char* where) {
  if (s == "sum" || s == "SUM") return c10d::ReduceOp::SUM;
  if (s == "min" || s == "MIN") return c10d::ReduceOp::MIN;
  if (s == "max" || s == "MAX") return c10d::ReduceOp::MAX;
  if (s == "avg" || s == "AVG" || s == "mean" || s == "MEAN") return c10d::ReduceOp::AVG;
  if (s == "prod" || s == "PROD" || s == "product" || s == "PRODUCT") return c10d::ReduceOp::PRODUCT;
  TORCH_CHECK(false, where, ": unsupported ReduceOp '", s, "'");
}

// Single-dispatch 24-core 256B-SIMD rank reduction along dim=0 of `gathered [world_size, n] -> out [n]`
// via `grt_op_reduce_axis` (zero host loops, zero extra clone/copy for native dtypes).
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

  uint32_t op = GRT_REDUCE_SUM;
  bool post_int_div = false;
  if (red_op == c10d::ReduceOp::SUM) {
    op = GRT_REDUCE_SUM;
  } else if (red_op == c10d::ReduceOp::AVG) {
    if (is_float) {
      op = GRT_REDUCE_MEAN;
    } else {
      op = GRT_REDUCE_SUM;
      post_int_div = true;
    }
  } else if (red_op == c10d::ReduceOp::MIN) {
    op = GRT_REDUCE_MIN;
  } else if (red_op == c10d::ReduceOp::MAX) {
    op = GRT_REDUCE_MAX;
  } else if (red_op == c10d::ReduceOp::PRODUCT) {
    op = GRT_REDUCE_PROD;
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

// Single-source byte-slice resolver shared by static and dynamic-slot variable collectives.
// Converts element counts -> exact bytes ONCE at bridge entry (static), or queries captured
// byte bounds from GaudiRT (dynamic slot), checking element-width divisibility in both paths.
void resolve_comm_v_bytes(grt_context_t* ctx,
                          grt_patch_slot_t slot,
                          uint32_t world_size,
                          size_t esz,
                          const std::vector<int64_t>* send_counts_in,
                          const std::vector<int64_t>* recv_counts_in,
                          std::array<size_t, 8>& out_send_bytes,
                          std::array<size_t, 8>& out_recv_bytes,
                          const char* where) {
  TORCH_CHECK(esz > 0u, where, ": invalid element size");
  if (slot.patch_id != 0u) {
    uint32_t slot_ws = 0u;
    check_grt(grt_capture_comm_slice_bounds(
                  ctx, slot, &slot_ws, out_send_bytes.data(), out_recv_bytes.data()),
              where);
    TORCH_CHECK(slot_ws == world_size,
                where, ": CommSlices PatchSlot world_size (", slot_ws,
                ") != communicator world_size (", world_size, ")");
    for (uint32_t r = 0u; r < world_size; ++r) {
      TORCH_CHECK((out_send_bytes[r] % esz) == 0u && (out_recv_bytes[r] % esz) == 0u,
                  where, ": CommSlices PatchSlot max bytes at rank ", r,
                  " not aligned to tensor element size (", esz, " B)");
    }
    return;
  }
  TORCH_CHECK(send_counts_in != nullptr &&
                  send_counts_in->size() == static_cast<size_t>(world_size),
              where, ": send_counts length != world_size (", world_size, ")");
  const auto& rc_vec = recv_counts_in ? *recv_counts_in : *send_counts_in;
  TORCH_CHECK(rc_vec.size() == static_cast<size_t>(world_size),
              where, ": recv_counts length != world_size (", world_size, ")");
  for (uint32_t r = 0u; r < world_size; ++r) {
    const int64_t sc = (*send_counts_in)[r];
    const int64_t rc = rc_vec[r];
    TORCH_CHECK(sc >= 0 && rc >= 0, where, ": negative count at rank ", r);
    const size_t scu = static_cast<size_t>(sc);
    const size_t rcu = static_cast<size_t>(rc);
    TORCH_CHECK(scu <= std::numeric_limits<size_t>::max() / esz &&
                    rcu <= std::numeric_limits<size_t>::max() / esz,
                where, ": count overflows byte size at rank ", r);
    out_send_bytes[r] = scu * esz;
    out_recv_bytes[r] = rcu * esz;
  }
}

size_t sum_rank_bytes(const std::array<size_t, 8>& arr, uint32_t world_size, const char* where) {
  size_t tot = 0u;
  for (uint32_t r = 0u; r < world_size; ++r) {
    TORCH_CHECK(arr[r] <= std::numeric_limits<size_t>::max() - tot,
                where, ": cumulative byte count overflows size_t");
    tot += arr[r];
  }
  return tot;
}

// =============================================================================
// Unified Single-Source Collective Dispatch Helpers (shared by Comm & ProcessGroup)
// =============================================================================

at::Tensor comm_all_reduce_impl(grt_comm_t* h,
                                int device_idx,
                                const at::Tensor& send,
                                const std::optional<at::Tensor>& recv_opt,
                                bool on_comm_stream,
                                bool deterministic_fp32,
                                const char* where) {
  at::Tensor recv = (recv_opt.has_value() && recv_opt->defined()) ? *recv_opt : send;
  require_gaudi_device(send, where, device_idx);
  require_gaudi_device(recv, where, device_idx);
  const at::ScalarType st = send.scalar_type();
  const bool valid_dt = (st == at::kBFloat16 || st == at::kFloat);
  TORCH_CHECK(send.is_contiguous() && recv.is_contiguous() && valid_dt &&
                  recv.scalar_type() == st && send.numel() == recv.numel(),
              where, ": contiguous matching BF16 or FP32 tensors required");
  if (send.numel() == 0) return recv;
  const bool use_det = deterministic_fp32 || (st == at::kFloat);
  TORCH_CHECK(!(use_det && on_comm_stream),
              where, ": deterministic FP32 / native FP32 all_reduce requires Compute stream");
  grt_context_t* ctx = get_context(device_idx);
  const bool capturing = (grt_context_is_capturing(ctx) == 1);
  const grt_addr_t sa = resolve_tensor_addr(device_idx, send);
  const grt_addr_t ra = resolve_tensor_addr(device_idx, recv);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream, sa);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream, ra);
  const size_t count = static_cast<size_t>(send.numel());
  int32_t rc = GRT_OK;
  if (use_det) {
    rc = grt_comm_all_reduce_deterministic_fp32(
        h, ctx, sa, ra, count, (st == at::kFloat) ? 1u : 0u);
  } else {
    rc = on_comm_stream
             ? grt_comm_all_reduce_bf16_sum_on_comm_stream(h, ctx, sa, ra, count)
             : grt_comm_all_reduce_bf16_sum(h, ctx, sa, ra, count);
  }
  check_grt(rc, where);
  return recv;
}

at::Tensor comm_all_reduce_bf16_impl(grt_comm_t* h,
                                     int device_idx,
                                     const at::Tensor& send,
                                     const std::optional<at::Tensor>& recv_opt,
                                     bool on_comm_stream,
                                     const char* where) {
  TORCH_CHECK(send.scalar_type() == at::kBFloat16, where, ": BF16 tensor required");
  return comm_all_reduce_impl(h, device_idx, send, recv_opt, on_comm_stream,
                              /*deterministic_fp32=*/false, where);
}

at::Tensor comm_reduce_scatter_impl(grt_comm_t* h,
                                    int device_idx,
                                    uint32_t world_size,
                                    const at::Tensor& send,
                                    const at::Tensor& recv,
                                    bool on_comm_stream,
                                    bool deterministic_fp32,
                                    const char* where) {
  require_gaudi_device(send, where, device_idx);
  require_gaudi_device(recv, where, device_idx);
  const at::ScalarType st = send.scalar_type();
  const bool valid_dt = (st == at::kBFloat16 || st == at::kFloat);
  TORCH_CHECK(send.is_contiguous() && recv.is_contiguous() && valid_dt &&
                  recv.scalar_type() == st &&
                  send.numel() == recv.numel() * static_cast<int64_t>(world_size),
              where, ": contiguous BF16 or FP32 tensors with send.numel() == world_size * recv.numel() required");
  if (recv.numel() == 0) return recv;
  const bool use_det = deterministic_fp32 || (st == at::kFloat);
  TORCH_CHECK(!(use_det && on_comm_stream),
              where, ": deterministic FP32 / native FP32 reduce_scatter requires Compute stream");
  grt_context_t* ctx = get_context(device_idx);
  const bool capturing = (grt_context_is_capturing(ctx) == 1);
  const grt_addr_t sa = resolve_tensor_addr(device_idx, send);
  const grt_addr_t ra = resolve_tensor_addr(device_idx, recv);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream, sa);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream, ra);
  const int32_t rc =
      use_det ? grt_comm_reduce_scatter_deterministic_fp32(
                    h, ctx, sa, ra, static_cast<size_t>(recv.numel()),
                    (st == at::kFloat) ? 1u : 0u)
              : grt_comm_reduce_scatter_bf16_sum(
                    h, ctx, sa, ra, static_cast<size_t>(recv.numel()),
                    on_comm_stream ? 1u : 0u);
  check_grt(rc, where);
  return recv;
}

at::Tensor comm_all_gather_bytes_impl(grt_comm_t* h,
                                      int device_idx,
                                      uint32_t world_size,
                                      const at::Tensor& send,
                                      const at::Tensor& recv,
                                      bool on_comm_stream,
                                      const char* where) {
  require_gaudi_device(send, where, device_idx);
  require_gaudi_device(recv, where, device_idx);
  TORCH_CHECK(send.is_contiguous() && recv.is_contiguous(),
              where, ": contiguous tensors required");
  TORCH_CHECK(send.scalar_type() == recv.scalar_type() &&
                  recv.numel() == send.numel() * static_cast<int64_t>(world_size),
              where, ": send/recv dtype and world_size * send.numel() shape required");
  if (send.numel() == 0) return recv;
  grt_context_t* ctx = get_context(device_idx);
  const bool capturing = (grt_context_is_capturing(ctx) == 1);
  const grt_addr_t sa = resolve_tensor_addr(device_idx, send);
  const grt_addr_t ra = resolve_tensor_addr(device_idx, recv);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream, sa);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream, ra);
  const size_t send_bytes = tensor_nbytes(send);
  const int32_t rc = grt_comm_all_gather(h, ctx, sa, ra, send_bytes, on_comm_stream ? 1u : 0u);
  check_grt(rc, where);
  return recv;
}

at::Tensor comm_all_to_all_bytes_impl(grt_comm_t* h,
                                      int device_idx,
                                      uint32_t world_size,
                                      const at::Tensor& send,
                                      const at::Tensor& recv,
                                      const char* where) {
  require_gaudi_device(send, where, device_idx);
  require_gaudi_device(recv, where, device_idx);
  TORCH_CHECK(send.is_contiguous() && recv.is_contiguous(),
              where, ": contiguous tensors required");
  TORCH_CHECK(send.scalar_type() == recv.scalar_type() && send.numel() == recv.numel() &&
                  (send.numel() % static_cast<int64_t>(world_size)) == 0,
              where, ": matching contiguous tensors divisible by world_size required");
  if (send.numel() == 0) return recv;
  grt_context_t* ctx = get_context(device_idx);
  const bool capturing = (grt_context_is_capturing(ctx) == 1);
  const grt_addr_t sa = resolve_tensor_addr(device_idx, send);
  const grt_addr_t ra = resolve_tensor_addr(device_idx, recv);
  pin_or_defer_addr(device_idx, capturing, /*on_comm_stream=*/false, sa);
  pin_or_defer_addr(device_idx, capturing, /*on_comm_stream=*/false, ra);
  const size_t chunk_bytes = tensor_nbytes(send) / static_cast<size_t>(world_size);
  const int32_t rc = grt_comm_all_to_all(h, ctx, sa, ra, chunk_bytes);
  check_grt(rc, where);
  return recv;
}

at::Tensor comm_broadcast_bytes_impl(grt_comm_t* h,
                                     int device_idx,
                                     uint32_t world_size,
                                     const at::Tensor& tensor,
                                     int root,
                                     bool on_comm_stream,
                                     const char* where) {
  require_gaudi_device(tensor, where, device_idx);
  TORCH_CHECK(tensor.is_contiguous(), where, ": tensor must be contiguous");
  TORCH_CHECK(root >= 0 && static_cast<uint32_t>(root) < world_size,
              where, ": root ", root, " out of [0, ", world_size, ")");
  if (tensor.numel() == 0) return tensor;
  grt_context_t* ctx = get_context(device_idx);
  const bool capturing = (grt_context_is_capturing(ctx) == 1);
  const grt_addr_t addr = resolve_tensor_addr(device_idx, tensor);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream, addr);
  const size_t total_bytes = tensor_nbytes(tensor);
  const int32_t rc = grt_comm_broadcast(
      h, ctx, addr, total_bytes, static_cast<uint32_t>(root), on_comm_stream ? 1u : 0u);
  check_grt(rc, where);
  return tensor;
}

at::Tensor comm_all_gather_v_impl(
    grt_comm_t* h,
    int device_idx,
    uint32_t rank,
    uint32_t world_size,
    const at::Tensor& send,
    const at::Tensor& recv,
    const std::vector<int64_t>& counts_in,
    bool on_comm_stream,
    const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot_opt,
    const char* where,
    grt_event_t** out_async_join = nullptr) {
  require_gaudi_device(send, where, device_idx);
  require_gaudi_device(recv, where, device_idx);
  TORCH_CHECK(send.is_contiguous() && recv.is_contiguous(),
              where, ": contiguous tensors required");
  TORCH_CHECK(send.scalar_type() == recv.scalar_type(),
              where, ": send/recv dtype mismatch");
  grt_context_t* ctx = get_context(device_idx);
  const bool capturing = (grt_context_is_capturing(ctx) == 1);
  const grt_patch_slot_t slot = parse_slice_slot(slice_slot_opt);
  const size_t esz = static_cast<size_t>(send.element_size());
  std::array<size_t, 8> sb{}, rb{};
  resolve_comm_v_bytes(ctx, slot, world_size, esz, &counts_in, nullptr, sb, rb, where);
  const size_t req_send_bytes = sb[rank];
  const size_t req_recv_bytes = sum_rank_bytes(rb, world_size, where);
  TORCH_CHECK(tensor_nbytes(send) >= req_send_bytes,
              where, ": send buffer (", tensor_nbytes(send), " B) < required (", req_send_bytes, " B)");
  TORCH_CHECK(tensor_nbytes(recv) >= req_recv_bytes,
              where, ": recv buffer (", tensor_nbytes(recv), " B) < required (", req_recv_bytes, " B)");
  const grt_addr_t sa = resolve_optional_addr(device_idx, send);
  const grt_addr_t ra = resolve_optional_addr(device_idx, recv);
  const bool async_mode = (out_async_join != nullptr);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream || async_mode, sa);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream || async_mode, ra);
  const int32_t rc = async_mode
                         ? grt_comm_all_gather_v_async(
                               h, ctx, sa, ra, slot.patch_id != 0u ? nullptr : sb.data(), slot,
                               out_async_join)
                         : grt_comm_all_gather_v(h, ctx, sa, ra,
                                                 slot.patch_id != 0u ? nullptr : sb.data(),
                                                 on_comm_stream ? 1u : 0u, slot);
  check_grt(rc, where);
  return recv;
}

at::Tensor comm_reduce_scatter_v_impl(
    grt_comm_t* h,
    int device_idx,
    uint32_t rank,
    uint32_t world_size,
    const at::Tensor& send,
    const at::Tensor& recv,
    const std::vector<int64_t>& recv_counts_in,
    c10d::ReduceOp red_op,
    bool on_comm_stream,
    const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot_opt,
    const char* where,
    grt_event_t** out_async_join = nullptr) {
  require_gaudi_device(send, where, device_idx);
  require_gaudi_device(recv, where, device_idx);
  TORCH_CHECK(send.is_contiguous() && recv.is_contiguous(),
              where, ": contiguous tensors required");
  TORCH_CHECK(send.scalar_type() == recv.scalar_type(),
              where, ": send/recv dtype mismatch");

  grt_context_t* ctx = get_context(device_idx);
  const bool capturing = (grt_context_is_capturing(ctx) == 1);
  const grt_patch_slot_t slot = parse_slice_slot(slice_slot_opt);
  const at::ScalarType st = send.scalar_type();
  const size_t esz = static_cast<size_t>(send.element_size());
  const bool async_mode = (out_async_join != nullptr);
  if (out_async_join != nullptr) *out_async_join = nullptr;

  // Hardware In-NIC path: strictly BF16 SUM (supports both static and dynamic CommSliceSlot).
  if (st == at::kBFloat16 && red_op == c10d::ReduceOp::SUM) {
    std::array<size_t, 8> sb{}, rb{};
    resolve_comm_v_bytes(ctx, slot, world_size, esz, &recv_counts_in, nullptr, sb, rb, where);
    const size_t req_send_bytes = sum_rank_bytes(sb, world_size, where);
    const size_t req_recv_bytes = rb[rank];
    TORCH_CHECK(tensor_nbytes(send) >= req_send_bytes,
                where, ": send buffer (", tensor_nbytes(send), " B) < required (", req_send_bytes, " B)");
    TORCH_CHECK(tensor_nbytes(recv) >= req_recv_bytes,
                where, ": recv buffer (", tensor_nbytes(recv), " B) < required (", req_recv_bytes, " B)");
    const grt_addr_t sa = resolve_optional_addr(device_idx, send);
    const grt_addr_t ra = resolve_optional_addr(device_idx, recv);
    pin_or_defer_addr(device_idx, capturing, on_comm_stream || async_mode, sa);
    pin_or_defer_addr(device_idx, capturing, on_comm_stream || async_mode, ra);
    const int32_t rc = async_mode
                           ? grt_comm_reduce_scatter_v_bf16_sum_async(
                                 h, ctx, sa, ra, slot.patch_id != 0u ? nullptr : rb.data(), slot,
                                 out_async_join)
                           : grt_comm_reduce_scatter_v_bf16_sum(
                                 h, ctx, sa, ra, slot.patch_id != 0u ? nullptr : rb.data(),
                                 on_comm_stream ? 1u : 0u, slot);
    check_grt(rc, where);
    return recv;
  }

  // Explicit device reduction plan ONLY for real workload-needed combinations:
  // INT32 / INT64 / FP32 with SUM / MIN / MAX (fail-fast reject unused combos).
  const bool allowed_dt = (st == at::kInt || st == at::kLong || st == at::kFloat);
  const bool allowed_op = (red_op == c10d::ReduceOp::SUM ||
                           red_op == c10d::ReduceOp::MIN ||
                           red_op == c10d::ReduceOp::MAX);
  TORCH_CHECK(allowed_dt && allowed_op,
              where, ": unsupported dtype/ReduceOp combination (supported: BF16 SUM in-NIC, "
              "or INT32/INT64/FP32 SUM/MIN/MAX via explicit all_to_all_v + reduce_axis)");
  TORCH_CHECK(!on_comm_stream && slot.patch_id == 0u,
              where, ": explicit non-BF16 reduce_scatter_v plan requires Compute stream and static counts");
  TORCH_CHECK(recv_counts_in.size() == static_cast<size_t>(world_size),
              where, ": recv_counts length (", recv_counts_in.size(), ") != world_size (", world_size, ")");

  std::array<size_t, 8> send_bytes_arr{};
  std::array<size_t, 8> recv_bytes_arr{};
  int64_t total_send = 0;
  const int64_t my_n = recv_counts_in[rank];
  for (uint32_t r = 0u; r < world_size; ++r) {
    TORCH_CHECK(recv_counts_in[r] >= 0, where, ": negative count at rank ", r);
    send_bytes_arr[r] = static_cast<size_t>(recv_counts_in[r]) * esz;
    recv_bytes_arr[r] = static_cast<size_t>(my_n) * esz;
    total_send += recv_counts_in[r];
  }
  TORCH_CHECK(send.numel() >= total_send, where, ": send buffer smaller than sum(recv_counts)");
  TORCH_CHECK(recv.numel() >= my_n, where, ": recv buffer smaller than recv_counts[rank]");

  at::Tensor recv_all = at::empty({static_cast<int64_t>(world_size), my_n}, send.options());
  const grt_addr_t sa = (total_send > 0) ? resolve_tensor_addr(device_idx, send) : grt_addr_t{0ull, 0ull, 0u, 0ll};
  const grt_addr_t ga = (my_n > 0) ? resolve_tensor_addr(device_idx, recv_all) : grt_addr_t{0ull, 0ull, 0u, 0ll};
  pin_or_defer_addr(device_idx, capturing, /*on_comm_stream=*/false, sa);
  pin_or_defer_addr(device_idx, capturing, /*on_comm_stream=*/false, ga);
  const int32_t rc = grt_comm_all_to_all_v(h, ctx, sa, ga, send_bytes_arr.data(),
                                           recv_bytes_arr.data(), /*on_comm_stream=*/0u,
                                           grt_patch_slot_t{0ull, 0u, 0u});
  check_grt(rc, where);
  if (my_n > 0) {
    at::Tensor flat_out = recv.view({-1}).narrow(0, 0, my_n);
    reduce_ranks_dim0(device_idx, recv_all, flat_out, red_op,
                      static_cast<int>(world_size), where);
  }
  return recv;
}

at::Tensor comm_all_to_all_v_impl(
    grt_comm_t* h,
    int device_idx,
    uint32_t rank,
    uint32_t world_size,
    const at::Tensor& send,
    const at::Tensor& recv,
    const std::vector<int64_t>& send_counts_in,
    const std::vector<int64_t>& recv_counts_in,
    bool on_comm_stream,
    const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot_opt,
    const char* where,
    grt_event_t** out_async_join = nullptr) {
  require_gaudi_device(send, where, device_idx);
  require_gaudi_device(recv, where, device_idx);
  TORCH_CHECK(send.is_contiguous() && recv.is_contiguous(),
              where, ": contiguous tensors required");
  TORCH_CHECK(send.scalar_type() == recv.scalar_type(),
              where, ": send/recv dtype mismatch");
  grt_context_t* ctx = get_context(device_idx);
  const bool capturing = (grt_context_is_capturing(ctx) == 1);
  const grt_patch_slot_t slot = parse_slice_slot(slice_slot_opt);
  const size_t esz = static_cast<size_t>(send.element_size());
  std::array<size_t, 8> sb{}, rb{};
  resolve_comm_v_bytes(ctx, slot, world_size, esz, &send_counts_in, &recv_counts_in, sb, rb, where);
  TORCH_CHECK(sb[rank] == rb[rank],
              where, ": send_bytes[rank] (", sb[rank], ") != recv_bytes[rank] (", rb[rank], ")");
  const size_t req_send_bytes = sum_rank_bytes(sb, world_size, where);
  const size_t req_recv_bytes = sum_rank_bytes(rb, world_size, where);
  TORCH_CHECK(tensor_nbytes(send) >= req_send_bytes,
              where, ": send buffer (", tensor_nbytes(send), " B) < required (", req_send_bytes, " B)");
  TORCH_CHECK(tensor_nbytes(recv) >= req_recv_bytes,
              where, ": recv buffer (", tensor_nbytes(recv), " B) < required (", req_recv_bytes, " B)");
  const grt_addr_t sa = resolve_optional_addr(device_idx, send);
  const grt_addr_t ra = resolve_optional_addr(device_idx, recv);
  const bool async_mode = (out_async_join != nullptr);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream || async_mode, sa);
  pin_or_defer_addr(device_idx, capturing, on_comm_stream || async_mode, ra);
  const int32_t rc = async_mode
                         ? grt_comm_all_to_all_v_async(
                               h, ctx, sa, ra,
                               slot.patch_id != 0u ? nullptr : sb.data(),
                               slot.patch_id != 0u ? nullptr : rb.data(),
                               slot, out_async_join)
                         : grt_comm_all_to_all_v(
                               h, ctx, sa, ra,
                               slot.patch_id != 0u ? nullptr : sb.data(),
                               slot.patch_id != 0u ? nullptr : rb.data(),
                               on_comm_stream ? 1u : 0u, slot);
  check_grt(rc, where);
  return recv;
}

// =============================================================================
// Direct GaudiComm Handle (thin RAII owner delegating to unified helpers above)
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
            int rank = -1, c10d::OpType op = c10d::OpType::UNKNOWN,
            int device_idx = -1, bool needs_stream_join = false,
            bool is_capture_token = false,
            std::vector<at::Tensor> keep_tensors = {},
            grt_p2p_work_t* p2p_work = nullptr)
      : c10d::Work(rank, op),
        device_idx_(device_idx),
        ev_(ev),
        p2p_work_(p2p_work),
        needs_stream_join_(needs_stream_join),
        is_capture_token_(is_capture_token),
        outputs_(std::move(outputs)),
        keep_tensors_(std::move(keep_tensors)) {}

  ~GaudiWork() override {
    if (p2p_work_ != nullptr) {
      grt_p2p_work_destroy(p2p_work_);
      p2p_work_ = nullptr;
    }
    if (ev_ != nullptr) {
      grt_event_destroy(ev_);
      ev_ = nullptr;
    }
  }

  bool isCompleted() override {
    if (completed_) return true;
    if (p2p_work_ != nullptr) {
      int32_t done = 0;
      const int32_t rc = grt_p2p_work_is_completed(p2p_work_, &done);
      if (rc != GRT_OK) {
        failed_ = true;
        completed_ = true;
        return true;
      }
      if (done != 0) {
        int32_t ok = 1;
        if (grt_p2p_work_is_success(p2p_work_, &ok) != GRT_OK || ok == 0) {
          failed_ = true;
        }
        completed_ = true;
        return true;
      }
      return false;
    }
    if (ev_ == nullptr) return true;
    if (is_capture_token_) return joined_;
    const int32_t rc = grt_event_query(ev_);
    if (rc < 0) {
      failed_ = true;
      completed_ = true;
      return true;
    }
    if (rc > 0) {
      grt_event_destroy(std::exchange(ev_, nullptr));
      completed_ = true;
      return true;
    }
    return false;
  }

  bool isSuccess() const override {
    if (failed_) return false;
    if (p2p_work_ != nullptr) {
      int32_t ok = 1;
      if (grt_p2p_work_is_success(p2p_work_, &ok) != GRT_OK || ok == 0) {
        return false;
      }
    }
    return true;
  }

  std::vector<at::Tensor> result() override { return outputs_; }

  void synchronize() override {
    if (joined_ && !failed_) return;
    if (p2p_work_ != nullptr && device_idx_ >= 0) {
      grt_context_t* ctx = get_context(device_idx_);
      const int32_t rc = grt_p2p_work_wait_compute(p2p_work_, ctx);
      if (rc != GRT_OK) {
        failed_ = true;
        completed_ = true;
        check_grt(rc, "GaudiWork::synchronize");
      }
      joined_ = true;
      return;
    }
    joined_ = true;
    if (needs_stream_join_ && ev_ != nullptr && device_idx_ >= 0) {
      grt_context_t* ctx = get_context(device_idx_);
      const char* wait_name = "comm::async_wait";
      if (op_type_ == c10d::OpType::ALLREDUCE) wait_name = "comm::all_reduce_wait";
      else if (op_type_ == c10d::OpType::_ALLGATHER_BASE || op_type_ == c10d::OpType::ALLGATHER)
        wait_name = "comm::all_gather_v_wait";
      else if (op_type_ == c10d::OpType::_REDUCE_SCATTER_BASE || op_type_ == c10d::OpType::REDUCE_SCATTER)
        wait_name = "comm::reduce_scatter_v_wait";
      else if (op_type_ == c10d::OpType::ALLTOALL_BASE || op_type_ == c10d::OpType::ALLTOALL)
        wait_name = "comm::all_to_all_v_wait";
      ScopedProfScope prof_guard(ctx, wait_name, GRT_PROF_COMM, 0u, 0u, 0u);
      const int32_t rc = grt_stream_wait_event(ctx, ev_);
      if (rc != GRT_OK) {
        failed_ = true;
        completed_ = true;
        check_grt(rc, "GaudiWork::synchronize");
      }
      if (is_capture_token_) {
        grt_event_destroy(std::exchange(ev_, nullptr));
        completed_ = true;
      }
    }
  }

  bool wait(std::chrono::milliseconds /*timeout*/ = kNoTimeout) override {
    synchronize();
    if (!is_capture_token_ && blocking_wait_enabled()) {
      if (p2p_work_ != nullptr) {
        check_sync_allowed("GaudiWork::wait");
        const int32_t rc = grt_p2p_work_wait_host(p2p_work_);
        if (rc != GRT_OK) {
          failed_ = true;
          completed_ = true;
          check_grt(rc, "GaudiWork::wait");
        }
        grt_p2p_work_destroy(std::exchange(p2p_work_, nullptr));
        completed_ = true;
        return true;
      }
      if (ev_ != nullptr && !completed_) {
        check_sync_allowed("GaudiWork::wait");
        const int32_t rc = grt_event_sync(ev_);
        if (rc != GRT_OK) {
          failed_ = true;
          completed_ = true;
          check_grt(rc, "GaudiWork::wait");
        }
        grt_event_destroy(std::exchange(ev_, nullptr));
        completed_ = true;
      }
    }
    return !failed_;
  }

 private:
  int device_idx_ = -1;
  grt_event_t* ev_ = nullptr;
  grt_p2p_work_t* p2p_work_ = nullptr;
  bool needs_stream_join_ = false;
  bool is_capture_token_ = false;
  bool joined_ = false;
  bool completed_ = false;
  bool failed_ = false;
  std::vector<at::Tensor> outputs_;
  std::vector<at::Tensor> keep_tensors_;
};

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

  ~PgCommState() { shutdown(); }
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

  c10::DeleterFnPtr raw_deleter() const override { return &comm_alloc_deleter; }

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

  ~ProcessGroupGaudi() override { shutdown(); }

  const std::string getBackendName() const override { return "gaudi"; }

  void shutdown() override {
    if (state_) state_->shutdown();
  }

  std::shared_ptr<c10::Allocator> getMemAllocator() override { return mem_allocator_; }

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

    // Hardware BF16 SUM: L1 transparently selects Direct-Inbox vs comm.stream() Fork-Join.
    if (t.scalar_type() == at::kBFloat16 && opts.reduceOp == c10d::ReduceOp::SUM) {
      const grt_addr_t addr = resolve_tensor_addr(state_->device_idx, t);
      pin_or_defer_addr(state_->device_idx, capturing, /*on_comm_stream=*/false, addr);
      grt_event_t* ev_join = nullptr;
      check_grt(grt_comm_all_reduce_bf16_sum_async(
                    comm, ctx, addr, addr, static_cast<size_t>(t.numel()),
                    /*force_comm_stream=*/0u, &ev_join),
                "ProcessGroupGaudi::allreduce");
      if (ev_join != nullptr) {
        if (!capturing) mark_block_deferred_free(state_->device_idx, addr.addr);
        return make_work_from_join(ev_join, capturing, tensors, {t}, c10d::OpType::ALLREDUCE);
      }
      return make_work(ctx, capturing, tensors, c10d::OpType::ALLREDUCE, {t});
    }

    // Native GaudiRT FP32 SUM: pure RDMA-Write (red_op=0) + 24-TPC canonical ascending-rank FP32 sum.
    if (t.scalar_type() == at::kFloat && opts.reduceOp == c10d::ReduceOp::SUM) {
      const grt_addr_t addr = resolve_tensor_addr(state_->device_idx, t);
      pin_or_defer_addr(state_->device_idx, capturing, /*on_comm_stream=*/false, addr);
      check_grt(grt_comm_all_reduce_deterministic_fp32(
                    comm, ctx, addr, addr, static_cast<size_t>(t.numel()), /*is_fp32=*/1u),
                "ProcessGroupGaudi::allreduce(FP32)");
      return make_work(ctx, capturing, tensors, c10d::OpType::ALLREDUCE, {t});
    }

    // General dtype / ReduceOp path: pure-byte AllGather + 24-core reduce_axis submitted upfront.
    TORCH_CHECK(opts.reduceOp == c10d::ReduceOp::SUM ||
                    opts.reduceOp == c10d::ReduceOp::AVG ||
                    opts.reduceOp == c10d::ReduceOp::MIN ||
                    opts.reduceOp == c10d::ReduceOp::MAX ||
                    opts.reduceOp == c10d::ReduceOp::PRODUCT,
                "ProcessGroupGaudi::allreduce: unsupported ReduceOp");
    const int64_t n = t.numel();
    at::Tensor gathered = at::empty({static_cast<int64_t>(size_), n}, t.options());
    const grt_addr_t sa = resolve_tensor_addr(state_->device_idx, t);
    const grt_addr_t ga = resolve_tensor_addr(state_->device_idx, gathered);
    pin_or_defer_addr(state_->device_idx, capturing, /*on_comm_stream=*/true, sa);
    pin_or_defer_addr(state_->device_idx, capturing, /*on_comm_stream=*/true, ga);
    check_grt(grt_comm_all_gather(comm, ctx, sa, ga, tensor_nbytes(t), 0u),
              "ProcessGroupGaudi::allreduce(allgather)");
    at::Tensor flat_t = t.view({n});
    reduce_ranks_dim0(state_->device_idx, gathered, flat_t, opts.reduceOp, size_,
                      "ProcessGroupGaudi::allreduce");
    return make_work(ctx, capturing, tensors, c10d::OpType::ALLREDUCE, {t, gathered});
  }

  c10::intrusive_ptr<c10d::Work> broadcast(
      std::vector<at::Tensor>& tensors,
      const c10d::BroadcastOptions& opts = c10d::BroadcastOptions()) override {
    TORCH_CHECK(tensors.size() == 1u,
                "ProcessGroupGaudi::broadcast: single-tensor broadcast expected");
    TORCH_CHECK(opts.rootRank >= 0 && opts.rootRank < size_,
                "ProcessGroupGaudi::broadcast: rootRank ", opts.rootRank,
                " out of [0, ", size_, ")");
    TORCH_CHECK(opts.rootTensor == 0, "ProcessGroupGaudi::broadcast: rootTensor must be 0");
    at::Tensor& t = tensors[0];
    require_gaudi_device(t, "ProcessGroupGaudi::broadcast", state_->device_idx);
    TORCH_CHECK(t.is_contiguous(), "ProcessGroupGaudi::broadcast: tensor must be contiguous");
    if (size_ < 2 || t.numel() == 0) {
      return c10::make_intrusive<GaudiWork>(nullptr, tensors, rank_, c10d::OpType::BROADCAST);
    }
    grt_comm_t* comm = require_comm();
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    const size_t nbytes = tensor_nbytes(t);
    ScopedProfScope prof_guard(ctx, "comm::broadcast", GRT_PROF_COMM, 0u, 0u, nbytes);
    const grt_addr_t addr = resolve_tensor_addr(state_->device_idx, t);
    pin_or_defer_addr(state_->device_idx, capturing, /*on_comm_stream=*/false, addr);
    grt_event_t* ev_join = nullptr;
    check_grt(grt_comm_broadcast_async(
                  comm, ctx, addr, nbytes, static_cast<uint32_t>(opts.rootRank), &ev_join),
              "ProcessGroupGaudi::broadcast");
    if (ev_join != nullptr) {
      if (!capturing) mark_block_deferred_free(state_->device_idx, addr.addr);
      return make_work_from_join(ev_join, capturing, tensors, {t}, c10d::OpType::BROADCAST);
    }
    return make_work(ctx, capturing, tensors, c10d::OpType::BROADCAST, {t});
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
    auto base_work = _allgather_base(flat_out, in_c, opts);
    base_work->synchronize();
    for (int r = 0; r < size_; ++r) {
      out_list[static_cast<size_t>(r)].copy_(
          flat_out.select(0, r).view(out_list[static_cast<size_t>(r)].sizes()));
    }
    return make_work(ctx, capturing, out_list, c10d::OpType::ALLGATHER, {in_c, flat_out});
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
    if (inputBuffer.scalar_type() == at::kBFloat16 && opts.reduceOp == c10d::ReduceOp::SUM) {
      std::vector<int64_t> counts(static_cast<size_t>(size_), outputBuffer.numel());
      grt_event_t* ev_join = nullptr;
      (void)comm_reduce_scatter_v_impl(
          comm, state_->device_idx, static_cast<uint32_t>(rank_), static_cast<uint32_t>(size_),
          inputBuffer, outputBuffer, counts, opts.reduceOp, /*on_comm_stream=*/false,
          std::nullopt, "ProcessGroupGaudi::reduce_scatter", &ev_join);
      return make_work_from_join(ev_join, capturing, {outputBuffer}, {inputBuffer, outputBuffer},
                                 c10d::OpType::_REDUCE_SCATTER_BASE);
    }
    if (inputBuffer.scalar_type() == at::kFloat && opts.reduceOp == c10d::ReduceOp::SUM) {
      const grt_addr_t sa = resolve_tensor_addr(state_->device_idx, inputBuffer);
      const grt_addr_t ra = resolve_tensor_addr(state_->device_idx, outputBuffer);
      pin_or_defer_addr(state_->device_idx, capturing, /*on_comm_stream=*/false, sa);
      pin_or_defer_addr(state_->device_idx, capturing, /*on_comm_stream=*/false, ra);
      check_grt(grt_comm_reduce_scatter_deterministic_fp32(
                    comm, ctx, sa, ra, static_cast<size_t>(outputBuffer.numel()), /*is_fp32=*/1u),
                "ProcessGroupGaudi::reduce_scatter(FP32)");
      return make_work(ctx, capturing, {outputBuffer}, c10d::OpType::_REDUCE_SCATTER_BASE,
                       {inputBuffer, outputBuffer});
    }
    const int64_t recv_count_i64 = outputBuffer.numel();
    at::Tensor recv_all = at::empty({static_cast<int64_t>(size_), recv_count_i64}, inputBuffer.options());
    const grt_addr_t sa = resolve_tensor_addr(state_->device_idx, inputBuffer);
    const grt_addr_t ga = resolve_tensor_addr(state_->device_idx, recv_all);
    pin_or_defer_addr(state_->device_idx, capturing, /*on_comm_stream=*/true, sa);
    pin_or_defer_addr(state_->device_idx, capturing, /*on_comm_stream=*/true, ga);
    check_grt(grt_comm_all_to_all(comm, ctx, sa, ga, tensor_nbytes(outputBuffer)),
              "ProcessGroupGaudi::reduce_scatter(all_to_all)");
    at::Tensor flat_out = outputBuffer.view({recv_count_i64});
    reduce_ranks_dim0(state_->device_idx, recv_all, flat_out, opts.reduceOp, size_,
                      "ProcessGroupGaudi::reduce_scatter");
    return make_work(ctx, capturing, {outputBuffer}, c10d::OpType::_REDUCE_SCATTER_BASE,
                     {inputBuffer, outputBuffer, recv_all});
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
    std::vector<int64_t> counts(static_cast<size_t>(size_), inputBuffer.numel());
    grt_event_t* ev_join = nullptr;
    (void)comm_all_gather_v_impl(
        comm, state_->device_idx, static_cast<uint32_t>(rank_), static_cast<uint32_t>(size_),
        inputBuffer, outputBuffer, counts, /*on_comm_stream=*/false, std::nullopt,
        "ProcessGroupGaudi::allgather", &ev_join);
    return make_work_from_join(ev_join, capturing, {outputBuffer}, {inputBuffer, outputBuffer},
                               c10d::OpType::_ALLGATHER_BASE);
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

    const auto compute_row_elems = [](const at::Tensor& t) -> int64_t {
      if (t.dim() <= 1) return 1;
      int64_t prod = 1;
      for (int64_t d = 1; d < t.dim(); ++d) prod *= t.size(d);
      return prod;
    };
    const int64_t in_row_elems = compute_row_elems(inputBuffer);
    const int64_t out_row_elems = compute_row_elems(outputBuffer);
    TORCH_CHECK(in_row_elems == out_row_elems,
                "ProcessGroupGaudi::alltoall: trailing dimensions must match");

    std::vector<int64_t> sc(static_cast<size_t>(size_), 0);
    std::vector<int64_t> rc_vec(static_cast<size_t>(size_), 0);
    if (inputSplitSizes.empty()) {
      TORCH_CHECK((inputBuffer.size(0) % size_) == 0,
                  "ProcessGroupGaudi::alltoall: dim0 must be divisible by world_size");
      const int64_t chunk_e = (inputBuffer.size(0) / size_) * in_row_elems;
      for (int r = 0; r < size_; ++r) sc[static_cast<size_t>(r)] = chunk_e;
    } else {
      TORCH_CHECK(static_cast<int>(inputSplitSizes.size()) == size_,
                  "ProcessGroupGaudi::alltoall: inputSplitSizes length mismatch");
      int64_t sum = 0;
      for (int r = 0; r < size_; ++r) {
        TORCH_CHECK(inputSplitSizes[static_cast<size_t>(r)] >= 0,
                    "ProcessGroupGaudi::alltoall: negative inputSplitSizes");
        sc[static_cast<size_t>(r)] = inputSplitSizes[static_cast<size_t>(r)] * in_row_elems;
        sum += inputSplitSizes[static_cast<size_t>(r)];
      }
      TORCH_CHECK(sum == inputBuffer.size(0),
                  "ProcessGroupGaudi::alltoall: sum(inputSplitSizes) != input.size(0)");
    }
    if (outputSplitSizes.empty()) {
      TORCH_CHECK((outputBuffer.size(0) % size_) == 0,
                  "ProcessGroupGaudi::alltoall: output dim0 must be divisible by world_size");
      const int64_t chunk_e = (outputBuffer.size(0) / size_) * out_row_elems;
      for (int r = 0; r < size_; ++r) rc_vec[static_cast<size_t>(r)] = chunk_e;
    } else {
      TORCH_CHECK(static_cast<int>(outputSplitSizes.size()) == size_,
                  "ProcessGroupGaudi::alltoall: outputSplitSizes length mismatch");
      int64_t sum = 0;
      for (int r = 0; r < size_; ++r) {
        TORCH_CHECK(outputSplitSizes[static_cast<size_t>(r)] >= 0,
                    "ProcessGroupGaudi::alltoall: negative outputSplitSizes");
        rc_vec[static_cast<size_t>(r)] = outputSplitSizes[static_cast<size_t>(r)] * out_row_elems;
        sum += outputSplitSizes[static_cast<size_t>(r)];
      }
      TORCH_CHECK(sum == outputBuffer.size(0),
                  "ProcessGroupGaudi::alltoall: sum(outputSplitSizes) != output.size(0)");
    }

    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    if (size_ < 2) {
      if (inputBuffer.numel() > 0 && inputBuffer.data_ptr() != outputBuffer.data_ptr()) {
        outputBuffer.view({-1}).copy_(inputBuffer.view({-1}));
      }
      return make_work(ctx, capturing, {outputBuffer}, c10d::OpType::ALLTOALL_BASE);
    }

    grt_comm_t* comm = require_comm();
    ScopedProfScope prof_guard(ctx, "comm::alltoall_v", GRT_PROF_COMM, 0u, 0u, tensor_nbytes(inputBuffer));
    grt_event_t* ev_join = nullptr;
    (void)comm_all_to_all_v_impl(
        comm, state_->device_idx, static_cast<uint32_t>(rank_), static_cast<uint32_t>(size_),
        inputBuffer, outputBuffer, sc, rc_vec, /*on_comm_stream=*/false, std::nullopt,
        "ProcessGroupGaudi::alltoall_v", &ev_join);
    return make_work_from_join(ev_join, capturing, {outputBuffer}, {inputBuffer, outputBuffer},
                               c10d::OpType::ALLTOALL_BASE);
  }

  // Direct device-communicator extensions sharing this ProcessGroup's exact grt_comm_t*.
  uint64_t record_comm_event() const {
    if (size_ < 2) {
      grt_event_t* ev = nullptr;
      check_grt(grt_event_record_compute(get_context(state_->device_idx), &ev),
                "ProcessGroupGaudi::record_comm_event");
      return reinterpret_cast<uint64_t>(ev);
    }
    grt_comm_t* comm = require_comm();
    grt_event_t* ev = nullptr;
    check_grt(grt_event_record_comm(comm, &ev), "ProcessGroupGaudi::record_comm_event");
    return reinterpret_cast<uint64_t>(ev);
  }

  void wait_comm_event(uint64_t ev_ptr) const {
    TORCH_CHECK(ev_ptr != 0ull, "ProcessGroupGaudi::wait_comm_event: null event");
    if (size_ < 2) {
      check_grt(grt_stream_wait_event(get_context(state_->device_idx),
                                      reinterpret_cast<const grt_event_t*>(ev_ptr)),
                "ProcessGroupGaudi::wait_comm_event");
      return;
    }
    grt_comm_t* comm = require_comm();
    check_grt(grt_comm_wait_event(comm, reinterpret_cast<const grt_event_t*>(ev_ptr)),
              "ProcessGroupGaudi::wait_comm_event");
  }

  at::Tensor all_reduce_bf16_on_stream(const at::Tensor& send,
                                       const std::optional<at::Tensor>& recv_opt,
                                       bool on_comm_stream) {
    at::Tensor recv = (recv_opt.has_value() && recv_opt->defined()) ? *recv_opt : send;
    if (size_ < 2 || send.numel() == 0) {
      if (send.numel() > 0 && send.data_ptr() != recv.data_ptr()) recv.copy_(send);
      return recv;
    }
    return comm_all_reduce_bf16_impl(
        require_comm(), state_->device_idx, send, recv_opt, on_comm_stream,
        "ProcessGroupGaudi.all_reduce_bf16");
  }

  at::Tensor outplace_all_reduce(const at::Tensor& send,
                                 at::Tensor& recv,
                                 const std::string& reduce_op_str) {
    const char* where = "ProcessGroupGaudi.outplace_all_reduce";
    require_gaudi_device(send, where, state_->device_idx);
    require_gaudi_device(recv, where, state_->device_idx);
    TORCH_CHECK(recv.is_contiguous(), where, ": output tensor must be contiguous");
    TORCH_CHECK(send.scalar_type() == recv.scalar_type() && send.numel() == recv.numel(),
                where, ": send/recv dtype and numel must match");
    const c10d::ReduceOp red_op = parse_reduce_op_str(reduce_op_str, where);
    at::Tensor send_c = send.is_contiguous() ? send : send.contiguous();
    if (size_ < 2 || send_c.numel() == 0) {
      if (send_c.numel() > 0 && send_c.data_ptr() != recv.data_ptr()) recv.copy_(send_c);
      return recv;
    }
    if (send_c.scalar_type() == at::kBFloat16 && red_op == c10d::ReduceOp::SUM) {
      grt_context_t* ctx = get_context(state_->device_idx);
      ScopedProfScope prof_guard(ctx, "comm::outplace_all_reduce", GRT_PROF_COMM, 0u, 0u,
                                 tensor_nbytes(send_c));
      return comm_all_reduce_bf16_impl(
          require_comm(), state_->device_idx, send_c, recv, /*on_comm_stream=*/false, where);
    }
    if (send_c.data_ptr() != recv.data_ptr()) recv.copy_(send_c);
    std::vector<at::Tensor> vec{recv};
    c10d::AllreduceOptions opts{};
    opts.reduceOp = red_op;
    allreduce(vec, opts)->wait();
    return recv;
  }

  at::Tensor all_gather_v(
      const at::Tensor& send,
      const at::Tensor& recv,
      const std::vector<int64_t>& counts,
      bool on_comm_stream,
      const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot) {
    if (size_ < 2) {
      if (send.numel() > 0 && send.data_ptr() != recv.data_ptr()) {
        recv.view({-1}).narrow(0, 0, send.numel()).copy_(send.view({-1}));
      }
      return recv;
    }
    grt_context_t* ctx = get_context(state_->device_idx);
    ScopedProfScope prof_guard(ctx, "comm::all_gather_v", GRT_PROF_COMM, 0u, 0u,
                               tensor_nbytes(recv));
    return comm_all_gather_v_impl(
        require_comm(), state_->device_idx, static_cast<uint32_t>(rank_),
        static_cast<uint32_t>(size_), send, recv, counts, on_comm_stream, slice_slot,
        "ProcessGroupGaudi.all_gather_v");
  }

  at::Tensor reduce_scatter_v(
      const at::Tensor& send,
      const at::Tensor& recv,
      const std::vector<int64_t>& recv_counts,
      const std::string& reduce_op,
      bool on_comm_stream,
      const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot) {
    if (size_ < 2) {
      if (recv.numel() > 0 && send.data_ptr() != recv.data_ptr()) {
        recv.view({-1}).copy_(send.view({-1}).narrow(0, 0, recv.numel()));
      }
      return recv;
    }
    grt_context_t* ctx = get_context(state_->device_idx);
    ScopedProfScope prof_guard(ctx, "comm::reduce_scatter_v", GRT_PROF_COMM, 0u, 0u,
                               tensor_nbytes(send));
    return comm_reduce_scatter_v_impl(
        require_comm(), state_->device_idx, static_cast<uint32_t>(rank_),
        static_cast<uint32_t>(size_), send, recv, recv_counts,
        parse_reduce_op_str(reduce_op, "ProcessGroupGaudi.reduce_scatter_v"),
        on_comm_stream, slice_slot, "ProcessGroupGaudi.reduce_scatter_v");
  }

  at::Tensor all_to_all_v(
      const at::Tensor& send,
      const at::Tensor& recv,
      const std::vector<int64_t>& send_counts,
      const std::vector<int64_t>& recv_counts,
      bool on_comm_stream,
      const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot) {
    if (size_ < 2) {
      if (send.numel() > 0 && send.data_ptr() != recv.data_ptr()) {
        recv.view({-1}).narrow(0, 0, send.numel()).copy_(send.view({-1}));
      }
      return recv;
    }
    grt_context_t* ctx = get_context(state_->device_idx);
    ScopedProfScope prof_guard(ctx, "comm::all_to_all_v", GRT_PROF_COMM, 0u, 0u,
                               tensor_nbytes(send));
    return comm_all_to_all_v_impl(
        require_comm(), state_->device_idx, static_cast<uint32_t>(rank_),
        static_cast<uint32_t>(size_), send, recv, send_counts, recv_counts,
        on_comm_stream, slice_slot, "ProcessGroupGaudi.all_to_all_v");
  }

  // Converged Eager + Capture (including CommSliceSlot!) Fork-Join async collectives -> c10d::Work.
  c10::intrusive_ptr<c10d::Work> all_gather_v_async(
      const at::Tensor& recv,
      const at::Tensor& send,
      const std::vector<int64_t>& counts,
      const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot) {
    const char* where = "ProcessGroupGaudi.all_gather_v_async";
    at::Tensor send_c = send.is_contiguous() ? send : send.contiguous();
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    if (size_ < 2) {
      if (send_c.numel() > 0 && send_c.data_ptr() != recv.data_ptr()) {
        recv.view({-1}).narrow(0, 0, send_c.numel()).copy_(send_c.view({-1}));
      }
      return make_work(ctx, capturing, {recv}, c10d::OpType::_ALLGATHER_BASE, {send_c, recv});
    }
    ScopedProfScope prof_guard(ctx, "comm::all_gather_v_async", GRT_PROF_COMM, 0u, 0u,
                               tensor_nbytes(recv));
    grt_event_t* ev_join = nullptr;
    (void)comm_all_gather_v_impl(
        require_comm(), state_->device_idx, static_cast<uint32_t>(rank_),
        static_cast<uint32_t>(size_), send_c, recv, counts, /*on_comm_stream=*/false,
        slice_slot, where, &ev_join);
    return make_work_from_join(ev_join, capturing, {recv}, {send_c, recv},
                               c10d::OpType::_ALLGATHER_BASE);
  }

  c10::intrusive_ptr<c10d::Work> reduce_scatter_v_async(
      const at::Tensor& recv,
      const at::Tensor& send,
      const std::vector<int64_t>& recv_counts,
      const std::string& reduce_op_str,
      const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot) {
    const char* where = "ProcessGroupGaudi.reduce_scatter_v_async";
    const c10d::ReduceOp red_op = parse_reduce_op_str(reduce_op_str, where);
    at::Tensor send_c = send.is_contiguous() ? send : send.contiguous();
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    if (size_ < 2) {
      if (recv.numel() > 0 && send_c.data_ptr() != recv.data_ptr()) {
        recv.view({-1}).copy_(send_c.view({-1}).narrow(0, 0, recv.numel()));
      }
      return make_work(ctx, capturing, {recv}, c10d::OpType::_REDUCE_SCATTER_BASE, {send_c, recv});
    }
    ScopedProfScope prof_guard(ctx, "comm::reduce_scatter_v_async", GRT_PROF_COMM, 0u, 0u,
                               tensor_nbytes(send_c));
    grt_event_t* ev_join = nullptr;
    (void)comm_reduce_scatter_v_impl(
        require_comm(), state_->device_idx, static_cast<uint32_t>(rank_),
        static_cast<uint32_t>(size_), send_c, recv, recv_counts, red_op,
        /*on_comm_stream=*/false, slice_slot, where, &ev_join);
    if (ev_join != nullptr) {
      return make_work_from_join(ev_join, capturing, {recv}, {send_c, recv},
                                 c10d::OpType::_REDUCE_SCATTER_BASE);
    }
    return make_work(ctx, capturing, {recv}, c10d::OpType::_REDUCE_SCATTER_BASE, {send_c, recv});
  }

  c10::intrusive_ptr<c10d::Work> all_to_all_v_async(
      const at::Tensor& recv,
      const at::Tensor& send,
      const std::vector<int64_t>& send_counts,
      const std::vector<int64_t>& recv_counts,
      const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot) {
    const char* where = "ProcessGroupGaudi.all_to_all_v_async";
    at::Tensor send_c = send.is_contiguous() ? send : send.contiguous();
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    if (size_ < 2) {
      if (send_c.numel() > 0 && send_c.data_ptr() != recv.data_ptr()) {
        recv.view({-1}).narrow(0, 0, send_c.numel()).copy_(send_c.view({-1}));
      }
      return make_work(ctx, capturing, {recv}, c10d::OpType::ALLTOALL_BASE, {send_c, recv});
    }
    ScopedProfScope prof_guard(ctx, "comm::all_to_all_v_async", GRT_PROF_COMM, 0u, 0u,
                               tensor_nbytes(send_c));
    grt_event_t* ev_join = nullptr;
    (void)comm_all_to_all_v_impl(
        require_comm(), state_->device_idx, static_cast<uint32_t>(rank_),
        static_cast<uint32_t>(size_), send_c, recv, send_counts, recv_counts,
        /*on_comm_stream=*/false, slice_slot, where, &ev_join);
    return make_work_from_join(ev_join, capturing, {recv}, {send_c, recv},
                               c10d::OpType::ALLTOALL_BASE);
  }

  c10::intrusive_ptr<c10d::Work> all_reduce_async(
      at::Tensor& tensor,
      const std::string& reduce_op_str) {
    const char* where = "ProcessGroupGaudi.all_reduce_async";
    require_gaudi_device(tensor, where, state_->device_idx);
    TORCH_CHECK(tensor.is_contiguous(), where, ": tensor must be contiguous");
    const c10d::ReduceOp red_op = parse_reduce_op_str(reduce_op_str, where);
    if (size_ < 2 || tensor.numel() == 0) {
      return c10::make_intrusive<GaudiWork>(nullptr, std::vector<at::Tensor>{tensor},
                                            rank_, c10d::OpType::ALLREDUCE);
    }
    grt_comm_t* comm = require_comm();
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    ScopedProfScope prof_guard(ctx, "comm::all_reduce_async", GRT_PROF_COMM, 0u, 0u,
                               tensor_nbytes(tensor));
    if (tensor.scalar_type() == at::kBFloat16 && red_op == c10d::ReduceOp::SUM) {
      const grt_addr_t addr = resolve_tensor_addr(state_->device_idx, tensor);
      // Keep <=256 KiB payloads on 1-RTT Direct-Inbox instead of forcing 3-RTT RS+AG;
      // larger payloads fork onto comm_stream for full Compute || NIC overlap.
      const uint32_t force_comm = (tensor_nbytes(tensor) > 256u * 1024u) ? 1u : 0u;
      pin_or_defer_addr(state_->device_idx, capturing, /*on_comm_stream=*/force_comm != 0u, addr);
      grt_event_t* ev_join = nullptr;
      const int32_t rc = grt_comm_all_reduce_bf16_sum_async(
          comm, ctx, addr, addr, static_cast<size_t>(tensor.numel()),
          force_comm, &ev_join);
      check_grt(rc, where);
      if (ev_join != nullptr) {
        return make_work_from_join(ev_join, capturing, {tensor}, {tensor}, c10d::OpType::ALLREDUCE);
      }
      return make_work(ctx, capturing, {tensor}, c10d::OpType::ALLREDUCE, {tensor});
    }
    std::vector<at::Tensor> vec{tensor};
    c10d::AllreduceOptions opts{};
    opts.reduceOp = red_op;
    return allreduce(vec, opts);
  }

  at::Tensor all_reduce_deterministic(const at::Tensor& send,
                                      const std::optional<at::Tensor>& recv_opt) {
    if (size_ < 2) {
      at::Tensor recv = (recv_opt.has_value() && recv_opt->defined()) ? *recv_opt : send;
      if (send.numel() > 0 && recv.data_ptr() != send.data_ptr()) {
        recv.copy_(send);
      }
      return recv;
    }
    return comm_all_reduce_impl(
        require_comm(), state_->device_idx, send, recv_opt,
        /*on_comm_stream=*/false, /*deterministic_fp32=*/true,
        "ProcessGroupGaudi.all_reduce_deterministic");
  }

  at::Tensor reduce_scatter_deterministic(const at::Tensor& send,
                                          const at::Tensor& recv) {
    if (size_ < 2) {
      if (recv.numel() > 0 && recv.data_ptr() != send.data_ptr()) {
        recv.view({-1}).copy_(send.view({-1}));
      }
      return recv;
    }
    return comm_reduce_scatter_impl(
        require_comm(), state_->device_idx, static_cast<uint32_t>(size_), send, recv,
        /*on_comm_stream=*/false, /*deterministic_fp32=*/true,
        "ProcessGroupGaudi.reduce_scatter_deterministic");
  }

  bool supportsCoalescing() const override { return true; }

  void startCoalescing() override {
    TORCH_CHECK(!coalescing_, "ProcessGroupGaudi::startCoalescing: nested coalescing not supported");
    coalescing_ = true;
    coalesced_p2p_.clear();
  }

  c10::intrusive_ptr<c10d::Work> endCoalescing() override {
    TORCH_CHECK(coalescing_, "ProcessGroupGaudi::endCoalescing: not inside coalescing scope");
    coalescing_ = false;
    std::vector<PendingP2pOp> ops = std::move(coalesced_p2p_);
    coalesced_p2p_.clear();
    if (ops.empty()) {
      grt_context_t* ctx = get_context(state_->device_idx);
      const bool capturing = (grt_context_is_capturing(ctx) == 1);
      return make_work(ctx, capturing, {}, c10d::OpType::COALESCED);
    }
    return execute_p2p_batch(std::move(ops), c10d::OpType::COALESCED);
  }

  c10::intrusive_ptr<c10d::Work> send(
      std::vector<at::Tensor>& tensors,
      int dstRank,
      int tag) override {
    const char* where = "ProcessGroupGaudi::send";
    TORCH_CHECK(tensors.size() == 1, where, ": single tensor required");
    TORCH_CHECK(dstRank >= 0 && dstRank < size_, where, ": dstRank out of range");
    require_gaudi_device(tensors[0], where, state_->device_idx);
    at::Tensor t = tensors[0].is_contiguous() ? tensors[0] : tensors[0].contiguous();
    if (coalescing_) {
      coalesced_p2p_.push_back(PendingP2pOp{/*is_recv=*/false, dstRank, static_cast<int32_t>(tag), std::move(t)});
      return c10::make_intrusive<GaudiWork>(nullptr, std::vector<at::Tensor>{},
                                            rank_, c10d::OpType::SEND);
    }
    std::vector<PendingP2pOp> ops;
    ops.push_back(PendingP2pOp{/*is_recv=*/false, dstRank, static_cast<int32_t>(tag), std::move(t)});
    return execute_p2p_batch(std::move(ops), c10d::OpType::SEND);
  }

  c10::intrusive_ptr<c10d::Work> recv(
      std::vector<at::Tensor>& tensors,
      int srcRank,
      int tag) override {
    const char* where = "ProcessGroupGaudi::recv";
    TORCH_CHECK(tensors.size() == 1, where, ": single tensor required");
    TORCH_CHECK(srcRank >= 0 && srcRank < size_, where, ": srcRank out of range");
    require_gaudi_device(tensors[0], where, state_->device_idx);
    TORCH_CHECK(tensors[0].is_contiguous(), where, ": contiguous output tensor required");
    if (coalescing_) {
      coalesced_p2p_.push_back(PendingP2pOp{/*is_recv=*/true, srcRank, static_cast<int32_t>(tag), tensors[0]});
      return c10::make_intrusive<GaudiWork>(nullptr, std::vector<at::Tensor>{tensors[0]},
                                            rank_, c10d::OpType::RECV);
    }
    std::vector<PendingP2pOp> ops;
    ops.push_back(PendingP2pOp{/*is_recv=*/true, srcRank, static_cast<int32_t>(tag), tensors[0]});
    return execute_p2p_batch(std::move(ops), c10d::OpType::RECV);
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
                                           c10d::OpType op,
                                           std::vector<at::Tensor> keep_tensors = {}) {
    grt_event_t* ev = nullptr;
    if (!capturing) {
      check_grt(grt_event_record_compute(ctx, &ev), "ProcessGroupGaudi record event");
    }
    return c10::make_intrusive<GaudiWork>(ev, std::move(outputs), rank_, op, state_->device_idx,
                                          /*needs_stream_join=*/false,
                                          /*is_capture_token=*/capturing,
                                          std::move(keep_tensors));
  }

  c10::intrusive_ptr<c10d::Work> make_work_from_join(
      grt_event_t* ev_join,
      bool capturing,
      std::vector<at::Tensor> outputs,
      std::vector<at::Tensor> keep_tensors,
      c10d::OpType op) {
    return c10::make_intrusive<GaudiWork>(
        ev_join, std::move(outputs), rank_, op, state_->device_idx,
        /*needs_stream_join=*/ev_join != nullptr, /*is_capture_token=*/capturing,
        std::move(keep_tensors));
  }

  struct PendingP2pOp {
    bool is_recv = false;
    int peer = 0;
    int32_t tag = 0;
    at::Tensor tensor;
  };

  c10::intrusive_ptr<c10d::Work> execute_p2p_batch(std::vector<PendingP2pOp> ops,
                                                   c10d::OpType op_type) {
    const char* where = "ProcessGroupGaudi::p2p";
    grt_context_t* ctx = get_context(state_->device_idx);
    const bool capturing = (grt_context_is_capturing(ctx) == 1);
    TORCH_CHECK(!capturing, where, ": P2P send/recv is not supported during graph capture");
    if (size_ < 2) {
      std::unordered_map<int32_t, std::deque<at::Tensor>> self_sends_by_tag;
      std::vector<std::pair<int32_t, at::Tensor>> self_recvs;
      size_t num_sends = 0u;
      for (const auto& op : ops) {
        TORCH_CHECK(op.peer == 0, where, ": peer out of range for world_size=1");
        if (op.is_recv) {
          self_recvs.emplace_back(op.tag, op.tensor);
        } else {
          self_sends_by_tag[op.tag].push_back(op.tensor);
          ++num_sends;
        }
      }
      TORCH_CHECK(num_sends == self_recvs.size(),
                  where, ": unmatched self-send/self-recv count");
      std::vector<at::Tensor> outputs;
      outputs.reserve(self_recvs.size());
      for (const auto& rv : self_recvs) {
        auto it = self_sends_by_tag.find(rv.first);
        TORCH_CHECK(it != self_sends_by_tag.end() && !it->second.empty(),
                    where, ": unmatched self-recv tag=", rv.first);
        at::Tensor s_t = it->second.front();
        it->second.pop_front();
        const size_t sb = tensor_nbytes(s_t);
        const size_t rb = tensor_nbytes(rv.second);
        TORCH_CHECK(sb == rb, where, ": self-copy byte size mismatch for tag=", rv.first);
        if (sb > 0 && s_t.data_ptr() != rv.second.data_ptr()) {
          rv.second.view(at::kByte).copy_(s_t.view(at::kByte));
        }
        outputs.push_back(rv.second);
      }
      return make_work(ctx, /*capturing=*/false, std::move(outputs), op_type);
    }

    grt_comm_t* comm = require_comm();
    std::vector<grt_p2p_op_t> grt_ops;
    std::vector<at::Tensor> outputs;
    std::vector<at::Tensor> keep;
    grt_ops.reserve(ops.size());
    keep.reserve(ops.size());
    uint64_t tx_bytes = 0ull;
    for (const auto& op : ops) {
      const size_t nb = tensor_nbytes(op.tensor);
      grt_addr_t addr{};
      if (nb > 0u) {
        addr = resolve_tensor_addr(state_->device_idx, op.tensor);
        pin_or_defer_addr(state_->device_idx, /*capturing=*/false,
                          /*on_comm_stream=*/(op.peer != rank_), addr);
      }
      grt_ops.push_back(grt_p2p_op_t{
          op.is_recv ? 1u : 0u,
          static_cast<uint32_t>(op.peer),
          addr,
          nb,
          op.tag,
          0u,
      });
      if (op.is_recv) {
        outputs.push_back(op.tensor);
      } else {
        tx_bytes += nb;
      }
      keep.push_back(op.tensor);
    }
    ScopedProfScope prof_guard(ctx, "comm::p2p_batch", GRT_PROF_COMM, 0u, 0u, tx_bytes);
    grt_p2p_work_t* p2p_work = nullptr;
    check_grt(grt_comm_p2p_batch_submit(comm, ctx, grt_ops.data(), grt_ops.size(), &p2p_work), where);
    if (p2p_work != nullptr) {
      return c10::make_intrusive<GaudiWork>(
          /*ev=*/nullptr, std::move(outputs), rank_, op_type, state_->device_idx,
          /*needs_stream_join=*/true, /*is_capture_token=*/false, std::move(keep), p2p_work);
    }
    return make_work(ctx, /*capturing=*/false, std::move(outputs), op_type, std::move(keep));
  }

  std::shared_ptr<PgCommState> state_;
  std::shared_ptr<GaudiCommAllocator> mem_allocator_;
  bool coalescing_ = false;
  std::vector<PendingP2pOp> coalesced_p2p_;
};

}  // namespace

void register_comm_bindings(py::module_& m) {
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
    check_sync_allowed("event_sync");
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
    if (rc < 0) check_grt(rc, "grt_event_query");
    return rc != 0;
  }, py::arg("event_handle"));

  m.def("event_destroy", [](uint64_t ev_ptr) {
    if (ev_ptr != 0ull) {
      grt_event_destroy(reinterpret_cast<grt_event_t*>(ev_ptr));
    }
  }, py::arg("event_handle"));

  // Direct Multi-Card Scale-Up Communicator (delegates to unified helpers above)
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
                            bool on_comm_stream,
                            bool deterministic_fp32) -> at::Tensor {
        return comm_all_reduce_impl(
            require_live_comm(c, "Comm.all_reduce"), c.device_idx, send, recv_opt,
            on_comm_stream, deterministic_fp32, "Comm.all_reduce");
      }, py::arg("send"), py::arg("recv") = py::none(), py::arg("on_comm_stream") = false,
         py::arg("deterministic_fp32") = false,
         py::call_guard<py::gil_scoped_release>())
      .def("reduce_scatter", [](TorchGaudiCommHandle& c,
                                const at::Tensor& send,
                                const at::Tensor& recv,
                                bool on_comm_stream,
                                bool deterministic_fp32) -> at::Tensor {
        return comm_reduce_scatter_impl(
            require_live_comm(c, "Comm.reduce_scatter"), c.device_idx, c.world_size,
            send, recv, on_comm_stream, deterministic_fp32, "Comm.reduce_scatter");
      }, py::arg("send"), py::arg("recv"), py::arg("on_comm_stream") = false,
         py::arg("deterministic_fp32") = false,
         py::call_guard<py::gil_scoped_release>())
      .def("all_gather", [](TorchGaudiCommHandle& c,
                            const at::Tensor& send,
                            const at::Tensor& recv,
                            bool on_comm_stream) -> at::Tensor {
        return comm_all_gather_bytes_impl(
            require_live_comm(c, "Comm.all_gather"), c.device_idx, c.world_size,
            send, recv, on_comm_stream, "Comm.all_gather");
      }, py::arg("send"), py::arg("recv"), py::arg("on_comm_stream") = false,
         py::call_guard<py::gil_scoped_release>())
      .def("all_to_all", [](TorchGaudiCommHandle& c,
                            const at::Tensor& send,
                            const at::Tensor& recv) -> at::Tensor {
        return comm_all_to_all_bytes_impl(
            require_live_comm(c, "Comm.all_to_all"), c.device_idx, c.world_size,
            send, recv, "Comm.all_to_all");
      }, py::arg("send"), py::arg("recv"),
         py::call_guard<py::gil_scoped_release>())
      .def("broadcast", [](TorchGaudiCommHandle& c,
                           const at::Tensor& tensor,
                           int root,
                           bool on_comm_stream) -> at::Tensor {
        return comm_broadcast_bytes_impl(
            require_live_comm(c, "Comm.broadcast"), c.device_idx, c.world_size,
            tensor, root, on_comm_stream, "Comm.broadcast");
      }, py::arg("tensor"), py::arg("root") = 0, py::arg("on_comm_stream") = false,
         py::call_guard<py::gil_scoped_release>())
      .def("all_gather_v", [](TorchGaudiCommHandle& c,
                              const at::Tensor& send,
                              const at::Tensor& recv,
                              const std::vector<int64_t>& counts,
                              bool on_comm_stream,
                              const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot) -> at::Tensor {
        return comm_all_gather_v_impl(
            require_live_comm(c, "Comm.all_gather_v"), c.device_idx, c.rank, c.world_size,
            send, recv, counts, on_comm_stream, slice_slot, "Comm.all_gather_v");
      }, py::arg("send"), py::arg("recv"), py::arg("counts"),
         py::arg("on_comm_stream") = false, py::arg("slice_slot") = py::none(),
         py::call_guard<py::gil_scoped_release>())
      .def("reduce_scatter_v", [](TorchGaudiCommHandle& c,
                                  const at::Tensor& send,
                                  const at::Tensor& recv,
                                  const std::vector<int64_t>& recv_counts,
                                  const std::string& reduce_op,
                                  bool on_comm_stream,
                                  const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot) -> at::Tensor {
        return comm_reduce_scatter_v_impl(
            require_live_comm(c, "Comm.reduce_scatter_v"), c.device_idx, c.rank, c.world_size,
            send, recv, recv_counts, parse_reduce_op_str(reduce_op, "Comm.reduce_scatter_v"),
            on_comm_stream, slice_slot, "Comm.reduce_scatter_v");
      }, py::arg("send"), py::arg("recv"), py::arg("recv_counts"),
         py::arg("reduce_op") = "sum", py::arg("on_comm_stream") = false,
         py::arg("slice_slot") = py::none(),
         py::call_guard<py::gil_scoped_release>())
      .def("all_to_all_v", [](TorchGaudiCommHandle& c,
                              const at::Tensor& send,
                              const at::Tensor& recv,
                              const std::vector<int64_t>& send_counts,
                              const std::vector<int64_t>& recv_counts,
                              bool on_comm_stream,
                              const std::optional<std::tuple<uint64_t, uint32_t>>& slice_slot) -> at::Tensor {
        return comm_all_to_all_v_impl(
            require_live_comm(c, "Comm.all_to_all_v"), c.device_idx, c.rank, c.world_size,
            send, recv, send_counts, recv_counts, on_comm_stream, slice_slot, "Comm.all_to_all_v");
      }, py::arg("send"), py::arg("recv"), py::arg("send_counts"), py::arg("recv_counts"),
         py::arg("on_comm_stream") = false, py::arg("slice_slot") = py::none(),
         py::call_guard<py::gil_scoped_release>());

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
      }, py::arg("numel"), py::arg("dtype") = at::kBFloat16)
      .def("record_event", &ProcessGroupGaudi::record_comm_event)
      .def("wait_event", &ProcessGroupGaudi::wait_comm_event, py::arg("event_handle"))
      .def("all_reduce_bf16", &ProcessGroupGaudi::all_reduce_bf16_on_stream,
           py::arg("send"), py::arg("recv") = py::none(), py::arg("on_comm_stream") = false,
           py::call_guard<py::gil_scoped_release>())
      .def("all_reduce_deterministic", &ProcessGroupGaudi::all_reduce_deterministic,
           py::arg("send"), py::arg("recv") = py::none(),
           py::call_guard<py::gil_scoped_release>())
      .def("reduce_scatter_deterministic", &ProcessGroupGaudi::reduce_scatter_deterministic,
           py::arg("send"), py::arg("recv"),
           py::call_guard<py::gil_scoped_release>())
      .def("outplace_all_reduce", &ProcessGroupGaudi::outplace_all_reduce,
           py::arg("send"), py::arg("recv"), py::arg("reduce_op") = "sum",
           py::call_guard<py::gil_scoped_release>())
      .def("all_gather_v", &ProcessGroupGaudi::all_gather_v,
           py::arg("send"), py::arg("recv"), py::arg("counts"),
           py::arg("on_comm_stream") = false, py::arg("slice_slot") = py::none(),
           py::call_guard<py::gil_scoped_release>())
      .def("reduce_scatter_v", &ProcessGroupGaudi::reduce_scatter_v,
           py::arg("send"), py::arg("recv"), py::arg("recv_counts"),
           py::arg("reduce_op") = "sum", py::arg("on_comm_stream") = false,
           py::arg("slice_slot") = py::none(),
           py::call_guard<py::gil_scoped_release>())
      .def("all_to_all_v", &ProcessGroupGaudi::all_to_all_v,
           py::arg("send"), py::arg("recv"), py::arg("send_counts"), py::arg("recv_counts"),
           py::arg("on_comm_stream") = false, py::arg("slice_slot") = py::none(),
           py::call_guard<py::gil_scoped_release>())
      .def("all_gather_v_async", &ProcessGroupGaudi::all_gather_v_async,
           py::arg("recv"), py::arg("send"), py::arg("counts"),
           py::arg("slice_slot") = py::none(),
           py::call_guard<py::gil_scoped_release>())
      .def("reduce_scatter_v_async", &ProcessGroupGaudi::reduce_scatter_v_async,
           py::arg("recv"), py::arg("send"), py::arg("recv_counts"),
           py::arg("reduce_op") = "sum", py::arg("slice_slot") = py::none(),
           py::call_guard<py::gil_scoped_release>())
      .def("all_to_all_v_async", &ProcessGroupGaudi::all_to_all_v_async,
           py::arg("recv"), py::arg("send"), py::arg("send_counts"), py::arg("recv_counts"),
           py::arg("slice_slot") = py::none(),
           py::call_guard<py::gil_scoped_release>())
      .def("all_reduce_async", &ProcessGroupGaudi::all_reduce_async,
           py::arg("tensor"), py::arg("reduce_op") = "sum",
           py::call_guard<py::gil_scoped_release>());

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
