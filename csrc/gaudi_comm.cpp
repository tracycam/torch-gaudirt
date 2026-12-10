// SPDX-License-Identifier: Apache-2.0
// Multi-card Scale-Up Communicator (`torch.gaudi.Comm`) and Cross-Stream Event
// (`torch.gaudi.Event`) bindings directly over GaudiRT L3a C11 ABI (`libgaudirt_c.so`).
// Supports sequential AllReduce AND Fork-Join single-graph Compute || Comm overlap
// with transparent `g.mark_param()` PatchSlot hot-patching.
#include "gaudi_runtime.hpp"

#include <torch/extension.h>

#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace torch_gaudirt {

namespace {

int resolve_dev_comm(int device_idx) {
  return (device_idx < 0) ? current_device() : device_idx;
}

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

}  // namespace

void register_comm_bindings(py::module_& m) {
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

  m.def("event_destroy", [](uint64_t ev_ptr) {
    if (ev_ptr != 0ull) {
      grt_event_destroy(reinterpret_cast<grt_event_t*>(ev_ptr));
    }
  }, py::arg("event_handle"));

  // Multi-card Scale-Up Communicator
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
                    "Comm.all_reduce: send/recv numel mismatch (",
                    send.numel(), " vs ", recv.numel(), ")");

        grt_context_t* ctx = get_context(c.device_idx);
        const grt_addr_t s_addr = resolve_tensor_addr(c.device_idx, send);
        const grt_addr_t r_addr = resolve_tensor_addr(c.device_idx, recv);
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
      }, py::arg("send"), py::arg("recv") = py::none(), py::arg("on_comm_stream") = false);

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
}

}  // namespace torch_gaudirt
