# SPDX-License-Identifier: Apache-2.0
"""Formal `torch.compile(backend="gaudi")` AOTAutograd-to-VLIW compiler backend.

Strictly layered 4-stage architecture:
  1. PyTorch `aot_autograd` (Functionalization) owns ALL Python semantics:
     in-place mutations, view/alias tracking, overlapping inputs, `out=` writes,
     and copy-back epilogues, producing a canonical functional ATen FX graph.
  2. Stage 1 (`_build_semantic_graph`) constructs an immutable read-only
     `_SemanticGraph` with normalized logical ops (absorbing covered wrapper
     nodes such as `native_layer_norm + getitem(0)`), exact ATen right-aligned
     broadcasting, and logical producer/consumer liveness edges.
  3. Stage 2 (`_plan_partitions`) produces a single partition map
     `partition[node_id] = cluster_id` via incremental O(N) chain / O((V+E) log V)
     DAG clustering, exact `D(v) = R(v) + max_{u in Pred(v) ∩ C} D(u)` reduction
     depth, logical live outputs, physical HBM/launch cost checks, and hardware
     limits queried directly from `_C.codegen_limits()`.
  4. Stage 3 (`_emit_execution_graph`) runs Kahn topological sort over the
     contracted cluster DAG and emits a brand-new `fx.GraphModule` in a single
     linear pass — zero in-place FX patching, zero mutation of the original
     graph on fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import logging
import math
import operator
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.fx as fx

from . import _C

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Authoritative Hardware Limits (single source of truth from C++ bridge)
# ---------------------------------------------------------------------------

def _get_codegen_limits() -> Tuple[int, int, int]:
    if hasattr(_C, "codegen_limits"):
        lim = _C.codegen_limits()
        return (int(lim["max_tensors"]), int(lim["max_srfs"]), int(lim["max_reduce_stages"]))
    return (16, 20, 2)


# ---------------------------------------------------------------------------
# Compile Telemetry
# ---------------------------------------------------------------------------

_COMPILE_STATS: Dict[str, int] = {
    "graphs_compiled": 0,
    "fused_kernels": 0,
    "nodes_fused": 0,
    "clusters_rejected": 0,
    "vliw_compile_fallbacks": 0,
    "graph_fallbacks": 0,
    "eliminated_hbm_bytes": 0,
    "compile_time_us": 0,
}


def get_compile_stats() -> Dict[str, int]:
    """Return cumulative FX-to-VLIW compilation statistics."""
    return dict(_COMPILE_STATS)


def reset_compile_stats() -> None:
    """Reset cumulative FX-to-VLIW compilation statistics."""
    for k in _COMPILE_STATS:
        _COMPILE_STATS[k] = 0


class _CodegenRunner(torch.nn.Module):
    """Thin nn.Module owner for a compiled GaudiRT VLIW `CodegenKernel` inside an FX graph."""

    def __init__(self, kernel: Any) -> None:
        super().__init__()
        self._kernel = kernel

    def forward(self, inputs: List[torch.Tensor], srfs: List[float]) -> Any:
        return self._kernel.run(inputs, srfs)


# ---------------------------------------------------------------------------
# Helpers: FakeTensor / SymInt Metadata & ATen Right-Aligned Broadcasting
# ---------------------------------------------------------------------------

_DTYPE_TO_CODE: Dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.bool: "bool",
    torch.uint8: "uint8",
}
_DTYPE_ITEMSIZE: Dict[str, int] = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "bool": 1,
    "uint8": 1,
    "fp8": 1,
}
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_TO_CODE[torch.float8_e4m3fn] = "fp8"

_FLOAT_DTYPES: Set[torch.dtype] = {torch.bfloat16, torch.float16, torch.float32}
if hasattr(torch, "float8_e4m3fn"):
    _FLOAT_DTYPES.add(torch.float8_e4m3fn)


def _node_val(node: Any) -> Any:
    if not isinstance(node, fx.Node):
        return None
    meta = node.meta
    if "example_value" in meta:
        return meta["example_value"]
    return meta.get("val", None)


def _is_gaudi_tensor(val: Any) -> bool:
    return isinstance(val, torch.Tensor) and val.device.type == "gaudi"


def _is_contiguous_gaudi_tensor(val: Any) -> bool:
    if not _is_gaudi_tensor(val):
        return False
    try:
        return bool(val.is_contiguous())
    except Exception:
        return False


def _dtype_code(dt: torch.dtype) -> Optional[str]:
    return _DTYPE_TO_CODE.get(dt, None)


def _dim_eq(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except Exception:
        return False


def _dim_is_one(d: Any) -> bool:
    return isinstance(d, int) and d == 1


def _shape_eq(s1: Sequence[Any], s2: Sequence[Any]) -> bool:
    if len(s1) != len(s2):
        return False
    return all(_dim_eq(a, b) for a, b in zip(s1, s2))


def _is_const_scalar(x: Any) -> bool:
    if isinstance(x, bool):
        return True
    if isinstance(x, (int, float)):
        return math.isfinite(float(x))
    return False


def _is_dynamic_scalar_node(node: Any) -> bool:
    if not isinstance(node, fx.Node):
        return False
    v = _node_val(node)
    return isinstance(v, (int, float, torch.SymInt, torch.SymFloat))


def _norm_last_dim(dim: Any, ndim: int) -> bool:
    if isinstance(dim, int):
        d = dim if dim >= 0 else ndim + dim
        return d == ndim - 1
    if isinstance(dim, (list, tuple)) and len(dim) == 1 and isinstance(dim[0], int):
        d = dim[0] if dim[0] >= 0 else ndim + dim[0]
        return d == ndim - 1
    return False


def _has_mutable_schema(node: fx.Node) -> bool:
    """Check PyTorch OpOverload schema for any unfunctionalized mutable custom op."""
    if node.op != "call_function":
        return False
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return False
    try:
        return bool(schema.is_mutable)
    except Exception:
        return True


def _extract_nodes(obj: Any) -> List[fx.Node]:
    out: List[fx.Node] = []

    def visit(x: Any) -> None:
        if isinstance(x, fx.Node):
            out.append(x)
        elif isinstance(x, (list, tuple)):
            for item in x:
                visit(item)
        elif isinstance(x, dict):
            for item in x.values():
                visit(item)

    visit(obj)
    return out


def _concrete_tensor_bytes(val: Any) -> Optional[int]:
    if not isinstance(val, torch.Tensor):
        return None
    dt = _dtype_code(val.dtype)
    if dt is None:
        return None
    numel = 1
    for d in val.shape:
        if not isinstance(d, int):
            return None
        numel *= d
    return numel * _DTYPE_ITEMSIZE[dt]


def _classify_bcast(tensor_shape: Sequence[Any], anchor_shape: Sequence[Any]) -> Optional[str]:
    """Classify `tensor_shape` under exact ATen right-aligned broadcasting to `anchor_shape`.

    PyTorch/ATen broadcasts by right-aligning shapes (left-padding the shorter shape with 1s):
      - `Full2D`: `tensor_shape == anchor_shape`
      - `ColVec`: left-padded shape is `(1, ..., 1, cols)` (e.g. `(cols,)` or `(1, cols)` vs `(R, cols)`)
      - `RowVec`: left-padded shape is `(*lead, 1)` (e.g. `(R, 1)` vs `(R, cols)`)
    """
    if len(tensor_shape) > len(anchor_shape):
        return None
    if len(anchor_shape) == 0:
        return "full" if len(tensor_shape) == 0 else None
    if _shape_eq(tensor_shape, anchor_shape):
        return "full"

    padded = (1,) * (len(anchor_shape) - len(tensor_shape)) + tuple(tensor_shape)
    lead = anchor_shape[:-1]
    cols = anchor_shape[-1]

    if _dim_eq(padded[-1], cols) and all(_dim_is_one(d) for d in padded[:-1]):
        return "col"
    if _dim_is_one(padded[-1]) and _shape_eq(padded[:-1], lead):
        return "row"
    return None


# ---------------------------------------------------------------------------
# Canonical ATen Op Dispatch & Semantic Normalization (Stage 1)
# ---------------------------------------------------------------------------

def _build_aten_op_map() -> Dict[Any, str]:
    aten = torch.ops.aten
    m: Dict[Any, str] = {
        aten.add.Tensor: "add",
        aten.add.Scalar: "add",
        aten.sub.Tensor: "sub",
        aten.sub.Scalar: "sub",
        aten.mul.Tensor: "mul",
        aten.mul.Scalar: "mul",
        aten.div.Tensor: "div",
        aten.div.Scalar: "div",
        aten.minimum.default: "min",
        aten.maximum.default: "max",
        aten.eq.Tensor: "cmp_eq",
        aten.eq.Scalar: "cmp_eq",
        aten.ne.Tensor: "cmp_ne",
        aten.ne.Scalar: "cmp_ne",
        aten.lt.Tensor: "cmp_lt",
        aten.lt.Scalar: "cmp_lt",
        aten.le.Tensor: "cmp_le",
        aten.le.Scalar: "cmp_le",
        aten.gt.Tensor: "cmp_gt",
        aten.gt.Scalar: "cmp_gt",
        aten.ge.Tensor: "cmp_ge",
        aten.ge.Scalar: "cmp_ge",
        aten.logical_and.default: "logical_and",
        aten.logical_or.default: "logical_or",
        aten.neg.default: "neg",
        aten.abs.default: "abs",
        aten.exp.default: "exp",
        aten.log.default: "log",
        aten.reciprocal.default: "rcp",
        aten.rsqrt.default: "rsqrt",
        aten.sqrt.default: "sqrt",
        aten.sigmoid.default: "sigmoid",
        aten.tanh.default: "tanh",
        aten.silu.default: "silu",
        aten.relu.default: "relu",
        aten.sin.default: "sin",
        aten.cos.default: "cos",
        aten.square.default: "square",
        aten.logical_not.default: "logical_not",
        aten.gelu.default: "gelu",
        aten.softplus.default: "softplus",
        aten.pow.Tensor_Scalar: "pow",
        aten.clamp.default: "clamp",
        aten.clamp_min.default: "clamp_min",
        aten.clamp_max.default: "clamp_max",
        aten.where.self: "where",
        aten._to_copy.default: "to",
        aten.clone.default: "clone",
        aten.sum.dim_IntList: "sum",
        aten.mean.dim: "mean",
        aten.amax.default: "amax",
        aten.amin.default: "amin",
        aten._softmax.default: "softmax",
        aten.softmax.int: "softmax",
        aten.layer_norm.default: "f_layer_norm",
    }
    if hasattr(aten, "rms_norm") and hasattr(aten.rms_norm, "default"):
        m[aten.rms_norm.default] = "f_rms_norm"
    if hasattr(torch.ops, "gaudi") and hasattr(torch.ops.gaudi, "rms_norm"):
        m[torch.ops.gaudi.rms_norm.default] = "gaudi_rms_norm"
    return m


_ATEN_OP_MAP: Optional[Dict[Any, str]] = None


def _get_aten_op_map() -> Dict[Any, str]:
    global _ATEN_OP_MAP
    if _ATEN_OP_MAP is None:
        _ATEN_OP_MAP = _build_aten_op_map()
    return _ATEN_OP_MAP


_UNARY_OPS = frozenset(
    {
        "neg",
        "abs",
        "exp",
        "log",
        "rcp",
        "rsqrt",
        "sqrt",
        "sigmoid",
        "tanh",
        "silu",
        "relu",
        "sin",
        "cos",
        "logical_not",
        "square",
    }
)
_BINARY_OPS = frozenset(
    {
        "add",
        "sub",
        "mul",
        "div",
        "min",
        "max",
        "cmp_eq",
        "cmp_ne",
        "cmp_lt",
        "cmp_le",
        "cmp_gt",
        "cmp_ge",
        "logical_and",
        "logical_or",
    }
)


@dataclass
class _NodeSpec:
    node: fx.Node
    op_kind: str
    anchor_shape: Tuple[Any, ...]
    out_dtype: str
    is_row_scalar_out: bool = False
    keepdim: bool = False
    reduce_stages: int = 0
    # Operands: ("tensor", fx.Node) | ("const", float) | ("srf", fx.Node) | ("split", fx.Node, half_idx)
    operands: List[Tuple[Any, ...]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)
    self_profitable: bool = False
    op_weight: int = 1
    # Auxiliary raw FX nodes absorbed by this logical op (e.g. `native_layer_norm` parent).
    covered_fx_nodes: Tuple[fx.Node, ...] = ()


def _detect_split_half(node: fx.Node) -> Optional[Tuple[fx.Node, int, Tuple[Any, ...], str]]:
    """Detect `getitem(aten.split.Tensor(x, cols, -1), 0|1)` or `getitem(aten.chunk.default(x, 2, -1), 0|1)`."""
    if node.op != "call_function" or node.target is not operator.getitem:
        return None
    if len(node.args) != 2 or not isinstance(node.args[0], fx.Node):
        return None
    idx = node.args[1]
    if not isinstance(idx, int) or idx not in (0, 1):
        return None
    parent = node.args[0]
    out_v = _node_val(node)
    if not _is_gaudi_tensor(out_v):
        return None
    dt = _dtype_code(out_v.dtype)
    if dt is None:
        return None

    is_half_split = False
    src_node: Optional[fx.Node] = None
    dim_arg: Any = None
    if parent.op == "call_function" and parent.target is torch.ops.aten.split.Tensor:
        if len(parent.args) >= 2 and isinstance(parent.args[0], fx.Node):
            src_node = parent.args[0]
            split_size = parent.args[1]
            dim_arg = parent.args[2] if len(parent.args) >= 3 else parent.kwargs.get("dim", 0)
            if _dim_eq(split_size, out_v.shape[-1]):
                is_half_split = True
    elif parent.op == "call_function" and parent.target is torch.ops.aten.chunk.default:
        if len(parent.args) >= 2 and isinstance(parent.args[0], fx.Node) and parent.args[1] == 2:
            src_node = parent.args[0]
            dim_arg = parent.args[2] if len(parent.args) >= 3 else parent.kwargs.get("dim", 0)
            is_half_split = True

    if not is_half_split or src_node is None:
        return None
    src_v = _node_val(src_node)
    if not _is_contiguous_gaudi_tensor(src_v) or src_v.ndim < 1:
        return None
    if not isinstance(dim_arg, int):
        return None
    norm_dim = dim_arg if dim_arg >= 0 else src_v.ndim + dim_arg
    if norm_dim != src_v.ndim - 1:
        return None
    if not _dim_eq(out_v.shape[-1] * 2, src_v.shape[-1]):
        return None
    if not _shape_eq(out_v.shape[:-1], src_v.shape[:-1]):
        return None
    return (src_node, idx, tuple(out_v.shape), dt)


def _detect_native_layer_norm_out(node: fx.Node) -> Optional[_NodeSpec]:
    """Normalize `getitem(aten.native_layer_norm.default(x, [C], w, b, eps), 0)` when mean/rstd unused."""
    if node.op != "call_function" or node.target is not operator.getitem:
        return None
    if len(node.args) != 2 or node.args[1] != 0 or not isinstance(node.args[0], fx.Node):
        return None
    parent = node.args[0]
    if parent.op != "call_function" or parent.target is not torch.ops.aten.native_layer_norm.default:
        return None
    if len(parent.users) != 1:
        return None
    out_val = _node_val(node)
    if not _is_contiguous_gaudi_tensor(out_val):
        return None
    out_dt = _dtype_code(out_val.dtype)
    if out_dt is None:
        return None
    args = parent.args
    kwargs = parent.kwargs
    if len(args) < 2 or not isinstance(args[0], fx.Node):
        return None
    in_v = _node_val(args[0])
    norm_shape = args[1]
    if not _is_gaudi_tensor(in_v) or in_v.ndim < 1 or in_v.dtype not in _FLOAT_DTYPES:
        return None
    if isinstance(in_v.shape[-1], int) and in_v.shape[-1] == 0:
        return None
    if not isinstance(norm_shape, (list, tuple)) or len(norm_shape) != 1:
        return None
    if not _dim_eq(norm_shape[0], in_v.shape[-1]):
        return None
    out_shape = tuple(out_val.shape)
    weight = args[2] if len(args) >= 3 else kwargs.get("weight", None)
    bias = args[3] if len(args) >= 4 else kwargs.get("bias", None)
    eps = args[4] if len(args) >= 5 else kwargs.get("eps", 1e-5)
    if not _is_const_scalar(eps):
        return None
    ops_list: List[Tuple[Any, ...]] = [("tensor", args[0])]
    has_w = False
    has_b = False
    if weight is not None:
        if not isinstance(weight, fx.Node):
            return None
        w_v = _node_val(weight)
        if not _is_gaudi_tensor(w_v) or w_v.dtype not in _FLOAT_DTYPES:
            return None
        if _classify_bcast(w_v.shape, out_shape) != "col":
            return None
        ops_list.append(("tensor", weight))
        has_w = True
    if bias is not None:
        if not isinstance(bias, fx.Node):
            return None
        b_v = _node_val(bias)
        if not _is_gaudi_tensor(b_v) or b_v.dtype not in _FLOAT_DTYPES:
            return None
        if _classify_bcast(b_v.shape, out_shape) != "col":
            return None
        ops_list.append(("tensor", bias))
        has_b = True
    return _NodeSpec(
        node=node,
        op_kind="layer_norm",
        anchor_shape=out_shape,
        out_dtype=out_dt,
        reduce_stages=2,
        operands=ops_list,
        extra={"eps": float(eps), "has_w": has_w, "has_b": has_b},
        self_profitable=True,
        covered_fx_nodes=(parent,),
    )


def _make_operand(arg: Any) -> Optional[Tuple[Any, ...]]:
    if _is_const_scalar(arg):
        return ("const", float(arg))
    if isinstance(arg, fx.Node):
        v = _node_val(arg)
        if _is_gaudi_tensor(v):
            if _dtype_code(v.dtype) is None:
                return None
            return ("tensor", arg)
        if _is_dynamic_scalar_node(arg):
            return ("srf", arg)
    return None


def _propagate_row_scalar_anchor(
    spec: _NodeSpec,
    out_shape: Tuple[Any, ...],
    prev_specs: Dict[fx.Node, _NodeSpec],
) -> None:
    """Propagate parent 2D anchor shape onto post-reduce row-scalar ops (e.g. `rsqrt(var + eps)`)."""
    if spec.is_row_scalar_out or spec.reduce_stages > 0 or spec.out_dtype == "fp8":
        return
    tensor_deps = [op[1] for op in spec.operands if op[0] == "tensor"]
    if not tensor_deps:
        return
    inherited_anchor: Optional[Tuple[Any, ...]] = None
    inherited_keepdim: Optional[bool] = None
    for dep in tensor_deps:
        dsp = prev_specs.get(dep)
        if dsp is None or not dsp.is_row_scalar_out:
            return
        dep_v = _node_val(dep)
        if not isinstance(dep_v, torch.Tensor) or not _shape_eq(out_shape, dep_v.shape):
            return
        if inherited_anchor is None:
            inherited_anchor = dsp.anchor_shape
            inherited_keepdim = dsp.keepdim
        elif not _shape_eq(inherited_anchor, dsp.anchor_shape) or inherited_keepdim != dsp.keepdim:
            return
    if inherited_anchor is None or inherited_keepdim is None:
        return
    expected_shape = (
        tuple(inherited_anchor[:-1]) + (1,) if inherited_keepdim else tuple(inherited_anchor[:-1])
    )
    if _shape_eq(out_shape, expected_shape):
        spec.anchor_shape = inherited_anchor
        spec.is_row_scalar_out = True
        spec.keepdim = inherited_keepdim


def _classify_node(
    node: fx.Node,
    split_half_map: Dict[fx.Node, Tuple[fx.Node, int, Tuple[Any, ...], str]],
) -> Optional[_NodeSpec]:
    if node.op != "call_function":
        return None
    if _has_mutable_schema(node):
        return None

    if node in split_half_map:
        src_node, half_idx, out_shape, out_dt = split_half_map[node]
        return _NodeSpec(
            node=node,
            op_kind="split_half",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[("split", src_node, half_idx)],
            self_profitable=False,
            op_weight=0,
        )

    ln_spec = _detect_native_layer_norm_out(node)
    if ln_spec is not None:
        return ln_spec

    op_name = _get_aten_op_map().get(node.target, "")
    if not op_name:
        return None

    out_val = _node_val(node)
    if not _is_contiguous_gaudi_tensor(out_val):
        return None
    out_dt = _dtype_code(out_val.dtype)
    if out_dt is None:
        return None

    args = node.args
    kwargs = node.kwargs
    out_shape = tuple(out_val.shape)

    if op_name == "clone":
        if len(args) != 1 or not isinstance(args[0], fx.Node):
            return None
        mem_fmt = kwargs.get("memory_format", None)
        if mem_fmt not in (None, torch.preserve_format, torch.contiguous_format):
            return None
        in_v = _node_val(args[0])
        if (
            not _is_contiguous_gaudi_tensor(in_v)
            or not _shape_eq(in_v.shape, out_shape)
            or in_v.dtype != out_val.dtype
        ):
            return None
        return _NodeSpec(
            node=node,
            op_kind="identity",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[("tensor", args[0])],
            self_profitable=False,
            op_weight=0,
        )

    if op_name in _UNARY_OPS:
        if len(args) != 1 or kwargs:
            return None
        op0 = _make_operand(args[0])
        if op0 is None or op0[0] != "tensor":
            return None
        in_v = _node_val(op0[1])
        if not _is_gaudi_tensor(in_v) or not _shape_eq(in_v.shape, out_shape):
            return None
        if op_name != "logical_not" and in_v.dtype not in _FLOAT_DTYPES:
            return None
        return _NodeSpec(
            node=node,
            op_kind=op_name,
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[op0],
        )

    if op_name == "gelu":
        if len(args) < 1 or len(args) > 2:
            return None
        op0 = _make_operand(args[0])
        if op0 is None or op0[0] != "tensor":
            return None
        in_v = _node_val(op0[1])
        if not _is_gaudi_tensor(in_v) or in_v.dtype not in _FLOAT_DTYPES:
            return None
        approx = args[1] if len(args) >= 2 else kwargs.get("approximate", "none")
        if approx not in ("none", "tanh"):
            return None
        return _NodeSpec(
            node=node,
            op_kind="gelu_tanh" if approx == "tanh" else "gelu_erf",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[op0],
        )

    if op_name == "softplus":
        if len(args) < 1 or len(args) > 3:
            return None
        beta = args[1] if len(args) >= 2 else kwargs.get("beta", 1.0)
        threshold = args[2] if len(args) >= 3 else kwargs.get("threshold", 20.0)
        if not (_is_const_scalar(beta) and _is_const_scalar(threshold)):
            return None
        if float(beta) != 1.0 or float(threshold) != 20.0:
            return None
        op0 = _make_operand(args[0])
        if op0 is None or op0[0] != "tensor":
            return None
        in_v = _node_val(op0[1])
        if not _is_gaudi_tensor(in_v) or in_v.dtype not in _FLOAT_DTYPES:
            return None
        return _NodeSpec(
            node=node,
            op_kind="softplus",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[op0],
        )

    if op_name == "pow":
        if len(args) != 2 or kwargs or not _is_const_scalar(args[1]):
            return None
        exp_val = float(args[1])
        if exp_val not in (2.0, 0.5, -0.5, -1.0):
            return None
        op0 = _make_operand(args[0])
        if op0 is None or op0[0] != "tensor":
            return None
        in_v = _node_val(op0[1])
        if not _is_gaudi_tensor(in_v) or in_v.dtype not in _FLOAT_DTYPES:
            return None
        mapped = {2.0: "square", 0.5: "sqrt", -0.5: "rsqrt", -1.0: "rcp"}[exp_val]
        return _NodeSpec(
            node=node,
            op_kind=mapped,
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[op0],
        )

    if op_name in ("clamp", "clamp_min", "clamp_max"):
        if len(args) < 1 or len(args) > 3:
            return None
        op0 = _make_operand(args[0])
        if op0 is None or op0[0] != "tensor":
            return None
        in_v = _node_val(op0[1])
        if not _is_gaudi_tensor(in_v) or in_v.dtype not in _FLOAT_DTYPES:
            return None
        if op_name == "clamp_min":
            lo = args[1] if len(args) >= 2 else kwargs.get("min", None)
            hi = None
        elif op_name == "clamp_max":
            lo = None
            hi = args[1] if len(args) >= 2 else kwargs.get("max", None)
        else:
            lo = args[1] if len(args) >= 2 else kwargs.get("min", None)
            hi = args[2] if len(args) >= 3 else kwargs.get("max", None)
        if lo is None and hi is None:
            return None
        if lo is not None and hi is not None:
            op_lo = _make_operand(lo)
            op_hi = _make_operand(hi)
            if op_lo is None or op_hi is None:
                return None
            return _NodeSpec(
                node=node,
                op_kind="clamp",
                anchor_shape=out_shape,
                out_dtype=out_dt,
                operands=[op0, op_lo, op_hi],
            )
        if lo is not None:
            op_lo = _make_operand(lo)
            if op_lo is None:
                return None
            return _NodeSpec(
                node=node,
                op_kind="max",
                anchor_shape=out_shape,
                out_dtype=out_dt,
                operands=[op0, op_lo],
            )
        op_hi = _make_operand(hi)
        if op_hi is None:
            return None
        return _NodeSpec(
            node=node,
            op_kind="min",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[op0, op_hi],
        )

    if op_name == "to":
        if not args or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        if not _is_gaudi_tensor(in_v) or _dtype_code(in_v.dtype) is None:
            return None
        if not _shape_eq(in_v.shape, out_shape) or in_v.device != out_val.device:
            return None
        if in_v.dtype not in _FLOAT_DTYPES and in_v.dtype is not torch.bool:
            return None
        if out_val.dtype not in _FLOAT_DTYPES and out_val.dtype is not torch.bool:
            return None
        if in_v.dtype == out_val.dtype:
            return _NodeSpec(
                node=node,
                op_kind="identity",
                anchor_shape=out_shape,
                out_dtype=out_dt,
                operands=[("tensor", args[0])],
                self_profitable=False,
                op_weight=0,
            )
        return _NodeSpec(
            node=node,
            op_kind=f"cast_{out_dt}",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[("tensor", args[0])],
        )

    if op_name in _BINARY_OPS:
        if len(args) != 2:
            return None
        if kwargs:
            if op_name in ("add", "sub") and set(kwargs.keys()) == {"alpha"} and _is_const_scalar(kwargs["alpha"]):
                if float(kwargs["alpha"]) != 1.0:
                    return None
            elif op_name == "div" and set(kwargs.keys()) == {"rounding_mode"} and kwargs["rounding_mode"] is None:
                pass
            else:
                return None
        op0 = _make_operand(args[0])
        op1 = _make_operand(args[1])
        if op0 is None or op1 is None:
            return None
        has_tensor = False
        for op_x in (op0, op1):
            if op_x[0] == "tensor":
                has_tensor = True
                v = _node_val(op_x[1])
                if op_name in ("logical_and", "logical_or") or op_name.startswith("cmp_"):
                    if v.dtype not in _FLOAT_DTYPES and v.dtype is not torch.bool:
                        return None
                else:
                    if v.dtype not in _FLOAT_DTYPES:
                        return None
                if _classify_bcast(v.shape, out_shape) is None:
                    return None
        if not has_tensor:
            return None
        return _NodeSpec(
            node=node,
            op_kind=op_name,
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[op0, op1],
        )

    if op_name == "where":
        if len(args) != 3 or kwargs:
            return None
        op_c = _make_operand(args[0])
        op_x = _make_operand(args[1])
        op_y = _make_operand(args[2])
        if op_c is None or op_x is None or op_y is None:
            return None
        if out_val.dtype not in _FLOAT_DTYPES and out_val.dtype is not torch.bool:
            return None
        for op_i in (op_c, op_x, op_y):
            if op_i[0] == "tensor":
                v = _node_val(op_i[1])
                if v.dtype not in _FLOAT_DTYPES and v.dtype is not torch.bool:
                    return None
                if _classify_bcast(v.shape, out_shape) is None:
                    return None
        return _NodeSpec(
            node=node,
            op_kind="where",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[op_c, op_x, op_y],
        )

    if op_name in ("sum", "mean", "amax", "amin"):
        if not args or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        if not _is_gaudi_tensor(in_v) or in_v.ndim < 1 or in_v.dtype not in _FLOAT_DTYPES:
            return None
        if isinstance(in_v.shape[-1], int) and in_v.shape[-1] == 0:
            return None
        if out_val.dtype not in _FLOAT_DTYPES or out_dt == "fp8":
            return None
        dim = args[1] if len(args) >= 2 else kwargs.get("dim", None)
        if not _norm_last_dim(dim, in_v.ndim):
            return None
        keepdim = bool(args[2] if len(args) >= 3 else kwargs.get("keepdim", False))
        if "dtype" in kwargs and kwargs["dtype"] is not None:
            if kwargs["dtype"] not in _FLOAT_DTYPES:
                return None
        return _NodeSpec(
            node=node,
            op_kind=f"row_{op_name}",
            anchor_shape=tuple(in_v.shape),
            out_dtype=out_dt,
            is_row_scalar_out=True,
            keepdim=keepdim,
            reduce_stages=1,
            operands=[("tensor", args[0])],
        )

    if op_name == "softmax":
        if not args or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        if not _is_gaudi_tensor(in_v) or in_v.ndim < 1 or in_v.dtype not in _FLOAT_DTYPES:
            return None
        if isinstance(in_v.shape[-1], int) and in_v.shape[-1] == 0:
            return None
        if out_val.dtype not in _FLOAT_DTYPES:
            return None
        dim = args[1] if len(args) >= 2 else kwargs.get("dim", -1)
        if not _norm_last_dim(dim, in_v.ndim):
            return None
        return _NodeSpec(
            node=node,
            op_kind="softmax",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            reduce_stages=2,
            operands=[("tensor", args[0])],
            self_profitable=True,
        )

    if op_name == "gaudi_rms_norm":
        if len(args) < 2 or not isinstance(args[0], fx.Node) or not isinstance(args[1], fx.Node):
            return None
        in_v = _node_val(args[0])
        w_v = _node_val(args[1])
        if (
            not _is_gaudi_tensor(in_v)
            or not _is_gaudi_tensor(w_v)
            or in_v.ndim < 1
            or (isinstance(in_v.shape[-1], int) and in_v.shape[-1] == 0)
            or in_v.dtype not in _FLOAT_DTYPES
            or w_v.dtype not in _FLOAT_DTYPES
        ):
            return None
        if _classify_bcast(w_v.shape, out_shape) != "col":
            return None
        eps = args[2] if len(args) >= 3 else kwargs.get("eps", 1e-6)
        if not _is_const_scalar(eps):
            return None
        return _NodeSpec(
            node=node,
            op_kind="rms_norm",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            reduce_stages=1,
            operands=[("tensor", args[0]), ("tensor", args[1])],
            extra={"eps": float(eps)},
            self_profitable=False,
        )

    if op_name == "f_rms_norm":
        if len(args) < 2 or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        norm_shape = args[1]
        if not _is_gaudi_tensor(in_v) or in_v.ndim < 1 or in_v.dtype not in _FLOAT_DTYPES:
            return None
        if isinstance(in_v.shape[-1], int) and in_v.shape[-1] == 0:
            return None
        if not isinstance(norm_shape, (list, tuple)) or len(norm_shape) != 1:
            return None
        if not _dim_eq(norm_shape[0], in_v.shape[-1]):
            return None
        weight = args[2] if len(args) >= 3 else kwargs.get("weight", None)
        eps = args[3] if len(args) >= 4 else kwargs.get("eps", None)
        if eps is None:
            eps = torch.finfo(in_v.dtype).eps
        if not _is_const_scalar(eps):
            return None
        ops_list: List[Tuple[Any, ...]] = [("tensor", args[0])]
        if weight is not None:
            if not isinstance(weight, fx.Node):
                return None
            w_v = _node_val(weight)
            if not _is_gaudi_tensor(w_v) or w_v.dtype not in _FLOAT_DTYPES:
                return None
            if _classify_bcast(w_v.shape, out_shape) != "col":
                return None
            ops_list.append(("tensor", weight))
        return _NodeSpec(
            node=node,
            op_kind="rms_norm",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            reduce_stages=1,
            operands=ops_list,
            extra={"eps": float(eps)},
            self_profitable=True,
        )

    if op_name == "f_layer_norm":
        if len(args) < 2 or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        norm_shape = args[1]
        if not _is_gaudi_tensor(in_v) or in_v.ndim < 1 or in_v.dtype not in _FLOAT_DTYPES:
            return None
        if isinstance(in_v.shape[-1], int) and in_v.shape[-1] == 0:
            return None
        if not isinstance(norm_shape, (list, tuple)) or len(norm_shape) != 1:
            return None
        if not _dim_eq(norm_shape[0], in_v.shape[-1]):
            return None
        weight = args[2] if len(args) >= 3 else kwargs.get("weight", None)
        bias = args[3] if len(args) >= 4 else kwargs.get("bias", None)
        eps = args[4] if len(args) >= 5 else kwargs.get("eps", 1e-5)
        if not _is_const_scalar(eps):
            return None
        ops_list = [("tensor", args[0])]
        has_w = False
        has_b = False
        if weight is not None:
            if not isinstance(weight, fx.Node):
                return None
            w_v = _node_val(weight)
            if not _is_gaudi_tensor(w_v) or w_v.dtype not in _FLOAT_DTYPES:
                return None
            if _classify_bcast(w_v.shape, out_shape) != "col":
                return None
            ops_list.append(("tensor", weight))
            has_w = True
        if bias is not None:
            if not isinstance(bias, fx.Node):
                return None
            b_v = _node_val(bias)
            if not _is_gaudi_tensor(b_v) or b_v.dtype not in _FLOAT_DTYPES:
                return None
            if _classify_bcast(b_v.shape, out_shape) != "col":
                return None
            ops_list.append(("tensor", bias))
            has_b = True
        return _NodeSpec(
            node=node,
            op_kind="layer_norm",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            reduce_stages=2,
            operands=ops_list,
            extra={"eps": float(eps), "has_w": has_w, "has_b": has_b},
            self_profitable=True,
        )

    return None


@dataclass(frozen=True)
class _SemanticGraph:
    """Immutable read-only semantic IR built once from a functional ATen FX GraphModule.

    All fusion legality, liveness (`logical_users`), and reduction depth queries derive
    exclusively from this graph — never from raw FX wrapper nodes like `native_layer_norm`.
    """

    gm: fx.GraphModule
    nodes: Tuple[fx.Node, ...]
    node_to_id: Dict[fx.Node, int]
    specs: Dict[int, _NodeSpec]
    covered_parent_owner: Dict[int, int]  # covered FX wrapper id -> owning logical node id
    logical_preds: Tuple[Tuple[int, ...], ...]
    logical_users: Tuple[Tuple[int, ...], ...]
    mutable_op_topos: Dict[int, Tuple[int, ...]]
    max_tensors: int
    max_srfs: int
    max_reduce_stages: int


def _build_semantic_graph(gm: fx.GraphModule) -> _SemanticGraph:
    nodes = tuple(gm.graph.nodes)
    node_to_id: Dict[fx.Node, int] = {n: i for i, n in enumerate(nodes)}
    max_tensors, max_srfs, max_reduce_stages = _get_codegen_limits()

    split_half_map: Dict[fx.Node, Tuple[fx.Node, int, Tuple[Any, ...], str]] = {}
    for n in nodes:
        sh = _detect_split_half(n)
        if sh is not None:
            split_half_map[n] = sh

    fx_specs: Dict[fx.Node, _NodeSpec] = {}
    specs: Dict[int, _NodeSpec] = {}
    covered_parent_owner: Dict[int, int] = {}
    for i, n in enumerate(nodes):
        sp = _classify_node(n, split_half_map)
        if sp is not None:
            out_v = _node_val(n)
            if isinstance(out_v, torch.Tensor):
                _propagate_row_scalar_anchor(sp, tuple(out_v.shape), fx_specs)
            fx_specs[n] = sp
            specs[i] = sp
            for cov in sp.covered_fx_nodes:
                covered_parent_owner[node_to_id[cov]] = i

    # Build normalized logical producer/consumer edges (eliding covered wrappers such as
    # `native_layer_norm` so their inputs' liveness reflects only real logical consumers).
    preds_list: List[Tuple[int, ...]] = []
    users_sets: List[Set[int]] = [set() for _ in range(len(nodes))]
    mut_map: Dict[int, List[int]] = {}

    for i, n in enumerate(nodes):
        if i in covered_parent_owner:
            preds_list.append(())
            continue
        sp = specs.get(i)
        if sp is not None:
            p_set: Set[int] = set()
            for op in sp.operands:
                if op[0] in ("tensor", "split", "srf"):
                    pid = node_to_id[op[1]]
                    p_set.add(pid)
            p_tup = tuple(sorted(p_set))
        else:
            p_set = set()
            for arg in _extract_nodes(n.args) + _extract_nodes(n.kwargs):
                pid = node_to_id.get(arg, -1)
                if pid >= 0:
                    p_set.add(pid)
            p_tup = tuple(sorted(p_set))
            if _has_mutable_schema(n):
                for pid in p_tup:
                    mut_map.setdefault(pid, []).append(i)
        preds_list.append(p_tup)
        for pid in p_tup:
            users_sets[pid].add(i)

    logical_users = tuple(tuple(sorted(us)) for us in users_sets)
    mutable_op_topos = {k: tuple(v) for k, v in mut_map.items()}
    return _SemanticGraph(
        gm=gm,
        nodes=nodes,
        node_to_id=node_to_id,
        specs=specs,
        covered_parent_owner=covered_parent_owner,
        logical_preds=tuple(preds_list),
        logical_users=logical_users,
        mutable_op_topos=mutable_op_topos,
        max_tensors=max_tensors,
        max_srfs=max_srfs,
        max_reduce_stages=max_reduce_stages,
    )


# ---------------------------------------------------------------------------
# Stage 2: Authoritative Cluster Oracle + Incremental O(N) Fusion Planner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ClusterFacts:
    """Exact derived properties of a candidate cluster, verifiable by full recomputation."""

    ordered_members: Tuple[int, ...]
    ext_in_keys: Tuple[Tuple[int, str], ...]
    ext_srfs: Tuple[int, ...]
    ext_outs: Tuple[int, ...]
    max_stage: int
    max_in_topo: int
    min_out_topo: int
    node_stage: Dict[int, int]


def _check_mutable_bounds(
    read_span: Dict[int, Tuple[int, int]],
    mutable_op_topos: Dict[int, Tuple[int, ...]],
    max_in_topo: int,
    min_out_topo: int,
) -> Optional[Tuple[int, int]]:
    for dep_id, (first_r, last_r) in read_span.items():
        for mt in mutable_op_topos.get(dep_id, ()):
            if first_r < mt < last_r:
                return None
            if mt < first_r:
                max_in_topo = max(max_in_topo, mt)
            elif mt > last_r:
                min_out_topo = min(min_out_topo, mt)
    if max_in_topo >= min_out_topo:
        return None
    return (max_in_topo, min_out_topo)


def _compute_exact_reduce_depths(
    sg: _SemanticGraph,
    ordered_members: Sequence[int],
    member_set: Set[int],
) -> Optional[Tuple[Dict[int, int], int]]:
    """Exact recurrence `D(v) = R(v) + max_{u in Pred(v) ∩ C} D(u)` over `member_set`."""
    node_stage: Dict[int, int] = {}
    max_stage = 0
    for vid in ordered_members:
        sp = sg.specs[vid]
        in_stage = 0
        for op in sp.operands:
            if op[0] == "tensor":
                dep_id = sg.node_to_id[op[1]]
                if dep_id in member_set:
                    dsp = sg.specs[dep_id]
                    if dsp.is_row_scalar_out and not sp.is_row_scalar_out and not dsp.keepdim:
                        return None
                    in_stage = max(in_stage, node_stage[dep_id])
        d_v = in_stage + sp.reduce_stages
        if d_v > sg.max_reduce_stages:
            return None
        node_stage[vid] = d_v
        if d_v > max_stage:
            max_stage = d_v
    return node_stage, max_stage


def _verify_cluster_exact(
    sg: _SemanticGraph,
    members: Set[int],
    anchor_shape: Tuple[Any, ...],
) -> Optional[_ClusterFacts]:
    """Authoritative full-recomputation oracle for cluster legality, liveness, and depths."""
    ordered = tuple(sorted(members))
    depth_res = _compute_exact_reduce_depths(sg, ordered, members)
    if depth_res is None:
        return None
    node_stage, max_stage = depth_res

    ext_in_set: Set[Tuple[int, str]] = set()
    ext_in_list: List[Tuple[int, str]] = []
    ext_srf_set: Set[int] = set()
    ext_srf_list: List[int] = []
    ext_outs: List[int] = []
    read_span: Dict[int, Tuple[int, int]] = {}
    has_2d_anchor_in = False
    max_in_topo = -1
    min_out_topo = 1 << 30

    def rec_read(pid: int, reader: int) -> None:
        if pid in read_span:
            lo, hi = read_span[pid]
            read_span[pid] = (min(lo, reader), max(hi, reader))
        else:
            read_span[pid] = (reader, reader)

    for vid in ordered:
        sp = sg.specs[vid]
        for op in sp.operands:
            kind = op[0]
            if kind == "tensor":
                pid = sg.node_to_id[op[1]]
                if pid not in members:
                    dep_v = _node_val(op[1])
                    bcast = _classify_bcast(dep_v.shape, anchor_shape)
                    if bcast is None or (bcast == "row" and _dtype_code(dep_v.dtype) == "fp8"):
                        return None
                    key = (pid, bcast)
                    if key not in ext_in_set:
                        ext_in_set.add(key)
                        ext_in_list.append(key)
                        if bcast == "full":
                            has_2d_anchor_in = True
                    if pid > max_in_topo:
                        max_in_topo = pid
                    if sg.mutable_op_topos:
                        rec_read(pid, vid)
            elif kind == "split":
                pid = sg.node_to_id[op[1]]
                if pid in members:
                    return None
                key = (pid, "split")
                if key not in ext_in_set:
                    ext_in_set.add(key)
                    ext_in_list.append(key)
                    has_2d_anchor_in = True
                if pid > max_in_topo:
                    max_in_topo = pid
                if sg.mutable_op_topos:
                    rec_read(pid, vid)
            elif kind == "srf":
                sid = sg.node_to_id[op[1]]
                if sid not in ext_srf_set:
                    ext_srf_set.add(sid)
                    ext_srf_list.append(sid)
                if sid > max_in_topo:
                    max_in_topo = sid

        if sp.op_kind != "split_half":
            has_ext_u = False
            for uid in sg.logical_users[vid]:
                if uid not in members:
                    has_ext_u = True
                    if uid < min_out_topo:
                        min_out_topo = uid
            if has_ext_u:
                ext_outs.append(vid)

    if not ext_outs or not has_2d_anchor_in:
        return None
    if len(ext_in_list) + len(ext_outs) > sg.max_tensors or len(ext_srf_list) > sg.max_srfs:
        return None
    if max_stage == 0 and any(sg.specs[o].is_row_scalar_out for o in ext_outs):
        return None

    if sg.mutable_op_topos:
        mb = _check_mutable_bounds(read_span, sg.mutable_op_topos, max_in_topo, min_out_topo)
        if mb is None:
            return None
        max_in_topo, min_out_topo = mb
    elif max_in_topo >= min_out_topo:
        return None

    return _ClusterFacts(
        ordered_members=ordered,
        ext_in_keys=tuple(ext_in_list),
        ext_srfs=tuple(ext_srf_list),
        ext_outs=tuple(ext_outs),
        max_stage=max_stage,
        max_in_topo=max_in_topo,
        min_out_topo=min_out_topo,
        node_stage=node_stage,
    )


@dataclass
class _IncrementalCluster:
    """Incremental cache over a partition entry (verifiable against `_verify_cluster_exact`)."""

    cid: int
    members: List[int]
    member_set: Set[int]
    anchor_shape: Tuple[Any, ...]
    node_stage: Dict[int, int]
    max_stage: int = 0
    ext_in_counts: Dict[Tuple[int, str], int] = field(default_factory=dict)
    ext_in_heap: List[Tuple[int, int]] = field(default_factory=list)  # (-pid, pid)
    ext_srf_counts: Dict[int, int] = field(default_factory=dict)
    ext_out_user_counts: Dict[int, int] = field(default_factory=dict)  # vid -> # external logical users
    ext_user_heap: List[Tuple[int, int, int]] = field(default_factory=list)  # (uid, vid, uid)
    ext_read_span: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    full_in_count: int = 0
    row_scalar_ext_out_count: int = 0
    max_in_topo: int = -1
    min_out_topo: int = 1 << 30
    valid: bool = False

    def peek_max_in_topo(self) -> int:
        while self.ext_in_heap:
            neg_p, pid = self.ext_in_heap[0]
            if pid in self.member_set:
                heapq.heappop(self.ext_in_heap)
                continue
            return -neg_p
        return -1

    def peek_min_out_topo(self, absorbed: int) -> Tuple[int, List[Tuple[int, int, int]]]:
        temp: List[Tuple[int, int, int]] = []
        while self.ext_user_heap:
            uid, vid, _ = self.ext_user_heap[0]
            if uid in self.member_set:
                heapq.heappop(self.ext_user_heap)
                continue
            if uid == absorbed:
                temp.append(heapq.heappop(self.ext_user_heap))
                continue
            return uid, temp
        return (1 << 30), temp


def _make_singleton_cluster(sg: _SemanticGraph, cid: int, vid: int) -> _IncrementalCluster:
    sp = sg.specs[vid]
    cl = _IncrementalCluster(
        cid=cid,
        members=[vid],
        member_set={vid},
        anchor_shape=sp.anchor_shape,
        node_stage={vid: sp.reduce_stages},
        max_stage=sp.reduce_stages,
    )
    ok = sp.reduce_stages <= sg.max_reduce_stages
    max_in = -1
    for op in sp.operands:
        kind = op[0]
        if kind == "tensor":
            pid = sg.node_to_id[op[1]]
            dep_v = _node_val(op[1])
            bcast = _classify_bcast(dep_v.shape, sp.anchor_shape)
            if bcast is None or (bcast == "row" and _dtype_code(dep_v.dtype) == "fp8"):
                ok = False
                continue
            key = (pid, bcast)
            if key not in cl.ext_in_counts:
                cl.ext_in_counts[key] = 1
                if bcast == "full":
                    cl.full_in_count += 1
                heapq.heappush(cl.ext_in_heap, (-pid, pid))
            else:
                cl.ext_in_counts[key] += 1
            if pid > max_in:
                max_in = pid
            if sg.mutable_op_topos:
                cl.ext_read_span[pid] = (vid, vid)
        elif kind == "split":
            pid = sg.node_to_id[op[1]]
            key = (pid, "split")
            if key not in cl.ext_in_counts:
                cl.ext_in_counts[key] = 1
                cl.full_in_count += 1
                heapq.heappush(cl.ext_in_heap, (-pid, pid))
            else:
                cl.ext_in_counts[key] += 1
            if pid > max_in:
                max_in = pid
            if sg.mutable_op_topos:
                cl.ext_read_span[pid] = (vid, vid)
        elif kind == "srf":
            sid = sg.node_to_id[op[1]]
            if sid not in cl.ext_srf_counts:
                cl.ext_srf_counts[sid] = 1
                heapq.heappush(cl.ext_in_heap, (-sid, sid))
            else:
                cl.ext_srf_counts[sid] += 1
            if sid > max_in:
                max_in = sid

    min_out = 1 << 30
    lusers = sg.logical_users[vid]
    if sp.op_kind != "split_half" and lusers:
        cl.ext_out_user_counts[vid] = len(lusers)
        if sp.is_row_scalar_out:
            cl.row_scalar_ext_out_count = 1
        for uid in lusers:
            heapq.heappush(cl.ext_user_heap, (uid, vid, uid))
            if uid < min_out:
                min_out = uid

    if ok and cl.ext_out_user_counts and cl.full_in_count > 0:
        if sg.mutable_op_topos:
            mb = _check_mutable_bounds(cl.ext_read_span, sg.mutable_op_topos, max_in, min_out)
            if mb is None:
                ok = False
            else:
                max_in, min_out = mb
        if (
            ok
            and max_in < min_out
            and len(cl.ext_in_counts) + len(cl.ext_out_user_counts) <= sg.max_tensors
            and len(cl.ext_srf_counts) <= sg.max_srfs
            and (cl.max_stage > 0 or cl.row_scalar_ext_out_count == 0)
        ):
            cl.max_in_topo = max_in
            cl.min_out_topo = min_out
            cl.valid = True
    return cl


def _try_extend_cluster(sg: _SemanticGraph, cl: _IncrementalCluster, vid: int) -> bool:
    """Incrementally validate & append `vid` to `cl` in O(deg(vid) log V) — zero interior rescans."""
    sp = sg.specs[vid]
    in_stage = 0
    new_ext_keys: List[Tuple[int, str]] = []
    new_srfs: List[int] = []
    internal_deps: Set[int] = set()
    added_ext_in = 0
    added_full_in = 0
    added_srfs = 0
    seen_new_keys: Set[Tuple[int, str]] = set()
    seen_new_srfs: Set[int] = set()
    new_max_in = cl.peek_max_in_topo()

    for op in sp.operands:
        kind = op[0]
        if kind == "tensor":
            pid = sg.node_to_id[op[1]]
            if pid in cl.member_set:
                dsp = sg.specs[pid]
                if dsp.is_row_scalar_out and not sp.is_row_scalar_out and not dsp.keepdim:
                    return False
                in_stage = max(in_stage, cl.node_stage[pid])
                internal_deps.add(pid)
            else:
                dep_v = _node_val(op[1])
                bcast = _classify_bcast(dep_v.shape, cl.anchor_shape)
                if bcast is None or (bcast == "row" and _dtype_code(dep_v.dtype) == "fp8"):
                    return False
                key = (pid, bcast)
                new_ext_keys.append(key)
                if key not in cl.ext_in_counts and key not in seen_new_keys:
                    seen_new_keys.add(key)
                    added_ext_in += 1
                    if bcast == "full":
                        added_full_in += 1
                if pid > new_max_in:
                    new_max_in = pid
        elif kind == "split":
            pid = sg.node_to_id[op[1]]
            if pid in cl.member_set:
                return False
            key = (pid, "split")
            new_ext_keys.append(key)
            if key not in cl.ext_in_counts and key not in seen_new_keys:
                seen_new_keys.add(key)
                added_ext_in += 1
                added_full_in += 1
            if pid > new_max_in:
                new_max_in = pid
        elif kind == "srf":
            sid = sg.node_to_id[op[1]]
            new_srfs.append(sid)
            if sid not in cl.ext_srf_counts and sid not in seen_new_srfs:
                seen_new_srfs.add(sid)
                added_srfs += 1
            if sid > new_max_in:
                new_max_in = sid

    my_stage = in_stage + sp.reduce_stages
    if my_stage > sg.max_reduce_stages:
        return False
    new_max_stage = max(cl.max_stage, my_stage)

    removed_out = 0
    removed_row_scalar_out = 0
    for pid in internal_deps:
        if cl.ext_out_user_counts.get(pid, 0) == 1:
            removed_out += 1
            if sg.specs[pid].is_row_scalar_out:
                removed_row_scalar_out += 1

    lusers = sg.logical_users[vid]
    v_is_ext_out = sp.op_kind != "split_half" and len(lusers) > 0
    added_out = 1 if v_is_ext_out else 0
    added_row_scalar_out = 1 if (v_is_ext_out and sp.is_row_scalar_out) else 0

    new_n_out = len(cl.ext_out_user_counts) - removed_out + added_out
    new_n_in = len(cl.ext_in_counts) + added_ext_in
    new_n_srfs = len(cl.ext_srf_counts) + added_srfs
    new_full_in = cl.full_in_count + added_full_in
    new_row_scalar_out = cl.row_scalar_ext_out_count - removed_row_scalar_out + added_row_scalar_out

    if new_n_out == 0 or new_full_in == 0:
        return False
    if new_n_in + new_n_out > sg.max_tensors or new_n_srfs > sg.max_srfs:
        return False
    if new_max_stage == 0 and new_row_scalar_out > 0:
        return False

    heap_min_out, temp_popped = cl.peek_min_out_topo(vid)
    new_min_out = heap_min_out
    if v_is_ext_out and lusers[0] < new_min_out:
        new_min_out = lusers[0]

    if sg.mutable_op_topos:
        tentative_span = dict(cl.ext_read_span)
        for pid, _b in new_ext_keys:
            if pid in tentative_span:
                lo, hi = tentative_span[pid]
                tentative_span[pid] = (min(lo, vid), max(hi, vid))
            else:
                tentative_span[pid] = (vid, vid)
        mb = _check_mutable_bounds(tentative_span, sg.mutable_op_topos, new_max_in, new_min_out)
        if mb is None:
            for item in temp_popped:
                heapq.heappush(cl.ext_user_heap, item)
            return False
        new_max_in, new_min_out = mb
    elif new_max_in >= new_min_out:
        for item in temp_popped:
            heapq.heappush(cl.ext_user_heap, item)
        return False

    # Commit in-place in O(deg(vid)).
    cl.members.append(vid)
    cl.member_set.add(vid)
    cl.node_stage[vid] = my_stage
    cl.max_stage = new_max_stage
    for key in new_ext_keys:
        pid, _b = key
        if key not in cl.ext_in_counts:
            cl.ext_in_counts[key] = 1
            heapq.heappush(cl.ext_in_heap, (-pid, pid))
        else:
            cl.ext_in_counts[key] += 1
        if sg.mutable_op_topos:
            if pid in cl.ext_read_span:
                lo, hi = cl.ext_read_span[pid]
                cl.ext_read_span[pid] = (min(lo, vid), max(hi, vid))
            else:
                cl.ext_read_span[pid] = (vid, vid)
    for sid in new_srfs:
        if sid not in cl.ext_srf_counts:
            cl.ext_srf_counts[sid] = 1
            heapq.heappush(cl.ext_in_heap, (-sid, sid))
        else:
            cl.ext_srf_counts[sid] += 1
    for pid in internal_deps:
        if pid in cl.ext_out_user_counts:
            cnt = cl.ext_out_user_counts[pid] - 1
            if cnt <= 0:
                del cl.ext_out_user_counts[pid]
            else:
                cl.ext_out_user_counts[pid] = cnt
    if v_is_ext_out:
        cl.ext_out_user_counts[vid] = len(lusers)
        for uid in lusers:
            heapq.heappush(cl.ext_user_heap, (uid, vid, uid))
    cl.full_in_count = new_full_in
    cl.row_scalar_ext_out_count = new_row_scalar_out
    cl.max_in_topo = new_max_in
    cl.min_out_topo = new_min_out
    cl.valid = True
    return True


def _try_merge_clusters_with_node(
    sg: _SemanticGraph,
    cl_group: List[_IncrementalCluster],
    vid: int,
) -> Optional[_IncrementalCluster]:
    """Merge >=2 producer clusters + `vid` with exact cross-cluster reduction depth & small-to-large."""
    sp = sg.specs[vid]
    anchor_shape = sp.anchor_shape
    host = max(cl_group, key=lambda c: len(c.members))
    others = [c for c in cl_group if c is not host]

    def in_union(nid: int) -> bool:
        return nid == vid or any(nid in c.member_set for c in cl_group)

    # 1. Check `vid` operands & tentative reduction depth.
    in_stage = 0
    v_ext_keys: List[Tuple[int, str]] = []
    v_srfs: List[int] = []
    for op in sp.operands:
        kind = op[0]
        if kind == "tensor":
            pid = sg.node_to_id[op[1]]
            owner = None
            for c in cl_group:
                if pid in c.member_set:
                    owner = c
                    break
            if owner is not None:
                dsp = sg.specs[pid]
                if dsp.is_row_scalar_out and not sp.is_row_scalar_out and not dsp.keepdim:
                    return None
                in_stage = max(in_stage, owner.node_stage[pid])
            else:
                dep_v = _node_val(op[1])
                bcast = _classify_bcast(dep_v.shape, anchor_shape)
                if bcast is None or (bcast == "row" and _dtype_code(dep_v.dtype) == "fp8"):
                    return None
                v_ext_keys.append((pid, bcast))
        elif kind == "split":
            pid = sg.node_to_id[op[1]]
            if in_union(pid):
                return None
            v_ext_keys.append((pid, "split"))
        elif kind == "srf":
            v_srfs.append(sg.node_to_id[op[1]])

    my_stage = in_stage + sp.reduce_stages
    if my_stage > sg.max_reduce_stages:
        return None
    new_max_stage = max(my_stage, *(c.max_stage for c in cl_group))

    # 2. Union O(1)-size boundary inputs (<= max_tensors) & detect inter-cluster internal edges.
    merged_in: Dict[Tuple[int, str], int] = {}
    has_cross_cluster_edge = False
    for c in cl_group:
        for (pid, bcast), cnt in c.ext_in_counts.items():
            if in_union(pid):
                if bcast == "split":
                    return None
                dsp = sg.specs.get(pid)
                if dsp is not None and dsp.is_row_scalar_out and not dsp.keepdim and bcast != "row":
                    return None
                has_cross_cluster_edge = True
                continue
            merged_in[(pid, bcast)] = merged_in.get((pid, bcast), 0) + cnt
    for key in v_ext_keys:
        merged_in[key] = merged_in.get(key, 0) + 1

    full_in = sum(1 for (_p, b) in merged_in if b in ("full", "split"))
    if full_in == 0:
        return None

    # Exact cross-cluster reduction depth recurrence whenever inter-cluster edges become internal
    # AND combined reduction stages could exceed `max_reduce_stages` (fixes `a=S(x); a+S(a)`!).
    exact_node_stage: Optional[Dict[int, int]] = None
    if has_cross_cluster_edge and (sum(c.max_stage for c in cl_group) + sp.reduce_stages > sg.max_reduce_stages):
        union_set: Set[int] = {vid}
        for c in cl_group:
            union_set.update(c.member_set)
        depth_res = _compute_exact_reduce_depths(sg, sorted(union_set), union_set)
        if depth_res is None:
            return None
        exact_node_stage, new_max_stage = depth_res

    merged_srfs: Dict[int, int] = {}
    for c in cl_group:
        for sid, cnt in c.ext_srf_counts.items():
            merged_srfs[sid] = merged_srfs.get(sid, 0) + cnt
    for sid in v_srfs:
        merged_srfs[sid] = merged_srfs.get(sid, 0) + 1
    if len(merged_srfs) > sg.max_srfs:
        return None

    # 3. Union O(1)-size boundary outputs using normalized logical users.
    merged_out: Dict[int, int] = {}
    min_out = 1 << 30
    for c in cl_group:
        for m in c.ext_out_user_counts:
            ext_u = 0
            for uid in sg.logical_users[m]:
                if not in_union(uid):
                    ext_u += 1
                    if uid < min_out:
                        min_out = uid
            if ext_u > 0:
                merged_out[m] = ext_u
    lusers = sg.logical_users[vid]
    if sp.op_kind != "split_half" and lusers:
        merged_out[vid] = len(lusers)
        if lusers[0] < min_out:
            min_out = lusers[0]

    if not merged_out or len(merged_in) + len(merged_out) > sg.max_tensors:
        return None
    row_scalar_out = sum(1 for m in merged_out if sg.specs[m].is_row_scalar_out)
    if new_max_stage == 0 and row_scalar_out > 0:
        return None

    max_in = -1
    for pid, _b in merged_in:
        if pid > max_in:
            max_in = pid
    for sid in merged_srfs:
        if sid > max_in:
            max_in = sid

    merged_span: Dict[int, Tuple[int, int]] = {}
    if sg.mutable_op_topos:
        for c in cl_group:
            for pid, (lo, hi) in c.ext_read_span.items():
                if in_union(pid):
                    continue
                if pid in merged_span:
                    p_lo, p_hi = merged_span[pid]
                    merged_span[pid] = (min(p_lo, lo), max(p_hi, hi))
                else:
                    merged_span[pid] = (lo, hi)
        for pid, _b in v_ext_keys:
            if pid in merged_span:
                p_lo, p_hi = merged_span[pid]
                merged_span[pid] = (min(p_lo, vid), max(p_hi, vid))
            else:
                merged_span[pid] = (vid, vid)
        mb = _check_mutable_bounds(merged_span, sg.mutable_op_topos, max_in, min_out)
        if mb is None:
            return None
        max_in, min_out = mb
    elif max_in >= min_out:
        return None

    # 4. Commit via small-to-large absorption into `host`.
    for c in others:
        host.members.extend(c.members)
        host.member_set.update(c.member_set)
        host.node_stage.update(c.node_stage)
        host.ext_user_heap.extend(c.ext_user_heap)
    host.members.append(vid)
    host.member_set.add(vid)
    if exact_node_stage is not None:
        host.node_stage = exact_node_stage
    else:
        host.node_stage[vid] = my_stage
    host.max_stage = new_max_stage
    host.ext_in_counts = merged_in
    host.ext_in_heap = [(-pid, pid) for pid, _b in merged_in] + [(-sid, sid) for sid in merged_srfs]
    heapq.heapify(host.ext_in_heap)
    host.ext_srf_counts = merged_srfs
    host.ext_out_user_counts = merged_out
    if sp.op_kind != "split_half":
        for uid in lusers:
            host.ext_user_heap.append((uid, vid, uid))
    heapq.heapify(host.ext_user_heap)
    host.ext_read_span = merged_span
    host.full_in_count = full_in
    host.row_scalar_ext_out_count = row_scalar_out
    host.max_in_topo = max_in
    host.min_out_topo = min_out
    host.valid = True
    return host


def _evaluate_cluster_profitability(
    sg: _SemanticGraph,
    members: Sequence[int],
    ext_out_set: Set[int],
) -> Tuple[bool, int, int]:
    """Physical cost check: returns `(is_profitable, real_ops, eliminated_hbm_bytes)`."""
    real_ops = 0
    has_split = False
    self_prof = False
    eliminated_intermediates = 0
    eliminated_hbm_bytes = 0

    for vid in members:
        sp = sg.specs[vid]
        real_ops += sp.op_weight
        if sp.op_kind == "split_half":
            has_split = True
        if sp.self_profitable:
            self_prof = True
        if vid not in ext_out_set and sp.op_kind not in ("split_half", "identity"):
            eliminated_intermediates += 1
            b = _concrete_tensor_bytes(_node_val(sg.nodes[vid]))
            if b is not None:
                # Eliminating an intermediate tensor saves 1 HBM write + 1 HBM read.
                eliminated_hbm_bytes += 2 * b

    eliminated_launches = max(0, real_ops - 1)
    is_profitable = (
        eliminated_launches >= 1
        or eliminated_intermediates >= 1
        or (has_split and real_ops >= 1)
        or self_prof
    )
    return is_profitable, real_ops, eliminated_hbm_bytes


def _plan_partitions(sg: _SemanticGraph) -> Tuple[Dict[int, int], Dict[int, _IncrementalCluster]]:
    """Produce single-source-of-truth `partition[node_id] = cluster_id` over read-only `sg`."""
    partition: Dict[int, int] = {}
    active_clusters: Dict[int, _IncrementalCluster] = {}
    split_src_to_cid: Dict[int, int] = {}
    next_cid = 0

    for vid in range(len(sg.nodes)):
        sp = sg.specs.get(vid)
        if sp is None:
            continue

        cand_cids: List[int] = []
        seen_cids: Set[int] = set()
        for op in sp.operands:
            if op[0] == "tensor":
                pid = sg.node_to_id[op[1]]
                cid = partition.get(pid, -1)
                if cid >= 0 and cid not in seen_cids:
                    cl = active_clusters[cid]
                    if _shape_eq(cl.anchor_shape, sp.anchor_shape):
                        seen_cids.add(cid)
                        cand_cids.append(cid)

        if sp.op_kind == "split_half":
            src_id = sg.node_to_id[sp.operands[0][1]]
            sib_cid = split_src_to_cid.get(src_id, -1)
            if sib_cid >= 0 and sib_cid not in seen_cids and sib_cid in active_clusters:
                cl = active_clusters[sib_cid]
                if _shape_eq(cl.anchor_shape, sp.anchor_shape):
                    seen_cids.add(sib_cid)
                    cand_cids.append(sib_cid)

        chosen_cid = -1
        if len(cand_cids) == 1:
            cl = active_clusters[cand_cids[0]]
            if _try_extend_cluster(sg, cl, vid):
                partition[vid] = cl.cid
                chosen_cid = cl.cid
        elif len(cand_cids) > 1:
            cl_group = [active_clusters[c] for c in cand_cids]
            host = _try_merge_clusters_with_node(sg, cl_group, vid)
            if host is not None:
                for c in cl_group:
                    if c is not host:
                        active_clusters.pop(c.cid, None)
                        for m in c.members:
                            partition[m] = host.cid
                            if sg.specs[m].op_kind == "split_half":
                                split_src_to_cid[sg.node_to_id[sg.specs[m].operands[0][1]]] = host.cid
                partition[vid] = host.cid
                chosen_cid = host.cid
            else:
                for c in cl_group:
                    if _try_extend_cluster(sg, c, vid):
                        partition[vid] = c.cid
                        chosen_cid = c.cid
                        break

        if chosen_cid < 0:
            if cand_cids:
                _COMPILE_STATS["clusters_rejected"] += 1
            cid = next_cid
            next_cid += 1
            new_cl = _make_singleton_cluster(sg, cid, vid)
            active_clusters[cid] = new_cl
            partition[vid] = cid
            chosen_cid = cid

        if sp.op_kind == "split_half":
            split_src_to_cid[sg.node_to_id[sp.operands[0][1]]] = chosen_cid

    return partition, active_clusters


# ---------------------------------------------------------------------------
# VLIW Kernel Lowering (Pure Function of Read-Only SemanticGraph + Cluster)
# ---------------------------------------------------------------------------

def _lower_cluster_to_kernel(
    sg: _SemanticGraph,
    ordered_members: Sequence[int],
    member_set: Set[int],
    anchor_shape: Tuple[Any, ...],
    is_row_reduce: bool,
    kernel_name: str,
) -> Tuple[Any, List[int], List[int], List[int]]:
    """Build `_C.CodegenKernel` from a validated cluster using normalized logical liveness."""
    phys_inputs: List[Tuple[int, str, str]] = []  # (pid, dtype, bcast)
    phys_idx_map: Dict[Tuple[int, str], int] = {}
    val_for_input: Dict[Tuple[int, str, int], int] = {}

    srf_ids: List[int] = []
    srf_idx_map: Dict[int, int] = {}

    for vid in ordered_members:
        sp = sg.specs[vid]
        for op in sp.operands:
            kind = op[0]
            if kind == "tensor":
                pid = sg.node_to_id[op[1]]
                if pid not in member_set:
                    dep_v = _node_val(op[1])
                    bcast = _classify_bcast(dep_v.shape, anchor_shape)
                    assert bcast is not None
                    key = (pid, bcast)
                    if key not in phys_idx_map:
                        phys_idx_map[key] = len(phys_inputs)
                        phys_inputs.append((pid, _dtype_code(dep_v.dtype), bcast))  # type: ignore[arg-type]
            elif kind == "split":
                pid = sg.node_to_id[op[1]]
                key = (pid, "split")
                if key not in phys_idx_map:
                    src_v = _node_val(op[1])
                    phys_idx_map[key] = len(phys_inputs)
                    phys_inputs.append((pid, _dtype_code(src_v.dtype), "split"))  # type: ignore[arg-type]
            elif kind == "srf":
                sid = sg.node_to_id[op[1]]
                if sid not in srf_idx_map:
                    srf_idx_map[sid] = len(srf_ids)
                    srf_ids.append(sid)

    next_val = 0
    for pid, _dt, bcast in phys_inputs:
        if bcast == "split":
            val_for_input[(pid, "split", 0)] = next_val
            val_for_input[(pid, "split", 1)] = next_val + 1
            next_val += 2
        else:
            val_for_input[(pid, bcast, 0)] = next_val
            next_val += 1

    val_for_srf: Dict[int, int] = {}
    for sid in srf_ids:
        val_for_srf[sid] = next_val
        next_val += 1

    ops_ir: List[Tuple[str, int, int, int, float]] = []
    const_cache: Dict[Tuple[float, bool], int] = {}

    def emit(op: str, a: int = 0, b: int = 0, c: int = 0, imm: float = 0.0) -> int:
        nonlocal next_val
        v = next_val
        next_val += 1
        ops_ir.append((op, a, b, c, float(imm)))
        return v

    def emit_const(v: float) -> int:
        fv = float(v)
        key = (fv, math.copysign(1.0, fv) < 0.0)
        if key in const_cache:
            return const_cache[key]
        cid_v = emit("const", imm=fv)
        const_cache[key] = cid_v
        return cid_v

    node_val_id: Dict[int, int] = {}

    def resolve_op(op: Tuple[Any, ...]) -> int:
        kind = op[0]
        if kind == "const":
            return emit_const(op[1])
        if kind == "srf":
            return val_for_srf[sg.node_to_id[op[1]]]
        if kind == "split":
            return val_for_input[(sg.node_to_id[op[1]], "split", op[2])]
        pid = sg.node_to_id[op[1]]
        if pid in node_val_id:
            return node_val_id[pid]
        dep_v = _node_val(op[1])
        bcast = _classify_bcast(dep_v.shape, anchor_shape)
        assert bcast is not None
        return val_for_input[(pid, bcast, 0)]

    for vid in ordered_members:
        sp = sg.specs[vid]
        ok = sp.op_kind
        if ok in ("split_half", "identity"):
            node_val_id[vid] = resolve_op(sp.operands[0])
        elif ok == "square":
            a = resolve_op(sp.operands[0])
            node_val_id[vid] = emit("mul", a, a)
        elif ok == "logical_not":
            a = resolve_op(sp.operands[0])
            node_val_id[vid] = emit("cmp_eq", a, emit_const(0.0))
        elif ok == "logical_and":
            a = resolve_op(sp.operands[0])
            b = resolve_op(sp.operands[1])
            z = emit_const(0.0)
            node_val_id[vid] = emit("mul", emit("cmp_ne", a, z), emit("cmp_ne", b, z))
        elif ok == "logical_or":
            a = resolve_op(sp.operands[0])
            b = resolve_op(sp.operands[1])
            z = emit_const(0.0)
            node_val_id[vid] = emit("cmp_ne", emit("add", emit("cmp_ne", a, z), emit("cmp_ne", b, z)), z)
        elif ok in (
            "neg",
            "abs",
            "exp",
            "log",
            "rcp",
            "rsqrt",
            "sqrt",
            "sigmoid",
            "tanh",
            "silu",
            "gelu_tanh",
            "gelu_erf",
            "relu",
            "softplus",
            "sin",
            "cos",
            "cast_bf16",
            "cast_fp16",
            "cast_fp8",
            "cast_fp32",
            "cast_bool",
        ):
            node_val_id[vid] = emit(ok, resolve_op(sp.operands[0]))
        elif ok in (
            "add",
            "sub",
            "mul",
            "div",
            "min",
            "max",
            "cmp_eq",
            "cmp_ne",
            "cmp_lt",
            "cmp_le",
            "cmp_gt",
            "cmp_ge",
        ):
            node_val_id[vid] = emit(ok, resolve_op(sp.operands[0]), resolve_op(sp.operands[1]))
        elif ok in ("clamp", "where"):
            node_val_id[vid] = emit(
                ok, resolve_op(sp.operands[0]), resolve_op(sp.operands[1]), resolve_op(sp.operands[2])
            )
        elif ok == "row_sum":
            node_val_id[vid] = emit("reduce_sum", resolve_op(sp.operands[0]))
        elif ok == "row_mean":
            node_val_id[vid] = emit("mul", emit("reduce_sum", resolve_op(sp.operands[0])), emit("inv_cols"))
        elif ok == "row_amax":
            node_val_id[vid] = emit("reduce_max", resolve_op(sp.operands[0]))
        elif ok == "row_amin":
            node_val_id[vid] = emit("reduce_min", resolve_op(sp.operands[0]))
        elif ok == "softmax":
            x = resolve_op(sp.operands[0])
            m = emit("reduce_max", x)
            e = emit("exp", emit("sub", x, m))
            node_val_id[vid] = emit("mul", e, emit("rcp", emit("reduce_sum", e)))
        elif ok == "rms_norm":
            x = resolve_op(sp.operands[0])
            mean_sq = emit("mul", emit("reduce_sum_sq", x), emit("inv_cols"))
            rstd = emit("rsqrt", emit("add", mean_sq, emit_const(sp.extra["eps"])))
            y = emit("mul", x, rstd)
            if len(sp.operands) >= 2:
                y = emit("mul", y, resolve_op(sp.operands[1]))
            node_val_id[vid] = y
        elif ok == "layer_norm":
            x = resolve_op(sp.operands[0])
            inv = emit("inv_cols")
            mean = emit("mul", emit("reduce_sum", x), inv)
            diff = emit("sub", x, mean)
            var = emit("mul", emit("reduce_sum_sq", diff), inv)
            rstd = emit("rsqrt", emit("add", var, emit_const(sp.extra["eps"])))
            y = emit("mul", diff, rstd)
            idx_op = 1
            if sp.extra.get("has_w", False):
                y = emit("mul", y, resolve_op(sp.operands[idx_op]))
                idx_op += 1
            if sp.extra.get("has_b", False):
                y = emit("add", y, resolve_op(sp.operands[idx_op]))
            node_val_id[vid] = y
        else:
            raise ValueError(f"Unsupported op_kind in lowering: {ok}")

    # Physical outputs are uniquely determined by normalized logical liveness!
    out_ids: List[int] = [
        vid
        for vid in ordered_members
        if sg.specs[vid].op_kind != "split_half"
        and any(uid not in member_set for uid in sg.logical_users[vid])
    ]
    out_specs = [
        (node_val_id[vid], sg.specs[vid].out_dtype, sg.specs[vid].is_row_scalar_out, sg.specs[vid].keepdim)
        for vid in out_ids
    ]
    in_specs = [(dt, bcast) for (_pid, dt, bcast) in phys_inputs]
    in_ids = [pid for (pid, _dt, _bcast) in phys_inputs]

    kernel = _C.CodegenKernel(
        "row_reduce" if is_row_reduce else "pointwise",
        kernel_name,
        in_specs,
        len(srf_ids),
        ops_ir,
        out_specs,
    )
    return kernel, in_ids, srf_ids, out_ids


# ---------------------------------------------------------------------------
# Stage 3: One-Shot Kahn Topological Execution Graph Emitter
# ---------------------------------------------------------------------------

@dataclass
class _LoweredCluster:
    cid: int
    kernel: Any
    in_ids: List[int]
    srf_ids: List[int]
    out_ids: List[int]
    member_set: Set[int]
    covered_ids: Set[int]
    first_topo: int
    real_ops: int


def _emit_execution_graph(
    sg: _SemanticGraph,
    lowered: Dict[int, _LoweredCluster],
) -> fx.GraphModule:
    """Emit a brand-new `fx.GraphModule` in exact Kahn topological order of the contracted DAG."""
    if not lowered:
        return sg.gm

    # Map every node id to its execution unit:
    #   ("cluster", cid) for fused members & their covered wrappers
    #   ("node", vid)    for unfused non-placeholder / non-output FX nodes
    node_to_unit: Dict[int, Tuple[str, int]] = {}
    elided_ids: Set[int] = set()
    for cid, lc in lowered.items():
        for vid in lc.member_set:
            node_to_unit[vid] = ("cluster", cid)
        for cov_id in lc.covered_ids:
            node_to_unit[cov_id] = ("cluster", cid)
            elided_ids.add(cov_id)

    # Also elide pure `split`/`chunk` parents whose every user is a fused `split_half`!
    for vid, n in enumerate(sg.nodes):
        if vid in node_to_unit or n.op in ("placeholder", "get_attr", "output"):
            continue
        if n.op == "call_function" and n.target in (
            torch.ops.aten.split.Tensor,
            torch.ops.aten.chunk.default,
        ):
            if n.users and all(
                sg.node_to_id[u] in node_to_unit
                and sg.specs.get(sg.node_to_id[u]) is not None
                and sg.specs[sg.node_to_id[u]].op_kind == "split_half"
                for u in n.users
            ):
                elided_ids.add(vid)

    units: List[Tuple[str, int]] = []
    unit_orig_topo: Dict[Tuple[str, int], int] = {}
    for cid, lc in lowered.items():
        u = ("cluster", cid)
        units.append(u)
        unit_orig_topo[u] = lc.first_topo

    for vid, n in enumerate(sg.nodes):
        if n.op in ("placeholder", "get_attr", "output"):
            continue
        if vid in node_to_unit or vid in elided_ids:
            continue
        u = ("node", vid)
        node_to_unit[vid] = u
        units.append(u)
        unit_orig_topo[u] = vid

    # Build contracted DAG dependencies between units (including mutable-op ordering edges).
    unit_preds: Dict[Tuple[str, int], Set[Tuple[str, int]]] = {u: set() for u in units}
    unit_users: Dict[Tuple[str, int], Set[Tuple[str, int]]] = {u: set() for u in units}

    def add_edge(src_u: Tuple[str, int], dst_u: Tuple[str, int]) -> None:
        if src_u != dst_u and src_u in unit_preds and dst_u in unit_preds:
            if src_u not in unit_preds[dst_u]:
                unit_preds[dst_u].add(src_u)
                unit_users[src_u].add(dst_u)

    for cid, lc in lowered.items():
        dst_u = ("cluster", cid)
        for pid in lc.in_ids + lc.srf_ids:
            src_u = node_to_unit.get(pid)
            if src_u is not None:
                add_edge(src_u, dst_u)
        # Preserve ordering relative to any unfunctionalized mutable custom op touching inputs.
        if sg.mutable_op_topos:
            first_m = min(lc.member_set)
            last_m = max(lc.member_set)
            for pid in lc.in_ids:
                for mt in sg.mutable_op_topos.get(pid, ()):
                    mut_u = node_to_unit.get(mt)
                    if mut_u is not None:
                        if mt < first_m:
                            add_edge(mut_u, dst_u)
                        elif mt > last_m:
                            add_edge(dst_u, mut_u)

    for vid, n in enumerate(sg.nodes):
        dst_u = node_to_unit.get(vid)
        if dst_u is None or dst_u[0] != "node":
            continue
        for arg in _extract_nodes(n.args) + _extract_nodes(n.kwargs):
            pid = sg.node_to_id.get(arg, -1)
            if pid >= 0:
                src_u = node_to_unit.get(pid)
                if src_u is not None:
                    add_edge(src_u, dst_u)

    # Kahn topological sort with min-heap tie-breaking on original topological position.
    indeg: Dict[Tuple[str, int], int] = {u: len(ps) for u, ps in unit_preds.items()}
    ready: List[Tuple[int, str, int]] = [
        (unit_orig_topo[u], u[0], u[1]) for u, d in indeg.items() if d == 0
    ]
    heapq.heapify(ready)
    topo_units: List[Tuple[str, int]] = []
    while ready:
        _t, kind, uid = heapq.heappop(ready)
        u = (kind, uid)
        topo_units.append(u)
        for nxt in unit_users[u]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(ready, (unit_orig_topo[nxt], nxt[0], nxt[1]))

    if len(topo_units) != len(units):
        raise RuntimeError("Contracted fusion DAG contains a cycle; aborting lowering")

    # Emit brand-new fx.Graph cleanly from scratch.
    new_graph = fx.Graph()
    val_map: Dict[fx.Node, fx.Node] = {}
    new_submodules: Dict[str, torch.nn.Module] = {}

    # 1. Emit placeholders and get_attr nodes first in original order.
    for n in sg.nodes:
        if n.op in ("placeholder", "get_attr"):
            nn = new_graph.node_copy(n, lambda x: val_map[x])
            nn.meta = dict(n.meta)
            val_map[n] = nn

    # 2. Emit every unit in verified Kahn topological order.
    kernel_idx = 0
    for kind, uid in topo_units:
        if kind == "node":
            orig_n = sg.nodes[uid]
            nn = new_graph.node_copy(orig_n, lambda x: val_map[x])
            nn.meta = dict(orig_n.meta)
            val_map[orig_n] = nn
        else:
            lc = lowered[uid]
            attr_name = f"_gaudi_codegen_{kernel_idx}"
            while hasattr(sg.gm, attr_name) or attr_name in new_submodules:
                kernel_idx += 1
                attr_name = f"_gaudi_codegen_{kernel_idx}"
            new_submodules[attr_name] = _CodegenRunner(lc.kernel)
            kernel_idx += 1

            srf_exprs = [
                new_graph.call_function(float, args=(val_map[sg.nodes[sid]],))
                for sid in lc.srf_ids
            ]
            in_exprs = [val_map[sg.nodes[pid]] for pid in lc.in_ids]
            fused_node = new_graph.call_module(attr_name, args=(in_exprs, srf_exprs))
            if len(lc.out_ids) == 1:
                onode = sg.nodes[lc.out_ids[0]]
                fused_node.meta["example_value"] = _node_val(onode)
                val_map[onode] = fused_node
            else:
                fused_node.meta["example_value"] = tuple(_node_val(sg.nodes[o]) for o in lc.out_ids)
                for oi, oid in enumerate(lc.out_ids):
                    onode = sg.nodes[oid]
                    gi = new_graph.call_function(operator.getitem, args=(fused_node, oi))
                    gi.meta["example_value"] = _node_val(onode)
                    val_map[onode] = gi

    # 3. Emit output node.
    for n in sg.nodes:
        if n.op == "output":
            nn = new_graph.node_copy(n, lambda x: val_map[x])
            nn.meta = dict(n.meta)

    # Assemble root dict with existing referenced modules/attrs + new VLIW runners so
    # `fx.GraphModule` never mutates `sg.gm` and resolves every `call_module` / `get_attr`.
    root_dict: Dict[str, Any] = dict(new_submodules)
    for n in sg.nodes:
        if n.op == "call_module":
            t = str(n.target)
            if t not in root_dict:
                root_dict[t] = sg.gm.get_submodule(t)
        elif n.op == "get_attr":
            t = str(n.target)
            if t not in root_dict:
                obj: Any = sg.gm
                for part in t.split("."):
                    obj = getattr(obj, part)
                root_dict[t] = obj

    return fx.GraphModule(root_dict, new_graph)


def _partition_and_lower_codegen(gm: fx.GraphModule) -> Tuple[fx.GraphModule, int, int, int]:
    """Run Stage 1 (Semantic IR) -> Stage 2 (Partition) -> Stage 3 (Kahn DAG Emit)."""
    sg = _build_semantic_graph(gm)
    if not sg.specs:
        return (gm, 0, 0, 0)

    _partition, active_clusters = _plan_partitions(sg)
    clusters = list(active_clusters.values())
    for cl in clusters:
        if len(cl.members) > 1:
            cl.members.sort()
    clusters.sort(key=lambda c: c.members[0])

    lowered: Dict[int, _LoweredCluster] = {}
    fused_kernels = 0
    nodes_fused = 0
    eliminated_hbm_bytes = 0
    k_seq = 0

    for cl in clusters:
        ext_out_set = set(cl.ext_out_user_counts.keys())
        is_prof, real_ops, elim_bytes = _evaluate_cluster_profitability(sg, cl.members, ext_out_set)
        if not is_prof:
            continue
        if not cl.valid or cl.max_in_topo >= cl.min_out_topo or cl.max_in_topo < 0:
            _COMPILE_STATS["clusters_rejected"] += 1
            continue

        is_row_reduce = cl.max_stage > 0
        kname = f"{'rr' if is_row_reduce else 'pw'}_{k_seq}_{real_ops}ops"
        try:
            kernel, in_ids, srf_ids, out_ids = _lower_cluster_to_kernel(
                sg, cl.members, cl.member_set, cl.anchor_shape, is_row_reduce, kname
            )
        except Exception as exc:
            _COMPILE_STATS["vliw_compile_fallbacks"] += 1
            logger.debug("torch.compile(gaudi): fallback on cluster %s (%s)", kname, exc)
            continue

        if not out_ids:
            continue

        covered_ids: Set[int] = set()
        for vid in cl.members:
            for cov in sg.specs[vid].covered_fx_nodes:
                covered_ids.add(sg.node_to_id[cov])

        lowered[cl.cid] = _LoweredCluster(
            cid=cl.cid,
            kernel=kernel,
            in_ids=in_ids,
            srf_ids=srf_ids,
            out_ids=out_ids,
            member_set=cl.member_set,
            covered_ids=covered_ids,
            first_topo=cl.members[0],
            real_ops=real_ops,
        )
        k_seq += 1
        fused_kernels += 1
        nodes_fused += real_ops
        eliminated_hbm_bytes += elim_bytes

    if not lowered:
        return (gm, 0, 0, 0)

    new_gm = _emit_execution_graph(sg, lowered)
    return (new_gm, fused_kernels, nodes_fused, eliminated_hbm_bytes)


# ---------------------------------------------------------------------------
# Formal PyTorch Dynamo Backend Registration (`torch.compile(backend="gaudi")`)
# ---------------------------------------------------------------------------

def _gaudi_fw_compiler(
    gm: fx.GraphModule, example_inputs: List[torch.Tensor]
) -> fx.GraphModule:
    """Lower a PyTorch-functionalized canonical ATen FX graph to GaudiRT VLIW kernels."""
    t0 = time.perf_counter()
    try:
        has_meta = any(
            "example_value" in n.meta or "val" in n.meta
            for n in gm.graph.nodes
            if n.op == "placeholder"
        )
        if not has_meta and example_inputs:
            from torch.fx.passes.fake_tensor_prop import FakeTensorProp

            FakeTensorProp(gm).propagate(*example_inputs)

        new_gm, fused_k, fused_n, elim_bytes = _partition_and_lower_codegen(gm)
        if new_gm is not gm:
            new_gm.graph.lint()
            new_gm.recompile()
        _COMPILE_STATS["graphs_compiled"] += 1
        _COMPILE_STATS["fused_kernels"] += fused_k
        _COMPILE_STATS["nodes_fused"] += fused_n
        _COMPILE_STATS["eliminated_hbm_bytes"] += elim_bytes
        _COMPILE_STATS["compile_time_us"] += int((time.perf_counter() - t0) * 1e6)
        return new_gm
    except Exception as exc:
        _COMPILE_STATS["graph_fallbacks"] += 1
        _COMPILE_STATS["compile_time_us"] += int((time.perf_counter() - t0) * 1e6)
        logger.warning(
            "torch.compile(backend='gaudi'): VLIW lowering failed (%s); falling back to unmodified FX graph",
            exc,
        )
        return gm


def gaudi_compile_backend(
    gm: fx.GraphModule, example_inputs: List[torch.Tensor]
) -> Callable[..., Any]:
    """Formal `torch.compile(backend="gaudi")` compiler entry point."""
    from torch._dynamo.backends.common import aot_autograd

    return aot_autograd(fw_compiler=_gaudi_fw_compiler)(gm, example_inputs)


_BACKEND_REGISTERED = False


def register_compile_backend() -> None:
    """Register `'gaudi'` as a first-class `torch.compile` backend."""
    global _BACKEND_REGISTERED
    if _BACKEND_REGISTERED:
        return
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "register_backend"):
        try:
            torch._dynamo.register_backend(name="gaudi", compiler_fn=gaudi_compile_backend)
        except Exception as exc:
            if "already registered" not in str(exc).lower():
                raise
    _BACKEND_REGISTERED = True


__all__ = [
    "gaudi_compile_backend",
    "get_compile_stats",
    "register_compile_backend",
    "reset_compile_stats",
]
