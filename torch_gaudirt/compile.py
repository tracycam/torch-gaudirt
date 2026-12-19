# SPDX-License-Identifier: Apache-2.0
"""Formal `torch.compile(backend="gaudi")` AOTAutograd-to-VLIW compiler backend.

First-principles 4-stage domain compiler architecture:
  1. PyTorch `aot_autograd` (`keep_inference_input_mutations=True`) owns ALL
     Python semantics: in-place mutations, view/alias tracking, overlapping
     inputs, `out=` writes, and copy-back epilogues, producing a canonical
     functional ATen FX graph. Any `auto_functionalized*` higher-order custom
     ops are reinplaced back to in-place calls via PyTorch's official
     `reinplace_inplaceable_ops` + `decompose_auto_functionalized` passes so
     large mutated buffers (e.g. multi-GB KV cache pools) are never cloned.
     (Note on RNG: upstream `aot_autograd` eliminates unused random ops before
     invoking `_gaudi_fw_compiler`; workloads requiring exact eager-identical
     RNG counter advancement for dead random calls must use an execution path
     that preserves them.)
  2. Stage 1 (`_build_semantic_graph`) constructs an immutable read-only
     `_SemanticGraph` with:
       - Access-annotated data edges (`Full`, `ColVec`, `RowVec`, `SplitHalf(0|1)`)
         so zero-copy views (`chunk`/`split`) are edge attributes rather than fake
         cluster nodes (eliminating escaping-view special cases).
       - Monotonic effect segment barriers (`seg_ids`): every node with observable
         side effects (`node.is_impure()`, `schema.is_mutable`, `call_module`, or
         `call_method`) sits alone in its own odd-numbered segment. Pure ops never
         fuse or reorder across an effect barrier, eliminating ad-hoc alias
         inference and pairwise ordering edges without inserting host syncs or L0
         hardware barriers.
       - Hardware limits queried from GaudiRT C-ABI via `_C.codegen_limits()`.
  3. Stage 2 (`_plan_partitions`) produces a single partition map
     `partition[node_id] = cluster_id` within each pure segment via incremental
     small-to-large clustering (O(N) on chains, O(1) high-fanout boundary merge),
     exact `D(v) = R(v) + max_{u in Pred(v) ∩ C} D(u)` reduction depth, and
     normalized logical liveness.
  4. Stage 3 (`_emit_execution_graph`) keeps only nodes backwards-reachable from
     `output` or `effectful_ids`, runs Kahn topological sort independently inside
     each segment in ascending `seg_id` order, and emits a brand-new
     `fx.GraphModule` without mutating the original graph.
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
# Authoritative Hardware Limits (queried from GaudiRT C-ABI via _C)
# ---------------------------------------------------------------------------

def _get_codegen_limits() -> Tuple[int, int, int]:
    lim = _C.codegen_limits()
    return (int(lim["max_tensors"]), int(lim["max_srfs"]), int(lim["max_reduce_stages"]))


# ---------------------------------------------------------------------------
# Compile Telemetry (strictly distinguishing logical estimates from HW metrics)
# ---------------------------------------------------------------------------

_COMPILE_STATS: Dict[str, int] = {
    "graphs_compiled": 0,
    "fused_kernels": 0,
    "nodes_fused": 0,
    "clusters_rejected": 0,
    "vliw_compile_fallbacks": 0,
    "graph_fallbacks": 0,
    "estimated_eliminated_logical_bytes": 0,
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


def _is_effectful_node(node: fx.Node) -> bool:
    """True for any node with observable or unknown side effects (barrier for fusion/reordering)."""
    if node.op in ("placeholder", "get_attr", "output"):
        return False
    if node.op in ("call_module", "call_method") or _has_mutable_schema(node):
        return True
    try:
        return bool(node.is_impure())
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
    """Classify `tensor_shape` under exact ATen right-aligned broadcasting to `anchor_shape`."""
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
# Canonical ATen Op Dispatch & Stage 1: Immutable SemanticGraph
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
        aten.alias.default: "view_id",
        aten.detach.default: "view_id",
        aten.view.default: "view_id",
        aten.reshape.default: "view_id",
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
    gaudi_ops = getattr(torch.ops, "gaudi", None)
    if gaudi_ops is not None:
        if hasattr(gaudi_ops, "rms_norm"):
            m[gaudi_ops.rms_norm.default] = "gaudi_rms_norm"
        if hasattr(gaudi_ops, "swiglu"):
            m[gaudi_ops.swiglu.default] = "gaudi_swiglu"
        if hasattr(gaudi_ops, "gated_mul_add"):
            m[gaudi_ops.gated_mul_add.default] = "gaudi_gated_mul_add"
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
    # Access-annotated operands:
    #   ("tensor", fx.Node) | ("split", fx.Node, half_idx) | ("const", float) | ("srf", fx.Node)
    operands: List[Tuple[Any, ...]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)
    self_profitable: bool = False
    op_weight: int = 1
    covered_fx_nodes: Tuple[fx.Node, ...] = ()


def _detect_split_half(node: fx.Node) -> Optional[Tuple[fx.Node, int, Tuple[Any, ...], str]]:
    """Detect zero-copy half-split views from `split`/`chunk` or `aten.slice.Tensor`."""
    if node.op != "call_function":
        return None
    out_v = _node_val(node)
    if not _is_gaudi_tensor(out_v):
        return None
    dt = _dtype_code(out_v.dtype)
    if dt is None:
        return None

    # Pattern 1: `aten.slice.Tensor(src, dim, start, end, step=1)` splitting last dim in half.
    if node.target is torch.ops.aten.slice.Tensor:
        if len(node.args) < 4 or not isinstance(node.args[0], fx.Node):
            return None
        step = node.args[4] if len(node.args) >= 5 else node.kwargs.get("step", 1)
        if step not in (1, None):
            return None
        src_node = node.args[0]
        src_v = _node_val(src_node)
        if not _is_contiguous_gaudi_tensor(src_v) or src_v.ndim < 1:
            return None
        dim_arg = node.args[1]
        if not isinstance(dim_arg, int):
            return None
        norm_dim = dim_arg if dim_arg >= 0 else src_v.ndim + dim_arg
        if norm_dim != src_v.ndim - 1:
            return None
        half = out_v.shape[-1]
        if not _dim_eq(half * 2, src_v.shape[-1]) or not _shape_eq(out_v.shape[:-1], src_v.shape[:-1]):
            return None
        start, end = node.args[2], node.args[3]
        if start in (0, None) and _dim_eq(end, half):
            return (src_node, 0, tuple(out_v.shape), dt)
        if _dim_eq(start, half) and (
            end is None
            or _dim_eq(end, src_v.shape[-1])
            or (isinstance(end, int) and isinstance(src_v.shape[-1], int) and end >= src_v.shape[-1])
        ):
            return (src_node, 1, tuple(out_v.shape), dt)
        return None

    # Pattern 2: `getitem(split(x, C, -1) | chunk(x, 2, -1), 0|1)`.
    if node.target is not operator.getitem:
        return None
    if len(node.args) != 2 or not isinstance(node.args[0], fx.Node):
        return None
    idx = node.args[1]
    if not isinstance(idx, int) or idx not in (0, 1):
        return None
    parent = node.args[0]

    is_half_split = False
    src_node = None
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


def _make_operand(
    arg: Any,
    split_half_map: Dict[fx.Node, Tuple[fx.Node, int, Tuple[Any, ...], str]],
    anchor_shape: Optional[Tuple[Any, ...]] = None,
) -> Optional[Tuple[Any, ...]]:
    """Convert an FX argument into an access-annotated operand (promoting split views to edges)."""
    if _is_const_scalar(arg):
        return ("const", float(arg))
    if isinstance(arg, fx.Node):
        if arg in split_half_map:
            src_node, half_idx, half_shape, _half_dt = split_half_map[arg]
            if anchor_shape is None or _shape_eq(half_shape, anchor_shape):
                return ("split", src_node, half_idx)
        v = _node_val(arg)
        if _is_gaudi_tensor(v):
            if _dtype_code(v.dtype) is None:
                return None
            return ("tensor", arg)
        if _is_dynamic_scalar_node(arg):
            return ("srf", arg)
    return None


def _detect_native_layer_norm_out(
    node: fx.Node,
    split_half_map: Dict[fx.Node, Tuple[fx.Node, int, Tuple[Any, ...], str]],
) -> Optional[_NodeSpec]:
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
    in_op = _make_operand(args[0], split_half_map, out_shape)
    if in_op is None:
        return None
    ops_list: List[Tuple[Any, ...]] = [in_op]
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


def _propagate_row_scalar_anchor(
    spec: _NodeSpec,
    out_shape: Tuple[Any, ...],
    prev_specs: Dict[fx.Node, _NodeSpec],
) -> None:
    """Propagate parent 2D anchor shape onto post-reduce row-scalar ops (e.g. `rsqrt(var + eps)`)."""
    if spec.is_row_scalar_out or spec.reduce_stages > 0 or spec.out_dtype == "fp8":
        return
    tensor_deps = [op[1] for op in spec.operands if op[0] == "tensor"]
    if not tensor_deps or any(op[0] == "split" for op in spec.operands):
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


def _detect_gaudi_multi_output_getitem(
    node: fx.Node,
    split_half_map: Dict[fx.Node, Tuple[fx.Node, int, Tuple[Any, ...], str]],
    parent_siblings: Dict[fx.Node, Dict[int, fx.Node]],
) -> Optional[_NodeSpec]:
    """Normalize `getitem` outputs of pure functional 2-output `torch.ops.gaudi.*` ops."""
    if node.op != "call_function" or node.target is not operator.getitem:
        return None
    if len(node.args) != 2 or not isinstance(node.args[0], fx.Node):
        return None
    idx = node.args[1]
    if not isinstance(idx, int) or idx not in (0, 1):
        return None
    parent = node.args[0]
    if parent.op != "call_function":
        return None
    gaudi_ops = getattr(torch.ops, "gaudi", None)
    if gaudi_ops is None:
        return None
    # Every user of `parent` must be a valid `getitem(parent, 0|1)`.
    if not all(
        u.op == "call_function"
        and u.target is operator.getitem
        and len(u.args) == 2
        and u.args[0] is parent
        and isinstance(u.args[1], int)
        and u.args[1] in (0, 1)
        for u in parent.users
    ):
        return None

    out_val = _node_val(node)
    if not _is_contiguous_gaudi_tensor(out_val):
        return None
    out_dt = _dtype_code(out_val.dtype)
    if out_dt is None:
        return None

    # 1. `gaudi.fused_add_rms_norm(x, residual, gamma, eps=1e-6, weight_offset=0.0) -> (norm_out, res_out)`
    farn_op = getattr(gaudi_ops, "fused_add_rms_norm", None)
    if farn_op is not None and parent.target is farn_op.default:
        args, kwargs = parent.args, parent.kwargs
        if len(args) < 3 or not all(isinstance(args[k], fx.Node) for k in range(3)):
            return None
        x_n, r_n, w_n = args[0], args[1], args[2]
        x_v, r_v, w_v = _node_val(x_n), _node_val(r_n), _node_val(w_n)
        if (
            not _is_contiguous_gaudi_tensor(x_v)
            or not _is_contiguous_gaudi_tensor(r_v)
            or not _is_gaudi_tensor(w_v)
            or x_v.ndim < 1
            or (isinstance(x_v.shape[-1], int) and x_v.shape[-1] == 0)
            or x_v.dtype not in _FLOAT_DTYPES
            or r_v.dtype not in _FLOAT_DTYPES
            or w_v.dtype not in _FLOAT_DTYPES
            or not _shape_eq(x_v.shape, r_v.shape)
        ):
            return None
        out_shape = tuple(x_v.shape)
        if _classify_bcast(w_v.shape, out_shape) != "col":
            return None
        eps = args[3] if len(args) >= 4 else kwargs.get("eps", 1e-6)
        weight_offset = args[4] if len(args) >= 5 else kwargs.get("weight_offset", 0.0)
        if not (_is_const_scalar(eps) and _is_const_scalar(weight_offset)):
            return None
        op_x = _make_operand(x_n, split_half_map, out_shape)
        op_r = _make_operand(r_n, split_half_map, out_shape)
        if op_x is None or op_r is None:
            return None
        if idx == 1:
            return _NodeSpec(
                node=node,
                op_kind="add",
                anchor_shape=out_shape,
                out_dtype=out_dt,
                operands=[op_x, op_r],
                self_profitable=False,
                op_weight=0,
                covered_fx_nodes=(parent,),
            )
        # idx == 0 (norm_out): depend on sibling `res_out` (`getitem(p, 1)`) when present & earlier
        # in topological order so `{res_out, norm_out}` share one `add(x, res)` and cluster cleanly.
        sib1 = parent_siblings.get(parent, {}).get(1, None)
        if sib1 is not None:
            return _NodeSpec(
                node=node,
                op_kind="rms_norm",
                anchor_shape=out_shape,
                out_dtype=out_dt,
                reduce_stages=1,
                operands=[("tensor", sib1), ("tensor", w_n)],
                extra={"eps": float(eps), "weight_offset": float(weight_offset)},
                self_profitable=False,
                op_weight=1,
                covered_fx_nodes=(parent,),
            )
        return _NodeSpec(
            node=node,
            op_kind="fused_add_rms_norm",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            reduce_stages=1,
            operands=[op_x, op_r, ("tensor", w_n)],
            extra={"eps": float(eps), "weight_offset": float(weight_offset)},
            self_profitable=False,
            op_weight=1,
            covered_fx_nodes=(parent,),
        )

    # 2. `gaudi.fp8_row_quant(x, fp8_max=240.0) -> (out_fp8, out_scale)`
    fp8q_op = getattr(gaudi_ops, "fp8_row_quant", None)
    if fp8q_op is not None and parent.target is fp8q_op.default:
        args, kwargs = parent.args, parent.kwargs
        if len(args) < 1 or not isinstance(args[0], fx.Node):
            return None
        x_n = args[0]
        x_v = _node_val(x_n)
        if (
            not _is_contiguous_gaudi_tensor(x_v)
            or x_v.ndim < 2
            or (isinstance(x_v.shape[-1], int) and x_v.shape[-1] == 0)
            or x_v.dtype not in _FLOAT_DTYPES
            or _dtype_code(x_v.dtype) == "fp8"
        ):
            return None
        fp8_max = args[1] if len(args) >= 2 else kwargs.get("fp8_max", 240.0)
        if not _is_const_scalar(fp8_max) or float(fp8_max) <= 0.0:
            return None
        anchor_shape = tuple(x_v.shape)
        op_x = _make_operand(x_n, split_half_map, anchor_shape)
        if op_x is None:
            return None
        if idx == 1:
            if out_dt != "fp32":
                return None
            return _NodeSpec(
                node=node,
                op_kind="fp8_row_scale",
                anchor_shape=anchor_shape,
                out_dtype="fp32",
                is_row_scalar_out=True,
                keepdim=False,
                reduce_stages=1,
                operands=[op_x],
                extra={"fp8_max": float(fp8_max)},
                self_profitable=False,
                op_weight=0,
                covered_fx_nodes=(parent,),
            )
        if out_dt != "fp8":
            return None
        return _NodeSpec(
            node=node,
            op_kind="fp8_row_quant_data",
            anchor_shape=anchor_shape,
            out_dtype="fp8",
            is_row_scalar_out=False,
            reduce_stages=1,
            operands=[op_x],
            extra={"fp8_max": float(fp8_max)},
            self_profitable=False,
            op_weight=1,
            covered_fx_nodes=(parent,),
        )

    return None


def _classify_node(
    node: fx.Node,
    split_half_map: Dict[fx.Node, Tuple[fx.Node, int, Tuple[Any, ...], str]],
    parent_siblings: Dict[fx.Node, Dict[int, fx.Node]],
) -> Optional[_NodeSpec]:
    if node.op != "call_function":
        return None
    if _is_effectful_node(node):
        return None
    # Split-half views are edge access maps, NEVER fake compute nodes inside a cluster.
    if node in split_half_map:
        return None

    ln_spec = _detect_native_layer_norm_out(node, split_half_map)
    if ln_spec is not None:
        return ln_spec

    gaudi_multi = _detect_gaudi_multi_output_getitem(node, split_half_map, parent_siblings)
    if gaudi_multi is not None:
        return gaudi_multi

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

    if op_name in ("clone", "view_id"):
        if len(args) < 1 or not isinstance(args[0], fx.Node):
            return None
        if op_name == "clone":
            if len(args) != 1:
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
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None:
            return None
        return _NodeSpec(
            node=node,
            op_kind="identity",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[op0],
            self_profitable=False,
            op_weight=0,
        )

    if op_name in _UNARY_OPS:
        if len(args) != 1 or kwargs:
            return None
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None or op0[0] not in ("tensor", "split"):
            return None
        in_v = _node_val(args[0])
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
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None or op0[0] not in ("tensor", "split"):
            return None
        in_v = _node_val(args[0])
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
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None or op0[0] not in ("tensor", "split"):
            return None
        in_v = _node_val(args[0])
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
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None or op0[0] not in ("tensor", "split"):
            return None
        in_v = _node_val(args[0])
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
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None or op0[0] not in ("tensor", "split"):
            return None
        in_v = _node_val(args[0])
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
            op_lo = _make_operand(lo, split_half_map, out_shape)
            op_hi = _make_operand(hi, split_half_map, out_shape)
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
            op_lo = _make_operand(lo, split_half_map, out_shape)
            if op_lo is None:
                return None
            return _NodeSpec(
                node=node,
                op_kind="max",
                anchor_shape=out_shape,
                out_dtype=out_dt,
                operands=[op0, op_lo],
            )
        op_hi = _make_operand(hi, split_half_map, out_shape)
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
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None:
            return None
        if in_v.dtype == out_val.dtype:
            return _NodeSpec(
                node=node,
                op_kind="identity",
                anchor_shape=out_shape,
                out_dtype=out_dt,
                operands=[op0],
                self_profitable=False,
                op_weight=0,
            )
        return _NodeSpec(
            node=node,
            op_kind=f"cast_{out_dt}",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[op0],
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
        op0 = _make_operand(args[0], split_half_map, out_shape)
        op1 = _make_operand(args[1], split_half_map, out_shape)
        if op0 is None or op1 is None:
            return None
        has_tensor = False
        for raw_arg, op_x in ((args[0], op0), (args[1], op1)):
            if op_x[0] in ("tensor", "split"):
                has_tensor = True
                v = _node_val(raw_arg)
                if op_name in ("logical_and", "logical_or") or op_name.startswith("cmp_"):
                    if v.dtype not in _FLOAT_DTYPES and v.dtype is not torch.bool:
                        return None
                else:
                    if v.dtype not in _FLOAT_DTYPES:
                        return None
                if op_x[0] == "tensor" and _classify_bcast(v.shape, out_shape) is None:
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
        op_c = _make_operand(args[0], split_half_map, out_shape)
        op_x = _make_operand(args[1], split_half_map, out_shape)
        op_y = _make_operand(args[2], split_half_map, out_shape)
        if op_c is None or op_x is None or op_y is None:
            return None
        if out_val.dtype not in _FLOAT_DTYPES and out_val.dtype is not torch.bool:
            return None
        for raw_arg, op_i in ((args[0], op_c), (args[1], op_x), (args[2], op_y)):
            if op_i[0] in ("tensor", "split"):
                v = _node_val(raw_arg)
                if v.dtype not in _FLOAT_DTYPES and v.dtype is not torch.bool:
                    return None
                if op_i[0] == "tensor" and _classify_bcast(v.shape, out_shape) is None:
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
        op0 = _make_operand(args[0], split_half_map, tuple(in_v.shape))
        if op0 is None:
            return None
        return _NodeSpec(
            node=node,
            op_kind=f"row_{op_name}",
            anchor_shape=tuple(in_v.shape),
            out_dtype=out_dt,
            is_row_scalar_out=True,
            keepdim=keepdim,
            reduce_stages=1,
            operands=[op0],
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
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None:
            return None
        return _NodeSpec(
            node=node,
            op_kind="softmax",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            reduce_stages=2,
            operands=[op0],
            self_profitable=True,
        )

    if op_name == "gaudi_rms_norm":
        if len(args) < 2 or not isinstance(args[0], fx.Node) or not isinstance(args[1], fx.Node):
            return None
        in_v = _node_val(args[0])
        w_v = _node_val(args[1])
        if (
            not _is_contiguous_gaudi_tensor(in_v)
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
        weight_offset = args[3] if len(args) >= 4 else kwargs.get("weight_offset", 0.0)
        if not (_is_const_scalar(eps) and _is_const_scalar(weight_offset)):
            return None
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None:
            return None
        return _NodeSpec(
            node=node,
            op_kind="rms_norm",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            reduce_stages=1,
            operands=[op0, ("tensor", args[1])],
            extra={"eps": float(eps), "weight_offset": float(weight_offset)},
            self_profitable=False,
        )

    if op_name == "gaudi_swiglu":
        if len(args) < 1 or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        if (
            not _is_contiguous_gaudi_tensor(in_v)
            or in_v.ndim < 1
            or in_v.dtype not in _FLOAT_DTYPES
            or not _dim_eq(out_shape[-1] * 2, in_v.shape[-1])
            or not _shape_eq(out_shape[:-1], in_v.shape[:-1])
        ):
            return None
        clamp_limit = args[1] if len(args) >= 2 else kwargs.get("clamp_limit", 0.0)
        if not _is_const_scalar(clamp_limit) or float(clamp_limit) < 0.0:
            return None
        return _NodeSpec(
            node=node,
            op_kind="gaudi_swiglu",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[("split", args[0], 0), ("split", args[0], 1)],
            extra={"clamp_limit": float(clamp_limit)},
            self_profitable=False,
        )

    if op_name == "gaudi_gated_mul_add":
        if len(args) < 2 or not isinstance(args[0], fx.Node) or not isinstance(args[1], fx.Node):
            return None
        x_v = _node_val(args[0])
        g_v = _node_val(args[1])
        if (
            not _is_contiguous_gaudi_tensor(x_v)
            or not _is_contiguous_gaudi_tensor(g_v)
            or x_v.dtype not in _FLOAT_DTYPES
            or g_v.dtype not in _FLOAT_DTYPES
            or not _shape_eq(x_v.shape, out_shape)
        ):
            return None
        res_arg = args[2] if len(args) >= 3 else kwargs.get("residual", None)
        sigmoid_gate = bool(args[3] if len(args) >= 4 else kwargs.get("sigmoid_gate", True))
        gate_is_row_scalar = bool(
            args[4] if len(args) >= 5 else kwargs.get("gate_is_row_scalar", False)
        )
        if gate_is_row_scalar:
            if _classify_bcast(g_v.shape, out_shape) != "row":
                return None
        elif not _shape_eq(g_v.shape, out_shape):
            return None
        op_x = _make_operand(args[0], split_half_map, out_shape)
        op_g = _make_operand(args[1], split_half_map, out_shape)
        if op_x is None or op_g is None:
            return None
        ops_list = [op_x, op_g]
        has_res = False
        if res_arg is not None:
            if not isinstance(res_arg, fx.Node):
                return None
            r_v = _node_val(res_arg)
            if (
                not _is_contiguous_gaudi_tensor(r_v)
                or r_v.dtype not in _FLOAT_DTYPES
                or not _shape_eq(r_v.shape, out_shape)
            ):
                return None
            op_r = _make_operand(res_arg, split_half_map, out_shape)
            if op_r is None:
                return None
            ops_list.append(op_r)
            has_res = True
        return _NodeSpec(
            node=node,
            op_kind="gaudi_gated_mul_add",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=ops_list,
            extra={"sigmoid_gate": sigmoid_gate, "has_res": has_res},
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
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None:
            return None
        ops_list: List[Tuple[Any, ...]] = [op0]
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
        op0 = _make_operand(args[0], split_half_map, out_shape)
        if op0 is None:
            return None
        ops_list = [op0]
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
    """Immutable read-only semantic IR segmented by observable effect barriers.

    - `data_preds` / `data_users`: normalized logical value dependencies `E_data`.
    - `effectful_ids`: nodes with observable/unknown side effects (`is_impure()`, mutable,
      `call_module`, `call_method`).
    - `seg_ids`: monotonically non-decreasing segment index. Pure ops share even segments
      (`0, 2, 4, ...`); each effectful barrier occupies its own odd segment (`1, 3, 5, ...`).
      Fusion and reordering occur strictly within a single pure segment (zero cross-barrier
      alias inference, zero pairwise `E_ord` edges).
    """

    gm: fx.GraphModule
    nodes: Tuple[fx.Node, ...]
    node_to_id: Dict[fx.Node, int]
    specs: Dict[int, _NodeSpec]
    covered_parent_owners: Dict[int, Tuple[int, ...]]
    data_preds: Tuple[Tuple[int, ...], ...]
    data_users: Tuple[Tuple[int, ...], ...]
    effectful_ids: Set[int]
    seg_ids: Tuple[int, ...]
    max_tensors: int
    max_srfs: int
    max_reduce_stages: int


def _build_semantic_graph(gm: fx.GraphModule) -> _SemanticGraph:
    nodes = tuple(gm.graph.nodes)
    n_nodes = len(nodes)
    node_to_id: Dict[fx.Node, int] = {n: i for i, n in enumerate(nodes)}
    max_tensors, max_srfs, max_reduce_stages = _get_codegen_limits()

    split_half_map: Dict[fx.Node, Tuple[fx.Node, int, Tuple[Any, ...], str]] = {}
    parent_siblings: Dict[fx.Node, Dict[int, fx.Node]] = {}
    for n in nodes:
        sh = _detect_split_half(n)
        if sh is not None:
            split_half_map[n] = sh
        if (
            n.op == "call_function"
            and n.target is operator.getitem
            and len(n.args) == 2
            and isinstance(n.args[0], fx.Node)
            and isinstance(n.args[1], int)
            and n.args[1] in (0, 1)
        ):
            parent_siblings.setdefault(n.args[0], {})[n.args[1]] = n

    fx_specs: Dict[fx.Node, _NodeSpec] = {}
    specs: Dict[int, _NodeSpec] = {}
    covered_parent_owners_mut: Dict[int, List[int]] = {}
    for i, n in enumerate(nodes):
        sp = _classify_node(n, split_half_map, parent_siblings)
        if sp is not None:
            out_v = _node_val(n)
            if isinstance(out_v, torch.Tensor):
                _propagate_row_scalar_anchor(sp, tuple(out_v.shape), fx_specs)
            fx_specs[n] = sp
            specs[i] = sp
            for cov in sp.covered_fx_nodes:
                covered_parent_owners_mut.setdefault(node_to_id[cov], []).append(i)

    # Decline any multi-output parent whose `getitem` users were only partially classified.
    for cov_id, owners in list(covered_parent_owners_mut.items()):
        cov_n = nodes[cov_id]
        expected_users = [node_to_id[u] for u in cov_n.users if u in node_to_id]
        if set(owners) != set(expected_users):
            del covered_parent_owners_mut[cov_id]
            for oid in owners:
                specs.pop(oid, None)
                fx_specs.pop(nodes[oid], None)

    # Build normalized logical data edges `E_data` and assign monotonic effect segment barriers.
    data_preds_sets: List[Set[int]] = [set() for _ in range(n_nodes)]
    data_users_sets: List[Set[int]] = [set() for _ in range(n_nodes)]
    effectful_ids: Set[int] = set()
    seg_ids: List[int] = [0] * n_nodes
    cur_seg = 0

    for i, n in enumerate(nodes):
        if n.op in ("placeholder", "get_attr"):
            seg_ids[i] = -1
            continue
        if n.op == "output":
            seg_ids[i] = 1 << 30
            for arg in _extract_nodes(n.args) + _extract_nodes(n.kwargs):
                pid = node_to_id.get(arg, -1)
                if pid >= 0:
                    data_preds_sets[i].add(pid)
                    data_users_sets[pid].add(i)
            continue
        if i in covered_parent_owners_mut:
            seg_ids[i] = cur_seg
            continue
        sp = specs.get(i)
        if sp is not None:
            seg_ids[i] = cur_seg
            for op in sp.operands:
                if op[0] in ("tensor", "split", "srf"):
                    pid = node_to_id[op[1]]
                    data_preds_sets[i].add(pid)
                    data_users_sets[pid].add(i)
        else:
            for arg in _extract_nodes(n.args) + _extract_nodes(n.kwargs):
                pid = node_to_id.get(arg, -1)
                if pid >= 0:
                    data_preds_sets[i].add(pid)
                    data_users_sets[pid].add(i)
            if _is_effectful_node(n):
                effectful_ids.add(i)
                cur_seg += 1
                seg_ids[i] = cur_seg
                cur_seg += 1
            else:
                seg_ids[i] = cur_seg

    # Ensure covered wrapper parents inherit their owners' exact segment (and never cross a barrier).
    for cov_id, owners in list(covered_parent_owners_mut.items()):
        if any(seg_ids[cov_id] != seg_ids[oid] for oid in owners):
            # A barrier intervened between wrapper and getitem; decline macro normalization safely.
            del covered_parent_owners_mut[cov_id]
            for oid in owners:
                specs.pop(oid, None)
                for old_pid in data_preds_sets[oid]:
                    data_users_sets[old_pid].discard(oid)
                data_preds_sets[oid].clear()
                data_preds_sets[oid].add(cov_id)
                data_users_sets[cov_id].add(oid)
            cov_n = nodes[cov_id]
            for arg in _extract_nodes(cov_n.args) + _extract_nodes(cov_n.kwargs):
                pid = node_to_id.get(arg, -1)
                if pid >= 0:
                    data_preds_sets[cov_id].add(pid)
                    data_users_sets[pid].add(cov_id)

    return _SemanticGraph(
        gm=gm,
        nodes=nodes,
        node_to_id=node_to_id,
        specs=specs,
        covered_parent_owners={k: tuple(v) for k, v in covered_parent_owners_mut.items()},
        data_preds=tuple(tuple(sorted(s)) for s in data_preds_sets),
        data_users=tuple(tuple(sorted(s)) for s in data_users_sets),
        effectful_ids=effectful_ids,
        seg_ids=tuple(seg_ids),
        max_tensors=max_tensors,
        max_srfs=max_srfs,
        max_reduce_stages=max_reduce_stages,
    )


# ---------------------------------------------------------------------------
# Stage 2: Exact Cluster Oracle + Incremental Small-to-Large Fusion Planner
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
    """Authoritative full-recomputation oracle for a single-segment pure cluster over `E_data`."""
    if not members:
        return None
    ordered = tuple(sorted(members))
    seg = sg.seg_ids[ordered[0]]
    if seg < 0 or any(sg.seg_ids[m] != seg or m in sg.effectful_ids for m in ordered):
        return None
    depth_res = _compute_exact_reduce_depths(sg, ordered, members)
    if depth_res is None:
        return None
    node_stage, max_stage = depth_res

    ext_in_set: Set[Tuple[int, str]] = set()
    ext_in_list: List[Tuple[int, str]] = []
    ext_srf_set: Set[int] = set()
    ext_srf_list: List[int] = []
    ext_outs: List[int] = []
    has_2d_anchor_in = False
    max_in_topo = -1
    min_out_topo = 1 << 30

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
            elif kind == "split":
                pid = sg.node_to_id[op[1]]
                if pid in members:
                    return None
                key = (pid, "split")
                if key not in ext_in_set:
                    ext_in_set.add(key)
                    ext_in_list.append(key)
                    has_2d_anchor_in = True
            elif kind == "srf":
                sid = sg.node_to_id[op[1]]
                if sid not in ext_srf_set:
                    ext_srf_set.add(sid)
                    ext_srf_list.append(sid)

        for pid in sg.data_preds[vid]:
            if pid not in members and pid > max_in_topo:
                max_in_topo = pid
        has_ext_u = False
        for uid in sg.data_users[vid]:
            if uid not in members:
                has_ext_u = True
                if uid < min_out_topo:
                    min_out_topo = uid
        if has_ext_u:
            ext_outs.append(vid)

    if not ext_outs or not has_2d_anchor_in:
        return None
    if max_in_topo >= min_out_topo:
        return None
    if len(ext_in_list) + len(ext_outs) > sg.max_tensors or len(ext_srf_list) > sg.max_srfs:
        return None
    if max_stage == 0 and any(sg.specs[o].is_row_scalar_out for o in ext_outs):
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
    """Incremental cache over a single-segment partition entry (verifiable against `_verify_cluster_exact`)."""

    cid: int
    seg_id: int
    members: List[int]
    member_set: Set[int]
    anchor_shape: Tuple[Any, ...]
    node_stage: Dict[int, int]
    max_stage: int = 0
    ext_in_counts: Dict[Tuple[int, str], int] = field(default_factory=dict)
    # Bounded by `max_tensors + max_srfs` (<= 36); also gives exact O(1) `max_in_topo`.
    ext_in_reader_counts: Dict[int, int] = field(default_factory=dict)
    ext_srf_counts: Dict[int, int] = field(default_factory=dict)
    ext_out_user_counts: Dict[int, int] = field(default_factory=dict)  # vid -> # external E_data users
    # Lazy min-heap over external `E_data` users (small-to-large `heappush`, ZERO full `heapify`).
    ext_succ_heap: List[Tuple[int, int]] = field(default_factory=list)  # (uid, vid)
    full_in_count: int = 0
    row_scalar_ext_out_count: int = 0
    max_in_topo: int = -1
    min_out_topo: int = 1 << 30
    valid: bool = False

    def peek_min_out_topo(
        self,
        excl_a: Optional[Set[int]] = None,
        excl_b: Optional[Set[int]] = None,
    ) -> Tuple[int, List[Tuple[int, int]]]:
        temp: List[Tuple[int, int]] = []
        while self.ext_succ_heap:
            uid, vid = self.ext_succ_heap[0]
            if uid in self.member_set:
                heapq.heappop(self.ext_succ_heap)
                continue
            if (excl_a is not None and uid in excl_a) or (excl_b is not None and uid in excl_b):
                temp.append(heapq.heappop(self.ext_succ_heap))
                continue
            return uid, temp
        return (1 << 30), temp


def _make_singleton_cluster(sg: _SemanticGraph, cid: int, vid: int) -> _IncrementalCluster:
    sp = sg.specs[vid]
    cl = _IncrementalCluster(
        cid=cid,
        seg_id=sg.seg_ids[vid],
        members=[vid],
        member_set={vid},
        anchor_shape=sp.anchor_shape,
        node_stage={vid: sp.reduce_stages},
        max_stage=sp.reduce_stages,
    )
    ok = sp.reduce_stages <= sg.max_reduce_stages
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
            else:
                cl.ext_in_counts[key] += 1
        elif kind == "split":
            pid = sg.node_to_id[op[1]]
            key = (pid, "split")
            if key not in cl.ext_in_counts:
                cl.ext_in_counts[key] = 1
                cl.full_in_count += 1
            else:
                cl.ext_in_counts[key] += 1
        elif kind == "srf":
            sid = sg.node_to_id[op[1]]
            cl.ext_srf_counts[sid] = cl.ext_srf_counts.get(sid, 0) + 1

    for pid in sg.data_preds[vid]:
        cl.ext_in_reader_counts[pid] = 1
    max_in = max(cl.ext_in_reader_counts, default=-1)

    dusers = sg.data_users[vid]
    min_out = dusers[0] if dusers else (1 << 30)
    if dusers:
        cl.ext_out_user_counts[vid] = len(dusers)
        if sp.is_row_scalar_out:
            cl.row_scalar_ext_out_count = 1
        for uid in dusers:
            heapq.heappush(cl.ext_succ_heap, (uid, vid))

    if (
        ok
        and cl.ext_out_user_counts
        and cl.full_in_count > 0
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
    internal_data_deps: Set[int] = set()
    added_ext_in = 0
    added_full_in = 0
    added_srfs = 0
    seen_new_keys: Set[Tuple[int, str]] = set()
    seen_new_srfs: Set[int] = set()

    for op in sp.operands:
        kind = op[0]
        if kind == "tensor":
            pid = sg.node_to_id[op[1]]
            if pid in cl.member_set:
                dsp = sg.specs[pid]
                if dsp.is_row_scalar_out and not sp.is_row_scalar_out and not dsp.keepdim:
                    return False
                in_stage = max(in_stage, cl.node_stage[pid])
                internal_data_deps.add(pid)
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
        elif kind == "srf":
            sid = sg.node_to_id[op[1]]
            new_srfs.append(sid)
            if sid not in cl.ext_srf_counts and sid not in seen_new_srfs:
                seen_new_srfs.add(sid)
                added_srfs += 1

    my_stage = in_stage + sp.reduce_stages
    if my_stage > sg.max_reduce_stages:
        return False
    new_max_stage = max(cl.max_stage, my_stage)

    removed_out = 0
    removed_row_scalar_out = 0
    for pid in internal_data_deps:
        if cl.ext_out_user_counts.get(pid, 0) == 1:
            removed_out += 1
            if sg.specs[pid].is_row_scalar_out:
                removed_row_scalar_out += 1

    dusers = sg.data_users[vid]
    v_is_ext_out = len(dusers) > 0
    new_n_out = len(cl.ext_out_user_counts) - removed_out + (1 if v_is_ext_out else 0)
    new_n_in = len(cl.ext_in_counts) + added_ext_in
    new_n_srfs = len(cl.ext_srf_counts) + added_srfs
    new_full_in = cl.full_in_count + added_full_in
    new_row_scalar_out = (
        cl.row_scalar_ext_out_count
        - removed_row_scalar_out
        + (1 if (v_is_ext_out and sp.is_row_scalar_out) else 0)
    )

    if new_n_out == 0 or new_full_in == 0:
        return False
    if new_n_in + new_n_out > sg.max_tensors or new_n_srfs > sg.max_srfs:
        return False
    if new_max_stage == 0 and new_row_scalar_out > 0:
        return False

    # Convexity over `E_data` (exact O(1) `max_in` from <=36 external inputs + lazy user min-heap).
    new_max_in = max(cl.ext_in_reader_counts, default=-1)
    for pid in sg.data_preds[vid]:
        if pid not in cl.member_set and pid > new_max_in:
            new_max_in = pid

    new_min_out, temp_succ = cl.peek_min_out_topo({vid})
    if dusers and dusers[0] < new_min_out:
        new_min_out = dusers[0]

    if new_max_in >= new_min_out:
        for item in temp_succ:
            heapq.heappush(cl.ext_succ_heap, item)
        return False

    # Commit in-place in O(deg(vid) log V).
    cl.members.append(vid)
    cl.member_set.add(vid)
    cl.node_stage[vid] = my_stage
    cl.max_stage = new_max_stage
    for key in new_ext_keys:
        cl.ext_in_counts[key] = cl.ext_in_counts.get(key, 0) + 1
    for pid in sg.data_preds[vid]:
        if pid not in cl.member_set:
            cl.ext_in_reader_counts[pid] = cl.ext_in_reader_counts.get(pid, 0) + 1
    for sid in new_srfs:
        cl.ext_srf_counts[sid] = cl.ext_srf_counts.get(sid, 0) + 1
    for uid in dusers:
        heapq.heappush(cl.ext_succ_heap, (uid, vid))
    for pid in internal_data_deps:
        if pid in cl.ext_out_user_counts:
            cnt = cl.ext_out_user_counts[pid] - 1
            if cnt <= 0:
                del cl.ext_out_user_counts[pid]
            else:
                cl.ext_out_user_counts[pid] = cnt
    if v_is_ext_out:
        cl.ext_out_user_counts[vid] = len(dusers)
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
    """Merge >=2 producer clusters + `vid` with exact depth recurrence & small-to-large heap merge."""
    sp = sg.specs[vid]
    anchor_shape = sp.anchor_shape
    host = max(cl_group, key=lambda c: len(c.members))
    others = [c for c in cl_group if c is not host]

    extra_internal: Set[int] = {vid}
    for c in others:
        extra_internal.update(c.member_set)

    def in_union(nid: int) -> bool:
        return nid in host.member_set or nid in extra_internal

    # 1. Check `vid` operands & local reduction depth.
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

    # 2. Union O(1)-size boundary inputs & detect cross-cluster internal edges.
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

    exact_node_stage: Optional[Dict[int, int]] = None
    if has_cross_cluster_edge and (sum(c.max_stage for c in cl_group) + sp.reduce_stages > sg.max_reduce_stages):
        union_set = host.member_set | extra_internal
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

    # 3. Union O(1)-size boundary value outputs (`E_data`) in O(|cl_group|) — ZERO scans of `sg.data_users[m]`!
    v_data_preds = set(sg.data_preds[vid])
    merged_out: Dict[int, int] = {}
    for c in cl_group:
        for m, cnt in c.ext_out_user_counts.items():
            ext_u = cnt - (1 if m in v_data_preds else 0)
            for oc in cl_group:
                if oc is not c:
                    ext_u -= oc.ext_in_reader_counts.get(m, 0)
            if ext_u > 0:
                merged_out[m] = ext_u
    dusers = sg.data_users[vid]
    if dusers:
        merged_out[vid] = len(dusers)

    merged_readers: Dict[int, int] = {}
    for c in cl_group:
        for pid, rcnt in c.ext_in_reader_counts.items():
            if not in_union(pid):
                merged_readers[pid] = merged_readers.get(pid, 0) + rcnt
    for pid in v_data_preds:
        if not in_union(pid):
            merged_readers[pid] = merged_readers.get(pid, 0) + 1

    if not merged_out or len(merged_in) + len(merged_out) > sg.max_tensors:
        return None
    row_scalar_out = sum(1 for m in merged_out if sg.specs[m].is_row_scalar_out)
    if new_max_stage == 0 and row_scalar_out > 0:
        return None

    # 4. Exact convexity over `E_data` (O(1) `max_in` from <=36 merged inputs + zero-copy heap peeks).
    max_in = max(merged_readers, default=-1)

    restored_succs: List[Tuple[_IncrementalCluster, List[Tuple[int, int]]]] = []
    min_out = dusers[0] if dusers else (1 << 30)
    h_out, h_ts = host.peek_min_out_topo(extra_internal)
    restored_succs.append((host, h_ts))
    if h_out < min_out:
        min_out = h_out
    for c in others:
        c_out, c_ts = c.peek_min_out_topo(host.member_set, extra_internal)
        restored_succs.append((c, c_ts))
        if c_out < min_out:
            min_out = c_out

    if max_in >= min_out:
        for c, items in restored_succs:
            for item in items:
                heapq.heappush(c.ext_succ_heap, item)
        return None

    # 5. Commit via small-to-large absorption: push ONLY smaller clusters' live heap items into `host`!
    for c in others:
        host.members.extend(c.members)
        host.member_set.update(c.member_set)
        host.node_stage.update(c.node_stage)
    host.members.append(vid)
    host.member_set.add(vid)
    if exact_node_stage is not None:
        host.node_stage = exact_node_stage
    else:
        host.node_stage[vid] = my_stage

    for c in others:
        for item in c.ext_succ_heap:
            if item[0] not in host.member_set:
                heapq.heappush(host.ext_succ_heap, item)
    for uid in dusers:
        if uid not in host.member_set:
            heapq.heappush(host.ext_succ_heap, (uid, vid))

    host.max_stage = new_max_stage
    host.ext_in_counts = merged_in
    host.ext_in_reader_counts = merged_readers
    host.ext_srf_counts = merged_srfs
    host.ext_out_user_counts = merged_out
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
    """Return `(is_profitable, real_ops, estimated_eliminated_logical_bytes)`."""
    real_ops = 0
    has_split = False
    self_prof = False
    eliminated_intermediates = 0
    est_logical_bytes = 0

    for vid in members:
        sp = sg.specs[vid]
        real_ops += sp.op_weight
        if sp.op_kind != "gaudi_swiglu" and any(op[0] == "split" for op in sp.operands):
            has_split = True
        if sp.self_profitable:
            self_prof = True
        if vid not in ext_out_set and sp.op_kind != "identity" and sp.op_weight > 0:
            eliminated_intermediates += 1
            b = _concrete_tensor_bytes(_node_val(sg.nodes[vid]))
            if b is not None:
                # Logical estimate: 1 intermediate tensor avoided = 1 write + 1 read.
                est_logical_bytes += 2 * b

    eliminated_launches = max(0, real_ops - 1)
    is_profitable = (
        eliminated_launches >= 1
        or eliminated_intermediates >= 1
        or (has_split and real_ops >= 1)
        or self_prof
    )
    return is_profitable, real_ops, est_logical_bytes


def _plan_partitions(sg: _SemanticGraph) -> Tuple[Dict[int, int], Dict[int, _IncrementalCluster]]:
    """Produce single-source-of-truth `partition[node_id] = cluster_id` over read-only `sg`."""
    partition: Dict[int, int] = {}
    active_clusters: Dict[int, _IncrementalCluster] = {}
    next_cid = 0

    for vid in range(len(sg.nodes)):
        sp = sg.specs.get(vid)
        if sp is None:
            continue

        v_seg = sg.seg_ids[vid]
        cand_cids: List[int] = []
        seen_cids: Set[int] = set()
        for op in sp.operands:
            if op[0] == "tensor":
                pid = sg.node_to_id[op[1]]
                cid = partition.get(pid, -1)
                if cid >= 0 and cid not in seen_cids:
                    cl = active_clusters[cid]
                    if cl.seg_id == v_seg and _shape_eq(cl.anchor_shape, sp.anchor_shape):
                        seen_cids.add(cid)
                        cand_cids.append(cid)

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
    phys_inputs: List[Tuple[int, str, str]] = []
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
    fp8_scale_cache: Dict[Tuple[int, float], Tuple[int, int]] = {}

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
        if ok == "identity":
            node_val_id[vid] = resolve_op(sp.operands[0])
        elif ok == "square":
            a = resolve_op(sp.operands[0])
            node_val_id[vid] = emit("mul", a, a)
        elif ok == "logical_not":
            node_val_id[vid] = emit("cmp_eq", resolve_op(sp.operands[0]), emit_const(0.0))
        elif ok == "logical_and":
            z = emit_const(0.0)
            node_val_id[vid] = emit(
                "mul",
                emit("cmp_ne", resolve_op(sp.operands[0]), z),
                emit("cmp_ne", resolve_op(sp.operands[1]), z),
            )
        elif ok == "logical_or":
            z = emit_const(0.0)
            node_val_id[vid] = emit(
                "cmp_ne",
                emit(
                    "add",
                    emit("cmp_ne", resolve_op(sp.operands[0]), z),
                    emit("cmp_ne", resolve_op(sp.operands[1]), z),
                ),
                z,
            )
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
                w = resolve_op(sp.operands[1])
                wo = float(sp.extra.get("weight_offset", 0.0))
                if wo != 0.0:
                    w = emit("add", w, emit_const(wo))
                y = emit("mul", y, w)
            node_val_id[vid] = y
        elif ok == "fused_add_rms_norm":
            h = emit("add", resolve_op(sp.operands[0]), resolve_op(sp.operands[1]))
            mean_sq = emit("mul", emit("reduce_sum_sq", h), emit("inv_cols"))
            rstd = emit("rsqrt", emit("add", mean_sq, emit_const(sp.extra["eps"])))
            w = resolve_op(sp.operands[2])
            wo = float(sp.extra.get("weight_offset", 0.0))
            if wo != 0.0:
                w = emit("add", w, emit_const(wo))
            node_val_id[vid] = emit("mul", emit("mul", h, rstd), w)
        elif ok == "gaudi_swiglu":
            gate = resolve_op(sp.operands[0])
            up = resolve_op(sp.operands[1])
            cl = float(sp.extra.get("clamp_limit", 0.0))
            if cl > 0.0:
                gate = emit("min", gate, emit_const(cl))
                up = emit("clamp", up, emit_const(-cl), emit_const(cl))
            node_val_id[vid] = emit("mul", emit("silu", gate), up)
        elif ok == "gaudi_gated_mul_add":
            x = resolve_op(sp.operands[0])
            g = resolve_op(sp.operands[1])
            if sp.extra.get("sigmoid_gate", True):
                g = emit("sigmoid", g)
            y = emit("mul", x, g)
            if sp.extra.get("has_res", False):
                y = emit("add", y, resolve_op(sp.operands[2]))
            node_val_id[vid] = y
        elif ok in ("fp8_row_scale", "fp8_row_quant_data"):
            x = resolve_op(sp.operands[0])
            fp8_max = float(sp.extra["fp8_max"])
            ckey = (x, fp8_max)
            if ckey not in fp8_scale_cache:
                amax = emit("reduce_absmax", x)
                zero = emit_const(0.0)
                pos = emit("cmp_gt", amax, zero)
                sc_nz = emit("max", emit("mul", amax, emit_const(1.0 / fp8_max)), emit_const(1.0e-30))
                scale_v = emit("where", pos, sc_nz, zero)
                inv_scale_v = emit("where", pos, emit("rcp", sc_nz), zero)
                fp8_scale_cache[ckey] = (scale_v, inv_scale_v)
            scale_v, inv_scale_v = fp8_scale_cache[ckey]
            if ok == "fp8_row_scale":
                node_val_id[vid] = scale_v
            else:
                q_v = emit("clamp", emit("mul", x, inv_scale_v), emit_const(-fp8_max), emit_const(fp8_max))
                node_val_id[vid] = q_v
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

    # Physical outputs are uniquely determined by normalized logical data liveness.
    out_ids: List[int] = [
        vid
        for vid in ordered_members
        if any(uid not in member_set for uid in sg.data_users[vid])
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
# Stage 3: One-Shot Kahn Topological Emitter Over Contracted Unified DAG
# ---------------------------------------------------------------------------

@dataclass
class _LoweredCluster:
    cid: int
    seg_id: int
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
) -> Tuple[fx.GraphModule, Dict[int, fx.Node]]:
    """Emit a fresh `fx.GraphModule` in ascending `seg_id` order with per-segment Kahn sort.

    Only nodes reachable backwards from `output` or `effectful_ids` are emitted — dead
    `split`/`getitem` views vanish automatically while escaping views remain live.
    Returns `(new_gm, orig_to_new)` where `orig_to_new` maps each emitted original node id
    to its emitted FX node (`call_module` for fused members) for independent verification.
    """
    if not lowered:
        return sg.gm, {i: n for i, n in enumerate(sg.nodes)}

    node_to_unit: Dict[int, Tuple[str, int]] = {}
    for cid, lc in lowered.items():
        for vid in lc.member_set:
            node_to_unit[vid] = ("cluster", cid)
        for cov_id in lc.covered_ids:
            node_to_unit[cov_id] = ("cluster", cid)

    for vid, n in enumerate(sg.nodes):
        if n.op in ("placeholder", "get_attr", "output"):
            continue
        if vid not in node_to_unit:
            node_to_unit[vid] = ("node", vid)

    # Backwards reachability from `output` and `effectful_ids` over `E_data`.
    live_units: Set[Tuple[str, int]] = set()
    worklist: List[Tuple[str, int]] = []

    def mark_live(u: Optional[Tuple[str, int]]) -> None:
        if u is not None and u not in live_units:
            live_units.add(u)
            worklist.append(u)

    for vid, n in enumerate(sg.nodes):
        if n.op == "output":
            for arg in _extract_nodes(n.args) + _extract_nodes(n.kwargs):
                pid = sg.node_to_id.get(arg, -1)
                if pid >= 0:
                    mark_live(node_to_unit.get(pid))
        elif vid in sg.effectful_ids:
            mark_live(node_to_unit.get(vid))

    while worklist:
        u = worklist.pop()
        if u[0] == "cluster":
            lc = lowered[u[1]]
            for vid in lc.member_set:
                for pid in sg.data_preds[vid]:
                    if pid not in lc.member_set:
                        mark_live(node_to_unit.get(pid))
        else:
            vid = u[1]
            orig_n = sg.nodes[vid]
            for arg in _extract_nodes(orig_n.args) + _extract_nodes(orig_n.kwargs):
                pid = sg.node_to_id.get(arg, -1)
                if pid >= 0:
                    mark_live(node_to_unit.get(pid))

    # Group live units by monotonic `seg_id` and run Kahn sort independently inside each segment.
    units_by_seg: Dict[int, List[Tuple[str, int]]] = {}
    for u in live_units:
        seg = lowered[u[1]].seg_id if u[0] == "cluster" else sg.seg_ids[u[1]]
        units_by_seg.setdefault(seg, []).append(u)

    topo_units: List[Tuple[str, int]] = []
    for seg in sorted(units_by_seg.keys()):
        seg_units = units_by_seg[seg]
        if len(seg_units) == 1:
            topo_units.append(seg_units[0])
            continue
        seg_set = set(seg_units)
        unit_orig_topo = {
            u: (lowered[u[1]].first_topo if u[0] == "cluster" else u[1]) for u in seg_units
        }
        unit_preds: Dict[Tuple[str, int], Set[Tuple[str, int]]] = {u: set() for u in seg_units}
        unit_users: Dict[Tuple[str, int], Set[Tuple[str, int]]] = {u: set() for u in seg_units}

        def add_intra_edge(src_u: Optional[Tuple[str, int]], dst_u: Tuple[str, int]) -> None:
            if src_u is not None and src_u != dst_u and src_u in seg_set:
                if src_u not in unit_preds[dst_u]:
                    unit_preds[dst_u].add(src_u)
                    unit_users[src_u].add(dst_u)

        for u in seg_units:
            if u[0] == "cluster":
                lc = lowered[u[1]]
                for vid in lc.member_set:
                    for pid in sg.data_preds[vid]:
                        if pid not in lc.member_set:
                            add_intra_edge(node_to_unit.get(pid), u)
            else:
                orig_n = sg.nodes[u[1]]
                for arg in _extract_nodes(orig_n.args) + _extract_nodes(orig_n.kwargs):
                    pid = sg.node_to_id.get(arg, -1)
                    if pid >= 0:
                        add_intra_edge(node_to_unit.get(pid), u)

        indeg = {u: len(ps) for u, ps in unit_preds.items()}
        ready: List[Tuple[int, str, int]] = [
            (unit_orig_topo[u], u[0], u[1]) for u, d in indeg.items() if d == 0
        ]
        heapq.heapify(ready)
        emitted_seg = 0
        while ready:
            _t, kind, uid = heapq.heappop(ready)
            u = (kind, uid)
            topo_units.append(u)
            emitted_seg += 1
            for nxt in unit_users[u]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    heapq.heappush(ready, (unit_orig_topo[nxt], nxt[0], nxt[1]))
        if emitted_seg != len(seg_units):
            raise RuntimeError(f"Contracted fusion DAG in segment {seg} contains a cycle; aborting lowering")

    # Emit brand-new fx.Graph cleanly from scratch.
    new_graph = fx.Graph()
    val_map: Dict[fx.Node, fx.Node] = {}
    orig_to_new: Dict[int, fx.Node] = {}
    new_submodules: Dict[str, torch.nn.Module] = {}

    for vid, n in enumerate(sg.nodes):
        if n.op in ("placeholder", "get_attr"):
            nn = new_graph.node_copy(n, lambda x: val_map[x])
            nn.meta = dict(n.meta)
            val_map[n] = nn
            orig_to_new[vid] = nn

    kernel_idx = 0
    for kind, uid in topo_units:
        if kind == "node":
            orig_n = sg.nodes[uid]
            nn = new_graph.node_copy(orig_n, lambda x: val_map[x])
            nn.meta = dict(orig_n.meta)
            val_map[orig_n] = nn
            orig_to_new[uid] = nn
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
            for vid in lc.member_set:
                orig_to_new[vid] = val_map.get(sg.nodes[vid], fused_node)

    for vid, n in enumerate(sg.nodes):
        if n.op == "output":
            nn = new_graph.node_copy(n, lambda x: val_map[x])
            nn.meta = dict(n.meta)
            orig_to_new[vid] = nn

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

    new_gm = fx.GraphModule(root_dict, new_graph)
    _verify_emitted_graph(sg, new_gm, orig_to_new)
    return new_gm, orig_to_new


def _verify_node_args_match(
    orig_obj: Any,
    new_obj: Any,
    node_to_id: Dict[fx.Node, int],
    orig_to_new: Dict[int, fx.Node],
    actual_pos: Dict[fx.Node, int],
    consumer_pos: int,
    label: str,
) -> None:
    """Recursively verify literal arguments match and mapped FX node arguments precede `consumer_pos`."""
    if isinstance(orig_obj, fx.Node):
        if not isinstance(new_obj, fx.Node):
            raise AssertionError(f"Post-emit verifier: {label} replaced FX arg {orig_obj.name} with non-node")
        if new_obj not in actual_pos or actual_pos[new_obj] >= consumer_pos:
            raise AssertionError(f"Post-emit verifier: {label} arg {new_obj.name} does not precede consumer")
        pid = node_to_id.get(orig_obj, -1)
        if pid >= 0:
            if pid not in orig_to_new:
                raise AssertionError(f"Post-emit verifier: {label} arg {orig_obj.name} missing from provenance map")
            expected_node = orig_to_new[pid]
            if new_obj is not expected_node:
                raise AssertionError(
                    f"Post-emit verifier: {label} arg {orig_obj.name} provenance mismatch "
                    f"(expected {expected_node.name}, got {new_obj.name})"
                )
    elif isinstance(orig_obj, (list, tuple)):
        if type(orig_obj) is not type(new_obj) or len(orig_obj) != len(new_obj):
            raise AssertionError(f"Post-emit verifier: {label} sequence arg structure changed")
        for a, b in zip(orig_obj, new_obj):
            _verify_node_args_match(a, b, node_to_id, orig_to_new, actual_pos, consumer_pos, label)
    elif isinstance(orig_obj, dict):
        if not isinstance(new_obj, dict) or set(orig_obj.keys()) != set(new_obj.keys()):
            raise AssertionError(f"Post-emit verifier: {label} dict arg keys changed")
        for k in orig_obj:
            _verify_node_args_match(orig_obj[k], new_obj[k], node_to_id, orig_to_new, actual_pos, consumer_pos, label)
    elif isinstance(orig_obj, float) and isinstance(new_obj, float) and math.isnan(orig_obj) and math.isnan(new_obj):
        return
    elif isinstance(orig_obj, torch.Tensor):
        if orig_obj is not new_obj:
            raise AssertionError(f"Post-emit verifier: {label} embedded tensor arg changed")
    else:
        if (isinstance(orig_obj, bool) != isinstance(new_obj, bool)) or orig_obj != new_obj:
            raise AssertionError(f"Post-emit verifier: {label} literal arg changed ({orig_obj!r} -> {new_obj!r})")


def _verify_emitted_graph(
    sg: _SemanticGraph,
    new_gm: fx.GraphModule,
    orig_to_new: Dict[int, fx.Node],
) -> None:
    """Independent post-emit verifier recomputing actual execution positions directly from `new_gm`.

    Never trusts emitter-reported positions or unit labels; checks:
      1. Every FX argument in `new_gm` is defined strictly before use.
      2. Every emitted VLIW kernel satisfies GaudiRT hardware limits and has zero dead physical outputs.
      3. Every observable effectful op in `sg.effectful_ids` exists in `new_gm` with identical op, target,
         and argument provenance/literals.
      4. Every unfused emitted node (including escaping views and `output`) preserves exact op, target,
         and argument provenance/literals.
      5. Every original `E_data` edge between distinct emitted nodes satisfies `actual_pos[u] < actual_pos[v]`.
      6. Effect segment barriers are strictly respected: no emitted node shares a kernel across segments,
         and `max_pos[s1] < min_pos[s2]` for all populated segments `s1 < s2`.
    """
    max_tensors, max_srfs, _max_stages = _get_codegen_limits()
    actual_nodes = list(new_gm.graph.nodes)
    actual_pos: Dict[fx.Node, int] = {}
    for pos, n in enumerate(actual_nodes):
        for arg in _extract_nodes(n.args) + _extract_nodes(n.kwargs):
            if arg not in actual_pos:
                raise AssertionError(f"Post-emit verifier: node {n.name} reads undefined {arg.name}")
        actual_pos[n] = pos
        if n.op == "call_module" and str(n.target).startswith("_gaudi_codegen_"):
            runner = new_gm.get_submodule(str(n.target))
            k = runner._kernel
            if k is not None:
                if k.num_inputs + k.num_outputs > max_tensors or k.num_srfs > max_srfs:
                    raise AssertionError(f"Post-emit verifier: kernel {n.name} exceeds GaudiRT limits")
                if k.num_outputs == 1:
                    if not n.users:
                        raise AssertionError(f"Post-emit verifier: dead single-output kernel {n.name}")
                else:
                    used_slots = {
                        u.args[1]
                        for u in n.users
                        if u.target is operator.getitem and len(u.args) >= 2 and u.users
                    }
                    if len(used_slots) != k.num_outputs:
                        raise AssertionError(
                            f"Post-emit verifier: kernel {n.name} has {k.num_outputs} outputs, only {len(used_slots)} live"
                        )

    # Check every effectful node and every original output node is present and unaltered.
    for eid in sg.effectful_ids:
        if eid not in orig_to_new or orig_to_new[eid] not in actual_pos:
            raise AssertionError(
                f"Post-emit verifier: effectful node {sg.nodes[eid].name} ({sg.nodes[eid].target}) was dropped"
            )
    for vid, orig_n in enumerate(sg.nodes):
        if orig_n.op == "output":
            if vid not in orig_to_new or orig_to_new[vid] not in actual_pos:
                raise AssertionError("Post-emit verifier: output node missing from emitted graph")

    def _unit_node(nd: fx.Node) -> fx.Node:
        if (
            nd.target is operator.getitem
            and nd.args
            and isinstance(nd.args[0], fx.Node)
            and nd.args[0].op == "call_module"
            and str(nd.args[0].target).startswith("_gaudi_codegen_")
        ):
            return nd.args[0]
        return nd

    # Reject stray unmapped nodes (e.g. duplicated effectful ops injected by emitter);
    # the only legitimate emitter-synthesized nodes are pure `float(sym)` SRF casts feeding a fused kernel.
    mapped_nodes = set(orig_to_new.values())
    mapped_units = {_unit_node(nd) for nd in mapped_nodes}
    for n in actual_nodes:
        if n in mapped_nodes or n in mapped_units:
            continue
        is_srf_cast = (
            n.op == "call_function"
            and n.target is float
            and len(n.args) == 1
            and not n.kwargs
            and isinstance(n.args[0], fx.Node)
            and n.args[0] in mapped_nodes
            and bool(n.users)
            and all(u in mapped_units and str(u.target).startswith("_gaudi_codegen_") for u in n.users)
        )
        if not is_srf_cast:
            raise AssertionError(f"Post-emit verifier: unexpected unmapped node {n.name} in emitted graph")

    # Verify unfused nodes (effectful, views, output, opaque) preserve op/target/args & literals.
    seg_span: Dict[int, Tuple[int, int]] = {}
    node_seg_owner: Dict[fx.Node, int] = {}
    for vid, new_n in orig_to_new.items():
        if new_n not in actual_pos:
            raise AssertionError(f"Post-emit verifier: mapped node for {sg.nodes[vid].name} not in emitted graph")
        vpos = actual_pos[new_n]
        orig_n = sg.nodes[vid]
        seg = sg.seg_ids[vid]
        unit_n = _unit_node(new_n)
        is_fused_kernel = unit_n.op == "call_module" and str(unit_n.target).startswith("_gaudi_codegen_") and vid in sg.specs
        if seg >= 0 and orig_n.op != "output":
            if unit_n in node_seg_owner and node_seg_owner[unit_n] != seg:
                raise AssertionError(
                    f"Post-emit verifier: emitted node {unit_n.name} fuses across segment barrier "
                    f"({node_seg_owner[unit_n]} vs {seg})"
                )
            node_seg_owner[unit_n] = seg
            upos = actual_pos[unit_n]
            n_lo, n_hi = (upos, vpos) if upos <= vpos else (vpos, upos)
            if seg in seg_span:
                lo, hi = seg_span[seg]
                seg_span[seg] = (min(lo, n_lo), max(hi, n_hi))
            else:
                seg_span[seg] = (n_lo, n_hi)
        if not is_fused_kernel:
            if new_n.op != orig_n.op or new_n.target != orig_n.target:
                raise AssertionError(
                    f"Post-emit verifier: unfused node {orig_n.name} changed ({orig_n.op}/{orig_n.target} -> {new_n.op}/{new_n.target})"
                )
            if orig_n.op not in ("placeholder", "get_attr"):
                _verify_node_args_match(orig_n.args, new_n.args, sg.node_to_id, orig_to_new, actual_pos, vpos, orig_n.name)
                _verify_node_args_match(orig_n.kwargs, new_n.kwargs, sg.node_to_id, orig_to_new, actual_pos, vpos, orig_n.name)

    # Verify strict segment monotonicity across every populated segment boundary.
    prev_hi = -1
    for seg in sorted(seg_span.keys()):
        lo, hi = seg_span[seg]
        if lo <= prev_hi:
            raise AssertionError(f"Post-emit verifier: segment {seg} (pos {lo}) crossed prior barrier (pos {prev_hi})")
        prev_hi = hi

    # Verify every original E_data edge between distinct execution units holds in actual_pos.
    for vid, new_v in orig_to_new.items():
        uv = _unit_node(new_v)
        vpos = actual_pos[uv]
        for pid in sg.data_preds[vid]:
            new_p = orig_to_new.get(pid)
            if new_p is not None:
                up = _unit_node(new_p)
                if up is not uv and actual_pos[up] >= vpos:
                    raise AssertionError(
                        f"Post-emit verifier: E_data edge {sg.nodes[pid].name} -> {sg.nodes[vid].name} violated"
                    )


def _partition_and_lower_codegen(gm: fx.GraphModule) -> Tuple[fx.GraphModule, int, int, int]:
    """Run Stage 1 (Unified Semantic IR) -> Stage 2 (Partition) -> Stage 3 (Kahn DAG Emit)."""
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
    est_logical_bytes = 0
    k_seq = 0

    for cl in clusters:
        ext_out_set = set(cl.ext_out_user_counts.keys())
        is_prof, real_ops, est_bytes = _evaluate_cluster_profitability(sg, cl.members, ext_out_set)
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
            seg_id=cl.seg_id,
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
        est_logical_bytes += est_bytes

    if not lowered:
        return (gm, 0, 0, 0)

    # Multi-output parent completeness invariant: if a lowered cluster covers a multi-output
    # parent `cov_id`, EVERY owner `getitem` of `cov_id` must be covered by a lowered cluster;
    # otherwise drop the partial cluster cleanly so the parent stays unfused and intact.
    changed = True
    while changed and lowered:
        changed = False
        all_lowered_members: Set[int] = set()
        for lc in lowered.values():
            all_lowered_members.update(lc.member_set)
        for cid in list(lowered.keys()):
            lc = lowered[cid]
            for cov_id in lc.covered_ids:
                owners = sg.covered_parent_owners.get(cov_id, ())
                if any(oid not in all_lowered_members for oid in owners):
                    lowered.pop(cid, None)
                    changed = True
                    break

    if not lowered:
        return (gm, 0, 0, 0)

    fused_kernels = len(lowered)
    nodes_fused = sum(lc.real_ops for lc in lowered.values())
    new_gm, _orig_to_new = _emit_execution_graph(sg, lowered)
    return (new_gm, fused_kernels, nodes_fused, est_logical_bytes)


# ---------------------------------------------------------------------------
# Formal PyTorch Dynamo Backend Registration (`torch.compile(backend="gaudi")`)
# ---------------------------------------------------------------------------

def _auto_functionalized_targets() -> Tuple[Any, ...]:
    hop = getattr(torch.ops, "higher_order", None)
    if hop is None:
        return ()
    return tuple(
        t for t in (getattr(hop, "auto_functionalized", None), getattr(hop, "auto_functionalized_v2", None))
        if t is not None
    )


def _clone_graph_module_shallow(gm: fx.GraphModule) -> fx.GraphModule:
    """Clone `gm`'s FX graph and per-node metadata while sharing tensor parameters/buffers."""
    new_graph = fx.Graph()
    val_map: Dict[fx.Node, fx.Node] = {}
    for n in gm.graph.nodes:
        nn = new_graph.node_copy(n, lambda x: val_map[x])
        nn.meta = dict(n.meta)
        val_map[n] = nn
    return fx.GraphModule(gm, new_graph)


def _reinplace_auto_functionalized(gm: fx.GraphModule, af_targets: Tuple[Any, ...]) -> None:
    """Reinplace PyTorch `auto_functionalized*` higher-order ops on a candidate `GraphModule`.

    Without reinplacing, `auto_functionalized_v2_dense` clones every mutated base
    tensor at runtime (e.g. cloning a multi-GB KV cache pool inside
    `gaudi.kv_store_rows_`). Must be called ONLY on a cloned candidate graph so
    the caller's original `gm` stays strictly read-only.

    Internal PyTorch API boundary: relies on
    `torch._inductor.fx_passes.reinplace.reinplace_inplaceable_ops(FakeTensorUpdater, Graph)`
    and `torch._inductor.fx_passes.post_grad.decompose_auto_functionalized(Graph)`
    (verified on PyTorch 2.9.1 and 2.11.0a0). If a future PyTorch version changes
    these private symbols, `_gaudi_fw_compiler` catches the exception, leaves the
    original `gm` untouched, logs the clone-risk warning, and falls back.
    """
    if not af_targets or not any(n.target in af_targets for n in gm.graph.nodes):
        return
    from torch._inductor.fx_passes.post_grad import decompose_auto_functionalized
    from torch._inductor.fx_passes.reinplace import reinplace_inplaceable_ops
    from torch._inductor.fx_utils import FakeTensorUpdater

    reinplace_inplaceable_ops(FakeTensorUpdater(gm.graph), gm.graph)
    decompose_auto_functionalized(gm.graph)
    for n in list(gm.graph.nodes):
        if (
            n.target is torch.ops.aten.copy_.default
            and not n.kwargs
            and len(n.args) >= 2
            and n.args[0] is n.args[1]
        ):
            n.replace_all_uses_with(n.args[0])
            gm.graph.erase_node(n)
    gm.graph.eliminate_dead_code()
    gm.recompile()


def _make_derived_meta_tensor(
    ref_val: torch.Tensor, shape: Tuple[Any, ...], dtype: torch.dtype
) -> torch.Tensor:
    fake_mode = getattr(ref_val, "fake_mode", None)
    if fake_mode is not None:
        with fake_mode:
            return torch.empty(shape, dtype=dtype, device=ref_val.device)
    return torch.empty(shape, dtype=dtype, device=ref_val.device)


def _canonicalize_gaudi_functional_ops(gm: fx.GraphModule) -> bool:
    """Canonicalize sibling `getitem` order on pure 2-output `gaudi.fused_add_rms_norm` nodes.

    Moving `getitem(p, 1)` (`residual_out`) immediately before `getitem(p, 0)` (`norm_out`)
    is semantics-preserving and exposes the strictly-forward data edge `res_out -> norm_out`
    so Stage 2 fuses both outputs and downstream ops (e.g. `fp8_row_quant`) into one kernel.
    """
    gaudi_ops = getattr(torch.ops, "gaudi", None)
    farn_op = getattr(gaudi_ops, "fused_add_rms_norm", None) if gaudi_ops is not None else None
    if farn_op is None:
        return False
    modified = False
    for n in list(gm.graph.nodes):
        if n.op != "call_function" or n.target is not farn_op.default:
            continue
        g1_nodes = [
            u
            for u in n.users
            if u.op == "call_function"
            and u.target is operator.getitem
            and len(u.args) == 2
            and u.args[0] is n
            and u.args[1] == 1
        ]
        if len(g1_nodes) == 1:
            g1 = g1_nodes[0]
            if g1.prev is not n:
                n.append(g1)
                modified = True
    return modified


def _is_fusible_fp8_quant_producer(node: fx.Node) -> bool:
    """True when `node` is a pure VLIW-fusible op whose reduce depth allows `+1` FP8 quant stage."""
    if node.op != "call_function" or _is_effectful_node(node):
        return False
    op_name = _get_aten_op_map().get(node.target, "")
    if op_name and op_name not in ("softmax", "f_layer_norm"):
        return True
    if node.target is operator.getitem and len(node.args) == 2 and isinstance(node.args[0], fx.Node):
        gaudi_ops = getattr(torch.ops, "gaudi", None)
        farn_op = getattr(gaudi_ops, "fused_add_rms_norm", None) if gaudi_ops is not None else None
        if farn_op is not None and node.args[0].target is farn_op.default and node.args[1] in (0, 1):
            return True
    return False


def _node_is_mutated_in_graph(gm: fx.GraphModule, target: fx.Node) -> bool:
    """Conservatively check whether `target` (or any view derived from it) is written in `gm`."""
    alias_set: Set[fx.Node] = {target}
    seen_target = False
    for n in gm.graph.nodes:
        if n is target:
            seen_target = True
            continue
        if not seen_target:
            continue
        arg_nodes = _extract_nodes(n.args) + _extract_nodes(n.kwargs)
        if not any(a in alias_set for a in arg_nodes):
            continue
        if n.op in ("call_module", "call_method"):
            return True
        if n.op == "call_function":
            schema = getattr(n.target, "_schema", None)
            if schema is None:
                if _is_effectful_node(n):
                    return True
                # Unknown pure Python op (e.g. operator.getitem): conservatively track alias.
                alias_set.add(n)
                continue
            # Check whether any aliased argument is mutated by this schema.
            pos_args = n.args
            kw_args = n.kwargs
            for idx, sarg in enumerate(schema.arguments):
                val = pos_args[idx] if idx < len(pos_args) else kw_args.get(sarg.name, None)
                if val is None:
                    continue
                if any(a in alias_set for a in _extract_nodes(val)):
                    if sarg.alias_info is not None and sarg.alias_info.is_write:
                        return True
            # If the op returns a view/alias of an input, propagate alias_set.
            if any(ret.alias_info is not None for ret in schema.returns):
                alias_set.add(n)
    return False


def _canonicalize_fp8_linear_quant(gm: fx.GraphModule) -> bool:
    """Hoist & CSE `gaudi.fp8_row_quant` out of `gaudi.fp8_linear` / `fp8_linear_out` (`input_scale=None`).

    Applied strictly when EITHER:
      1. The BF16 activation `x` is a fusible VLIW producer (enabling Stage 2 to fuse
         `RMSNorm + FP8Quant`, `FusedAddRMSNorm + FP8Quant`, `SwiGLU + FP8Quant`, etc.
         into 1 VLM-cached VLIW kernel with zero BF16 HBM roundtrip), OR
      2. At least 2 `fp8_linear*` projections share the exact same `(x, fp8_max)`
         (eliminating redundant row quantizations across Q/K/V or Gate/Up projections).
    """
    gaudi_ops = getattr(torch.ops, "gaudi", None)
    if gaudi_ops is None:
        return False
    lin_func_op = getattr(gaudi_ops, "fp8_linear", None)
    lin_out_op = getattr(gaudi_ops, "fp8_linear_out", None)
    quant_op = getattr(gaudi_ops, "fp8_row_quant", None)
    if quant_op is None or (lin_func_op is None and lin_out_op is None):
        return False
    lin_func_target = lin_func_op.default if lin_func_op is not None else None
    lin_out_target = lin_out_op.default if lin_out_op is not None else None
    quant_target = quant_op.default

    # Group eligible unquantized `fp8_linear` / `fp8_linear_out` calls by `(x_node, fp8_max)`.
    groups: Dict[Tuple[fx.Node, float], List[Tuple[fx.Node, bool, Tuple[Any, ...]]]] = {}
    for n in gm.graph.nodes:
        if n.op != "call_function":
            continue
        is_func = (lin_func_target is not None and n.target is lin_func_target)
        is_out = (lin_out_target is not None and n.target is lin_out_target)
        if not is_func and not is_out:
            continue
        args, kwargs = n.args, n.kwargs
        if is_func:
            if len(args) < 3 or not isinstance(args[0], fx.Node):
                continue
            x_n, w_fp8, w_scale = args[0], args[1], args[2]
            out = None
            bias = args[3] if len(args) >= 4 else kwargs.get("bias", None)
            residual = args[4] if len(args) >= 5 else kwargs.get("residual", None)
            fp8_max = args[5] if len(args) >= 6 else kwargs.get("fp8_max", 240.0)
            input_scale = args[6] if len(args) >= 7 else kwargs.get("input_scale", None)
        else:
            if len(args) < 4 or not isinstance(args[0], fx.Node):
                continue
            x_n, w_fp8, w_scale, out = args[0], args[1], args[2], args[3]
            bias = args[4] if len(args) >= 5 else kwargs.get("bias", None)
            residual = args[5] if len(args) >= 6 else kwargs.get("residual", None)
            fp8_max = args[6] if len(args) >= 7 else kwargs.get("fp8_max", 240.0)
            input_scale = args[7] if len(args) >= 8 else kwargs.get("input_scale", None)
        if input_scale is not None:
            continue
        if not _is_const_scalar(fp8_max) or float(fp8_max) <= 0.0:
            continue
        x_v = _node_val(x_n)
        if (
            not _is_contiguous_gaudi_tensor(x_v)
            or x_v.ndim < 2
            or x_v.dtype != torch.bfloat16
            or (isinstance(x_v.shape[-1], int) and x_v.shape[-1] == 0)
        ):
            continue
        key = (x_n, float(fp8_max))
        groups.setdefault(key, []).append(
            (n, is_func, (w_fp8, w_scale, out, bias, residual, float(fp8_max)))
        )

    if not groups:
        return False

    modified = False
    mut_cache: Dict[fx.Node, bool] = {}
    for (x_n, fp8_max), consumers in groups.items():
        fusible = _is_fusible_fp8_quant_producer(x_n)
        if not fusible and len(consumers) < 2:
            continue
        if x_n not in mut_cache:
            mut_cache[x_n] = _node_is_mutated_in_graph(gm, x_n)
        if mut_cache[x_n]:
            continue

        x_v = _node_val(x_n)
        q_fp8_meta = _make_derived_meta_tensor(x_v, tuple(x_v.shape), torch.float8_e4m3fn)
        q_sc_meta = _make_derived_meta_tensor(x_v, tuple(x_v.shape[:-1]), torch.float32)

        # Insert immediately after `x_n` (when pure compute op) so it stays in the same
        # pure segment as `x_n`, or right before the first consumer if `x_n` is a placeholder.
        anchor_ctx = (
            gm.graph.inserting_after(x_n)
            if x_n.op not in ("placeholder", "get_attr")
            else gm.graph.inserting_before(consumers[0][0])
        )
        with anchor_ctx:
            q_pair = gm.graph.call_function(quant_target, args=(x_n, fp8_max))
            q_pair.meta["val"] = (q_fp8_meta, q_sc_meta)
            q_fp8 = gm.graph.call_function(operator.getitem, args=(q_pair, 0))
            q_fp8.meta["val"] = q_fp8_meta
            q_sc = gm.graph.call_function(operator.getitem, args=(q_pair, 1))
            q_sc.meta["val"] = q_sc_meta

        for lin_node, is_func, (w_fp8, w_scale, out, bias, residual, fmax) in consumers:
            if is_func:
                lin_node.args = (q_fp8, w_fp8, w_scale, bias, residual, fmax, q_sc)
            else:
                lin_node.args = (q_fp8, w_fp8, w_scale, out, bias, residual, fmax, q_sc)
            lin_node.kwargs = {}
        modified = True

    if modified:
        gm.recompile()
    return modified


def _gaudi_fw_compiler(
    gm: fx.GraphModule, example_inputs: List[torch.Tensor]
) -> fx.GraphModule:
    """Lower a PyTorch-functionalized canonical ATen FX graph to GaudiRT VLIW kernels.

    Transactional contract: caller-supplied `gm` is NEVER mutated in place.
    Metadata propagation and `auto_functionalized*` reinplacing run strictly on a
    shallow-cloned candidate graph (sharing weights by reference). If reinplacing
    succeeds and VLIW lowering fails, returns the reinplaced zero-clone candidate
    graph (preserving the memory-lifetime contract while keeping `gm` untouched).
    If reinplacing itself fails, returns untouched `gm` and warns that mutated
    base buffers may be cloned at runtime.
    """
    t0 = time.perf_counter()
    has_meta = any(
        "example_value" in n.meta or "val" in n.meta
        for n in gm.graph.nodes
        if n.op == "placeholder"
    )
    needs_fake_prop = (not has_meta) and bool(example_inputs)
    af_targets = _auto_functionalized_targets()
    has_af = bool(af_targets) and any(n.target in af_targets for n in gm.graph.nodes)
    gaudi_ops = getattr(torch.ops, "gaudi", None)
    prepass_targets = tuple(
        t.default
        for t in (
            getattr(gaudi_ops, "fused_add_rms_norm", None) if gaudi_ops is not None else None,
            getattr(gaudi_ops, "fp8_linear", None) if gaudi_ops is not None else None,
            getattr(gaudi_ops, "fp8_linear_out", None) if gaudi_ops is not None else None,
        )
        if t is not None
    )
    needs_prepass = bool(prepass_targets) and any(
        n.op == "call_function" and n.target in prepass_targets for n in gm.graph.nodes
    )

    cand_gm = gm
    reinplaced_gm: Optional[fx.GraphModule] = None
    prepass_modified = False
    try:
        if needs_fake_prop or has_af or needs_prepass:
            cand_gm = _clone_graph_module_shallow(gm)
            if needs_fake_prop:
                from torch.fx.passes.fake_tensor_prop import FakeTensorProp

                FakeTensorProp(cand_gm).propagate(*example_inputs)
            if has_af:
                _reinplace_auto_functionalized(cand_gm, af_targets)
                reinplaced_gm = cand_gm
            if needs_prepass or has_af:
                m1 = _canonicalize_gaudi_functional_ops(cand_gm)
                m2 = _canonicalize_fp8_linear_quant(cand_gm)
                prepass_modified = m1 or m2

        new_gm, fused_k, fused_n, est_bytes = _partition_and_lower_codegen(cand_gm)
        if new_gm is not cand_gm:
            new_gm.graph.lint()
            new_gm.recompile()
        elif reinplaced_gm is None and not prepass_modified:
            new_gm = gm
        elif prepass_modified:
            new_gm.graph.lint()
            new_gm.recompile()
        _COMPILE_STATS["graphs_compiled"] += 1
        _COMPILE_STATS["fused_kernels"] += fused_k
        _COMPILE_STATS["nodes_fused"] += fused_n
        _COMPILE_STATS["estimated_eliminated_logical_bytes"] += est_bytes
        _COMPILE_STATS["compile_time_us"] += int((time.perf_counter() - t0) * 1e6)
        return new_gm
    except Exception as exc:
        _COMPILE_STATS["graph_fallbacks"] += 1
        _COMPILE_STATS["compile_time_us"] += int((time.perf_counter() - t0) * 1e6)
        if reinplaced_gm is not None:
            logger.warning(
                "torch.compile(backend='gaudi'): VLIW lowering failed (%s); "
                "returning reinplaced (zero-clone) candidate FX graph without VLIW fusion "
                "(original FX graph left untouched)",
                exc,
            )
            return reinplaced_gm
        if has_af:
            logger.warning(
                "torch.compile(backend='gaudi'): auto_functionalized reinplace failed (%s); "
                "returning untouched original FX graph (mutated base buffers may be cloned at runtime)",
                exc,
            )
        else:
            logger.warning(
                "torch.compile(backend='gaudi'): VLIW lowering failed (%s); "
                "returning untouched original FX graph",
                exc,
            )
        return gm


def gaudi_compile_backend(
    gm: fx.GraphModule, example_inputs: List[torch.Tensor]
) -> Callable[..., Any]:
    """Formal `torch.compile(backend="gaudi")` compiler entry point."""
    from torch._dynamo.backends.common import aot_autograd

    return aot_autograd(
        fw_compiler=_gaudi_fw_compiler,
        keep_inference_input_mutations=True,
    )(gm, example_inputs)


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
