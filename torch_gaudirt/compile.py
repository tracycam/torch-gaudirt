# SPDX-License-Identifier: Apache-2.0
"""Formal `torch.compile(backend="gaudi")` AOTAutograd-to-VLIW compiler backend.

Architecture (strictly layered):
  1. PyTorch `aot_autograd` (Functionalization) owns ALL Python semantics:
     in-place mutations, view/alias tracking, overlapping inputs, `out=` writes,
     and copy-back epilogues, producing a canonical functional ATen FX graph.
  2. `_partition_and_lower_codegen` performs a single O(N) greedy convex
     partition over pure functional Gaudi ATen ops (Pointwise, 1-/2-stage
     RowReduce, zero-copy `SplitPair`) subject to hardware tensor/SRF limits,
     lowering each profitable cluster to GaudiRT's in-memory 0-LUT VLIW
     machine-code compilers (`PointwiseBuilder` / `RowReduceBuilder`).
  3. Any unsupported op (MME GEMMs, MoE, paged attention, integer indexing,
     collectives, CPU ops) remains untouched in the FX graph and executes
     natively on `gaudi`. Optimization runs on a graph copy so any failure
     returns the unmodified functional FX graph.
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
# Compile telemetry
# ---------------------------------------------------------------------------

_COMPILE_STATS: Dict[str, int] = {
    "graphs_compiled": 0,
    "fused_kernels": 0,
    "nodes_fused": 0,
    "clusters_rejected": 0,
    "vliw_compile_fallbacks": 0,
    "graph_fallbacks": 0,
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
# Helpers: FakeTensor / SymInt metadata inspection
# ---------------------------------------------------------------------------

_DTYPE_TO_CODE: Dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.bool: "bool",
    torch.uint8: "uint8",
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


# ---------------------------------------------------------------------------
# Canonical ATen Op Dispatch & Node Classification
# ---------------------------------------------------------------------------

def _build_aten_op_map() -> Dict[Any, str]:
    aten = torch.ops.aten
    m: Dict[Any, str] = {
        # Binary arithmetic & comparisons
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
        # Unary math & activations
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
        # Parameterized pointwise & casts
        aten.gelu.default: "gelu",
        aten.softplus.default: "softplus",
        aten.pow.Tensor_Scalar: "pow",
        aten.clamp.default: "clamp",
        aten.clamp_min.default: "clamp_min",
        aten.clamp_max.default: "clamp_max",
        aten.where.self: "where",
        aten._to_copy.default: "to",
        aten.clone.default: "clone",
        # Row reductions & fused macros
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


def _classify_bcast(tensor_shape: Sequence[Any], anchor_shape: Sequence[Any]) -> Optional[str]:
    """Classify `tensor_shape` under exact ATen right-aligned broadcasting to `anchor_shape`.

    PyTorch/ATen broadcasts by right-aligning shapes (left-padding the shorter shape with 1s):
      - `Full2D`: `tensor_shape == anchor_shape`
      - `ColVec`: left-padded shape is `(1, ..., 1, cols)` (e.g. `(cols,)` or `(1, cols)` against `(R, cols)`)
      - `RowVec`: left-padded shape is `(*lead, 1)` (e.g. `(R, 1)` against `(R, cols)`)

    Notably, `(2,)` broadcast against `(2, 2)` pads to `(1, 2)` -> `ColVec`, NEVER `RowVec`.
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

    # ColVec: (1, ..., 1, cols) — varies along last dim, broadcasts across all leading dims.
    if _dim_eq(padded[-1], cols) and all(_dim_is_one(d) for d in padded[:-1]):
        return "col"

    # RowVec: (*lead, 1) — varies along leading dims, broadcasts along last dim.
    if _dim_is_one(padded[-1]) and _shape_eq(padded[:-1], lead):
        return "row"

    return None


@dataclass
class _NodeSpec:
    node: fx.Node
    op_kind: str  # canonical lowering tag
    anchor_shape: Tuple[Any, ...]
    out_dtype: str
    is_row_scalar_out: bool = False
    keepdim: bool = False
    reduce_stages: int = 0  # 0=pointwise, 1 or 2=row_reduce stages
    # Operands: ("tensor", fx.Node) | ("const", float) | ("srf", fx.Node) | ("split", fx.Node, half_idx)
    operands: List[Tuple[Any, ...]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)
    self_profitable: bool = False
    op_weight: int = 1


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
    """Detect `getitem(aten.native_layer_norm.default(x, [C], w, b, eps), 0)` when mean/rstd are unused."""
    if node.op != "call_function" or node.target is not operator.getitem:
        return None
    if len(node.args) != 2 or node.args[1] != 0 or not isinstance(node.args[0], fx.Node):
        return None
    parent = node.args[0]
    if parent.op != "call_function" or parent.target is not torch.ops.aten.native_layer_norm.default:
        return None
    # Only lower when mean/rstd tuple elements are unused (standard inference).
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

    # Zero-copy SplitPair getitem wrapper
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

    # Tuple-unpacking `getitem(aten.native_layer_norm.default(...), 0)`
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

    # --- Pure functional clone (zero-cost identity only when fused into a multi-op kernel) ---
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

    # --- Unary ops ---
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

    # --- GELU ---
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

    # --- Softplus ---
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

    # --- Pow (special common exponents: 2, 0.5, -0.5, -1) ---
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

    # --- Clamp / ClampMin / ClampMax ---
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

    # --- Dtype casts (`aten._to_copy.default`) ---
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

    # --- Binary ops ---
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

    # --- Ternary where(cond, x, y) ---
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

    # --- Last-dim Row Reductions: sum, mean, amax, amin ---
    if op_name in ("sum", "mean", "amax", "amin"):
        if not args or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        if not _is_gaudi_tensor(in_v) or in_v.ndim < 1 or in_v.dtype not in _FLOAT_DTYPES:
            return None
        # Empty reduction axis (`cols == 0`) has op-specific identity/NaN/error semantics in ATen.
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

    # --- Softmax along last dim (`aten._softmax.default` / `aten.softmax.int`) ---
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

    # --- RMSNorm (`torch.ops.gaudi.rms_norm` / `aten.rms_norm`) ---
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

    # --- Direct `aten.layer_norm.default` (fallback if not decomposed to `native_layer_norm`) ---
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


# ---------------------------------------------------------------------------
# Convex Subgraph Partitioner & VLIW Codegen Lowering
# ---------------------------------------------------------------------------

@dataclass
class _Cluster:
    """Incrementally maintained convex cluster with O(1)-size boundary tracking (<=16 tensors)."""

    nodes: List[fx.Node]
    node_set: Set[fx.Node]
    anchor_shape: Tuple[Any, ...]
    node_stage: Dict[fx.Node, int]
    max_stage: int = 0
    ext_in_counts: Dict[Tuple[fx.Node, str], int] = field(default_factory=dict)
    ext_in_heap: List[Tuple[int, fx.Node]] = field(default_factory=list)
    ext_srf_counts: Dict[fx.Node, int] = field(default_factory=dict)
    ext_out_user_counts: Dict[fx.Node, int] = field(default_factory=dict)
    ext_user_heap: List[Tuple[int, int, fx.Node]] = field(default_factory=list)
    ext_read_span: Dict[fx.Node, Tuple[int, int]] = field(default_factory=dict)
    full_in_count: int = 0
    row_scalar_ext_out_count: int = 0
    max_in_topo: int = -1
    min_out_topo: int = 1 << 30
    valid: bool = False

    def peek_max_in_topo(self, extra_internal: Optional[Set[fx.Node]] = None) -> int:
        while self.ext_in_heap:
            neg_t, dep = self.ext_in_heap[0]
            if dep in self.node_set:
                heapq.heappop(self.ext_in_heap)
                continue
            if extra_internal is not None and dep in extra_internal:
                # Caller handles extra_internal during multi-cluster merge.
                break
            return -neg_t
        return -1

    def peek_min_out_topo(self, newly_absorbed: Optional[Set[fx.Node]] = None) -> Tuple[int, List[Tuple[int, int, fx.Node]]]:
        """Return `(min_ext_user_topo, temporarily_popped)` in amortized O(deg)."""
        temp: List[Tuple[int, int, fx.Node]] = []
        while self.ext_user_heap:
            t_u, t_p, u = self.ext_user_heap[0]
            if u in self.node_set:
                heapq.heappop(self.ext_user_heap)
                continue
            if newly_absorbed is not None and u in newly_absorbed:
                temp.append(heapq.heappop(self.ext_user_heap))
                continue
            return t_u, temp
        return (1 << 30), temp


def _check_mutable_bounds(
    read_span: Dict[fx.Node, Tuple[int, int]],
    mutable_op_topos: Dict[fx.Node, List[int]],
    max_in_topo: int,
    min_out_topo: int,
) -> Optional[Tuple[int, int]]:
    for dep, (first_r, last_r) in read_span.items():
        for mt in mutable_op_topos.get(dep, ()):
            if first_r < mt < last_r:
                return None
            if mt < first_r:
                max_in_topo = max(max_in_topo, mt)
            elif mt > last_r:
                min_out_topo = min(min_out_topo, mt)
    if max_in_topo >= min_out_topo:
        return None
    return (max_in_topo, min_out_topo)


def _make_singleton_cluster(
    n: fx.Node,
    sp: _NodeSpec,
    topo: Dict[fx.Node, int],
    mutable_op_topos: Dict[fx.Node, List[int]],
) -> _Cluster:
    """Create a 1-node cluster in O(deg(n))."""
    t_idx = topo[n]
    cl = _Cluster(
        nodes=[n],
        node_set={n},
        anchor_shape=sp.anchor_shape,
        node_stage={n: sp.reduce_stages},
        max_stage=sp.reduce_stages,
    )
    ok = sp.reduce_stages <= 2
    max_in = -1
    for op in sp.operands:
        kind = op[0]
        if kind == "tensor":
            dep = op[1]
            dep_v = _node_val(dep)
            bcast = _classify_bcast(dep_v.shape, sp.anchor_shape)
            if bcast is None or (bcast == "row" and _dtype_code(dep_v.dtype) == "fp8"):
                ok = False
                continue
            key = (dep, bcast)
            if key not in cl.ext_in_counts:
                cl.ext_in_counts[key] = 1
                if bcast == "full":
                    cl.full_in_count += 1
                heapq.heappush(cl.ext_in_heap, (-topo[dep], dep))
            else:
                cl.ext_in_counts[key] += 1
            if topo[dep] > max_in:
                max_in = topo[dep]
            if mutable_op_topos:
                cl.ext_read_span[dep] = (t_idx, t_idx)
        elif kind == "split":
            src = op[1]
            key = (src, "split")
            if key not in cl.ext_in_counts:
                cl.ext_in_counts[key] = 1
                cl.full_in_count += 1
                heapq.heappush(cl.ext_in_heap, (-topo[src], src))
            else:
                cl.ext_in_counts[key] += 1
            if topo[src] > max_in:
                max_in = topo[src]
            if mutable_op_topos:
                cl.ext_read_span[src] = (t_idx, t_idx)
        elif kind == "srf":
            snode = op[1]
            if snode not in cl.ext_srf_counts:
                cl.ext_srf_counts[snode] = 1
                heapq.heappush(cl.ext_in_heap, (-topo[snode], snode))
            else:
                cl.ext_srf_counts[snode] += 1
            if topo[snode] > max_in:
                max_in = topo[snode]

    min_out = 1 << 30
    if sp.op_kind != "split_half" and len(n.users) > 0:
        cl.ext_out_user_counts[n] = len(n.users)
        if sp.is_row_scalar_out:
            cl.row_scalar_ext_out_count = 1
        for u in n.users:
            tu = topo[u]
            heapq.heappush(cl.ext_user_heap, (tu, t_idx, u))
            if tu < min_out:
                min_out = tu

    if ok and cl.ext_out_user_counts and cl.full_in_count > 0:
        if mutable_op_topos:
            mb = _check_mutable_bounds(cl.ext_read_span, mutable_op_topos, max_in, min_out)
            if mb is None:
                ok = False
            else:
                max_in, min_out = mb
        if (
            ok
            and max_in < min_out
            and len(cl.ext_in_counts) + len(cl.ext_out_user_counts) <= 16
            and len(cl.ext_srf_counts) <= 20
            and (cl.max_stage > 0 or cl.row_scalar_ext_out_count == 0)
        ):
            cl.max_in_topo = max_in
            cl.min_out_topo = min_out
            cl.valid = True
    return cl


def _try_extend_cluster(
    cl: _Cluster,
    n: fx.Node,
    sp: _NodeSpec,
    specs: Dict[fx.Node, _NodeSpec],
    topo: Dict[fx.Node, int],
    mutable_op_topos: Dict[fx.Node, List[int]],
) -> bool:
    """Incrementally validate & append `n` to `cl` in O(deg(n) log V) — ZERO interior rescans."""
    t_idx = topo[n]
    in_stage = 0
    new_ext_keys: List[Tuple[fx.Node, str]] = []
    new_srfs: List[fx.Node] = []
    internal_deps: Set[fx.Node] = set()
    added_ext_in = 0
    added_full_in = 0
    added_srfs = 0
    seen_new_keys: Set[Tuple[fx.Node, str]] = set()
    seen_new_srfs: Set[fx.Node] = set()
    new_max_in = cl.peek_max_in_topo()

    for op in sp.operands:
        kind = op[0]
        if kind == "tensor":
            dep = op[1]
            if dep in cl.node_set:
                dsp = specs[dep]
                # A `keepdim=False` row reduction has shape `(*lead,)` and broadcasts along rows
                # (ColVec) against a square 2D tensor, NEVER along cols (RowVec). Reject fusing
                # a `keepdim=False` row-scalar into a 2D consumer inside the same RowReduce kernel.
                if dsp.is_row_scalar_out and not sp.is_row_scalar_out and not dsp.keepdim:
                    return False
                in_stage = max(in_stage, cl.node_stage[dep])
                internal_deps.add(dep)
            else:
                dep_v = _node_val(dep)
                bcast = _classify_bcast(dep_v.shape, cl.anchor_shape)
                if bcast is None or (bcast == "row" and _dtype_code(dep_v.dtype) == "fp8"):
                    return False
                key = (dep, bcast)
                new_ext_keys.append(key)
                if key not in cl.ext_in_counts and key not in seen_new_keys:
                    seen_new_keys.add(key)
                    added_ext_in += 1
                    if bcast == "full":
                        added_full_in += 1
                if topo[dep] > new_max_in:
                    new_max_in = topo[dep]
        elif kind == "split":
            src = op[1]
            if src in cl.node_set:
                return False
            key = (src, "split")
            new_ext_keys.append(key)
            if key not in cl.ext_in_counts and key not in seen_new_keys:
                seen_new_keys.add(key)
                added_ext_in += 1
                added_full_in += 1
            if topo[src] > new_max_in:
                new_max_in = topo[src]
        elif kind == "srf":
            snode = op[1]
            new_srfs.append(snode)
            if snode not in cl.ext_srf_counts and snode not in seen_new_srfs:
                seen_new_srfs.add(snode)
                added_srfs += 1
            if topo[snode] > new_max_in:
                new_max_in = topo[snode]

    my_stage = in_stage + sp.reduce_stages
    if my_stage > 2:
        return False
    new_max_stage = max(cl.max_stage, my_stage)

    # Delta on external outputs (each distinct internal dep loses 1 external user: `n`).
    removed_out = 0
    removed_row_scalar_out = 0
    for dep in internal_deps:
        cnt = cl.ext_out_user_counts.get(dep, 0)
        if cnt == 1:
            removed_out += 1
            if specs[dep].is_row_scalar_out:
                removed_row_scalar_out += 1

    n_is_ext_out = sp.op_kind != "split_half" and len(n.users) > 0
    added_out = 1 if n_is_ext_out else 0
    added_row_scalar_out = 1 if (n_is_ext_out and sp.is_row_scalar_out) else 0

    new_n_out = len(cl.ext_out_user_counts) - removed_out + added_out
    new_n_in = len(cl.ext_in_counts) + added_ext_in
    new_n_srfs = len(cl.ext_srf_counts) + added_srfs
    new_full_in = cl.full_in_count + added_full_in
    new_row_scalar_out = cl.row_scalar_ext_out_count - removed_row_scalar_out + added_row_scalar_out

    if new_n_out == 0 or new_full_in == 0:
        return False
    if new_n_in + new_n_out > 16 or new_n_srfs > 20:
        return False
    if new_max_stage == 0 and new_row_scalar_out > 0:
        return False

    # Convexity check via lazy min-heap of external users (amortized O(deg(n))).
    heap_min_out, temp_popped = cl.peek_min_out_topo({n})
    new_min_out = heap_min_out
    if n_is_ext_out:
        for u in n.users:
            tu = topo[u]
            if tu < new_min_out:
                new_min_out = tu

    if mutable_op_topos:
        tentative_span = dict(cl.ext_read_span)
        for dep, _b in new_ext_keys:
            if dep in tentative_span:
                lo, hi = tentative_span[dep]
                tentative_span[dep] = (min(lo, t_idx), max(hi, t_idx))
            else:
                tentative_span[dep] = (t_idx, t_idx)
        mb = _check_mutable_bounds(tentative_span, mutable_op_topos, new_max_in, new_min_out)
        if mb is None:
            for item in temp_popped:
                heapq.heappush(cl.ext_user_heap, item)
            return False
        new_max_in, new_min_out = mb
    elif new_max_in >= new_min_out:
        for item in temp_popped:
            heapq.heappush(cl.ext_user_heap, item)
        return False

    # Commit in-place in O(deg(n))!
    cl.nodes.append(n)
    cl.node_set.add(n)
    cl.node_stage[n] = my_stage
    cl.max_stage = new_max_stage
    for key in new_ext_keys:
        dep, bcast = key
        if key not in cl.ext_in_counts:
            cl.ext_in_counts[key] = 1
            heapq.heappush(cl.ext_in_heap, (-topo[dep], dep))
        else:
            cl.ext_in_counts[key] += 1
        if mutable_op_topos:
            if dep in cl.ext_read_span:
                lo, hi = cl.ext_read_span[dep]
                cl.ext_read_span[dep] = (min(lo, t_idx), max(hi, t_idx))
            else:
                cl.ext_read_span[dep] = (t_idx, t_idx)
    for snode in new_srfs:
        if snode not in cl.ext_srf_counts:
            cl.ext_srf_counts[snode] = 1
            heapq.heappush(cl.ext_in_heap, (-topo[snode], snode))
        else:
            cl.ext_srf_counts[snode] += 1
    for dep in internal_deps:
        if dep in cl.ext_out_user_counts:
            cnt = cl.ext_out_user_counts[dep] - 1
            if cnt <= 0:
                del cl.ext_out_user_counts[dep]
            else:
                cl.ext_out_user_counts[dep] = cnt
    if n_is_ext_out:
        cl.ext_out_user_counts[n] = len(n.users)
        for u in n.users:
            heapq.heappush(cl.ext_user_heap, (topo[u], t_idx, u))
    cl.full_in_count = new_full_in
    cl.row_scalar_ext_out_count = new_row_scalar_out
    cl.max_in_topo = new_max_in
    cl.min_out_topo = new_min_out
    cl.valid = True
    return True


def _try_merge_clusters_with_node(
    cl_group: List[_Cluster],
    n: fx.Node,
    sp: _NodeSpec,
    specs: Dict[fx.Node, _NodeSpec],
    topo: Dict[fx.Node, int],
    mutable_op_topos: Dict[fx.Node, List[int]],
) -> Optional[_Cluster]:
    """Merge >=2 producer clusters + `n` using O(1)-size boundaries and small-to-large absorption."""
    t_idx = topo[n]
    anchor_shape = sp.anchor_shape
    # Choose largest cluster as target host for small-to-large O(N log N) absorption.
    host = max(cl_group, key=lambda c: len(c.nodes))
    others = [c for c in cl_group if c is not host]

    def in_union(nd: fx.Node) -> bool:
        if nd is n:
            return True
        return any(nd in c.node_set for c in cl_group)

    # 1. Check `n`'s operands & reduce stage.
    in_stage = 0
    n_ext_keys: List[Tuple[fx.Node, str]] = []
    n_srfs: List[fx.Node] = []
    for op in sp.operands:
        kind = op[0]
        if kind == "tensor":
            dep = op[1]
            owner = None
            for c in cl_group:
                if dep in c.node_set:
                    owner = c
                    break
            if owner is not None:
                dsp = specs[dep]
                if dsp.is_row_scalar_out and not sp.is_row_scalar_out and not dsp.keepdim:
                    return None
                in_stage = max(in_stage, owner.node_stage[dep])
            else:
                dep_v = _node_val(dep)
                bcast = _classify_bcast(dep_v.shape, anchor_shape)
                if bcast is None or (bcast == "row" and _dtype_code(dep_v.dtype) == "fp8"):
                    return None
                n_ext_keys.append((dep, bcast))
        elif kind == "split":
            src = op[1]
            if in_union(src):
                return None
            n_ext_keys.append((src, "split"))
        elif kind == "srf":
            n_srfs.append(op[1])

    my_stage = in_stage + sp.reduce_stages
    if my_stage > 2:
        return None
    new_max_stage = max(my_stage, *(c.max_stage for c in cl_group))

    # 2. Union O(1)-sized boundary inputs (each cluster has <=16 inputs).
    merged_in: Dict[Tuple[fx.Node, str], int] = {}
    for c in cl_group:
        for (dep, bcast), cnt in c.ext_in_counts.items():
            if in_union(dep):
                if bcast == "split":
                    return None
                # Also enforce `keepdim=False` guard if an inter-cluster edge crosses clusters.
                dsp = specs.get(dep)
                if dsp is not None and dsp.is_row_scalar_out and not dsp.keepdim and bcast != "row":
                    return None
                continue
            merged_in[(dep, bcast)] = merged_in.get((dep, bcast), 0) + cnt
    for key in n_ext_keys:
        merged_in[key] = merged_in.get(key, 0) + 1

    full_in = sum(1 for (_d, b) in merged_in if b in ("full", "split"))
    if full_in == 0:
        return None

    merged_srfs: Dict[fx.Node, int] = {}
    for c in cl_group:
        for sn, cnt in c.ext_srf_counts.items():
            merged_srfs[sn] = merged_srfs.get(sn, 0) + cnt
    for sn in n_srfs:
        merged_srfs[sn] = merged_srfs.get(sn, 0) + 1
    if len(merged_srfs) > 20:
        return None

    # 3. Union O(1)-sized boundary outputs (each cluster has <=16 outputs) & compute exact min_out.
    merged_out: Dict[fx.Node, int] = {}
    min_out = 1 << 30
    for c in cl_group:
        for m in c.ext_out_user_counts:
            ext_u = 0
            for u in m.users:
                if not in_union(u):
                    ext_u += 1
                    tu = topo[u]
                    if tu < min_out:
                        min_out = tu
            if ext_u > 0:
                merged_out[m] = ext_u
    if sp.op_kind != "split_half" and len(n.users) > 0:
        merged_out[n] = len(n.users)
        for u in n.users:
            tu = topo[u]
            if tu < min_out:
                min_out = tu

    if not merged_out or len(merged_in) + len(merged_out) > 16:
        return None
    row_scalar_out = sum(1 for m in merged_out if specs[m].is_row_scalar_out)
    if new_max_stage == 0 and row_scalar_out > 0:
        return None

    # 4. Exact max_in over the <=16 merged external inputs + <=20 SRFs.
    max_in = -1
    for dep, _b in merged_in:
        td = topo[dep]
        if td > max_in:
            max_in = td
    for sn in merged_srfs:
        ts = topo[sn]
        if ts > max_in:
            max_in = ts

    merged_span: Dict[fx.Node, Tuple[int, int]] = {}
    if mutable_op_topos:
        for c in cl_group:
            for dep, (lo, hi) in c.ext_read_span.items():
                if in_union(dep):
                    continue
                if dep in merged_span:
                    p_lo, p_hi = merged_span[dep]
                    merged_span[dep] = (min(p_lo, lo), max(p_hi, hi))
                else:
                    merged_span[dep] = (lo, hi)
        for dep, _b in n_ext_keys:
            if dep in merged_span:
                p_lo, p_hi = merged_span[dep]
                merged_span[dep] = (min(p_lo, t_idx), max(p_hi, t_idx))
            else:
                merged_span[dep] = (t_idx, t_idx)
        mb = _check_mutable_bounds(merged_span, mutable_op_topos, max_in, min_out)
        if mb is None:
            return None
        max_in, min_out = mb
    elif max_in >= min_out:
        return None

    # 5. Commit by absorbing smaller clusters into `host` (small-to-large).
    for c in others:
        host.nodes.extend(c.nodes)
        host.node_set.update(c.node_set)
        host.node_stage.update(c.node_stage)
        host.ext_user_heap.extend(c.ext_user_heap)
    host.nodes.append(n)
    host.node_set.add(n)
    host.node_stage[n] = my_stage
    host.max_stage = new_max_stage
    host.ext_in_counts = merged_in
    host.ext_in_heap = [(-topo[dep], dep) for dep, _b in merged_in] + [(-topo[sn], sn) for sn in merged_srfs]
    heapq.heapify(host.ext_in_heap)
    host.ext_srf_counts = merged_srfs
    host.ext_out_user_counts = merged_out
    if sp.op_kind != "split_half":
        for u in n.users:
            host.ext_user_heap.append((topo[u], t_idx, u))
    heapq.heapify(host.ext_user_heap)
    host.ext_read_span = merged_span
    host.full_in_count = full_in
    host.row_scalar_ext_out_count = row_scalar_out
    host.max_in_topo = max_in
    host.min_out_topo = min_out
    host.valid = True
    return host


def _lower_cluster_to_kernel(
    cluster_nodes: List[fx.Node],
    node_set: Set[fx.Node],
    specs: Dict[fx.Node, _NodeSpec],
    anchor_shape: Tuple[Any, ...],
    is_row_reduce: bool,
    kernel_name: str,
) -> Tuple[Any, List[fx.Node], List[fx.Node], List[fx.Node]]:
    """Build `_C.CodegenKernel` from a validated convex cluster."""
    phys_inputs: List[Tuple[fx.Node, str, str]] = []
    phys_idx_map: Dict[Tuple[fx.Node, str], int] = {}
    val_for_input: Dict[Tuple[fx.Node, str, int], int] = {}

    srf_nodes: List[fx.Node] = []
    srf_idx_map: Dict[fx.Node, int] = {}

    for n in cluster_nodes:
        sp = specs[n]
        for op in sp.operands:
            kind = op[0]
            if kind == "tensor":
                dep = op[1]
                if dep not in node_set:
                    dep_v = _node_val(dep)
                    bcast = _classify_bcast(dep_v.shape, anchor_shape)
                    assert bcast is not None
                    key = (dep, bcast)
                    if key not in phys_idx_map:
                        phys_idx_map[key] = len(phys_inputs)
                        phys_inputs.append((dep, _dtype_code(dep_v.dtype), bcast))  # type: ignore[arg-type]
            elif kind == "split":
                src = op[1]
                key = (src, "split")
                if key not in phys_idx_map:
                    src_v = _node_val(src)
                    phys_idx_map[key] = len(phys_inputs)
                    phys_inputs.append((src, _dtype_code(src_v.dtype), "split"))  # type: ignore[arg-type]
            elif kind == "srf":
                snode = op[1]
                if snode not in srf_idx_map:
                    srf_idx_map[snode] = len(srf_nodes)
                    srf_nodes.append(snode)

    next_val = 0
    for dep, _dt, bcast in phys_inputs:
        if bcast == "split":
            val_for_input[(dep, "split", 0)] = next_val
            val_for_input[(dep, "split", 1)] = next_val + 1
            next_val += 2
        else:
            val_for_input[(dep, bcast, 0)] = next_val
            next_val += 1

    val_for_srf: Dict[fx.Node, int] = {}
    for snode in srf_nodes:
        val_for_srf[snode] = next_val
        next_val += 1

    ops_ir: List[Tuple[str, int, int, int, float]] = []
    const_cache: Dict[Tuple[float, bool], int] = {}

    def emit(op: str, a: int = 0, b: int = 0, c: int = 0, imm: float = 0.0) -> int:
        nonlocal next_val
        vid = next_val
        next_val += 1
        ops_ir.append((op, a, b, c, float(imm)))
        return vid

    def emit_const(v: float) -> int:
        fv = float(v)
        # Distinguish -0.0 from +0.0 via copysign bit.
        key = (fv, math.copysign(1.0, fv) < 0.0)
        if key in const_cache:
            return const_cache[key]
        vid = emit("const", imm=fv)
        const_cache[key] = vid
        return vid

    node_val_id: Dict[fx.Node, int] = {}

    def resolve_op(op: Tuple[Any, ...]) -> int:
        kind = op[0]
        if kind == "const":
            return emit_const(op[1])
        if kind == "srf":
            return val_for_srf[op[1]]
        if kind == "split":
            return val_for_input[(op[1], "split", op[2])]
        dep = op[1]
        if dep in node_val_id:
            return node_val_id[dep]
        dep_v = _node_val(dep)
        bcast = _classify_bcast(dep_v.shape, anchor_shape)
        assert bcast is not None
        return val_for_input[(dep, bcast, 0)]

    for n in cluster_nodes:
        sp = specs[n]
        ok = sp.op_kind
        if ok in ("split_half", "identity"):
            node_val_id[n] = resolve_op(sp.operands[0])
        elif ok == "square":
            a = resolve_op(sp.operands[0])
            node_val_id[n] = emit("mul", a, a)
        elif ok == "logical_not":
            a = resolve_op(sp.operands[0])
            node_val_id[n] = emit("cmp_eq", a, emit_const(0.0))
        elif ok == "logical_and":
            a = resolve_op(sp.operands[0])
            b = resolve_op(sp.operands[1])
            z = emit_const(0.0)
            na = emit("cmp_ne", a, z)
            nb = emit("cmp_ne", b, z)
            node_val_id[n] = emit("mul", na, nb)
        elif ok == "logical_or":
            a = resolve_op(sp.operands[0])
            b = resolve_op(sp.operands[1])
            z = emit_const(0.0)
            na = emit("cmp_ne", a, z)
            nb = emit("cmp_ne", b, z)
            s = emit("add", na, nb)
            node_val_id[n] = emit("cmp_ne", s, z)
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
            a = resolve_op(sp.operands[0])
            node_val_id[n] = emit(ok, a)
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
            a = resolve_op(sp.operands[0])
            b = resolve_op(sp.operands[1])
            node_val_id[n] = emit(ok, a, b)
        elif ok in ("clamp", "where"):
            a = resolve_op(sp.operands[0])
            b = resolve_op(sp.operands[1])
            c = resolve_op(sp.operands[2])
            node_val_id[n] = emit(ok, a, b, c)
        elif ok == "row_sum":
            a = resolve_op(sp.operands[0])
            node_val_id[n] = emit("reduce_sum", a)
        elif ok == "row_mean":
            a = resolve_op(sp.operands[0])
            s = emit("reduce_sum", a)
            inv = emit("inv_cols")
            node_val_id[n] = emit("mul", s, inv)
        elif ok == "row_amax":
            a = resolve_op(sp.operands[0])
            node_val_id[n] = emit("reduce_max", a)
        elif ok == "row_amin":
            a = resolve_op(sp.operands[0])
            node_val_id[n] = emit("reduce_min", a)
        elif ok == "softmax":
            x = resolve_op(sp.operands[0])
            m = emit("reduce_max", x)
            d = emit("sub", x, m)
            e = emit("exp", d)
            s = emit("reduce_sum", e)
            inv_s = emit("rcp", s)
            node_val_id[n] = emit("mul", e, inv_s)
        elif ok == "rms_norm":
            x = resolve_op(sp.operands[0])
            ssq = emit("reduce_sum_sq", x)
            inv = emit("inv_cols")
            mean_sq = emit("mul", ssq, inv)
            eps_v = emit_const(sp.extra["eps"])
            var_eps = emit("add", mean_sq, eps_v)
            rstd = emit("rsqrt", var_eps)
            y = emit("mul", x, rstd)
            if len(sp.operands) >= 2:
                w = resolve_op(sp.operands[1])
                y = emit("mul", y, w)
            node_val_id[n] = y
        elif ok == "layer_norm":
            x = resolve_op(sp.operands[0])
            inv = emit("inv_cols")
            s = emit("reduce_sum", x)
            mean = emit("mul", s, inv)
            diff = emit("sub", x, mean)
            ssq = emit("reduce_sum_sq", diff)
            var = emit("mul", ssq, inv)
            eps_v = emit_const(sp.extra["eps"])
            var_eps = emit("add", var, eps_v)
            rstd = emit("rsqrt", var_eps)
            y = emit("mul", diff, rstd)
            idx_op = 1
            if sp.extra.get("has_w", False):
                w = resolve_op(sp.operands[idx_op])
                idx_op += 1
                y = emit("mul", y, w)
            if sp.extra.get("has_b", False):
                b = resolve_op(sp.operands[idx_op])
                y = emit("add", y, b)
            node_val_id[n] = y
        else:
            raise ValueError(f"Unsupported op_kind in lowering: {ok}")

    out_nodes: List[fx.Node] = [
        n
        for n in cluster_nodes
        if specs[n].op_kind != "split_half" and any(u not in node_set for u in n.users)
    ]
    out_specs = [
        (node_val_id[n], specs[n].out_dtype, specs[n].is_row_scalar_out, specs[n].keepdim)
        for n in out_nodes
    ]
    in_specs = [(dt, bcast) for (_dep, dt, bcast) in phys_inputs]
    in_nodes = [dep for (dep, _dt, _bcast) in phys_inputs]

    kernel = _C.CodegenKernel(
        "row_reduce" if is_row_reduce else "pointwise",
        kernel_name,
        in_specs,
        len(srf_nodes),
        ops_ir,
        out_specs,
    )
    return kernel, in_nodes, srf_nodes, out_nodes


def _partition_and_lower_codegen(gm: fx.GraphModule) -> Tuple[int, int]:
    """Single-pass O(N) greedy convex partitioner & VLIW lowering over functional ATen FX."""
    nodes = list(gm.graph.nodes)
    topo: Dict[fx.Node, int] = {n: i for i, n in enumerate(nodes)}
    # Incremental order key `(orig_topo, sub_idx)` avoids O(N^2) full-graph rescans.
    node_order: Dict[fx.Node, Tuple[int, int]] = {n: (i, 0) for i, n in enumerate(nodes)}

    # Defensively record any unfunctionalized custom op with `schema.is_mutable == True`.
    mutable_op_topos: Dict[fx.Node, List[int]] = {}
    for i, n in enumerate(nodes):
        if _has_mutable_schema(n):
            for arg in _extract_nodes(n.args) + _extract_nodes(n.kwargs):
                mutable_op_topos.setdefault(arg, []).append(i)

    # Pre-detect zero-copy split/chunk halves.
    split_half_map: Dict[fx.Node, Tuple[fx.Node, int, Tuple[Any, ...], str]] = {}
    for n in nodes:
        sh = _detect_split_half(n)
        if sh is not None:
            split_half_map[n] = sh

    # Classify fusible nodes in topological order (with row-scalar anchor propagation).
    specs: Dict[fx.Node, _NodeSpec] = {}
    for n in nodes:
        sp = _classify_node(n, split_half_map)
        if sp is not None:
            out_v = _node_val(n)
            if isinstance(out_v, torch.Tensor):
                _propagate_row_scalar_anchor(sp, tuple(out_v.shape), specs)
            specs[n] = sp

    if not specs:
        return (0, 0)

    # Incremental greedy forward convex clustering: O(N) on chains, O((V+E) log V) worst-case.
    node_to_cluster: Dict[fx.Node, _Cluster] = {}
    split_src_to_cluster: Dict[fx.Node, _Cluster] = {}
    active_clusters: Dict[int, _Cluster] = {}

    for n in nodes:
        sp = specs.get(n)
        if sp is None:
            continue

        cand_clusters: List[_Cluster] = []
        seen_ids: Set[int] = set()
        for op in sp.operands:
            if op[0] == "tensor" and op[1] in node_to_cluster:
                cl = node_to_cluster[op[1]]
                if id(cl) not in seen_ids and _shape_eq(cl.anchor_shape, sp.anchor_shape):
                    seen_ids.add(id(cl))
                    cand_clusters.append(cl)

        if sp.op_kind == "split_half":
            src_node = sp.operands[0][1]
            sib = split_src_to_cluster.get(src_node)
            if sib is not None and id(sib) not in seen_ids and _shape_eq(sib.anchor_shape, sp.anchor_shape):
                seen_ids.add(id(sib))
                cand_clusters.append(sib)

        merged_cluster: Optional[_Cluster] = None
        if len(cand_clusters) == 1:
            cl = cand_clusters[0]
            if _try_extend_cluster(cl, n, sp, specs, topo, mutable_op_topos):
                node_to_cluster[n] = cl
                merged_cluster = cl
        elif len(cand_clusters) > 1:
            host = _try_merge_clusters_with_node(
                cand_clusters, n, sp, specs, topo, mutable_op_topos
            )
            if host is not None:
                for c in cand_clusters:
                    if c is not host:
                        active_clusters.pop(id(c), None)
                        for cn in c.nodes:
                            node_to_cluster[cn] = host
                            if specs[cn].op_kind == "split_half":
                                split_src_to_cluster[specs[cn].operands[0][1]] = host
                node_to_cluster[n] = host
                merged_cluster = host
            else:
                for cl in cand_clusters:
                    if _try_extend_cluster(cl, n, sp, specs, topo, mutable_op_topos):
                        node_to_cluster[n] = cl
                        merged_cluster = cl
                        break

        if merged_cluster is None:
            if cand_clusters:
                _COMPILE_STATS["clusters_rejected"] += 1
            new_cl = _make_singleton_cluster(n, sp, topo, mutable_op_topos)
            active_clusters[id(new_cl)] = new_cl
            node_to_cluster[n] = new_cl
            merged_cluster = new_cl

        if sp.op_kind == "split_half":
            split_src_to_cluster[sp.operands[0][1]] = merged_cluster

    # Lower profitable clusters in topological order (strictly O(N), zero full-graph rescans).
    clusters = list(active_clusters.values())
    for cl in clusters:
        if len(cl.nodes) > 1:
            cl.nodes.sort(key=lambda x: topo[x])
    clusters.sort(key=lambda c: topo[c.nodes[0]])

    fused_kernels = 0
    nodes_fused = 0
    kernel_idx = 0
    sub_seq = 0
    replaced_map: Dict[fx.Node, fx.Node] = {}

    def resolve_replaced(nd: fx.Node) -> fx.Node:
        while nd in replaced_map:
            nd = replaced_map[nd]
        return nd

    def refresh_cluster_operands(ordered_nodes: List[fx.Node]) -> None:
        for nd in ordered_nodes:
            sp = specs[nd]
            new_ops: List[Tuple[Any, ...]] = []
            for op in sp.operands:
                if op[0] in ("tensor", "srf"):
                    new_ops.append((op[0], resolve_replaced(op[1])))
                elif op[0] == "split":
                    new_ops.append((op[0], resolve_replaced(op[1]), op[2]))
                else:
                    new_ops.append(op)
            sp.operands = new_ops

    for cl in clusters:
        real_ops = sum(specs[n].op_weight for n in cl.nodes)
        has_split = any(specs[n].op_kind == "split_half" for n in cl.nodes)
        self_prof = any(specs[n].self_profitable for n in cl.nodes)
        if not (real_ops >= 2 or (has_split and real_ops >= 1) or self_prof):
            continue
        if not cl.valid or cl.max_in_topo >= cl.min_out_topo or cl.max_in_topo < 0:
            _COMPILE_STATS["clusters_rejected"] += 1
            continue

        ordered = cl.nodes
        refresh_cluster_operands(ordered)
        is_row_reduce = cl.max_stage > 0

        kname = f"{'rr' if is_row_reduce else 'pw'}_{kernel_idx}_{real_ops}ops"
        try:
            kernel, in_nodes, srf_nodes, out_nodes = _lower_cluster_to_kernel(
                ordered, cl.node_set, specs, cl.anchor_shape, is_row_reduce, kname
            )
        except Exception as exc:
            _COMPILE_STATS["vliw_compile_fallbacks"] += 1
            logger.debug("torch.compile(gaudi): fallback on cluster %s (%s)", kname, exc)
            continue

        if not out_nodes:
            continue

        # Determine O(1) insertion point: immediately after the latest external input (or
        # preceding mutable op), which is strictly after all inputs and strictly before all users.
        anchor_candidates: List[fx.Node] = list(in_nodes) + list(srf_nodes)
        if mutable_op_topos:
            anchor_candidates.append(nodes[cl.max_in_topo])
        anchor = max(anchor_candidates, key=lambda d: node_order[d])
        anchor_major = node_order[anchor][0]

        attr_name = f"_gaudi_codegen_{kernel_idx}"
        while hasattr(gm, attr_name):
            kernel_idx += 1
            attr_name = f"_gaudi_codegen_{kernel_idx}"
        gm.add_submodule(attr_name, _CodegenRunner(kernel))
        kernel_idx += 1

        # Advance `cur_anchor` on each inserted `float(sn)` so multiple SRFs stay in exact topo order.
        cur_anchor = anchor
        srf_exprs: List[fx.Node] = []
        for sn in srf_nodes:
            with gm.graph.inserting_after(cur_anchor):
                se = gm.graph.call_function(float, args=(sn,))
            sub_seq += 1
            node_order[se] = (anchor_major, sub_seq)
            srf_exprs.append(se)
            cur_anchor = se

        with gm.graph.inserting_after(cur_anchor):
            fused_node = gm.graph.call_module(
                attr_name,
                args=(in_nodes, srf_exprs),
            )
            sub_seq += 1
            node_order[fused_node] = (anchor_major, sub_seq)
            if len(out_nodes) == 1:
                fused_node.meta["example_value"] = _node_val(out_nodes[0])
                out_nodes[0].replace_all_uses_with(fused_node)
                replaced_map[out_nodes[0]] = fused_node
            else:
                fused_node.meta["example_value"] = tuple(_node_val(o) for o in out_nodes)
                prev_gi = fused_node
                for oi, onode in enumerate(out_nodes):
                    with gm.graph.inserting_after(prev_gi):
                        gi = gm.graph.call_function(operator.getitem, args=(fused_node, oi))
                    gi.meta["example_value"] = _node_val(onode)
                    sub_seq += 1
                    node_order[gi] = (anchor_major, sub_seq)
                    onode.replace_all_uses_with(gi)
                    replaced_map[onode] = gi
                    prev_gi = gi

        for nd in reversed(ordered):
            if len(nd.users) == 0:
                gm.graph.erase_node(nd)

        fused_kernels += 1
        nodes_fused += real_ops

    # Standard PyTorch DCE is 100% sound on a functionalized ATen graph (erases unused
    # `split`/`native_layer_norm` parents after their getitem outputs are fused).
    gm.graph.eliminate_dead_code()
    return (fused_kernels, nodes_fused)


# ---------------------------------------------------------------------------
# Formal PyTorch Dynamo Backend Registration (`torch.compile(backend="gaudi")`)
# ---------------------------------------------------------------------------

def _clone_graph_module(gm: fx.GraphModule) -> fx.GraphModule:
    """Create a shallow-parameter, deep-graph copy of `gm` so failed passes never mutate `gm`."""
    new_graph = fx.Graph()
    val_map: Dict[fx.Node, fx.Node] = {}
    out_val = new_graph.graph_copy(gm.graph, val_map)
    new_graph.output(out_val)
    for orig_n, new_n in val_map.items():
        new_n.meta = dict(orig_n.meta)
    return fx.GraphModule(gm, new_graph)


def _gaudi_fw_compiler(
    gm: fx.GraphModule, example_inputs: List[torch.Tensor]
) -> fx.GraphModule:
    """Lower a PyTorch-functionalized canonical ATen FX graph to GaudiRT VLIW kernels."""
    t0 = time.perf_counter()
    try:
        work_gm = _clone_graph_module(gm)
        has_meta = any(
            "example_value" in n.meta or "val" in n.meta
            for n in work_gm.graph.nodes
            if n.op == "placeholder"
        )
        if not has_meta and example_inputs:
            from torch.fx.passes.fake_tensor_prop import FakeTensorProp

            FakeTensorProp(work_gm).propagate(*example_inputs)

        fused_k, fused_n = _partition_and_lower_codegen(work_gm)
        work_gm.graph.lint()
        work_gm.recompile()
        _COMPILE_STATS["graphs_compiled"] += 1
        _COMPILE_STATS["fused_kernels"] += fused_k
        _COMPILE_STATS["nodes_fused"] += fused_n
        _COMPILE_STATS["compile_time_us"] += int((time.perf_counter() - t0) * 1e6)
        return work_gm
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
