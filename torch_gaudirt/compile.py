# SPDX-License-Identifier: Apache-2.0
"""Formal lightweight `torch.compile(backend="gaudi")` FX-to-VLIW compiler backend.

Three strictly model-agnostic inference passes over PyTorch FX graphs:
  1. Canonicalization & mutation-safe dead-copy / no-op elimination (`clone`,
     `contiguous`, redundant `to`/`_to_copy`, identity ops, math normalization).
  2. Macro-op normalization for fusion (`F.softmax`, `F.layer_norm`, `F.rms_norm`,
     `gaudi.rms_norm`, `chunk(2, dim=-1)` -> zero-copy `SplitPair`).
  3. Greedy convex subgraph partitioner lowering contiguous Elementwise and
     1-/2-stage RowReduce DAGs directly to GaudiRT's in-memory 0-LUT VLIW
     machine-code compilers (`PointwiseBuilder` / `RowReduceBuilder`).

Any unsupported op (MME GEMMs, MoE, paged attention, integer indexing, collectives,
CPU ops) remains untouched in the FX graph and executes natively on `gaudi`.
Every compiled `CodegenKernel` is shape-polymorphic over `(rows, cols)` and
captures cleanly inside `torch.gaudi.graph`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import logging
import math
import operator
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.fx as fx
import torch.nn.functional as F

from . import _C

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compile telemetry (thread-safe enough for single-rank stats & unit tests)
# ---------------------------------------------------------------------------

_COMPILE_STATS: Dict[str, int] = {
    "graphs_compiled": 0,
    "copies_eliminated": 0,
    "fused_kernels": 0,
    "nodes_fused": 0,
    "vliw_compile_fallbacks": 0,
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

_VIEW_FUNCS: Set[Any] = {
    torch.reshape,
    torch.unsqueeze,
    torch.squeeze,
    torch.transpose,
    torch.permute,
    torch.narrow,
    torch.select,
    torch.as_strided,
    torch.detach,
    torch.chunk,
    torch.split,
    torch.unbind,
    operator.getitem,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._reshape_alias.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.select.int,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.transpose.int,
    torch.ops.aten.permute.default,
    torch.ops.aten.t.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.alias.default,
    torch.ops.aten.detach.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten.chunk.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.split_with_sizes.default,
}

_VIEW_METHODS: Set[str] = {
    "view",
    "reshape",
    "unsqueeze",
    "squeeze",
    "transpose",
    "permute",
    "t",
    "expand",
    "narrow",
    "select",
    "as_strided",
    "detach",
    "alias",
    "chunk",
    "split",
    "unbind",
}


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


def _is_view_node(node: fx.Node) -> bool:
    if node.op == "call_function":
        return node.target in _VIEW_FUNCS
    if node.op == "call_method":
        return node.target in _VIEW_METHODS
    return False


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


def _collect_tensor_args(node: fx.Node) -> List[fx.Node]:
    return _extract_nodes(node.args) + _extract_nodes(node.kwargs)


_SIG_CACHE: Dict[Any, Optional[inspect.Signature]] = {}


def _get_cached_signature(fn: Any) -> Optional[inspect.Signature]:
    try:
        if fn in _SIG_CACHE:
            return _SIG_CACHE[fn]
    except TypeError:
        return None
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        sig = None
    try:
        _SIG_CACHE[fn] = sig
    except TypeError:
        pass
    return sig


def _bind_call_args(node: fx.Node) -> Optional[Dict[str, Any]]:
    """Bind positional + keyword arguments of `node` to canonical parameter names via
    PyTorch `_schema` or `inspect.signature`. Returns None if signature is unavailable."""
    if node.op != "call_function":
        return None
    schema = getattr(node.target, "_schema", None)
    if schema is not None:
        try:
            bound: Dict[str, Any] = {}
            for idx, arg_spec in enumerate(schema.arguments):
                if idx < len(node.args):
                    bound[arg_spec.name] = node.args[idx]
                elif arg_spec.name in node.kwargs:
                    bound[arg_spec.name] = node.kwargs[arg_spec.name]
            return bound
        except Exception:
            return None
    sig = _get_cached_signature(node.target)
    if sig is None:
        return None
    try:
        ba = sig.bind_partial(*node.args, **node.kwargs)
        return dict(ba.arguments)
    except Exception:
        return None


def _out_kwarg_nodes(node: fx.Node) -> List[fx.Node]:
    out_val = node.kwargs.get("out", None)
    if out_val is None:
        bound = _bind_call_args(node)
        if bound is not None:
            out_val = bound.get("out", None)
    if out_val is None:
        return []
    return _extract_nodes(out_val)


def _has_out_kwarg(node: fx.Node) -> bool:
    if "out" in node.kwargs and node.kwargs["out"] is not None:
        return True
    bound = _bind_call_args(node)
    return bound is not None and bound.get("out", None) is not None


def _is_inplace_kwarg(node: fx.Node) -> bool:
    if bool(node.kwargs.get("inplace", False)):
        return True
    bound = _bind_call_args(node)
    if bound is not None and "inplace" in bound:
        val = bound["inplace"]
        # If `inplace` is a dynamic FX node or truthy literal, treat as mutating!
        return isinstance(val, fx.Node) or bool(val)
    return False


def _to_copy_flag(node: fx.Node) -> Optional[bool]:
    """Return True if `to()` forces fresh copy, False if provably copy=False, None if unknown."""
    if node.op == "call_function" and node.target is torch.ops.aten._to_copy.default:
        return True
    if "copy" in node.kwargs:
        val = node.kwargs["copy"]
        return None if isinstance(val, fx.Node) else bool(val)
    bound = _bind_call_args(node)
    if bound is not None and "copy" in bound:
        val = bound["copy"]
        return None if isinstance(val, fx.Node) else bool(val)
    if node.op == "call_method" and node.target == "to":
        # Tensor.to overloads:
        #   to(dtype, non_blocking=False, copy=False, memory_format=...)
        #   to(device, dtype, non_blocking=False, copy=False, memory_format=...)
        #   to(other, non_blocking=False, copy=False)
        # Positional args beyond arg[1] may carry `copy=True`.
        if len(node.args) > 2:
            return None
        return False
    return False


def _is_maybe_aliasing_copy_op(node: fx.Node) -> bool:
    """Ops like `contiguous()` or `to(copy=False)` that MAY return `self` without allocating."""
    if node.op == "call_method" and node.target in (
        "contiguous",
        "to",
        "float",
        "bfloat16",
        "half",
        "bool",
        "type_as",
    ):
        return _to_copy_flag(node) is not True
    if node.op == "call_function" and node.target in (
        torch.ops.aten.contiguous.default,
        torch.ops.aten.to.dtype,
        torch.ops.aten.to.device,
        torch.ops.aten.to.dtype_layout,
        torch.ops.aten.to.other,
    ):
        return _to_copy_flag(node) is not True
    return False


_INPLACE_OPERATORS = frozenset(
    {
        operator.iadd,
        operator.isub,
        operator.imul,
        operator.itruediv,
        operator.ifloordiv,
        operator.imod,
        operator.ipow,
        operator.ilshift,
        operator.irshift,
        operator.iand,
        operator.ixor,
        operator.ior,
        operator.imatmul,
    }
)

_PURE_OPERATORS = frozenset(
    {
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.mod,
        operator.pow,
        operator.lshift,
        operator.rshift,
        operator.and_,
        operator.xor,
        operator.or_,
        operator.matmul,
        operator.neg,
        operator.pos,
        operator.abs,
        operator.invert,
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
        operator.getitem,
        getattr,
    }
)


def _schema_aliasing_arg_nodes(node: fx.Node) -> Optional[List[fx.Node]]:
    """Use PyTorch OpOverload schema alias_info to find all input args that may alias the return."""
    if node.op != "call_function":
        return None
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return None
    try:
        ret_sets: Set[str] = set()
        for ret in schema.returns:
            ai = getattr(ret, "alias_info", None)
            if ai is not None:
                ret_sets.update(getattr(ai, "before_set", ()))
                ret_sets.update(getattr(ai, "after_set", ()))
        if not ret_sets:
            return []
        aliased: List[fx.Node] = []
        for idx, arg_spec in enumerate(schema.arguments):
            ai = getattr(arg_spec, "alias_info", None)
            if ai is None:
                continue
            arg_sets = set(getattr(ai, "before_set", ())) | set(getattr(ai, "after_set", ()))
            if ret_sets & arg_sets:
                if idx < len(node.args):
                    aliased.extend(_extract_nodes(node.args[idx]))
                elif arg_spec.name in node.kwargs:
                    aliased.extend(_extract_nodes(node.kwargs[arg_spec.name]))
        return aliased
    except Exception:
        return None


def _is_known_pure_call_function(node: fx.Node) -> bool:
    """Return True iff `call_function` node is provably side-effect-free (no mutation)."""
    target = node.target
    if target in _PURE_OPERATORS or target in _VIEW_FUNCS:
        return True
    if target in (
        torch.clone,
        torch.detach,
        torch.contiguous if hasattr(torch, "contiguous") else None,
        torch.ops.aten.clone.default,
        torch.ops.aten.detach.default,
        torch.ops.aten.alias.default,
        torch.ops.aten.contiguous.default,
        torch.ops.aten._to_copy.default,
        torch.ops.aten.to.dtype,
        torch.ops.aten.to.device,
        torch.ops.aten.to.dtype_layout,
        torch.ops.aten.to.other,
    ):
        return True
    op_name, _, _ = _resolve_method_or_func(node)
    if op_name:
        return True
    # Standard non-mutating torch / F / aten functions without `_schema` (e.g. Python wrappers
    # like `torch.nn.functional.linear`, `torch.matmul`, `torch.cat`, `torch.stack`, etc.):
    # trust known pure namespaces only when name does not indicate mutation.
    mod = getattr(target, "__module__", "") or ""
    if mod.startswith(("torch.nn.functional", "torch._C", "torch.ops.aten")):
        name = getattr(target, "__name__", None) or str(target)
        parts = name.split(".")
        base_name = parts[-2] if len(parts) >= 2 else parts[0]
        overload = parts[-1] if len(parts) >= 2 else ""
        if not (
            name.endswith("_")
            or base_name.endswith("_")
            or name.endswith("_out")
            or overload == "out"
            or overload.startswith("out_")
            or "._out" in name
            or "_out." in name
            or "copy_" in name
            or "index_put" in name
            or "scatter_" in name
            or "scatter_add" in name
        ):
            return True
    return False


def _is_mutating_node(node: fx.Node) -> bool:
    if _has_out_kwarg(node) or _is_inplace_kwarg(node):
        return True
    if node.op == "call_method":
        name = str(node.target)
        return name.endswith("_") and not (name.startswith("__") and name.endswith("__"))
    if node.op == "call_function":
        if (
            node.target in _INPLACE_OPERATORS
            or node.target in (operator.setitem, operator.delitem, setattr, delattr)
        ):
            return True
        schema = getattr(node.target, "_schema", None)
        if schema is not None:
            try:
                if schema.is_mutable:
                    return True
                # Schema explicitly declares non-mutable: trust it unless name flags collective/out.
                name = getattr(node.target, "__name__", None) or str(node.target)
                if any(
                    tok in name
                    for tok in ("all_reduce", "reduce_scatter", "all_gather", "broadcast")
                ):
                    return True
                return False
            except Exception:
                return True
        name = getattr(node.target, "__name__", None) or str(node.target)
        parts = name.split(".")
        base_name = parts[-2] if len(parts) >= 2 else parts[0]
        overload = parts[-1] if len(parts) >= 2 else ""
        if (
            name.endswith("_")
            or base_name.endswith("_")
            or name.endswith("_out")
            or overload == "out"
            or overload.startswith("out_")
            or "._out" in name
            or "_out." in name
            or "all_reduce" in name
            or "reduce_scatter" in name
            or "all_gather" in name
            or "broadcast" in name
            or "copy_" in name
            or "index_put" in name
            or "scatter_" in name
            or "scatter_add" in name
        ):
            return True
        # Sound-by-default: any unknown callable without a verified pure signature may mutate.
        return not _is_known_pure_call_function(node)
    if node.op == "call_module":
        # Unknown nn.Module calls may mutate buffers or issue collectives.
        return not str(node.target).startswith("_gaudi_codegen_")
    return False


def _written_arg_nodes(node: fx.Node) -> List[fx.Node]:
    """Return all FX tensor argument nodes potentially mutated by `node`."""
    if not _is_mutating_node(node):
        return []
    written: List[fx.Node] = []
    if _has_out_kwarg(node):
        written.extend(_out_kwarg_nodes(node))
    if _is_inplace_kwarg(node) and node.args and isinstance(node.args[0], fx.Node):
        written.append(node.args[0])
    if node.op == "call_method":
        if node.args and isinstance(node.args[0], fx.Node):
            written.append(node.args[0])
        return written
    if node.op == "call_function":
        if (
            node.target in _INPLACE_OPERATORS or node.target is operator.setitem
        ) and node.args and isinstance(node.args[0], fx.Node):
            written.append(node.args[0])
            return written
        schema = getattr(node.target, "_schema", None)
        if schema is not None and not written:
            try:
                for idx, arg_spec in enumerate(schema.arguments):
                    ai = getattr(arg_spec, "alias_info", None)
                    if ai is not None and getattr(ai, "is_write", False):
                        if idx < len(node.args):
                            written.extend(_extract_nodes(node.args[idx]))
                        elif arg_spec.name in node.kwargs:
                            written.extend(_extract_nodes(node.kwargs[arg_spec.name]))
            except Exception:
                pass
        if not written:
            written.extend(_collect_tensor_args(node))
        return written
    if node.op == "call_module":
        return _collect_tensor_args(node)
    return written


def _is_provably_pure_dead_node(node: fx.Node) -> bool:
    """Return True ONLY for nodes provably free of side effects, safe to erase when unused."""
    if _is_mutating_node(node):
        return False
    if node.op == "call_function":
        if node.target in _VIEW_FUNCS:
            return True
        if node.target in (
            torch.clone,
            torch.ops.aten.clone.default,
            torch.ops.aten.contiguous.default,
            torch.ops.aten._to_copy.default,
        ):
            return True
        op_name, _, _ = _resolve_method_or_func(node)
        return bool(op_name)
    if node.op == "call_method":
        if node.target in _VIEW_METHODS or node.target in (
            "clone",
            "contiguous",
            "to",
            "float",
            "bfloat16",
            "half",
            "bool",
            "type_as",
        ):
            return True
        op_name = _CANON_OP_ALIAS.get(str(node.target), str(node.target))
        return op_name in _UNARY_OPS or op_name in _BINARY_OPS or op_name in (
            "gelu",
            "softplus",
            "pow",
            "clamp",
            "clip",
            "where",
            "sum",
            "mean",
            "amax",
            "amin",
            "softmax",
        )
    return False


def _safe_dce(gm: fx.GraphModule) -> None:
    """Eliminate unused provably-pure nodes without EVER erasing in-place or out= ops."""
    changed = True
    while changed:
        changed = False
        for node in reversed(list(gm.graph.nodes)):
            if len(node.users) == 0 and _is_provably_pure_dead_node(node):
                gm.graph.erase_node(node)
                changed = True


def _is_provably_fresh_storage_node(node: fx.Node) -> bool:
    """Return True ONLY when `node` is provably non-mutating AND allocates independent fresh storage.

    Sound-by-default alias rule: any node for which fresh storage is NOT proven (including
    `getattr(y, "T")`, `getattr(y, "real")`, `operator.getitem`, views, `split`/`unbind`,
    `to(copy=False)`, `contiguous()`, and unknown callables) is conservatively assumed to
    alias its tensor arguments.
    """
    if node.op in ("placeholder", "get_attr", "output"):
        return True
    if _is_mutating_node(node):
        return False
    if node.op == "call_module":
        return str(node.target).startswith("_gaudi_codegen_")
    if node.op == "call_function":
        if node.target in (torch.clone, torch.ops.aten.clone.default, torch.ops.aten._to_copy.default):
            return True
        if _to_copy_flag(node) is True:
            return True
        # PyTorch OpOverload with explicit schema: trust empty return alias_info.
        schema_aliases = _schema_aliasing_arg_nodes(node)
        if schema_aliases is not None:
            return len(schema_aliases) == 0
        # Pure value-producing math/reduction ops recognized by our codegen frontend.
        op_name, _, _ = _resolve_method_or_func(node)
        if op_name:
            return True
        return False
    if node.op == "call_method":
        if node.target == "clone" or _to_copy_flag(node) is True:
            return True
        op_name = _CANON_OP_ALIAS.get(str(node.target), str(node.target))
        if op_name in _UNARY_OPS or op_name in _BINARY_OPS or op_name in (
            "gelu",
            "softplus",
            "pow",
            "clamp",
            "clip",
            "where",
            "sum",
            "mean",
            "amax",
            "amin",
            "softmax",
        ):
            return True
        return False
    return False


class _EffectAnalysis:
    """Sound-by-default alias-equivalence, write-effect, and output-escape analysis over an FX graph.

    Tracks storage alias equivalence classes via Union-Find:
      - Only ops provably allocating fresh storage (verified via PyTorch OpOverload schema
        empty return `alias_info`, `clone()`, forced-copy `to()`, or pure value-producing
        math/codegen ops) start a new equivalence class.
      - Every other op (`getattr` properties like `.T`/`.real`, `getitem`, views, `split`,
        `contiguous`, `to(copy=False)`, in-place/`out=` ops, unknown callables) unions its
        output with its schema-aliased or all tensor input arguments.
      - Any mutating op marks the equivalence class(es) of its written target(s) as mutated
        and records the mutating node for exact RAW/WAR placement checks.
      - Every tensor returned by `output` marks its entire equivalence class as escaped.
    """

    def __init__(self, gm: fx.GraphModule) -> None:
        self._parent: Dict[fx.Node, fx.Node] = {}
        self.mutated_roots: Set[fx.Node] = set()
        self.output_roots: Set[fx.Node] = set()
        self.mutating_nodes: List[fx.Node] = []
        self._mutations_by_root: Dict[fx.Node, List[fx.Node]] = {}

        for node in gm.graph.nodes:
            self._parent[node] = node

        # 1. Build sound-by-default alias equivalence classes in topological order.
        for node in gm.graph.nodes:
            if node.op in ("placeholder", "get_attr", "output"):
                continue
            schema_aliases = _schema_aliasing_arg_nodes(node)
            if schema_aliases is not None:
                for a in schema_aliases:
                    self.union(node, a)
                if _is_mutating_node(node) and (_has_out_kwarg(node) or _is_inplace_kwarg(node)):
                    for w in _written_arg_nodes(node):
                        self.union(node, w)
            elif _is_provably_fresh_storage_node(node):
                continue
            elif _is_mutating_node(node):
                written = _written_arg_nodes(node)
                if _has_out_kwarg(node):
                    for w in _out_kwarg_nodes(node):
                        self.union(node, w)
                elif node.args and isinstance(node.args[0], fx.Node) and (
                    node.op == "call_method"
                    or _is_inplace_kwarg(node)
                    or (node.op == "call_function" and node.target in _INPLACE_OPERATORS)
                ):
                    self.union(node, node.args[0])
                elif len(written) == 1:
                    self.union(node, written[0])
                else:
                    for arg in _collect_tensor_args(node):
                        self.union(node, arg)
            else:
                # Non-fresh, non-schema op (e.g. `getattr(y, "T")`, `y.real`, `y[0]`,
                # views, `split`/`chunk`/`unbind`, `to(copy=False)`, unknown callables):
                # conservatively union output with all tensor arguments.
                for arg in _collect_tensor_args(node):
                    self.union(node, arg)

        # 2. Record mutated equivalence classes & per-class mutating nodes, plus escaped outputs.
        for node in gm.graph.nodes:
            if node.op == "output":
                for arg in _collect_tensor_args(node):
                    self.output_roots.add(self.find(arg))
            elif _is_mutating_node(node):
                self.mutating_nodes.append(node)
                targets = _written_arg_nodes(node)
                targets.append(node)
                seen_r: Set[fx.Node] = set()
                for t in targets:
                    r = self.find(t)
                    if r not in seen_r:
                        seen_r.add(r)
                        self.mutated_roots.add(r)
                        self._mutations_by_root.setdefault(r, []).append(node)

    def find(self, x: fx.Node) -> fx.Node:
        if x not in self._parent:
            self._parent[x] = x
            return x
        root = x
        while self._parent[root] is not root:
            root = self._parent[root]
        cur = x
        while self._parent[cur] is not root:
            nxt = self._parent[cur]
            self._parent[cur] = root
            cur = nxt
        return root

    def union(self, a: fx.Node, b: fx.Node) -> fx.Node:
        ra = self.find(a)
        rb = self.find(b)
        if ra is rb:
            return ra
        self._parent[ra] = rb
        if ra in self.mutated_roots:
            self.mutated_roots.discard(ra)
            self.mutated_roots.add(rb)
        if ra in self.output_roots:
            self.output_roots.discard(ra)
            self.output_roots.add(rb)
        if ra in self._mutations_by_root:
            dst_list = self._mutations_by_root.setdefault(rb, [])
            for m in self._mutations_by_root.pop(ra):
                if m not in dst_list:
                    dst_list.append(m)
        return rb

    def is_mutated(self, node: fx.Node) -> bool:
        return self.find(node) in self.mutated_roots

    def is_escaped_output(self, node: fx.Node) -> bool:
        return self.find(node) in self.output_roots

    def mutations_of(self, node: fx.Node) -> List[fx.Node]:
        return self._mutations_by_root.get(self.find(node), [])

    def can_fold_distinct_wrapper(self, node: fx.Node, src: fx.Node) -> bool:
        """True iff replacing a distinct-TensorImpl alias op (`detach`/`alias`) with `src`
        cannot change object identity or metadata mutation semantics (e.g. `y.transpose_(0, 1)`)."""
        if _is_mutating_node(node):
            return False
        if self.is_mutated(src) or self.is_mutated(node):
            return False
        if self.is_escaped_output(node):
            return False
        return True

    def can_fold_fresh_storage(self, node: fx.Node, src: fx.Node) -> bool:
        """True iff replacing fresh-storage `node` with `src` cannot expose a new alias."""
        return self.can_fold_distinct_wrapper(node, src)


# ---------------------------------------------------------------------------
# Pass 1: Canonicalization & mutation-safe dead-copy / no-op elimination
# ---------------------------------------------------------------------------

def _is_noop_to(node: fx.Node) -> Optional[Tuple[fx.Node, bool]]:
    """Return `(src, is_fresh_alloc)` if `node` is a no-op dtype/device copy/cast."""
    if _is_mutating_node(node):
        return None
    if not node.args or not isinstance(node.args[0], fx.Node):
        return None
    src = node.args[0]
    src_val = _node_val(src)
    dst_val = _node_val(node)
    if not (isinstance(src_val, torch.Tensor) and isinstance(dst_val, torch.Tensor)):
        return None
    if src_val.dtype != dst_val.dtype or src_val.device != dst_val.device:
        return None
    if not _shape_eq(src_val.shape, dst_val.shape):
        return None
    mem_fmt = node.kwargs.get("memory_format", None)
    if mem_fmt is not None and mem_fmt not in (torch.preserve_format, torch.contiguous_format):
        return None
    try:
        if not src_val.is_contiguous():
            return None
    except Exception:
        return None
    # `aten._to_copy.default`, `to(..., copy=True)`, or any `to()` whose `copy` flag is not
    # statically proven False must be treated as fresh-storage allocations.
    copy_flag = _to_copy_flag(node)
    is_fresh_alloc = (copy_flag is not False)
    return (src, is_fresh_alloc)


def _canonicalize_and_dce(gm: fx.GraphModule) -> int:
    effects = _EffectAnalysis(gm)
    eliminated = 0

    for node in list(gm.graph.nodes):
        if node.op not in ("call_function", "call_method"):
            continue
        if _is_mutating_node(node):
            continue
        replacement: Optional[fx.Node] = None
        is_fresh_fold = False

        # 1. detach / alias -> return distinct TensorImpl wrappers sharing storage; only fold
        #    when non-escaping, non-mutated (preserving metadata isolation like `y.transpose_()`),
        #    and not requiring grad.
        if (node.op == "call_method" and node.target in ("detach", "alias")) or (
            node.op == "call_function"
            and node.target
            in (
                torch.detach,
                torch.ops.aten.detach.default,
                torch.ops.aten.alias.default,
            )
        ):
            if node.args and isinstance(node.args[0], fx.Node):
                src = node.args[0]
                src_v = _node_val(src)
                if (
                    not getattr(src_v, "requires_grad", False)
                    and effects.can_fold_distinct_wrapper(node, src)
                ):
                    replacement = src

        # 2. contiguous() on an already-contiguous tensor (alias-preserving in PyTorch)
        elif (node.op == "call_method" and node.target == "contiguous") or (
            node.op == "call_function" and node.target is torch.ops.aten.contiguous.default
        ):
            mem_fmt = node.kwargs.get("memory_format", torch.contiguous_format)
            if (
                mem_fmt == torch.contiguous_format
                and node.args
                and isinstance(node.args[0], fx.Node)
            ):
                src = node.args[0]
                src_val = _node_val(src)
                if isinstance(src_val, torch.Tensor):
                    try:
                        if src_val.is_contiguous():
                            replacement = src
                    except Exception:
                        pass

        # 3. No-op to() / _to_copy() / float() / bfloat16() / half() / bool() / type_as()
        elif (
            node.op == "call_method"
            and node.target in ("to", "float", "bfloat16", "half", "bool", "type_as")
        ) or (
            node.op == "call_function"
            and node.target in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype)
        ):
            res = _is_noop_to(node)
            if res is not None:
                src, is_fresh_alloc = res
                if not is_fresh_alloc or effects.can_fold_fresh_storage(node, src):
                    replacement = src
                    is_fresh_fold = is_fresh_alloc

        # 4. Mutation- and escape-safe dead clone() elimination (fresh storage)
        elif (node.op == "call_method" and node.target == "clone") or (
            node.op == "call_function"
            and node.target in (torch.clone, torch.ops.aten.clone.default)
        ):
            mem_fmt = node.kwargs.get("memory_format", None)
            if (
                mem_fmt in (None, torch.preserve_format, torch.contiguous_format)
                and node.args
                and isinstance(node.args[0], fx.Node)
            ):
                src = node.args[0]
                src_val = _node_val(src)
                if isinstance(src_val, torch.Tensor) and effects.can_fold_fresh_storage(node, src):
                    try:
                        if src_val.is_contiguous():
                            replacement = src
                            is_fresh_fold = True
                    except Exception:
                        pass

        # 5. Algebraic identity elimination (x + 0, x - 0, x * 1, x / 1) — fresh storage!
        elif node.op == "call_function" and node.target in (
            operator.add,
            torch.add,
            torch.ops.aten.add.Tensor,
            torch.ops.aten.add.Scalar,
            operator.sub,
            torch.sub,
            torch.ops.aten.sub.Tensor,
            torch.ops.aten.sub.Scalar,
            operator.mul,
            torch.mul,
            torch.ops.aten.mul.Tensor,
            torch.ops.aten.mul.Scalar,
            operator.truediv,
            torch.div,
            torch.ops.aten.div.Tensor,
            torch.ops.aten.div.Scalar,
        ):
            if len(node.args) == 2 and not node.kwargs:
                a0, a1 = node.args
                out_v = _node_val(node)
                cand_src: Optional[fx.Node] = None
                if isinstance(a0, fx.Node) and _is_const_scalar(a1):
                    c = float(a1)
                    if (
                        node.target
                        in (
                            operator.add,
                            torch.add,
                            torch.ops.aten.add.Tensor,
                            torch.ops.aten.add.Scalar,
                            operator.sub,
                            torch.sub,
                            torch.ops.aten.sub.Tensor,
                            torch.ops.aten.sub.Scalar,
                        )
                        and c == 0.0
                    ) or (
                        node.target
                        in (
                            operator.mul,
                            torch.mul,
                            torch.ops.aten.mul.Tensor,
                            torch.ops.aten.mul.Scalar,
                            operator.truediv,
                            torch.div,
                            torch.ops.aten.div.Tensor,
                            torch.ops.aten.div.Scalar,
                        )
                        and c == 1.0
                    ):
                        cand_src = a0
                elif (
                    isinstance(a1, fx.Node)
                    and _is_const_scalar(a0)
                    and node.target
                    in (
                        operator.add,
                        torch.add,
                        torch.ops.aten.add.Tensor,
                        torch.ops.aten.add.Scalar,
                        operator.mul,
                        torch.mul,
                        torch.ops.aten.mul.Tensor,
                        torch.ops.aten.mul.Scalar,
                    )
                ):
                    c = float(a0)
                    if (
                        node.target
                        in (
                            operator.add,
                            torch.add,
                            torch.ops.aten.add.Tensor,
                            torch.ops.aten.add.Scalar,
                        )
                        and c == 0.0
                    ) or (
                        node.target
                        in (
                            operator.mul,
                            torch.mul,
                            torch.ops.aten.mul.Tensor,
                            torch.ops.aten.mul.Scalar,
                        )
                        and c == 1.0
                    ):
                        cand_src = a1

                if cand_src is not None and effects.can_fold_fresh_storage(node, cand_src):
                    v_src = _node_val(cand_src)
                    # Strictly integer-only identities: IEEE-754 floating-point signed zero
                    # (`(-0.0) + 0.0 == +0.0 != -0.0`) and NaN semantics are NOT identity-preserving.
                    if (
                        isinstance(v_src, torch.Tensor)
                        and isinstance(out_v, torch.Tensor)
                        and not out_v.is_floating_point()
                        and not out_v.is_complex()
                        and v_src.dtype == out_v.dtype
                        and v_src.device == out_v.device
                        and _shape_eq(v_src.shape, out_v.shape)
                    ):
                        try:
                            if v_src.is_contiguous():
                                replacement = cand_src
                                is_fresh_fold = True
                        except Exception:
                            pass

        if replacement is not None and replacement is not node:
            if is_fresh_fold:
                effects.union(node, replacement)
            node.replace_all_uses_with(replacement)
            gm.graph.erase_node(node)
            eliminated += 1

    _safe_dce(gm)
    return eliminated


# ---------------------------------------------------------------------------
# Pass 2 & 3: Fusible Op Classification & Convex Subgraph Partitioner
# ---------------------------------------------------------------------------

def _classify_bcast(tensor_shape: Sequence[Any], anchor_shape: Sequence[Any]) -> Optional[str]:
    """Classify `tensor_shape` relative to 2D-flattenable `anchor_shape = (*lead, cols)`."""
    if _shape_eq(tensor_shape, anchor_shape):
        return "full"
    if len(anchor_shape) == 0:
        return "full" if len(tensor_shape) == 0 else None

    lead = anchor_shape[:-1]
    cols = anchor_shape[-1]

    # RowVec: (*lead, 1) or (*lead,) when len(lead) >= 1
    if len(tensor_shape) == len(anchor_shape) and _dim_is_one(tensor_shape[-1]):
        if _shape_eq(tensor_shape[:-1], lead):
            return "row"
    if len(lead) >= 1 and _shape_eq(tensor_shape, lead):
        return "row"

    # ColVec: (cols,) or (1, ..., 1, cols)
    if len(tensor_shape) == 1 and _dim_eq(tensor_shape[0], cols):
        return "col"
    if len(tensor_shape) <= len(anchor_shape) and _dim_eq(tensor_shape[-1], cols):
        if all(_dim_is_one(d) for d in tensor_shape[:-1]):
            return "col"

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
    # Operand references: each is ("tensor", fx.Node) | ("const", float) | ("srf", fx.Node) | ("split", fx.Node, half_idx)
    operands: List[Tuple[Any, ...]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)
    # Whether fusing this single op alone is already worthwhile (e.g. softmax/layer_norm/split)
    self_profitable: bool = False
    # Count toward real compute ops (excludes getitem wrappers)
    op_weight: int = 1


def _detect_split_half(node: fx.Node) -> Optional[Tuple[fx.Node, int, Tuple[Any, ...], str]]:
    """Detect `getitem(x.chunk(2, dim=-1), 0|1)` or `getitem(x.split(cols, dim=-1), 0|1)`."""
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

    is_chunk2 = False
    src_node: Optional[fx.Node] = None
    dim_arg: Any = None
    if parent.op == "call_method" and parent.target == "chunk":
        if len(parent.args) >= 2 and isinstance(parent.args[0], fx.Node) and parent.args[1] == 2:
            src_node = parent.args[0]
            dim_arg = parent.args[2] if len(parent.args) >= 3 else parent.kwargs.get("dim", 0)
            is_chunk2 = True
    elif parent.op == "call_function" and parent.target in (
        torch.chunk,
        torch.ops.aten.chunk.default,
    ):
        if len(parent.args) >= 2 and isinstance(parent.args[0], fx.Node) and parent.args[1] == 2:
            src_node = parent.args[0]
            dim_arg = parent.args[2] if len(parent.args) >= 3 else parent.kwargs.get("dim", 0)
            is_chunk2 = True

    if not is_chunk2 or src_node is None:
        return None
    src_v = _node_val(src_node)
    if not _is_contiguous_gaudi_tensor(src_v) or src_v.ndim < 1:
        return None
    if not isinstance(dim_arg, int):
        return None
    norm_dim = dim_arg if dim_arg >= 0 else src_v.ndim + dim_arg
    if norm_dim != src_v.ndim - 1:
        return None
    # Verify exact equal split (2 * half_cols == src_cols).
    if not _dim_eq(out_v.shape[-1] * 2, src_v.shape[-1]):
        return None
    if not _shape_eq(out_v.shape[:-1], src_v.shape[:-1]):
        return None
    return (src_node, idx, tuple(out_v.shape), dt)


def _norm_last_dim(dim: Any, ndim: int) -> bool:
    if isinstance(dim, int):
        d = dim if dim >= 0 else ndim + dim
        return d == ndim - 1
    if isinstance(dim, (list, tuple)) and len(dim) == 1 and isinstance(dim[0], int):
        d = dim[0] if dim[0] >= 0 else ndim + dim[0]
        return d == ndim - 1
    return False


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


def _resolve_method_or_func(node: fx.Node) -> Tuple[str, Tuple[Any, ...], Dict[str, Any]]:
    if node.op == "call_method":
        return (str(node.target), node.args, node.kwargs)
    t = node.target
    if t in (operator.add, torch.add, torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar):
        return ("add", node.args, node.kwargs)
    if t in (operator.sub, torch.sub, torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar):
        return ("sub", node.args, node.kwargs)
    if t in (operator.mul, torch.mul, torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar):
        return ("mul", node.args, node.kwargs)
    if t in (
        operator.truediv,
        torch.div,
        torch.true_divide,
        torch.ops.aten.div.Tensor,
        torch.ops.aten.div.Scalar,
    ):
        return ("div", node.args, node.kwargs)
    if t in (operator.neg, torch.neg, torch.ops.aten.neg.default):
        return ("neg", node.args, node.kwargs)
    if t in (torch.abs, torch.ops.aten.abs.default):
        return ("abs", node.args, node.kwargs)
    if t in (torch.exp, torch.ops.aten.exp.default):
        return ("exp", node.args, node.kwargs)
    if t in (torch.log, torch.ops.aten.log.default):
        return ("log", node.args, node.kwargs)
    if t in (torch.reciprocal, torch.ops.aten.reciprocal.default):
        return ("rcp", node.args, node.kwargs)
    if t in (torch.rsqrt, torch.ops.aten.rsqrt.default):
        return ("rsqrt", node.args, node.kwargs)
    if t in (torch.sqrt, torch.ops.aten.sqrt.default):
        return ("sqrt", node.args, node.kwargs)
    if t in (torch.sigmoid, F.sigmoid, torch.ops.aten.sigmoid.default):
        return ("sigmoid", node.args, node.kwargs)
    if t in (torch.tanh, F.tanh, torch.ops.aten.tanh.default):
        return ("tanh", node.args, node.kwargs)
    if t in (F.silu, torch.ops.aten.silu.default):
        return ("silu", node.args, node.kwargs)
    if t in (torch.relu, F.relu, torch.ops.aten.relu.default):
        return ("relu", node.args, node.kwargs)
    if t in (F.gelu, torch.ops.aten.gelu.default):
        return ("gelu", node.args, node.kwargs)
    if t in (F.softplus, torch.ops.aten.softplus.default):
        return ("softplus", node.args, node.kwargs)
    if t in (torch.sin, torch.ops.aten.sin.default):
        return ("sin", node.args, node.kwargs)
    if t in (torch.cos, torch.ops.aten.cos.default):
        return ("cos", node.args, node.kwargs)
    if t in (torch.square, torch.ops.aten.square.default):
        return ("square", node.args, node.kwargs)
    if t in (operator.pow, torch.pow, torch.ops.aten.pow.Tensor_Scalar):
        return ("pow", node.args, node.kwargs)
    if t in (torch.minimum, torch.ops.aten.minimum.default):
        return ("min", node.args, node.kwargs)
    if t in (torch.maximum, torch.ops.aten.maximum.default):
        return ("max", node.args, node.kwargs)
    if t in (torch.clamp, torch.clip, torch.ops.aten.clamp.default):
        return ("clamp", node.args, node.kwargs)
    if t in (operator.eq, torch.eq, torch.ops.aten.eq.Tensor, torch.ops.aten.eq.Scalar):
        return ("cmp_eq", node.args, node.kwargs)
    if t in (operator.ne, torch.ne, torch.ops.aten.ne.Tensor, torch.ops.aten.ne.Scalar):
        return ("cmp_ne", node.args, node.kwargs)
    if t in (operator.lt, torch.lt, torch.ops.aten.lt.Tensor, torch.ops.aten.lt.Scalar):
        return ("cmp_lt", node.args, node.kwargs)
    if t in (operator.le, torch.le, torch.ops.aten.le.Tensor, torch.ops.aten.le.Scalar):
        return ("cmp_le", node.args, node.kwargs)
    if t in (operator.gt, torch.gt, torch.ops.aten.gt.Tensor, torch.ops.aten.gt.Scalar):
        return ("cmp_gt", node.args, node.kwargs)
    if t in (operator.ge, torch.ge, torch.ops.aten.ge.Tensor, torch.ops.aten.ge.Scalar):
        return ("cmp_ge", node.args, node.kwargs)
    if t in (torch.where, torch.ops.aten.where.self):
        return ("where", node.args, node.kwargs)
    if t in (torch.logical_not, torch.ops.aten.logical_not.default):
        return ("logical_not", node.args, node.kwargs)
    if t in (torch.logical_and, torch.ops.aten.logical_and.default):
        return ("logical_and", node.args, node.kwargs)
    if t in (torch.logical_or, torch.ops.aten.logical_or.default):
        return ("logical_or", node.args, node.kwargs)
    if t in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype):
        return ("to", node.args, node.kwargs)
    if t in (torch.sum, torch.ops.aten.sum.dim_IntList):
        return ("sum", node.args, node.kwargs)
    if t in (torch.mean, torch.ops.aten.mean.dim):
        return ("mean", node.args, node.kwargs)
    if t in (torch.amax, torch.ops.aten.amax.default):
        return ("amax", node.args, node.kwargs)
    if t in (torch.amin, torch.ops.aten.amin.default):
        return ("amin", node.args, node.kwargs)
    if t in (F.softmax, torch.softmax, torch.ops.aten.softmax.int):
        return ("softmax", node.args, node.kwargs)
    if t in (F.rms_norm, getattr(torch, "rms_norm", None), getattr(torch.ops.aten, "rms_norm", None), getattr(getattr(torch.ops.aten, "rms_norm", None), "default", None)):
        return ("f_rms_norm", node.args, node.kwargs)
    if t in (F.layer_norm, torch.layer_norm, torch.ops.aten.layer_norm.default):
        return ("f_layer_norm", node.args, node.kwargs)
    if hasattr(torch.ops, "gaudi") and hasattr(torch.ops.gaudi, "rms_norm"):
        if t in (torch.ops.gaudi.rms_norm, torch.ops.gaudi.rms_norm.default):
            return ("gaudi_rms_norm", node.args, node.kwargs)
    return ("", node.args, node.kwargs)


_UNARY_OPS = {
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
    "reciprocal",
}
_BINARY_OPS = {
    "add",
    "sub",
    "mul",
    "div",
    "true_divide",
    "min",
    "max",
    "minimum",
    "maximum",
    "cmp_eq",
    "cmp_ne",
    "cmp_lt",
    "cmp_le",
    "cmp_gt",
    "cmp_ge",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "logical_and",
    "logical_or",
}
_CANON_OP_ALIAS = {
    "reciprocal": "rcp",
    "true_divide": "div",
    "minimum": "min",
    "maximum": "max",
    "eq": "cmp_eq",
    "ne": "cmp_ne",
    "lt": "cmp_lt",
    "le": "cmp_le",
    "gt": "cmp_gt",
    "ge": "cmp_ge",
}


def _propagate_row_scalar_anchor(
    spec: _NodeSpec,
    out_shape: Tuple[Any, ...],
    prev_specs: Dict[fx.Node, _NodeSpec],
) -> None:
    """Propagate parent 2D anchor shape onto post-reduce row-scalar ops (e.g. `rsqrt(var + eps)`).

    In `RowReduceBuilder`, pointwise ops acting solely on reduced row-scalar values run in
    uniform scalar registers inside the same fused kernel without leaving VRF.
    """
    if spec.is_row_scalar_out or spec.reduce_stages > 0 or spec.out_dtype == "fp8":
        return
    tensor_deps = [op[1] for op in spec.operands if op[0] == "tensor"]
    if not tensor_deps:
        return
    inherited_anchor: Optional[Tuple[Any, ...]] = None
    for dep in tensor_deps:
        dsp = prev_specs.get(dep)
        if dsp is None or not dsp.is_row_scalar_out:
            return
        if inherited_anchor is None:
            inherited_anchor = dsp.anchor_shape
        elif not _shape_eq(inherited_anchor, dsp.anchor_shape):
            return
    if inherited_anchor is None:
        return
    if _classify_bcast(out_shape, inherited_anchor) == "row":
        spec.anchor_shape = inherited_anchor
        spec.is_row_scalar_out = True
        spec.keepdim = len(out_shape) == len(inherited_anchor)


def _classify_node(
    node: fx.Node,
    split_half_map: Dict[fx.Node, Tuple[fx.Node, int, Tuple[Any, ...], str]],
    prev_specs: Dict[fx.Node, _NodeSpec],
) -> Optional[_NodeSpec]:
    if node.op not in ("call_function", "call_method"):
        return None
    if _is_mutating_node(node):
        return None

    # Special zero-copy SplitPair getitem wrapper (not emitted as a standalone kernel).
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

    out_val = _node_val(node)
    if not _is_contiguous_gaudi_tensor(out_val):
        return None
    out_dt = _dtype_code(out_val.dtype)
    if out_dt is None:
        return None

    op_name, args, kwargs = _resolve_method_or_func(node)
    if not op_name:
        return None
    op_name = _CANON_OP_ALIAS.get(op_name, op_name)
    out_shape = tuple(out_val.shape)

    # --- Unary ops ---
    if op_name in _UNARY_OPS:
        if len(args) != 1 or (kwargs and not (op_name == "relu" and not kwargs.get("inplace", False))):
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
        if len(args) != 1:
            return None
        op0 = _make_operand(args[0])
        if op0 is None or op0[0] != "tensor":
            return None
        in_v = _node_val(op0[1])
        if not _is_gaudi_tensor(in_v) or in_v.dtype not in _FLOAT_DTYPES:
            return None
        approx = kwargs.get("approximate", "none")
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
        if len(args) != 1:
            return None
        beta = float(kwargs.get("beta", 1.0))
        threshold = float(kwargs.get("threshold", 20.0))
        if beta != 1.0 or threshold != 20.0:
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

    # --- Clamp / Clip ---
    if op_name in ("clamp", "clip"):
        if len(args) < 1 or len(args) > 3:
            return None
        op0 = _make_operand(args[0])
        if op0 is None or op0[0] != "tensor":
            return None
        in_v = _node_val(op0[1])
        if not _is_gaudi_tensor(in_v) or in_v.dtype not in _FLOAT_DTYPES:
            return None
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

    # --- Dtype casts ---
    if op_name in ("to", "float", "bfloat16", "half", "bool", "type_as"):
        if not args or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        if not _is_gaudi_tensor(in_v) or _dtype_code(in_v.dtype) is None:
            return None
        if not _shape_eq(in_v.shape, out_shape) or in_v.device != out_val.device:
            return None
        # Only fuse dtype conversions on the same device (float/bool).
        if in_v.dtype not in _FLOAT_DTYPES and in_v.dtype is not torch.bool:
            return None
        if out_val.dtype not in _FLOAT_DTYPES and out_val.dtype is not torch.bool:
            return None
        return _NodeSpec(
            node=node,
            op_kind=f"cast_{out_dt}",
            anchor_shape=out_shape,
            out_dtype=out_dt,
            operands=[("tensor", args[0])],
        )

    # --- Binary ops (with optional scalar operand and alpha=1 for add/sub) ---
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
        # Require at least one Gaudi tensor and no non-float/non-bool inputs.
        has_tensor = False
        for op_x in (op0, op1):
            if op_x[0] == "tensor":
                has_tensor = True
                v = _node_val(op_x[1])
                if op_name in ("logical_and", "logical_or"):
                    if v.dtype not in _FLOAT_DTYPES and v.dtype is not torch.bool:
                        return None
                elif op_name.startswith("cmp_"):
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
        if out_val.dtype not in _FLOAT_DTYPES or out_dt == "fp8":
            return None
        dim = args[1] if len(args) >= 2 else kwargs.get("dim", None)
        if not _norm_last_dim(dim, in_v.ndim):
            return None
        keepdim = bool(args[2] if len(args) >= 3 else kwargs.get("keepdim", False))
        # Reject unsupported extra kwargs (e.g. non-float dtype).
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

    # --- Softmax along last dim (2-stage RowReduce, self-profitable) ---
    if op_name == "softmax":
        if not args or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        if not _is_gaudi_tensor(in_v) or in_v.ndim < 1 or in_v.dtype not in _FLOAT_DTYPES:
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

    # --- F.rms_norm / torch.ops.gaudi.rms_norm (1-stage RowReduce) ---
    if op_name == "gaudi_rms_norm":
        if len(args) < 2 or not isinstance(args[0], fx.Node) or not isinstance(args[1], fx.Node):
            return None
        in_v = _node_val(args[0])
        w_v = _node_val(args[1])
        if (
            not _is_gaudi_tensor(in_v)
            or not _is_gaudi_tensor(w_v)
            or in_v.ndim < 1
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
            self_profitable=False,  # Already 1 VLIW kernel when standalone; only fuse with neighbors!
        )

    if op_name == "f_rms_norm":
        if len(args) < 2 or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        norm_shape = args[1]
        if not _is_gaudi_tensor(in_v) or in_v.ndim < 1 or in_v.dtype not in _FLOAT_DTYPES:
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

    # --- F.layer_norm along last dim (2-stage RowReduce, self-profitable) ---
    if op_name == "f_layer_norm":
        if len(args) < 2 or not isinstance(args[0], fx.Node):
            return None
        in_v = _node_val(args[0])
        norm_shape = args[1]
        if not _is_gaudi_tensor(in_v) or in_v.ndim < 1 or in_v.dtype not in _FLOAT_DTYPES:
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


@dataclass
class _Cluster:
    nodes: List[fx.Node]
    node_set: Set[fx.Node]
    anchor_shape: Tuple[Any, ...]


def _cluster_io_and_limits(
    cluster_nodes: List[fx.Node],
    node_set: Set[fx.Node],
    specs: Dict[fx.Node, _NodeSpec],
    anchor_shape: Tuple[Any, ...],
    topo: Dict[fx.Node, int],
    effects: _EffectAnalysis,
) -> Optional[Tuple[int, int, int, int, int, bool]]:
    """Validate cluster convexity, RAW/WAR placement window, reduce stage depth, and HW limits.

    Returns `(place_lo, place_hi, n_in, n_out, n_srfs, is_row_reduce)` where inserting the
    fused kernel right before `cur_nodes[place_hi]` (with `place_lo <= place_hi`) strictly
    preserves all data dependencies AND alias-aware RAW/WAR mutation ordering.
    """
    max_in_topo = -1
    min_out_topo = 1 << 30

    ext_tensor_keys: Set[Tuple[fx.Node, str]] = set()
    ext_input_read_span: Dict[fx.Node, Tuple[int, int]] = {}  # dep -> (first_read_topo, last_read_topo)
    ext_srf_nodes: Set[fx.Node] = set()
    ext_out_nodes: List[fx.Node] = []
    has_2d_anchor_in = False

    # Compute sequential RowReduce stage depth inside the cluster.
    node_stage: Dict[fx.Node, int] = {}
    max_stage = 0

    def record_ext_read(dep: fx.Node, reader_topo: int) -> None:
        if dep in ext_input_read_span:
            lo, hi = ext_input_read_span[dep]
            ext_input_read_span[dep] = (min(lo, reader_topo), max(hi, reader_topo))
        else:
            ext_input_read_span[dep] = (reader_topo, reader_topo)

    for n in cluster_nodes:
        t_idx = topo[n]
        sp = specs[n]
        in_stage = 0
        for op in sp.operands:
            kind = op[0]
            if kind == "tensor":
                dep = op[1]
                if dep in node_set:
                    in_stage = max(in_stage, node_stage[dep])
                else:
                    if topo[dep] > max_in_topo:
                        max_in_topo = topo[dep]
                    dep_v = _node_val(dep)
                    bcast = _classify_bcast(dep_v.shape, anchor_shape)
                    if bcast is None:
                        return None
                    # FP8_143 cannot be RowVec in GaudiRT Codegen.
                    if bcast == "row" and _dtype_code(dep_v.dtype) == "fp8":
                        return None
                    if bcast == "full":
                        has_2d_anchor_in = True
                    ext_tensor_keys.add((dep, bcast))
                    record_ext_read(dep, t_idx)
            elif kind == "split":
                src = op[1]
                if src in node_set:
                    # Do not split an internal cluster output inside the same cluster.
                    return None
                if topo[src] > max_in_topo:
                    max_in_topo = topo[src]
                has_2d_anchor_in = True
                ext_tensor_keys.add((src, "split"))
                record_ext_read(src, t_idx)
            elif kind == "srf":
                snode = op[1]
                if topo[snode] > max_in_topo:
                    max_in_topo = topo[snode]
                ext_srf_nodes.add(snode)

        my_stage = in_stage + sp.reduce_stages
        if my_stage > 2:
            return None
        node_stage[n] = my_stage
        if my_stage > max_stage:
            max_stage = my_stage

        # Check external users.
        # `split_half` is a zero-copy input view: if external users still reference it,
        # the original getitem stays alive outside the cluster without adding an output.
        if sp.op_kind != "split_half":
            has_ext_use = False
            for u in n.users:
                if u not in node_set:
                    has_ext_use = True
                    if topo[u] < min_out_topo:
                        min_out_topo = topo[u]
            if has_ext_use:
                ext_out_nodes.append(n)

    if not ext_out_nodes or not has_2d_anchor_in:
        return None

    # Exact valid insertion window [place_lo, place_hi] for `inserting_before(nodes[pos])`:
    #   - strictly after every external input definition (`pos > max_in_topo`)
    #   - strictly at or before every external user (`pos <= min_out_topo`)
    place_lo = max_in_topo + 1
    place_hi = min_out_topo

    # Enforce alias-aware RAW / WAR ordering against EVERY mutation on any external input's
    # alias equivalence class!
    for dep, (first_r, last_r) in ext_input_read_span.items():
        for m in effects.mutations_of(dep):
            mt = topo.get(m, -1)
            if mt < 0:
                continue
            if first_r < mt < last_r:
                # Cluster reads both pre-mutation and post-mutation versions of `dep`.
                return None
            if mt < first_r:
                # RAW: cluster must execute strictly AFTER `m`.
                place_lo = max(place_lo, mt + 1)
            elif mt > last_r:
                # WAR: cluster must execute strictly BEFORE `m`.
                place_hi = min(place_hi, mt)

    if place_lo > place_hi:
        return None

    # Deduplicate physical input tensors: if a tensor is read in multiple broadcast modes
    # (unlikely), each physical (node, bcast) is an input; enforce HW 16-tensor & 20-SRF caps.
    n_in = len(ext_tensor_keys)
    n_out = len(ext_out_nodes)
    n_srfs = len(ext_srf_nodes)
    if n_in + n_out > 16 or n_srfs > 20:
        return None

    is_row_reduce = max_stage > 0
    if not is_row_reduce:
        # PointwiseBuilder cannot emit row-scalar outputs.
        for o in ext_out_nodes:
            if specs[o].is_row_scalar_out:
                return None

    return (place_lo, place_hi, n_in, n_out, n_srfs, is_row_reduce)


def _lower_cluster_to_kernel(
    cluster_nodes: List[fx.Node],
    node_set: Set[fx.Node],
    specs: Dict[fx.Node, _NodeSpec],
    anchor_shape: Tuple[Any, ...],
    is_row_reduce: bool,
    kernel_name: str,
) -> Tuple[Any, List[fx.Node], List[fx.Node], List[fx.Node]]:
    """Build `_C.CodegenKernel` from a validated convex cluster."""
    # 1. Collect deterministic physical inputs (Full2D / RowVec / ColVec / SplitPair) and SRFs.
    phys_inputs: List[Tuple[fx.Node, str, str]] = []  # (node, dtype, kind)
    phys_idx_map: Dict[Tuple[fx.Node, str], int] = {}
    val_for_input: Dict[Tuple[fx.Node, str, int], int] = {}  # (node, kind, half) -> val_idx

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

    # Assign initial val indices matching C++ add_inputs_and_srfs ordering.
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
    const_cache: Dict[float, int] = {}

    def emit(op: str, a: int = 0, b: int = 0, c: int = 0, imm: float = 0.0) -> int:
        nonlocal next_val
        vid = next_val
        next_val += 1
        ops_ir.append((op, a, b, c, float(imm)))
        return vid

    def emit_const(v: float) -> int:
        fv = float(v)
        # Preserve -0.0 vs +0.0 cleanly via canonical float key.
        if fv in const_cache:
            return const_cache[fv]
        vid = emit("const", imm=fv)
        const_cache[fv] = vid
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

    # 2. Emit IR ops in exact topological order.
    for n in cluster_nodes:
        sp = specs[n]
        ok = sp.op_kind
        if ok == "split_half":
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

    # 3. Collect external outputs (excluding zero-copy split_half view wrappers).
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
    """Greedily partition fusible Gaudi FX ops into convex VLIW `CodegenKernel` clusters."""
    nodes = list(gm.graph.nodes)
    topo: Dict[fx.Node, int] = {n: i for i, n in enumerate(nodes)}
    effects = _EffectAnalysis(gm)

    # Pre-detect zero-copy chunk(2, dim=-1) split halves.
    split_half_map: Dict[fx.Node, Tuple[fx.Node, int, Tuple[Any, ...], str]] = {}
    for n in nodes:
        sh = _detect_split_half(n)
        if sh is not None:
            split_half_map[n] = sh

    # Classify fusible nodes in topological order (allowing row-scalar anchor propagation).
    specs: Dict[fx.Node, _NodeSpec] = {}
    for n in nodes:
        sp = _classify_node(n, split_half_map, specs)
        if sp is not None:
            out_v = _node_val(n)
            if isinstance(out_v, torch.Tensor):
                _propagate_row_scalar_anchor(sp, tuple(out_v.shape), specs)
            specs[n] = sp

    if not specs:
        return (0, 0)

    # Greedy forward convex clustering: merge node `n` into producer cluster(s) sharing the
    # same anchor shape whenever convexity, placement window, mutation safety, and HW caps hold.
    node_to_cluster: Dict[fx.Node, _Cluster] = {}
    clusters: List[_Cluster] = []

    for n in nodes:
        sp = specs.get(n)
        if sp is None:
            continue

        # Gather distinct same-anchor producer clusters feeding `n`.
        cand_clusters: List[_Cluster] = []
        seen_ids: Set[int] = set()
        for op in sp.operands:
            if op[0] == "tensor" and op[1] in node_to_cluster:
                cl = node_to_cluster[op[1]]
                if id(cl) not in seen_ids and _shape_eq(cl.anchor_shape, sp.anchor_shape):
                    seen_ids.add(id(cl))
                    cand_clusters.append(cl)

        # Also check if a sibling split_half from the same source tensor already lives in a cluster.
        if sp.op_kind == "split_half":
            src_node = sp.operands[0][1]
            for cl in clusters:
                if id(cl) not in seen_ids and _shape_eq(cl.anchor_shape, sp.anchor_shape):
                    if any(
                        specs[cn].op_kind == "split_half" and specs[cn].operands[0][1] is src_node
                        for cn in cl.nodes
                    ):
                        seen_ids.add(id(cl))
                        cand_clusters.append(cl)

        merged_cluster: Optional[_Cluster] = None
        if cand_clusters:
            # First try merging all candidate producer clusters + `n` together (handles diamonds
            # like SwiGLU = silu(h0) * h1 or residual + rms_norm cleanly!).
            trial_sets: List[List[_Cluster]] = [cand_clusters]
            if len(cand_clusters) > 1:
                for cl in cand_clusters:
                    trial_sets.append([cl])

            for cl_group in trial_sets:
                combined_set: Set[fx.Node] = {n}
                for cl in cl_group:
                    combined_set.update(cl.node_set)
                combined_nodes = sorted(combined_set, key=lambda x: topo[x])
                chk = _cluster_io_and_limits(
                    combined_nodes, combined_set, specs, sp.anchor_shape, topo, effects
                )
                if chk is not None:
                    new_cl = _Cluster(
                        nodes=combined_nodes,
                        node_set=combined_set,
                        anchor_shape=sp.anchor_shape,
                    )
                    # Replace merged clusters cleanly.
                    old_ids = {id(c) for c in cl_group}
                    clusters = [c for c in clusters if id(c) not in old_ids]
                    clusters.append(new_cl)
                    for cn in combined_nodes:
                        node_to_cluster[cn] = new_cl
                    merged_cluster = new_cl
                    break

        if merged_cluster is None:
            new_cl = _Cluster(nodes=[n], node_set={n}, anchor_shape=sp.anchor_shape)
            clusters.append(new_cl)
            node_to_cluster[n] = new_cl

    # Lower each profitable cluster into `_C.CodegenKernel` and rewrite the FX graph.
    fused_kernels = 0
    nodes_fused = 0
    kernel_idx = 0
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

        # Re-validate after any earlier graph mutations (refresh topo indices, alias effects & operands).
        cur_nodes = list(gm.graph.nodes)
        cur_topo = {nd: i for i, nd in enumerate(cur_nodes)}
        if any(nd not in cur_topo for nd in cl.nodes):
            continue
        ordered = sorted(cl.nodes, key=lambda x: cur_topo[x])
        refresh_cluster_operands(ordered)
        cur_effects = _EffectAnalysis(gm)
        chk = _cluster_io_and_limits(
            ordered, cl.node_set, specs, cl.anchor_shape, cur_topo, cur_effects
        )
        if chk is None:
            continue
        _place_lo, place_hi, _ni, _no, _ns, is_row_reduce = chk

        kname = f"{'rr' if is_row_reduce else 'pw'}_{kernel_idx}_{real_ops}ops"
        try:
            kernel, in_nodes, srf_nodes, out_nodes = _lower_cluster_to_kernel(
                ordered, cl.node_set, specs, cl.anchor_shape, is_row_reduce, kname
            )
        except Exception as exc:
            _COMPILE_STATS["vliw_compile_fallbacks"] += 1
            logger.debug("torch.compile(gaudi): fallback on cluster %s (%s)", kname, exc)
            continue

        # Attach `_CodegenRunner` submodule to GraphModule for standard FX `call_module` & RAII.
        attr_name = f"_gaudi_codegen_{kernel_idx}"
        while hasattr(gm, attr_name):
            kernel_idx += 1
            attr_name = f"_gaudi_codegen_{kernel_idx}"
        gm.add_submodule(attr_name, _CodegenRunner(kernel))
        kernel_idx += 1

        insert_before = cur_nodes[place_hi]
        with gm.graph.inserting_before(insert_before):
            srf_exprs = [
                gm.graph.call_function(float, args=(sn,)) for sn in srf_nodes
            ]
            fused_node = gm.graph.call_module(
                attr_name,
                args=(in_nodes, srf_exprs),
            )
            if len(out_nodes) == 1:
                fused_node.meta["example_value"] = _node_val(out_nodes[0])
                out_nodes[0].replace_all_uses_with(fused_node)
                replaced_map[out_nodes[0]] = fused_node
            else:
                fused_node.meta["example_value"] = tuple(_node_val(o) for o in out_nodes)
                for oi, onode in enumerate(out_nodes):
                    gi = gm.graph.call_function(operator.getitem, args=(fused_node, oi))
                    gi.meta["example_value"] = _node_val(onode)
                    onode.replace_all_uses_with(gi)
                    replaced_map[onode] = gi

        # Erase fused internal nodes that no longer have users (reverse topo order).
        for nd in reversed(ordered):
            if len(nd.users) == 0:
                gm.graph.erase_node(nd)

        fused_kernels += 1
        nodes_fused += real_ops

    _safe_dce(gm)
    return (fused_kernels, nodes_fused)


# ---------------------------------------------------------------------------
# Formal PyTorch Dynamo Backend Registration (`torch.compile(backend="gaudi")`)
# ---------------------------------------------------------------------------

def gaudi_compile_backend(
    gm: fx.GraphModule, example_inputs: List[torch.Tensor]
) -> Callable[..., Any]:
    """Formal `torch.compile(backend="gaudi")` compiler entry point."""
    try:
        # Ensure FakeTensor metadata is populated even when invoked outside Dynamo.
        has_meta = any(
            "example_value" in n.meta or "val" in n.meta
            for n in gm.graph.nodes
            if n.op == "placeholder"
        )
        if not has_meta and example_inputs:
            from torch.fx.passes.fake_tensor_prop import FakeTensorProp

            FakeTensorProp(gm).propagate(*example_inputs)

        copies_elim = _canonicalize_and_dce(gm)
        fused_k, fused_n = _partition_and_lower_codegen(gm)
        gm.graph.lint()
        gm.recompile()
        _COMPILE_STATS["graphs_compiled"] += 1
        _COMPILE_STATS["copies_eliminated"] += copies_elim
        _COMPILE_STATS["fused_kernels"] += fused_k
        _COMPILE_STATS["nodes_fused"] += fused_n
    except Exception as exc:
        logger.warning(
            "torch.compile(backend='gaudi'): optimization pass failed (%s); falling back to FX graph",
            exc,
        )
    return gm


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
            # Already registered (e.g. reload) -> ignore only that exact case.
            if "already registered" not in str(exc).lower():
                raise
    _BACKEND_REGISTERED = True


__all__ = [
    "gaudi_compile_backend",
    "get_compile_stats",
    "register_compile_backend",
    "reset_compile_stats",
]
