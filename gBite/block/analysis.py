"""Shared analysis for Block IR scheduling.

The scheduler needs three facts about a Loop IR kernel:

* the launch iteration domain (the outermost ``Parallel`` of its phases);
* every semantic reduction it contains, with its scope and extent;
* a bridge from Loop IR extents to :mod:`gBite.shape` dimensions so mask
  elision can ask :class:`ShapeEnv` for a proof.

Nothing here chooses a tile, warp count, or staging strategy.  Those are
scheduling decisions made by :mod:`gBite.block.schedule`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Iterator

import torch

from gBite.ir.loop import (
    Assign,
    BinaryOp,
    Call,
    Const,
    If,
    Index,
    Kernel,
    Load,
    LoopVar,
    Parallel,
    Phase,
    Reduce,
    Repeat,
    Select,
    Serial,
    Store,
    UnaryOp,
    Var,
    While,
)
from gBite.shape.env import Dim, ShapeEnv, ShapeError, ShapeExpr, SymDim


class BlockAnalysisError(ValueError):
    """A kernel cannot be analyzed for Block IR scheduling."""


# ---------------------------------------------------------------------------
# Loop / reduction discovery
# ---------------------------------------------------------------------------


def _iter_value_reduces(value: Any) -> Iterator[Reduce]:
    if isinstance(value, Reduce):
        yield value
        yield from _iter_value_reduces(value.value)
        return
    if isinstance(value, BinaryOp):
        yield from _iter_value_reduces(value.left)
        yield from _iter_value_reduces(value.right)
        return
    if isinstance(value, UnaryOp):
        yield from _iter_value_reduces(value.operand)
        return
    if isinstance(value, Select):
        yield from _iter_value_reduces(value.condition)
        yield from _iter_value_reduces(value.if_true)
        yield from _iter_value_reduces(value.if_false)
        return
    if isinstance(value, Load):
        yield from _iter_value_reduces(value.index)
        return
    if isinstance(value, Index):
        for component in value.components:
            yield from _iter_value_reduces(component)
        return
    if isinstance(value, Call):
        for argument in value.args:
            yield from _iter_value_reduces(argument)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_value_reduces(item)


def collect_reductions(items: Iterable[Any]) -> tuple[Reduce, ...]:
    """Return every reduction expression in ``items``, in traversal order."""

    found: list[Reduce] = []
    seen: set[int] = set()

    def add(reduction: Reduce) -> None:
        if id(reduction) not in seen:
            seen.add(id(reduction))
            found.append(reduction)

    def visit(statements: Iterable[Any]) -> None:
        for item in statements:
            if isinstance(item, Phase):
                visit(item.body)
            elif isinstance(item, (Parallel, Serial, Repeat, While)):
                if isinstance(item, Parallel) or isinstance(item, Serial):
                    for loop_var in item.domain:
                        for reduction in _iter_value_reduces(loop_var.extent):
                            add(reduction)
                visit(item.body)
            elif isinstance(item, If):
                for reduction in _iter_value_reduces(item.cond):
                    add(reduction)
                visit(item.then_body)
                visit(item.else_body)
            elif isinstance(item, Assign):
                for reduction in _iter_value_reduces(item.value):
                    add(reduction)
            elif isinstance(item, Store):
                for reduction in _iter_value_reduces(item.index):
                    add(reduction)
                for reduction in _iter_value_reduces(item.value):
                    add(reduction)
            elif isinstance(item, Call):
                for argument in item.args:
                    for reduction in _iter_value_reduces(argument):
                        add(reduction)
            elif isinstance(item, Reduce):
                add(item)
                for reduction in _iter_value_reduces(item.value):
                    add(reduction)

    visit(items)
    return tuple(found)


def collect_parallel_domains(items: Iterable[Any]) -> tuple[tuple[LoopVar, ...], ...]:
    """Collect the outermost ``Parallel`` domain of each phase branch."""

    domains: list[tuple[LoopVar, ...]] = []

    def visit(statements: Iterable[Any]) -> None:
        for item in statements:
            if isinstance(item, Phase):
                visit(item.body)
            elif isinstance(item, Parallel):
                domains.append(item.domain)
                # A nested Parallel is work distribution inside the same
                # launch domain; only the outermost one defines the grid.
            elif isinstance(item, Serial):
                visit(item.body)
            elif isinstance(item, (Repeat, While)):
                visit(item.body)
            elif isinstance(item, If):
                visit(item.then_body)
                visit(item.else_body)

    visit(items)
    return tuple(domains)


def _domain_size(domain: tuple[LoopVar, ...]) -> int | None:
    size = 1
    for loop_var in domain:
        if not isinstance(loop_var.extent, int):
            return None
        size *= int(loop_var.extent)
    return size


def _contraction_axes(kernel: Kernel) -> tuple[str, str] | None:
    """Return the M/N axis names of a dot-schedulable contraction, if any.

    This deliberately avoids :func:`find_contraction`, which calls
    :func:`kernel_domain`; using it here would recurse.
    """

    reductions = collect_reductions(kernel.body)
    if len(reductions) != 1:
        return None
    parts = _contraction_parts(reductions[0])
    if parts is None:
        return None
    _, _, _, m_axis, n_axis = parts
    return m_axis, n_axis


def kernel_domain(kernel: Kernel) -> tuple[LoopVar, ...]:
    """Return the launch domain for ``kernel``.

    Fused kernels normally have one domain shared by all phases.  If sibling
    phases disagree, the largest concrete domain wins; symbolic ties keep the
    first domain so scheduling stays deterministic.  A contraction kernel is
    special: the scheduled domain must be the one that contains the
    contraction's M/N axes, otherwise the dot lowering cannot find its lanes.
    """

    domains = collect_parallel_domains(kernel.body)
    if not domains:
        return ()
    contraction_axes = _contraction_axes(kernel)
    if contraction_axes is not None:
        m_axis, n_axis = contraction_axes
        for domain in domains:
            names = {loop_var.name for loop_var in domain}
            if m_axis in names and n_axis in names:
                return domain
    best = domains[0]
    best_size = _domain_size(best)
    for domain in domains[1:]:
        size = _domain_size(domain)
        if size is not None and (best_size is None or size > best_size):
            best = domain
            best_size = size
    return best


def kernel_rank(kernel: Kernel) -> int:
    return len(kernel_domain(kernel))


# ---------------------------------------------------------------------------
# Contraction discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractionInfo:
    """A matmul-shaped reduction discovered inside a Loop IR kernel.

    A contraction is the canonical ``sum(k) left[m, k] * right[k, n]`` shape
    emitted by ``_lower_contraction``.  It is the only reduction the Triton
    ``tl.dot`` lowering understands; everything else keeps the generic block
    reduction path.
    """

    reduce: Reduce
    left: Load
    right: Load
    k_axis: str
    m_axis: str
    n_axis: str
    m_extent: Any
    n_extent: Any
    k_extent: Any
    batch_axes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "batch_axes", tuple(self.batch_axes))


def _axis_name(value: Any) -> str | None:
    if isinstance(value, Var):
        return value.name
    return None


def _load_components(load: Load) -> tuple[Any, ...]:
    index = load.index
    if isinstance(index, Index):
        return index.components
    if isinstance(index, (tuple, list)):
        return tuple(index)
    return (index,)


def _axis_names(load: Load) -> list[str | None]:
    return [_axis_name(component) for component in _load_components(load)]


def _adjacent_axis(names: list[str | None], k_axis: str) -> str | None:
    """Return the operand axis next to the contraction axis.

    A matmul operand is written as ``(m, k)``/``(k, m)`` or ``(k, n)``/
    ``(n, k)``; the axis next to ``k`` is the output axis.
    """

    for position, name in enumerate(names):
        if name != k_axis:
            continue
        if position > 0:
            return names[position - 1]
        if position + 1 < len(names):
            return names[position + 1]
        return None
    return None


def _contraction_parts(
    reduce: Reduce,
    domain: Iterable[LoopVar] | None = None,
) -> tuple[Load, Load, str, str, str] | None:
    """Return ``(left, right, k, m, n)`` for a matmul-shaped reduce.

    When ``domain`` is available, the canonical launch order ``batch..., m, n``
    identifies the output axes.  That matters for fused operand layouts: a
    multi-head score matmul can load ``(batch, m, head, k)`` and
    ``(batch, n, head, k)`` after its operand transposes are inlined, so the
    contraction axis is no longer adjacent to ``m``/``n``.  Without a domain
    (the fusion gate), the output axes are inferred from the operands instead.
    """

    if reduce.op != "sum" or reduce.scope != "block":
        return None
    value = reduce.value
    if not isinstance(value, BinaryOp) or value.op != "mul":
        return None
    left, right = value.left, value.right
    if not isinstance(left, Load) or not isinstance(right, Load):
        return None
    axes = reduce.axes
    if len(axes) != 1 or not isinstance(axes[0], LoopVar):
        return None
    k_axis = axes[0].name
    left_names = _axis_names(left)
    right_names = _axis_names(right)
    if len(left_names) < 2 or len(right_names) < 2:
        return None
    if k_axis not in left_names or k_axis not in right_names:
        return None

    if domain is not None:
        axes_by_name = list(domain)
        if len(axes_by_name) >= 2:
            m_axis = axes_by_name[-2].name
            n_axis = axes_by_name[-1].name
            if (
                not m_axis
                or not n_axis
                or m_axis == n_axis
                or k_axis in (m_axis, n_axis)
            ):
                return None
            # ``m`` must index the left operand and ``n`` the right one.  A
            # true contraction never has the output axis on the wrong side.
            if m_axis not in left_names or n_axis not in right_names:
                return None
            if m_axis in right_names or n_axis in left_names:
                return None
            return left, right, k_axis, m_axis, n_axis

    # Domain-free shape check used by fusion.  The operand axes that are not
    # shared are the two output axes; if broadcasting leaves more than one
    # candidate per side, fall back to the axis adjacent to ``k``.
    left_only = {
        name for name in left_names if name and name != k_axis
    } - {name for name in right_names if name}
    right_only = {
        name for name in right_names if name and name != k_axis
    } - {name for name in left_names if name}
    if len(left_only) == 1 and len(right_only) == 1:
        return left, right, k_axis, left_only.pop(), right_only.pop()

    m_axis = _adjacent_axis(left_names, k_axis)
    n_axis = _adjacent_axis(right_names, k_axis)
    if m_axis is None or n_axis is None or m_axis == n_axis:
        return None
    return left, right, k_axis, m_axis, n_axis


def is_contraction_reduce(reduce: Reduce) -> bool:
    """True when ``reduce`` is the canonical matmul contraction shape."""

    return _contraction_parts(reduce) is not None


def find_contractions(kernel: Kernel) -> tuple[ContractionInfo, ...]:
    """Return every contraction-shaped reduction in ``kernel``."""

    domain = kernel_domain(kernel)
    extents = {axis.name: axis.extent for axis in domain}
    found: list[ContractionInfo] = []
    for reduce in collect_reductions(kernel.body):
        parts = _contraction_parts(reduce, domain)
        if parts is None:
            continue
        left, right, k_axis, m_axis, n_axis = parts
        k_extent = reduce.extent
        if k_extent is None:
            for axis in reduce.axes:
                if isinstance(axis, LoopVar):
                    k_extent = axis.extent
        found.append(
            ContractionInfo(
                reduce=reduce,
                left=left,
                right=right,
                k_axis=k_axis,
                m_axis=m_axis,
                n_axis=n_axis,
                m_extent=extents.get(m_axis),
                n_extent=extents.get(n_axis),
                k_extent=k_extent,
                batch_axes=tuple(
                    axis.name
                    for axis in domain
                    if axis.name not in (m_axis, n_axis)
                ),
            )
        )
    return tuple(found)


def find_contraction(kernel: Kernel) -> ContractionInfo | None:
    """Return the kernel's single contraction, or ``None``.

    A kernel is dot-schedulable only when its *only* semantic reduction is the
    contraction.  Epilogue reductions would need a different schedule and are
    rejected here so they take the generic block-reduction path.
    """

    reductions = collect_reductions(kernel.body)
    if len(reductions) != 1:
        return None
    contractions = find_contractions(kernel)
    if len(contractions) != 1:
        return None
    info = contractions[0]
    domain = kernel_domain(kernel)
    # The dot lowering assumes the canonical ``batch..., m, n`` output order
    # emitted by loop formation.  Anything else keeps the generic reduction.
    if len(domain) < 2:
        return None
    if domain[-2].name != info.m_axis or domain[-1].name != info.n_axis:
        return None
    return info


def kernel_phase_names(kernel: Kernel) -> tuple[str, ...]:
    names: list[str] = []

    def visit(statements: Iterable[Any]) -> None:
        for item in statements:
            if isinstance(item, Phase):
                names.append(item.name)
                visit(item.body)
            elif isinstance(item, (Repeat, While)):
                visit(item.body)
            elif isinstance(item, If):
                visit(item.then_body)
                visit(item.else_body)

    visit(kernel.body)
    return tuple(names)


# ---------------------------------------------------------------------------
# Dtype helpers
# ---------------------------------------------------------------------------


def dtype_size(dtype: Any) -> int:
    if dtype is None:
        return 4
    try:
        return int(torch.empty(0, dtype=dtype).element_size())
    except Exception:
        return 4


def kernel_element_bytes(kernel: Kernel) -> int:
    sizes = [4]
    for buffer in (
        list(kernel.inputs)
        + list(kernel.outputs)
        + list(kernel.workspaces)
    ):
        sizes.append(dtype_size(buffer.dtype))
    return max(sizes)


def kernel_output_dtype(kernel: Kernel) -> Any:
    if kernel.outputs:
        return kernel.outputs[0].dtype
    if kernel.workspaces:
        return kernel.workspaces[0].dtype
    if kernel.inputs:
        return kernel.inputs[0].dtype
    return torch.float32


# ---------------------------------------------------------------------------
# Loop extents -> ShapeEnv dimensions
# ---------------------------------------------------------------------------


def dim_text(dim: Any) -> str:
    if isinstance(dim, bool):
        return str(int(dim))
    if isinstance(dim, int):
        return str(dim)
    if isinstance(dim, SymDim):
        return dim.name
    if isinstance(dim, ShapeExpr):
        return repr(dim)
    return repr(dim)


def dim_data(dim: Any) -> Any:
    if isinstance(dim, bool):
        return int(dim)
    if isinstance(dim, int):
        return dim
    if isinstance(dim, SymDim):
        return {"symbol": dim.name, "id": dim.id}
    if isinstance(dim, ShapeExpr):
        return {"op": dim.op, "args": [dim_data(arg) for arg in dim.args]}
    return repr(dim)


class DimBridge:
    """Translate Loop IR extent expressions into ShapeEnv dimensions."""

    def __init__(self, env: ShapeEnv | None = None) -> None:
        self.env = env if env is not None else ShapeEnv()
        self._by_name: dict[str, SymDim] = {
            symbol.name: symbol for symbol in self.env.symbols
        }

    def symbol(self, name: str) -> SymDim:
        existing = self._by_name.get(name)
        if existing is not None:
            return existing
        symbol = self.env.symbol(name)
        self._by_name[name] = symbol
        return symbol

    def to_dim(self, value: Any) -> Dim:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, Const):
            return self.to_dim(value.value)
        if isinstance(value, Var):
            return self.symbol(value.name)
        if isinstance(value, (SymDim, ShapeExpr)):
            return value
        if isinstance(value, BinaryOp):
            left = self.to_dim(value.left)
            right = self.to_dim(value.right)
            if value.op in {"add", "sub", "mul", "floordiv", "mod", "pow"}:
                return ShapeExpr(value.op, (left, right))
            raise BlockAnalysisError(
                f"Unsupported extent operator {value.op!r} in Block IR"
            )
        if isinstance(value, UnaryOp):
            if value.op == "neg":
                return ShapeExpr("neg", (self.to_dim(value.operand),))
            raise BlockAnalysisError(
                f"Unsupported extent unary operator {value.op!r} in Block IR"
            )
        raise BlockAnalysisError(
            f"Cannot convert Loop IR extent {value!r} to a shape dimension"
        )

    def product(self, values: Iterable[Any]) -> Dim:
        result: Dim = 1
        for value in values:
            dim = self.to_dim(value)
            if isinstance(result, int) and isinstance(dim, int):
                result = result * dim
            else:
                result = self.env.simplify(ShapeExpr("mul", (result, dim)))
        return result

    def is_divisible(self, dim: Dim, factor: int) -> bool:
        if not isinstance(factor, int) or factor <= 0:
            raise BlockAnalysisError(
                f"Divisibility factor must be a positive int, got {factor!r}"
            )
        try:
            return self.env.is_divisible(dim, factor)
        except ShapeError:
            return False

    def ceil_div(self, dim: Dim, factor: int) -> Dim:
        if not isinstance(factor, int) or factor <= 0:
            raise BlockAnalysisError(
                f"Tile factor must be a positive int, got {factor!r}"
            )
        if isinstance(dim, int):
            return (dim + factor - 1) // factor
        if self.is_divisible(dim, factor):
            return ShapeExpr("floordiv", (dim, factor))
        return ShapeExpr(
            "floordiv", (ShapeExpr("add", (dim, factor - 1)), factor)
        )


__all__ = [
    "BlockAnalysisError",
    "ContractionInfo",
    "DimBridge",
    "collect_parallel_domains",
    "collect_reductions",
    "dim_data",
    "dim_text",
    "dtype_size",
    "find_contraction",
    "find_contractions",
    "is_contraction_reduce",
    "kernel_domain",
    "kernel_element_bytes",
    "kernel_output_dtype",
    "kernel_phase_names",
    "kernel_rank",
]
