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


def kernel_domain(kernel: Kernel) -> tuple[LoopVar, ...]:
    """Return the launch domain for ``kernel``.

    Fused kernels normally have one domain shared by all phases.  If sibling
    phases disagree, the largest concrete domain wins; symbolic ties keep the
    first domain so scheduling stays deterministic.
    """

    domains = collect_parallel_domains(kernel.body)
    if not domains:
        return ()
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
    "DimBridge",
    "collect_parallel_domains",
    "collect_reductions",
    "dim_data",
    "dim_text",
    "dtype_size",
    "kernel_domain",
    "kernel_element_bytes",
    "kernel_output_dtype",
    "kernel_phase_names",
    "kernel_rank",
]
