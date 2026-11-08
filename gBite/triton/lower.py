"""Block IR -> Triton Blocked IR lowering.

The lowering is deliberately mechanical: it turns a scheduled Loop IR kernel
into a small expression/statement program whose only vocabulary is the Triton
Blocked IR defined in :mod:`gBite.triton.program`.  It never imports Triton.

The first stage covers the pointwise and reduction shapes produced by the
current fission corpus.  A kernel may contain several phases; each phase is
lowered into the same program body in order.  Reductions are lowered as a
block-shaped value followed by a Triton block reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import torch

from gBite.block import BlockIR
from gBite.block.analysis import dim_text
from gBite.ir.loop import (
    Alloc,
    Assign,
    Barrier,
    BinaryOp,
    Call,
    Const as LoopConst,
    If as LoopIf,
    Index,
    Kernel,
    Load as LoopLoad,
    LoopVar,
    Parallel,
    Phase,
    Reduce as LoopReduce,
    Repeat,
    Select,
    Serial,
    Store as LoopStore,
    UnaryOp,
    Var as LoopVarRef,
    While,
)
from gBite.shape import ShapeExpr, SymDim

from .program import (
    Arange,
    Binary,
    Broadcast,
    Cast,
    Const,
    ConstexprSpec,
    ExpandDims,
    If,
    KernelManifest,
    Let,
    Load,
    NumPrograms,
    ProgramId,
    Range,
    Reduce,
    Reshape,
    StaticRange,
    Store,
    TritonIRError,
    TritonKernel,
    TritonParam,
    Unary,
    Var,
    Where,
    shape_of,
)


class TritonLoweringError(RuntimeError):
    """A Loop IR kernel cannot be expressed in Triton Blocked IR."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _product(values: Iterable[Any]) -> Any:
    result: Any = 1
    for value in values:
        result = _mul(result, value)
    return result


def _mul(left: Any, right: Any) -> Any:
    if left == 1:
        return right
    if right == 1:
        return left
    if left == 0 or right == 0:
        return 0
    return Binary("mul", left, right)


def _add(left: Any, right: Any) -> Any:
    if left == 0:
        return right
    if right == 0:
        return left
    return Binary("add", left, right)


def _next_power_of_two(value: int) -> int:
    if value <= 0:
        raise TritonLoweringError(f"Block size must be positive, got {value!r}")
    return 1 << (int(value) - 1).bit_length()


def _sanitize(name: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character == "_" else "_"
        for character in str(name)
    )
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"v_{cleaned}"
    return cleaned


def _unique(name: str, used: set[str]) -> str:
    candidate = name
    index = 1
    while candidate in used:
        candidate = f"{name}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _dim_expr(dim: Any) -> Any:
    """Convert a shape dimension to a Triton Blocked IR expression."""

    if isinstance(dim, bool):
        return Const(int(dim))
    if isinstance(dim, int):
        return Const(dim)
    if isinstance(dim, str):
        return Var(dim)
    if isinstance(dim, LoopVarRef):
        return Var(dim.name)
    if isinstance(dim, LoopConst):
        return Const(dim.value)
    if isinstance(dim, BinaryOp):
        return Binary(
            dim.op,
            _dim_expr(dim.left),
            _dim_expr(dim.right),
        )
    if isinstance(dim, UnaryOp):
        return Unary(dim.op, _dim_expr(dim.operand))
    if isinstance(dim, SymDim):
        return Var(dim.name)
    if isinstance(dim, ShapeExpr):
        args = [_dim_expr(arg) for arg in dim.args]
        op = dim.op
        if op == "neg" and len(args) == 1:
            return Unary("neg", args[0])
        if op in {"add", "sub", "mul", "floordiv", "mod", "pow"} and len(args) == 2:
            return Binary(op, args[0], args[1])
        if op in {"min", "max"} and len(args) >= 2:
            result = args[0]
            for argument in args[1:]:
                result = Binary(op, result, argument)
            return result
        raise TritonLoweringError(f"Unsupported shape expression {dim!r}")
    if isinstance(dim, (Const, Var, Binary, Unary, NumPrograms, ProgramId)):
        return dim
    raise TritonLoweringError(f"Cannot lower dimension {dim!r}")


def _dim_names(dim: Any, found: list[str]) -> None:
    if isinstance(dim, str):
        if dim not in found:
            found.append(dim)
        return
    if isinstance(dim, LoopVarRef):
        if dim.name not in found:
            found.append(dim.name)
        return
    if isinstance(dim, LoopConst):
        return
    if isinstance(dim, BinaryOp):
        _dim_names(dim.left, found)
        _dim_names(dim.right, found)
        return
    if isinstance(dim, UnaryOp):
        _dim_names(dim.operand, found)
        return
    if isinstance(dim, SymDim):
        if dim.name not in found:
            found.append(dim.name)
        return
    if isinstance(dim, ShapeExpr):
        for argument in dim.args:
            _dim_names(argument, found)


def _shape_names(shape: Iterable[Any], found: list[str]) -> None:
    for dim in shape:
        _dim_names(dim, found)


def _iter_kernel_expressions(items: Iterable[Any]):
    for item in items:
        if isinstance(item, Phase):
            yield from _iter_kernel_expressions(item.body)
        elif isinstance(item, (Parallel, Serial, Repeat, While)):
            yield from _iter_kernel_expressions(item.body)
        elif isinstance(item, LoopIf):
            yield item.cond
            yield from _iter_kernel_expressions(item.then_body)
            yield from _iter_kernel_expressions(item.else_body)
        elif isinstance(item, Assign):
            yield item.value
        elif isinstance(item, LoopStore):
            yield item.index
            yield item.value
        elif isinstance(item, Call):
            yield from item.args
        else:
            yield item


def _iter_value_expressions(value: Any):
    yield value
    if isinstance(value, LoopLoad):
        yield from _iter_value_expressions(value.index)
    elif isinstance(value, BinaryOp):
        yield from _iter_value_expressions(value.left)
        yield from _iter_value_expressions(value.right)
    elif isinstance(value, UnaryOp):
        yield from _iter_value_expressions(value.operand)
    elif isinstance(value, Select):
        yield from _iter_value_expressions(value.condition)
        yield from _iter_value_expressions(value.if_true)
        yield from _iter_value_expressions(value.if_false)
    elif isinstance(value, LoopReduce):
        if value.value is not None:
            yield from _iter_value_expressions(value.value)
    elif isinstance(value, Index):
        for component in value.components:
            yield from _iter_value_expressions(component)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_value_expressions(item)


def _iter_loop_vars(items: Iterable[Any]):
    for item in items:
        if isinstance(item, Phase):
            yield from _iter_loop_vars(item.body)
        elif isinstance(item, (Parallel, Serial)):
            yield from item.domain
            yield from _iter_loop_vars(item.body)
        elif isinstance(item, (Repeat, While)):
            yield from _iter_loop_vars(item.body)
        elif isinstance(item, LoopIf):
            yield from _iter_loop_vars(item.then_body)
            yield from _iter_loop_vars(item.else_body)


def _iter_reduction_axes(items: Iterable[Any]):
    """Yield the reduction axis loop variables declared anywhere in ``items``."""

    for expression in _iter_kernel_expressions(items):
        for value in _iter_value_expressions(expression):
            if isinstance(value, LoopReduce):
                for axis in value.axes:
                    if isinstance(axis, LoopVar):
                        yield axis


def _reduction_axis_names(items: Iterable[Any]) -> set[str]:
    names: set[str] = set()
    for expression in _iter_kernel_expressions(items):
        for value in _iter_value_expressions(expression):
            if isinstance(value, LoopReduce):
                for axis in value.axes:
                    names.add(
                        axis.name if isinstance(axis, LoopVar) else str(axis)
                    )
    return names


def _assignment_targets(items: Iterable[Any]) -> set[str]:
    targets: set[str] = set()

    def visit(statements: Iterable[Any]) -> None:
        for item in statements:
            if isinstance(item, Phase):
                visit(item.body)
            elif isinstance(item, (Parallel, Serial, Repeat, While)):
                visit(item.body)
            elif isinstance(item, LoopIf):
                visit(item.then_body)
                visit(item.else_body)
            elif isinstance(item, Assign):
                targets.add(_sanitize(item.target))

    visit(items)
    return targets


def _value_shape(value: Any) -> tuple[Any, ...]:
    try:
        return tuple(shape_of(value))
    except TritonIRError:
        return ()


def _broadcastable_to(shape: tuple[Any, ...], target: tuple[Any, ...]) -> bool:
    if not shape:
        return True
    if len(shape) > len(target):
        return False
    padded = (1,) * (len(target) - len(shape)) + shape
    return all(
        source == 1 or source == destination
        for source, destination in zip(padded, target)
    )


def _broadcast_to(value: Any, target: tuple[Any, ...]) -> Any:
    """Return ``value`` broadcast to ``target`` using explicit IR nodes."""

    current = _value_shape(value)
    if current == target:
        return value
    if not current:
        return Broadcast(value, target)
    if len(current) > len(target):
        raise TritonLoweringError(
            f"Cannot broadcast shape {current!r} to {target!r}"
        )
    padded = (1,) * (len(target) - len(current)) + current
    for source, destination in zip(padded, target):
        if source not in (1, destination):
            raise TritonLoweringError(
                f"Cannot broadcast shape {current!r} to {target!r}"
            )
    return Broadcast(value, target)


def _expand_to_rank(value: Any, rank: int) -> Any:
    shape = _value_shape(value)
    if not shape:
        return value
    result = value
    for _ in range(rank - len(shape)):
        result = ExpandDims(result, len(_value_shape(result)))
    return result


# ---------------------------------------------------------------------------
# Lane information
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LaneInfo:
    var_map: Mapping[str, Any]
    shape: tuple[Any, ...]
    mask: Any
    flattened: bool


@dataclass(frozen=True)
class _LoadMask:
    """Mask selection for loads inside a reduction.

    ``output_mask`` masks lanes outside the output tile; ``full_mask`` also
    masks reduction lanes outside the semantic reduction extent.  A load that
    does not depend on the reduction axis must use the smaller mask so its
    pointer and mask shapes agree.
    """

    output_mask: Any
    full_mask: Any
    output_rank: int


def _predicate_axes(block: BlockIR) -> set[int]:
    return {
        int(predicate.program_axis)
        for predicate in block.mask.predicates
    }


def _build_lane_info(block: BlockIR) -> _LaneInfo:
    domain = block.domain
    rank = len(domain)
    if rank == 0:
        return _LaneInfo({}, (), None, False)

    flattened = bool(block.attrs.get("flattened")) or (
        len(block.tile) == 1 and rank != 1
    )

    if flattened:
        tile = int(block.tile[0])
        block_size = _next_power_of_two(tile)
        pid = ProgramId(0)
        lane = _add(_mul(pid, tile), Arange(0, block_size))
        needed = block_size != tile or block.mask.needed
        mask = (
            Binary("lt", lane, _dim_expr(block.extent)) if needed else None
        )
        extents = [axis.extent for axis in domain]
        var_map: dict[str, Any] = {}
        for axis_index, axis in enumerate(domain):
            stride = _product(
                [_dim_expr(extent) for extent in extents[axis_index + 1 :]]
            )
            index = lane
            if stride != 1:
                index = Binary("floordiv", index, stride)
            index = Binary("mod", index, _dim_expr(axis.extent))
            var_map[axis.name] = index
        return _LaneInfo(var_map, (block_size,), mask, True)

    block_shape: list[int] = []
    var_map = {}
    masks: list[Any] = []
    predicate_axes = _predicate_axes(block)
    for axis_index, axis in enumerate(domain):
        tile = int(block.tile[axis_index])
        block_size = _next_power_of_two(tile)
        block_shape.append(block_size)
        pid = ProgramId(axis_index)
        lane = _add(_mul(pid, tile), Arange(0, block_size))
        shape = (1,) * rank
        shape = shape[:axis_index] + (block_size,) + shape[axis_index + 1 :]
        if rank == 1:
            var_map[axis.name] = lane
        else:
            var_map[axis.name] = Reshape(lane, shape)
        needed = (
            block_size != tile
            or axis_index in predicate_axes
            or (block.mask.needed and axis_index in predicate_axes)
        )
        if needed:
            axis_mask = Binary("lt", lane, _dim_expr(axis.extent))
            if rank == 1:
                masks.append(axis_mask)
            else:
                masks.append(Reshape(axis_mask, shape))

    mask: Any = None
    for item in masks:
        mask = item if mask is None else Binary("and", mask, item)
    return _LaneInfo(var_map, tuple(block_shape), mask, False)


# ---------------------------------------------------------------------------
# Lowerer
# ---------------------------------------------------------------------------


class TritonLowerer:
    """Lower one ``(Kernel, BlockIR)`` pair to a Triton Blocked IR kernel."""

    def __init__(
        self,
        kernel: Kernel,
        block: BlockIR,
        shape_env: Any = None,
        *,
        source_name: str | None = None,
    ) -> None:
        if not isinstance(kernel, Kernel):
            raise TritonLoweringError(
                f"Expected a Loop IR Kernel, got {type(kernel).__name__}"
            )
        if not isinstance(block, BlockIR):
            raise TritonLoweringError(
                f"Expected a BlockIR, got {type(block).__name__}"
            )
        if block.kernel != kernel.name:
            raise TritonLoweringError(
                f"Block IR kernel {block.kernel!r} does not match "
                f"Loop IR kernel {kernel.name!r}"
            )
        self.kernel = kernel
        self.block = block
        self.shape_env = shape_env
        self.source_name = source_name or _sanitize(kernel.name)

        self._symbols: list[str] = []
        self._symbol_set: set[str] = set()
        self._loop_extents: dict[str, Any] = {}
        self._lane = _LaneInfo({}, (), None, False)
        self._body: list[Any] = []
        self._constexprs: dict[str, int] = {}
        self._emitted_locals: set[str] = set()

    # -- public entry ---------------------------------------------------
    def lower(self) -> TritonKernel:
        self.block.verify()
        self._collect_symbols()
        self._collect_loop_extents()
        self._lane = _build_lane_info(self.block)
        self._collect_block_constexprs()

        body = self._lower_items(self.kernel.body, dict(self._lane.var_map), {})
        manifest = self._build_manifest()
        attrs = {
            "block": self.block.to_dict(),
            "flattened": self._lane.flattened,
            "mask": self._lane.mask is not None,
        }
        return TritonKernel(
            name=self.kernel.name,
            manifest=manifest,
            body=tuple(body),
            attrs=attrs,
        )

    # -- collection -----------------------------------------------------
    def _add_symbol(self, name: str) -> None:
        if name and name not in self._symbol_set:
            self._symbol_set.add(name)
            self._symbols.append(name)

    def _local(self, name: str) -> str:
        """Return a generated local name that cannot shadow a kernel arg."""

        candidate = _sanitize(name)
        if candidate in self._symbol_set or candidate in self._emitted_locals:
            candidate = _unique(
                candidate, set(self._emitted_locals) | self._symbol_set
            )
        self._emitted_locals.add(candidate)
        return candidate

    def _collect_symbols(self) -> None:
        for buffer in (
            list(self.kernel.inputs)
            + list(self.kernel.outputs)
            + list(self.kernel.workspaces)
        ):
            _shape_names(buffer.shape, self._symbols)
        for axis in self.block.domain:
            _dim_names(axis.extent, self._symbols)
        _dim_names(self.block.extent, self._symbols)
        for grid_dim in self.block.grid:
            _dim_names(grid_dim, self._symbols)
        for predicate in self.block.mask.predicates:
            _dim_names(predicate.bound, self._symbols)
        for spec in self.block.reduction.specs:
            _dim_names(spec.extent, self._symbols)
        _dim_names(self.block.reduction.output_extent, self._symbols)
        _dim_names(self.block.reduction.reduce_extent, self._symbols)

        bound = {
            loop_var.name for loop_var in _iter_loop_vars(self.kernel.body)
        }
        bound.update(_assignment_targets(self.kernel.body))
        bound.update(_reduction_axis_names(self.kernel.body))
        for expression in _iter_kernel_expressions(self.kernel.body):
            for item in _iter_value_expressions(expression):
                if isinstance(item, LoopVarRef) and item.name not in bound:
                    self._add_symbol(item.name)

        # Keep insertion order while removing duplicates that may have been
        # introduced by the direct appends above.
        self._symbols = list(dict.fromkeys(self._symbols))
        self._symbol_set = set(self._symbols)

    def _collect_loop_extents(self) -> None:
        for loop_var in _iter_loop_vars(self.kernel.body):
            if loop_var.extent is not None:
                self._loop_extents[loop_var.name] = loop_var.extent
        for loop_var in _iter_reduction_axes(self.kernel.body):
            if loop_var.extent is not None:
                self._loop_extents.setdefault(
                    loop_var.name, loop_var.extent
                )

    def _collect_block_constexprs(self) -> None:
        if self._lane.flattened or len(self._lane.shape) <= 1:
            if self._lane.shape:
                self._constexprs["BLOCK"] = int(self._lane.shape[0])
        else:
            for index, extent in enumerate(self._lane.shape):
                self._constexprs[f"BLOCK_{index}"] = int(extent)
        for spec in self.block.reduction.specs:
            extent = spec.extent
            if isinstance(extent, int):
                name = "BLOCK_R" if "BLOCK_R" not in self._constexprs else (
                    f"BLOCK_R_{len(self._constexprs)}"
                )
                self._constexprs[name] = _next_power_of_two(extent)

    # -- manifest -------------------------------------------------------
    def _build_manifest(self) -> KernelManifest:
        used: set[str] = {
            self.source_name,
            "torch",
            "triton",
            "tl",
        }
        used.update(self._emitted_locals)
        tensor_args: list[TritonParam] = []
        seen_buffers: set[str] = set()
        for buffer in (
            list(self.kernel.inputs)
            + list(self.kernel.outputs)
            + list(self.kernel.workspaces)
        ):
            if buffer.name in seen_buffers:
                continue
            seen_buffers.add(buffer.name)
            param_name = _unique(f"{_sanitize(buffer.name)}_ptr", used)
            tensor_args.append(
                TritonParam(
                    name=buffer.name,
                    param_name=param_name,
                    kind="tensor",
                    dtype=buffer.dtype,
                    role=buffer.role,
                    binding_path=buffer.binding_path,
                )
            )

        scalar_args: list[TritonParam] = []
        for name in self._symbols:
            param_name = _unique(_sanitize(name), used)
            scalar_args.append(
                TritonParam(
                    name=name,
                    param_name=param_name,
                    kind="scalar",
                    dtype=torch.int64,
                    role="shape",
                )
            )

        constexprs: list[ConstexprSpec] = []
        for name, value in self._constexprs.items():
            param_name = _unique(_sanitize(name), used)
            constexprs.append(
                ConstexprSpec(name=name, param_name=param_name, value=value)
            )

        grid = tuple(self.block.grid)
        return KernelManifest(
            name=self.kernel.name,
            tensor_args=tuple(tensor_args),
            scalar_args=tuple(scalar_args),
            constexprs=tuple(constexprs),
            grid=grid,
            num_warps=self.block.warps,
            num_stages=max(1, int(self.block.config.num_stages)),
            source_name=self.source_name,
            shape_params=tuple(self._symbols),
            workspaces=tuple(buffer.name for buffer in self.kernel.workspaces),
        )

    # -- statements -----------------------------------------------------
    def _lower_items(
        self,
        items: Iterable[Any],
        env: dict[str, Any],
        env_shapes: dict[str, tuple[Any, ...]],
    ) -> list[Any]:
        result: list[Any] = []
        for item in items:
            result.extend(self._lower_statement(item, env, env_shapes))
        return result

    def _lower_statement(
        self,
        item: Any,
        env: dict[str, Any],
        env_shapes: dict[str, tuple[Any, ...]],
    ) -> list[Any]:
        if isinstance(item, Phase):
            return self._lower_items(
                item.body, dict(env), dict(env_shapes)
            )

        if isinstance(item, Parallel):
            local = dict(env)
            local_shapes = dict(env_shapes)
            for loop_var in item.domain:
                if loop_var.name in self._lane.var_map:
                    value = self._lane.var_map[loop_var.name]
                elif loop_var.extent == 1:
                    value = Const(0)
                else:
                    raise TritonLoweringError(
                        f"Loop variable {loop_var.name!r} is not part of the "
                        f"scheduled domain {[axis.name for axis in self.block.domain]!r}"
                    )
                local[loop_var.name] = value
                local_shapes[loop_var.name] = _value_shape(value)
            return self._lower_items(item.body, local, local_shapes)

        if isinstance(item, Serial):
            local = dict(env)
            local_shapes = dict(env_shapes)
            var_name = self._local(
                item.domain[0].name if item.domain else "s"
            )
            for loop_var in item.domain:
                local[loop_var.name] = Var(var_name)
                local_shapes[loop_var.name] = ()
            body = self._lower_items(item.body, local, local_shapes)
            return [
                Range(
                    var=var_name,
                    start=Const(0),
                    end=_dim_expr(item.domain[0].extent)
                    if item.domain
                    else Const(0),
                    step=Const(1),
                    body=tuple(body),
                )
            ]

        if isinstance(item, Repeat):
            var_name = self._local("repeat")
            local = dict(env)
            local[var_name] = Var(var_name)
            body = self._lower_items(item.body, local, dict(env_shapes))
            return [
                Range(
                    var=var_name,
                    start=Const(0),
                    end=_dim_expr(item.count),
                    step=Const(1),
                    body=tuple(body),
                )
            ]

        if isinstance(item, While):
            raise TritonLoweringError(
                f"While loops are not supported in Triton Blocked IR "
                f"(kernel {self.kernel.name!r})"
            )

        if isinstance(item, LoopIf):
            condition = self._expr(
                item.cond,
                env,
                env_shapes,
                mask=None,
                load_mask=None,
            )
            then_body = self._lower_items(
                item.then_body, dict(env), dict(env_shapes)
            )
            else_body = self._lower_items(
                item.else_body, dict(env), dict(env_shapes)
            )
            return [If(condition, tuple(then_body), tuple(else_body))]

        if isinstance(item, Assign):
            value = self._expr(
                item.value,
                env,
                env_shapes,
                mask=self._lane.mask,
                load_mask=self._lane.mask,
            )
            emitted = self._local(item.target)
            value_shape = _value_shape(value)
            env[item.target] = Var(emitted, shape=value_shape)
            env_shapes[item.target] = value_shape
            return [Let(emitted, value)]

        if isinstance(item, LoopStore):
            offset = self._index(item.buffer, item.index, env, env_shapes)
            value = self._expr(
                item.value,
                env,
                env_shapes,
                mask=self._lane.mask,
                load_mask=self._lane.mask,
            )
            return [
                Store(
                    buffer=item.buffer_name,
                    offset=offset,
                    value=value,
                    mask=self._lane.mask,
                )
            ]

        if isinstance(item, Barrier):
            raise TritonLoweringError(
                "Barrier statements require a cooperative launch and are not "
                "part of the first Triton stage"
            )

        if isinstance(item, Alloc):
            raise TritonLoweringError(
                f"Alloc statement {item!r} is not supported by Triton lowering"
            )

        if isinstance(item, Call):
            raise TritonLoweringError(
                f"Call statement {item.name!r} is not supported by Triton lowering"
            )

        raise TritonLoweringError(f"Unsupported Loop IR statement {item!r}")

    # -- expressions ----------------------------------------------------
    def _expr(
        self,
        value: Any,
        env: Mapping[str, Any],
        env_shapes: Mapping[str, tuple[Any, ...]],
        *,
        mask: Any,
        load_mask: Any = None,
        load_context: _LoadMask | None = None,
        reduction_op: str | None = None,
    ) -> Any:
        if isinstance(value, LoopVarRef):
            if value.name in env:
                return env[value.name]
            if value.name in self._symbol_set:
                return Var(value.name)
            self._add_symbol(value.name)
            return Var(value.name)

        if isinstance(value, LoopConst):
            return Const(value.value)

        if isinstance(value, (int, float, bool)):
            return Const(value)

        if isinstance(value, LoopLoad):
            offset = self._index(value.buffer, value.index, env, env_shapes)
            other = None
            if reduction_op is not None:
                other = _reduction_identity(reduction_op)
            effective_mask = load_mask
            if load_context is not None:
                offset_shape = _value_shape(offset)
                trailing = offset_shape[load_context.output_rank :]
                if trailing and any(dim != 1 for dim in trailing):
                    effective_mask = load_context.full_mask
                else:
                    effective_mask = load_context.output_mask
            if effective_mask is not None:
                offset_shape = _value_shape(offset)
                mask_shape = _value_shape(effective_mask)
                if offset_shape != mask_shape:
                    if not offset_shape:
                        # A scalar load is always in bounds for a scalar
                        # buffer.  Load it once and broadcast the value.
                        loaded = Load(
                            buffer=value.buffer_name,
                            offset=offset,
                            mask=None,
                            other=None,
                        )
                        return (
                            Broadcast(loaded, mask_shape)
                            if mask_shape
                            else loaded
                        )
                    if _broadcastable_to(offset_shape, mask_shape):
                        offset = Broadcast(offset, mask_shape)
                    elif _broadcastable_to(mask_shape, offset_shape):
                        effective_mask = Broadcast(effective_mask, offset_shape)
            return Load(
                buffer=value.buffer_name,
                offset=offset,
                mask=effective_mask,
                other=other,
            )

        if isinstance(value, LoopReduce):
            return self._lower_reduce(value, env, env_shapes, mask)

        if isinstance(value, BinaryOp):
            left = self._expr(
                value.left,
                env,
                env_shapes,
                mask=mask,
                load_mask=load_mask,
                load_context=load_context,
            )
            right = self._expr(
                value.right,
                env,
                env_shapes,
                mask=mask,
                load_mask=load_mask,
                load_context=load_context,
            )
            return Binary(value.op, left, right)

        if isinstance(value, UnaryOp):
            operand = self._expr(
                value.operand,
                env,
                env_shapes,
                mask=mask,
                load_mask=load_mask,
                load_context=load_context,
            )
            if value.op == "cast":
                return Cast(operand, value.dtype)
            return Unary(value.op, operand)

        if isinstance(value, Select):
            return Where(
                self._expr(
                    value.condition,
                    env,
                    env_shapes,
                    mask=mask,
                    load_mask=load_mask,
                    load_context=load_context,
                ),
                self._expr(
                    value.if_true,
                    env,
                    env_shapes,
                    mask=mask,
                    load_mask=load_mask,
                    load_context=load_context,
                ),
                self._expr(
                    value.if_false,
                    env,
                    env_shapes,
                    mask=mask,
                    load_mask=load_mask,
                    load_context=load_context,
                ),
            )

        if isinstance(value, Index):
            return tuple(
                self._expr(
                    component,
                    env,
                    env_shapes,
                    mask=mask,
                    load_mask=load_mask,
                    load_context=load_context,
                )
                for component in value.components
            )

        if isinstance(value, (tuple, list)):
            return tuple(
                self._expr(
                    item,
                    env,
                    env_shapes,
                    mask=mask,
                    load_mask=load_mask,
                    load_context=load_context,
                )
                for item in value
            )

        raise TritonLoweringError(f"Unsupported Loop IR expression {value!r}")

    def _index(
        self,
        buffer: Any,
        index: Any,
        env: Mapping[str, Any],
        env_shapes: Mapping[str, tuple[Any, ...]],
    ) -> Any:
        shape = tuple(buffer.shape)
        if isinstance(index, Index):
            components = list(index.components)
        elif isinstance(index, (tuple, list)):
            components = list(index)
        elif index in (None, ()):
            components = []
        else:
            components = [index]

        if not components:
            return Const(0)
        if len(components) != len(shape):
            raise TritonLoweringError(
                f"Index {components!r} does not match rank {len(shape)} of "
                f"buffer {buffer.name!r}"
            )

        offset: Any = 0
        for axis_index, component in enumerate(components):
            stride = _product(
                [
                    _dim_expr(dim)
                    for dim in shape[axis_index + 1 :]
                ]
            )
            lowered = self._expr(
                component,
                env,
                env_shapes,
                mask=None,
                load_mask=None,
            )
            offset = _add(offset, _mul(lowered, stride))
        return offset

    # -- reductions -----------------------------------------------------
    def _lower_reduce(
        self,
        reduce: LoopReduce,
        env: Mapping[str, Any],
        env_shapes: Mapping[str, tuple[Any, ...]],
        mask: Any,
    ) -> Any:
        axes = list(reduce.axes)
        explicit = _as_extent_list(reduce.extent, len(axes))
        red_extents: list[Any] = []
        red_names: list[str] = []
        for index, axis in enumerate(axes):
            if isinstance(axis, LoopVar):
                name = axis.name
                extent = axis.extent
            else:
                name = str(axis)
                extent = None
            if explicit is not None:
                extent = explicit[index]
            if extent is None:
                extent = self._loop_extents.get(name)
            if extent is None:
                raise TritonLoweringError(
                    f"Reduction axis {name!r} has no extent in kernel "
                    f"{self.kernel.name!r}"
                )
            if not _is_int(extent):
                raise TritonLoweringError(
                    f"Reduction axis {name!r} has symbolic extent "
                    f"{dim_text(extent)!r}; a bounded concrete extent is "
                    f"required to choose a Triton block size"
                )
            red_names.append(name)
            red_extents.append(extent)

        output_shape = tuple(self._lane.shape)
        output_rank = len(output_shape)
        red_shape = tuple(
            _next_power_of_two(int(extent)) for extent in red_extents
        )
        full_shape = output_shape + red_shape

        # Expand output-lane values so they broadcast over the reduction axes.
        red_env: dict[str, Any] = {}
        red_shapes: dict[str, tuple[Any, ...]] = {}
        for name, value in env.items():
            value_shape = _value_shape(value)
            if value_shape:
                expanded = _expand_to_rank(value, output_rank + len(red_extents))
                red_env[name] = expanded
                red_shapes[name] = _value_shape(expanded)
            else:
                red_env[name] = value
                red_shapes[name] = ()

        # Each reduction axis gets its own trailing block dimension.
        for axis_index, (name, extent) in enumerate(zip(red_names, red_extents)):
            block = (
                _next_power_of_two(int(extent))
                if _is_int(extent)
                else _dim_expr(extent)
            )
            lane = Arange(0, block)
            lane_shape = (1,) * output_rank
            lane_shape = (
                lane_shape[: len(lane_shape)]
                + (1,) * axis_index
                + (block,)
                + (1,) * (len(red_extents) - axis_index - 1)
            )
            lane_value = Reshape(lane, lane_shape)
            red_env[name] = lane_value
            red_shapes[name] = lane_shape

        # Build the mask: output boundary mask expanded over the reduction
        # axes, combined with each reduction lane's extent mask.
        output_load_mask: Any = mask
        if output_load_mask is not None and _value_shape(output_load_mask):
            output_load_mask = _expand_to_rank(
                output_load_mask, output_rank + len(red_extents)
            )
        mask_parts: list[Any] = []
        if output_load_mask is not None:
            mask_parts.append(output_load_mask)
        for axis_index, (name, extent) in enumerate(zip(red_names, red_extents)):
            block = (
                _next_power_of_two(int(extent))
                if _is_int(extent)
                else _dim_expr(extent)
            )
            lane = Arange(0, block)
            lane_mask = Binary("lt", lane, _dim_expr(extent))
            lane_shape = (1,) * output_rank
            lane_shape = (
                lane_shape[: len(lane_shape)]
                + (1,) * axis_index
                + (block,)
                + (1,) * (len(red_extents) - axis_index - 1)
            )
            lane_mask = Reshape(lane_mask, lane_shape)
            mask_parts.append(lane_mask)

        full_mask: Any
        if not mask_parts:
            full_mask = Const(True)
        else:
            full_mask = mask_parts[0]
            for part in mask_parts[1:]:
                full_mask = Binary("and", full_mask, part)

        value = self._expr(
            reduce.value,
            red_env,
            red_shapes,
            mask=full_mask,
            load_mask=None,
            load_context=_LoadMask(
                output_load_mask,
                full_mask,
                output_rank,
            ),
            reduction_op=reduce.op,
        )
        value = _broadcast_to(value, full_shape)

        # A value that does not depend on the reduction axis is loaded once
        # and broadcast over the block axis.  Padding lanes introduced by the
        # power-of-two block size must still hold the reduction identity, or
        # the block reduction would count them.
        needs_identity = mask is not None or any(
            _next_power_of_two(int(extent)) != int(extent)
            for extent in red_extents
        )
        if needs_identity:
            value = Where(
                full_mask,
                value,
                Const(_reduction_identity(reduce.op)),
            )

        triton_op = _reduction_name(reduce.op)
        for _ in red_extents:
            value = Reduce(triton_op, value, len(_value_shape(value)) - 1)
        return value


# ---------------------------------------------------------------------------
# Reduction helpers
# ---------------------------------------------------------------------------


def _as_extent_list(extent: Any, count: int) -> list[Any] | None:
    if extent is None:
        return None
    if isinstance(extent, (tuple, list)):
        if len(extent) != count:
            raise TritonLoweringError(
                f"Reduction extent has {len(extent)} entries for {count} axes"
            )
        return list(extent)
    return [extent] * count


def _reduction_name(op: str) -> str:
    mapping = {
        "sum": "sum",
        "max": "max",
        "min": "min",
        "prod": "prod",
    }
    if op not in mapping:
        raise TritonLoweringError(f"Unsupported reduction op {op!r}")
    return mapping[op]


def _reduction_identity(op: str) -> Any:
    if op == "sum":
        return 0
    if op == "prod":
        return 1
    if op == "max":
        return float("-inf")
    if op == "min":
        return float("inf")
    raise TritonLoweringError(f"Reduction {op!r} has no identity")


def lower_kernel(
    kernel: Kernel,
    block: BlockIR,
    shape_env: Any = None,
    *,
    source_name: str | None = None,
) -> TritonKernel:
    """Lower ``kernel`` with the selected ``block`` schedule."""

    return TritonLowerer(
        kernel,
        block,
        shape_env,
        source_name=source_name,
    ).lower()


__all__ = [
    "TritonLowerer",
    "TritonLoweringError",
    "lower_kernel",
]
