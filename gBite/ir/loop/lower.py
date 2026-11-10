"""Tensor IR -> per-op Loop IR phase lowering.

This is the M7 loop-formation pass. It builds the *naive* super-program: every
Tensor IR primitive becomes one phase (reductions become the canonical two
phase form), every value that crosses a phase is a declared global buffer, and
a barrier is inserted wherever a dependency crosses a phase boundary.

The pass deliberately knows nothing about tiles, warps, shared-memory staging,
or autotuning. Those decisions belong to Block IR and later stages.

Construction proceeds bottom-up:

1. lower each Tensor IR node to one or more ``Phase`` records,
2. compute the read/write set of every phase,
3. build the phase dependency graph and place conservative barriers,
4. assemble the program body, wrapping a phase group in a program-level
   ``Repeat`` when a host loop was requested for that node.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import torch

from gBite.graph import Graph, Node, Value
from gBite.ir.tensor import (
    PointwiseOp,
    ShapeOp,
    TensorConstructOp,
    TensorContractionOp,
    TensorIndexOp,
    TensorOp,
    TensorReduceOp,
)
from gBite.ir.tensor.common import _is_concrete, normalize_dim, normalize_dims
from gBite.shape.env import ShapeExpr, SymDim, free_symbols

from .ir import (
    Alloc,
    Assign,
    Barrier,
    BinaryOp,
    Buffer,
    Call,
    Const,
    If,
    Index,
    Load,
    LoopVar,
    Parallel,
    Phase,
    Program,
    Reduce,
    Repeat,
    Select,
    Serial,
    Store,
    UnaryOp,
    Var,
    While,
)


class LoopLoweringError(RuntimeError):
    """A Tensor IR primitive cannot be lowered to Loop IR."""


# ---------------------------------------------------------------------------
# Small expression helpers
# ---------------------------------------------------------------------------


def _is_one(dim: Any) -> bool:
    return _is_concrete(dim) and dim == 1


def _add_expr(left: Any, right: Any) -> Any:
    if isinstance(left, int) and isinstance(right, int):
        return left + right
    if left == 0:
        return right
    if right == 0:
        return left
    return BinaryOp("add", left, right)


def _sub_expr(left: Any, right: Any) -> Any:
    if isinstance(left, int) and isinstance(right, int):
        return left - right
    if right == 0:
        return left
    return BinaryOp("sub", left, right)


def _mul_expr(left: Any, right: Any) -> Any:
    if isinstance(left, int) and isinstance(right, int):
        return left * right
    if left == 1:
        return right
    if right == 1:
        return left
    if left == 0 or right == 0:
        return 0
    return BinaryOp("mul", left, right)


def _div_expr(left: Any, right: Any) -> Any:
    if right == 1:
        return left
    return BinaryOp("div", left, right)


def _dim_of(value: Any) -> tuple[Any, ...]:
    return tuple(getattr(value, "shape", ()))


def _is_value(value: Any) -> bool:
    return isinstance(value, Value)


# ---------------------------------------------------------------------------
# Phase dependency graph
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhaseRecord:
    """One lowered phase plus its global buffer footprint."""

    phase: Phase
    reads: frozenset[str] = frozenset()
    writes: frozenset[str] = frozenset()
    node: Any = None


@dataclass
class PhaseDependencyGraph:
    """Dependency graph between lowered phases.

    An edge ``i -> j`` means phase ``j`` must observe phase ``i``'s writes,
    or overwrites a buffer phase ``i`` read. ``required_barriers`` returns the
    phase indexes that need a barrier immediately before them under a
    conservative read/write hazard analysis.
    """

    records: list[PhaseRecord]

    def edges(self) -> tuple[tuple[int, int], ...]:
        result: list[tuple[int, int]] = []
        for left in range(len(self.records)):
            left_writes = self.records[left].writes
            left_reads = self.records[left].reads
            for right in range(left + 1, len(self.records)):
                right_record = self.records[right]
                if left_writes & (right_record.reads | right_record.writes) or (
                    left_reads & right_record.writes
                ):
                    result.append((left, right))
        return tuple(result)

    def predecessors(self, index: int) -> tuple[int, ...]:
        return tuple(left for left, right in self.edges() if right == index)

    def required_barriers(self) -> set[int]:
        """Indexes whose phase must start after a grid-wide barrier.

        The hazard is deliberately conservative: two adjacent phases that touch
        any common buffer are separated. That covers read-after-write,
        write-after-write, and write-after-read without needing alias analysis.
        """
        touched: set[str] = set()
        barriers: set[int] = set()
        for index, record in enumerate(self.records):
            footprint = record.reads | record.writes
            if touched & footprint:
                barriers.add(index)
                touched.clear()
            touched |= footprint
        return barriers


def buffer_usage(items: Iterable[Any]) -> tuple[frozenset[str], frozenset[str]]:
    """Collect the global buffers read and written by a statement sequence."""
    reads: set[str] = set()
    writes: set[str] = set()

    def visit_value(value: Any) -> None:
        if isinstance(value, Load):
            reads.add(value.buffer_name)
            visit_value(value.index)
        elif isinstance(value, Store):
            writes.add(value.buffer_name)
            visit_value(value.index)
            visit_value(value.value)
        elif isinstance(value, Reduce):
            visit_value(value.axis)
            visit_value(value.extent)
            visit_value(value.value)
        elif isinstance(value, BinaryOp):
            visit_value(value.left)
            visit_value(value.right)
        elif isinstance(value, UnaryOp):
            visit_value(value.operand)
        elif isinstance(value, Select):
            visit_value(value.condition)
            visit_value(value.if_true)
            visit_value(value.if_false)
        elif isinstance(value, Index):
            for component in value.components:
                visit_value(component)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit_value(item)

    def visit_statement(statement: Any) -> None:
        if isinstance(statement, Store):
            writes.add(statement.buffer_name)
            visit_value(statement.index)
            visit_value(statement.value)
        elif isinstance(statement, Assign):
            visit_value(statement.value)
        elif isinstance(statement, (Parallel, Serial)):
            for loop_var in statement.domain:
                visit_value(loop_var.extent)
            for item in statement.body:
                visit_statement(item)
        elif isinstance(statement, If):
            visit_value(statement.cond)
            for item in statement.then_body:
                visit_statement(item)
            for item in statement.else_body:
                visit_statement(item)
        elif isinstance(statement, Repeat):
            visit_value(statement.count)
            for item in statement.body:
                visit_statement(item)
        elif isinstance(statement, While):
            visit_value(statement.cond)
            for item in statement.body:
                visit_statement(item)
        elif isinstance(statement, Alloc):
            visit_value(statement.shape)
        elif isinstance(statement, Call):
            for argument in statement.args:
                visit_value(argument)
        elif isinstance(statement, Phase):
            for item in statement.body:
                visit_statement(item)

    for item in items:
        visit_statement(item)
    return frozenset(reads), frozenset(writes)


# ---------------------------------------------------------------------------
# Lowering implementation
# ---------------------------------------------------------------------------


_BINARY_POINTWISE: dict[TensorOp, str] = {
    TensorOp.Add: "add",
    TensorOp.Sub: "sub",
    TensorOp.Mul: "mul",
    TensorOp.Div: "div",
    TensorOp.FloorDiv: "floordiv",
    TensorOp.Pow: "pow",
    TensorOp.LT: "lt",
    TensorOp.GT: "gt",
    TensorOp.LE: "le",
    TensorOp.GE: "ge",
    TensorOp.EQ: "eq",
    TensorOp.NE: "ne",
}

_UNARY_POINTWISE: dict[TensorOp, str] = {
    TensorOp.Neg: "neg",
    TensorOp.Exp: "exp",
    TensorOp.Log: "log",
    TensorOp.Sqrt: "sqrt",
    TensorOp.Erf: "erf",
    TensorOp.Sigmoid: "sigmoid",
    TensorOp.Relu: "relu",
    TensorOp.Silu: "silu",
    TensorOp.TanH: "tanh",
    TensorOp.Tanh: "tanh",
    TensorOp.Reciprocal: "reciprocal",
    TensorOp.Abs: "abs",
    TensorOp.Cos: "cos",
    TensorOp.Sin: "sin",
    TensorOp.Rsqrt: "rsqrt",
}

_RESHAPE_LIKE = {
    TensorOp.View,
    TensorOp.Reshape,
    TensorOp.Flatten,
    TensorOp.Squeeze,
    TensorOp.Unsqueeze,
    TensorOp.UnSqueeze,
}

_PERMUTE_LIKE = {
    TensorOp.Permute,
    TensorOp.Premute,
    TensorOp.Transpose,
}

_BROADCAST_LIKE = {
    TensorOp.Expand,
    TensorOp.BroadcastTo,
    TensorOp.Repeat,
}

_REDUCTION_KIND = {
    TensorOp.Sum: "sum",
    TensorOp.Mean: "sum",
    TensorOp.Prod: "prod",
    TensorOp.Max: "max",
    TensorOp.Min: "min",
}


@dataclass
class _Group:
    node: Node | None
    records: list[PhaseRecord]
    repeat: Any = None


class LoopFormation:
    """Lower a decomposed Tensor IR graph to the naive super-program."""

    def __init__(
        self,
        graph: Graph,
        shape_env: Any = None,
        repeats: Mapping[Any, Any] | None = None,
    ) -> None:
        self.graph = graph
        self.shape_env = shape_env
        self.repeats = dict(repeats or {})

        attrs: dict[str, Any] = {}
        if shape_env is not None:
            attrs["shape_env"] = shape_env
        constraints = (
            list(shape_env.constraints) if shape_env is not None else []
        )
        self.program = Program(attrs=attrs, constraints=constraints)
        self._value_buffers: dict[int, Buffer] = {}
        self._shape_param_names: set[str] = set()
        self._output_buffers: list[Buffer] = []
        self._output_copies: list[tuple[Value, Buffer]] = []
        self._groups: list[_Group] = []

    # -- public entry ---------------------------------------------------
    def run(self) -> Program:
        self._prepare_signature()
        self._prepare_outputs()

        for node in self.graph.topological_sort():
            phases = self._lower_node(node)
            if not phases:
                continue
            records = [self._record(node, phase) for phase in phases]
            self._groups.append(_Group(node, records, self._repeat_for(node)))

        for value, target in self._output_copies:
            self._groups.append(
                _Group(None, [self._record(None, self._copy_phase(value, target))])
            )

        self._assemble()
        self.program.verify()
        return self.program

    # -- buffers --------------------------------------------------------
    def _prepare_signature(self) -> None:
        for value in self.graph.inputs:
            self._buffer_for(value)
        for value in self.graph.constants.values():
            self._buffer_for(value)

    def _prepare_outputs(self) -> None:
        seen: set[int] = set()
        for index, value in enumerate(self.graph.outputs):
            self._register_shape_dims(value.shape)
            if value.id in seen or value.producer is None:
                name = f"{value.name}__out{index}"
                buffer = self._add_buffer(
                    "output",
                    name,
                    value.shape,
                    value.dtype,
                    device=value.device,
                )
                self._output_buffers.append(buffer)
                self._output_copies.append((value, buffer))
                seen.add(value.id)
                continue
            seen.add(value.id)
            buffer = self._add_buffer(
                "output",
                value.name,
                value.shape,
                value.dtype,
                device=value.device,
            )
            self._value_buffers[value.id] = buffer
            self._output_buffers.append(buffer)

    def _add_buffer(
        self,
        role: str,
        name: str,
        shape: Iterable[Any],
        dtype: Any,
        *,
        binding_path: str | None = None,
        device: Any = None,
    ) -> Buffer:
        self._register_shape_dims(shape)
        return self.program.add_buffer(
            role,
            name,
            tuple(shape),
            dtype,
            binding_path=binding_path,
            device=device if device is not None else "cpu",
        )

    def _buffer_for(self, value: Value) -> Buffer:
        buffer = self._value_buffers.get(value.id)
        if buffer is not None:
            return buffer
        if value.is_constant:
            buffer = self._add_buffer(
                "constant",
                value.name,
                value.shape,
                value.dtype,
                binding_path=value.binding_path,
                device=value.device,
            )
        elif value.producer is None:
            buffer = self._add_buffer(
                "input",
                value.name,
                value.shape,
                value.dtype,
                binding_path=value.binding_path,
                device=value.device,
            )
        else:
            buffer = self._add_buffer(
                "workspace",
                value.name,
                value.shape,
                value.dtype,
                device=value.device,
            )
        self._value_buffers[value.id] = buffer
        return buffer

    def _workspace(
        self,
        node: Node,
        suffix: str,
        shape: Iterable[Any],
        dtype: Any,
    ) -> Buffer:
        name = f"{node.name}__{suffix}"
        if self.program.buffer(name) is not None:
            index = 1
            while self.program.buffer(f"{name}_{index}") is not None:
                index += 1
            name = f"{name}_{index}"
        return self._add_buffer("workspace", name, shape, dtype)

    # -- shape helpers --------------------------------------------------
    def _register_shape_dims(self, shape: Iterable[Any]) -> None:
        for dim in shape:
            if isinstance(dim, bool):
                continue
            if isinstance(dim, int):
                continue
            if isinstance(dim, str):
                self._add_shape_param(dim)
                continue
            if isinstance(dim, SymDim):
                self._add_shape_param(dim.name)
                continue
            if isinstance(dim, ShapeExpr):
                for symbol in free_symbols(dim):
                    self._add_shape_param(symbol.name)

    def _add_shape_param(self, name: str) -> None:
        if name in self._shape_param_names:
            return
        self._shape_param_names.add(name)
        self.program.add_shape_param(name)

    def _dim_expr(self, dim: Any) -> Any:
        if isinstance(dim, bool):
            return int(dim)
        if isinstance(dim, int):
            return dim
        if isinstance(dim, str):
            self._add_shape_param(dim)
            return Var(dim)
        if isinstance(dim, SymDim):
            self._add_shape_param(dim.name)
            return Var(dim.name)
        if isinstance(dim, ShapeExpr):
            return self._shape_expr_to_loop(dim)
        raise LoopLoweringError(f"Cannot lower symbolic dimension {dim!r}")

    def _shape_expr_to_loop(self, expression: ShapeExpr) -> Any:
        op = expression.op
        args = [self._dim_expr(arg) for arg in expression.args]
        if op == "neg" and len(args) == 1:
            return UnaryOp("neg", args[0])
        if op in {"add", "sub", "mul", "floordiv", "mod", "pow"} and len(args) == 2:
            return BinaryOp(op, args[0], args[1])
        if op in {"min", "max"} and len(args) >= 2:
            result = args[0]
            for arg in args[1:]:
                result = BinaryOp(op, result, arg)
            return result
        raise LoopLoweringError(f"Unsupported shape expression {expression!r}")

    def _domain(
        self, shape: Iterable[Any], prefix: str
    ) -> tuple[tuple[LoopVar, ...], list[Var]]:
        domain: list[LoopVar] = []
        index: list[Var] = []
        for axis, dim in enumerate(shape):
            name = f"{prefix}_i{axis}"
            domain.append(LoopVar(name, self._dim_expr(dim)))
            index.append(Var(name))
        return tuple(domain), index

    def _broadcast_index(
        self,
        source_shape: Iterable[Any],
        target_shape: Iterable[Any],
        target_index: list[Var],
    ) -> tuple[Any, ...]:
        source = tuple(source_shape)
        target = tuple(target_shape)
        if len(source) > len(target):
            raise LoopLoweringError(
                f"Cannot broadcast rank {len(source)} shape {source} to {target}"
            )
        offset = len(target) - len(source)
        index: list[Any] = []
        for axis, dim in enumerate(source):
            if _is_one(dim):
                index.append(0)
            else:
                index.append(target_index[offset + axis])
        return tuple(index)

    def _aligned_batch_index(
        self,
        batch_shape: Iterable[Any],
        full_batch_shape: Iterable[Any],
        target_index: list[Var],
    ) -> list[Any]:
        batch = tuple(batch_shape)
        full = tuple(full_batch_shape)
        offset = len(full) - len(batch)
        result: list[Any] = []
        for axis, dim in enumerate(batch):
            if _is_one(dim):
                result.append(0)
            else:
                result.append(target_index[offset + axis])
        return result

    # -- phase records --------------------------------------------------
    def _record(self, node: Node | None, phase: Phase) -> PhaseRecord:
        reads, writes = buffer_usage(phase.body)
        return PhaseRecord(phase, reads, writes, node)

    def _repeat_for(self, node: Node) -> Any:
        for key in (node, node.name, node.id):
            if key in self.repeats:
                return self.repeats[key]
        return None

    # -- assembly -------------------------------------------------------
    def _assemble(self) -> None:
        flat = [record for group in self._groups for record in group.records]
        required = PhaseDependencyGraph(flat).required_barriers()
        body: list[Any] = []
        position = 0

        for group in self._groups:
            if group.repeat is None:
                for offset, record in enumerate(group.records):
                    if position + offset in required:
                        body.append(Barrier())
                    body.append(record.phase)
            else:
                if position in required:
                    body.append(Barrier())
                repeated: list[Any] = []
                touched: set[str] = set()
                for record in group.records:
                    footprint = record.reads | record.writes
                    if touched & footprint:
                        repeated.append(Barrier())
                        touched.clear()
                    repeated.append(record.phase)
                    touched |= footprint
                # A host loop is also a phase boundary between iterations.
                repeated.append(Barrier())
                body.append(Repeat(group.repeat, repeated))

            position += len(group.records)

        self.program.body = body

    # -- node dispatch --------------------------------------------------
    def _lower_node(self, node: Node) -> list[Phase]:
        op = node.op
        if isinstance(op, PointwiseOp):
            return [self._lower_pointwise(node)]
        if isinstance(op, ShapeOp):
            return self._lower_shape(node)
        if isinstance(op, TensorReduceOp):
            return self._lower_reduce(node)
        if isinstance(op, TensorContractionOp):
            return [self._lower_contraction(node)]
        if isinstance(op, TensorIndexOp):
            return self._lower_index(node)
        if isinstance(op, TensorConstructOp):
            return [self._lower_construct(node)]
        if getattr(op, "is_compute_op", False):
            raise LoopLoweringError(
                f"{node.name} ({type(op).__name__}) is a Compute IR op; run "
                "decompose_compute_ops before loop formation"
            )
        raise LoopLoweringError(
            f"{node.name} ({type(op).__name__}) has no Loop IR lowering"
        )

    # -- elementwise ----------------------------------------------------
    def _lower_pointwise(self, node: Node) -> Phase:
        op = node.op
        if len(node.outputs) != 1:
            raise LoopLoweringError(
                f"{node.name} produced {len(node.outputs)} outputs; pointwise "
                "lowering expects exactly one"
            )
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, index = self._domain(value.shape, f"n{node.id}_p")

        operands = [
            Load(
                self._buffer_for(operand),
                self._broadcast_index(operand.shape, value.shape, index),
            )
            for operand in node.operands
        ]
        if not operands:
            raise LoopLoweringError(f"{node.name} has no tensor operands")

        expression = self._pointwise_expr(node, operands)
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", expression), Store(target, index, Var("v"))],
                )
            ],
        )

    def _pointwise_expr(self, node: Node, operands: list[Any]) -> Any:
        op = node.op
        kind = op.op

        if kind == TensorOp.Where:
            if len(operands) != 3:
                raise LoopLoweringError("Where requires three operands")
            return Select(operands[0], operands[1], operands[2])

        if kind in _BINARY_POINTWISE:
            values = list(operands)
            if len(values) == 1:
                scalar = getattr(op, "other", None)
                if scalar is None:
                    scalar = node.attrs.get("other")
                if scalar is not None and not _is_value(scalar):
                    if getattr(op, "scalar_first", False):
                        values.insert(0, Const(scalar))
                    else:
                        values.append(Const(scalar))
            if len(values) != 2:
                raise LoopLoweringError(
                    f"{node.name} ({kind.name}) requires two operands, got "
                    f"{len(values)}"
                )
            return BinaryOp(_BINARY_POINTWISE[kind], values[0], values[1])

        if kind == TensorOp.Gelu:
            approximate = node.attrs.get(
                "approximate", getattr(op, "approximate", "none")
            )
            name = "gelu_tanh" if approximate == "tanh" else "gelu"
            return UnaryOp(name, operands[0])

        if kind in _UNARY_POINTWISE:
            return UnaryOp(_UNARY_POINTWISE[kind], operands[0])

        raise LoopLoweringError(
            f"{node.name} ({kind.name}) has no pointwise Loop IR lowering"
        )

    # -- shape / dtype --------------------------------------------------
    def _lower_shape(self, node: Node) -> list[Phase]:
        op = node.op
        if op.op == TensorOp.ToDtype:
            return [self._lower_cast(node)]
        if op.op in _RESHAPE_LIKE:
            return [self._lower_reshape_like(node)]
        if op.op in _PERMUTE_LIKE:
            return [self._lower_permute(node)]
        if op.op in _BROADCAST_LIKE:
            return [self._lower_broadcast_like(node)]
        if op.op == TensorOp.Slice:
            return [self._lower_slice(node)]
        raise LoopLoweringError(
            f"{node.name} ({op.op.name}) has no layout Loop IR lowering"
        )

    def _lower_cast(self, node: Node) -> Phase:
        value = node.outputs[0]
        target = self._buffer_for(value)
        dtype = node.attrs.get("dtype", getattr(node.op, "dtype", None))
        if not isinstance(dtype, torch.dtype):
            dtype = None
            for argument in node.attrs.get("args", ()):
                if isinstance(argument, torch.dtype):
                    dtype = argument
                    break
        if dtype is None:
            # The graph's inferred output metadata is authoritative for the
            # cast target; the source dtype is only a last-resort fallback.
            dtype = value.dtype
        domain, index = self._domain(value.shape, f"n{node.id}_c")
        source = Load(
            self._buffer_for(node.operands[0]),
            self._broadcast_index(node.operands[0].shape, value.shape, index),
        )
        expression = UnaryOp("cast", source, dtype=dtype) if dtype is not None else source
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", expression), Store(target, index, Var("v"))],
                )
            ],
        )

    def _single_operand(self, node: Node) -> Value:
        if not node.operands:
            raise LoopLoweringError(f"{node.name} has no operand")
        return node.operands[0]

    def _lower_reshape_like(self, node: Node) -> Phase:
        source_value = self._single_operand(node)
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_r")

        source_shape = tuple(source_value.shape)
        if not source_shape:
            source_index: tuple[Any, ...] = ()
        else:
            flat: Any = 0
            for axis, out_axis in enumerate(out_index):
                if axis == 0:
                    flat = out_axis
                else:
                    flat = _add_expr(_mul_expr(flat, value.shape[axis]), out_axis)

            strides: list[Any] = [1] * len(source_shape)
            running: Any = 1
            for axis in range(len(source_shape) - 1, -1, -1):
                strides[axis] = running
                running = _mul_expr(running, source_shape[axis])

            components: list[Any] = []
            for axis, dim in enumerate(source_shape):
                if _is_one(dim):
                    components.append(0)
                    continue
                component = (
                    flat
                    if strides[axis] == 1
                    else BinaryOp("floordiv", flat, strides[axis])
                )
                components.append(BinaryOp("mod", component, self._dim_expr(dim)))
            source_index = tuple(components)

        source = Load(self._buffer_for(source_value), source_index)
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", source), Store(target, out_index, Var("v"))],
                )
            ],
        )

    def _permutation(self, node: Node) -> tuple[int, ...]:
        op = node.op
        source_shape = tuple(node.operands[0].shape)
        rank = len(source_shape)
        if op.op in (TensorOp.Permute, TensorOp.Premute):
            dims = node.attrs.get("dims", getattr(op, "dims", None))
            if dims is None:
                args = tuple(node.attrs.get("args", ()))
                dims = args[0] if args else None
            if dims is None:
                raise LoopLoweringError(f"{node.name} requires permutation dims")
            return tuple(normalize_dim(int(dim), rank) for dim in dims)
        args = tuple(node.attrs.get("args", ()))
        dim0 = node.attrs.get("dim0", getattr(op, "dim0", args[0] if args else 0))
        dim1 = node.attrs.get("dim1", getattr(op, "dim1", args[1] if len(args) > 1 else 1))
        permutation = list(range(rank))
        first = normalize_dim(int(dim0), rank)
        second = normalize_dim(int(dim1), rank)
        permutation[first], permutation[second] = permutation[second], permutation[first]
        return tuple(permutation)

    def _lower_permute(self, node: Node) -> Phase:
        source_value = self._single_operand(node)
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_t")
        permutation = self._permutation(node)
        source_index: list[Any] = [0] * len(source_value.shape)
        for out_axis, source_axis in enumerate(permutation):
            source_index[source_axis] = out_index[out_axis]
        source = Load(self._buffer_for(source_value), tuple(source_index))
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", source), Store(target, out_index, Var("v"))],
                )
            ],
        )

    def _lower_broadcast_like(self, node: Node) -> Phase:
        source_value = self._single_operand(node)
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_b")

        source_shape = tuple(source_value.shape)
        offset = len(value.shape) - len(source_shape)
        components: list[Any] = []
        for axis, dim in enumerate(source_shape):
            out_axis = offset + axis
            if _is_one(dim):
                components.append(0)
            else:
                component = out_index[out_axis]
                if not (
                    _is_concrete(dim)
                    and _is_concrete(value.shape[out_axis])
                    and dim == value.shape[out_axis]
                ):
                    component = BinaryOp("mod", component, self._dim_expr(dim))
                components.append(component)

        source = Load(self._buffer_for(source_value), tuple(components))
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", source), Store(target, out_index, Var("v"))],
                )
            ],
        )

    def _slice_params(self, node: Node) -> tuple[int, Any, Any, int]:
        op = node.op
        args = tuple(node.attrs.get("args", ()))
        if "dim" in node.attrs:
            dim = int(node.attrs["dim"])
            start = node.attrs.get("start")
            end = node.attrs.get("end")
            step = node.attrs.get("step", 1)
            return dim, start, end, 1 if step is None else int(step)
        if len(args) >= 4:
            step = 1 if args[3] is None else int(args[3])
            return int(args[0]), args[1], args[2], step
        if len(args) == 3:
            return int(args[0]), int(args[1]), int(args[1]) + int(args[2]), 1
        if len(args) == 2:
            return int(args[0]), args[1], None, 1
        default_dim = getattr(op, "dim", 0)
        return int(default_dim), getattr(op, "start", None), getattr(op, "end", None), 1

    def _lower_slice(self, node: Node) -> Phase:
        source_value = self._single_operand(node)
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_s")

        dim, start, end, step = self._slice_params(node)
        source_shape = tuple(source_value.shape)
        dim = normalize_dim(dim, len(source_shape))
        size = source_shape[dim]
        if start is None:
            start = 0
        if end is None:
            end = size
        if _is_concrete(size):
            start = int(start)
            end = int(end)
            if start < 0:
                start += size
            if end < 0:
                end += size
        else:
            # Symbolic bounds can only be validated when they are literals;
            # symbolic expressions are left to the runtime shape guards.
            if isinstance(start, int) and start < 0:
                raise LoopLoweringError(
                    f"{node.name} uses a negative slice start for a symbolic dimension"
                )
            if isinstance(end, int) and end < 0:
                raise LoopLoweringError(
                    f"{node.name} uses a negative slice end for a symbolic dimension"
                )
        start = int(start) if isinstance(start, int) else start
        end = int(end) if isinstance(end, int) else end

        source_index = list(out_index)
        source_index[dim] = _add_expr(start, _mul_expr(step, out_index[dim]))
        source = Load(self._buffer_for(source_value), tuple(source_index))
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", source), Store(target, out_index, Var("v"))],
                )
            ],
        )

    # -- reductions -----------------------------------------------------
    def _reduction_dim(self, node: Node) -> Any:
        op = node.op
        if "dim" in node.attrs:
            return node.attrs["dim"]
        if hasattr(op, "dim"):
            return getattr(op, "dim")
        if "dims" in node.attrs:
            return node.attrs["dims"]
        return getattr(op, "dims", None)

    def _lower_reduce(self, node: Node) -> list[Phase]:
        op = node.op
        if len(node.outputs) != 1 or node.output_indices[0] != 0:
            raise LoopLoweringError(
                f"{node.name} has a non-values reduction output; index outputs "
                "are not lowered in M7"
            )
        kind = _REDUCTION_KIND.get(op.op)
        if kind is None:
            raise LoopLoweringError(
                f"{node.name} ({op.op.name}) has no reduction Loop IR lowering"
            )

        source_value = self._single_operand(node)
        value = node.outputs[0]
        target = self._buffer_for(value)
        source_shape = tuple(source_value.shape)
        rank = len(source_shape)

        dim = self._reduction_dim(node)
        if dim is None:
            reduced_axes = tuple(range(rank))
            keepdim = False
        else:
            reduced_axes = normalize_dims(dim, rank)
            keepdim = bool(node.attrs.get("keepdim", getattr(op, "keepdim", False)))
        reduced = set(reduced_axes)

        dtype_override = node.attrs.get("dtype", getattr(op, "dtype", None))
        if not isinstance(dtype_override, torch.dtype):
            dtype_override = None
        partial_dtype = dtype_override or source_value.dtype
        partial = self._workspace(node, "partial", value.shape, partial_dtype)
        prefix = f"n{node.id}_red"
        domain, out_index = self._domain(value.shape, prefix)

        output_axes: dict[int, int] = {}
        if keepdim:
            for axis in range(rank):
                output_axes[axis] = axis
        else:
            output_axis = 0
            for axis in range(rank):
                if axis in reduced:
                    continue
                output_axes[axis] = output_axis
                output_axis += 1

        reduce_axes: list[LoopVar] = []
        extents: list[Any] = []
        source_index: list[Any] = [0] * rank
        for axis in range(rank):
            if axis in reduced:
                name = f"{prefix}_r{axis}"
                reduce_axes.append(LoopVar(name, self._dim_expr(source_shape[axis])))
                extents.append(self._dim_expr(source_shape[axis]))
                source_index[axis] = Var(name)
            else:
                source_index[axis] = out_index[output_axes[axis]]

        load = Load(self._buffer_for(source_value), tuple(source_index))
        if dtype_override is not None and dtype_override != source_value.dtype:
            load = UnaryOp("cast", load, dtype=dtype_override)

        reduction: Any = load
        if reduce_axes:
            reduction = Reduce(
                tuple(reduce_axes),
                op=kind,
                scope="block",
                value=load,
                extent=tuple(extents),
            )
        partial_phase = Phase(
            f"{node.name}:partial",
            [
                Parallel(
                    domain,
                    [Assign("acc", reduction), Store(partial, out_index, Var("acc"))],
                )
            ],
        )

        final_value = Load(partial, out_index)
        if op.op == TensorOp.Mean:
            count: Any = 1
            for extent in extents:
                count = _mul_expr(count, extent)
            final_value = _div_expr(final_value, count)
        final_phase = Phase(
            f"{node.name}:final",
            [
                Parallel(
                    domain,
                    [Assign("v", final_value), Store(target, out_index, Var("v"))],
                )
            ],
        )
        return [partial_phase, final_phase]

    # -- contraction ----------------------------------------------------
    def _lower_contraction(self, node: Node) -> Phase:
        if len(node.operands) < 2 or len(node.outputs) != 1:
            raise LoopLoweringError(
                f"{node.name} contraction requires two operands and one output"
            )
        left_value, right_value = node.operands[0], node.operands[1]
        value = node.outputs[0]
        target = self._buffer_for(value)
        left_shape = tuple(left_value.shape)
        right_shape = tuple(right_value.shape)
        out_shape = tuple(value.shape)

        left_vector = len(left_shape) == 1
        right_vector = len(right_shape) == 1
        left_matrix = (1, left_shape[0]) if left_vector else left_shape
        right_matrix = (right_shape[0], 1) if right_vector else right_shape
        left_batch = left_matrix[:-2]
        right_batch = right_matrix[:-2]

        batch_rank = len(out_shape) - (0 if left_vector else 1) - (0 if right_vector else 1)
        if batch_rank < 0:
            raise LoopLoweringError(f"{node.name} has an invalid contraction shape")
        batch_shape = out_shape[:batch_rank]
        contraction = left_matrix[-1]

        prefix = f"n{node.id}_mm"
        domain, out_index = self._domain(out_shape, prefix)
        m_index = None if left_vector else out_index[batch_rank]
        n_index = (
            None
            if right_vector
            else out_index[batch_rank + (0 if left_vector else 1)]
        )

        left_batch_index = self._aligned_batch_index(
            left_batch, batch_shape, out_index[:batch_rank]
        )
        right_batch_index = self._aligned_batch_index(
            right_batch, batch_shape, out_index[:batch_rank]
        )

        k_name = f"{prefix}_k"
        k_var = Var(k_name)
        if left_vector:
            left_index: tuple[Any, ...] = tuple(left_batch_index) + (k_var,)
        else:
            left_index = tuple(left_batch_index) + (m_index, k_var)
        if right_vector:
            right_index: tuple[Any, ...] = tuple(right_batch_index) + (k_var,)
        else:
            right_index = tuple(right_batch_index) + (k_var, n_index)

        product = BinaryOp(
            "mul",
            Load(self._buffer_for(left_value), left_index),
            Load(self._buffer_for(right_value), right_index),
        )
        reduction = Reduce(
            LoopVar(k_name, self._dim_expr(contraction)),
            op="sum",
            scope="block",
            value=product,
            extent=self._dim_expr(contraction),
        )
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("acc", reduction), Store(target, out_index, Var("acc"))],
                )
            ],
        )

    # -- gather / indexing ---------------------------------------------
    def _lower_index(self, node: Node) -> list[Phase]:
        op = node.op
        if op.op in (TensorOp.Split, TensorOp.Chunk):
            return self._lower_split(node)
        if op.op == TensorOp.Cat:
            return [self._lower_cat(node)]
        if op.op == TensorOp.Stack:
            return [self._lower_stack(node)]
        if op.op == TensorOp.Gather:
            return [self._lower_gather(node)]
        if op.op == TensorOp.EmbeddingLookup:
            return [self._lower_embedding(node)]
        if op.op == TensorOp.Where:
            return [self._lower_index_where(node)]
        if op.op == TensorOp.MaskedFill:
            return [self._lower_masked_fill(node)]
        if op.op == TensorOp.Index:
            return [self._lower_index_op(node)]
        raise LoopLoweringError(
            f"{node.name} ({op.op.name}) has no indexing Loop IR lowering"
        )

    def _lower_gather(self, node: Node) -> Phase:
        source_value, index_value = node.operands[0], node.operands[1]
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_g")
        rank = len(source_value.shape)
        dim = normalize_dim(self._dim_from_attrs(node, default=0), rank)
        source_index = list(out_index)
        source_index[dim] = Load(self._buffer_for(index_value), tuple(out_index))
        source = Load(self._buffer_for(source_value), tuple(source_index))
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", source), Store(target, out_index, Var("v"))],
                )
            ],
        )

    def _lower_embedding(self, node: Node) -> Phase:
        index_value, weight_value = node.operands[0], node.operands[1]
        op = node.op
        if node.attrs.get("max_norm", getattr(op, "max_norm", None)) is not None:
            raise LoopLoweringError(
                f"{node.name} uses embedding max_norm, which is not lowered in M7"
            )
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_e")
        index_rank = len(index_value.shape)
        prefix_index = tuple(out_index[:index_rank])
        lookup = Load(self._buffer_for(index_value), prefix_index)
        weight_index = (lookup,) + tuple(out_index[index_rank:])
        # ``padding_idx`` only masks gradients in the reference semantics; the
        # forward lookup still returns the weight row itself, so no select is
        # needed here.
        expression: Any = Load(self._buffer_for(weight_value), weight_index)
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", expression), Store(target, out_index, Var("v"))],
                )
            ],
        )

    def _lower_index_where(self, node: Node) -> Phase:
        if len(node.operands) != 3:
            raise LoopLoweringError("Where requires three operands")
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_w")
        loads = [
            Load(
                self._buffer_for(operand),
                self._broadcast_index(operand.shape, value.shape, out_index),
            )
            for operand in node.operands
        ]
        expression = Select(loads[0], loads[1], loads[2])
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", expression), Store(target, out_index, Var("v"))],
                )
            ],
        )

    def _masked_fill_value(self, node: Node) -> Any:
        if len(node.operands) >= 3:
            return node.operands[2]
        value = node.attrs.get("value", getattr(node.op, "value", _MISSING))
        if value is not _MISSING:
            return value
        value = _scalar_after_values(node.attrs, len(node.operands))
        return 0 if value is None else value

    def _lower_masked_fill(self, node: Node) -> Phase:
        source_value, mask_value = node.operands[0], node.operands[1]
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_mf")
        fill = self._masked_fill_value(node)
        if isinstance(fill, Value):
            fill_expression = Load(
                self._buffer_for(fill),
                self._broadcast_index(fill.shape, value.shape, out_index),
            )
        else:
            fill_expression = Const(fill)
        condition = Load(
            self._buffer_for(mask_value),
            self._broadcast_index(mask_value.shape, value.shape, out_index),
        )
        source = Load(
            self._buffer_for(source_value),
            self._broadcast_index(source_value.shape, value.shape, out_index),
        )
        expression = Select(condition, fill_expression, source)
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", expression), Store(target, out_index, Var("v"))],
                )
            ],
        )

    def _lower_index_op(self, node: Node) -> Phase:
        args = tuple(node.attrs.get("args", ()))
        if len(args) >= 2 and isinstance(args[0], int) and isinstance(args[1], int):
            return self._lower_select(node, args[0], args[1])
        dim = node.attrs.get("dim", getattr(node.op, "dim", _MISSING))
        position = node.attrs.get("index", _MISSING)
        if isinstance(dim, int) and isinstance(position, int):
            return self._lower_select(node, dim, position)
        if position is _MISSING:
            position = getattr(node.op, "index", _MISSING)
        if position is _MISSING:
            raise LoopLoweringError(f"{node.name} requires an index value")
        return self._lower_basic_index(node, position)

    def _lower_select(self, node: Node, dim: int, position: int) -> Phase:
        source_value = node.operands[0]
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_sel")
        rank = len(source_value.shape)
        dim = normalize_dim(int(dim), rank)
        position = int(position)
        if position < 0 and _is_concrete(source_value.shape[dim]):
            position += int(source_value.shape[dim])
        source_index = list(out_index[:dim]) + [position] + list(out_index[dim:])
        source = Load(self._buffer_for(source_value), tuple(source_index))
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", source), Store(target, out_index, Var("v"))],
                )
            ],
        )

    def _expand_ellipsis(
        self, index: tuple[Any, ...], rank: int
    ) -> tuple[Any, ...]:
        if not any(item is Ellipsis for item in index):
            return index
        position = index.index(Ellipsis)
        before = index[:position]
        after = index[position + 1 :]
        consumed = sum(1 for item in before + after if item is not None)
        fill = rank - consumed
        if fill < 0:
            raise LoopLoweringError("Index consumes more axes than the source rank")
        return before + (slice(None),) * fill + after

    def _lower_basic_index(self, node: Node, index: Any) -> Phase:
        source_value = node.operands[0]
        value = node.outputs[0]
        target = self._buffer_for(value)
        source_shape = tuple(source_value.shape)
        if not isinstance(index, tuple):
            index = (index,)
        index = self._expand_ellipsis(tuple(index), len(source_shape))

        domain, out_index = self._domain(value.shape, f"n{node.id}_idx")
        source_index: list[Any] = []
        source_axis = 0
        out_axis = 0
        for item in index:
            if item is None:
                out_axis += 1
                continue
            if isinstance(item, bool):
                raise LoopLoweringError(
                    f"{node.name} uses boolean mask indexing, which M7 does not lower"
                )
            if isinstance(item, int):
                if source_axis >= len(source_shape):
                    raise LoopLoweringError(f"{node.name} has too many indices")
                position = int(item)
                size = source_shape[source_axis]
                if position < 0 and _is_concrete(size):
                    position += int(size)
                source_index.append(position)
                source_axis += 1
                continue
            if isinstance(item, slice):
                if source_axis >= len(source_shape):
                    raise LoopLoweringError(f"{node.name} has too many indices")
                step = 1 if item.step is None else int(item.step)
                if step <= 0:
                    raise LoopLoweringError(
                        f"{node.name} uses a non-positive slice step"
                    )
                start = 0 if item.start is None else int(item.start)
                size = source_shape[source_axis]
                if start < 0 and _is_concrete(size):
                    start += int(size)
                source_index.append(
                    _add_expr(start, _mul_expr(step, out_index[out_axis]))
                )
                source_axis += 1
                out_axis += 1
                continue
            raise LoopLoweringError(
                f"{node.name} uses advanced indexing with {item!r}; "
                "M7 lowers only integer/slice/None/Ellipsis indexing"
            )

        while source_axis < len(source_shape):
            if out_axis >= len(out_index):
                raise LoopLoweringError(
                    f"{node.name} cannot map source axis {source_axis} "
                    "to the output shape"
                )
            source_index.append(out_index[out_axis])
            source_axis += 1
            out_axis += 1

        source = Load(self._buffer_for(source_value), tuple(source_index))
        return Phase(
            node.name,
            [
                Parallel(
                    domain,
                    [Assign("v", source), Store(target, out_index, Var("v"))],
                )
            ],
        )

    def _split_layout(self, node: Node) -> tuple[int, list[int]]:
        op = node.op
        args = tuple(node.attrs.get("args", ()))
        source_shape = tuple(node.operands[0].shape)
        if op.op == TensorOp.Split:
            if not args:
                raise LoopLoweringError(f"{node.name} split requires a size")
            split = args[0]
            dim = int(args[1]) if len(args) > 1 else int(node.attrs.get("dim", 0))
            dim = normalize_dim(dim, len(source_shape))
            total = source_shape[dim]
            if not _is_concrete(total):
                raise LoopLoweringError(
                    f"{node.name} splits a symbolic dimension; specialize first"
                )
            if isinstance(split, int):
                sizes: list[int] = []
                remaining = int(total)
                while remaining > 0:
                    chunk = min(split, remaining)
                    sizes.append(chunk)
                    remaining -= chunk
            else:
                sizes = [int(size) for size in split]
        else:
            if not args:
                raise LoopLoweringError(f"{node.name} chunk requires a count")
            chunks = int(args[0])
            dim = int(args[1]) if len(args) > 1 else int(node.attrs.get("dim", 0))
            dim = normalize_dim(dim, len(source_shape))
            total = source_shape[dim]
            if not _is_concrete(total):
                raise LoopLoweringError(
                    f"{node.name} chunks a symbolic dimension; specialize first"
                )
            if total == 0:
                sizes = [0]
            else:
                chunk_size = (int(total) + chunks - 1) // chunks
                count = (int(total) + chunk_size - 1) // chunk_size
                sizes = [chunk_size] * count
                sizes[-1] = int(total) - chunk_size * (count - 1)
        return dim, sizes

    def _lower_split(self, node: Node) -> list[Phase]:
        dim, sizes = self._split_layout(node)
        source_value = node.operands[0]
        phases: list[Phase] = []
        for position, value in enumerate(node.outputs):
            slot = node.output_indices[position]
            if slot >= len(sizes):
                raise LoopLoweringError(
                    f"{node.name} output slot {slot} has no split section"
                )
            offset = sum(sizes[:slot])
            target = self._buffer_for(value)
            domain, out_index = self._domain(value.shape, f"n{node.id}_sp{position}")
            source_index = list(out_index)
            source_index[dim] = _add_expr(offset, out_index[dim])
            source = Load(self._buffer_for(source_value), tuple(source_index))
            phases.append(
                Phase(
                    f"{node.name}:{slot}",
                    [
                        Parallel(
                            domain,
                            [Assign("v", source), Store(target, out_index, Var("v"))],
                        )
                    ],
                )
            )
        return phases

    def _lower_cat(self, node: Node) -> Phase:
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_cat")
        dim = normalize_dim(self._dim_from_attrs(node, default=0), len(value.shape))

        operands = list(node.operands)
        offsets: list[Any] = []
        running: Any = 0
        for operand in operands:
            offsets.append(running)
            running = _add_expr(running, self._dim_expr(operand.shape[dim]))

        def store_operand(position: int) -> Store:
            operand = operands[position]
            source_index = list(out_index)
            source_index[dim] = _sub_expr(out_index[dim], offsets[position])
            return Store(
                target,
                out_index,
                Load(self._buffer_for(operand), tuple(source_index)),
            )

        body: list[Any] = [store_operand(len(operands) - 1)]
        for position in range(len(operands) - 2, -1, -1):
            size = self._dim_expr(operands[position].shape[dim])
            lower = offsets[position]
            upper = _add_expr(lower, size)
            condition = BinaryOp(
                "and",
                BinaryOp("ge", out_index[dim], lower),
                BinaryOp("lt", out_index[dim], upper),
            )
            body = [If(condition, [store_operand(position)], else_body=body)]
        return Phase(node.name, [Parallel(domain, body)])

    def _lower_stack(self, node: Node) -> Phase:
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_st")
        rank = len(value.shape)
        dim = normalize_dim(
            self._dim_from_attrs(node, default=0), rank, allow_end=True
        )
        operands = list(node.operands)
        source_index = tuple(out_index[:dim]) + tuple(out_index[dim + 1 :])

        def store_operand(position: int) -> Store:
            return Store(
                target,
                out_index,
                Load(self._buffer_for(operands[position]), source_index),
            )

        body: list[Any] = [store_operand(len(operands) - 1)]
        for position in range(len(operands) - 2, -1, -1):
            condition = BinaryOp("eq", out_index[dim], position)
            body = [If(condition, [store_operand(position)], else_body=body)]
        return Phase(node.name, [Parallel(domain, body)])

    # -- construction ---------------------------------------------------
    def _lower_construct(self, node: Node) -> Phase:
        op = node.op
        value = node.outputs[0]
        target = self._buffer_for(value)
        domain, out_index = self._domain(value.shape, f"n{node.id}_k")

        if op.op == TensorOp.Arange:
            start, end, step, dtype = _arange_params(node)
            if step == 0:
                raise LoopLoweringError("Arange step cannot be zero")
            index = out_index[0] if out_index else 0
            if step == 1:
                expression: Any = _add_expr(start, index)
            else:
                expression = _add_expr(start, _mul_expr(step, index))
            return Phase(
                node.name,
                [
                    Parallel(
                        domain,
                        [Assign("v", expression), Store(target, out_index, Var("v"))],
                    )
                ],
            )

        if op.op in (TensorOp.Zeros, TensorOp.Empty):
            fill = 0
        elif op.op == TensorOp.Ones:
            fill = 1
        elif op.op == TensorOp.Full:
            fill = node.attrs.get("fill_value", getattr(op, "fill_value", 0))
        else:
            raise LoopLoweringError(
                f"{node.name} ({op.op.name}) has no construction Loop IR lowering"
            )
        return Phase(
            node.name,
            [Parallel(domain, [Store(target, out_index, Const(fill))])],
        )

    # -- copy for aliased graph outputs ---------------------------------
    def _copy_phase(self, value: Value, target: Buffer) -> Phase:
        domain, index = self._domain(target.shape, f"copy_{value.id}")
        source = Load(
            self._buffer_for(value),
            self._broadcast_index(value.shape, target.shape, index),
        )
        return Phase(
            f"copy:{target.name}",
            [
                Parallel(
                    domain,
                    [Assign("v", source), Store(target, index, Var("v"))],
                )
            ],
        )

    # -- small attribute helpers ---------------------------------------
    def _dim_from_attrs(self, node: Node, *, default: int = 0) -> int:
        dim = node.attrs.get("dim", getattr(node.op, "dim", _MISSING))
        if dim is _MISSING:
            args = tuple(node.attrs.get("args", ()))
            if args and isinstance(args[0], int):
                dim = args[0]
            else:
                dim = default
        if dim is None:
            raise LoopLoweringError(f"{node.name} requires a dimension")
        return int(dim)


_MISSING = object()


def _scalar_after_values(attrs: Mapping[str, Any], value_count: int) -> Any:
    seen_tensor = False
    for argument in attrs.get("args", ()):
        if hasattr(argument, "shape") and hasattr(argument, "dtype"):
            seen_tensor = True
            continue
        if seen_tensor:
            return argument
    return None


def _arange_params(node: Node) -> tuple[Any, Any, Any, Any]:
    op = node.op
    args = tuple(node.attrs.get("args", ()))
    dtype = node.attrs.get("dtype", getattr(op, "dtype", None))
    if len(args) >= 3:
        start, end, step = args[0], args[1], args[2]
        if len(args) >= 4 and dtype is None:
            dtype = args[3]
    elif len(args) == 2:
        start, end, step = args[0], args[1], 1
    elif len(args) == 1:
        start, end, step = 0, args[0], 1
    else:
        start = node.attrs.get("start", getattr(op, "start", 0))
        end = node.attrs.get("end", getattr(op, "end", _MISSING))
        step = node.attrs.get("step", getattr(op, "step", 1))
        if end is _MISSING:
            raise LoopLoweringError("Arange requires an end value")
    return start, end, step, dtype


def form_loops(
    graph: Graph,
    shape_env: Any = None,
    *,
    repeats: Mapping[Any, Any] | None = None,
) -> Program:
    """Lower ``graph`` to the naive per-op Loop IR super-program."""
    return LoopFormation(graph, shape_env, repeats).run()


def lower_graph(
    graph: Graph,
    shape_env: Any = None,
    *,
    repeats: Mapping[Any, Any] | None = None,
) -> Program:
    """Alias for :func:`form_loops` used by pipeline code."""
    return form_loops(graph, shape_env, repeats=repeats)


__all__ = [
    "LoopFormation",
    "LoopLoweringError",
    "PhaseDependencyGraph",
    "PhaseRecord",
    "buffer_usage",
    "form_loops",
    "lower_graph",
]
