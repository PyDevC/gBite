"""Reference interpreter for Loop IR.

The interpreter executes the super-program phase by phase with the same memory
semantics as the eventual fissioned kernels:

* a phase sees the values written to global buffers before it;
* phase-local SSA values are discarded at the phase boundary;
* a barrier is a memory fence (a no-op for a single-threaded reference run)
  and is counted for diagnostics;
* ``Parallel`` and ``Serial`` iterate the same domain here, but only
  ``Serial`` promises an executable order. Legality is checked by the verifier.

It is the L1 oracle: it proves loop formation, barrier placement, and later
fusion against the Tensor IR reference before any Triton code exists.
"""

from __future__ import annotations

import itertools
from typing import Any, Iterable, Mapping

import torch

from gBite.ir.loop.ir import (
    Alloc,
    Assign,
    Barrier,
    BinaryOp,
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


class LoopInterpreter:
    """Execute a Loop IR :class:`Program` with PyTorch tensors."""

    def __init__(
        self,
        program: Program,
        *,
        constants: Mapping[str, Any] | None = None,
        callables: Mapping[str, Any] | None = None,
        shape_values: Mapping[str, Any] | None = None,
    ) -> None:
        self.program = program
        self._constants = dict(constants or {})
        self._callables = dict(callables or {})
        self.buffers: dict[str, torch.Tensor] = {}
        self.locals: dict[str, Any] = {}
        self._loop_extents: dict[str, Any] = {}
        self.shape_values: dict[str, int] = self._normalize_shape_values(shape_values)
        self.barriers = 0
        self.phase_trace: list[str] = []

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------
    def run(
        self,
        *inputs: Any,
        constants: Mapping[str, Any] | None = None,
        workspaces: Mapping[str, Any] | None = None,
        shape_values: Mapping[str, Any] | None = None,
    ) -> Any:
        if len(inputs) != len(self.program.inputs):
            raise ValueError(
                f"LoopInterpreter expected {len(self.program.inputs)} input(s), "
                f"got {len(inputs)}"
            )
        if shape_values:
            self.shape_values.update(self._normalize_shape_values(shape_values))

        self.buffers = {}
        self.locals = {}
        self._loop_extents = {}
        self.barriers = 0
        self.phase_trace = []

        for buffer, supplied in zip(self.program.inputs, inputs):
            tensor = _as_tensor(supplied)
            self._check_runtime_rank(buffer, tensor)
            self.buffers[buffer.name] = tensor

        supplied_constants = dict(self._constants)
        if constants:
            supplied_constants.update(constants)
        for buffer in self.program.constants:
            key = buffer.binding_path or buffer.name
            if key in supplied_constants:
                self.buffers[buffer.name] = _as_tensor(supplied_constants[key])
            elif buffer.name in supplied_constants:
                self.buffers[buffer.name] = _as_tensor(supplied_constants[buffer.name])
            else:
                raise KeyError(
                    f"Constant buffer {buffer.name!r} "
                    f"(binding_path={buffer.binding_path!r}) was not bound"
                )

        supplied_workspaces = dict(workspaces or {})
        for buffer in self.program.outputs:
            self.buffers[buffer.name] = self._allocate(buffer)
        for buffer in self.program.workspaces:
            if buffer.name in supplied_workspaces:
                self.buffers[buffer.name] = _as_tensor(supplied_workspaces[buffer.name])
            else:
                self.buffers[buffer.name] = self._allocate(buffer)

        self._run_items(self.program.body)

        outputs = [self.buffers[buffer.name] for buffer in self.program.outputs]
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)

    # ------------------------------------------------------------------
    # Statement execution
    # ------------------------------------------------------------------
    def _run_items(self, items: Iterable[Any]) -> None:
        for item in items:
            self._run_statement(item)

    def _run_statement(self, item: Any) -> None:
        if isinstance(item, Phase):
            saved = dict(self.locals)
            self.phase_trace.append(item.name)
            self._run_items(item.body)
            # Phase-local values cannot cross a barrier.
            self.locals = saved
            return

        if isinstance(item, Barrier):
            self.barriers += 1
            return

        if isinstance(item, (Parallel, Serial)):
            self._run_loop(item)
            return

        if isinstance(item, Assign):
            self.locals[item.target] = self._eval(item.value)
            return

        if isinstance(item, Store):
            target = self.buffers[item.buffer_name]
            index = self._eval_index(item.index)
            target[index] = self._eval(item.value)
            return

        if isinstance(item, Alloc):
            tensor = torch.empty(
                tuple(self._resolve_dim(dim) for dim in item.shape),
                dtype=item.dtype or torch.float32,
            )
            if item.target:
                self.locals[item.target] = tensor
            return

        if isinstance(item, If):
            if _scalar_bool(self._eval(item.cond)):
                self._run_items(item.then_body)
            else:
                self._run_items(item.else_body)
            return

        if isinstance(item, Repeat):
            count = int(self._eval(item.count))
            for _ in range(count):
                self._run_items(item.body)
            return

        if isinstance(item, While):
            guard = 0
            while _scalar_bool(self._eval(item.cond)):
                self._run_items(item.body)
                guard += 1
                if guard > 1_000_000:
                    raise RuntimeError("Loop IR While exceeded the reference execution guard")
            return

        if isinstance(item, Call):
            function = self._callables.get(item.name)
            if function is None:
                raise KeyError(f"No callable registered for Loop IR call {item.name!r}")
            function(*[self._eval(arg) for arg in item.args])
            return

        raise TypeError(f"Unsupported Loop IR statement {item!r}")

    def _run_loop(self, item: Parallel | Serial) -> None:
        names = [loop_var.name for loop_var in item.domain]
        extents = []
        for loop_var in item.domain:
            if loop_var.extent is None:
                if loop_var.name not in self.shape_values:
                    raise KeyError(
                        f"Loop variable {loop_var.name!r} has no extent and no "
                        "runtime shape value"
                    )
                extent = self.shape_values[loop_var.name]
            else:
                extent = self._eval_extent(loop_var.extent)
            extents.append(int(extent))

        saved_values = {name: self.locals.get(name, _MISSING) for name in names}
        saved_extents = {name: self._loop_extents.get(name, _MISSING) for name in names}
        try:
            for coordinates in itertools.product(*(range(extent) for extent in extents)):
                for name, value, extent in zip(names, coordinates, extents):
                    self.locals[name] = value
                    self._loop_extents[name] = extent
                self._run_items(item.body)
        finally:
            for name, value in saved_values.items():
                if value is _MISSING:
                    self.locals.pop(name, None)
                else:
                    self.locals[name] = value
            for name, value in saved_extents.items():
                if value is _MISSING:
                    self._loop_extents.pop(name, None)
                else:
                    self._loop_extents[name] = value

    # ------------------------------------------------------------------
    # Expression evaluation
    # ------------------------------------------------------------------
    def _eval(self, value: Any) -> Any:
        if isinstance(value, Var):
            if value.name in self.locals:
                return self.locals[value.name]
            if value.name in self.shape_values:
                return self.shape_values[value.name]
            raise KeyError(f"Loop IR value {value.name!r} is not bound")
        if isinstance(value, Const):
            return value.value
        if isinstance(value, Index):
            return tuple(self._eval(component) for component in value.components)
        if isinstance(value, Load):
            tensor = self.buffers[value.buffer_name]
            return tensor[self._eval_index(value.index)]
        if isinstance(value, Reduce):
            return self._eval_reduce(value)
        if isinstance(value, BinaryOp):
            return _binary(value.op, self._eval(value.left), self._eval(value.right))
        if isinstance(value, UnaryOp):
            return _unary(value.op, self._eval(value.operand), value.dtype)
        if isinstance(value, Select):
            condition = self._eval(value.condition)
            if torch.is_tensor(condition) and condition.numel() != 1:
                return torch.where(
                    condition.bool(), self._eval(value.if_true), self._eval(value.if_false)
                )
            if _scalar_bool(condition):
                return self._eval(value.if_true)
            return self._eval(value.if_false)
        if isinstance(value, tuple):
            return tuple(self._eval(item) for item in value)
        if isinstance(value, list):
            return [self._eval(item) for item in value]
        return value

    def _eval_reduce(self, reduce: Reduce) -> Any:
        axes = list(reduce.axes)
        names: list[str] = []
        extents: list[int] = []
        explicit_extents = _as_extent_list(reduce.extent, len(axes))

        for index, axis in enumerate(axes):
            if isinstance(axis, LoopVar):
                name = axis.name
                extent = axis.extent
            else:
                name = str(axis)
                extent = None
            if explicit_extents is not None:
                extent = explicit_extents[index]
            if extent is None:
                if name in self._loop_extents:
                    extent = self._loop_extents[name]
                elif name in self.shape_values:
                    extent = self.shape_values[name]
                else:
                    raise KeyError(
                        f"Reduction axis {name!r} has no extent in the reference "
                        "interpreter"
                    )
            names.append(name)
            extents.append(int(self._eval_extent(extent)))

        saved = {name: self.locals.get(name, _MISSING) for name in names}
        accumulator: Any = _MISSING
        try:
            for coordinates in itertools.product(*(range(extent) for extent in extents)):
                for name, coordinate in zip(names, coordinates):
                    self.locals[name] = coordinate
                item = self._eval(reduce.value)
                accumulator = _reduce_step(reduce.op, accumulator, item)
        finally:
            for name, value in saved.items():
                if value is _MISSING:
                    self.locals.pop(name, None)
                else:
                    self.locals[name] = value

        if accumulator is _MISSING:
            return _reduce_identity(reduce.op)
        return accumulator

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _eval_index(self, index: Any) -> Any:
        if isinstance(index, Index):
            values = tuple(self._eval(component) for component in index.components)
        elif isinstance(index, (tuple, list)):
            values = tuple(self._eval(component) for component in index)
        elif index in (None, ()):
            values = ()
        else:
            values = (self._eval(index),)
        return tuple(_index_component(item) for item in values)

    def _allocate(self, buffer: Any) -> torch.Tensor:
        shape = tuple(self._resolve_dim(dim) for dim in buffer.shape)
        return torch.empty(shape, dtype=buffer.dtype, device=buffer.device)

    def _resolve_dim(self, dim: Any) -> int:
        if isinstance(dim, bool):
            return int(dim)
        if isinstance(dim, int):
            return dim
        if isinstance(dim, str):
            if dim not in self.shape_values:
                raise KeyError(f"Shape parameter {dim!r} has no runtime value")
            return int(self.shape_values[dim])
        # Symbolic expressions are resolved through a ShapeEnv when supplied.
        name = getattr(dim, "name", None)
        if name and name in self.shape_values:
            return int(self.shape_values[name])
        env = self.program.attrs.get("shape_env")
        if env is not None:
            return int(env.evaluate(dim, self.shape_values))
        raise KeyError(f"Cannot resolve symbolic dimension {dim!r}")

    def _eval_extent(self, extent: Any) -> int:
        if isinstance(extent, bool):
            return int(extent)
        if isinstance(extent, int):
            return extent
        if isinstance(extent, str):
            if extent not in self.shape_values:
                raise KeyError(f"Shape parameter {extent!r} has no runtime value")
            return int(self.shape_values[extent])
        return int(self._eval(extent))

    def _check_runtime_rank(self, buffer: Any, tensor: torch.Tensor) -> None:
        if tensor.ndim != buffer.rank:
            raise ValueError(
                f"Input {buffer.name!r} expects rank {buffer.rank}, got {tensor.ndim}"
            )

    def _normalize_shape_values(self, values: Mapping[str, Any] | None) -> dict[str, int]:
        result: dict[str, int] = {}
        for item in self.program.shape_params:
            if isinstance(item, tuple) and len(item) == 2:
                name, dim = item
                if isinstance(dim, int):
                    result[str(name)] = dim
        for name, value in (values or {}).items():
            result[str(name)] = int(value)
        return result


# ---------------------------------------------------------------------------
# Expression helpers
# ---------------------------------------------------------------------------


_MISSING = object()


def _as_tensor(value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        return value
    return torch.as_tensor(value)


def _index_component(value: Any) -> Any:
    """Normalize a scalar index component to a Python int when possible."""
    if isinstance(value, bool):
        return int(value)
    if torch.is_tensor(value) and value.ndim == 0:
        return int(value.item())
    return value


def _scalar_bool(value: Any) -> bool:
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError("A condition must be a scalar or a broadcastable mask")
        return bool(value.item())
    return bool(value)


def _as_extent_list(extent: Any, count: int) -> list[Any] | None:
    if extent is None:
        return None
    if isinstance(extent, (tuple, list)):
        if len(extent) != count:
            raise ValueError(
                f"Reduction extent has {len(extent)} entries for {count} axes"
            )
        return list(extent)
    return [extent] * count


def _binary(op: str, left: Any, right: Any) -> Any:
    if op == "add":
        return left + right
    if op == "sub":
        return left - right
    if op == "mul":
        return left * right
    if op == "div":
        return left / right
    if op == "floordiv":
        return left // right
    if op == "mod":
        return left % right
    if op == "pow":
        return left ** right
    if op == "lt":
        return left < right
    if op == "le":
        return left <= right
    if op == "gt":
        return left > right
    if op == "ge":
        return left >= right
    if op == "eq":
        return left == right
    if op == "ne":
        return left != right
    if op == "max":
        return torch.maximum(left, right) if torch.is_tensor(left) or torch.is_tensor(right) else max(left, right)
    if op == "min":
        return torch.minimum(left, right) if torch.is_tensor(left) or torch.is_tensor(right) else min(left, right)
    if op == "and":
        return torch.logical_and(left, right) if torch.is_tensor(left) or torch.is_tensor(right) else (left and right)
    if op == "or":
        return torch.logical_or(left, right) if torch.is_tensor(left) or torch.is_tensor(right) else (left or right)
    if op == "matmul":
        return left @ right
    raise NotImplementedError(f"Unsupported binary op {op!r}")


def _unary(op: str, operand: Any, dtype: Any = None) -> Any:
    if op == "cast":
        if dtype is None:
            return operand
        if torch.is_tensor(operand):
            return operand.to(dtype)
        return torch.as_tensor(operand).to(dtype).item()
    if op == "neg":
        return -operand
    if op == "abs":
        return torch.abs(operand) if torch.is_tensor(operand) else abs(operand)
    if op == "exp":
        return torch.exp(operand)
    if op == "log":
        return torch.log(operand)
    if op == "sqrt":
        return torch.sqrt(operand)
    if op == "rsqrt":
        return torch.rsqrt(operand)
    if op == "erf":
        return torch.erf(operand)
    if op == "tanh":
        return torch.tanh(operand)
    if op == "sigmoid":
        return torch.sigmoid(operand)
    if op == "relu":
        return torch.relu(operand)
    if op == "silu":
        return torch.nn.functional.silu(operand)
    if op == "gelu":
        return torch.nn.functional.gelu(operand)
    if op == "gelu_tanh":
        return torch.nn.functional.gelu(operand, approximate="tanh")
    if op == "cos":
        return torch.cos(operand)
    if op == "sin":
        return torch.sin(operand)
    if op == "reciprocal":
        return torch.reciprocal(operand)
    if op == "not":
        return torch.logical_not(operand) if torch.is_tensor(operand) else not operand
    raise NotImplementedError(f"Unsupported unary op {op!r}")


def _reduce_step(op: str, accumulator: Any, item: Any) -> Any:
    if accumulator is _MISSING:
        return item
    if op == "sum":
        return accumulator + item
    if op == "prod":
        return accumulator * item
    if op == "max":
        if torch.is_tensor(accumulator) or torch.is_tensor(item):
            return torch.maximum(accumulator, item)
        return max(accumulator, item)
    if op == "min":
        if torch.is_tensor(accumulator) or torch.is_tensor(item):
            return torch.minimum(accumulator, item)
        return min(accumulator, item)
    raise NotImplementedError(f"Unsupported reduction op {op!r}")


def _reduce_identity(op: str) -> Any:
    if op == "sum":
        return 0
    if op == "prod":
        return 1
    raise ValueError(f"Reduction {op!r} over an empty domain has no identity")


def run_loop_ir(
    program: Program,
    inputs: Any,
    *,
    constants: Mapping[str, Any] | None = None,
    workspaces: Mapping[str, Any] | None = None,
    shape_values: Mapping[str, Any] | None = None,
) -> Any:
    """Convenience entry point matching the T5 interface.

    ``inputs`` may be a sequence in program input order or a mapping keyed by
    buffer name.
    """
    if isinstance(inputs, Mapping):
        values = [inputs[buffer.name] for buffer in program.inputs]
    elif torch.is_tensor(inputs):
        values = [inputs]
    else:
        values = list(inputs)
    interpreter = LoopInterpreter(program, constants=constants, shape_values=shape_values)
    return interpreter.run(*values, workspaces=workspaces)


__all__ = ["LoopInterpreter", "run_loop_ir"]
