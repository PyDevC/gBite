"""Triton Blocked IR.

This is the backend-specific expression of Block IR.  It is deliberately close
to Python Triton so code generation is mechanical, but the IR itself never
imports Triton: it is a small, printable, serializable data structure.

The first stage supports the constructs needed by pointwise and reduction
kernels: program ids, aranges, loads/stores, masks, arithmetic, casts,
selects, block reductions, and the structured loop/if statements that later
lowerings will use.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

import torch

from gBite.block.target import Target
from gBite.ir.loop import Buffer


class TritonIRError(ValueError):
    """A Triton Blocked IR record is malformed or unsupported."""


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Const:
    value: Any
    dtype: Any = None


@dataclass(frozen=True)
class Var:
    name: str
    shape: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))


@dataclass(frozen=True)
class ProgramId:
    axis: int


@dataclass(frozen=True)
class NumPrograms:
    axis: int


@dataclass(frozen=True)
class Arange:
    start: Any
    end: Any


@dataclass(frozen=True)
class Binary:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class Unary:
    op: str
    operand: Any
    dtype: Any = None


@dataclass(frozen=True)
class Where:
    condition: Any
    if_true: Any
    if_false: Any


@dataclass(frozen=True)
class Cast:
    operand: Any
    dtype: Any


@dataclass(frozen=True)
class ExpandDims:
    value: Any
    axis: int


@dataclass(frozen=True)
class Reshape:
    value: Any
    shape: tuple[Any, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))


@dataclass(frozen=True)
class Broadcast:
    value: Any
    shape: tuple[Any, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))


@dataclass(frozen=True)
class Load:
    buffer: str
    offset: Any
    mask: Any = None
    other: Any = None


@dataclass(frozen=True)
class Reduce:
    op: str
    value: Any
    axis: int

    def __post_init__(self) -> None:
        if self.op not in {"sum", "max", "min", "prod", "xor_sum"}:
            raise TritonIRError(f"Unsupported Triton reduction op {self.op!r}")


@dataclass(frozen=True)
class Dot:
    left: Any
    right: Any
    acc: Any = None
    input_precision: str | None = None


@dataclass(frozen=True)
class Zeros:
    """A block-shaped zero tensor, used to seed a dot accumulator."""

    shape: tuple[Any, ...]
    dtype: Any = torch.float32

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))


# ---------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Let:
    name: str
    value: Any


@dataclass(frozen=True)
class Store:
    buffer: str
    offset: Any
    value: Any
    mask: Any = None


@dataclass(frozen=True)
class If:
    condition: Any
    then_body: tuple[Any, ...] = ()
    else_body: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "then_body", tuple(self.then_body))
        object.__setattr__(self, "else_body", tuple(self.else_body))


@dataclass(frozen=True)
class StaticRange:
    var: str
    start: Any
    end: Any
    step: Any
    body: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "body", tuple(self.body))


@dataclass(frozen=True)
class Range:
    var: str
    start: Any
    end: Any
    step: Any
    body: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "body", tuple(self.body))


@dataclass(frozen=True)
class Barrier:
    """A cooperative-launch barrier; reserved for later stages."""


# ---------------------------------------------------------------------------
# Shapes and printing
# ---------------------------------------------------------------------------


def broadcast_shape(*shapes: Iterable[Any]) -> tuple[Any, ...]:
    """Return the broadcast shape of ``shapes`` or raise on a conflict."""

    result: tuple[Any, ...] = ()
    for shape in shapes:
        shape = tuple(shape)
        if not shape:
            continue
        if not result:
            result = shape
            continue
        rank = max(len(result), len(shape))
        left = (1,) * (rank - len(result)) + result
        right = (1,) * (rank - len(shape)) + shape
        merged: list[Any] = []
        for a, b in zip(left, right):
            if a == 1:
                merged.append(b)
            elif b == 1:
                merged.append(a)
            elif a == b:
                merged.append(a)
            else:
                raise TritonIRError(
                    f"Cannot broadcast shapes {result!r} and {shape!r}"
                )
        result = tuple(merged)
    return result


def shape_of(expr: Any) -> tuple[Any, ...]:
    """Return the block shape of an expression."""

    if isinstance(expr, (Const, ProgramId, NumPrograms)):
        return ()
    if isinstance(expr, Var):
        return tuple(expr.shape)
    if isinstance(expr, Arange):
        return (int(expr.end) - int(expr.start),)
    if isinstance(expr, Binary):
        return broadcast_shape(shape_of(expr.left), shape_of(expr.right))
    if isinstance(expr, Unary):
        return shape_of(expr.operand)
    if isinstance(expr, Where):
        return broadcast_shape(
            shape_of(expr.condition),
            shape_of(expr.if_true),
            shape_of(expr.if_false),
        )
    if isinstance(expr, Cast):
        return shape_of(expr.operand)
    if isinstance(expr, ExpandDims):
        value = shape_of(expr.value)
        return value[: expr.axis] + (1,) + value[expr.axis :]
    if isinstance(expr, Reshape):
        return tuple(expr.shape)
    if isinstance(expr, Broadcast):
        return tuple(expr.shape)
    if isinstance(expr, Load):
        return shape_of(expr.offset)
    if isinstance(expr, Reduce):
        value = shape_of(expr.value)
        if expr.axis < 0 or expr.axis >= len(value):
            raise TritonIRError(
                f"Reduction axis {expr.axis} is out of range for {value!r}"
            )
        return value[: expr.axis] + value[expr.axis + 1 :]
    if isinstance(expr, Dot):
        left = shape_of(expr.left)
        right = shape_of(expr.right)
        return (left[0], right[-1])
    if isinstance(expr, Zeros):
        return tuple(expr.shape)
    if isinstance(expr, (tuple, list)):
        return tuple(shape_of(item) for item in expr)
    return ()


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "None"
    return repr(value)


def expr_text(expr: Any) -> str:
    """Stable, Triton-free textual form for golden tests and error dumps."""

    if isinstance(expr, Const):
        return _literal(expr.value)
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, ProgramId):
        return f"program_id({expr.axis})"
    if isinstance(expr, NumPrograms):
        return f"num_programs({expr.axis})"
    if isinstance(expr, Arange):
        return f"arange({expr_text(expr.start)}, {expr_text(expr.end)})"
    if isinstance(expr, Binary):
        return f"({expr_text(expr.left)} {expr.op} {expr_text(expr.right)})"
    if isinstance(expr, Unary):
        return f"{expr.op}({expr_text(expr.operand)})"
    if isinstance(expr, Where):
        return (
            f"where({expr_text(expr.condition)}, {expr_text(expr.if_true)}, "
            f"{expr_text(expr.if_false)})"
        )
    if isinstance(expr, Cast):
        return f"cast({expr_text(expr.operand)}, {expr.dtype})"
    if isinstance(expr, ExpandDims):
        return f"expand_dims({expr_text(expr.value)}, axis={expr.axis})"
    if isinstance(expr, Reshape):
        return f"reshape({expr_text(expr.value)}, {expr.shape})"
    if isinstance(expr, Broadcast):
        return f"broadcast({expr_text(expr.value)}, {expr.shape})"
    if isinstance(expr, Load):
        extras = ""
        if expr.mask is not None:
            extras += f", mask={expr_text(expr.mask)}"
        if expr.other is not None:
            extras += f", other={_literal(expr.other)}"
        return f"load({expr.buffer}, {expr_text(expr.offset)}{extras})"
    if isinstance(expr, Reduce):
        return f"{expr.op}({expr_text(expr.value)}, axis={expr.axis})"
    if isinstance(expr, Dot):
        extras = ""
        if expr.acc is not None:
            extras += f", acc={expr_text(expr.acc)}"
        if expr.input_precision is not None:
            extras += f", precision={expr.input_precision}"
        return f"dot({expr_text(expr.left)}, {expr_text(expr.right)}{extras})"
    if isinstance(expr, Zeros):
        return f"zeros({expr.shape}, {expr.dtype})"
    return repr(expr)


def stmt_text(stmt: Any, indent: int = 0) -> str:
    pad = " " * indent
    if isinstance(stmt, Let):
        return f"{pad}{stmt.name} = {expr_text(stmt.value)}"
    if isinstance(stmt, Store):
        mask = "" if stmt.mask is None else f", mask={expr_text(stmt.mask)}"
        return (
            f"{pad}store({stmt.buffer}, {expr_text(stmt.offset)}, "
            f"{expr_text(stmt.value)}{mask})"
        )
    if isinstance(stmt, If):
        lines = [f"{pad}if {expr_text(stmt.condition)}:"]
        lines.extend(stmt_text(item, indent + 4) for item in stmt.then_body)
        if stmt.else_body:
            lines.append(f"{pad}else:")
            lines.extend(stmt_text(item, indent + 4) for item in stmt.else_body)
        return "\n".join(lines)
    if isinstance(stmt, (StaticRange, Range)):
        kind = "static_range" if isinstance(stmt, StaticRange) else "range"
        lines = [
            f"{pad}for {stmt.var} in {kind}("
            f"{expr_text(stmt.start)}, {expr_text(stmt.end)}, "
            f"{expr_text(stmt.step)}):"
        ]
        lines.extend(stmt_text(item, indent + 4) for item in stmt.body)
        return "\n".join(lines)
    if isinstance(stmt, Barrier):
        return f"{pad}barrier()"
    return f"{pad}{stmt!r}"


# ---------------------------------------------------------------------------
# Manifest records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TritonParam:
    """One generated kernel argument."""

    name: str
    param_name: str
    kind: str = "tensor"
    dtype: Any = None
    role: str = ""
    binding_path: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"tensor", "scalar"}:
            raise TritonIRError(f"Unknown kernel argument kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "param_name": self.param_name,
            "kind": self.kind,
            "dtype": None if self.dtype is None else str(self.dtype),
            "role": self.role,
            "binding_path": self.binding_path,
        }


@dataclass(frozen=True)
class ConstexprSpec:
    name: str
    param_name: str
    value: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "param_name": self.param_name,
            "value": self.value,
        }


@dataclass(frozen=True)
class KernelManifest:
    """The callable contract for one generated kernel."""

    name: str
    tensor_args: tuple[TritonParam, ...] = ()
    scalar_args: tuple[TritonParam, ...] = ()
    constexprs: tuple[ConstexprSpec, ...] = ()
    grid: tuple[Any, ...] = ()
    num_warps: int = 1
    num_stages: int = 1
    source_name: str = ""
    shape_params: tuple[str, ...] = ()
    workspaces: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "tensor_args", tuple(self.tensor_args))
        object.__setattr__(self, "scalar_args", tuple(self.scalar_args))
        object.__setattr__(self, "constexprs", tuple(self.constexprs))
        object.__setattr__(self, "grid", tuple(self.grid))
        object.__setattr__(self, "shape_params", tuple(self.shape_params))
        object.__setattr__(self, "workspaces", tuple(self.workspaces))

    @property
    def args(self) -> tuple[TritonParam, ...]:
        return self.tensor_args + self.scalar_args

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tensor_args": [arg.to_dict() for arg in self.tensor_args],
            "scalar_args": [arg.to_dict() for arg in self.scalar_args],
            "constexprs": [item.to_dict() for item in self.constexprs],
            "grid": [_dim_data(item) for item in self.grid],
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "source_name": self.source_name,
            "shape_params": list(self.shape_params),
            "workspaces": list(self.workspaces),
        }


@dataclass(frozen=True)
class BufferSpec:
    """Serializable buffer metadata consumed by the wrapper."""

    name: str
    shape: tuple[Any, ...]
    dtype: Any
    role: str
    binding_path: str | None = None
    device: Any = "cpu"
    alignment: int | None = None
    lifetime: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.lifetime is not None:
            object.__setattr__(self, "lifetime", tuple(self.lifetime))

    @classmethod
    def from_buffer(cls, buffer: Buffer) -> "BufferSpec":
        return cls(
            name=buffer.name,
            shape=tuple(buffer.shape),
            dtype=buffer.dtype,
            role=buffer.role,
            binding_path=buffer.binding_path,
            device=buffer.device,
            alignment=buffer.alignment,
            lifetime=getattr(buffer, "lifetime", None),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": [_dim_data(dim) for dim in self.shape],
            "dtype": str(self.dtype),
            "role": self.role,
            "binding_path": self.binding_path,
            "device": str(self.device),
            "alignment": self.alignment,
            "lifetime": (
                None if self.lifetime is None else list(self.lifetime)
            ),
        }


@dataclass(frozen=True)
class ProgramManifest:
    """The whole-program contract: kernels, buffers, shapes, and source."""

    kernels: tuple[KernelManifest, ...]
    inputs: tuple[BufferSpec, ...]
    constants: tuple[BufferSpec, ...]
    outputs: tuple[BufferSpec, ...]
    workspaces: tuple[BufferSpec, ...]
    shape_params: tuple[str, ...]
    target: Target
    source: str = ""
    constraints: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "kernels", tuple(self.kernels))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "constants", tuple(self.constants))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "workspaces", tuple(self.workspaces))
        object.__setattr__(self, "shape_params", tuple(self.shape_params))
        object.__setattr__(self, "constraints", tuple(self.constraints))

    def print(self) -> str:
        lines = [
            f"TritonProgram target={self.target.name} "
            f"kernels={len(self.kernels)}"
        ]
        for kernel in self.kernels:
            args = ", ".join(arg.param_name for arg in kernel.args)
            constexprs = ", ".join(
                f"{item.param_name}={item.value!r}" for item in kernel.constexprs
            )
            grid = ", ".join(str(item) for item in kernel.grid)
            lines.append(
                f"  kernel {kernel.name}: args=[{args}] "
                f"constexprs=[{constexprs}] grid=({grid})"
            )
        lines.append(
            "  inputs: " + ", ".join(item.name for item in self.inputs)
        )
        lines.append(
            "  constants: " + ", ".join(item.name for item in self.constants)
        )
        lines.append(
            "  outputs: " + ", ".join(item.name for item in self.outputs)
        )
        lines.append(
            "  workspaces: " + ", ".join(item.name for item in self.workspaces)
        )
        lines.append(
            "  shape_params: " + ", ".join(self.shape_params)
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernels": [kernel.to_dict() for kernel in self.kernels],
            "inputs": [item.to_dict() for item in self.inputs],
            "constants": [item.to_dict() for item in self.constants],
            "outputs": [item.to_dict() for item in self.outputs],
            "workspaces": [item.to_dict() for item in self.workspaces],
            "shape_params": list(self.shape_params),
            "target": self.target.to_dict(),
            "source": self.source,
            "constraints": [repr(item) for item in self.constraints],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)


@dataclass(frozen=True)
class TritonKernel:
    """One Triton kernel: IR body plus its launch manifest."""

    name: str
    manifest: KernelManifest
    body: tuple[Any, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "body", tuple(self.body))
        object.__setattr__(self, "attrs", dict(self.attrs))

    def print(self) -> str:
        lines = [
            f"TritonKernel {self.name} "
            f"warps={self.manifest.num_warps} "
            f"stages={self.manifest.num_stages}"
        ]
        args = ", ".join(
            f"{arg.param_name}:{arg.kind}" for arg in self.manifest.args
        )
        constexprs = ", ".join(
            f"{item.param_name}={item.value!r}"
            for item in self.manifest.constexprs
        )
        grid = ", ".join(str(item) for item in self.manifest.grid)
        lines.append(f"  args: {args}")
        lines.append(f"  constexprs: {constexprs}")
        lines.append(f"  grid: ({grid})")
        lines.append("  body:")
        if not self.body:
            lines.append("    pass")
        else:
            lines.extend(stmt_text(item, 4) for item in self.body)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.print()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "manifest": self.manifest.to_dict(),
            "body": [_stmt_data(item) for item in self.body],
            "attrs": dict(self.attrs),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)


@dataclass(frozen=True)
class CodegenResult:
    source: str
    manifest: KernelManifest


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _dim_data(dim: Any) -> Any:
    if isinstance(dim, bool):
        return int(dim)
    if isinstance(dim, int):
        return dim
    if isinstance(dim, str):
        return dim
    name = getattr(dim, "name", None)
    if name is not None and type(dim).__name__ == "SymDim":
        return {"symbol": name, "id": getattr(dim, "id", None)}
    op = getattr(dim, "op", None)
    if op is not None:
        return {
            "op": op,
            "args": [_dim_data(arg) for arg in getattr(dim, "args", ())],
        }
    return repr(dim)


def _expr_data(expr: Any) -> Any:
    if isinstance(expr, Const):
        return {"op": "const", "value": expr.value}
    if isinstance(expr, Var):
        return {"op": "var", "name": expr.name, "shape": list(expr.shape)}
    if isinstance(expr, ProgramId):
        return {"op": "program_id", "axis": expr.axis}
    if isinstance(expr, NumPrograms):
        return {"op": "num_programs", "axis": expr.axis}
    if isinstance(expr, Arange):
        return {
            "op": "arange",
            "start": _expr_data(expr.start),
            "end": _expr_data(expr.end),
        }
    if isinstance(expr, Binary):
        return {
            "op": "binary",
            "name": expr.op,
            "left": _expr_data(expr.left),
            "right": _expr_data(expr.right),
        }
    if isinstance(expr, Unary):
        return {
            "op": "unary",
            "name": expr.op,
            "operand": _expr_data(expr.operand),
            "dtype": None if expr.dtype is None else str(expr.dtype),
        }
    if isinstance(expr, Where):
        return {
            "op": "where",
            "condition": _expr_data(expr.condition),
            "if_true": _expr_data(expr.if_true),
            "if_false": _expr_data(expr.if_false),
        }
    if isinstance(expr, Cast):
        return {
            "op": "cast",
            "operand": _expr_data(expr.operand),
            "dtype": str(expr.dtype),
        }
    if isinstance(expr, ExpandDims):
        return {
            "op": "expand_dims",
            "value": _expr_data(expr.value),
            "axis": expr.axis,
        }
    if isinstance(expr, Reshape):
        return {
            "op": "reshape",
            "value": _expr_data(expr.value),
            "shape": list(expr.shape),
        }
    if isinstance(expr, Broadcast):
        return {
            "op": "broadcast",
            "value": _expr_data(expr.value),
            "shape": list(expr.shape),
        }
    if isinstance(expr, Load):
        return {
            "op": "load",
            "buffer": expr.buffer,
            "offset": _expr_data(expr.offset),
            "mask": None if expr.mask is None else _expr_data(expr.mask),
            "other": expr.other,
        }
    if isinstance(expr, Reduce):
        return {
            "op": "reduce",
            "name": expr.op,
            "value": _expr_data(expr.value),
            "axis": expr.axis,
        }
    if isinstance(expr, Dot):
        return {
            "op": "dot",
            "left": _expr_data(expr.left),
            "right": _expr_data(expr.right),
            "acc": None if expr.acc is None else _expr_data(expr.acc),
            "input_precision": expr.input_precision,
        }
    if isinstance(expr, Zeros):
        return {
            "op": "zeros",
            "shape": [_dim_data(dim) for dim in expr.shape],
            "dtype": str(expr.dtype),
        }
    return repr(expr)


def _stmt_data(stmt: Any) -> Any:
    if isinstance(stmt, Let):
        return {"op": "let", "name": stmt.name, "value": _expr_data(stmt.value)}
    if isinstance(stmt, Store):
        return {
            "op": "store",
            "buffer": stmt.buffer,
            "offset": _expr_data(stmt.offset),
            "value": _expr_data(stmt.value),
            "mask": None if stmt.mask is None else _expr_data(stmt.mask),
        }
    if isinstance(stmt, If):
        return {
            "op": "if",
            "condition": _expr_data(stmt.condition),
            "then_body": [_stmt_data(item) for item in stmt.then_body],
            "else_body": [_stmt_data(item) for item in stmt.else_body],
        }
    if isinstance(stmt, (StaticRange, Range)):
        return {
            "op": "static_range" if isinstance(stmt, StaticRange) else "range",
            "var": stmt.var,
            "start": _expr_data(stmt.start),
            "end": _expr_data(stmt.end),
            "step": _expr_data(stmt.step),
            "body": [_stmt_data(item) for item in stmt.body],
        }
    if isinstance(stmt, Barrier):
        return {"op": "barrier"}
    return repr(stmt)


__all__ = [
    "Arange",
    "Barrier",
    "Binary",
    "Broadcast",
    "BufferSpec",
    "Cast",
    "CodegenResult",
    "Const",
    "ConstexprSpec",
    "Dot",
    "ExpandDims",
    "If",
    "KernelManifest",
    "Let",
    "Load",
    "NumPrograms",
    "ProgramId",
    "ProgramManifest",
    "Range",
    "Reduce",
    "Reshape",
    "StaticRange",
    "Store",
    "TritonIRError",
    "TritonKernel",
    "TritonParam",
    "Unary",
    "Var",
    "Where",
    "Zeros",
    "broadcast_shape",
    "expr_text",
    "shape_of",
    "stmt_text",
]
