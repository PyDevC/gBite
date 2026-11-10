"""Deterministic Python Triton source generation from Triton Blocked IR.

Codegen is a pure function of the IR and its manifest.  It never imports the
external ``triton`` package; the generated module does, at execution time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import torch

from .program import (
    Arange,
    Barrier,
    Binary,
    Broadcast,
    Cast,
    CodegenResult,
    Const,
    ExpandDims,
    If,
    Let,
    Load,
    NumPrograms,
    ProgramId,
    Range,
    Reduce,
    Reshape,
    StaticRange,
    Store,
    TritonKernel,
    Unary,
    Var,
    Where,
    Dot,
    Zeros,
)


class TritonCodegenError(RuntimeError):
    """A Triton Blocked IR value cannot be rendered as Python source."""


_TL_DTYPES: dict[Any, str] = {
    torch.bool: "tl.int1",
    torch.int8: "tl.int8",
    torch.int16: "tl.int16",
    torch.int32: "tl.int32",
    torch.int64: "tl.int64",
    torch.uint8: "tl.uint8",
    torch.float16: "tl.float16",
    torch.bfloat16: "tl.bfloat16",
    torch.float32: "tl.float32",
    torch.float64: "tl.float64",
}


def dtype_text(dtype: Any) -> str:
    if dtype in _TL_DTYPES:
        return _TL_DTYPES[dtype]
    text = str(dtype)
    if text.startswith("torch."):
        return "tl." + text[len("torch.") :]
    return text


def _sanitize(name: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character == "_" else "_"
        for character in str(name)
    )
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"v_{cleaned}"
    return cleaned


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "None"
    if isinstance(value, float):
        if value != value:
            return 'float("nan")'
        if value == float("inf"):
            return 'float("inf")'
        if value == float("-inf"):
            return '-float("inf")'
    return repr(value)


_BINARY_OPS: dict[str, str] = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "floordiv": "//",
    "mod": "%",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "eq": "==",
    "ne": "!=",
    "and": "&",
    "or": "|",
    "matmul": "@",
}


def _tanh_expr(operand: str) -> str:
    """Portable ``tanh`` built from ``exp``.

    Some Triton builds (notably the AMD backend used by the user harness) do
    not expose ``tl.tanh``.  This stable form only needs ``tl.exp``,
    ``tl.abs`` and ``tl.where``, all of which are core language primitives.
    """

    return (
        f"(tl.where({operand} >= 0, 1.0, -1.0) * "
        f"(1.0 - 2.0 / (tl.exp(2.0 * tl.abs({operand})) + 1.0)))"
    )


class _Generator:
    def __init__(self, kernel: TritonKernel) -> None:
        self.kernel = kernel
        self.manifest = kernel.manifest
        self.buffer_params = {
            argument.name: argument.param_name
            for argument in self.manifest.tensor_args
        }
        self.scalar_params = {
            argument.name: argument.param_name
            for argument in self.manifest.scalar_args
        }
        self.constexpr_by_value: dict[Any, str] = {}
        for spec in self.manifest.constexprs:
            self.constexpr_by_value.setdefault(spec.value, spec.param_name)

    # -- public ---------------------------------------------------------
    def kernel_source(self) -> str:
        lines = ["@triton.jit"]
        signature = self._signature()
        lines.append(f"def {self._source_name()}({signature}):")
        if self.kernel.body:
            for statement in self.kernel.body:
                lines.extend(self._statement(statement, 1))
        else:
            lines.append("    pass")
        return "\n".join(lines)

    def source(self) -> str:
        return (
            "import torch\n"
            "import triton\n"
            "import triton.language as tl\n\n\n"
            + self.kernel_source()
            + "\n"
        )

    # -- helpers --------------------------------------------------------
    def _source_name(self) -> str:
        return _sanitize(self.manifest.source_name or self.kernel.name)

    def _signature(self) -> str:
        parts: list[str] = []
        for argument in self.manifest.tensor_args:
            parts.append(_sanitize(argument.param_name))
        for argument in self.manifest.scalar_args:
            parts.append(_sanitize(argument.param_name))
        for spec in self.manifest.constexprs:
            parts.append(f"{_sanitize(spec.param_name)}: tl.constexpr")
        return ", ".join(parts)

    def _buffer(self, name: str) -> str:
        try:
            return self.buffer_params[name]
        except KeyError as exc:
            raise TritonCodegenError(
                f"Kernel {self.kernel.name!r} references undeclared buffer "
                f"{name!r}"
            ) from exc

    def _arange_end(self, value: Any) -> str:
        if isinstance(value, int) and value in self.constexpr_by_value:
            return self.constexpr_by_value[value]
        return self._expr(value)

    # -- statements -----------------------------------------------------
    def _statement(self, statement: Any, indent: int) -> list[str]:
        pad = "    " * indent
        if isinstance(statement, Let):
            return [
                f"{pad}{_sanitize(statement.name)} = "
                f"{self._expr(statement.value)}"
            ]
        if isinstance(statement, Store):
            pointer = self._buffer(statement.buffer)
            offset = self._expr(statement.offset)
            if _is_zero(statement.offset):
                target = pointer
            else:
                target = f"{pointer} + {offset}"
            mask = (
                ""
                if statement.mask is None
                else f", mask={self._expr(statement.mask)}"
            )
            return [
                f"{pad}tl.store({target}, {self._expr(statement.value)}{mask})"
            ]
        if isinstance(statement, If):
            lines = [f"{pad}if {self._expr(statement.condition)}:"]
            if statement.then_body:
                for item in statement.then_body:
                    lines.extend(self._statement(item, indent + 1))
            else:
                lines.append(f"{pad}    pass")
            if statement.else_body:
                lines.append(f"{pad}else:")
                for item in statement.else_body:
                    lines.extend(self._statement(item, indent + 1))
            return lines
        if isinstance(statement, (StaticRange, Range)):
            kind = "tl.static_range" if isinstance(statement, StaticRange) else "range"
            var = _sanitize(statement.var)
            start = self._expr(statement.start)
            end = self._expr(statement.end)
            step = self._expr(statement.step)
            if _is_one(statement.step):
                header = f"{pad}for {var} in {kind}({start}, {end}):"
            else:
                header = f"{pad}for {var} in {kind}({start}, {end}, {step}):"
            lines = [header]
            if statement.body:
                for item in statement.body:
                    lines.extend(self._statement(item, indent + 1))
            else:
                lines.append(f"{pad}    pass")
            return lines
        if isinstance(statement, Barrier):
            return [f"{pad}tl.debug_barrier()"]
        raise TritonCodegenError(
            f"Kernel {self.kernel.name!r} contains unsupported statement "
            f"{statement!r}"
        )

    # -- expressions ----------------------------------------------------
    def _expr(self, expression: Any) -> str:
        # Shapes and block sizes are stored as plain Python values in the IR;
        # render them directly rather than requiring a wrapper node.
        if expression is None or isinstance(
            expression, (bool, int, float, str)
        ):
            return _literal(expression)
        if isinstance(expression, Const):
            return _literal(expression.value)
        if isinstance(expression, Var):
            name = self.scalar_params.get(expression.name, expression.name)
            return _sanitize(name)
        if isinstance(expression, ProgramId):
            return f"tl.program_id({int(expression.axis)})"
        if isinstance(expression, NumPrograms):
            return f"tl.num_programs({int(expression.axis)})"
        if isinstance(expression, Arange):
            return (
                f"tl.arange({self._expr(expression.start)}, "
                f"{self._arange_end(expression.end)})"
            )
        if isinstance(expression, Binary):
            op = _BINARY_OPS.get(expression.op)
            left = self._expr(expression.left)
            right = self._expr(expression.right)
            if expression.op == "pow":
                return self._pow(
                    expression.left,
                    left,
                    expression.right,
                    right,
                )
            if expression.op == "max":
                return f"tl.maximum({left}, {right})"
            if expression.op == "min":
                return f"tl.minimum({left}, {right})"
            if op is None:
                raise TritonCodegenError(
                    f"Unsupported binary op {expression.op!r} in kernel "
                    f"{self.kernel.name!r}"
                )
            return f"({left} {op} {right})"
        if isinstance(expression, Unary):
            return self._unary(expression)
        if isinstance(expression, Where):
            return (
                f"tl.where({self._expr(expression.condition)}, "
                f"{self._expr(expression.if_true)}, "
                f"{self._expr(expression.if_false)})"
            )
        if isinstance(expression, Cast):
            return (
                f"tl.cast({self._expr(expression.operand)}, "
                f"{dtype_text(expression.dtype)})"
            )
        if isinstance(expression, ExpandDims):
            return (
                f"tl.expand_dims({self._expr(expression.value)}, "
                f"{int(expression.axis)})"
            )
        if isinstance(expression, Reshape):
            shape = ", ".join(self._expr(dim) for dim in expression.shape)
            return f"tl.reshape({self._expr(expression.value)}, ({shape}))"
        if isinstance(expression, Broadcast):
            shape = ", ".join(self._expr(dim) for dim in expression.shape)
            return f"tl.broadcast_to({self._expr(expression.value)}, ({shape}))"
        if isinstance(expression, Load):
            pointer = self._buffer(expression.buffer)
            offset = self._expr(expression.offset)
            if _is_zero(expression.offset):
                target = pointer
            else:
                target = f"{pointer} + {offset}"
            extras = ""
            if expression.mask is not None:
                extras += f", mask={self._expr(expression.mask)}"
            if expression.other is not None:
                extras += f", other={_literal(expression.other)}"
            return f"tl.load({target}{extras})"
        if isinstance(expression, Reduce):
            return self._reduce(expression)
        if isinstance(expression, Dot):
            left = self._expr(expression.left)
            right = self._expr(expression.right)
            extras = ""
            if expression.acc is not None:
                extras += f", {self._expr(expression.acc)}"
            if expression.input_precision is not None:
                extras += f", input_precision={_literal(expression.input_precision)}"
            return f"tl.dot({left}, {right}{extras})"
        if isinstance(expression, Zeros):
            shape = ", ".join(
                self._arange_end(dim) for dim in expression.shape
            )
            if len(expression.shape) == 1:
                shape += ","
            return (
                f"tl.zeros(({shape}), dtype={dtype_text(expression.dtype)})"
            )
        if isinstance(expression, (tuple, list)):
            return "(" + ", ".join(self._expr(item) for item in expression) + ")"
        raise TritonCodegenError(
            f"Kernel {self.kernel.name!r} contains unsupported expression "
            f"{expression!r}"
        )

    def _pow(
        self,
        base: Any,
        base_text: str,
        exponent: Any,
        exponent_text: str,
    ) -> str:
        """Render ``base ** exponent`` without ``tensor.__pow__``.

        Triton's ``tensor`` type does not implement ``__pow__`` in every
        build, so small integer exponents are expanded into repeated
        multiplication (which also preserves the sign of negative bases) and
        anything else goes through libdevice's ``pow``.
        """

        power: int | None = None
        if isinstance(exponent, Const) and isinstance(
            exponent.value, int
        ) and not isinstance(exponent.value, bool):
            power = int(exponent.value)
        elif isinstance(exponent, int) and not isinstance(exponent, bool):
            power = exponent
        if power is not None:
            if power == 0:
                return "1.0"
            if power == 1:
                return base_text
            if 2 <= power <= 4:
                return "(" + " * ".join([base_text] * power) + ")"
            if power == -1:
                return f"(1.0 / {base_text})"
        return f"tl.math.pow({base_text}, {exponent_text})"

    def _unary(self, expression: Unary) -> str:
        operand = self._expr(expression.operand)
        op = expression.op
        if op == "neg":
            return f"(-{operand})"
        if op == "abs":
            return f"tl.abs({operand})"
        if op == "exp":
            return f"tl.exp({operand})"
        if op == "log":
            return f"tl.log({operand})"
        if op == "sqrt":
            return f"tl.sqrt({operand})"
        if op == "rsqrt":
            return f"tl.rsqrt({operand})"
        if op == "tanh":
            return _tanh_expr(operand)
        if op == "sigmoid":
            return f"tl.sigmoid({operand})"
        if op == "relu":
            return f"tl.maximum({operand}, 0.0)"
        if op == "silu":
            return f"({operand} * tl.sigmoid({operand}))"
        if op == "gelu":
            return (
                f"(0.5 * {operand} * "
                f"(1.0 + tl.math.erf({operand} / 1.4142135623730951)))"
            )
        if op == "gelu_tanh":
            cubed = f"({operand} * {operand} * {operand})"
            argument = (
                f"(0.7978845608028654 * ({operand} + "
                f"0.044715 * {cubed}))"
            )
            return f"(0.5 * {operand} * (1.0 + {_tanh_expr(argument)}))"
        if op == "erf":
            return f"tl.math.erf({operand})"
        if op == "cos":
            return f"tl.cos({operand})"
        if op == "sin":
            return f"tl.sin({operand})"
        if op == "reciprocal":
            return f"(1.0 / {operand})"
        if op == "not":
            return f"(~{operand})"
        if op == "cast":
            return (
                f"tl.cast({operand}, {dtype_text(expression.dtype)})"
            )
        raise TritonCodegenError(
            f"Unsupported unary op {op!r} in kernel {self.kernel.name!r}"
        )

    def _reduce(self, expression: Reduce) -> str:
        value = self._expr(expression.value)
        if expression.op == "xor_sum":
            return f"tl.xor_sum({value}, axis={int(expression.axis)})"
        return f"tl.{expression.op}({value}, axis={int(expression.axis)})"


def _is_zero(value: Any) -> bool:
    return isinstance(value, Const) and value.value == 0


def _is_one(value: Any) -> bool:
    return isinstance(value, Const) and value.value == 1


def generate_source(kernel: TritonKernel) -> str:
    """Return deterministic Python source for one Triton Blocked IR kernel."""

    return _Generator(kernel).source()


def generate(kernel: TritonKernel) -> CodegenResult:
    """Return the source and manifest for one kernel."""

    return CodegenResult(source=generate_source(kernel), manifest=kernel.manifest)


def generate_program(kernels: Iterable[TritonKernel]) -> str:
    """Return a single deterministic module containing every kernel."""

    sources = [
        _Generator(kernel).kernel_source().rstrip() for kernel in kernels
    ]
    header = "import torch\nimport triton\nimport triton.language as tl\n"
    if not sources:
        return header
    return header + "\n\n\n" + "\n\n\n".join(sources) + "\n"


class TritonCodegen:
    """Compatibility facade for the old codegen entry point."""

    def __init__(self, target: Any = None) -> None:
        self.target = target

    def generate(self, kernel: TritonKernel) -> str:
        return generate_source(kernel)


def codegen(kernel: TritonKernel) -> str:
    return generate_source(kernel)


__all__ = [
    "TritonCodegen",
    "TritonCodegenError",
    "codegen",
    "dtype_text",
    "generate",
    "generate_program",
    "generate_source",
]
