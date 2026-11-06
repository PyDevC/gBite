"""Deterministic textual printer for Loop IR.

The output contains no debug names from Python, only the structural program.
It is used by diagnostics and by golden tests that must not depend on object
identity or dict ordering.
"""

from __future__ import annotations

from typing import Any, Iterable

from .ir import (
    Alloc,
    Assign,
    Barrier,
    BinaryOp,
    Call,
    Const,
    If,
    Index,
    Load,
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


_BINARY_SYMBOLS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "floordiv": "//",
    "mod": "%",
    "pow": "**",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "eq": "==",
    "ne": "!=",
    "and": "and",
    "or": "or",
}


def expr_to_text(value: Any) -> str:
    if isinstance(value, Var):
        return value.name
    if isinstance(value, Const):
        return repr(value.value)
    if isinstance(value, Load):
        return f"load({value.buffer_name}{_index_text(value.index)})"
    if isinstance(value, Reduce):
        axis = _axes_text(value.axis)
        extent = f", extent={value.extent!r}" if value.extent is not None else ""
        return (
            f"reduce({axis}, op={value.op}, scope={value.scope}"
            f"{extent}, value={expr_to_text(value.value)})"
        )
    if isinstance(value, BinaryOp):
        symbol = _BINARY_SYMBOLS.get(value.op, value.op)
        return f"({expr_to_text(value.left)} {symbol} {expr_to_text(value.right)})"
    if isinstance(value, UnaryOp):
        suffix = f"<{value.dtype}>" if value.dtype is not None else ""
        return f"{value.op}{suffix}({expr_to_text(value.operand)})"
    if isinstance(value, Select):
        return (
            f"select({expr_to_text(value.condition)}, "
            f"{expr_to_text(value.if_true)}, {expr_to_text(value.if_false)})"
        )
    if isinstance(value, Index):
        return "[" + ", ".join(expr_to_text(item) for item in value.components) + "]"
    if isinstance(value, tuple):
        return "(" + ", ".join(expr_to_text(item) for item in value) + ")"
    if isinstance(value, list):
        return "[" + ", ".join(expr_to_text(item) for item in value) + "]"
    return repr(value)


def _index_text(index: Any) -> str:
    if isinstance(index, Index):
        return "[" + ", ".join(expr_to_text(item) for item in index.components) + "]"
    if isinstance(index, (tuple, list)):
        return "[" + ", ".join(expr_to_text(item) for item in index) + "]"
    if index in (None, ()):
        return ""
    return f"[{expr_to_text(index)}]"


def _axes_text(axis: Any) -> str:
    if isinstance(axis, (tuple, list)):
        return "(" + ", ".join(_axes_text(item) for item in axis) + ")"
    name = getattr(axis, "name", axis)
    return str(name)


def program_to_text(program: Program) -> str:
    lines = ["Program("]
    if program.shape_params:
        params = ", ".join(repr(item) for item in program.shape_params)
        lines.append(f"  shape_params=[{params}]")
    for role in ("inputs", "constants", "outputs", "workspaces"):
        buffers = program.buffers.get(role, [])
        if not buffers:
            continue
        rendered = ", ".join(
            f"{buffer.name}:{buffer.dtype}{tuple(buffer.shape)}" for buffer in buffers
        )
        lines.append(f"  {role}=[{rendered}]")
    for line in _block_lines(program.body, 1):
        lines.append(line)
    lines.append(")")
    return "\n".join(lines)


def _block_lines(items: Iterable[Any], depth: int) -> list[str]:
    lines: list[str] = []
    for item in items:
        lines.extend(_statement_lines(item, depth))
    return lines


def _statement_lines(item: Any, depth: int) -> list[str]:
    pad = "  " * depth
    if isinstance(item, Phase):
        label = f"Phase {item.name!r}" if item.name else "Phase"
        lines = [f"{pad}{label} {{"]
        lines.extend(_block_lines(item.body, depth + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(item, Parallel):
        lines = [f"{pad}Parallel{_domain_text(item.domain)} {{"]
        lines.extend(_block_lines(item.body, depth + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(item, Serial):
        lines = [f"{pad}Serial{_domain_text(item.domain)} {{"]
        lines.extend(_block_lines(item.body, depth + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(item, Barrier):
        return [f"{pad}Barrier"]
    if isinstance(item, Assign):
        return [f"{pad}{item.target} = {expr_to_text(item.value)}"]
    if isinstance(item, Store):
        return [
            f"{pad}store {item.buffer_name}{_index_text(item.index)} = "
            f"{expr_to_text(item.value)}"
        ]
    if isinstance(item, Alloc):
        target = f" -> {item.target}" if item.target else ""
        return [f"{pad}alloc {item.scope}{tuple(item.shape)}{target}"]
    if isinstance(item, If):
        lines = [f"{pad}if {expr_to_text(item.cond)} {{"]
        lines.extend(_block_lines(item.then_body, depth + 1))
        if item.else_body:
            lines.append(f"{pad}}} else {{")
            lines.extend(_block_lines(item.else_body, depth + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(item, Repeat):
        lines = [f"{pad}repeat {expr_to_text(item.count)} {{"]
        lines.extend(_block_lines(item.body, depth + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(item, While):
        lines = [f"{pad}while {expr_to_text(item.cond)} {{"]
        lines.extend(_block_lines(item.body, depth + 1))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(item, Call):
        args = ", ".join(expr_to_text(arg) for arg in item.args)
        return [f"{pad}call {item.name}({args})"]
    return [f"{pad}{item!r}"]


def _domain_text(domain: Iterable[Any]) -> str:
    entries = []
    for loop_var in domain:
        if getattr(loop_var, "extent", None) is None:
            entries.append(loop_var.name)
        else:
            entries.append(f"{loop_var.name}: {expr_to_text(loop_var.extent)}")
    return "(" + ", ".join(entries) + ")"


__all__ = ["expr_to_text", "program_to_text"]
