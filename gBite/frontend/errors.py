"""Frontend lowering errors with enough context to locate the FX node."""

from __future__ import annotations

from typing import Any, Iterable


class LoweringError(RuntimeError):
    """Raised when an FX node cannot be lowered to IR.

    The error carries the responsible FX node, target, and a summary of the
    operand values so a diagnostic does not require reproducing the graph.
    """

    def __init__(
        self,
        message: str,
        *,
        node: Any = None,
        target: Any = None,
        operands: Iterable[Any] | None = None,
    ) -> None:
        details: list[str] = [message]
        if node is not None:
            name = getattr(node, "name", None)
            op = getattr(node, "op", None)
            if name is not None:
                details.append(f"node={name!r}")
            if op is not None:
                details.append(f"fx-op={op!r}")
        if target is not None:
            details.append(f"target={target!r}")
        if operands is not None:
            summary = _format_operands(operands)
            if summary:
                details.append(f"operands=[{summary}]")
        super().__init__(" | ".join(details))
        self.node = node
        self.target = target
        self.operands = list(operands) if operands is not None else None


def _format_operands(operands: Iterable[Any]) -> str:
    formatted: list[str] = []
    for index, operand in enumerate(operands):
        name = getattr(operand, "name", None)
        shape = getattr(operand, "shape", None)
        dtype = getattr(operand, "dtype", None)
        device = getattr(operand, "device", None)
        if name is not None and shape is not None and dtype is not None:
            formatted.append(
                f"{index}:{name}{tuple(shape)}:{dtype}@{device}"
            )
        else:
            formatted.append(f"{index}:{type(operand).__name__}")
    return ", ".join(formatted)
