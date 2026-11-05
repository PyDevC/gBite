"""Provenance records that connect IR nodes back to FX nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FxProvenance:
    """The FX node that produced an IR node."""

    name: str
    target: str
    op: str
    lineno: int | None = None

    @classmethod
    def from_node(cls, node: Any) -> "FxProvenance":
        stack = getattr(node, "meta", {}).get("stack_trace")
        lineno = None
        if isinstance(stack, str):
            for line in stack.splitlines():
                line = line.strip()
                if line.startswith("File "):
                    parts = line.split(",")
                    for part in parts:
                        part = part.strip()
                        if part.startswith("line "):
                            try:
                                lineno = int(part.split()[1])
                            except (IndexError, ValueError):
                                pass
                    break
        return cls(
            name=str(getattr(node, "name", "")),
            target=str(getattr(node, "target", "")),
            op=str(getattr(node, "op", "")),
            lineno=lineno,
        )

    def __str__(self) -> str:
        return f"{self.name} ({self.op}: {self.target})"
