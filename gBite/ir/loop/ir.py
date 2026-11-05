"""Loop IR types for the imperative super-program."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Barrier:
    pass


@dataclass
class Load:
    buffer: Any
    index: Any
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Store:
    buffer: Any
    index: Any
    value: Any
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Alloc:
    scope: str
    shape: Any
    dtype: Any = None
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Reduce:
    axis: Any
    op: Any
    scope: str = "block"
    value: Any = None
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Parallel:
    domain: Any
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Serial:
    domain: Any
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class If:
    cond: Any
    then_body: list[Any] = field(default_factory=list)
    else_body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Repeat:
    count: Any
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class While:
    cond: Any
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Call:
    name: str
    args: tuple[Any, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Phase:
    name: str = ""
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Kernel:
    name: str
    body: list[Any] = field(default_factory=list)
    inputs: list[Any] = field(default_factory=list)
    outputs: list[Any] = field(default_factory=list)
    workspaces: list[Any] = field(default_factory=list)
    shape_params: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    provenance: Any = None


@dataclass
class Program:
    shape_params: list[Any] = field(default_factory=list)
    buffers: dict[str, list[Any]] = field(default_factory=dict)
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)

    def verify(self) -> None:
        def walk(items, in_device_loop=False, in_phase=False):
            for item in items:
                if isinstance(item, Barrier):
                    if in_device_loop:
                        raise ValueError("Barrier inside device loop is not allowed")
                    continue
                elif isinstance(item, (Parallel, Serial)):
                    walk(getattr(item, "body", []), in_device_loop=True, in_phase=in_phase)
                    continue
                elif isinstance(item, Phase):
                    walk(getattr(item, "body", []), in_device_loop=False, in_phase=True)
                    continue
                elif isinstance(item, Repeat):
                    walk(getattr(item, "body", []), in_device_loop=False, in_phase=False)
                    continue
                elif isinstance(item, While):
                    walk(getattr(item, "body", []), in_device_loop=False, in_phase=False)
                    continue
                elif hasattr(item, "body") and not isinstance(item, (Load, Store, Alloc, Reduce, Call)):
                    walk(getattr(item, "body", []), in_device_loop=in_device_loop, in_phase=in_phase)
                    continue
                elif hasattr(item, "then_body"):
                    walk(getattr(item, "then_body", []), in_device_loop=in_device_loop, in_phase=in_phase)
                    walk(getattr(item, "else_body", []), in_device_loop=in_device_loop, in_phase=in_phase)
                    continue

        walk(self.body)

    def print(self) -> str:
        lines = []
        lines.append("Program(")
        for item in self.body:
            lines.append(f"  {item}")
        lines.append(")")
        return "\n".join(lines)

