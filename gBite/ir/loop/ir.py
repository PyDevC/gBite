"""Loop IR: one imperative bulk-synchronous super-program.

Loop IR is the single optimization region between Tensor IR and fission. It is
a sequence of phases separated by barriers, with explicit buffers, loop nests,
loads/stores, and reductions. It deliberately contains **no** tile sizes, warp
counts, shared-memory staging, or Triton syntax; those belong to Block IR and
later stages.

The expression nodes (:class:`Var`, :class:`Const`, :class:`BinaryOp`,
:class:`Load`, :class:`Reduce`) are pure values. Statements (:class:`Assign`,
:class:`Store`, :class:`If`, loops, phases) are executed in order by the phase
interpreter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import torch


# ---------------------------------------------------------------------------
# Buffers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Buffer:
    """A global buffer owned by a program.

    ``role`` is one of ``input``, ``constant``, ``output``, or ``workspace``.
    Constants are slots: ``binding_path`` identifies the runtime tensor and is
    never embedded in the IR.
    """

    name: str
    shape: tuple[Any, ...] = ()
    dtype: Any = torch.float32
    role: str = "workspace"
    binding_path: str | None = None
    device: Any = "cpu"
    alignment: int | None = None
    lifetime: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.role not in {"input", "constant", "output", "workspace"}:
            raise ValueError(f"Unknown buffer role {self.role!r}")
        if self.dtype is None:
            raise ValueError(f"Buffer {self.name!r} has no dtype")

    @property
    def rank(self) -> int:
        return len(self.shape)


@dataclass(frozen=True)
class LoopVar:
    """A loop variable and its extent (a constant or symbolic expression)."""

    name: str
    extent: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"Loop variable name must be a non-empty string, got {self.name!r}")

    def __iter__(self):
        yield self.name
        yield self.extent


def _normalize_domain(domain: Any) -> tuple[LoopVar, ...]:
    if domain is None:
        return ()
    if isinstance(domain, LoopVar):
        return (domain,)
    if isinstance(domain, str):
        return (LoopVar(domain),)
    if isinstance(domain, tuple) and len(domain) == 2 and isinstance(domain[0], str):
        return (LoopVar(domain[0], domain[1]),)
    items = []
    for item in domain:
        if isinstance(item, LoopVar):
            items.append(item)
        elif isinstance(item, str):
            items.append(LoopVar(item))
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            items.append(LoopVar(item[0], item[1]))
        else:
            raise TypeError(f"Invalid loop domain entry {item!r}")
    return tuple(items)


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Var:
    """Reference a loop variable or a phase-local SSA name."""

    name: str


@dataclass(frozen=True)
class Const:
    value: Any


@dataclass(frozen=True)
class Index:
    """An index tuple whose components may be expressions."""

    components: tuple[Any, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(self.components))


@dataclass(frozen=True)
class BinaryOp:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class UnaryOp:
    """A unary expression.

    ``dtype`` is only meaningful for ``op == "cast"``. Keeping it on the
    expression avoids introducing a separate cast statement just for dtype
    transitions introduced by decomposition.
    """

    op: str
    operand: Any
    dtype: Any = None


@dataclass(frozen=True)
class Select:
    """Predicated value: ``where(condition, if_true, if_false)``."""

    condition: Any
    if_true: Any
    if_false: Any


@dataclass(frozen=True)
class Load:
    """Read one element (or slice) of a declared buffer."""

    buffer: Buffer | str
    index: Any = ()
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def buffer_name(self) -> str:
        return self.buffer.name if isinstance(self.buffer, Buffer) else self.buffer


@dataclass(frozen=True)
class Reduce:
    """An associative reduction over one or more loop axes.

    ``axis`` is a loop-variable name, a :class:`LoopVar`, or a tuple of either.
    ``extent`` is required when the axis is not one of the enclosing loop
    variables known to the interpreter. Scopes are semantic: ``block`` reduces
    inside one program instance; ``phase``/``grid`` require the canonical
    two-phase form.
    """

    axis: Any
    op: str = "sum"
    scope: str = "block"
    value: Any = None
    extent: Any = None
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.op not in {"sum", "max", "min", "prod"}:
            raise ValueError(f"Unsupported reduction op {self.op!r}")
        if self.scope not in {"block", "phase", "grid"}:
            raise ValueError(f"Unsupported reduction scope {self.scope!r}")

    @property
    def axes(self) -> tuple[Any, ...]:
        if isinstance(self.axis, (tuple, list)):
            return tuple(self.axis)
        return (self.axis,)


# ---------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Assign:
    """Bind a phase-local SSA name to an expression value."""

    target: str
    value: Any


@dataclass(frozen=True)
class Store:
    """Write a value into a declared buffer."""

    buffer: Buffer | str
    index: Any
    value: Any
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def buffer_name(self) -> str:
        return self.buffer.name if isinstance(self.buffer, Buffer) else self.buffer


@dataclass(frozen=True)
class Alloc:
    """Allocate a local/workspace buffer.

    Scope is ``register``, ``shared``, or ``global``. Fission turns a ``global``
    allocation into a declared workspace; codegen never invents one.
    """

    scope: str
    shape: Any
    dtype: Any = None
    target: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scope not in {"register", "shared", "global"}:
            raise ValueError(f"Unsupported allocation scope {self.scope!r}")


@dataclass(frozen=True)
class Barrier:
    """Grid-wide synchronization and memory fence."""

    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Parallel:
    """A parallel iteration domain; work inside is independent per point."""

    domain: Any
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain", _normalize_domain(self.domain))
        object.__setattr__(self, "body", list(self.body))

    @property
    def vars(self) -> tuple[LoopVar, ...]:
        return self.domain


@dataclass(frozen=True)
class Serial:
    """A sequential iteration domain; order is observable."""

    domain: Any
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain", _normalize_domain(self.domain))
        object.__setattr__(self, "body", list(self.body))

    @property
    def vars(self) -> tuple[LoopVar, ...]:
        return self.domain


@dataclass(frozen=True)
class If:
    """Predicated statement sequence."""

    cond: Any
    then_body: list[Any] = field(default_factory=list)
    else_body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "then_body", list(self.then_body))
        object.__setattr__(self, "else_body", list(self.else_body))


@dataclass(frozen=True)
class Repeat:
    """Program-level repetition; may contain phases and barriers."""

    count: Any
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "body", list(self.body))


@dataclass(frozen=True)
class While:
    """Program-level conditional repetition; may contain phases and barriers."""

    cond: Any
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "body", list(self.body))


@dataclass(frozen=True)
class Call:
    """An opaque call, used only for explicit fallback or external kernels."""

    name: str
    args: tuple[Any, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(self.args))


@dataclass(frozen=True)
class Phase:
    """A parallel region beginning after the previous barrier."""

    name: str = ""
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "body", list(self.body))


# ---------------------------------------------------------------------------
# Programs and kernels
# ---------------------------------------------------------------------------


_BUFFER_ROLES = ("inputs", "constants", "outputs", "workspaces")
_ROLE_TO_KEY = {
    "input": "inputs",
    "constant": "constants",
    "output": "outputs",
    "workspace": "workspaces",
}


@dataclass
class Program:
    """The imperative super-program.

    The program owns every buffer. Values that cross a barrier are global
    buffers; values that do not are phase-local SSA temporaries.
    """

    shape_params: list[Any] = field(default_factory=list)
    buffers: dict[str, list[Buffer]] = field(default_factory=dict)
    body: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    constraints: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        normalized: dict[str, list[Buffer]] = {}
        for role, items in (self.buffers or {}).items():
            key = _ROLE_TO_KEY.get(role, role)
            normalized[key] = list(items)
        for key in _BUFFER_ROLES:
            normalized.setdefault(key, [])
        self.buffers = normalized
        self.shape_params = list(self.shape_params)
        self.body = list(self.body)
        self.constraints = list(self.constraints)

    # -- construction --------------------------------------------------
    def add_buffer(
        self,
        role: str,
        name: str,
        shape: Iterable[Any] = (),
        dtype: Any = torch.float32,
        *,
        binding_path: str | None = None,
        device: Any = "cpu",
        alignment: int | None = None,
    ) -> Buffer:
        key = _ROLE_TO_KEY.get(role, role)
        if key not in self.buffers:
            raise ValueError(f"Unknown buffer role {role!r}")
        if self.buffer(name) is not None:
            raise ValueError(f"Duplicate buffer name {name!r}")
        buffer = Buffer(
            name=name,
            shape=tuple(shape),
            dtype=dtype,
            role=role,
            binding_path=binding_path,
            device=device,
            alignment=alignment,
        )
        self.buffers[key].append(buffer)
        return buffer

    def add_shape_param(self, name: str, dim: Any = None) -> Any:
        item = (name, dim) if dim is not None else name
        self.shape_params.append(item)
        return item

    def add_phase(self, phase: Phase, *, barrier: bool = False) -> Phase:
        self.body.append(phase)
        if barrier:
            self.body.append(Barrier())
        return phase

    # -- queries -------------------------------------------------------
    @property
    def inputs(self) -> list[Buffer]:
        return self.buffers["inputs"]

    @property
    def constants(self) -> list[Buffer]:
        return self.buffers["constants"]

    @property
    def outputs(self) -> list[Buffer]:
        return self.buffers["outputs"]

    @property
    def workspaces(self) -> list[Buffer]:
        return self.buffers["workspaces"]

    def all_buffers(self) -> tuple[Buffer, ...]:
        return tuple(
            buffer for key in _BUFFER_ROLES for buffer in self.buffers.get(key, ())
        )

    def buffer(self, name: str | Buffer) -> Buffer | None:
        if isinstance(name, Buffer):
            name = name.name
        for buffer in self.all_buffers():
            if buffer.name == name:
                return buffer
        return None

    def require_buffer(self, name: str | Buffer) -> Buffer:
        buffer = self.buffer(name)
        if buffer is None:
            raise KeyError(f"Buffer {name!r} is not declared in the program")
        return buffer

    # -- validation / printing ----------------------------------------
    def verify(self) -> None:
        from .verify import verify_program

        verify_program(self)

    def print(self) -> str:
        from .printer import program_to_text

        return program_to_text(self)


@dataclass
class Kernel:
    """One final kernel after fission; still free of block scheduling data."""

    name: str
    body: list[Any] = field(default_factory=list)
    inputs: list[Buffer] = field(default_factory=list)
    outputs: list[Buffer] = field(default_factory=list)
    workspaces: list[Buffer] = field(default_factory=list)
    shape_params: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    provenance: Any = None

    def __post_init__(self) -> None:
        self.body = list(self.body)
        self.inputs = list(self.inputs)
        self.outputs = list(self.outputs)
        self.workspaces = list(self.workspaces)
        self.shape_params = list(self.shape_params)


# Backwards-compatible alias used by early scaffolding.
Kernel.__module__ = __name__


__all__ = [
    "Buffer",
    "LoopVar",
    "Var",
    "Const",
    "Index",
    "BinaryOp",
    "UnaryOp",
    "Select",
    "Load",
    "Reduce",
    "Assign",
    "Store",
    "Alloc",
    "Barrier",
    "Parallel",
    "Serial",
    "If",
    "Repeat",
    "While",
    "Call",
    "Phase",
    "Program",
    "Kernel",
]
