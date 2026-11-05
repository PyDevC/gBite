"""Classification of FX targets into gBite lowering routes.

The route table is deliberately explicit: a target is either registered as
compute, tensor, layout, constant, fallback, or reject. Unknown targets are
fallback by default; in-place and ``out=`` variants are rejected because the
first stage has no mutation support.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from enum import Enum, auto
from types import MappingProxyType
from typing import Any, Callable, Iterable

from .errors import LoweringError


class OpRoute(Enum):
    COMPUTE = auto()
    TENSOR = auto()
    LAYOUT = auto()
    CONSTANT = auto()
    FALLBACK = auto()
    REJECT = auto()


@dataclass(frozen=True)
class Route:
    """The route and optional lowering for one FX target."""

    kind: OpRoute
    lowering: Callable[..., Any] | None = None
    note: str = ""


_ROUTES: dict[Any, Route] = {}

_MUTATING_OPERATORS = {
    operator.iadd,
    operator.isub,
    operator.imul,
    operator.itruediv,
    operator.ipow,
    operator.ifloordiv,
    operator.imod,
    operator.imatmul,
}


def register_route(
    target: Any,
    kind: OpRoute,
    lowering: Callable[..., Any] | None = None,
    note: str = "",
) -> None:
    """Register a route for one or more FX targets.

    Registering the same target twice is an error: it almost always means a
    lowering was accidentally installed twice (the old dropout registration
    bug was exactly this).
    """
    targets = expand_targets(target)
    if not targets:
        raise ValueError(f"register_route received no targets: {target!r}")
    for item in targets:
        if item in _ROUTES:
            raise ValueError(f"Route already registered for target {item!r}")
        _ROUTES[item] = Route(kind, lowering, note)


def register_routes(
    targets: Iterable[Any],
    kind: OpRoute,
    lowering: Callable[..., Any] | None = None,
    note: str = "",
) -> None:
    for target in targets:
        register_route(target, kind, lowering, note)


def route_for(target: Any) -> Route:
    """Return the route for ``target``; unknown targets fall back."""
    if target in _ROUTES:
        return _ROUTES[target]
    if is_mutating_target(target):
        return Route(OpRoute.REJECT, note="in-place or out= target")
    return Route(OpRoute.FALLBACK)


def require_route(target: Any, *, node: Any = None) -> Route:
    """Return a non-rejected, non-fallback route or raise ``LoweringError``."""
    route = route_for(target)
    if route.kind is OpRoute.REJECT:
        raise LoweringError(
            f"Target {target!r} mutates its input; mutation is not supported",
            node=node,
            target=target,
        )
    if route.kind is OpRoute.FALLBACK:
        raise LoweringError(
            f"No lowering registered for {target!r}",
            node=node,
            target=target,
        )
    return route


def registered_routes() -> MappingProxyType:
    """Read-only view of the route table (for diagnostics and tests)."""
    return MappingProxyType(_ROUTES)


def is_mutating_target(target: Any) -> bool:
    if target in _MUTATING_OPERATORS:
        return True

    schema = getattr(target, "_schema", None)
    if schema is not None:
        name = str(getattr(schema, "name", "")).split("::")[-1]
        overload = str(getattr(schema, "overload_name", ""))
        return (
            _part_is_mutating(name)
            or _part_is_mutating(overload)
            or overload == "out"
        )

    text = target if isinstance(target, str) else str(target)
    # FX method targets are bare names ("add_"); call_function targets are
    # dotted operation names ("aten.add_.Tensor").
    parts = text.split(".")
    return any(_part_is_mutating(part) for part in parts) or "out" in parts


def _part_is_mutating(part: str) -> bool:
    if not part or (part.startswith("__") and part.endswith("__")):
        return False
    return part.endswith("_")


def expand_targets(target: Any) -> list[Any]:
    """Expand OpOverloadPackets into their non-out overloads."""
    if isinstance(target, (list, tuple, set, frozenset)):
        pending = list(target)
    else:
        pending = [target]

    expanded: list[Any] = []
    seen: set[Any] = set()
    while pending:
        item = pending.pop(0)
        if item in seen:
            continue
        seen.add(item)

        packet_type = getattr(torch_ops(), "OpOverloadPacket", ())
        if packet_type and isinstance(item, packet_type):
            for overload in item.op_overloads():
                if _is_out_overload(overload):
                    continue
                pending.append(overload)
            continue
        expanded.append(item)
    return expanded


def torch_ops() -> Any:
    """Small indirection so tests can inspect routing without torch internals."""
    import torch

    return torch._ops


def _is_out_overload(overload: Any) -> bool:
    schema = getattr(overload, "_schema", None)
    return getattr(schema, "overload_name", "") == "out"
