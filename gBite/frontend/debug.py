"""Opt-in frontend diagnostics. Nothing here prints during compilation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def format_graph(graph: Any) -> str:
    """Return a text dump of an IR graph."""
    return graph.to_text()


def dump_graph(graph: Any, path: str | Path) -> Path:
    """Write both the text and JSON graph dumps and return the text path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(graph.to_text() + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(graph.to_json() + "\n", encoding="utf-8")
    return path


def format_report(graph: Any, *, error: Exception | None = None) -> str:
    """Return a compact diagnostic report for a lowered graph."""
    lines = [
        f"nodes={len(graph.nodes)} inputs={len(graph.inputs)} "
        f"constants={len(graph.constants)} outputs={len(graph.outputs)}"
    ]
    routes: dict[str, int] = {}
    targets: list[str] = []
    for node in graph.nodes:
        route = _node_route(node)
        routes[route] = routes.get(route, 0) + 1
        if route == "fallback":
            fallback_targets = getattr(node.op, "targets", ())
            targets.extend(str(target) for target in fallback_targets)
    if routes:
        lines.append(
            "ops=" + json.dumps(dict(sorted(routes.items())), sort_keys=True)
        )
    if targets:
        lines.append("fallback_targets=" + json.dumps(targets))
    diagnostics = getattr(graph, "diagnostics", None)
    if diagnostics:
        lines.append("frontend=" + json.dumps(diagnostics, sort_keys=True))
    if error is not None:
        lines.append(f"error={type(error).__name__}: {error}")
    return "\n".join(lines)


def _node_route(node: Any) -> str:
    """Classify an IR node for the diagnostic route table."""
    route = node.attrs.get("route") if isinstance(node.attrs, dict) else None
    if route:
        return str(route)
    op = node.op
    if type(op).__name__ == "FallbackOp":
        return "fallback"
    module = type(op).__module__
    if module.startswith("gBite.ir.compute"):
        return "compute"
    if module.startswith("gBite.ir.tensor"):
        return "tensor"
    return type(op).__name__
