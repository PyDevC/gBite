"""Debug serialization for graphs.

The JSON dump is intended for bug reports and tooling; it records debug names,
semantic operation attributes, operand/output ids, and metadata. It is not a
round-trip program format and does not capture Python object identity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .key import _canonical
from .metadata import Layout, Meta

if TYPE_CHECKING:
    from .graph import Graph, Node, Value


def graph_to_dict(graph: "Graph") -> dict[str, Any]:
    """Return a JSON-serializable description of the graph."""
    return {
        "inputs": [_value_data(value) for value in graph.inputs],
        "constants": [
            {
                **_value_data(value),
                "binding_path": value.binding_path,
            }
            for value in graph.constants.values()
        ],
        "nodes": [_node_data(node) for node in graph.nodes],
        "outputs": [value.id for value in graph.outputs],
    }


def graph_to_json(graph: "Graph", *, indent: int | None = 2) -> str:
    """Return a pretty-printed JSON description of the graph."""
    import json

    return json.dumps(
        _canonical(graph_to_dict(graph)),
        indent=indent,
        sort_keys=False,
        ensure_ascii=True,
    )


def graph_to_text(graph: "Graph") -> str:
    """Return a compact, human-readable text dump of the graph."""
    lines = [
        f"graph inputs={len(graph.inputs)} constants={len(graph.constants)} "
        f"nodes={len(graph.nodes)} outputs={len(graph.outputs)}"
    ]
    for value in graph.inputs:
        lines.append(f"  %{value.id} = input {value.name!r}: {_meta_text(value.meta)}")
    for value in graph.constants.values():
        binding = (
            f" binding={value.binding_path!r}" if value.binding_path is not None else ""
        )
        lines.append(
            f"  %{value.id} = constant {value.name!r}: {_meta_text(value.meta)}"
            f"{binding}"
        )
    for node in graph.nodes:
        lhs = ", ".join(f"%{value.id}" for value in node.outputs)
        operands = ", ".join(f"%{value.id}" for value in node.operands)
        details = []
        if node.attrs:
            details.append(f"attrs={_canonical(node.attrs)!r}")
        op_attrs = _op_attrs_data(node.op)
        if op_attrs:
            details.append(f"op_attrs={op_attrs!r}")
        suffix = f" {' '.join(details)}" if details else ""
        lines.append(
            f"  {lhs} = {_op_text(node.op)}({operands}){suffix}"
        )
    outputs = ", ".join(f"%{value.id}" for value in graph.outputs)
    lines.append(f"  return {outputs}")
    return "\n".join(lines)


def _value_data(value: "Value") -> dict[str, Any]:
    return {
        "id": value.id,
        "name": value.name,
        "meta": _meta_data(value.meta),
    }


def _node_data(node: "Node") -> dict[str, Any]:
    return {
        "id": node.id,
        "name": node.name,
        "op": _op_text(node.op),
        "op_attrs": _op_attrs_data(node.op),
        "attrs": _canonical(node.attrs),
        "operands": [value.id for value in node.operands],
        "outputs": [_value_data(value) for value in node.outputs],
        "provenance": _provenance_data(node.provenance),
    }


def _meta_data(meta: Meta) -> dict[str, Any]:
    return {
        "shape": _canonical(meta.shape),
        "dtype": str(meta.dtype),
        "device": str(meta.device),
        "layout": _layout_data(meta.layout),
    }


def _layout_data(layout: Layout | None) -> dict[str, Any] | None:
    if layout is None:
        return None
    return {
        "strides": _canonical(layout.strides),
        "offset": layout.offset,
        "order": _canonical(layout.order),
    }


def _meta_text(meta: Meta) -> str:
    return f"{meta.dtype}{list(meta.shape)} @{meta.device}"


def _op_text(op: Any) -> str:
    name = type(op).__name__
    variant = getattr(op, "op", None)
    if variant is not None and hasattr(variant, "name"):
        return f"{name}.{variant.name}"
    return name


def _op_attrs_data(op: Any) -> Any:
    structural = getattr(op, "structural_attrs", None)
    if callable(structural):
        try:
            return _canonical(structural())
        except Exception:
            return None
    return None


def _provenance_data(provenance: Any) -> Any:
    if provenance is None or isinstance(provenance, (str, int, float, bool)):
        return provenance
    name = getattr(provenance, "name", None)
    data: dict[str, Any] = {"type": type(provenance).__name__}
    if name is not None:
        data["name"] = str(name)
    else:
        data["repr"] = repr(provenance)[:240]
    return data
