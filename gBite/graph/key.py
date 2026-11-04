"""Deterministic structural hashing for graphs."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from enum import Enum
from typing import Any

import torch

from .metadata import Layout, Meta


def _is_value_like(obj: Any) -> bool:
    return (
        hasattr(obj, "producer")
        and hasattr(obj, "users")
        and hasattr(obj, "meta")
        and hasattr(obj, "id")
    )


def _canonical(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, torch.dtype):
        return f"dtype:{obj}"
    if isinstance(obj, torch.device):
        return ["device", obj.type, obj.index]
    if isinstance(obj, Enum):
        return f"enum:{type(obj).__name__}.{obj.name}"
    if isinstance(obj, Meta):
        return ["meta", _meta_key(obj)]
    if isinstance(obj, Layout):
        return [
            "layout",
            _canonical(obj.strides),
            obj.offset,
            _canonical(obj.order),
        ]
    if _is_value_like(obj):
        # Operands are hashed from Node.operands, not from the op's private
        # back-references. Ignoring these keeps the key stable across graphs.
        return ["value", "operand"]
    if isinstance(obj, dict):
        return {
            str(key): _canonical(value)
            for key, value in sorted(obj.items(), key=lambda item: str(item[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_canonical(value) for value in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_canonical(value) for value in obj), key=repr)
    if dataclasses.is_dataclass(obj):
        return [
            "dataclass",
            type(obj).__name__,
            _canonical(dataclasses.asdict(obj)),
        ]

    structural = getattr(obj, "structural_attrs", None)
    if callable(structural):
        return [
            "op",
            type(obj).__name__,
            _canonical(structural()),
        ]

    if hasattr(obj, "__dict__"):
        fields = {
            key: value
            for key, value in vars(obj).items()
            if not key.startswith("_") and key not in {"provenance", "name"}
        }
        return ["object", type(obj).__name__, _canonical(fields)]

    return ["repr", repr(obj)]


def _meta_key(meta: Meta) -> Any:
    layout = None
    if meta.layout is not None:
        layout = _canonical(meta.layout)
    return [
        _canonical(meta.shape),
        str(meta.dtype),
        _canonical(meta.device),
        layout,
    ]


def _op_key(op: Any) -> Any:
    structural = getattr(op, "structural_attrs", None)
    if callable(structural):
        return ["op", type(op).__name__, _canonical(structural())]
    return _canonical(op)


def _reachable_nodes(graph: Any, values: list[Any]) -> list[Any]:
    """Nodes that contribute to the requested values, in dependency order."""
    seen: set[int] = set()
    order: list[Any] = []

    def visit(value: Any) -> None:
        producer = getattr(value, "producer", None)
        if producer is None or producer.id in seen:
            return
        for operand in producer.operands:
            visit(operand)
        seen.add(producer.id)
        order.append(producer)

    for value in values:
        visit(value)
    return order


def structural_key(graph: Any) -> str:
    """Hash the graph's semantics, excluding debug names and node ids."""
    input_order = {value.id: index for index, value in enumerate(graph.inputs)}
    constant_order = {
        value.id: index for index, value in enumerate(graph.constants.values())
    }

    memo: dict[int, Any] = {}

    def value_key(value: Any) -> Any:
        if value.id in memo:
            return memo[value.id]

        if value.id in input_order:
            key = [
                "input",
                input_order[value.id],
                _meta_key(value.meta),
            ]
        elif value.id in constant_order:
            key = [
                "constant",
                constant_order[value.id],
                _meta_key(value.meta),
            ]
        else:
            producer = value.producer
            if producer is None:
                raise ValueError(f"Value {value.name!r} has no producer")
            output_index = next(
                (
                    index
                    for index, output in enumerate(producer.outputs)
                    if output is value
                ),
                None,
            )
            if output_index is None:
                raise ValueError(f"Value {value.name!r} is not a producer output")
            key = [
                "node",
                _op_key(producer.op),
                _canonical(producer.attrs),
                [value_key(operand) for operand in producer.operands],
                [_meta_key(output.meta) for output in producer.outputs],
                output_index,
            ]

        memo[value.id] = key
        return key

    outputs = [value_key(value) for value in graph.outputs]
    payload = {
        "outputs": outputs,
        "nodes": len(_reachable_nodes(graph, graph.outputs)),
        "inputs": len(graph.inputs),
        "constants": len(graph.constants),
    }
    encoded = json.dumps(_canonical(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
