"""Structural verification for :class:`gBite.graph.graph.Graph`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .errors import GraphVerifyError
from .signature import validate_signature

if TYPE_CHECKING:
    from .graph import Graph, Node, Value


def verify_graph(graph: "Graph", *, allow_dead: bool = False) -> None:
    """Validate identity, ownership, use lists, metadata, and acyclicity."""
    values = graph.values
    nodes = graph.nodes

    value_by_id: dict[int, "Value"] = {}
    node_by_id: dict[int, "Node"] = {}
    names: set[str] = set()

    # Build identity maps first. Later checks need to distinguish a real
    # producer from an object that merely happens to share an id.
    for value in values:
        if value.id in value_by_id:
            raise GraphVerifyError(f"Duplicate value id {value.id}")
        value_by_id[value.id] = value
        if value.name in names:
            raise GraphVerifyError(f"Duplicate value name {value.name!r}")
        names.add(value.name)

    for node in nodes:
        if node.id in node_by_id:
            raise GraphVerifyError(f"Duplicate node id {node.id}")
        node_by_id[node.id] = node

    input_ids = {value.id for value in graph.inputs}
    constant_ids = {value.id for value in graph.constants.values()}

    seen_inputs: set[int] = set()
    for value in graph.inputs:
        if value_by_id.get(value.id) is not value:
            raise GraphVerifyError(
                f"Graph input {value.name!r} is not in the graph"
            )
        if value.id in seen_inputs:
            raise GraphVerifyError(f"Duplicate graph input id {value.id}")
        seen_inputs.add(value.id)
        if value.producer is not None:
            raise GraphVerifyError(
                f"Graph input {value.name!r} must not have a producer"
            )
        if value.is_constant:
            raise GraphVerifyError(
                f"Graph input {value.name!r} must not be a constant"
            )

    for name, value in graph.constants.items():
        if value_by_id.get(value.id) is not value:
            raise GraphVerifyError(
                f"Constant {name!r} is not in the graph"
            )
        if not value.is_constant:
            raise GraphVerifyError(
                f"Constant entry {name!r} points at a non-constant value"
            )

    for value in values:
        if not isinstance(value.meta, object) or not hasattr(value.meta, "shape"):
            raise GraphVerifyError(f"Value {value.name!r} has invalid metadata")
        if not isinstance(value.shape, tuple):
            raise GraphVerifyError(f"Value {value.name!r} shape is not a tuple")
        if not isinstance(value.dtype, torch.dtype):
            raise GraphVerifyError(
                f"Value {value.name!r} has invalid dtype {value.dtype!r}"
            )
        if not isinstance(value.device, torch.device):
            raise GraphVerifyError(
                f"Value {value.name!r} has invalid device {value.device!r}"
            )

        if value.is_constant:
            if value.producer is not None:
                raise GraphVerifyError(
                    f"Constant {value.name!r} must not have a producer"
                )
            if value.id not in constant_ids:
                raise GraphVerifyError(
                    f"Constant {value.name!r} is not registered in graph.constants"
                )
        elif value.producer is None:
            if value.id not in input_ids:
                raise GraphVerifyError(
                    f"Value {value.name!r} has no producer and is not a graph input"
                )
        else:
            producer = node_by_id.get(value.producer.id)
            if producer is not value.producer:
                raise GraphVerifyError(
                    f"Value {value.name!r} has a producer outside the graph"
                )
            if not any(output is value for output in producer.outputs):
                raise GraphVerifyError(
                    f"Value {value.name!r} is not an output of its producer"
                )
            if producer.id not in node_by_id:
                raise GraphVerifyError(
                    f"Value {value.name!r} has a producer that is not a node"
                )

    for node in nodes:
        for index, operand in enumerate(node.operands):
            if value_by_id.get(operand.id) is not operand:
                raise GraphVerifyError(
                    f"{node.name} uses {getattr(operand, 'name', operand)!r}, "
                    "which is not in the graph"
                )

            if operand.producer is None:
                if operand.id not in input_ids and operand.id not in constant_ids:
                    raise GraphVerifyError(
                        f"{node.name} uses {operand.name!r} before it is defined"
                    )
            elif node_by_id.get(operand.producer.id) is not operand.producer:
                raise GraphVerifyError(
                    f"{node.name} uses {operand.name!r} whose producer is outside the graph"
                )

            if not any(use[0] is node and use[1] == index for use in operand.users):
                raise GraphVerifyError(
                    f"{node.name} operand {index} ({operand.name}) "
                    "is missing from its use list"
                )

        if not node.outputs:
            raise GraphVerifyError(f"{node.name} has no outputs")
        for output in node.outputs:
            if output.producer is not node:
                raise GraphVerifyError(
                    f"{node.name} output {output.name!r} does not point back to the node"
                )
            if value_by_id.get(output.id) is not output:
                raise GraphVerifyError(
                    f"{node.name} output {output.name!r} is not in the graph"
                )

        validate_signature(
            node.op,
            node.operands,
            len(node.outputs),
            error_type=GraphVerifyError,
            node_name=node.name,
        )

    for value in values:
        seen_uses: set[tuple[int, int]] = set()
        for user, index in value.users:
            if node_by_id.get(user.id) is not user:
                raise GraphVerifyError(
                    f"Use list of {value.name!r} references a node outside the graph"
                )
            if index < 0 or index >= len(user.operands):
                raise GraphVerifyError(
                    f"Use list of {value.name!r} has out-of-range operand index {index}"
                )
            if user.operands[index] is not value:
                raise GraphVerifyError(
                    f"Use list of {value.name!r} points at {user.name} operand {index}, "
                    "which is a different value"
                )
            use_key = (user.id, index)
            if use_key in seen_uses:
                raise GraphVerifyError(
                    f"Use list of {value.name!r} contains duplicate use {use_key}"
                )
            seen_uses.add(use_key)

    for value in graph.outputs:
        if value_by_id.get(value.id) is not value:
            raise GraphVerifyError(
                f"Graph output {value.name!r} is not in the graph"
            )

    if not allow_dead:
        dead = graph.dead_values()
        if dead:
            names = ", ".join(value.name for value in dead)
            raise GraphVerifyError(
                f"Dead node output(s): {names}; remove them or pass allow_dead=True"
            )

    # A cycle is a structural error regardless of whether all other fields look
    # valid. topological_sort() raises GraphError; normalize it to the verifier
    # type so callers have one exception class for structural failures.
    try:
        graph.topological_sort()
    except GraphVerifyError:
        raise
    except Exception as exc:
        raise GraphVerifyError(str(exc)) from exc
