"""A shared SSA graph container for every IR dialect.

The frontend, Tensor IR, Compute IR, and later passes exchange values through
this container. A value has one producer, an ordered list of users, and a
``Meta`` describing its shape/dtype/device. Constants and graph inputs have no
producer; every other value is produced by a node.
"""

from __future__ import annotations

from collections import deque
from enum import Enum
from typing import Any, Iterable, Iterator

import torch

from .errors import GraphError
from .metadata import Layout, Meta
from .signature import validate_signature


class Value:
    """A typed SSA value owned by a graph."""

    __slots__ = (
        "id",
        "name",
        "producer",
        "users",
        "meta",
        "is_constant",
        "binding_path",
    )

    def __init__(
        self,
        value_id: int,
        name: str,
        meta: Meta,
        *,
        producer: "Node | None" = None,
        is_constant: bool = False,
        binding_path: str | None = None,
    ) -> None:
        if not isinstance(meta, Meta):
            raise TypeError(f"Value.meta must be a Meta, got {meta!r}")
        self.id = value_id
        self.name = name
        self.producer = producer
        self.users: list[tuple["Node", int]] = []
        self.meta = meta
        self.is_constant = is_constant
        self.binding_path = binding_path

    @property
    def shape(self) -> tuple[Any, ...]:
        return self.meta.shape

    @property
    def dtype(self) -> torch.dtype:
        return self.meta.dtype

    @property
    def device(self) -> torch.device:
        return self.meta.device

    @property
    def layout(self) -> Layout | None:
        return self.meta.layout

    def __repr__(self) -> str:
        kind = "const" if self.is_constant else ("input" if self.producer is None else "value")
        return f"Value(id={self.id}, name={self.name!r}, kind={kind}, shape={self.shape}, dtype={self.dtype})"


class Node:
    """An operation with ordered operands and one or more output values.

    ``output_indices`` records the semantic output slot of each entry in
    ``outputs``. They are equal to the positions at construction and stay
    attached to the surviving values when :meth:`Graph.prune_dead_outputs`
    drops an unused slot. Rewrites that need the original semantic result
    positions (decomposition of multi-output ops) can therefore still find
    them after pruning.
    """

    __slots__ = (
        "id",
        "op",
        "operands",
        "attrs",
        "outputs",
        "output_indices",
        "provenance",
        "name",
    )

    def __init__(
        self,
        node_id: int,
        op: Any,
        operands: list[Value],
        attrs: dict[str, Any],
        outputs: list[Value],
        *,
        provenance: Any = None,
        name: str | None = None,
        output_indices: Iterable[int] | None = None,
    ) -> None:
        self.id = node_id
        self.op = op
        self.operands = operands
        self.attrs = attrs
        self.outputs = outputs
        self.output_indices = (
            list(range(len(outputs)))
            if output_indices is None
            else list(output_indices)
        )
        if len(self.output_indices) != len(outputs):
            raise GraphError(
                f"Node {name or type(op).__name__} has "
                f"{len(outputs)} output(s) but {len(self.output_indices)} "
                "output index/indices"
            )
        self.provenance = provenance
        self.name = name or f"{type(op).__name__}#{node_id}"

    def __repr__(self) -> str:
        out = ", ".join(v.name for v in self.outputs)
        return f"Node(id={self.id}, name={self.name!r}, outputs=[{out}])"


class Graph:
    """A graph of SSA values and operation nodes.

    Nodes are appended in dependency order. A node may only use values that were
    already added to this graph, which makes construction-time use-before-def
    errors impossible through the public API.
    """

    def __init__(self) -> None:
        self.inputs: list[Value] = []
        self.constants: dict[str, Value] = {}
        self.outputs: list[Value] = []
        self._nodes: list[Node] = []
        self._values: dict[int, Value] = {}
        self._names: dict[str, Value] = {}
        self._next_value_id = 0
        self._next_node_id = 0

    # ------------------------------------------------------------------
    # Container protocol
    # ------------------------------------------------------------------
    @property
    def nodes(self) -> list[Node]:
        return self._nodes

    @property
    def values(self) -> list[Value]:
        return list(self._values.values())

    def __len__(self) -> int:
        return len(self._nodes)

    def __iter__(self) -> Iterator[Node]:
        return iter(self._nodes)

    # ------------------------------------------------------------------
    # Inputs and constants
    # ------------------------------------------------------------------
    def add_input(
        self,
        name: str,
        shape: Iterable[Any],
        dtype: torch.dtype,
        device: torch.device | str | None = None,
        layout: Layout | None = None,
    ) -> Value:
        """Add a graph input and return its value."""
        meta = Meta(tuple(shape), dtype, _as_device(device), layout)
        value = self._new_value(name, meta)
        self.inputs.append(value)
        return value

    def add_constant(
        self,
        name: str,
        tensor: torch.Tensor | None = None,
        *,
        shape: Iterable[Any] | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        binding_path: str | None = None,
        layout: Layout | None = None,
    ) -> Value:
        """Add a constant/parameter slot.

        A tensor may be passed to derive metadata, but it is not retained: the
        graph stores the slot, and the runtime binds the actual bytes. This is
        what lets a compiled program be reused with different weights.
        """
        if tensor is not None:
            if shape is not None or dtype is not None or device is not None:
                raise GraphError(
                    "Pass either a tensor or explicit shape/dtype/device, not both"
                )
            meta = Meta.from_tensor(tensor)
            if layout is not None:
                meta = Meta(meta.shape, meta.dtype, meta.device, layout)
        else:
            if shape is None or dtype is None:
                raise GraphError("add_constant requires a tensor or shape and dtype")
            meta = Meta(tuple(shape), dtype, _as_device(device), layout)

        value = self._new_value(name, meta, is_constant=True, binding_path=binding_path)
        self.constants[name] = value
        return value

    # ------------------------------------------------------------------
    # Nodes and outputs
    # ------------------------------------------------------------------
    def add_node(
        self,
        op: Any,
        operands: Value | Iterable[Value] | None = None,
        attrs: dict[str, Any] | None = None,
        *,
        output_meta: Meta | Iterable[Meta] | None = None,
        output_names: str | Iterable[str] | None = None,
        provenance: Any = None,
    ) -> Value | tuple[Value, ...]:
        """Add an operation node and return its output value(s).

        Output metadata is inferred from ``op.infer_output_meta(operands, attrs)``
        when available. During the transition, callers may pass ``output_meta``
        explicitly. Producing a value without either source is an error.
        """
        operands_list = _normalize_operands(operands)
        for operand in operands_list:
            self._require_value(operand)

        attrs = dict(attrs or {})
        metas = _normalize_output_meta(
            self._infer_output_meta(op, operands_list, attrs)
            if output_meta is None
            else output_meta
        )
        validate_signature(
            op,
            operands_list,
            len(metas),
            error_type=GraphError,
            node_name=_op_name(op),
        )

        node_id = self._next_node_id
        base_name = _op_name(op)
        names = _normalize_output_names(output_names, len(metas), base_name, node_id)
        for name in names:
            if name in self._names:
                raise GraphError(f"Value name already exists: {name!r}")

        outputs = [
            self._new_value(
                name,
                meta,
                producer=None,  # filled in immediately after the node exists
            )
            for name, meta in zip(names, metas)
        ]
        node = Node(
            node_id=node_id,
            op=op,
            operands=operands_list,
            attrs=attrs,
            outputs=outputs,
            provenance=provenance,
            name=f"{base_name}#{node_id}",
        )
        for output in outputs:
            output.producer = node

        self._nodes.append(node)
        self._next_node_id += 1

        for index, operand in enumerate(operands_list):
            operand.users.append((node, index))

        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def set_outputs(self, outputs: Value | Iterable[Value]) -> None:
        """Set the graph's output values in order."""
        if isinstance(outputs, Value):
            output_list = [outputs]
        else:
            output_list = list(outputs)
        for value in output_list:
            self._require_value(value)
        self.outputs = output_list

    # ------------------------------------------------------------------
    # Queries and rewrites
    # ------------------------------------------------------------------
    def producer(self, value: Value) -> Node | None:
        self._require_value(value)
        return value.producer

    def users(self, value: Value) -> tuple[tuple[Node, int], ...]:
        self._require_value(value)
        return tuple(value.users)

    def topological_sort(self) -> list[Node]:
        """Return nodes in dependency order, raising on a cycle."""
        node_ids = {node.id for node in self._nodes}
        indegree = {node.id: 0 for node in self._nodes}
        outgoing: dict[int, list[Node]] = {node.id: [] for node in self._nodes}

        for node in self._nodes:
            producers: set[int] = set()
            for operand in node.operands:
                producer = operand.producer
                if producer is None:
                    continue
                if producer.id not in node_ids:
                    raise GraphError(
                        f"{node.name} uses {operand.name} whose producer is not in the graph"
                    )
                if producer.id == node.id:
                    raise GraphError(f"Self-cycle at {node.name}")
                if producer.id not in producers:
                    producers.add(producer.id)
                    indegree[node.id] += 1
                    outgoing[producer.id].append(node)

        ready = deque(node for node in self._nodes if indegree[node.id] == 0)
        ordered: list[Node] = []
        while ready:
            node = ready.popleft()
            ordered.append(node)
            for user in outgoing[node.id]:
                indegree[user.id] -= 1
                if indegree[user.id] == 0:
                    ready.append(user)

        if len(ordered) != len(self._nodes):
            raise GraphError("Graph contains a cycle")
        return ordered

    def reorder_topologically(self) -> None:
        """Sort the node list into dependency order in place.

        Rewriting passes append replacement nodes after the consumers that
        already exist. Sorting restores the invariant that ``nodes`` is in
        dependency order without changing value identity or metadata.
        """
        self._nodes[:] = self.topological_sort()

    def live_values_at(self, point: Node | int) -> list[Value]:
        """Values live immediately before executing ``point``.

        Inputs and constants are live if any user is at or after the point.
        Node outputs are live only if their producer is strictly before it.
        """
        if isinstance(point, Node):
            try:
                position = self._nodes.index(point)
            except ValueError as exc:
                raise GraphError("Point is not a node in this graph") from exc
        else:
            position = point
        if position < 0 or position > len(self._nodes):
            raise GraphError(f"Live point out of range: {position}")

        producer_pos = {
            node.id: index for index, node in enumerate(self._nodes)
        }
        live: list[Value] = []
        for value in self._values.values():
            if value.producer is None:
                first_def = -1
            else:
                first_def = producer_pos[value.producer.id]
            if first_def >= position:
                continue
            if any(producer_pos[user.id] >= position for user, _ in value.users):
                live.append(value)
        return sorted(live, key=lambda value: value.id)

    def replace_all_uses(self, old: Value, new: Value) -> None:
        """Replace every use of ``old`` with ``new``."""
        self._require_value(old)
        self._require_value(new)
        if old is new:
            return
        if old.meta != new.meta:
            raise GraphError(
                f"Cannot replace {old.name} with {new.name}: metadata differs "
                f"({old.meta!r} vs {new.meta!r})"
            )

        users = list(old.users)
        for node, index in users:
            if node.operands[index] is not old:
                raise GraphError(
                    f"Inconsistent use list: {node.name} operand {index} is not {old.name}"
                )
            node.operands[index] = new
            new.users.append((node, index))
        old.users.clear()

    def remove_node(self, node: Node) -> None:
        """Remove a dead node and its unused output values."""
        if node not in self._nodes:
            raise GraphError("Node is not in this graph")
        for output in node.outputs:
            if output.users:
                raise GraphError(f"Cannot remove {node.name}: output {output.name} is still used")
            if output in self.outputs:
                raise GraphError(f"Cannot remove {node.name}: output {output.name} is a graph output")

        for operand in node.operands:
            operand.users = [use for use in operand.users if use[0] is not node]

        for output in node.outputs:
            self._values.pop(output.id, None)
            self._names.pop(output.name, None)
            output.producer = None

        self._nodes.remove(node)

    def dead_values(self) -> list[Value]:
        """Node outputs with no users that are not graph outputs.

        Inputs and constants are not reported: they are part of the program
        signature or slot table even when a particular graph does not use them.
        """
        output_ids = {value.id for value in self.outputs}
        return [
            value
            for value in self._values.values()
            if value.producer is not None
            and not value.users
            and value.id not in output_ids
        ]

    def prune_dead_outputs(self) -> list[Value]:
        """Drop dead output slots from otherwise live multi-output nodes.

        A lowered FX node may produce more values than the program consumes
        (for example, the indices of ``max(dim=...)``). Those unused slots are
        dead SSA values even though the node itself is live. Pruning them keeps
        the graph free of dead values without deleting live computation.

        Nodes whose *every* output is dead are left intact; ``dead_nodes()``
        and ``remove_dead_nodes()`` remove those as a unit, which preserves the
        operation and its attributes for diagnostics.

        Returns the values that were removed, in node/output order.
        """
        output_ids = {value.id for value in self.outputs}
        pruned: list[Value] = []

        for node in self._nodes:
            if not node.outputs:
                continue

            kept: list[Value] = []
            kept_indices: list[int] = []
            dropped: list[Value] = []
            for index, output in enumerate(node.outputs):
                if not output.users and output.id not in output_ids:
                    dropped.append(output)
                else:
                    kept.append(output)
                    kept_indices.append(node.output_indices[index])

            if not kept:
                continue

            node.outputs = kept
            node.output_indices = kept_indices
            for output in dropped:
                self._values.pop(output.id, None)
                self._names.pop(output.name, None)
                output.producer = None
                pruned.append(output)

        return pruned

    def dead_nodes(self) -> list[Node]:
        """Nodes whose every output is dead."""
        dead_ids = {value.id for value in self.dead_values()}
        return [
            node
            for node in self._nodes
            if not node.outputs
            or all(output.id in dead_ids for output in node.outputs)
        ]

    def remove_dead_nodes(self) -> list[Node]:
        """Remove all transitively dead nodes and return them in removal order."""
        removed: list[Node] = []
        while True:
            dead = self.dead_nodes()
            if not dead:
                return removed
            for node in reversed(self.topological_sort()):
                if node in dead:
                    self.remove_node(node)
                    removed.append(node)

    def verify(self, *, allow_dead: bool = False) -> None:
        """Validate all structural invariants, raising GraphVerifyError.

        By default a pure graph must not contain unused node outputs. Pass
        ``allow_dead=True`` between passes where dead code is expected.
        """
        from .verify import verify_graph

        verify_graph(self, allow_dead=allow_dead)

    def structural_key(self) -> str:
        """Return a deterministic key for caching, independent of debug names."""
        from .key import structural_key

        return structural_key(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable debug description of the graph."""
        from .serialize import graph_to_dict

        return graph_to_dict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        """Return a JSON debug dump of the graph."""
        from .serialize import graph_to_json

        return graph_to_json(self, indent=indent)

    def to_text(self) -> str:
        """Return a compact human-readable debug dump of the graph."""
        from .serialize import graph_to_text

        return graph_to_text(self)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _new_value(
        self,
        name: str,
        meta: Meta,
        *,
        is_constant: bool = False,
        binding_path: str | None = None,
        producer: Node | None = None,
    ) -> Value:
        if not isinstance(name, str) or not name:
            raise GraphError(f"Value name must be a non-empty string, got {name!r}")
        if name in self._names:
            raise GraphError(f"Value name already exists: {name!r}")

        value = Value(
            self._next_value_id,
            name,
            meta,
            producer=producer,
            is_constant=is_constant,
            binding_path=binding_path,
        )
        self._next_value_id += 1
        self._values[value.id] = value
        self._names[name] = value
        return value

    def _require_value(self, value: Value) -> None:
        if not isinstance(value, Value):
            raise GraphError(f"Expected a Value, got {type(value).__name__}")
        if self._values.get(value.id) is not value:
            raise GraphError(f"Value {value.name!r} does not belong to this graph")

    @staticmethod
    def _infer_output_meta(
        op: Any, operands: list[Value], attrs: dict[str, Any]
    ) -> Meta | Iterable[Meta]:
        infer = getattr(op, "infer_output_meta", None)
        if not callable(infer):
            raise GraphError(
                f"{type(op).__name__} has no infer_output_meta(); pass output_meta explicitly"
            )
        try:
            return infer(operands, attrs)
        except GraphError:
            raise
        except Exception as exc:
            raise GraphError(
                f"Shape inference failed for {type(op).__name__}: {exc}"
            ) from exc


def _as_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cpu")
    return device if isinstance(device, torch.device) else torch.device(device)


def _normalize_operands(operands: Value | Iterable[Value] | None) -> list[Value]:
    if operands is None:
        return []
    if isinstance(operands, Value):
        return [operands]
    try:
        return list(operands)
    except TypeError as exc:
        raise GraphError(f"Operands must be a Value or iterable of Values, got {operands!r}") from exc


def _normalize_output_meta(
    output_meta: Meta | Iterable[Meta],
) -> list[Meta]:
    if isinstance(output_meta, Meta):
        return [output_meta]
    try:
        metas = list(output_meta)
    except TypeError as exc:
        raise GraphError(
            f"output_meta must be a Meta or iterable of Meta, got {output_meta!r}"
        ) from exc
    if not metas:
        raise GraphError("An operation must produce at least one value")
    for meta in metas:
        if not isinstance(meta, Meta):
            raise GraphError(f"Expected Meta, got {meta!r}")
    return metas


def _normalize_output_names(
    output_names: str | Iterable[str] | None,
    count: int,
    base_name: str,
    node_id: int,
) -> list[str]:
    if output_names is None:
        return [f"{base_name}_{node_id}_{index}" for index in range(count)]
    if isinstance(output_names, str):
        names = [output_names]
    else:
        names = list(output_names)
    if len(names) != count:
        raise GraphError(
            f"Expected {count} output name(s) for {base_name}, got {len(names)}"
        )
    for name in names:
        if not isinstance(name, str) or not name:
            raise GraphError(f"Output names must be non-empty strings, got {name!r}")
    if len(set(names)) != len(names):
        raise GraphError(f"Duplicate output names: {names!r}")
    return names


def _op_name(op: Any) -> str:
    base = type(op).__name__
    variant = getattr(op, "op", None)
    if isinstance(variant, Enum):
        return f"{base}_{variant.name}"
    return base
