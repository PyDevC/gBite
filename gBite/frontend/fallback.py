"""Explicit eager fallback regions for unsupported FX targets.

An unsupported FX node is not lowered to a dialect operation. Instead it and
every unsupported node that transitively consumes it form one maximal region
that is kept as a runnable ``torch.fx.GraphModule``. The region becomes a single
``FallbackOp`` node in the gBite graph, with one output per tensor that escapes
the region.

Keeping the region maximal (rather than one fallback node per FX node) matters
for two reasons: it preserves the original eager semantics inside the region,
and it avoids pretending that two adjacent unsupported operations are separate
kernels.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
from torch.fx import Graph as FxGraph
from torch.fx import GraphModule
from torch.fx import Node as FxNode


@dataclass(frozen=True)
class FallbackOp:
    """A maximal unsupported FX region kept as an eager subgraph.

    ``targets`` lists the FX targets in execution order. ``region`` holds the
    runtime subgraph and its input binding; it is deliberately excluded from
    structural attributes so graph keys and debug dumps stay deterministic.
    """

    targets: tuple[str, ...] = ()
    kind: str = "fallback"
    attrs: dict[str, Any] = field(default_factory=dict)
    region: "FallbackRegion | None" = field(
        default=None, compare=False, repr=False, hash=False
    )

    @property
    def target(self) -> str:
        """Backwards-compatible single-target view used by diagnostics."""
        return self.targets[0] if self.targets else ""

    def structural_attrs(self) -> dict[str, Any]:
        return {
            "targets": list(self.targets),
            "kind": self.kind,
            "attrs": dict(self.attrs),
        }

    def run(self, *inputs: Any) -> tuple[Any, ...]:
        if self.region is None:
            raise RuntimeError("FallbackOp has no executable region")
        return self.region.run(*inputs)

    def forward(self, *inputs: Any, attrs: Any = None) -> Any:
        """Execute the region; this is the reference-interpreter contract."""
        result = self.run(*inputs)
        return result[0] if len(result) == 1 else result


@dataclass
class FallbackRegion:
    """A runnable eager FX subgraph plus the input values it consumes."""

    module: GraphModule
    input_values: tuple[Any, ...] = ()
    node_names: tuple[str, ...] = ()
    output_names: tuple[str, ...] = ()

    def run(self, *inputs: Any) -> tuple[Any, ...]:
        tensors = tuple(_as_tensor(value) for value in inputs)
        result = self.module(*tensors)
        if isinstance(result, tuple):
            return result
        return (result,)


def _as_tensor(value: Any) -> Any:
    """The reference interpreter may hand over NumPy arrays; FX needs torch."""
    if torch.is_tensor(value):
        return value
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return torch.as_tensor(value)


def build_region_module(
    root: torch.nn.Module,
    plan: "RegionPlan",
    env: dict[FxNode, Any],
) -> tuple[GraphModule, tuple[Any, ...]]:
    """Build the runnable subgraph for ``plan``.

    ``env`` maps already-lowered FX nodes to their gBite values (or to plain
    Python values for folded metadata). Tensor-valued external nodes become
    placeholders; external ``get_attr`` nodes stay attributes of ``root``;
    non-tensor external values are baked in as literals.
    """
    subgraph = FxGraph()
    replacements: dict[FxNode, Any] = {}
    input_values: list[Any] = []

    for external in plan.external:
        if external.op == "get_attr":
            replacement = subgraph.get_attr(external.target)
            replacement.meta = dict(external.meta)
            replacements[external] = replacement
            continue

        if external.op == "placeholder":
            replacement = subgraph.placeholder(external.name)
            replacement.meta = dict(external.meta)
            replacements[external] = replacement
            _require_value(env.get(external), external, plan)
            input_values.append(env[external])
            continue

        value = env.get(external)
        if _is_value(value):
            replacement = subgraph.placeholder(external.name)
            replacement.meta = dict(external.meta)
            replacements[external] = replacement
            input_values.append(value)
        else:
            # A folded scalar/shape query: bake the concrete Python value in.
            replacements[external] = value

    for node in plan.nodes:
        replacements[node] = subgraph.node_copy(
            node, lambda argument: replacements[argument]
        )

    outputs: list[FxNode] = []
    for node in plan.escaping:
        copied = replacements[node]
        arity = plan.output_arities[node]
        if arity == 1:
            outputs.append(copied)
        else:
            for index in range(arity):
                outputs.append(
                    subgraph.call_function(operator.getitem, (copied, index))
                )
    subgraph.output(tuple(outputs) if len(outputs) != 1 else outputs[0])

    module = GraphModule(root, subgraph)
    return module, tuple(input_values)


@dataclass(frozen=True)
class RegionPlan:
    """Static description of one maximal unsupported region."""

    entry: FxNode
    nodes: tuple[FxNode, ...]
    external: tuple[FxNode, ...]
    escaping: tuple[FxNode, ...]
    output_arities: dict[FxNode, int]

    @property
    def targets(self) -> tuple[str, ...]:
        return tuple(_target_name(node) for node in self.nodes)

    @property
    def node_names(self) -> tuple[str, ...]:
        return tuple(node.name for node in self.nodes)

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(node.name for node in self.escaping)


def plan_region(
    entry: FxNode,
    members: set[FxNode],
    order: Mapping[FxNode, int],
) -> RegionPlan:
    """Describe the region ``entry`` plus every unsupported user reachable."""
    nodes: list[FxNode] = []
    stack = [entry]
    while stack:
        node = stack.pop()
        if node in nodes:
            continue
        nodes.append(node)
        for user in node.users:
            if user in members:
                stack.append(user)
    nodes.sort(key=lambda node: order[node])
    node_set = set(nodes)

    external: list[FxNode] = []
    seen: set[FxNode] = set()
    for node in nodes:
        for operand in node.all_input_nodes:
            if operand in node_set or operand in seen:
                continue
            seen.add(operand)
            external.append(operand)
    external.sort(key=lambda node: order[node])

    escaping: list[FxNode] = []
    arities: dict[FxNode, int] = {}
    for node in nodes:
        escaping_users = [
            user for user in node.users if user not in node_set
        ]
        if not escaping_users:
            continue
        arity = _tensor_output_arity(node)
        if arity == 0:
            continue
        escaping.append(node)
        arities[node] = arity

    return RegionPlan(
        entry=nodes[0],
        nodes=tuple(nodes),
        external=tuple(external),
        escaping=tuple(escaping),
        output_arities=arities,
    )


def _target_name(node: FxNode) -> str:
    return str(node.target)


def _tensor_output_arity(node: FxNode) -> int:
    value = node.meta.get("val")
    if isinstance(value, torch.Tensor):
        return 1
    if isinstance(value, (tuple, list)):
        return sum(1 for item in value if isinstance(item, torch.Tensor))
    return 0


def _is_value(value: Any) -> bool:
    from gBite.graph import Value

    return isinstance(value, Value)


def _require_value(value: Any, node: FxNode, plan: RegionPlan) -> None:
    if not _is_value(value):
        raise RuntimeError(
            f"Fallback region plans {node.name!r} as a tensor input but lowering "
            f"produced {type(value).__name__}"
        )
