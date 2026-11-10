"""Decomposition pass for Compute IR to Tensor IR primitives.

The pass owns the rewrite. Compute ops describe a pure recipe made of
:class:`OperandRef` and :class:`ResultRef` entries; they never mutate a graph.
The pass resolves that recipe against the original node, replaces uses, drops
the semantic node, and then restores the graph's topological node order.

Rules are matched by exact operation type in the fixed order below. A compute
op must either decompose or carry an explicit ``retain = True`` marker;
silent retention is an error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gBite.graph import Graph, Node
from gBite.ir.compute import (
    BatchedMatmulOp,
    BMatmulOp,
    Decomposition,
    DropoutOp,
    EmbeddingOp,
    LayerNormOp,
    LinearOp,
    MatmulOp,
    OperandRef,
    ResultRef,
    SoftmaxOp,
    StdOp,
    VarianceOp,
)


class DecompositionError(RuntimeError):
    """A compute op could not be replaced by a semantics-preserving recipe."""


@dataclass(frozen=True)
class DecompositionRule:
    """One entry in the deterministic decomposition rule table."""

    op_type: type
    name: str


DECOMPOSITION_RULES: tuple[DecompositionRule, ...] = (
    DecompositionRule(SoftmaxOp, "softmax"),
    DecompositionRule(MatmulOp, "matmul"),
    DecompositionRule(BatchedMatmulOp, "batched-matmul"),
    DecompositionRule(BMatmulOp, "bmm"),
    DecompositionRule(LinearOp, "linear"),
    DecompositionRule(LayerNormOp, "layer-norm"),
    DecompositionRule(VarianceOp, "variance"),
    DecompositionRule(StdOp, "std"),
    DecompositionRule(EmbeddingOp, "embedding"),
    DecompositionRule(DropoutOp, "dropout"),
)


class DecompositionPass:
    """Replace eligible Compute IR nodes with Tensor IR primitives."""

    def __init__(
        self,
        graph: Graph,
        shape_env: Any = None,
        rules: tuple[DecompositionRule, ...] = DECOMPOSITION_RULES,
    ):
        self.graph = graph
        self.shape_env = shape_env
        self.rules = tuple(rules)
        self._rule_by_type = {rule.op_type: rule for rule in self.rules}
        self.decomposed: list[tuple[Node, Decomposition]] = []
        self.retained: list[Node] = []

    def run(self) -> Graph:
        for node in list(self.graph.topological_sort()):
            rule = self._rule_by_type.get(type(node.op))
            if rule is None:
                # A semantic op outside the rule table is only legal when it
                # was explicitly retained for direct scheduling. Everything
                # else must have a recipe, or decomposition would silently
                # leave Compute IR behind.
                if getattr(node.op, "is_compute_op", False):
                    if getattr(node.op, "retain", False):
                        self.retained.append(node)
                        continue
                    raise DecompositionError(
                        f"{node.name} ({type(node.op).__name__}) has no "
                        "decomposition rule and is not marked retain=True"
                    )
                continue
            if getattr(node.op, "retain", False):
                self.retained.append(node)
                continue

            decomposition = node.op.decompose(
                self.shape_env, operands=node.operands
            )
            if decomposition is None:
                raise DecompositionError(
                    f"{node.name} ({rule.name}) returned no decomposition and is "
                    "not marked retain=True"
                )
            self._apply(node, decomposition, rule)
            self.decomposed.append((node, decomposition))

        self.graph.prune_dead_outputs()
        self.graph.remove_dead_nodes()
        self.graph.reorder_topologically()
        self.graph.verify()
        return self.graph

    # ------------------------------------------------------------------
    # Rewrite
    # ------------------------------------------------------------------
    def _apply(
        self,
        node: Node,
        decomposition: Decomposition,
        rule: DecompositionRule,
    ) -> None:
        produced: list[tuple[Any, ...]] = []

        def resolve(reference: Any) -> Any:
            if isinstance(reference, OperandRef):
                if reference.index < 0 or reference.index >= len(node.operands):
                    raise DecompositionError(
                        f"{node.name} ({rule.name}) references operand "
                        f"{reference.index}, but has {len(node.operands)}"
                    )
                return node.operands[reference.index]
            if isinstance(reference, ResultRef):
                if reference.step < 0 or reference.step >= len(produced):
                    raise DecompositionError(
                        f"{node.name} ({rule.name}) references step "
                        f"{reference.step}, but only {len(produced)} ran"
                    )
                outputs = produced[reference.step]
                if reference.slot < 0 or reference.slot >= len(outputs):
                    raise DecompositionError(
                        f"{node.name} ({rule.name}) references output slot "
                        f"{reference.slot} of a {len(outputs)}-output step"
                    )
                return outputs[reference.slot]
            raise DecompositionError(
                f"{node.name} ({rule.name}) has an invalid reference {reference!r}"
            )

        for step in decomposition.steps:
            operands = [resolve(reference) for reference in step.operands]
            outputs = self.graph.add_node(
                step.op,
                operands,
                step.attrs,
                output_names=step.output_names,
                provenance=node.provenance,
            )
            produced.append(outputs if isinstance(outputs, tuple) else (outputs,))

        # ``results`` is aligned with the op's semantic output slots. The
        # graph may already have pruned dead slots (frontend lowering does
        # this), so map through the node's recorded original positions.
        output_indices = getattr(
            node, "output_indices", list(range(len(node.outputs)))
        )
        if len(output_indices) != len(node.outputs):
            raise DecompositionError(
                f"{node.name} ({rule.name}) has {len(node.outputs)} output(s) "
                f"but {len(output_indices)} recorded output index/indices"
            )
        for index in output_indices:
            if index < 0 or index >= len(decomposition.results):
                raise DecompositionError(
                    f"{node.name} ({rule.name}) produces "
                    f"{len(decomposition.results)} result(s), but output slot "
                    f"{index} is still live"
                )

        replacements = [
            resolve(decomposition.results[index]) for index in output_indices
        ]
        replacement_by_id: dict[int, Any] = {}
        for old, new in zip(node.outputs, replacements):
            if old.meta != new.meta:
                raise DecompositionError(
                    f"{node.name} ({rule.name}) changed metadata for {old.name}: "
                    f"{old.meta!r} != {new.meta!r}"
                )
            replacement_by_id[id(old)] = new
            self.graph.replace_all_uses(old, new)

        self.graph.set_outputs(
            [
                replacement_by_id.get(id(value), value)
                for value in self.graph.outputs
            ]
        )
        self.graph.remove_node(node)


def decompose_compute_ops(graph: Graph, shape_env: Any = None) -> Graph:
    """Run the decomposition pass and return the same graph instance."""
    return DecompositionPass(graph, shape_env).run()
