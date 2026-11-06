"""Tensor IR reference interpreter.

The interpreter executes a :class:`gBite.graph.Graph` in topological order
using real PyTorch tensors on CPU. It is the first correctness oracle (L0):
frontend lowering and Tensor IR inference are validated against eager PyTorch,
not against a later compiler stage.

Constants are *slots* in the graph, not embedded bytes. The interpreter binds
them by name or by ``binding_path`` for every run, which keeps a compiled graph
reusable with different weights.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import torch

from gBite.graph import Graph


class TensorInterpreter:
    """Execute a Tensor IR graph with PyTorch reference semantics."""

    def __init__(
        self,
        graph: Graph,
        *,
        constants: Mapping[str, Any] | None = None,
    ) -> None:
        self.graph = graph
        self._constants = dict(constants or {})
        self.env: dict[int, Any] = {}
        self.node_outputs: dict[int, Any] = {}

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def run(
        self,
        *inputs: Any,
        seed: int | None = None,
        constants: Mapping[str, Any] | None = None,
    ) -> Any:
        """Execute the graph and return its output value(s).

        ``inputs`` are positional values for ``graph.inputs``. ``constants``
        may be supplied per call, overriding those passed to the constructor.
        """
        if seed is not None:
            torch.manual_seed(seed)

        self.env = {}
        self.node_outputs = {}

        if len(inputs) != len(self.graph.inputs):
            raise ValueError(
                f"TensorInterpreter expected {len(self.graph.inputs)} input(s), "
                f"got {len(inputs)}"
            )
        for value, supplied in zip(self.graph.inputs, inputs):
            self.env[value.id] = _as_tensor(supplied)

        self._bind_constants(constants)

        for node in self.graph.topological_sort():
            self.run_node(node)

        outputs = [self._require_value(value) for value in self.graph.outputs]
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)

    def run_node(self, node: Any) -> Any:
        """Execute one node and record its output(s) for inspection."""
        args = [self._require_value(operand) for operand in node.operands]
        forward = getattr(node.op, "forward", None)
        if not callable(forward):
            raise TypeError(
                f"Op {type(node.op).__name__} on node {node.name} has no forward()"
            )

        result = forward(*args, attrs=dict(node.attrs))
        outputs = list(node.outputs)
        if not outputs:
            self.node_outputs[node.id] = result
            return result

        if len(outputs) == 1:
            value = _single_result(result, node)
            self.env[outputs[0].id] = value
            self.node_outputs[node.id] = value
            return value

        values = _result_tuple(result, node)
        positions = list(node.output_indices) if node.output_indices else [
            index for index in range(len(outputs))
        ]
        highest = max(positions) if positions else -1
        if len(values) <= highest:
            raise RuntimeError(
                f"{node.name} produced {len(values)} value(s) but the graph "
                f"expects output slot {highest}"
            )
        for output, position in zip(outputs, positions):
            self.env[output.id] = values[position]
        captured = tuple(values[position] for position in positions)
        self.node_outputs[node.id] = captured
        return captured

    # ------------------------------------------------------------------
    # Binding helpers
    # ------------------------------------------------------------------
    def _bind_constants(self, constants: Mapping[str, Any] | None) -> None:
        supplied = dict(self._constants)
        if constants:
            supplied.update(constants)

        for name, value in self.graph.constants.items():
            if name in supplied:
                self.env[value.id] = _as_tensor(supplied[name])
            elif value.binding_path is not None and value.binding_path in supplied:
                self.env[value.id] = _as_tensor(supplied[value.binding_path])

    def _require_value(self, value: Any) -> Any:
        if value.id in self.env:
            return self.env[value.id]
        if value.is_constant:
            key = value.binding_path or value.name
            raise KeyError(
                f"Constant {value.name!r} (binding_path={value.binding_path!r}) "
                f"was not bound; pass it as constants={{...!r: tensor}}"
            )
        raise KeyError(
            f"Value {value.name!r} has not been computed; the graph is not in "
            f"topological order"
        )


def run_tensor_ir(
    graph: Graph,
    inputs: Any,
    *,
    constants: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> Any:
    """Convenience entry point matching the T5 interface."""
    if torch.is_tensor(inputs) or isinstance(inputs, Mapping):
        input_values: Iterable[Any] = (inputs,)
    else:
        input_values = inputs
    interpreter = TensorInterpreter(graph, constants=constants)
    return interpreter.run(*input_values, seed=seed)


def _as_tensor(value: Any) -> Any:
    """Convert array-like inputs to torch tensors; keep scalars as-is."""
    if torch.is_tensor(value):
        return value
    if isinstance(value, (bool, int, float, complex)) or value is None:
        return value
    try:
        return torch.as_tensor(value)
    except Exception:
        return value


def _result_tuple(result: Any, node: Any) -> tuple[Any, ...]:
    if isinstance(result, (tuple, list)):
        return tuple(result)
    # A single-output op that returns a bare tensor is handled by the caller.
    raise RuntimeError(
        f"{node.name} declares {len(node.outputs)} outputs but returned "
        f"{type(result).__name__}"
    )


def _single_result(result: Any, node: Any) -> Any:
    index = node.output_indices[0] if node.output_indices else 0
    if isinstance(result, (tuple, list)):
        if len(result) <= index:
            raise RuntimeError(
                f"{node.name} returned {len(result)} value(s); output slot "
                f"{index} is required"
            )
        return result[index]
    if index != 0:
        raise RuntimeError(
            f"{node.name} returned a single value; output slot {index} is required"
        )
    return result
