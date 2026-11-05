from __future__ import annotations

import json
from unittest import TestCase

import torch

from gBite.graph import (
    Graph,
    GraphError,
    GraphVerifyError,
    Meta,
    Signature,
)


class AddOp:
    """Small test op with a real inference contract and semantic attrs."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def infer_output_meta(self, operands, attrs) -> Meta:
        first = operands[0]
        return Meta(first.shape, first.dtype, first.device)

    def structural_attrs(self):
        return {"kind": "add", "scale": self.scale}


class MultiOp:
    def __init__(self) -> None:
        pass

    def infer_output_meta(self, operands, attrs):
        first = operands[0]
        return [
            Meta(first.shape, first.dtype, first.device),
            Meta((1,), torch.int64, first.device),
        ]

    def structural_attrs(self):
        return {"kind": "multi"}


class ContractOp:
    """Two-output op with an explicit arity and dtype contract."""

    signature = Signature(
        operands=1,
        outputs=2,
        operand_dtypes=(torch.float32,),
    )

    def infer_output_meta(self, operands, attrs):
        first = operands[0]
        return [
            Meta(first.shape, first.dtype, first.device),
            Meta((1,), torch.int64, first.device),
        ]

    def structural_attrs(self):
        return {"kind": "contract"}


class IntInputOp:
    signature = Signature(
        operands=1,
        outputs=1,
        operand_dtypes=(torch.int64,),
    )

    def infer_output_meta(self, operands, attrs):
        first = operands[0]
        return Meta(first.shape, first.dtype, first.device)

    def structural_attrs(self):
        return {"kind": "int-input"}


def make_graph(input_name: str = "x", scale: float = 1.0, provenance=None):
    graph = Graph()
    x = graph.add_input(input_name, (2, 3), torch.float32, device="cpu")
    c = graph.add_constant(
        f"c_{input_name}",
        shape=(2, 3),
        dtype=torch.float32,
        device="cpu",
        binding_path="weights.c",
    )
    y = graph.add_node(AddOp(scale), [x, c], provenance=provenance)
    graph.set_outputs([y])
    return graph, x, c, y


class TestGraph(TestCase):
    def test_chain_has_producers_and_use_lists(self):
        graph = Graph()
        x = graph.add_input("x", (2, 3), torch.float32, device="cpu")
        c = graph.add_constant(
            "c", shape=(2, 3), dtype=torch.float32, device="cpu"
        )
        y = graph.add_node(AddOp(), [x, c], output_names="y")
        z = graph.add_node(AddOp(), [y, x], output_names="z")
        graph.set_outputs([z])

        self.assertEqual(len(graph), 2)
        self.assertIs(graph.producer(x), None)
        self.assertIs(graph.producer(y), graph.nodes[0])
        self.assertIs(graph.producer(z), graph.nodes[1])
        self.assertEqual(graph.users(x), ((graph.nodes[0], 0), (graph.nodes[1], 1)))
        self.assertEqual(graph.users(y), ((graph.nodes[1], 0),))
        self.assertEqual(graph.nodes[0].outputs, [y])
        self.assertEqual(graph.outputs, [z])
        graph.verify()

    def test_multi_output_node(self):
        graph = Graph()
        x = graph.add_input("x", (4,), torch.float32, device="cpu")
        value, count = graph.add_node(
            MultiOp(), [x], output_names=("value", "count")
        )
        graph.set_outputs([value, count])
        graph.verify()

        self.assertEqual(graph.nodes[0].outputs, [value, count])
        self.assertEqual(count.shape, (1,))
        self.assertEqual(count.dtype, torch.int64)

    def test_explicit_meta_is_allowed(self):
        graph = Graph()
        x = graph.add_input("x", (2, 2), torch.float32, device="cpu")
        meta = Meta((2, 2), torch.float32, x.device)
        y = graph.add_node(object(), [x], output_meta=meta)
        graph.set_outputs([y])
        graph.verify()

    def test_missing_inference_and_meta_fails(self):
        graph = Graph()
        x = graph.add_input("x", (2, 2), torch.float32, device="cpu")
        with self.assertRaises(GraphError):
            graph.add_node(object(), [x])

    def test_duplicate_value_name_rejected(self):
        graph = Graph()
        graph.add_input("x", (2,), torch.float32, device="cpu")
        with self.assertRaises(GraphError):
            graph.add_input("x", (2,), torch.float32, device="cpu")

    def test_operand_from_another_graph_rejected(self):
        graph_a = Graph()
        x_a = graph_a.add_input("x", (2,), torch.float32, device="cpu")

        graph_b = Graph()
        graph_b.add_input("x", (2,), torch.float32, device="cpu")
        with self.assertRaises(GraphError):
            graph_b.add_node(AddOp(), [x_a])

    def test_replace_all_uses_updates_both_directions(self):
        graph = Graph()
        x = graph.add_input("x", (2,), torch.float32, device="cpu")
        c = graph.add_constant("c", shape=(2,), dtype=torch.float32, device="cpu")
        first = graph.add_node(AddOp(), [x, c])
        second = graph.add_node(AddOp(), [x, c])
        consumer = graph.add_node(AddOp(), [first, x])
        graph.set_outputs([consumer])

        graph.replace_all_uses(first, second)
        self.assertEqual(graph.users(first), ())
        self.assertEqual(consumer.producer.operands[0], second)
        self.assertIn((consumer.producer, 0), second.users)

        graph.remove_dead_nodes()
        graph.verify()

    def test_remove_dead_node(self):
        graph = Graph()
        x = graph.add_input("x", (2,), torch.float32, device="cpu")
        c = graph.add_constant("c", shape=(2,), dtype=torch.float32, device="cpu")
        dead = graph.add_node(AddOp(), [x, c])
        live = graph.add_node(AddOp(), [x, c])
        graph.set_outputs([live])

        graph.remove_node(dead.producer)
        graph.verify()

        self.assertEqual(len(graph), 1)
        self.assertEqual(graph.users(x), ((live.producer, 0),))

    def test_remove_node_with_live_output_rejected(self):
        graph = Graph()
        x = graph.add_input("x", (2,), torch.float32, device="cpu")
        c = graph.add_constant("c", shape=(2,), dtype=torch.float32, device="cpu")
        producer = graph.add_node(AddOp(), [x, c])
        graph.add_node(AddOp(), [producer, x])

        with self.assertRaises(GraphError):
            graph.remove_node(producer.producer)

    def test_structural_key_is_stable_across_debug_names(self):
        graph_a, *_ = make_graph("x", 2.0, provenance="frontend-a")
        graph_b, *_ = make_graph("renamed", 2.0, provenance="frontend-b")
        self.assertEqual(graph_a.structural_key(), graph_b.structural_key())

    def test_structural_key_changes_with_semantics(self):
        graph_a, *_ = make_graph("x", 2.0)
        graph_b, *_ = make_graph("x", 3.0)
        self.assertNotEqual(graph_a.structural_key(), graph_b.structural_key())

    def test_verify_catches_cycle(self):
        graph = Graph()
        x = graph.add_input("x", (2,), torch.float32, device="cpu")
        y = graph.add_node(AddOp(), [x])
        graph.set_outputs([y])

        # Corrupt the graph deliberately: an input is now produced by a node.
        x.producer = y
        with self.assertRaises(GraphVerifyError):
            graph.verify()

    def test_live_values_at(self):
        graph = Graph()
        x = graph.add_input("x", (2,), torch.float32, device="cpu")
        c = graph.add_constant("c", shape=(2,), dtype=torch.float32, device="cpu")
        y = graph.add_node(AddOp(), [x, c])
        z = graph.add_node(AddOp(), [y, x])
        graph.set_outputs([z])

        live = graph.live_values_at(graph.nodes[1])
        self.assertEqual(live, [x, y])

    def test_topological_sort_returns_nodes(self):
        graph, x, c, y = make_graph()
        ordered = graph.topological_sort()
        self.assertEqual(ordered, graph.nodes)
        self.assertEqual(graph.topological_sort()[-1], graph.nodes[0])

    def test_signature_rejects_wrong_output_count(self):
        graph = Graph()
        x = graph.add_input("x", (4,), torch.float32, device="cpu")
        with self.assertRaises(GraphError):
            graph.add_node(
                ContractOp(),
                [x],
                output_meta=Meta((4,), torch.float32, x.device),
            )

    def test_signature_rejects_wrong_operand_dtype(self):
        graph = Graph()
        x = graph.add_input("x", (4,), torch.float32, device="cpu")
        with self.assertRaises(GraphError):
            graph.add_node(IntInputOp(), [x])

    def test_verify_rechecks_operand_arity(self):
        graph = Graph()
        x = graph.add_input("x", (4,), torch.float32, device="cpu")
        value, count = graph.add_node(ContractOp(), [x])
        graph.set_outputs([value, count])

        # Add an operand through the raw structure so the signature is the
        # first check that can notice the mismatch.
        node = graph.nodes[0]
        node.operands.append(x)
        x.users.append((node, 1))
        with self.assertRaises(GraphVerifyError):
            graph.verify()

    def test_verify_rechecks_operand_dtype(self):
        graph = Graph()
        x = graph.add_input("x", (4,), torch.int64, device="cpu")
        y = graph.add_node(IntInputOp(), [x])
        graph.set_outputs([y])

        x.meta = Meta(x.shape, torch.float32, x.device)
        with self.assertRaises(GraphVerifyError):
            graph.verify()

    def test_verify_catches_missing_producer(self):
        graph = Graph()
        x = graph.add_input("x", (2,), torch.float32, device="cpu")
        c = graph.add_constant("c", shape=(2,), dtype=torch.float32, device="cpu")
        y = graph.add_node(AddOp(), [x, c])
        graph.set_outputs([y])

        y.producer = None
        with self.assertRaises(GraphVerifyError):
            graph.verify()

    def test_verify_catches_unsupported_dtype(self):
        graph = Graph()
        x = graph.add_input("x", (2,), torch.float32, device="cpu")
        c = graph.add_constant("c", shape=(2,), dtype=torch.float32, device="cpu")
        y = graph.add_node(AddOp(), [x, c])
        graph.set_outputs([y])

        bad_meta = Meta(y.shape, torch.float32, y.device)
        object.__setattr__(bad_meta, "dtype", "float32")
        y.meta = bad_meta
        with self.assertRaises(GraphVerifyError):
            graph.verify()

    def test_dead_output_is_rejected_by_default(self):
        graph = Graph()
        x = graph.add_input("x", (2,), torch.float32, device="cpu")
        c = graph.add_constant("c", shape=(2,), dtype=torch.float32, device="cpu")
        graph.add_node(AddOp(), [x, c])
        graph.set_outputs([])

        with self.assertRaises(GraphVerifyError):
            graph.verify()
        graph.verify(allow_dead=True)

    def test_prune_dead_outputs_keeps_a_live_multi_output_node(self):
        graph = Graph()
        x = graph.add_input("x", (4,), torch.float32, device="cpu")
        value, count = graph.add_node(
            MultiOp(), [x], output_names=("value", "count")
        )
        graph.set_outputs([value])

        pruned = graph.prune_dead_outputs()
        graph.verify()

        self.assertEqual(pruned, [count])
        self.assertEqual(graph.nodes[0].outputs, [value])
        self.assertIsNone(count.producer)

    def test_prune_dead_outputs_leaves_fully_dead_nodes_to_removal(self):
        graph = Graph()
        x = graph.add_input("x", (4,), torch.float32, device="cpu")
        graph.add_node(MultiOp(), [x])
        graph.set_outputs([])

        self.assertEqual(graph.prune_dead_outputs(), [])
        self.assertEqual(len(graph), 1)

        graph.remove_dead_nodes()
        graph.verify()
        self.assertEqual(len(graph), 0)

    def test_remove_dead_nodes_reaches_a_fixed_point(self):
        graph = Graph()
        x = graph.add_input("x", (2,), torch.float32, device="cpu")
        c = graph.add_constant("c", shape=(2,), dtype=torch.float32, device="cpu")
        first = graph.add_node(AddOp(), [x, c])
        graph.add_node(AddOp(), [first, c])
        graph.set_outputs([])

        removed = graph.remove_dead_nodes()
        graph.verify()

        self.assertEqual(len(removed), 2)
        self.assertEqual(len(graph), 0)

    def test_debug_serialization(self):
        graph, x, c, y = make_graph(provenance="fx-node")
        data = graph.to_dict()

        self.assertEqual(data["inputs"][0]["name"], "x")
        self.assertEqual(data["constants"][0]["binding_path"], "weights.c")
        self.assertEqual(data["nodes"][0]["op"], "AddOp")
        self.assertEqual(data["nodes"][0]["op_attrs"]["kind"], "add")
        self.assertEqual(data["nodes"][0]["op_attrs"]["scale"], 1.0)
        self.assertEqual(data["nodes"][0]["operands"], [x.id, c.id])
        self.assertEqual(data["outputs"], [y.id])

        parsed = json.loads(graph.to_json())
        self.assertEqual(parsed["nodes"][0]["id"], graph.nodes[0].id)
        self.assertEqual(parsed["nodes"][0]["provenance"], "fx-node")

        text = graph.to_text()
        self.assertIn("input 'x'", text)
        self.assertIn("constant 'c_x'", text)
        self.assertIn("AddOp(", text)
        self.assertIn("return", text)


class TestSignature(TestCase):
    def test_arity_descriptions(self):
        self.assertEqual(Signature(operands=2).operands, 2)
        self.assertEqual(Signature(operands=(1, 3)).operands, (1, 3))
        self.assertEqual(Signature(operands=(1, None)).operands, (1, None))

    def test_invalid_arity_rejected(self):
        with self.assertRaises(GraphError):
            Signature(operands=(-1, 2))
        with self.assertRaises(GraphError):
            Signature(operands=(3, 1))
        with self.assertRaises(GraphError):
            Signature(outputs=-1)
