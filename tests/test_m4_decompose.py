"""M4 corpus: Compute IR decomposition into Tensor IR primitives.

Every corpus test checks both halves of the contract:

* the pre-decomposition graph matches eager PyTorch,
* the post-decomposition graph matches the same eager result with every
  compute op replaced by primitives,
* inference metadata still matches the value produced by reference execution.

The decomposed graph is also verified after the rewrite, which catches stale
use lists, dead values, and ordering mistakes introduced by the pass.
"""

from __future__ import annotations

import unittest

import torch

from gBite.graph import Graph, Meta
from gBite.ir.compute import (
    BatchedMatmulOp,
    BatchNormOp,
    BMatmulOp,
    DropoutOp,
    EmbeddingOp,
    LayerNormOp,
    LinearOp,
    MatmulOp,
    SoftmaxOp,
    StdOp,
    VarianceOp,
)
from gBite.ir.interpret import TensorInterpreter, assert_allclose
from gBite.ir.tensor import (
    PointwiseOp,
    ShapeOp,
    TensorContractionOp,
    TensorIndexOp,
    TensorOp,
    TensorReduceOp,
)
from gBite.passes.decompose import (
    DECOMPOSITION_RULES,
    DecompositionError,
    DecompositionPass,
    DecompositionRule,
    decompose_compute_ops,
)


COMPUTE_OP_TYPES = (
    SoftmaxOp,
    MatmulOp,
    BatchedMatmulOp,
    BMatmulOp,
    LinearOp,
    LayerNormOp,
    VarianceOp,
    StdOp,
    EmbeddingOp,
    DropoutOp,
)


def _input(graph: Graph, name: str, tensor: torch.Tensor):
    return graph.add_input(name, tuple(tensor.shape), tensor.dtype, "cpu")


class _NoDecompositionOp:
    """A semantic op that silently declines to decompose."""

    def infer_output_meta(self, operands, attrs):
        first = operands[0]
        return [Meta(tuple(first.shape), first.dtype, first.device)]

    def decompose(self, shape_env=None, operands=None):
        return None

    def forward(self, *arrays, attrs=None):
        return arrays[0]


class DecompositionTestCase(unittest.TestCase):
    def execute(self, graph, inputs, expected, constants=None):
        """Run a graph, validate every node's metadata, and compare outputs."""
        graph.verify()
        interpreter = TensorInterpreter(graph, constants=constants)
        actual = interpreter.run(*inputs)

        for node in graph.topological_sort():
            produced = interpreter.node_outputs[node.id]
            values = produced if isinstance(produced, tuple) else (produced,)
            self.assertEqual(
                len(values),
                len(node.outputs),
                f"{node.name} produced {len(values)} value(s), "
                f"graph expects {len(node.outputs)}",
            )
            for value, tensor in zip(node.outputs, values):
                if not torch.is_tensor(tensor):
                    continue
                self.assertEqual(
                    tuple(value.shape),
                    tuple(tensor.shape),
                    f"{node.name}: inferred shape does not match eager result",
                )
                self.assertEqual(
                    value.dtype,
                    tensor.dtype,
                    f"{node.name}: inferred dtype does not match eager result",
                )

        assert_allclose(actual, expected)
        return actual

    def decompose_and_check(self, graph, inputs, expected, constants=None):
        """Check eager parity before and after decomposition."""
        self.execute(graph, inputs, expected, constants)

        runner = DecompositionPass(graph)
        runner.run()

        self.assertTrue(runner.decomposed, "no compute node was decomposed")
        self.assertEqual(runner.retained, [])
        for node in graph.nodes:
            self.assertNotIsInstance(
                node.op,
                COMPUTE_OP_TYPES,
                f"{node.name} still uses a Compute IR op",
            )

        # The pass must leave the node list in dependency order, not merely
        # produce a sorted view.
        self.assertEqual(
            [node.id for node in graph.nodes],
            [node.id for node in graph.topological_sort()],
        )

        self.execute(graph, inputs, expected, constants)
        return runner


class TestDecompositionRules(unittest.TestCase):
    def test_rule_table_is_deterministic(self):
        self.assertEqual(
            tuple(rule.name for rule in DECOMPOSITION_RULES),
            (
                "softmax",
                "matmul",
                "batched-matmul",
                "bmm",
                "linear",
                "layer-norm",
                "variance",
                "std",
                "embedding",
                "dropout",
            ),
        )
        self.assertEqual(
            [rule.op_type for rule in DECOMPOSITION_RULES],
            list(COMPUTE_OP_TYPES),
        )

    def test_schedule_hook_is_explicitly_empty(self):
        for op_type in COMPUTE_OP_TYPES:
            self.assertIsNone(op_type().schedule())

    def test_free_function_returns_the_same_graph(self):
        x = torch.randn(2, 3)
        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(SoftmaxOp(xv, dims=-1), [xv], {"dim": -1})
        graph.set_outputs(out)

        result = decompose_compute_ops(graph)
        self.assertIs(result, graph)
        self.assertNotIsInstance(graph.outputs[0].producer.op, COMPUTE_OP_TYPES)


class TestSoftmaxDecomposition(DecompositionTestCase):
    def _graph(self, tensor, dtype=None, dim=-1):
        graph = Graph()
        xv = _input(graph, "x", tensor)
        op = SoftmaxOp(xv, dims=dim, dtype=dtype)
        out = graph.add_node(op, [xv], {"dim": dim, "dtype": dtype})
        graph.set_outputs(out)
        return graph

    def test_stable_large_logits(self):
        logits = torch.randn(2, 3, 4) * 100.0
        expected = torch.nn.functional.softmax(logits, dim=-1)

        graph = self._graph(logits)
        runner = self.decompose_and_check(graph, [logits], expected)

        ops = [node.op for node in graph.nodes]
        self.assertTrue(
            any(
                isinstance(op, TensorReduceOp) and op.op == TensorOp.Max
                for op in ops
            )
        )
        self.assertTrue(
            any(
                isinstance(op, TensorReduceOp) and op.op == TensorOp.Sum
                for op in ops
            )
        )
        self.assertTrue(
            any(
                isinstance(op, PointwiseOp) and op.op == TensorOp.Sub
                for op in ops
            )
        )
        self.assertTrue(
            any(
                isinstance(op, PointwiseOp) and op.op == TensorOp.Exp
                for op in ops
            )
        )
        self.assertTrue(
            any(
                isinstance(op, PointwiseOp) and op.op == TensorOp.Div
                for op in ops
            )
        )
        self.assertEqual(len(runner.decomposed), 1)

    def test_non_last_dimension(self):
        logits = torch.randn(2, 5, 3)
        graph = self._graph(logits, dim=1)
        self.decompose_and_check(
            graph, [logits], torch.nn.functional.softmax(logits, dim=1)
        )

    def test_explicit_dtype_upcasts_and_keeps_output_dtype(self):
        logits = torch.randn(2, 3, 4, dtype=torch.float16)
        expected = torch.nn.functional.softmax(
            logits, dim=-1, dtype=torch.float32
        )
        graph = self._graph(logits, dtype=torch.float32)

        self.decompose_and_check(graph, [logits], expected)
        self.assertEqual(graph.outputs[0].dtype, torch.float32)
        self.assertIsInstance(graph.nodes[0].op, ShapeOp)
        self.assertIs(graph.nodes[0].op.op, TensorOp.ToDtype)

    def test_half_input_accumulates_in_float32_and_returns_half(self):
        logits = torch.randn(2, 3, 4, dtype=torch.float16)
        expected = torch.nn.functional.softmax(logits, dim=-1)
        graph = self._graph(logits)

        self.decompose_and_check(graph, [logits], expected)
        self.assertEqual(graph.outputs[0].dtype, torch.float16)
        cast = graph.nodes[0].op
        self.assertIsInstance(cast, ShapeOp)
        self.assertIs(cast.op, TensorOp.ToDtype)
        self.assertEqual(cast.dtype, torch.float32)


class TestLayerNormDecomposition(DecompositionTestCase):
    def test_affine_uses_eps_operands_and_returns_input_dtype(self):
        x = torch.randn(2, 3, 8)
        weight = torch.randn(8)
        bias = torch.randn(8)
        eps = 1e-3
        expected = torch.nn.functional.layer_norm(
            x, (8,), weight, bias, eps
        )

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        bv = graph.add_constant("bias", bias)
        out = graph.add_node(
            LayerNormOp(xv, (8,), wv, bv, eps), [xv, wv, bv]
        )
        graph.set_outputs(out)

        self.decompose_and_check(
            graph,
            [x],
            expected,
            constants={"weight": weight, "bias": bias},
        )
        self.assertEqual(graph.outputs[0].dtype, x.dtype)

        ops = [node.op for node in graph.nodes]
        self.assertTrue(
            any(
                isinstance(op, TensorReduceOp) and op.op == TensorOp.Mean
                for op in ops
            )
        )
        self.assertTrue(
            any(
                isinstance(op, PointwiseOp) and op.op == TensorOp.Rsqrt
                for op in ops
            )
        )

    def test_non_affine(self):
        x = torch.randn(2, 3, 8)
        expected = torch.nn.functional.layer_norm(x, (8,))

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(LayerNormOp(xv, (8,)), [xv])
        graph.set_outputs(out)

        self.decompose_and_check(graph, [x], expected)
        self.assertEqual(len(graph.constants), 0)

    def test_multi_axis_normalized_shape(self):
        x = torch.randn(2, 3, 8)
        expected = torch.nn.functional.layer_norm(x, (3, 8))

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(LayerNormOp(xv, (3, 8)), [xv])
        graph.set_outputs(out)

        self.decompose_and_check(graph, [x], expected)
        mean = next(
            node
            for node in graph.nodes
            if isinstance(node.op, TensorReduceOp)
            and node.op.op == TensorOp.Mean
        )
        self.assertEqual(mean.outputs[0].shape, (2, 1, 1))

    def test_return_stats_emits_out_mean_and_rstd(self):
        x = torch.randn(2, 3, 8)
        weight = torch.randn(8)
        bias = torch.randn(8)
        eps = 1e-5
        expected = torch.ops.aten.native_layer_norm.default(
            x, (8,), weight, bias, eps
        )

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        bv = graph.add_constant("bias", bias)
        outputs = graph.add_node(
            LayerNormOp(xv, (8,), wv, bv, eps, return_stats=True),
            [xv, wv, bv],
        )
        graph.set_outputs(outputs)
        self.decompose_and_check(
            graph,
            [x],
            expected,
            constants={"weight": weight, "bias": bias},
        )
        self.assertEqual(graph.outputs[0].shape, (2, 3, 8))
        self.assertEqual(graph.outputs[1].shape, (2, 3, 1))
        self.assertEqual(graph.outputs[2].shape, (2, 3, 1))
        self.assertEqual(graph.outputs[1].dtype, torch.float32)
        self.assertEqual(graph.outputs[2].dtype, torch.float32)

    def test_pruned_stat_slots_keep_their_semantic_position(self):
        x = torch.randn(2, 3, 8)
        expected = torch.ops.aten.native_layer_norm.default(
            x, (8,), None, None, 1e-5
        )

        for slot in range(3):
            with self.subTest(slot=slot):
                graph = Graph()
                xv = _input(graph, "x", x)
                outputs = graph.add_node(
                    LayerNormOp(xv, (8,), return_stats=True), [xv]
                )
                graph.set_outputs([outputs[slot]])
                graph.prune_dead_outputs()

                node = outputs[slot].producer
                self.assertEqual(len(node.outputs), 1)
                self.assertEqual(node.output_indices, [slot])

                self.decompose_and_check(graph, [x], expected[slot])

    def test_half_stats_stay_float32(self):
        x = torch.randn(2, 3, 8, dtype=torch.float16)
        # Mixed precision: half input with float32 affine parameters keeps the
        # row statistics in the accumulation dtype (float32) while the output
        # returns to the input dtype.
        weight = torch.randn(8, dtype=torch.float32)
        bias = torch.randn(8, dtype=torch.float32)
        expected = torch.ops.aten.native_layer_norm.default(
            x, (8,), weight, bias, 1e-5
        )

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        bv = graph.add_constant("bias", bias)
        outputs = graph.add_node(
            LayerNormOp(xv, (8,), wv, bv, 1e-5, return_stats=True),
            [xv, wv, bv],
        )
        graph.set_outputs(outputs)

        self.decompose_and_check(
            graph,
            [x],
            expected,
            constants={"weight": weight, "bias": bias},
        )
        self.assertEqual(graph.outputs[0].dtype, torch.float16)
        self.assertEqual(graph.outputs[1].dtype, torch.float32)
        self.assertEqual(graph.outputs[2].dtype, torch.float32)


class TestLinearDecomposition(DecompositionTestCase):
    def test_linear_with_bias_exposes_transpose_matmul_and_add(self):
        x = torch.randn(2, 3, 4)
        weight = torch.randn(5, 4)
        bias = torch.randn(5)
        expected = torch.nn.functional.linear(x, weight, bias)

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        bv = graph.add_constant("bias", bias)
        out = graph.add_node(LinearOp(xv, wv, bv), [xv, wv, bv])
        graph.set_outputs(out)

        self.decompose_and_check(
            graph,
            [x],
            expected,
            constants={"weight": weight, "bias": bias},
        )

        transposes = [
            node
            for node in graph.nodes
            if isinstance(node.op, ShapeOp)
            and node.op.op == TensorOp.Transpose
        ]
        self.assertEqual(len(transposes), 1)
        self.assertEqual(transposes[0].outputs[0].shape, (4, 5))

        contractions = [
            node
            for node in graph.nodes
            if isinstance(node.op, TensorContractionOp)
        ]
        self.assertEqual(len(contractions), 1)
        self.assertIs(contractions[0].op.op, TensorOp.Matmul)
        self.assertEqual(contractions[0].op.transposed_weight, "view")

    def test_linear_without_bias_has_no_add(self):
        x = torch.randn(4, 3)
        weight = torch.randn(2, 3)
        expected = torch.nn.functional.linear(x, weight)

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        out = graph.add_node(LinearOp(xv, wv), [xv, wv])
        graph.set_outputs(out)

        self.decompose_and_check(
            graph, [x], expected, constants={"weight": weight}
        )
        self.assertFalse(
            any(
                isinstance(node.op, PointwiseOp)
                and node.op.op == TensorOp.Add
                for node in graph.nodes
            )
        )

    def test_vector_input(self):
        x = torch.randn(4)
        weight = torch.randn(5, 4)
        bias = torch.randn(5)
        expected = torch.nn.functional.linear(x, weight, bias)

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        bv = graph.add_constant("bias", bias)
        out = graph.add_node(LinearOp(xv, wv, bv), [xv, wv, bv])
        graph.set_outputs(out)

        self.decompose_and_check(
            graph,
            [x],
            expected,
            constants={"weight": weight, "bias": bias},
        )


class TestMatmulDecomposition(DecompositionTestCase):
    def _contraction_kind(self, graph):
        contractions = [
            node.op
            for node in graph.nodes
            if isinstance(node.op, TensorContractionOp)
        ]
        self.assertEqual(len(contractions), 1)
        return contractions[0].op

    def test_matmul_uses_matmul_primitive(self):
        left = torch.randn(2, 3, 4)
        right = torch.randn(4, 5)
        graph = Graph()
        lv = _input(graph, "left", left)
        rv = _input(graph, "right", right)
        out = graph.add_node(MatmulOp(lv, rv), [lv, rv])
        graph.set_outputs(out)

        self.decompose_and_check(graph, [left, right], torch.matmul(left, right))
        self.assertIs(self._contraction_kind(graph), TensorOp.Matmul)

    def test_batched_matmul_keeps_broadcasting_semantics(self):
        left = torch.randn(1, 3, 4)
        right = torch.randn(2, 4, 5)
        graph = Graph()
        lv = _input(graph, "left", left)
        rv = _input(graph, "right", right)
        out = graph.add_node(BatchedMatmulOp(lv, rv), [lv, rv])
        graph.set_outputs(out)

        self.decompose_and_check(graph, [left, right], torch.matmul(left, right))
        self.assertIs(self._contraction_kind(graph), TensorOp.Matmul)

    def test_bmm_uses_strict_batch_matmul_primitive(self):
        left = torch.randn(2, 3, 4)
        right = torch.randn(2, 4, 5)
        graph = Graph()
        lv = _input(graph, "left", left)
        rv = _input(graph, "right", right)
        out = graph.add_node(BMatmulOp(lv, rv), [lv, rv])
        graph.set_outputs(out)

        self.decompose_and_check(graph, [left, right], torch.bmm(left, right))
        self.assertIs(self._contraction_kind(graph), TensorOp.BatchMatmul)


class TestEmbeddingDecomposition(DecompositionTestCase):
    def test_embedding_exposes_gather_and_preserves_options(self):
        indices = torch.tensor([[0, 2, 1], [3, 1, 0]], dtype=torch.int64)
        weight = torch.randn(4, 5)
        expected = torch.nn.functional.embedding(
            indices, weight, padding_idx=0
        )

        graph = Graph()
        iv = _input(graph, "indices", indices)
        wv = graph.add_constant(
            "embedding_weight",
            weight,
            binding_path="model.embed.weight",
        )
        out = graph.add_node(
            EmbeddingOp(iv, wv, padding_idx=0), [iv, wv]
        )
        graph.set_outputs(out)

        self.decompose_and_check(
            graph,
            [indices],
            expected,
            constants={"model.embed.weight": weight},
        )

        lookups = [
            node.op
            for node in graph.nodes
            if isinstance(node.op, TensorIndexOp)
        ]
        self.assertEqual(len(lookups), 1)
        lookup = lookups[0]
        self.assertIs(lookup.op, TensorOp.EmbeddingLookup)
        self.assertEqual(lookup.padding_idx, 0)
        self.assertIsNone(lookup.max_norm)
        self.assertEqual(lookup.norm_type, 2.0)
        self.assertFalse(lookup.scale_grad_by_freq)
        self.assertFalse(lookup.sparse)

    def test_int32_indices(self):
        indices = torch.tensor([0, 1, 2], dtype=torch.int32)
        weight = torch.randn(4, 5)
        expected = torch.nn.functional.embedding(indices, weight)

        graph = Graph()
        iv = _input(graph, "indices", indices)
        wv = graph.add_constant("weight", weight)
        out = graph.add_node(EmbeddingOp(iv, wv), [iv, wv])
        graph.set_outputs(out)

        self.decompose_and_check(
            graph, [indices], expected, constants={"weight": weight}
        )


class TestDecompositionPassContract(DecompositionTestCase):
    def test_decomposition_is_idempotent(self):
        x = torch.randn(2, 3, 4)
        weight = torch.randn(5, 4)
        bias = torch.randn(5)

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        bv = graph.add_constant("bias", bias)
        out = graph.add_node(LinearOp(xv, wv, bv), [xv, wv, bv])
        graph.set_outputs(out)

        constants = {"weight": weight, "bias": bias}
        expected = torch.nn.functional.linear(x, weight, bias)
        runner = self.decompose_and_check(
            graph, [x], expected, constants=constants
        )
        self.assertTrue(runner.decomposed)

        key = graph.structural_key()
        node_ids = [node.id for node in graph.nodes]

        second = DecompositionPass(graph)
        second.run()
        self.assertEqual(second.decomposed, [])
        self.assertEqual(second.retained, [])
        self.assertEqual([node.id for node in graph.nodes], node_ids)
        self.assertEqual(graph.structural_key(), key)
        self.execute(graph, [x], expected, constants=constants)

    def test_explicit_retain_keeps_the_compute_op(self):
        x = torch.randn(2, 3)
        expected = torch.nn.functional.softmax(x, dim=-1)

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(
            SoftmaxOp(xv, dims=-1, retain=True), [xv], {"dim": -1}
        )
        graph.set_outputs(out)

        runner = DecompositionPass(graph)
        runner.run()

        self.assertEqual(runner.decomposed, [])
        self.assertEqual(runner.retained, [out.producer])
        self.assertIn(out.producer, graph.nodes)
        self.assertIsInstance(out.producer.op, SoftmaxOp)
        self.assertTrue(out.producer.op.retain)
        self.execute(graph, [x], expected)

    def test_silent_retention_is_an_error(self):
        graph = Graph()
        xv = _input(graph, "x", torch.randn(2, 3))
        out = graph.add_node(_NoDecompositionOp(), [xv])
        graph.set_outputs(out)

        runner = DecompositionPass(
            graph,
            rules=(DecompositionRule(_NoDecompositionOp, "no-decomposition"),),
        )
        with self.assertRaises(DecompositionError):
            runner.run()

    def test_unregistered_compute_op_requires_explicit_retain(self):
        graph = Graph()
        xv = _input(graph, "x", torch.randn(2, 3))
        out = graph.add_node(BatchNormOp(xv), [xv])
        graph.set_outputs(out)

        with self.assertRaises(DecompositionError):
            DecompositionPass(graph).run()

    def test_unregistered_compute_op_can_be_retained(self):
        x = torch.randn(2, 3)
        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(
            DropoutOp(xv, p=0.0, training=False, retain=True), [xv]
        )
        graph.set_outputs(out)

        runner = DecompositionPass(graph)
        runner.run()

        self.assertEqual(runner.decomposed, [])
        self.assertEqual(runner.retained, [out.producer])
        self.assertIsInstance(out.producer.op, DropoutOp)
        self.execute(graph, [x], x)


if __name__ == "__main__":
    unittest.main()
