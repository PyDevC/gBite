"""M3 corpus: Tensor IR inference and reference execution.

Every test in this file checks two contracts at once:

* inference metadata matches the tensor a real PyTorch operation produces,
* reference execution matches eager PyTorch.

The graph helper does the first check per node, so a mismatch is reported at the
node that introduced it rather than at the graph output.
"""

from __future__ import annotations

import unittest

import torch

from gBite.frontend.lowering import method_lowerings
from gBite.graph import Graph, GraphError
from gBite.ir import (
    BatchedMatmulOp,
    BMatmulOp,
    EmbeddingOp,
    LayerNormOp,
    MatmulOp,
    PointwiseOp,
    ShapeOp,
    SoftmaxOp,
    TensorConstructOp,
    TensorIndexOp,
    TensorOp,
    TensorReduceOp,
)
from gBite.ir.interpret import (
    TensorInterpreter,
    assert_allclose,
    compare,
)


def _input(graph: Graph, name: str, tensor: torch.Tensor):
    return graph.add_input(name, tuple(tensor.shape), tensor.dtype, "cpu")


class GraphTestCase(unittest.TestCase):
    def check(self, graph, inputs, expected, constants=None):
        """Verify inference and reference execution against ``expected``."""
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


class TestTensorIRBasics(GraphTestCase):
    def test_imports(self):
        from gBite.ir import (  # noqa: F401
            PointwiseOp,
            ShapeOp,
            TensorIndexOp,
            TensorOp,
            TensorReduceOp,
        )
        from gBite.ir.interpret import TensorInterpreter  # noqa: F401

    def test_broadcast_inference_no_torch(self):
        graph = Graph()
        x = graph.add_input("x", (2, 1), torch.float32, torch.device("cpu"))
        y = graph.add_input("y", (1, 3), torch.float32, torch.device("cpu"))
        z = graph.add_node(PointwiseOp(TensorOp.Add), [x, y])
        graph.set_outputs(z)
        graph.verify()
        self.assertEqual(z.shape, (2, 3))

    def test_broadcast_add_and_residual_chain(self):
        x = torch.randn(2, 1, 4)
        y = torch.randn(1, 3, 1)
        residual = torch.randn(2, 3, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        yv = _input(graph, "y", y)
        rv = _input(graph, "residual", residual)
        summed = graph.add_node(PointwiseOp(TensorOp.Add), [xv, yv])
        out = graph.add_node(PointwiseOp(TensorOp.Add), [summed, rv])
        graph.set_outputs(out)

        self.assertEqual(summed.shape, (2, 3, 4))
        self.check(graph, [x, y, residual], (x + y) + residual)

    def test_scalar_promotion_matches_pytorch(self):
        cases = [
            (
                torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
                3,
                lambda tensor: tensor + 3,
                torch.int32,
            ),
            (
                torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16),
                0.5,
                lambda tensor: tensor + 0.5,
                torch.float16,
            ),
            (
                torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
                0.5,
                lambda tensor: tensor + 0.5,
                torch.get_default_dtype(),
            ),
        ]

        for tensor, scalar, eager, expected_dtype in cases:
            with self.subTest(scalar=scalar, dtype=tensor.dtype):
                graph = Graph()
                xv = _input(graph, "x", tensor)
                out = graph.add_node(
                    PointwiseOp(TensorOp.Add, other=scalar), [xv]
                )
                graph.set_outputs(out)
                self.assertEqual(out.dtype, expected_dtype)
                self.check(graph, [tensor], eager(tensor))

    def test_reductions_and_keepdim(self):
        x = torch.randn(2, 3, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        summed = graph.add_node(
            TensorReduceOp(TensorOp.Sum), [xv], {"dim": 1, "keepdim": True}
        )
        graph.set_outputs(summed)
        self.assertEqual(summed.shape, (2, 1, 4))
        self.check(graph, [x], x.sum(dim=1, keepdim=True))

        # ``keepdim`` is ignored by PyTorch for a full reduction.
        graph = Graph()
        xv = _input(graph, "x", x)
        mean = graph.add_node(
            TensorReduceOp(TensorOp.Mean), [xv], {"dim": None, "keepdim": True}
        )
        graph.set_outputs(mean)
        self.assertEqual(mean.shape, ())
        self.check(graph, [x], x.mean())

        graph = Graph()
        xv = _input(graph, "x", x)
        values, indices = graph.add_node(
            TensorReduceOp(TensorOp.Max), [xv], {"dim": -1, "keepdim": False}
        )
        graph.set_outputs([values, indices])
        self.assertEqual(values.shape, (2, 3))
        self.assertEqual(indices.shape, (2, 3))
        self.assertEqual(indices.dtype, torch.int64)
        self.check(graph, [x], torch.max(x, dim=-1))

    def test_reduction_dtypes_and_correction(self):
        x = torch.randn(2, 3, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(
            TensorReduceOp(TensorOp.Var),
            [xv],
            {"dim": 1, "keepdim": True, "correction": 0},
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 1, 4))
        self.assertEqual(out.dtype, torch.float32)
        self.check(graph, [x], torch.var(x, dim=1, keepdim=True, correction=0))

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(
            TensorReduceOp(TensorOp.ArgMax), [xv], {"dim": -1}
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 3))
        self.assertEqual(out.dtype, torch.int64)
        self.check(graph, [x], torch.argmax(x, dim=-1))

        mask = torch.rand(2, 3, 4) > 0.5
        graph = Graph()
        mv = _input(graph, "mask", mask)
        out = graph.add_node(
            TensorReduceOp(TensorOp.Any), [mv], {"dim": 1, "keepdim": True}
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 1, 4))
        self.assertEqual(out.dtype, torch.bool)
        self.check(graph, [mask], torch.any(mask, dim=1, keepdim=True))

        graph = Graph()
        mv = _input(graph, "mask", mask)
        out = graph.add_node(
            TensorReduceOp(TensorOp.All), [mv], {"dim": None}
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, ())
        self.check(graph, [mask], torch.all(mask))

    def test_view_permute_transpose(self):
        x = torch.randn(2, 3, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        viewed = graph.add_node(ShapeOp(TensorOp.View), [xv], {"shape": (6, 4)})
        permuted = graph.add_node(
            ShapeOp(TensorOp.Permute), [viewed], {"dims": (1, 0)}
        )
        graph.set_outputs(permuted)
        self.assertEqual(permuted.shape, (4, 6))
        self.check(graph, [x], x.reshape(6, 4).permute(1, 0))

        graph = Graph()
        xv = _input(graph, "x", x)
        transposed = graph.add_node(
            ShapeOp(TensorOp.Transpose), [xv], {"dim0": 1, "dim1": 2}
        )
        graph.set_outputs(transposed)
        self.assertEqual(transposed.shape, (2, 4, 3))
        self.check(graph, [x], x.transpose(1, 2))

    def test_slice_and_narrow(self):
        x = torch.randn(2, 6)

        graph = Graph()
        xv = _input(graph, "x", x)
        sliced = graph.add_node(
            ShapeOp(TensorOp.Slice),
            [xv],
            {"dim": 1, "start": 1, "end": 5, "step": 2},
        )
        graph.set_outputs(sliced)
        self.assertEqual(sliced.shape, (2, 2))
        self.check(graph, [x], x[:, 1:5:2])

        graph = Graph()
        xv = _input(graph, "x", x)
        narrowed = graph.add_node(
            ShapeOp(TensorOp.Slice), [xv], {"args": (1, 1, 2)}
        )
        graph.set_outputs(narrowed)
        self.assertEqual(narrowed.shape, (2, 2))
        self.check(graph, [x], x.narrow(1, 1, 2))

    def test_arange(self):
        graph = Graph()
        values = graph.add_node(
            TensorConstructOp(TensorOp.Arange), [], {"args": (0, 5, 1)}
        )
        graph.set_outputs(values)
        self.assertEqual(values.shape, (5,))
        self.assertEqual(values.dtype, torch.int64)
        self.check(graph, [], torch.arange(0, 5, 1))

        graph = Graph()
        values = graph.add_node(
            TensorConstructOp(TensorOp.Arange), [], {"args": (0, 3, 0.5)}
        )
        graph.set_outputs(values)
        self.assertEqual(values.shape, (6,))
        self.assertEqual(values.dtype, torch.get_default_dtype())
        self.check(graph, [], torch.arange(0, 3, 0.5))


class TestTensorIRIndexing(GraphTestCase):
    def test_select(self):
        x = torch.randn(2, 4, 5)

        graph = Graph()
        xv = _input(graph, "x", x)
        selected = graph.add_node(
            TensorIndexOp(TensorOp.Index), [xv], {"args": (1, 2)}
        )
        graph.set_outputs(selected)
        self.assertEqual(selected.shape, (2, 5))
        self.check(graph, [x], x.select(1, 2))

    def test_masked_fill_scalar_and_tensor_value(self):
        x = torch.randn(2, 3)
        mask = torch.tensor(
            [[True, False, True], [False, True, False]], dtype=torch.bool
        )

        graph = Graph()
        xv = _input(graph, "x", x)
        mv = _input(graph, "mask", mask)
        out = graph.add_node(
            TensorIndexOp(TensorOp.MaskedFill),
            [xv, mv],
            {"args": (mv, -1.0)},
        )
        graph.set_outputs(out)
        self.check(graph, [x, mask], x.masked_fill(mask, -1.0))

        fills = torch.tensor(-2.0)
        graph = Graph()
        xv = _input(graph, "x", x)
        mv = _input(graph, "mask", mask)
        fv = _input(graph, "fills", fills)
        out = graph.add_node(
            TensorIndexOp(TensorOp.MaskedFill),
            [xv, mv, fv],
            {"args": (mv, fv)},
        )
        graph.set_outputs(out)
        self.check(graph, [x, mask, fills], x.masked_fill(mask, fills))

    def test_split_and_chunk(self):
        x = torch.randn(2, 6)

        graph = Graph()
        xv = _input(graph, "x", x)
        parts = graph.add_node(
            TensorIndexOp(TensorOp.Split), [xv], {"args": (2, 1)}
        )
        graph.set_outputs(parts)
        self.assertEqual(len(parts), 3)
        self.check(graph, [x], torch.split(x, 2, dim=1))

        graph = Graph()
        xv = _input(graph, "x", x)
        parts = graph.add_node(
            TensorIndexOp(TensorOp.Chunk), [xv], {"args": (4, 1)}
        )
        graph.set_outputs(parts)
        self.assertEqual([part.shape for part in parts], [(2, 2), (2, 2), (2, 2)])
        self.check(graph, [x], torch.chunk(x, 4, dim=1))

    def test_cat_and_stack(self):
        a = torch.randn(2, 3)
        b = torch.randn(2, 3)

        graph = Graph()
        av = _input(graph, "a", a)
        bv = _input(graph, "b", b)
        out = graph.add_node(
            TensorIndexOp(TensorOp.Cat), [av, bv], {"dim": 0}
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, (4, 3))
        self.check(graph, [a, b], torch.cat([a, b], dim=0))

        graph = Graph()
        av = _input(graph, "a", a)
        bv = _input(graph, "b", b)
        out = graph.add_node(
            TensorIndexOp(TensorOp.Stack), [av, bv], {"dim": 1}
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 2, 3))
        self.check(graph, [a, b], torch.stack([a, b], dim=1))


    def test_gather_scatter_and_where(self):
        x = torch.randn(2, 4)
        indices = torch.tensor([[0, 2], [1, 3]], dtype=torch.int64)
        source = torch.randn(2, 2)

        graph = Graph()
        xv = _input(graph, "x", x)
        iv = _input(graph, "indices", indices)
        out = graph.add_node(
            TensorIndexOp(TensorOp.Gather), [xv, iv], {"dim": 1}
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 2))
        self.check(graph, [x, indices], torch.gather(x, 1, indices))

        graph = Graph()
        xv = _input(graph, "x", x)
        iv = _input(graph, "indices", indices)
        sv = _input(graph, "source", source)
        out = graph.add_node(
            TensorIndexOp(TensorOp.Scatter), [xv, iv, sv], {"dim": 1}
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 4))
        self.check(
            graph, [x, indices, source], x.scatter(1, indices, source)
        )

        condition = torch.tensor(
            [[True, False, True, False], [False, True, False, True]]
        )
        a = torch.randn(2, 4)
        b = torch.randn(2, 4)
        graph = Graph()
        cv = _input(graph, "condition", condition)
        av = _input(graph, "a", a)
        bv = _input(graph, "b", b)
        out = graph.add_node(PointwiseOp(TensorOp.Where), [cv, av, bv])
        graph.set_outputs(out)
        self.assertEqual(out.dtype, torch.float32)
        self.check(graph, [condition, a, b], torch.where(condition, a, b))

    def test_squeeze_unsqueeze_expand_repeat_flatten(self):
        x = torch.randn(1, 3)

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(ShapeOp(TensorOp.Squeeze), [xv], {"dim": 0})
        graph.set_outputs(out)
        self.assertEqual(out.shape, (3,))
        self.check(graph, [x], x.squeeze(0))

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(ShapeOp(TensorOp.Unsqueeze), [xv], {"dim": 1})
        graph.set_outputs(out)
        self.assertEqual(out.shape, (1, 1, 3))
        self.check(graph, [x], x.unsqueeze(1))

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(ShapeOp(TensorOp.Expand), [xv], {"sizes": (2, 3)})
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 3))
        self.check(graph, [x], x.expand(2, 3))

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(
            ShapeOp(TensorOp.Repeat), [xv], {"repeats": (2, 2)}
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 6))
        self.check(graph, [x], x.repeat(2, 2))

        y = torch.randn(2, 3, 4)
        graph = Graph()
        yv = _input(graph, "y", y)
        out = graph.add_node(
            ShapeOp(TensorOp.Flatten), [yv], {"start_dim": 1, "end_dim": 2}
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 12))
        self.check(graph, [y], y.flatten(1, 2))


class TestTensorIRCompute(GraphTestCase):
    def test_embedding_with_bound_constant(self):
        torch.manual_seed(0)
        indices = torch.tensor([[0, 2, 1], [3, 1, 0]], dtype=torch.int64)
        weight = torch.randn(4, 5)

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
        self.assertEqual(out.shape, (2, 3, 5))
        self.assertEqual(out.dtype, torch.float32)

        expected = torch.nn.functional.embedding(indices, weight, padding_idx=0)
        # Constants are slots: bind the bytes for this run, by binding path.
        self.check(
            graph,
            [indices],
            expected,
            constants={"model.embed.weight": weight},
        )

    def test_missing_constant_is_reported(self):
        graph = Graph()
        iv = graph.add_input("indices", (2,), torch.int64, "cpu")
        wv = graph.add_constant(
            "weight", shape=(4, 5), dtype=torch.float32, binding_path="w"
        )
        out = graph.add_node(EmbeddingOp(iv, wv), [iv, wv])
        graph.set_outputs(out)

        interpreter = TensorInterpreter(graph)
        with self.assertRaises(KeyError):
            interpreter.run(torch.tensor([0, 1], dtype=torch.int64))

    def test_batched_matmul(self):
        left = torch.randn(2, 3, 4)
        right = torch.randn(2, 4, 5)

        graph = Graph()
        lv = _input(graph, "left", left)
        rv = _input(graph, "right", right)
        out = graph.add_node(BMatmulOp(lv, rv), [lv, rv])
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 3, 5))
        self.check(graph, [left, right], torch.bmm(left, right))

        left = torch.randn(1, 3, 4)
        right = torch.randn(2, 4, 5)
        graph = Graph()
        lv = _input(graph, "left", left)
        rv = _input(graph, "right", right)
        out = graph.add_node(BatchedMatmulOp(lv, rv), [lv, rv])
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 3, 5))
        self.check(graph, [left, right], torch.matmul(left, right))

    def test_softmax_stable_large_logits(self):
        x = torch.randn(2, 3, 4)
        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(SoftmaxOp(xv, dims=-1), [xv], {"dim": -1})
        graph.set_outputs(out)
        self.check(graph, [x], torch.nn.functional.softmax(x, dim=-1))

        large = torch.randn(2, 3, 4) * 100.0
        graph = Graph()
        xv = _input(graph, "x", large)
        out = graph.add_node(SoftmaxOp(xv, dims=-1), [xv], {"dim": -1})
        graph.set_outputs(out)
        self.check(
            graph, [large], torch.nn.functional.softmax(large, dim=-1)
        )

    def test_layer_norm_affine_and_plain(self):
        x = torch.randn(2, 3, 8)
        weight = torch.randn(8)
        bias = torch.randn(8)

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        bv = graph.add_constant("bias", bias)
        out = graph.add_node(
            LayerNormOp(xv, (8,), wv, bv, 1e-5), [xv, wv, bv]
        )
        graph.set_outputs(out)
        self.assertEqual(out.shape, (2, 3, 8))
        self.check(
            graph,
            [x],
            torch.nn.functional.layer_norm(x, (8,), weight, bias, 1e-5),
            constants={"weight": weight, "bias": bias},
        )

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(LayerNormOp(xv, (8,)), [xv])
        graph.set_outputs(out)
        self.check(
            graph, [x], torch.nn.functional.layer_norm(x, (8,))
        )

    def test_native_layer_norm_three_outputs(self):
        x = torch.randn(2, 3, 8)
        weight = torch.randn(8)
        bias = torch.randn(8)

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        bv = graph.add_constant("bias", bias)
        outputs = graph.add_node(
            LayerNormOp(xv, (8,), wv, bv, 1e-5, return_stats=True),
            [xv, wv, bv],
        )
        graph.set_outputs(outputs)
        out, mean, rstd = outputs
        self.assertEqual(out.shape, (2, 3, 8))
        # Statistics keep the normalized axes as size-one dimensions.
        self.assertEqual(mean.shape, (2, 3, 1))
        self.assertEqual(rstd.shape, (2, 3, 1))

        expected = torch.ops.aten.native_layer_norm.default(
            x, (8,), weight, bias, 1e-5
        )
        self.check(
            graph,
            [x],
            expected,
            constants={"weight": weight, "bias": bias},
        )

        # A multi-axis normalized shape keeps one size-one dim per axis.
        x = torch.randn(2, 3, 8)
        graph = Graph()
        xv = _input(graph, "x", x)
        outputs = graph.add_node(
            LayerNormOp(xv, (3, 8), return_stats=True), [xv]
        )
        graph.set_outputs(outputs)
        self.assertEqual(outputs[1].shape, (2, 1, 1))
        self.assertEqual(outputs[2].shape, (2, 1, 1))
        self.check(
            graph,
            [x],
            torch.ops.aten.native_layer_norm.default(x, (3, 8), None, None, 1e-5),
        )


class TestTensorIRMethodCasts(GraphTestCase):
    def _apply_lowering(self, graph, lowered):
        operands = [
            operand
            for operand in lowered.operands
            if getattr(operand, "id", None) is not None
        ]
        out = graph.add_node(lowered.op, operands, lowered.attrs)
        graph.set_outputs(out)
        return out

    def test_float_and_to(self):
        x = torch.randn(2, 3, dtype=torch.float16)

        graph = Graph()
        xv = _input(graph, "x", x)
        out = self._apply_lowering(graph, method_lowerings["float"](xv))
        self.assertEqual(out.dtype, torch.float32)
        self.check(graph, [x], x.float())

        graph = Graph()
        xv = _input(graph, "x", x)
        out = self._apply_lowering(
            graph, method_lowerings["to"](xv, torch.int64)
        )
        self.assertEqual(out.dtype, torch.int64)
        self.check(graph, [x], x.to(torch.int64))

    def test_type_as_uses_the_other_dtype(self):
        x = torch.randn(2, 3, dtype=torch.float16)
        other = torch.randn(4, dtype=torch.float64)

        graph = Graph()
        xv = _input(graph, "x", x)
        ov = _input(graph, "other", other)
        lowered = method_lowerings["type_as"](xv, ov)
        out = self._apply_lowering(graph, lowered)
        self.assertEqual(out.dtype, torch.float64)
        self.check(graph, [x, other], x.type_as(other))


class TestTensorIRRejectsIllegalShapes(unittest.TestCase):
    def test_illegal_broadcast_raises(self):
        graph = Graph()
        a = graph.add_input("a", (2, 3), torch.float32, "cpu")
        b = graph.add_input("b", (4, 5), torch.float32, "cpu")
        with self.assertRaises(GraphError):
            graph.add_node(PointwiseOp(TensorOp.Add), [a, b])

    def test_illegal_reshape_raises(self):
        graph = Graph()
        x = graph.add_input("x", (2, 3), torch.float32, "cpu")
        with self.assertRaises(GraphError):
            graph.add_node(ShapeOp(TensorOp.View), [x], {"shape": (4, 2)})

    def test_matmul_contraction_mismatch_raises(self):
        graph = Graph()
        a = graph.add_input("a", (2, 3), torch.float32, "cpu")
        b = graph.add_input("b", (4, 5), torch.float32, "cpu")
        with self.assertRaises(GraphError):
            graph.add_node(MatmulOp(a, b), [a, b])


class TestComparisonUtilities(unittest.TestCase):
    def test_float_tolerance_and_nan(self):
        self.assertTrue(
            compare(
                torch.tensor([1.0, float("nan"), float("inf")]),
                torch.tensor([1.0 + 1e-6, float("nan"), float("inf")]),
            )
        )
        self.assertFalse(
            compare(torch.tensor([1.0]), torch.tensor([1.1]))
        )
        self.assertFalse(
            compare(torch.tensor([float("nan")]), torch.tensor([0.0]))
        )

    def test_nested_and_dtype_sensitive(self):
        actual = (torch.tensor([1, 2]), torch.tensor([3.0]))
        expected = (torch.tensor([1, 2]), torch.tensor([3.0]))
        self.assertTrue(compare(actual, expected))
        self.assertFalse(
            compare(
                torch.tensor([1], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int64),
            )
        )
        with self.assertRaises(AssertionError):
            assert_allclose(torch.tensor([1.0]), torch.tensor([2.0]))


if __name__ == "__main__":
    unittest.main()
