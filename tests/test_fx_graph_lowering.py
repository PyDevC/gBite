from __future__ import annotations

import operator
from unittest import TestCase

import torch

from gBite.frontend.errors import LoweringError
from gBite.frontend.graph import FallbackOp, FxGraphLowering
from gBite.ir import LinearOp, PointwiseOp, TensorOp


def _empty(shape, dtype=torch.float32):
    return torch.empty(shape, dtype=dtype)


def _annotate(node, value):
    node.meta["val"] = value
    return node


def make_pointwise_gm():
    graph = torch.fx.Graph()
    x = _annotate(graph.placeholder("x"), _empty((2, 3)))
    # ``(2, 3) + (1, 3)`` is a legal broadcast; ``(2, 3) + (3, 3)`` is not.
    weight = _annotate(graph.get_attr("weight"), _empty((1, 3)))
    added = _annotate(graph.call_function(torch.add, (x, weight)), _empty((2, 3)))
    out = _annotate(graph.call_function(torch.relu, (added,)), _empty((2, 3)))
    graph.output(out)

    root = torch.nn.Module()
    root.register_buffer("weight", _empty((1, 3)))
    return torch.fx.GraphModule(root, graph)


def make_multi_output_gm():
    graph = torch.fx.Graph()
    x = _annotate(graph.placeholder("x"), _empty((2, 3)))
    maximum = _annotate(
        graph.call_function(torch.max, (x, 1)),
        (_empty((2,)), _empty((2,), dtype=torch.int64)),
    )
    values = _annotate(
        graph.call_function(operator.getitem, (maximum, 0)),
        _empty((2,)),
    )
    graph.output(values)
    return torch.fx.GraphModule(torch.nn.Module(), graph)


def make_unsupported_gm():
    graph = torch.fx.Graph()
    x = _annotate(graph.placeholder("x"), _empty((2, 3)))
    out = _annotate(graph.call_function(torch.sign, (x,)), _empty((2, 3)))
    graph.output(out)
    return torch.fx.GraphModule(torch.nn.Module(), graph)


def make_fallback_chain_gm():
    graph = torch.fx.Graph()
    x = _annotate(graph.placeholder("x"), _empty((2, 3)))
    signed = _annotate(
        graph.call_function(torch.sign, (x,)), _empty((2, 3))
    )
    arccos = _annotate(
        graph.call_function(torch.acos, (signed,)), _empty((2, 3))
    )
    out = _annotate(graph.call_function(torch.relu, (arccos,)), _empty((2, 3)))
    graph.output(out)
    return torch.fx.GraphModule(torch.nn.Module(), graph)


class _BertShapedRoot(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(16, 8)
        self.query = torch.nn.Linear(8, 8)
        self.key = torch.nn.Linear(8, 8)
        self.value = torch.nn.Linear(8, 8)
        self.output = torch.nn.Linear(8, 8)
        self.norm = torch.nn.LayerNorm(8)


def make_bert_shaped_gm():
    """A BERT-shaped fixture built from the supported op set.

    This replaces the old test's undeclared ``bert_pytorch`` dependency. The
    real BERT model test remains a user-run check because it needs an external
    package that this repository does not install.
    """
    graph = torch.fx.Graph()
    tokens = _annotate(
        graph.placeholder("tokens"), _empty((2, 4), dtype=torch.int64)
    )
    embedded = _annotate(
        graph.call_module("embed", (tokens,)), _empty((2, 4, 8))
    )
    query = _annotate(
        graph.call_module("query", (embedded,)), _empty((2, 4, 8))
    )
    key = _annotate(graph.call_module("key", (embedded,)), _empty((2, 4, 8)))
    value = _annotate(
        graph.call_module("value", (embedded,)), _empty((2, 4, 8))
    )
    key_t = _annotate(
        graph.call_method("transpose", (key, -2, -1)), _empty((2, 8, 4))
    )
    scores = _annotate(
        graph.call_function(torch.matmul, (query, key_t)), _empty((2, 4, 4))
    )
    probs = _annotate(
        graph.call_function(torch.nn.functional.softmax, (scores, -1)),
        _empty((2, 4, 4)),
    )
    context = _annotate(
        graph.call_function(torch.matmul, (probs, value)), _empty((2, 4, 8))
    )
    projected = _annotate(
        graph.call_module("output", (context,)), _empty((2, 4, 8))
    )
    residual = _annotate(
        graph.call_function(torch.add, (projected, embedded)), _empty((2, 4, 8))
    )
    normalized = _annotate(
        graph.call_module("norm", (residual,)), _empty((2, 4, 8))
    )
    out = _annotate(
        graph.call_function(torch.nn.functional.gelu, (normalized,)),
        _empty((2, 4, 8)),
    )
    graph.output(out)
    return torch.fx.GraphModule(_BertShapedRoot(), graph)


class _LinearRoot(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)


def make_linear_gm():
    graph = torch.fx.Graph()
    x = _annotate(graph.placeholder("x"), _empty((4, 3)))
    out = _annotate(graph.call_module("linear", (x,)), _empty((4, 2)))
    graph.output(out)
    return torch.fx.GraphModule(_LinearRoot(), graph)


class TestFxGraphLowering(TestCase):
    def test_pointwise_graph_uses_typed_ssa_values(self):
        gm = make_pointwise_gm()
        graph = FxGraphLowering(gm, [_empty((2, 3))]).run()
        graph.verify()

        self.assertEqual(len(graph.inputs), 1)
        self.assertEqual(len(graph.constants), 1)
        self.assertEqual(len(graph.nodes), 2)
        self.assertIsInstance(graph.nodes[0].op, PointwiseOp)
        self.assertIs(graph.nodes[0].op.op, TensorOp.Add)
        self.assertIs(graph.nodes[1].op.op, TensorOp.Relu)
        self.assertEqual(graph.outputs, [graph.nodes[1].outputs[0]])
        self.assertIs(graph.nodes[1].operands[0], graph.nodes[0].outputs[0])

    def test_module_parameters_become_separate_constants(self):
        gm = make_linear_gm()
        graph = FxGraphLowering(gm, [_empty((4, 3))]).run()
        graph.verify()

        self.assertEqual(len(graph.constants), 2)
        names = [value.name for value in graph.constants.values()]
        self.assertEqual(len(names), len(set(names)))

        node = graph.nodes[0]
        self.assertIsInstance(node.op, LinearOp)
        self.assertEqual(len(node.operands), 3)

    def test_unused_multi_output_slot_is_pruned(self):
        gm = make_multi_output_gm()
        graph = FxGraphLowering(gm, [_empty((2, 3))]).run()
        graph.verify()

        self.assertEqual(len(graph.nodes), 1)
        self.assertEqual(len(graph.nodes[0].outputs), 1)
        self.assertEqual(graph.nodes[0].outputs[0].dtype, torch.float32)

    def test_strict_mode_raises_at_the_responsible_node(self):
        gm = make_unsupported_gm()
        with self.assertRaises(LoweringError) as ctx:
            FxGraphLowering(gm, [_empty((2, 3))]).run()
        self.assertIn("sign", str(ctx.exception))
        self.assertIn("operands=", str(ctx.exception))
        self.assertIn("x(2,3)", str(ctx.exception).replace(" ", ""))

    def test_non_strict_mode_inserts_a_fallback_node(self):
        gm = make_unsupported_gm()
        graph = FxGraphLowering(gm, [_empty((2, 3))], strict=False).run()
        graph.verify()

        self.assertIsInstance(graph.nodes[0].op, FallbackOp)
        self.assertEqual(graph.nodes[0].attrs["route"], "fallback")
        self.assertIn("sign", graph.nodes[0].op.target)

    def test_bite_compile_returns_compiled_program(self):
        from gBite import bite_compile
        from gBite.runtime import CompiledProgram

        gm = make_pointwise_gm()
        result = bite_compile(gm, [_empty((2, 3))])

        self.assertIsInstance(result, CompiledProgram)
        self.assertIs(gm._gbite_program, result)
        self.assertIsNotNone(gm._gbite_graph)
        self.assertIsNone(gm._gbite_error)

    def test_diagnostic_mode_attaches_errors_without_raising(self):
        from gBite import bite_compile

        gm = make_unsupported_gm()
        result = bite_compile(gm, [_empty((2, 3))], diagnostic=True, strict=True)

        self.assertIs(result, gm)
        self.assertIsNone(gm._gbite_graph)
        self.assertIsInstance(gm._gbite_error, LoweringError)


class TestFallbackRegions(TestCase):
    def test_chained_unsupported_ops_form_one_region(self):
        gm = make_fallback_chain_gm()
        graph = FxGraphLowering(gm, [_empty((2, 3))], strict=False).run()
        graph.verify()

        fallback_nodes = [
            node for node in graph.nodes if isinstance(node.op, FallbackOp)
        ]
        self.assertEqual(len(fallback_nodes), 1)
        self.assertEqual(len(fallback_nodes[0].op.targets), 2)
        self.assertEqual(graph.diagnostics["fallback_regions"], 1)
        self.assertEqual(graph.diagnostics["fallback_nodes"], 2)

    def test_fallback_region_runs_eagerly(self):
        gm = make_fallback_chain_gm()
        graph = FxGraphLowering(gm, [_empty((2, 3))], strict=False).run()
        fallback = next(
            node for node in graph.nodes if isinstance(node.op, FallbackOp)
        )

        x = torch.tensor([[1.0, -2.0, 0.0], [3.0, 0.0, -4.0]])
        (result,) = fallback.op.run(x)
        expected = torch.acos(torch.sign(x))
        self.assertTrue(torch.allclose(result, expected))

    def test_report_counts_fallback_regions(self):
        from gBite.frontend.debug import format_report

        gm = make_fallback_chain_gm()
        graph = FxGraphLowering(gm, [_empty((2, 3))], strict=False).run()
        report = format_report(graph)

        self.assertIn('"fallback": 1', report)
        self.assertIn("fallback_targets=", report)
        self.assertIn("frontend=", report)


class TestBertShapedLowering(TestCase):
    def test_bert_shaped_fixture_lowers_without_fallback(self):
        gm = make_bert_shaped_gm()
        graph = FxGraphLowering(gm, [_empty((2, 4), dtype=torch.int64)]).run()
        graph.verify()

        self.assertEqual(graph.diagnostics["fallback_regions"], 0)
        self.assertFalse(
            any(isinstance(node.op, FallbackOp) for node in graph.nodes)
        )


class TestExternalBertLowering(TestCase):
    def test_bert_lowering(self):
        """Optional user-run check against the external ``bert_pytorch`` model."""
        try:
            from bert_pytorch import BERT
        except ImportError:
            self.skipTest("bert_pytorch is not installed; user-run only")

        from gBite import bite_compile

        if not torch.cuda.is_available():
            self.skipTest("gBite Triton kernels require a CUDA device")

        device = torch.device("cuda")
        model = BERT(1000).to(device)
        model.eval()

        dummy_input_ids = torch.randint(
            0, 1000, (1, 128), dtype=torch.long, device=device
        )
        dummy_segment_info = torch.zeros(
            (1, 128), dtype=torch.long, device=device
        )
        example_inputs = [dummy_input_ids, dummy_segment_info]
        compiled = torch.compile(model, backend=bite_compile)
        compiled(*example_inputs)
