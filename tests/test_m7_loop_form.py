"""M7 corpus: per-op Loop formation and super-program assembly."""

from __future__ import annotations

import unittest

import torch

from gBite.graph import Graph
from gBite.ir.compute import LayerNormOp, LinearOp, SoftmaxOp
from gBite.ir.interpret import TensorInterpreter, assert_allclose, run_loop_ir
from gBite.ir.loop import (
    Barrier,
    LoopLoweringError,
    PhaseDependencyGraph,
    PhaseRecord,
    Repeat,
    form_loops,
)
from gBite.ir.loop.ir import Phase, UnaryOp
from gBite.ir.tensor import (
    PointwiseOp,
    ShapeOp,
    TensorConstructOp,
    TensorContractionOp,
    TensorIndexOp,
    TensorOp,
    TensorReduceOp,
)
from gBite.passes.decompose import decompose_compute_ops
from gBite.passes.loop_form import form_loops as pass_form_loops
from gBite.shape import ShapeEnv


def _input(graph: Graph, name: str, tensor: torch.Tensor):
    return graph.add_input(name, tuple(tensor.shape), tensor.dtype, "cpu")


def _run_lowered(
    graph: Graph,
    inputs: list[torch.Tensor],
    *,
    constants: dict[str, torch.Tensor] | None = None,
    shape_env=None,
    repeats=None,
    shape_values=None,
):
    """Reference-run the graph, lower it, and check the loop program agrees."""
    graph.verify()
    expected = TensorInterpreter(graph, constants=constants).run(*inputs)
    program = form_loops(graph, shape_env, repeats=repeats)
    actual = run_loop_ir(
        program,
        inputs,
        constants=constants,
        shape_values=shape_values,
    )
    assert_allclose(actual, expected)
    return program, expected


class TestPointwiseLowering(unittest.TestCase):
    def test_chain_matches_tensor_ir_and_inserts_barriers(self):
        x = torch.randn(2, 3)
        bias = torch.randn(3)

        graph = Graph()
        xv = _input(graph, "x", x)
        bv = _input(graph, "bias", bias)
        add = graph.add_node(PointwiseOp(TensorOp.Add), [xv, bv])
        scale = graph.add_node(PointwiseOp(TensorOp.Mul, other=0.5), [add])
        gelu = graph.add_node(
            PointwiseOp(TensorOp.Gelu), [scale], {"approximate": "tanh"}
        )
        out = graph.add_node(PointwiseOp(TensorOp.Relu), [gelu])
        graph.set_outputs(out)

        program, _ = _run_lowered(graph, [x, bias])
        self.assertEqual(
            [item.name for item in program.body if isinstance(item, Phase)],
            [node.name for node in graph.nodes],
        )
        self.assertGreaterEqual(
            sum(isinstance(item, Barrier) for item in program.body), 3
        )
        self.assertIn("gelu_tanh", program.print())

    def test_broadcast_where_and_select(self):
        condition = torch.tensor([[True], [False]])
        left = torch.randn(1, 4)
        right = torch.randn(2, 4)

        graph = Graph()
        cv = _input(graph, "condition", condition)
        lv = _input(graph, "left", left)
        rv = _input(graph, "right", right)
        out = graph.add_node(TensorIndexOp(TensorOp.Where), [cv, lv, rv])
        graph.set_outputs(out)

        program, _ = _run_lowered(graph, [condition, left, right])
        self.assertIn("select(", program.print())

    def test_cast_and_unary_ops(self):
        x = torch.randn(2, 5)

        graph = Graph()
        xv = _input(graph, "x", x)
        cast = graph.add_node(
            ShapeOp(TensorOp.ToDtype, dtype=torch.float64), [xv]
        )
        erf = graph.add_node(PointwiseOp(TensorOp.Erf), [cast])
        sigmoid = graph.add_node(PointwiseOp(TensorOp.Sigmoid), [erf])
        silu = graph.add_node(PointwiseOp(TensorOp.Silu), [sigmoid])
        graph.set_outputs(silu)

        program, _ = _run_lowered(graph, [x])
        text = program.print()
        self.assertIn("cast<torch.float64>", text)
        self.assertIn("erf(", text)
        self.assertIn("silu(", text)

    def test_comparison_and_scalar_operand(self):
        x = torch.randn(3, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        positive = graph.add_node(PointwiseOp(TensorOp.GT, other=0.0), [xv])
        graph.set_outputs(positive)

        program, _ = _run_lowered(graph, [x])
        text = program.print()
        self.assertIn("load(x[", text)
        self.assertIn(" > 0.0", text)


class TestReductionLowering(unittest.TestCase):
    def test_sum_is_two_phase_with_workspace_and_barrier(self):
        x = torch.randn(2, 3, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(
            TensorReduceOp(TensorOp.Sum, dim=1, keepdim=True), [xv]
        )
        graph.set_outputs(out)

        program, _ = _run_lowered(graph, [x])
        phases = [item for item in program.body if isinstance(item, Phase)]
        self.assertEqual(len(phases), 2)
        self.assertEqual(phases[0].name, f"{out.producer.name}:partial")
        self.assertEqual(phases[1].name, f"{out.producer.name}:final")
        self.assertIn(Barrier(), program.body)
        self.assertTrue(
            any("__partial" in buffer.name for buffer in program.workspaces)
        )

    def test_mean_full_reduction_matches_reference(self):
        x = torch.randn(3, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(TensorReduceOp(TensorOp.Mean), [xv])
        graph.set_outputs(out)

        _run_lowered(graph, [x])

    def test_max_keepdim_uses_values_slot_after_pruning(self):
        x = torch.randn(2, 3, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        values, indices = graph.add_node(
            TensorReduceOp(TensorOp.Max, dim=1, keepdim=True), [xv]
        )
        graph.set_outputs(values)
        graph.prune_dead_outputs()

        node = values.producer
        self.assertEqual(node.output_indices, [0])

        program, _ = _run_lowered(graph, [x])
        self.assertIn("reduce(", program.print())
        self.assertIn("op=max", program.print())

    def test_prod_and_min(self):
        x = torch.rand(2, 3, 4) + 0.5

        graph = Graph()
        xv = _input(graph, "x", x)
        product = graph.add_node(TensorReduceOp(TensorOp.Prod, dim=2), [xv])
        minimum, _ = graph.add_node(TensorReduceOp(TensorOp.Min, dim=1), [xv])
        # Different reductions produce different shapes; keep them as separate
        # graph outputs instead of forcing an invalid broadcast. Min also
        # produces an unused index slot, which must be pruned before lowering.
        graph.set_outputs([product, minimum])
        graph.prune_dead_outputs()

        _run_lowered(graph, [x])


class TestLayoutLowering(unittest.TestCase):
    def test_view_permute_transpose_flatten(self):
        x = torch.randn(2, 3, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        view = graph.add_node(ShapeOp(TensorOp.View), [xv], {"shape": (6, 4)})
        permute = graph.add_node(
            ShapeOp(TensorOp.Permute, dims=(1, 0)), [view]
        )
        transpose = graph.add_node(
            ShapeOp(TensorOp.Transpose, dim0=0, dim1=1), [permute]
        )
        flatten = graph.add_node(
            ShapeOp(TensorOp.Flatten), [transpose], {"start_dim": 0, "end_dim": 1}
        )
        graph.set_outputs(flatten)

        _run_lowered(graph, [x])

    def test_expand_and_repeat(self):
        x = torch.randn(2, 3)

        graph = Graph()
        xv = _input(graph, "x", x)
        expanded = graph.add_node(
            ShapeOp(TensorOp.Expand), [xv], {"sizes": (4, 2, 3)}
        )
        repeated = graph.add_node(
            ShapeOp(TensorOp.Repeat), [expanded], {"repeats": (2, 1, 2)}
        )
        graph.set_outputs(repeated)

        _run_lowered(graph, [x])

    def test_slice_and_squeeze_unsqueeze(self):
        x = torch.randn(2, 6, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        sliced = graph.add_node(
            ShapeOp(TensorOp.Slice), [xv], {"args": (1, 1, 5, 2)}
        )
        unsqueeze = graph.add_node(
            ShapeOp(TensorOp.UnSqueeze, dim=1), [sliced]
        )
        squeeze = graph.add_node(ShapeOp(TensorOp.Squeeze, dim=1), [unsqueeze])
        graph.set_outputs(squeeze)

        _run_lowered(graph, [x])


class TestGatherAndIndexingLowering(unittest.TestCase):
    def test_gather_uses_index_operand(self):
        x = torch.randn(2, 4, 3)
        index = torch.tensor(
            [
                [[0, 1, 2], [3, 0, 1]],
                [[1, 2, 3], [0, 1, 2]],
            ],
            dtype=torch.int64,
        )

        graph = Graph()
        xv = _input(graph, "x", x)
        iv = _input(graph, "index", index)
        out = graph.add_node(TensorIndexOp(TensorOp.Gather), [xv, iv], {"dim": 1})
        graph.set_outputs(out)

        _run_lowered(graph, [x, index])

    def test_embedding_with_padding_idx(self):
        indices = torch.tensor([[0, 2, 1], [3, 1, 0]], dtype=torch.int64)
        weight = torch.randn(4, 5)

        graph = Graph()
        iv = _input(graph, "indices", indices)
        wv = graph.add_constant("weight", weight)
        out = graph.add_node(
            TensorIndexOp(TensorOp.EmbeddingLookup),
            [iv, wv],
            {"padding_idx": 0},
        )
        graph.set_outputs(out)

        _run_lowered(graph, [indices], constants={"weight": weight})

    def test_masked_fill_and_select(self):
        x = torch.randn(2, 4)
        mask = torch.tensor([[True, False, False, True], [False, True, False, False]])

        graph = Graph()
        xv = _input(graph, "x", x)
        mv = _input(graph, "mask", mask)
        filled = graph.add_node(
            TensorIndexOp(TensorOp.MaskedFill),
            [xv, mv],
            {"args": (mv, -3.0)},
        )
        selected = graph.add_node(
            TensorIndexOp(TensorOp.Index), [filled], {"args": (1, 2)}
        )
        graph.set_outputs(selected)

        _run_lowered(graph, [x, mask])

    def test_basic_getitem_slice_and_integer(self):
        x = torch.randn(2, 4)

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(
            TensorIndexOp(TensorOp.Index),
            [xv],
            {"index": (slice(None), 2)},
        )
        graph.set_outputs(out)

        _run_lowered(graph, [x])

    def test_cat_stack_chunk(self):
        left = torch.randn(2, 3)
        right = torch.randn(2, 2)

        cat_graph = Graph()
        lv = _input(cat_graph, "left", left)
        rv = _input(cat_graph, "right", right)
        cat = cat_graph.add_node(TensorIndexOp(TensorOp.Cat), [lv, rv], {"dim": 1})
        cat_graph.set_outputs(cat)
        _run_lowered(cat_graph, [left, right])

        stack_graph = Graph()
        stack_left = torch.randn(2, 3)
        stack_right = torch.randn(2, 3)
        lv = _input(stack_graph, "left", stack_left)
        rv = _input(stack_graph, "right", stack_right)
        stack = stack_graph.add_node(
            TensorIndexOp(TensorOp.Stack), [lv, rv], {"dim": 0}
        )
        stack_graph.set_outputs(stack)
        _run_lowered(stack_graph, [stack_left, stack_right])

        chunk_graph = Graph()
        x = torch.randn(2, 5)
        xv = _input(chunk_graph, "x", x)
        parts = chunk_graph.add_node(
            TensorIndexOp(TensorOp.Chunk), [xv], {"args": (2, 1)}
        )
        chunk_graph.set_outputs(parts)
        _run_lowered(chunk_graph, [x])


class TestConstructionLowering(unittest.TestCase):
    def test_arange_zeros_and_full(self):
        graph = Graph()
        arange = graph.add_node(
            TensorConstructOp(TensorOp.Arange), [], {"args": (0, 6, 2)}
        )
        zeros = graph.add_node(
            TensorConstructOp(TensorOp.Zeros),
            [],
            {"shape": (2, 3), "dtype": torch.float32},
        )
        full = graph.add_node(
            TensorConstructOp(TensorOp.Full),
            [],
            {"shape": (2, 3), "dtype": torch.float32, "fill_value": 2.5},
        )
        total = graph.add_node(PointwiseOp(TensorOp.Mul), [zeros, full])
        graph.set_outputs([arange, total])

        _run_lowered(graph, [])


class TestContractionLowering(unittest.TestCase):
    def _graph(self, left, right, op=TensorOp.Matmul):
        graph = Graph()
        lv = _input(graph, "left", left)
        rv = _input(graph, "right", right)
        out = graph.add_node(TensorContractionOp(op), [lv, rv])
        graph.set_outputs(out)
        return graph

    def test_matrix_matrix(self):
        left = torch.randn(2, 3)
        right = torch.randn(3, 4)
        _run_lowered(self._graph(left, right), [left, right])

    def test_vector_matrix_and_matrix_vector(self):
        vector = torch.randn(3)
        matrix = torch.randn(3, 4)
        rhs = torch.randn(4)
        _run_lowered(self._graph(vector, matrix), [vector, matrix])
        _run_lowered(self._graph(matrix, rhs), [matrix, rhs])

    def test_batched_broadcast_matmul(self):
        left = torch.randn(1, 2, 3)
        right = torch.randn(4, 3, 5)
        _run_lowered(self._graph(left, right), [left, right])

    def test_strict_batch_matmul(self):
        left = torch.randn(2, 2, 3)
        right = torch.randn(2, 3, 4)
        _run_lowered(
            self._graph(left, right, TensorOp.BatchMatmul), [left, right]
        )


class TestAssemblyContracts(unittest.TestCase):
    def test_shape_parameters_are_declared_and_verified(self):
        env = ShapeEnv()
        S = env.symbol("S")
        x = torch.randn(3, 4)

        graph = Graph()
        xv = graph.add_input("x", (S, 4), torch.float32, "cpu")
        out = graph.add_node(PointwiseOp(TensorOp.Mul, other=2.0), [xv])
        graph.set_outputs(out)

        program, _ = _run_lowered(
            graph, [x], shape_env=env, shape_values={"S": 3}
        )
        self.assertIn("S", program.shape_params)
        self.assertIn("shape_params=['S']", program.print())

    def test_repeat_wraps_phase_group_with_internal_barrier(self):
        x = torch.randn(2, 3)

        graph = Graph()
        xv = _input(graph, "x", x)
        out = graph.add_node(PointwiseOp(TensorOp.Add, other=1.0), [xv])
        graph.set_outputs(out)

        program, _ = _run_lowered(
            graph, [x], repeats={out.producer.name: 3}
        )
        repeats = [item for item in program.body if isinstance(item, Repeat)]
        self.assertEqual(len(repeats), 1)
        self.assertEqual(repeats[0].count, 3)
        self.assertTrue(any(isinstance(item, Barrier) for item in repeats[0].body))
        self.assertEqual(
            len([item for item in repeats[0].body if isinstance(item, Phase)]), 1
        )

    def test_dependency_graph_reports_edges_and_hazards(self):
        records = [
            PhaseRecord(
                Phase("a"),
                reads=frozenset({"x"}),
                writes=frozenset({"tmp"}),
            ),
            PhaseRecord(
                Phase("b"),
                reads=frozenset({"tmp"}),
                writes=frozenset({"tmp"}),
            ),
            PhaseRecord(
                Phase("c"),
                reads=frozenset({"tmp"}),
                writes=frozenset({"y"}),
            ),
        ]
        dependencies = PhaseDependencyGraph(records)
        self.assertIn((0, 1), dependencies.edges())
        self.assertIn((1, 2), dependencies.edges())
        self.assertEqual(dependencies.predecessors(1), (0,))
        self.assertEqual(dependencies.required_barriers(), {1, 2})

    def test_undecomposed_compute_op_is_rejected(self):
        graph = Graph()
        xv = _input(graph, "x", torch.randn(2, 3))
        out = graph.add_node(SoftmaxOp(xv, dims=-1), [xv], {"dim": -1})
        graph.set_outputs(out)
        with self.assertRaises(LoopLoweringError):
            form_loops(graph)

    def test_pass_module_reexports_lowering(self):
        graph = Graph()
        xv = _input(graph, "x", torch.randn(2, 3))
        out = graph.add_node(PointwiseOp(TensorOp.Relu), [xv])
        graph.set_outputs(out)
        self.assertIs(type(pass_form_loops(graph)), type(form_loops(graph)))

    def test_program_has_no_block_or_autotune_attributes(self):
        graph = Graph()
        xv = _input(graph, "x", torch.randn(2, 3))
        out = graph.add_node(PointwiseOp(TensorOp.Relu), [xv])
        graph.set_outputs(out)
        program = form_loops(graph)
        text = program.print().lower()
        for word in ("num_warps", "tile_size", "num_stages", "shared_memory", "tl_dot"):
            self.assertNotIn(word, text)


class TestBertEncoderBlock(unittest.TestCase):
    def test_encoder_block_assembles_and_matches_reference(self):
        torch.manual_seed(7)
        batch, sequence, hidden = 2, 4, 8
        heads, head_dim = 2, 4
        ffn = 16

        x = torch.randn(batch, sequence, hidden)
        constants = {
            "ln1_weight": torch.randn(hidden),
            "ln1_bias": torch.randn(hidden),
            "qkv_weight": torch.randn(3 * hidden, hidden),
            "qkv_bias": torch.randn(3 * hidden),
            "out_weight": torch.randn(hidden, hidden),
            "out_bias": torch.randn(hidden),
            "ln2_weight": torch.randn(hidden),
            "ln2_bias": torch.randn(hidden),
            "ffn1_weight": torch.randn(ffn, hidden),
            "ffn1_bias": torch.randn(ffn),
            "ffn2_weight": torch.randn(hidden, ffn),
            "ffn2_bias": torch.randn(hidden),
        }

        graph = Graph()
        xv = _input(graph, "x", x)
        ln1_w = graph.add_constant("ln1_weight", constants["ln1_weight"])
        ln1_b = graph.add_constant("ln1_bias", constants["ln1_bias"])
        qkv_w = graph.add_constant("qkv_weight", constants["qkv_weight"])
        qkv_b = graph.add_constant("qkv_bias", constants["qkv_bias"])
        out_w = graph.add_constant("out_weight", constants["out_weight"])
        out_b = graph.add_constant("out_bias", constants["out_bias"])
        ln2_w = graph.add_constant("ln2_weight", constants["ln2_weight"])
        ln2_b = graph.add_constant("ln2_bias", constants["ln2_bias"])
        ffn1_w = graph.add_constant("ffn1_weight", constants["ffn1_weight"])
        ffn1_b = graph.add_constant("ffn1_bias", constants["ffn1_bias"])
        ffn2_w = graph.add_constant("ffn2_weight", constants["ffn2_weight"])
        ffn2_b = graph.add_constant("ffn2_bias", constants["ffn2_bias"])

        ln1 = graph.add_node(
            LayerNormOp(xv, (hidden,), ln1_w, ln1_b), [xv, ln1_w, ln1_b]
        )
        qkv = graph.add_node(
            LinearOp(ln1, qkv_w, qkv_b), [ln1, qkv_w, qkv_b]
        )
        q, k, v = graph.add_node(
            TensorIndexOp(TensorOp.Split, [qkv]),
            [qkv],
            {"args": (hidden, 2)},
        )

        q_heads = graph.add_node(
            ShapeOp(TensorOp.View),
            [q],
            {"shape": (batch, sequence, heads, head_dim)},
        )
        k_heads = graph.add_node(
            ShapeOp(TensorOp.View),
            [k],
            {"shape": (batch, sequence, heads, head_dim)},
        )
        v_heads = graph.add_node(
            ShapeOp(TensorOp.View),
            [v],
            {"shape": (batch, sequence, heads, head_dim)},
        )
        q_t = graph.add_node(
            ShapeOp(TensorOp.Transpose, dim0=1, dim1=2), [q_heads]
        )
        k_t = graph.add_node(
            ShapeOp(TensorOp.Transpose, dim0=1, dim1=2), [k_heads]
        )
        v_t = graph.add_node(
            ShapeOp(TensorOp.Transpose, dim0=1, dim1=2), [v_heads]
        )
        k_tt = graph.add_node(
            ShapeOp(TensorOp.Transpose, dim0=2, dim1=3), [k_t]
        )

        scores = graph.add_node(
            TensorContractionOp(TensorOp.Matmul), [q_t, k_tt]
        )
        scaled = graph.add_node(
            PointwiseOp(TensorOp.Mul, other=1.0 / (head_dim**0.5)), [scores]
        )
        probs = graph.add_node(
            SoftmaxOp(scaled, dims=-1), [scaled], {"dim": -1}
        )
        context = graph.add_node(
            TensorContractionOp(TensorOp.Matmul), [probs, v_t]
        )
        context_t = graph.add_node(
            ShapeOp(TensorOp.Transpose, dim0=1, dim1=2), [context]
        )
        context_flat = graph.add_node(
            ShapeOp(TensorOp.View),
            [context_t],
            {"shape": (batch, sequence, hidden)},
        )
        attention = graph.add_node(
            LinearOp(context_flat, out_w, out_b),
            [context_flat, out_w, out_b],
        )
        residual1 = graph.add_node(PointwiseOp(TensorOp.Add), [xv, attention])

        ln2 = graph.add_node(
            LayerNormOp(residual1, (hidden,), ln2_w, ln2_b),
            [residual1, ln2_w, ln2_b],
        )
        ffn1 = graph.add_node(
            LinearOp(ln2, ffn1_w, ffn1_b), [ln2, ffn1_w, ffn1_b]
        )
        activated = graph.add_node(
            PointwiseOp(TensorOp.Gelu), [ffn1], {"approximate": "none"}
        )
        ffn2 = graph.add_node(
            LinearOp(activated, ffn2_w, ffn2_b),
            [activated, ffn2_w, ffn2_b],
        )
        residual2 = graph.add_node(PointwiseOp(TensorOp.Add), [residual1, ffn2])
        graph.set_outputs(residual2)

        decompose_compute_ops(graph)
        program, _ = _run_lowered(graph, [x], constants=constants)

        self.assertGreater(len(graph.nodes), 20)
        self.assertGreater(len(program.body), len(graph.nodes))
        self.assertGreater(
            sum(isinstance(item, Barrier) for item in program.body), 20
        )
        for node in graph.nodes:
            for value in node.outputs:
                self.assertIsNotNone(
                    program.buffer(value.name),
                    f"{node.name} output {value.name} was not materialized",
                )


if __name__ == "__main__":
    unittest.main()
