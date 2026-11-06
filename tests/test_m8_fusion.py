"""M8 corpus: fusion and loop-level optimization."""

from __future__ import annotations

import unittest

import torch

from gBite.graph import Graph
from gBite.ir.compute import LinearOp
from gBite.ir.interpret import TensorInterpreter, assert_allclose, run_loop_ir
from gBite.ir.loop import (
    Assign,
    Barrier,
    BinaryOp,
    Load,
    Parallel,
    Phase,
    Program,
    Store,
    Var,
    form_loops,
)
from gBite.ir.tensor import (
    PointwiseOp,
    ShapeOp,
    TensorContractionOp,
    TensorIndexOp,
    TensorOp,
    TensorReduceOp,
)
from gBite.passes.decompose import decompose_compute_ops
from gBite.passes.fusion import (
    FusionPass,
    fuse,
    interchange_parallel_axes,
    plan_fusion,
)
from gBite.shape import ShapeEnv


def _input(graph: Graph, name: str, tensor: torch.Tensor):
    return graph.add_input(name, tuple(tensor.shape), tensor.dtype, "cpu")


def _run_fused(
    graph: Graph,
    inputs: list[torch.Tensor],
    *,
    constants: dict[str, torch.Tensor] | None = None,
    shape_env=None,
    shape_values=None,
):
    """Form loops, fuse them, and check the fused program against Tensor IR."""
    graph.verify()
    expected = TensorInterpreter(graph, constants=constants).run(*inputs)
    program = form_loops(graph, shape_env)
    plan = plan_fusion(program, shape_env)
    actual = run_loop_ir(
        plan.program,
        inputs,
        constants=constants,
        shape_values=shape_values,
    )
    assert_allclose(actual, expected)
    return program, plan, expected


def _phase_names(program) -> list[str]:
    return [item.name for item in program.body if isinstance(item, Phase)]


class TestPointwiseFusion(unittest.TestCase):
    def test_pointwise_chain_fuses_to_one_phase(self):
        torch.manual_seed(0)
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
        graph.set_outputs(gelu)

        program, plan, _ = _run_fused(graph, [x, bias])

        self.assertEqual(len(_phase_names(program)), 3)
        self.assertEqual(plan.phases_before, 3)
        self.assertEqual(plan.phases_after, 1)
        self.assertEqual(plan.barriers_after, 0)
        self.assertEqual(plan.group_count, 1)
        self.assertEqual(len(plan.fusions), 2)
        self.assertEqual(plan.groups[0].kind, "single")
        self.assertEqual(len(_phase_names(plan.program)), 1)

    def test_fusion_is_deterministic_and_idempotent(self):
        x = torch.randn(2, 3)

        graph = Graph()
        xv = _input(graph, "x", x)
        one = graph.add_node(PointwiseOp(TensorOp.Add, other=1.0), [xv])
        two = graph.add_node(PointwiseOp(TensorOp.Mul, other=2.0), [one])
        out = graph.add_node(PointwiseOp(TensorOp.Relu), [two])
        graph.set_outputs(out)

        program = form_loops(graph)
        first = FusionPass(program).plan()
        second = FusionPass(first.program).plan()

        self.assertEqual(first.program.print(), second.program.print())
        self.assertEqual(second.fusions, ())
        self.assertEqual(second.phases_after, 1)

    def test_broadcast_chain_fuses(self):
        x = torch.randn(2, 3, 4)
        bias = torch.randn(4)

        graph = Graph()
        xv = _input(graph, "x", x)
        bv = _input(graph, "bias", bias)
        add = graph.add_node(PointwiseOp(TensorOp.Add), [xv, bv])
        out = graph.add_node(PointwiseOp(TensorOp.Tanh), [add])
        graph.set_outputs(out)

        _, plan, _ = _run_fused(graph, [x, bias])
        self.assertEqual(plan.phases_after, 1)
        self.assertEqual(plan.barriers_after, 0)

    def test_symbolic_dims_fuse(self):
        env = ShapeEnv()
        S = env.symbol("S")
        x = torch.randn(3, 4)

        graph = Graph()
        xv = graph.add_input("x", (S, 4), torch.float32, "cpu")
        add = graph.add_node(PointwiseOp(TensorOp.Add, other=1.0), [xv])
        out = graph.add_node(PointwiseOp(TensorOp.Mul, other=2.0), [add])
        graph.set_outputs(out)

        _, plan, _ = _run_fused(
            graph, [x], shape_env=env, shape_values={"S": 3}
        )

        self.assertEqual(plan.phases_after, 1)
        self.assertIn("S", plan.program.shape_params)
        self.assertIn("shape_params=['S']", plan.program.print())


class TestContractionFusion(unittest.TestCase):
    def test_linear_bias_gelu_is_one_group(self):
        torch.manual_seed(1)
        x = torch.randn(2, 4)
        weight = torch.randn(5, 4)
        bias = torch.randn(5)

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        bv = graph.add_constant("bias", bias)
        linear = graph.add_node(LinearOp(xv, wv, bv), [xv, wv, bv])
        gelu = graph.add_node(PointwiseOp(TensorOp.Gelu), [linear])
        graph.set_outputs(gelu)

        decompose_compute_ops(graph)
        _, plan, _ = _run_fused(
            graph, [x], constants={"weight": weight, "bias": bias}
        )

        self.assertEqual(plan.group_count, 1)
        self.assertEqual(plan.phases_after, 1)
        self.assertEqual(plan.barriers_after, 0)
        self.assertTrue(any("+" in name for name in plan.groups[0].phases))

        # No scheduling or autotune decision may leak out of fusion.
        forbidden = ("tile", "warp", "autotune", "num_warps", "block_size")
        for phase in plan.program.body:
            if isinstance(phase, Phase):
                for key in phase.attrs:
                    self.assertFalse(any(word in key for word in forbidden))

    def test_matmul_without_epilogue_still_lowers(self):
        left = torch.randn(2, 3)
        right = torch.randn(3, 4)

        graph = Graph()
        lv = _input(graph, "left", left)
        rv = _input(graph, "right", right)
        out = graph.add_node(TensorContractionOp(TensorOp.Matmul), [lv, rv])
        graph.set_outputs(out)

        _, plan, _ = _run_fused(graph, [left, right])
        self.assertEqual(plan.phases_after, 1)


class TestReductionAndGatherFusion(unittest.TestCase):
    def test_reduction_final_fuses_with_consumer_but_keeps_partial_barrier(self):
        x = torch.randn(2, 5)

        graph = Graph()
        xv = _input(graph, "x", x)
        total = graph.add_node(TensorReduceOp(TensorOp.Sum, dim=1), [xv])
        out = graph.add_node(PointwiseOp(TensorOp.Mul, other=2.0), [total])
        graph.set_outputs(out)
        graph.prune_dead_outputs()

        _, plan, _ = _run_fused(graph, [x])

        self.assertEqual(plan.phases_after, 2)
        self.assertEqual(plan.barriers_after, 1)
        self.assertEqual(plan.group_count, 2)
        self.assertIn(
            "reduction_scope",
            {rejection.gate for rejection in plan.rejections},
        )
        self.assertTrue(
            any(
                "partial" in group.phases[0]
                for group in plan.groups
            )
        )
        self.assertTrue(
            any(
                "final" in name and "+" in name
                for group in plan.groups
                for name in group.phases
            )
        )

    def test_dynamic_gather_is_rejected(self):
        x = torch.randn(2, 4, 3)
        index = torch.tensor(
            [
                [[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 1, 2]],
                [[1, 2, 0], [0, 1, 2], [2, 0, 1], [1, 2, 0]],
            ],
            dtype=torch.int64,
        )

        graph = Graph()
        xv = _input(graph, "x", x)
        iv = _input(graph, "index", index)
        gathered = graph.add_node(
            TensorIndexOp(TensorOp.Gather), [xv, iv], {"dim": 1}
        )
        out = graph.add_node(PointwiseOp(TensorOp.Relu), [gathered])
        graph.set_outputs(out)

        program, plan, _ = _run_fused(graph, [x, index])

        self.assertEqual(len(_phase_names(program)), 2)
        self.assertEqual(plan.phases_after, 2)
        self.assertEqual(plan.barriers_after, 1)
        self.assertIn(
            "dynamic_gather",
            {rejection.gate for rejection in plan.rejections},
        )

    def test_multi_consumer_keeps_producer_but_groups_siblings(self):
        x = torch.randn(2, 3)

        graph = Graph()
        xv = _input(graph, "x", x)
        shared = graph.add_node(PointwiseOp(TensorOp.Relu), [xv])
        left = graph.add_node(PointwiseOp(TensorOp.Add, other=1.0), [shared])
        right = graph.add_node(PointwiseOp(TensorOp.Mul, other=2.0), [shared])
        graph.set_outputs([left, right])

        _, plan, _ = _run_fused(graph, [x])

        self.assertEqual(plan.group_count, 2)
        self.assertEqual(len(plan.groups[0].phases), 1)
        self.assertEqual(len(plan.groups[1].phases), 2)
        self.assertEqual(plan.groups[1].kind, "multi_output_siblings")
        self.assertIn(
            "multiple_consumers",
            {rejection.gate for rejection in plan.rejections},
        )
        self.assertEqual(plan.barriers_after, 1)


class TestLayoutFusion(unittest.TestCase):
    def test_layout_chain_fuses_without_materialization(self):
        x = torch.randn(2, 3)

        graph = Graph()
        xv = _input(graph, "x", x)
        transposed = graph.add_node(
            ShapeOp(TensorOp.Permute, dims=(1, 0)), [xv]
        )
        out = graph.add_node(PointwiseOp(TensorOp.Relu), [transposed])
        graph.set_outputs(out)

        program, plan, _ = _run_fused(graph, [x])

        self.assertEqual(len(_phase_names(program)), 2)
        self.assertEqual(plan.phases_after, 1)
        self.assertEqual(plan.barriers_after, 0)
        self.assertEqual(plan.group_count, 1)


class TestFusionAPI(unittest.TestCase):
    def test_dead_phase_is_eliminated(self):
        # Graphs reject dead values, so exercise the rewrite on a manual
        # super-program: one phase writes a workspace nobody reads.
        program = Program()
        x = program.add_buffer("input", "x", (2, 3), torch.float32)
        dead = program.add_buffer("workspace", "dead", (2, 3), torch.float32)
        y = program.add_buffer("output", "y", (2, 3), torch.float32)
        i, j = Var("i"), Var("j")
        program.body = [
            Phase(
                "dead_phase",
                [
                    Parallel(
                        [("i", 2), ("j", 3)],
                        [Store(dead, (i, j), Load(x, (i, j)))],
                    )
                ],
            ),
            Phase(
                "live_phase",
                [
                    Parallel(
                        [("i", 2), ("j", 3)],
                        [Store(y, (i, j), Load(x, (i, j)))],
                    )
                ],
            ),
        ]

        plan = plan_fusion(program)
        self.assertEqual(plan.phases_before, 2)
        self.assertEqual(plan.phases_after, 1)
        self.assertEqual(_phase_names(plan.program), ["live_phase"])
        self.assertEqual([buffer.name for buffer in plan.program.workspaces], [])

    def test_cse_merges_duplicate_local_assignments(self):
        program = Program()
        x = program.add_buffer("input", "x", (2, 3), torch.float32)
        y = program.add_buffer("output", "y", (2, 3), torch.float32)
        i, j = Var("i"), Var("j")
        body = [
            Assign("a", Load(x, (i, j))),
            Assign("b", Load(x, (i, j))),
            Store(y, (i, j), BinaryOp("add", Var("a"), Var("b"))),
        ]
        program.body = [
            Phase("manual", [Parallel([("i", 2), ("j", 3)], body)])
        ]

        plan = plan_fusion(program)
        parallel = plan.program.body[0].body[0]
        assigns = [item for item in parallel.body if isinstance(item, Assign)]
        store = [item for item in parallel.body if isinstance(item, Store)][0]

        self.assertEqual(len(assigns), 1)
        self.assertEqual(store.value, BinaryOp("add", Var("a"), Var("a")))

    def test_parallel_axis_interchange_preserves_results(self):
        x = torch.randn(2, 3)
        program = Program()
        x_buffer = program.add_buffer("input", "x", (2, 3), torch.float32)
        y_buffer = program.add_buffer("output", "y", (2, 3), torch.float32)
        i, j = Var("i"), Var("j")
        program.body = [
            Phase(
                "copy",
                [
                    Parallel(
                        [("i", 2), ("j", 3)],
                        [Store(y_buffer, (i, j), Load(x_buffer, (i, j)))],
                    )
                ],
            )
        ]

        swapped = interchange_parallel_axes(program.body[0], 0, 1)
        self.assertEqual(
            [loop_var.name for loop_var in swapped.body[0].domain], ["j", "i"]
        )

        program.body = [swapped]
        program.verify()
        assert_allclose(run_loop_ir(program, [x]), x)

    def test_fuse_returns_verified_program_and_report_is_stable(self):
        x = torch.randn(2, 3)

        graph = Graph()
        xv = _input(graph, "x", x)
        add = graph.add_node(PointwiseOp(TensorOp.Add, other=1.0), [xv])
        out = graph.add_node(PointwiseOp(TensorOp.Sqrt), [add])
        graph.set_outputs(out)

        program = form_loops(graph)
        fused = fuse(program)
        fused.verify()

        report_a = plan_fusion(program).summary()
        report_b = plan_fusion(program).summary()
        self.assertEqual(report_a, report_b)
        self.assertIn("fusion:", report_a)
        self.assertIn("group 0:", report_a)

    def test_groups_partition_all_fused_phases(self):
        x = torch.randn(2, 3)

        graph = Graph()
        xv = _input(graph, "x", x)
        first = graph.add_node(PointwiseOp(TensorOp.Add, other=1.0), [xv])
        second = graph.add_node(PointwiseOp(TensorOp.Mul, other=3.0), [first])
        graph.set_outputs(second)

        _, plan, _ = _run_fused(graph, [x])
        grouped = sum(len(group.phases) for group in plan.groups)
        self.assertEqual(grouped, plan.phases_after)
        self.assertGreaterEqual(plan.group_count, 1)


if __name__ == "__main__":
    unittest.main()
