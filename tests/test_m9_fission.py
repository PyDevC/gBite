"""M9 corpus: fission, liveness, and workspace materialization."""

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
    Const,
    Load,
    Parallel,
    Phase,
    Program,
    Repeat,
    Store,
    Var,
    form_loops,
)
from gBite.ir.tensor import PointwiseOp, TensorOp, TensorReduceOp
from gBite.passes.decompose import decompose_compute_ops
from gBite.passes.fission import (
    FissionError,
    FissionPass,
    fission,
    plan_fission,
)
from gBite.passes.fusion import plan_fusion


def _input(graph: Graph, name: str, tensor: torch.Tensor):
    return graph.add_input(name, tuple(tensor.shape), tensor.dtype, "cpu")


def _fuse_graph(graph: Graph, inputs, *, constants=None, shape_env=None):
    graph.verify()
    expected = TensorInterpreter(graph, constants=constants).run(*inputs)
    naive = form_loops(graph, shape_env)
    fused = plan_fusion(naive, shape_env).program
    return expected, fused


def _assert_fission_matches(
    plan,
    expected,
    inputs,
    *,
    constants=None,
    workspaces=None,
    shape_values=None,
):
    actual = run_loop_ir(
        plan.to_program(),
        inputs,
        constants=constants,
        workspaces=workspaces,
        shape_values=shape_values,
    )
    assert_allclose(actual, expected)


def _parallel_program(phases, buffers):
    program = Program()
    declared = {
        name: program.add_buffer(role, name, shape, dtype)
        for name, (role, shape, dtype) in buffers.items()
    }
    program.body = phases
    return program, declared


def _phase(name: str, target, value, shape=(2, 3)) -> Phase:
    i, j = Var("i"), Var("j")
    return Phase(
        name,
        [
            Parallel(
                [("i", shape[0]), ("j", shape[1])],
                [Store(target, (i, j), value)],
            )
        ],
    )


def _assign_phase(name, body, shape=(2, 3)) -> Phase:
    i, j = Var("i"), Var("j")
    return Phase(
        name,
        [Parallel([("i", shape[0]), ("j", shape[1])], body)],
    )


def _has_barrier(items) -> bool:
    from gBite.ir.loop import Repeat, While

    for item in items:
        if isinstance(item, Barrier):
            return True
        if isinstance(item, (Repeat, While)) and _has_barrier(item.body):
            return True
    return False


class TestBarrierSplitting(unittest.TestCase):
    def test_barrier_becomes_two_kernels_with_bindings(self):
        x = torch.randn(2, 3)
        program, buffers = _parallel_program(
            [],
            {
                "x": ("input", (2, 3), torch.float32),
                "w": ("workspace", (2, 3), torch.float32),
                "y": ("output", (2, 3), torch.float32),
            },
        )
        xb, wb, yb = buffers["x"], buffers["w"], buffers["y"]
        i, j = Var("i"), Var("j")
        program.body = [
            _phase(
                "produce",
                wb,
                BinaryOp("add", Load(xb, (i, j)), Const(1.0)),
            ),
            Barrier(),
            _phase(
                "consume",
                yb,
                BinaryOp("mul", Load(wb, (i, j)), Const(2.0)),
            ),
        ]

        plan = plan_fission(program)

        self.assertEqual(plan.kernel_count, 2)
        first, second = plan.kernels
        self.assertFalse(first.attrs["barrier_before"])
        self.assertTrue(second.attrs["barrier_before"])
        self.assertEqual([buffer.name for buffer in first.inputs], ["x"])
        self.assertEqual([buffer.name for buffer in first.outputs], [])
        self.assertEqual([buffer.name for buffer in first.workspaces], ["w"])
        self.assertEqual([buffer.name for buffer in second.inputs], ["w"])
        self.assertEqual([buffer.name for buffer in second.outputs], ["y"])
        self.assertEqual(first.attrs["live_out"], ("w",))
        self.assertEqual(second.attrs["live_in"], ("w",))
        self.assertIn("produce", first.attrs["source_phases"])
        self.assertIn("consume", second.attrs["source_phases"])
        self.assertTrue(all(not _has_barrier(kernel.body) for kernel in plan.kernels))

        self.assertEqual(len(plan.workspaces), 1)
        slot = plan.workspaces[0]
        self.assertEqual(slot.buffers, ("w",))
        self.assertEqual((slot.first_kernel, slot.last_kernel), (0, 1))
        self.assertEqual(first.workspaces[0].lifetime, (0, 1))

        materialization = plan.materializations[0]
        self.assertEqual(materialization.buffer, "w")
        self.assertEqual(materialization.action, "materialize")

        _assert_fission_matches(plan, run_loop_ir(program, [x]), [x])

    def test_read_of_unmaterialized_workspace_is_rejected(self):
        program, buffers = _parallel_program(
            [],
            {
                "x": ("input", (2, 3), torch.float32),
                "orphan": ("workspace", (2, 3), torch.float32),
                "y": ("output", (2, 3), torch.float32),
            },
        )
        yb = buffers["y"]
        i, j = Var("i"), Var("j")
        program.body = [
            _phase(
                "bad",
                yb,
                BinaryOp("add", Load(buffers["orphan"], (i, j)), Const(1.0)),
            )
        ]

        with self.assertRaises(FissionError):
            plan_fission(program)


class TestGraphCorpus(unittest.TestCase):
    def test_pointwise_chain_fuses_into_one_kernel(self):
        x = torch.randn(2, 3)
        bias = torch.randn(3)

        graph = Graph()
        xv = _input(graph, "x", x)
        bv = _input(graph, "bias", bias)
        add = graph.add_node(PointwiseOp(TensorOp.Add), [xv, bv])
        out = graph.add_node(PointwiseOp(TensorOp.Tanh), [add])
        graph.set_outputs(out)

        expected, fused = _fuse_graph(graph, [x, bias])
        plan = plan_fission(fused)

        self.assertEqual(plan.kernel_count, 1)
        self.assertEqual(plan.workspaces, ())
        self.assertEqual(
            plan.kernels[0].attrs["live_out"],
            tuple(buffer.name for buffer in plan.kernels[0].outputs),
        )
        _assert_fission_matches(plan, expected, [x, bias])

    def test_linear_bias_gelu_is_one_kernel(self):
        torch.manual_seed(3)
        x = torch.randn(2, 4)
        weight = torch.randn(5, 4)
        bias = torch.randn(5)

        graph = Graph()
        xv = _input(graph, "x", x)
        wv = graph.add_constant("weight", weight)
        bv = graph.add_constant("bias", bias)
        linear = graph.add_node(LinearOp(xv, wv, bv), [xv, wv, bv])
        out = graph.add_node(PointwiseOp(TensorOp.Gelu), [linear])
        graph.set_outputs(out)
        decompose_compute_ops(graph)

        expected, fused = _fuse_graph(
            graph, [x], constants={"weight": weight, "bias": bias}
        )
        plan = plan_fission(fused)

        self.assertEqual(plan.kernel_count, 1)
        self.assertEqual(plan.workspaces, ())
        _assert_fission_matches(
            plan,
            expected,
            [x],
            constants={"weight": weight, "bias": bias},
        )

    def test_reduction_keeps_partial_workspace_behind_barrier(self):
        torch.manual_seed(4)
        x = torch.randn(2, 5)

        graph = Graph()
        xv = _input(graph, "x", x)
        total = graph.add_node(TensorReduceOp(TensorOp.Sum, dim=1), [xv])
        out = graph.add_node(PointwiseOp(TensorOp.Mul, other=2.0), [total])
        graph.set_outputs(out)
        graph.prune_dead_outputs()

        expected, fused = _fuse_graph(graph, [x])
        plan = plan_fission(fused)

        self.assertEqual(plan.kernel_count, 2)
        self.assertEqual(len(plan.workspaces), 1)
        self.assertEqual(len(plan.materializations), 1)
        self.assertIn(":partial", plan.kernels[0].attrs["source_phases"][0])
        self.assertIn(
            plan.workspaces[0].buffers[0],
            [buffer.name for buffer in plan.kernels[1].inputs],
        )
        _assert_fission_matches(plan, expected, [x])

    def test_multi_consumer_producer_is_materialized(self):
        x = torch.randn(2, 3)

        graph = Graph()
        xv = _input(graph, "x", x)
        shared = graph.add_node(PointwiseOp(TensorOp.Relu), [xv])
        left = graph.add_node(PointwiseOp(TensorOp.Add, other=1.0), [shared])
        right = graph.add_node(PointwiseOp(TensorOp.Mul, other=2.0), [shared])
        graph.set_outputs([left, right])

        expected, fused = _fuse_graph(graph, [x])
        plan = plan_fission(fused)

        self.assertEqual(plan.kernel_count, 2)
        self.assertEqual(len(plan.kernels[1].body), 2)
        self.assertEqual(
            [buffer.name for buffer in plan.kernels[1].outputs],
            [left.name, right.name],
        )
        self.assertEqual(
            plan.kernels[0].attrs["live_out"],
            (plan.materializations[0].buffer,),
        )
        self.assertIn(
            "multiple consumers",
            plan.materializations[0].reason,
        )
        _assert_fission_matches(plan, expected, [x])

    def test_sibling_phases_with_different_domains_are_split(self):
        program = Program()
        x = program.add_buffer("input", "x", (2, 3), torch.float32)
        first = program.add_buffer("output", "first", (2, 3), torch.float32)
        second = program.add_buffer("output", "second", (2, 4), torch.float32)
        i, j = Var("i"), Var("j")
        a, b = Var("a"), Var("b")
        program.body = [
            Phase(
                "first",
                [
                    Parallel(
                        [("i", 2), ("j", 3)],
                        [
                            Store(
                                first,
                                (i, j),
                                Load(x, (i, j)),
                            )
                        ],
                    )
                ],
            ),
            Phase(
                "second",
                [
                    Parallel(
                        [("a", 2), ("b", 4)],
                        [Store(second, (a, b), Const(1.0))],
                    )
                ],
            ),
        ]

        plan = plan_fission(program)

        self.assertEqual(plan.kernel_count, 2)
        self.assertEqual(len(plan.kernels[0].body), 1)
        self.assertEqual(len(plan.kernels[1].body), 1)
        self.assertEqual(
            [decision.kind for decision in plan.decisions].count("domain"), 1
        )
        value = torch.randn(2, 3)
        _assert_fission_matches(
            plan,
            run_loop_ir(program, [value]),
            [value],
        )


class TestWorkspacePlan(unittest.TestCase):
    def _two_chain_program(self, overlap: bool):
        program = Program()
        x = program.add_buffer("input", "x", (2, 3), torch.float32)
        w1 = program.add_buffer("workspace", "w1", (2, 3), torch.float32)
        y1 = program.add_buffer("output", "y1", (2, 3), torch.float32)
        w2 = program.add_buffer("workspace", "w2", (2, 3), torch.float32)
        y2 = program.add_buffer("output", "y2", (2, 3), torch.float32)
        i, j = Var("i"), Var("j")

        final_value = (
            BinaryOp("add", Load(w1, (i, j)), Load(w2, (i, j)))
            if overlap
            else BinaryOp("mul", Load(w2, (i, j)), Const(4.0))
        )
        program.body = [
            _phase(
                "first_produce",
                w1,
                BinaryOp("add", Load(x, (i, j)), Const(1.0)),
            ),
            Barrier(),
            _phase(
                "first_consume",
                y1,
                BinaryOp("mul", Load(w1, (i, j)), Const(2.0)),
            ),
            Barrier(),
            _phase(
                "second_produce",
                w2,
                BinaryOp("add", Load(x, (i, j)), Const(3.0)),
            ),
            Barrier(),
            _phase("second_consume", y2, final_value),
        ]
        return program, torch.randn(2, 3)

    def test_non_overlapping_workspaces_share_one_slot(self):
        program, x = self._two_chain_program(overlap=False)
        plan = plan_fission(program)

        self.assertEqual(plan.kernel_count, 4)
        self.assertEqual(len(plan.workspaces), 1)
        slot = plan.workspaces[0]
        self.assertEqual(slot.buffers, ("w1", "w2"))
        self.assertEqual((slot.first_kernel, slot.last_kernel), (0, 3))
        self.assertEqual(plan.kernels[0].workspaces[0].lifetime, (0, 1))
        self.assertEqual(plan.kernels[2].workspaces[0].lifetime, (2, 3))

        _assert_fission_matches(plan, run_loop_ir(program, [x]), [x])

    def test_overlapping_workspaces_get_distinct_slots(self):
        program, x = self._two_chain_program(overlap=True)
        plan = plan_fission(program)

        self.assertEqual(len(plan.workspaces), 2)
        for slot in plan.workspaces:
            self.assertTrue(slot.buffers)
            self.assertGreaterEqual(slot.first_kernel, 0)
        _assert_fission_matches(plan, run_loop_ir(program, [x]), [x])

    def test_multi_output_kernel_stays_together(self):
        program = Program()
        x1 = program.add_buffer("input", "x1", (2, 3), torch.float32)
        x2 = program.add_buffer("input", "x2", (2, 3), torch.float32)
        y1 = program.add_buffer("output", "y1", (2, 3), torch.float32)
        y2 = program.add_buffer("output", "y2", (2, 3), torch.float32)
        i, j = Var("i"), Var("j")
        program.body = [
            _phase("left", y1, BinaryOp("add", Load(x1, (i, j)), Const(1.0))),
            _phase("right", y2, BinaryOp("mul", Load(x2, (i, j)), Const(2.0))),
        ]
        t1 = torch.randn(2, 3)
        t2 = torch.randn(2, 3)

        plan = plan_fission(program)
        self.assertEqual(plan.kernel_count, 1)
        self.assertEqual(
            [buffer.name for buffer in plan.kernels[0].outputs], ["y1", "y2"]
        )
        self.assertEqual(plan.kernels[0].attrs["live_out"], ("y1", "y2"))
        _assert_fission_matches(plan, run_loop_ir(program, [t1, t2]), [t1, t2])

    def test_resource_budget_splits_independent_phases(self):
        program = Program()
        x1 = program.add_buffer("input", "x1", (2, 3), torch.float32)
        x2 = program.add_buffer("input", "x2", (2, 3), torch.float32)
        y1 = program.add_buffer("output", "y1", (2, 3), torch.float32)
        y2 = program.add_buffer("output", "y2", (2, 3), torch.float32)
        i, j = Var("i"), Var("j")
        program.body = [
            _phase("left", y1, BinaryOp("add", Load(x1, (i, j)), Const(1.0))),
            _phase("right", y2, BinaryOp("mul", Load(x2, (i, j)), Const(2.0))),
        ]
        t1 = torch.randn(2, 3)
        t2 = torch.randn(2, 3)

        plan = plan_fission(program, max_kernel_buffers=2)
        self.assertEqual(plan.kernel_count, 2)
        self.assertTrue(
            any(
                decision.kind == "resource" and decision.action == "split"
                for decision in plan.decisions
            )
        )
        _assert_fission_matches(plan, run_loop_ir(program, [t1, t2]), [t1, t2])


class TestRepeatFission(unittest.TestCase):
    def _repeat_program(self, count):
        program = Program()
        counter = program.add_buffer("workspace", "counter", (2, 3), torch.float32)
        acc = program.add_buffer("workspace", "acc", (2, 3), torch.float32)
        y = program.add_buffer("output", "y", (2, 3), torch.float32)
        i, j = Var("i"), Var("j")

        increment = _assign_phase(
            "increment",
            [
                Assign(
                    "next_counter",
                    BinaryOp("add", Load(counter, (i, j)), Const(1.0)),
                ),
                Store(counter, (i, j), Var("next_counter")),
            ],
        )
        accumulate = _assign_phase(
            "accumulate",
            [
                Assign(
                    "next_acc",
                    BinaryOp("add", Load(acc, (i, j)), Load(counter, (i, j))),
                ),
                Store(acc, (i, j), Var("next_acc")),
                Store(y, (i, j), Var("next_acc")),
            ],
        )
        program.body = [
            Repeat(count, [increment, Barrier(), accumulate, Barrier()])
        ]
        return program

    @staticmethod
    def _workspaces():
        return {
            "counter": torch.zeros(2, 3),
            "acc": torch.zeros(2, 3),
        }

    def test_concrete_repeat_becomes_ordered_launch_sequence(self):
        program = self._repeat_program(2)
        expected = run_loop_ir(program, [], workspaces=self._workspaces())
        plan = plan_fission(program)

        self.assertEqual(plan.kernel_count, 4)
        self.assertEqual(
            [kernel.attrs["source_phases"][0] for kernel in plan.kernels],
            ["increment", "accumulate", "increment", "accumulate"],
        )
        self.assertEqual(
            [kernel.attrs["repeat_iteration"] for kernel in plan.kernels],
            [0, 0, 1, 1],
        )
        self.assertTrue(
            all(not _has_barrier(kernel.body) for kernel in plan.kernels)
        )
        self.assertTrue(
            any(
                decision.kind == "repeat" and decision.action == "unroll"
                for decision in plan.decisions
            )
        )
        _assert_fission_matches(
            plan, expected, [], workspaces=self._workspaces()
        )
        # The distinguishing value: iteration-major order gives 3, while
        # launching all increments before all accumulates would give 4.
        self.assertTrue(torch.allclose(expected, torch.full((2, 3), 3.0)))

    def test_symbolic_repeat_stays_a_host_loop(self):
        count = Var("T")
        program = self._repeat_program(count)
        program.shape_params.append("T")
        expected = run_loop_ir(
            program,
            [],
            workspaces=self._workspaces(),
            shape_values={"T": 2},
        )
        plan = plan_fission(program)

        self.assertEqual(plan.kernel_count, 2)
        self.assertTrue(
            all(
                not kernel.attrs["repeat_unrolled"]
                for kernel in plan.kernels
            )
        )
        rebuilt = plan.to_program()
        self.assertTrue(any(isinstance(item, Repeat) for item in rebuilt.body))
        _assert_fission_matches(
            plan,
            expected,
            [],
            workspaces=self._workspaces(),
            shape_values={"T": 2},
        )


class TestFissionReport(unittest.TestCase):
    def _simple_program(self):
        program, buffers = _parallel_program(
            [],
            {
                "x": ("input", (2, 3), torch.float32),
                "w": ("workspace", (2, 3), torch.float32),
                "y": ("output", (2, 3), torch.float32),
            },
        )
        i, j = Var("i"), Var("j")
        program.body = [
            _phase(
                "produce",
                buffers["w"],
                BinaryOp("add", Load(buffers["x"], (i, j)), Const(1.0)),
            ),
            Barrier(),
            _phase(
                "consume",
                buffers["y"],
                BinaryOp("mul", Load(buffers["w"], (i, j)), Const(2.0)),
            ),
        ]
        return program

    def test_structural_keys_are_deterministic_and_distinct(self):
        program = self._simple_program()
        first = plan_fission(program)
        second = plan_fission(program)

        keys = [kernel.attrs["structural_key"] for kernel in first.kernels]
        self.assertEqual(
            keys, [kernel.attrs["structural_key"] for kernel in second.kernels]
        )
        self.assertEqual(len(keys), len(set(keys)))
        for key in keys:
            self.assertEqual(len(key), 16)

    def test_report_and_api_are_stable(self):
        program = self._simple_program()
        plan = plan_fission(program)
        summary = plan.summary()
        self.assertIn("fission:", summary)
        self.assertIn("slot 0:", summary)
        self.assertIn("materialize", summary)
        self.assertEqual(summary, plan_fission(program).summary())
        self.assertEqual(
            [kernel.name for kernel in fission(program)],
            [kernel.name for kernel in FissionPass(program).run()],
        )

    def test_no_block_schedule_leaks_into_kernels(self):
        program = self._simple_program()
        plan = plan_fission(program)
        forbidden = (
            "tile",
            "tile_size",
            "tile_sizes",
            "num_warps",
            "warps",
            "num_stages",
            "shared_memory",
            "smem",
            "split_k",
            "autotune",
        )
        for kernel in plan.kernels:
            for key in kernel.attrs:
                self.assertFalse(
                    any(word in key for word in forbidden),
                    f"schedule attribute {key!r} leaked into fission",
                )


if __name__ == "__main__":
    unittest.main()
