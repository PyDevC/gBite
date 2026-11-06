"""M6 corpus: Loop IR core, verifier, printer, and phase interpreter."""

from __future__ import annotations

import unittest

import torch

from gBite.ir.interpret import LoopInterpreter, run_loop_ir
from gBite.ir.loop import (
    Alloc,
    Assign,
    Barrier,
    BinaryOp,
    Buffer,
    Const,
    If,
    Index,
    Load,
    LoopVar,
    Parallel,
    Phase,
    Program,
    Reduce,
    Repeat,
    Serial,
    Store,
    Var,
    While,
)
from gBite.ir.loop.verify import LoopVerifyError, verify_program


def _pointwise_program():
    program = Program()
    x = program.add_buffer("input", "x", (4,), torch.float32)
    y = program.add_buffer("output", "y", (4,), torch.float32)
    program.body.append(
        Phase(
            "scale",
            [
                Parallel(
                    (("i", 4),),
                    [
                        Store(
                            y,
                            (Var("i"),),
                            BinaryOp(
                                "mul", Load(x, (Var("i"),)), Const(2.0)
                            ),
                        )
                    ],
                )
            ],
        )
    )
    return program, x, y


def _two_phase_reduction_program():
    program = Program()
    x = program.add_buffer("input", "x", (4, 3), torch.float32)
    partial = program.add_buffer("workspace", "partial", (4,), torch.float32)
    y = program.add_buffer("output", "y", (4,), torch.float32)

    program.body.append(
        Phase(
            "partial",
            [
                Parallel(
                    (("i", 4),),
                    [
                        Assign(
                            "acc",
                            Reduce(
                                "j",
                                op="sum",
                                scope="block",
                                value=Load(x, (Var("i"), Var("j"))),
                                extent=3,
                            ),
                        ),
                        Store(partial, (Var("i"),), Var("acc")),
                    ],
                )
            ],
        )
    )
    program.body.append(Barrier())
    program.body.append(
        Phase(
            "finalize",
            [
                Parallel(
                    (("i", 4),),
                    [Store(y, (Var("i"),), Load(partial, (Var("i"),)))],
                )
            ],
        )
    )
    return program, x, y


class TestPointwiseProgram(unittest.TestCase):
    def test_pointwise_phase_matches_torch(self):
        program, _, _ = _pointwise_program()
        program.verify()
        x = torch.arange(4, dtype=torch.float32)
        actual = run_loop_ir(program, [x])
        self.assertTrue(torch.allclose(actual, x * 2))

    def test_interpreter_exposes_buffers_and_phase_trace(self):
        program, _, _ = _pointwise_program()
        interpreter = LoopInterpreter(program)
        interpreter.run(torch.ones(4))
        self.assertEqual(interpreter.phase_trace, ["scale"])
        self.assertTrue(torch.allclose(interpreter.buffers["y"], torch.full((4,), 2.0)))


class TestReductionProgram(unittest.TestCase):
    def test_two_phase_reduction_matches_torch(self):
        program, _, _ = _two_phase_reduction_program()
        program.verify()
        x = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        actual = run_loop_ir(program, [x])
        self.assertTrue(torch.allclose(actual, x.sum(dim=1)))
        self.assertEqual(program.buffers["workspaces"][0].name, "partial")

    def test_reduce_scope_is_semantic(self):
        for scope in ("block", "phase", "grid"):
            self.assertEqual(Reduce("i", scope=scope).scope, scope)
        with self.assertRaises(ValueError):
            Reduce("i", scope="warp")

    def test_reduce_axis_without_scope_or_extent_is_rejected(self):
        program = Program()
        x = program.add_buffer("input", "x", (4,), torch.float32)
        y = program.add_buffer("output", "y", (1,), torch.float32)
        program.body.append(
            Phase(
                "bad",
                [
                    Assign("r", Reduce("j", value=Load(x, (Var("j"),)))),
                    Store(y, (0,), Var("r")),
                ],
            )
        )
        with self.assertRaises(LoopVerifyError):
            verify_program(program)


class TestLoopsAndControlFlow(unittest.TestCase):
    def test_serial_accumulation(self):
        program = Program()
        x = program.add_buffer("input", "x", (4,), torch.float32)
        y = program.add_buffer("output", "y", (1,), torch.float32)
        program.body.append(
            Phase(
                "sum",
                [
                    Assign("acc", Const(0.0)),
                    Serial(
                        (("i", 4),),
                        [
                            Assign(
                                "acc",
                                BinaryOp(
                                    "add", Var("acc"), Load(x, (Var("i"),))
                                ),
                            )
                        ],
                    ),
                    Store(y, (0,), Var("acc")),
                ],
            )
        )
        x_value = torch.tensor([1.0, 2.0, 3.0, 4.0])
        actual = run_loop_ir(program, [x_value])
        self.assertTrue(torch.allclose(actual, torch.tensor([10.0])))

    def test_if_selects_a_branch(self):
        program = Program()
        x = program.add_buffer("input", "x", (2,), torch.float32)
        y = program.add_buffer("output", "y", (2,), torch.float32)
        program.body.append(
            Phase(
                "branch",
                [
                    Parallel(
                        (("i", 2),),
                        [
                            If(
                                BinaryOp(
                                    "gt", Load(x, (Var("i"),)), Const(0.0)
                                ),
                                then_body=[
                                    Store(y, (Var("i"),), Const(1.0))
                                ],
                                else_body=[
                                    Store(y, (Var("i"),), Const(-1.0))
                                ],
                            )
                        ],
                    )
                ],
            )
        )
        actual = run_loop_ir(program, [torch.tensor([-2.0, 2.0])])
        self.assertTrue(torch.allclose(actual, torch.tensor([-1.0, 1.0])))

    def test_repeat_with_barrier_runs_as_a_host_loop(self):
        program = Program()
        x = program.add_buffer("input", "x", (2,), torch.float32)
        y = program.add_buffer("output", "y", (2,), torch.float32)
        program.body.append(
            Phase(
                "copy",
                [
                    Parallel(
                        (("i", 2),),
                        [Store(y, (Var("i"),), Load(x, (Var("i"),)))],
                    )
                ],
            )
        )
        program.body.append(Barrier())
        program.body.append(
            Repeat(
                2,
                [
                    Phase(
                        "increment",
                        [
                            Parallel(
                                (("i", 2),),
                                [
                                    Store(
                                        y,
                                        (Var("i"),),
                                        BinaryOp(
                                            "add",
                                            Load(y, (Var("i"),)),
                                            Const(1.0),
                                        ),
                                    )
                                ],
                            )
                        ],
                    ),
                    Barrier(),
                ],
            )
        )
        interpreter = LoopInterpreter(program)
        actual = interpreter.run(torch.tensor([3.0, 4.0]))
        self.assertEqual(interpreter.barriers, 3)
        self.assertTrue(torch.allclose(actual, torch.tensor([5.0, 6.0])))

    def test_while_loop(self):
        program = Program()
        y = program.add_buffer("output", "y", (1,), torch.float32)
        program.body.append(
            Phase(
                "count",
                [
                    Assign("n", Const(0)),
                    While(
                        BinaryOp("lt", Var("n"), Const(3)),
                        [Assign("n", BinaryOp("add", Var("n"), Const(1)))],
                    ),
                    Store(y, (0,), Var("n")),
                ],
            )
        )
        actual = run_loop_ir(program, [])
        self.assertTrue(torch.allclose(actual, torch.tensor([3.0])))

    def test_alloc_creates_a_local_tensor(self):
        program = Program()
        y = program.add_buffer("output", "y", (2,), torch.float32)
        program.body.append(
            Phase(
                "alloc",
                [
                    Alloc("register", (2,), torch.float32, target="tmp"),
                    Store(y, (0,), Const(1.0)),
                    Store(y, (1,), Const(2.0)),
                ],
            )
        )
        actual = run_loop_ir(program, [])
        self.assertTrue(torch.allclose(actual, torch.tensor([1.0, 2.0])))


class TestDynamicExtents(unittest.TestCase):
    def test_shape_param_drives_loop_extent(self):
        program = Program()
        program.add_shape_param("S", 4)
        x = program.add_buffer("input", "x", ("S",), torch.float32)
        y = program.add_buffer("output", "y", ("S",), torch.float32)
        program.body.append(
            Phase(
                "copy",
                [
                    Parallel(
                        (LoopVar("i", "S"),),
                        [Store(y, (Var("i"),), Load(x, (Var("i"),)))],
                    )
                ],
            )
        )
        program.verify()
        actual = run_loop_ir(
            program, [torch.arange(4, dtype=torch.float32)], shape_values={"S": 4}
        )
        self.assertTrue(torch.allclose(actual, torch.arange(4, dtype=torch.float32)))

        wider = torch.arange(8, dtype=torch.float32)
        actual = run_loop_ir(program, [wider], shape_values={"S": 8})
        self.assertTrue(torch.allclose(actual, wider))


class TestVerifier(unittest.TestCase):
    def _base_program(self):
        program = Program()
        x = program.add_buffer("input", "x", (4,), torch.float32)
        y = program.add_buffer("output", "y", (4,), torch.float32)
        return program, x, y

    def test_barrier_inside_parallel_is_rejected(self):
        program, x, y = self._base_program()
        program.body.append(
            Phase(
                "bad",
                [
                    Parallel(
                        (("i", 4),),
                        [
                            Barrier(),
                            Store(y, (Var("i"),), Load(x, (Var("i"),))),
                        ],
                    )
                ],
            )
        )
        with self.assertRaises(LoopVerifyError):
            program.verify()

    def test_barrier_inside_phase_is_rejected(self):
        program, _, _ = self._base_program()
        program.body.append(Phase("bad", [Barrier()]))
        with self.assertRaises(LoopVerifyError):
            program.verify()

    def test_phase_local_value_cannot_cross_barrier(self):
        program, x, y = self._base_program()
        program.body.append(Phase("produce", [Assign("tmp", Const(1.0))]))
        program.body.append(Barrier())
        program.body.append(
            Phase(
                "consume",
                [
                    Assign("value", Var("tmp")),
                    Store(y, (0,), Var("value")),
                ],
            )
        )
        with self.assertRaises(LoopVerifyError):
            program.verify()

    def test_phase_local_value_inside_one_phase_is_legal(self):
        program, _, y = self._base_program()
        program.body.append(
            Phase(
                "ok",
                [
                    Assign("tmp", Const(1.0)),
                    Store(y, (0,), Var("tmp")),
                ],
            )
        )
        program.verify()

    def test_undeclared_buffer_is_rejected(self):
        program = Program()
        program.body.append(
            Phase("bad", [Store("missing", (0,), Const(1.0))])
        )
        with self.assertRaises(LoopVerifyError):
            program.verify()

    def test_index_rank_must_match_buffer_rank(self):
        program = Program()
        y = program.add_buffer("output", "y", (2, 3), torch.float32)
        program.body.append(
            Phase("bad", [Store(y, (0,), Const(1.0))])
        )
        with self.assertRaises(LoopVerifyError):
            program.verify()

    def test_input_mutation_is_rejected(self):
        program = Program()
        x = program.add_buffer("input", "x", (4,), torch.float32)
        program.body.append(
            Phase("bad", [Store(x, (0,), Const(1.0))])
        )
        with self.assertRaises(LoopVerifyError):
            program.verify()

    def test_tile_decisions_are_rejected(self):
        program = Program(attrs={"num_warps": 4})
        with self.assertRaises(LoopVerifyError):
            program.verify()

    def test_duplicate_buffer_names_are_rejected(self):
        program = Program(
            buffers={
                "inputs": [Buffer("x", (4,), torch.float32, role="input")],
                "outputs": [Buffer("x", (4,), torch.float32, role="output")],
            }
        )
        with self.assertRaises(LoopVerifyError):
            program.verify()

    def test_unknown_statement_is_rejected(self):
        program = Program()
        program.body.append(object())
        with self.assertRaises(LoopVerifyError):
            program.verify()


class TestPrinter(unittest.TestCase):
    def test_program_text_is_structural_and_stable(self):
        program, _, _ = _pointwise_program()
        text = program.print()
        self.assertIn("Phase 'scale'", text)
        self.assertIn("Parallel(i: 4)", text)
        self.assertIn("store y[i] = (load(x[i]) * 2.0)", text)
        self.assertEqual(text, program.print())

    def test_barrier_and_reduction_print(self):
        program, _, _ = _two_phase_reduction_program()
        text = program.print()
        self.assertIn("Barrier", text)
        self.assertIn("reduce(j, op=sum, scope=block, extent=3", text)


if __name__ == "__main__":
    unittest.main()
