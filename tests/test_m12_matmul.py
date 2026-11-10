"""M12 corpus: matmul scheduling/lowering, variance decomposition, reports.

Everything here is CPU-only and never imports the external ``triton`` package.
The end-to-end parity check lives in ``examples/gBite/run.py`` and is run by
the user on a CUDA machine.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from gBite.block import CUDA_TARGET, ScheduleConfig, enumerate_configs, schedule
from gBite.block.analysis import (
    find_contraction,
    is_contraction_reduce,
    kernel_domain,
)
from gBite.ir.compute import DropoutOp, StdOp, VarianceOp
from gBite.ir.loop import (
    Assign,
    BinaryOp,
    Buffer,
    Const,
    Kernel,
    Load,
    LoopVar,
    Parallel,
    Phase,
    Program,
    Reduce,
    Store,
    Var,
)
from gBite.passes.fission import plan_fission
from gBite.passes.fusion import _contains_contraction, _contains_reduction
from gBite.runtime import compile_program, last_compiled_program
from gBite.triton import (
    Dot,
    Var as TritonVar,
    Zeros,
    expr_text,
    generate_source,
    lower_kernel,
    shape_of,
)


# ---------------------------------------------------------------------------
# Corpus helpers
# ---------------------------------------------------------------------------


def _matmul_kernel(
    batch=(),
    m=64,
    n=32,
    k=32,
    *,
    name="matmul",
    dtype=torch.float32,
):
    left = Buffer("left", tuple(batch) + (m, k), dtype, role="input")
    right = Buffer("right", tuple(batch) + (k, n), dtype, role="input")
    out = Buffer("out", tuple(batch) + (m, n), dtype, role="output")

    batch_vars = [Var(f"b{index}") for index in range(len(batch))]
    domain = [
        LoopVar(f"b{index}", extent)
        for index, extent in enumerate(batch)
    ] + [LoopVar("m", m), LoopVar("n", n)]

    left_index = tuple(batch_vars) + (Var("m"), Var("k"))
    right_index = tuple(batch_vars) + (Var("k"), Var("n"))
    out_index = tuple(batch_vars) + (Var("m"), Var("n"))

    reduction = Reduce(
        LoopVar("k", k),
        op="sum",
        scope="block",
        value=BinaryOp(
            "mul", Load(left, left_index), Load(right, right_index)
        ),
        extent=k,
    )
    phase = Phase(
        name,
        [
            Parallel(
                domain,
                [
                    Assign("acc", reduction),
                    Store(out, out_index, Var("acc")),
                ],
            )
        ],
    )
    return Kernel(name=name, body=[phase], inputs=[left, right], outputs=[out])


def _interleaved_matmul_kernel(
    *,
    batch=1,
    heads=2,
    m=32,
    n=32,
    k=32,
    name="attention_scores",
):
    """A batched matmul whose operand transposes are already inlined.

    After fusion the loads look like ``(batch, m, head, k)`` and
    ``(batch, n, head, k)`` instead of the canonical ``(batch, m, k)`` /
    ``(batch, k, n)``.  The head axis sits between the output axis and the
    contraction axis, which used to hide the contraction.
    """

    left = Buffer(
        "left", (batch, m, heads, k), torch.float32, role="input"
    )
    right = Buffer(
        "right", (batch, n, heads, k), torch.float32, role="input"
    )
    out = Buffer(
        "out", (batch, heads, m, n), torch.float32, role="output"
    )

    b = Var("b")
    h = Var("h")
    domain = [
        LoopVar("b", batch),
        LoopVar("h", heads),
        LoopVar("m", m),
        LoopVar("n", n),
    ]
    reduction = Reduce(
        LoopVar("k", k),
        op="sum",
        scope="block",
        value=BinaryOp(
            "mul",
            Load(left, (b, Var("m"), h, Var("k"))),
            Load(right, (b, Var("n"), h, Var("k"))),
        ),
        extent=k,
    )
    phase = Phase(
        name,
        [
            Parallel(
                domain,
                [
                    Assign("acc", reduction),
                    Store(
                        out,
                        (b, h, Var("m"), Var("n")),
                        Var("acc"),
                    ),
                ],
            )
        ],
    )
    return Kernel(name=name, body=[phase], inputs=[left, right], outputs=[out])


def _sibling_contraction_program():
    """Two independent matmuls with identical domains, like QKV."""

    program = Program()
    x = program.add_buffer("input", "x", (32, 32), torch.float32)
    w1 = program.add_buffer("input", "w1", (32, 32), torch.float32)
    w2 = program.add_buffer("input", "w2", (32, 32), torch.float32)
    y1 = program.add_buffer("output", "y1", (32, 32), torch.float32)
    y2 = program.add_buffer("output", "y2", (32, 32), torch.float32)

    def phase(name, weight, target):
        reduction = Reduce(
            LoopVar("k", 32),
            op="sum",
            scope="block",
            value=BinaryOp(
                "mul",
                Load(x, (Var("m"), Var("k"))),
                Load(weight, (Var("k"), Var("n"))),
            ),
            extent=32,
        )
        return Phase(
            name,
            [
                Parallel(
                    [LoopVar("m", 32), LoopVar("n", 32)],
                    [
                        Assign("acc", reduction),
                        Store(target, (Var("m"), Var("n")), Var("acc")),
                    ],
                )
            ],
        )

    program.body = [
        phase("q", w1, y1),
        phase("k", w2, y2),
    ]
    return program


def _collect_nodes(value, found):
    found.append(value)
    if isinstance(value, (tuple, list)):
        for item in value:
            _collect_nodes(item, found)
    for attribute in (
        "left",
        "right",
        "value",
        "acc",
        "operand",
        "offset",
        "body",
        "then_body",
        "else_body",
    ):
        child = getattr(value, attribute, None)
        if child is not None:
            _collect_nodes(child, found)
    return found


def _matmul_schedule(kernel, *, tile, block_k):
    return schedule(
        kernel,
        CUDA_TARGET,
        config=ScheduleConfig(
            tile=tile,
            num_warps=4,
            num_stages=1,
            vector_width=1,
            block_k=block_k,
        ),
    )


# ---------------------------------------------------------------------------
# Contraction analysis and scheduling
# ---------------------------------------------------------------------------


class TestContractionAnalysis(unittest.TestCase):
    def test_find_contraction_accepts_canonical_matmul(self):
        kernel = _matmul_kernel()
        info = find_contraction(kernel)
        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info.m_axis, "m")
        self.assertEqual(info.n_axis, "n")
        self.assertEqual(info.k_axis, "k")
        self.assertEqual((info.m_extent, info.n_extent, info.k_extent), (64, 32, 32))
        self.assertTrue(is_contraction_reduce(info.reduce))

    def test_find_contraction_rejects_extra_reduction(self):
        kernel = _matmul_kernel()
        phase = kernel.body[0]
        parallel = phase.body[0]
        extra = Reduce(
            LoopVar("k2", 8),
            op="sum",
            scope="block",
            value=Load(kernel.inputs[0], (Var("m"), Var("k2"))),
            extent=8,
        )
        parallel.body.insert(0, Assign("extra", extra))
        self.assertIsNone(find_contraction(kernel))

    def test_find_contraction_requires_mn_as_last_axes(self):
        kernel = _matmul_kernel()
        parallel = kernel.body[0].body[0]
        # Swap the last two domain axes so M/N are no longer the trailing pair.
        domain = list(parallel.domain)
        domain[-2], domain[-1] = domain[-1], domain[-2]
        object.__setattr__(parallel, "domain", tuple(domain))
        self.assertIsNone(find_contraction(kernel))

    def test_find_contraction_accepts_interleaved_batch_layout(self):
        kernel = _interleaved_matmul_kernel()
        info = find_contraction(kernel)
        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(
            (info.m_axis, info.n_axis, info.k_axis), ("m", "n", "k")
        )
        self.assertEqual(
            (info.m_extent, info.n_extent, info.k_extent), (32, 32, 32)
        )
        self.assertTrue(is_contraction_reduce(info.reduce))

        block = _matmul_schedule(kernel, tile=(1, 1, 32, 32), block_k=32)
        self.assertTrue(block.attrs.get("matmul"))
        self.assertEqual(block.attrs["grid_map"], ((0, 1), (2,), (3,)))
        self.assertEqual(block.reduction.specs, ())

    def test_kernel_domain_prefers_contraction_axes(self):
        kernel = _matmul_kernel(m=32, n=32, k=32)
        sibling_out = Buffer("sibling_out", (64, 64), torch.float32, role="workspace")
        sibling = Phase(
            "sibling",
            [
                Parallel(
                    [LoopVar("sx", 64), LoopVar("sy", 64)],
                    [Store(sibling_out, (Var("sx"), Var("sy")), Const(0.0))],
                )
            ],
        )
        kernel.body.append(sibling)

        domain = kernel_domain(kernel)

        self.assertEqual([axis.name for axis in domain], ["m", "n"])


class TestMatmulScheduling(unittest.TestCase):
    def test_schedule_emits_dot_attrs_and_k_block(self):
        kernel = _matmul_kernel(m=64, n=32, k=32)
        block = _matmul_schedule(kernel, tile=(64, 32), block_k=32)
        self.assertTrue(block.attrs.get("matmul"))
        self.assertIsNotNone(block.config.block_k)
        self.assertEqual(block.tile[-2:], (64, 32))
        self.assertEqual(len(block.grid), 2)
        self.assertEqual(block.attrs["launch_grid"], tuple(block.grid))
        self.assertEqual(block.attrs["grid_map"], ((0,), (1,)))
        contraction = block.attrs["contraction"]
        self.assertEqual(
            (contraction["m_axis"], contraction["n_axis"], contraction["k_axis"]),
            ("m", "n", "k"),
        )
        # The contraction is realized by tl.dot, not a generic block reduction.
        self.assertEqual(block.reduction.specs, ())

    def test_batched_schedule_flattens_leading_axes(self):
        kernel = _matmul_kernel(batch=(2, 3), m=32, n=32, k=32)
        block = _matmul_schedule(
            kernel, tile=(1, 1, 32, 32), block_k=32
        )
        self.assertTrue(block.attrs.get("matmul"))
        self.assertEqual(len(block.grid), 4)
        self.assertEqual(len(block.attrs["launch_grid"]), 3)
        self.assertEqual(block.attrs["launch_grid"][0], 6)
        self.assertEqual(block.attrs["grid_map"], ((0, 1), (2,), (3,)))


# ---------------------------------------------------------------------------
# Matmul lowering
# ---------------------------------------------------------------------------


class TestContractionFission(unittest.TestCase):
    def test_sibling_contractions_become_separate_dot_kernels(self):
        program = _sibling_contraction_program()
        plan = plan_fission(program)

        self.assertEqual(plan.kernel_count, 2)
        self.assertTrue(
            any(
                decision.kind == "reduction"
                and decision.action == "split"
                for decision in plan.decisions
            )
        )
        for kernel in plan.kernels:
            self.assertIsNotNone(find_contraction(kernel))
            block = schedule(kernel, CUDA_TARGET)
            self.assertTrue(block.attrs.get("matmul"))


class TestMatmulLowering(unittest.TestCase):
    def test_enumeration_prefers_dot_configs(self):
        configs = enumerate_configs(_matmul_kernel(m=64, n=32, k=32), CUDA_TARGET)
        self.assertTrue(configs)
        self.assertTrue(all(config.block_k for config in configs))
        self.assertTrue(all(len(config.tile) == 2 for config in configs))

    def test_lowering_emits_dot_k_loop_and_source(self):
        kernel = _matmul_kernel(m=64, n=32, k=64)
        block = _matmul_schedule(kernel, tile=(64, 32), block_k=32)
        lowered = lower_kernel(kernel, block, source_name="matmul")

        nodes = _collect_nodes(list(lowered.body), [])
        dots = [node for node in nodes if isinstance(node, Dot)]
        self.assertEqual(len(dots), 1)
        dot = dots[0]
        self.assertEqual(shape_of(dot), (64, 32))
        self.assertEqual(dot.input_precision, "ieee")
        self.assertIsInstance(dot.acc, TritonVar)

        constexprs = {item.name: item.value for item in lowered.manifest.constexprs}
        self.assertEqual(constexprs["BLOCK_M"], 64)
        self.assertEqual(constexprs["BLOCK_N"], 32)
        self.assertEqual(constexprs["BLOCK_K"], 32)

        source = generate_source(lowered)
        self.assertIn("tl.dot(", source)
        self.assertIn("for k in range(0, 64, 32):", source)
        self.assertIn("input_precision='ieee'", source)
        self.assertIn("tl.zeros(", source)

    def test_boundary_masks_zero_pad_the_k_loop(self):
        kernel = _matmul_kernel(m=48, n=32, k=48)
        block = _matmul_schedule(kernel, tile=(32, 32), block_k=32)
        lowered = lower_kernel(kernel, block, source_name="matmul_masked")
        source = generate_source(lowered)
        self.assertIn("mask=", source)
        self.assertIn("other=0", source)

    def test_dot_and_zeros_text(self):
        dot = Dot(
            TritonVar("a", shape=(4, 8)),
            TritonVar("b", shape=(8, 2)),
            acc=Zeros((4, 2), torch.float32),
            input_precision="ieee",
        )
        self.assertEqual(shape_of(dot), (4, 2))
        self.assertEqual(
            expr_text(dot),
            "dot(a, b, acc=zeros((4, 2), torch.float32), precision=ieee)",
        )


def _sibling_kernel():
    x = Buffer("x", (8,), torch.float32, role="input")
    y = Buffer("y", (8,), torch.float32, role="output")
    z = Buffer("z", (8,), torch.float32, role="output")
    first = Phase(
        "first",
        [
            Parallel(
                [LoopVar("i", 8)],
                [Store(y, (Var("i"),), Load(x, (Var("i"),)))],
            )
        ],
    )
    second = Phase(
        "second",
        [
            Parallel(
                [LoopVar("j", 8)],
                [Store(z, (Var("j"),), Load(x, (Var("j"),)))],
            )
        ],
    )
    return Kernel(
        name="siblings",
        body=[first, second],
        inputs=[x],
        outputs=[y, z],
    )


class TestSiblingDomains(unittest.TestCase):
    def test_sibling_phase_loop_vars_map_positionally(self):
        kernel = _sibling_kernel()
        block = schedule(kernel, CUDA_TARGET)
        lowered = lower_kernel(kernel, block, source_name="siblings")
        source = generate_source(lowered)

        # Both sibling phases must be lowered; the second phase's ``j`` has no
        # entry in the scheduled var map and is mapped onto the first phase's
        # ``i`` lane by position.
        self.assertIn("y_ptr", source)
        self.assertIn("z_ptr", source)
        self.assertEqual(source.count("tl.store"), 2)


# ---------------------------------------------------------------------------
# Contraction-aware fusion gates
# ---------------------------------------------------------------------------


class TestContractionFusionGates(unittest.TestCase):
    def test_contains_contraction_detects_matmul_reduce(self):
        kernel = _matmul_kernel()
        value = kernel.body[0].body[0].body[0].value
        self.assertTrue(_contains_contraction(value))

    def test_contains_reduction_detects_any_reduction(self):
        kernel = _matmul_kernel()
        statements = kernel.body[0].body[0].body
        self.assertTrue(_contains_reduction(statements))
        pointwise = [Assign("v", BinaryOp("add", Var("a"), Var("b")))]
        self.assertFalse(_contains_reduction(pointwise))


# ---------------------------------------------------------------------------
# Variance / std / dropout decomposition
# ---------------------------------------------------------------------------


class TestVarianceDecomposition(unittest.TestCase):
    def test_variance_matches_correction_scaling(self):
        op = VarianceOp(None, dim=(1,), keepdim=True, correction=1)
        operand = SimpleNamespace(
            shape=(4, 8), dtype=torch.float32, device=torch.device("cpu")
        )
        decomposition = op.decompose(None, [operand])
        self.assertEqual(len(decomposition.steps), 5)
        scale = decomposition.steps[-1].op.other
        self.assertAlmostEqual(scale, 8.0 / 7.0)

        meta = op.infer_output_meta(
            [operand], {"dim": (1,), "keepdim": True, "correction": 1}
        )
        self.assertEqual(tuple(meta[0].shape), (4, 1))

    def test_std_appends_sqrt(self):
        op = StdOp(None, dim=(1,), keepdim=False, correction=0)
        operand = SimpleNamespace(
            shape=(4, 8), dtype=torch.float32, device=torch.device("cpu")
        )
        decomposition = op.decompose(None, [operand])
        self.assertEqual(len(decomposition.steps), 5)
        self.assertEqual(decomposition.steps[-1].op.op.name, "Sqrt")

    def test_inference_dropout_is_identity(self):
        op = DropoutOp(None, p=0.1, training=False)
        decomposition = op.decompose(None, [])
        self.assertEqual(decomposition.steps, ())
        self.assertEqual(len(decomposition.results), 1)

    def test_training_dropout_is_rejected(self):
        op = DropoutOp(None, p=0.1, training=True)
        with self.assertRaises(ValueError):
            op.decompose(None, [])


# ---------------------------------------------------------------------------
# Runtime report
# ---------------------------------------------------------------------------


class TestRuntimeReport(unittest.TestCase):
    def test_compile_program_reports_kernels_and_empty_fallback(self):
        kernel = _matmul_kernel(m=32, n=32, k=32)
        program = compile_program([kernel], diagnostics={"fallback_nodes": 0})
        self.assertIs(last_compiled_program(), program)
        report = program.report()
        self.assertEqual(report["kernel_count"], 1)
        self.assertEqual(report["kernels"][0]["name"], "matmul")
        self.assertTrue(report["fallback_empty"])
        self.assertEqual(report["timings"], {})

    def test_report_surfaces_fallback_counts(self):
        kernel = _matmul_kernel(m=32, n=32, k=32)
        program = compile_program([kernel], diagnostics={"fallback_nodes": 2})
        report = program.report()
        self.assertFalse(report["fallback_empty"])
        self.assertEqual(report["fallback"]["fallback_nodes"], 2)


if __name__ == "__main__":
    unittest.main()
