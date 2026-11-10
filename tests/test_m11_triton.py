"""M11 corpus: Triton Blocked IR, codegen, manifests, and the wrapper.

The IR/codegen/wrapper tests are CPU-only and never import the external
``triton`` package.  End-to-end parity tests are gated on a CUDA device and an
installed Triton.
"""

from __future__ import annotations

import importlib.util
import json
import unittest

import torch

from gBite.block import CUDA_TARGET, ScheduleConfig, schedule
from gBite.ir.loop import (
    Assign,
    BinaryOp,
    Buffer,
    Const as LoopConst,
    Kernel,
    Load,
    LoopVar,
    Parallel,
    Phase,
    Reduce,
    Store,
    Var,
)
from gBite.runtime import (
    CompiledProgram,
    ShapeClassError,
    WrapperError,
    compile_graph,
    compile_program,
)
from gBite.triton import (
    Arange,
    Binary,
    Broadcast,
    Const,
    KernelCache,
    KernelManifest,
    LazyKernel,
    ProgramManifest,
    Reduce as TritonReduce,
    TritonCompileError,
    TritonKernel,
    Var as TritonVar,
    expr_text,
    generate,
    generate_program,
    generate_source,
    lower_kernel,
    shape_of,
)


# ---------------------------------------------------------------------------
# Corpus helpers
# ---------------------------------------------------------------------------


def _schedule(kernel, *, tile=(256,), warps=1, stages=1, vector=4):
    return schedule(
        kernel,
        CUDA_TARGET,
        config=ScheduleConfig(
            tile=tile,
            num_warps=warps,
            num_stages=stages,
            vector_width=vector,
        ),
    )


def _pointwise_kernel(extent=1024, *, name="pointwise", dtype=torch.float32):
    x = Buffer("x", (extent,), dtype, role="input")
    y = Buffer("y", (extent,), dtype, role="output")
    i = Var("i")
    phase = Phase(
        name,
        [
            Parallel(
                [LoopVar("i", extent)],
                [
                    Assign("v", BinaryOp("add", Load(x, (i,)), LoopConst(1.0))),
                    Store(y, (i,), Var("v")),
                ],
            )
        ],
    )
    return Kernel(name=name, body=[phase], inputs=[x], outputs=[y])


def _reduction_kernel(
    output_extent=64,
    reduce_extent=1024,
    *,
    name="reduce",
    op="sum",
):
    x = Buffer("x", (output_extent, reduce_extent), torch.float32, role="input")
    y = Buffer("y", (output_extent,), torch.float32, role="output")
    i = Var("i")
    k = Var("k")
    reduction = Reduce(
        LoopVar("k", reduce_extent),
        op=op,
        scope="block",
        value=Load(x, (i, k)),
        extent=reduce_extent,
    )
    phase = Phase(
        name,
        [
            Parallel(
                [LoopVar("i", output_extent)],
                [
                    Assign("acc", reduction),
                    Store(y, (i,), Var("acc")),
                ],
            )
        ],
    )
    return Kernel(name=name, body=[phase], inputs=[x], outputs=[y])


def _two_pass_reduction_kernels(
    output_extent=64, reduce_extent=1024, *, name="reduce"
):
    x = Buffer("x", (output_extent, reduce_extent), torch.float32, role="input")
    partial = Buffer(
        "partial", (output_extent,), torch.float32, role="workspace"
    )
    y = Buffer("y", (output_extent,), torch.float32, role="output")
    i = Var("i")
    k = Var("k")
    partial_phase = Phase(
        f"{name}:partial",
        [
            Parallel(
                [LoopVar("i", output_extent)],
                [
                    Assign(
                        "acc",
                        Reduce(
                            LoopVar("k", reduce_extent),
                            op="sum",
                            scope="block",
                            value=Load(x, (i, k)),
                            extent=reduce_extent,
                        ),
                    ),
                    Store(partial, (i,), Var("acc")),
                ],
            )
        ],
    )
    final_phase = Phase(
        f"{name}:final",
        [
            Parallel(
                [LoopVar("i", output_extent)],
                [
                    Assign("v", Load(partial, (i,))),
                    Store(y, (i,), Var("v")),
                ],
            )
        ],
    )
    return [
        Kernel(
            name=f"{name}_partial",
            body=[partial_phase],
            inputs=[x],
            workspaces=[partial],
        ),
        Kernel(
            name=f"{name}_final",
            body=[final_phase],
            inputs=[partial],
            outputs=[y],
        ),
    ]


def _constant_kernel(extent=16):
    x = Buffer("x", (extent,), torch.float32, role="input")
    c = Buffer(
        "c",
        (extent,),
        torch.float32,
        role="constant",
        binding_path="c",
    )
    y = Buffer("y", (extent,), torch.float32, role="output")
    i = Var("i")
    phase = Phase(
        "const",
        [
            Parallel(
                [LoopVar("i", extent)],
                [
                    Assign(
                        "v",
                        BinaryOp("add", Load(x, (i,)), Load(c, (i,))),
                    ),
                    Store(y, (i,), Var("v")),
                ],
            )
        ],
    )
    return Kernel(name="const", body=[phase], inputs=[x, c], outputs=[y])


def _workspace_kernels(extent=8):
    x = Buffer("x", (extent,), torch.float32, role="input")
    w1 = Buffer(
        "w1", (extent,), torch.float32, role="workspace", lifetime=(0, 0)
    )
    w2 = Buffer(
        "w2", (extent,), torch.float32, role="workspace", lifetime=(1, 1)
    )
    y = Buffer("y", (extent,), torch.float32, role="output")
    i = Var("i")
    first = Phase(
        "first",
        [
            Parallel(
                [LoopVar("i", extent)],
                [
                    Assign("v", Load(x, (i,))),
                    Store(w1, (i,), Var("v")),
                ],
            )
        ],
    )
    second = Phase(
        "second",
        [
            Parallel(
                [LoopVar("i", extent)],
                [
                    Assign("v", Load(x, (i,))),
                    Store(w2, (i,), Var("v")),
                    Store(y, (i,), Var("v")),
                ],
            )
        ],
    )
    return [
        Kernel(
            name="first",
            body=[first],
            inputs=[x],
            workspaces=[w1],
        ),
        Kernel(
            name="second",
            body=[second],
            inputs=[x],
            workspaces=[w2],
            outputs=[y],
        ),
    ]


def _workspace_lifetime_kernels(specs, extent=8):
    """Build trivial kernels whose workspaces carry explicit lifetimes."""

    x = Buffer("x", (extent,), torch.float32, role="input")
    kernels = []
    for name, lifetime in specs:
        workspace = Buffer(
            name,
            (extent,),
            torch.float32,
            role="workspace",
            lifetime=lifetime,
        )
        i = Var("i")
        phase = Phase(
            name,
            [
                Parallel(
                    [LoopVar("i", extent)],
                    [
                        Assign("v", Load(x, (i,))),
                        Store(workspace, (i,), Var("v")),
                    ],
                )
            ],
        )
        kernels.append(
            Kernel(
                name=name,
                body=[phase],
                inputs=[x],
                workspaces=[workspace],
            )
        )
    return kernels


class _Recorder:
    """A launcher hook that records calls instead of running Triton."""

    def __init__(self, simulate=None):
        self.calls = []
        self._simulate = simulate

    def __call__(
        self,
        lazy,
        function,
        grid,
        tensors,
        scalars,
        constexprs,
        manifest,
    ):
        self.calls.append(
            {
                "lazy": lazy,
                "function": function,
                "grid": grid,
                "tensors": list(tensors),
                "scalars": list(scalars),
                "constexprs": dict(constexprs),
                "manifest": manifest,
            }
        )
        if self._simulate is not None:
            self._simulate(tensors)


# ---------------------------------------------------------------------------
# Triton Blocked IR
# ---------------------------------------------------------------------------


class TestTritonIR(unittest.TestCase):
    def test_shapes_and_printing(self):
        value = TritonVar("v", shape=(4, 1))
        self.assertEqual(shape_of(value), (4, 1))
        self.assertEqual(shape_of(Arange(0, 8)), (8,))
        self.assertEqual(
            shape_of(TritonReduce("sum", TritonVar("v", shape=(4, 8)), 1)),
            (4,),
        )
        self.assertEqual(
            shape_of(Broadcast(TritonVar("v", shape=(4, 1)), (4, 8))),
            (4, 8),
        )

        expression = Binary("add", Const(1), TritonVar("x"))
        self.assertEqual(expr_text(expression), "(1 add x)")

    def test_kernel_print_and_serialization_are_stable(self):
        kernel = lower_kernel(
            _pointwise_kernel(64),
            _schedule(_pointwise_kernel(64), tile=(64,)),
            source_name="pointwise",
        )
        text = kernel.print()
        self.assertIn("TritonKernel pointwise", text)
        self.assertIn("args:", text)
        self.assertIn("grid:", text)

        data = json.loads(kernel.to_json())
        self.assertEqual(data["name"], "pointwise")
        self.assertIn("body", data)
        self.assertEqual(kernel.to_json(), kernel.to_json())

    def test_broadcast_rejects_conflicting_shapes(self):
        with self.assertRaises(Exception):
            shape_of(
                Binary(
                    "add",
                    TritonVar("a", shape=(2, 3)),
                    TritonVar("b", shape=(3, 4)),
                )
            )


# ---------------------------------------------------------------------------
# Lowering and codegen
# ---------------------------------------------------------------------------


class TestPointwiseLowering(unittest.TestCase):
    def test_manifest_and_source(self):
        kernel = _pointwise_kernel(1024)
        block = _schedule(kernel, tile=(256,))
        lowered = lower_kernel(kernel, block, source_name="pointwise")

        manifest = lowered.manifest
        self.assertEqual([arg.name for arg in manifest.tensor_args], ["x", "y"])
        self.assertEqual(manifest.grid, (4,))
        self.assertEqual(manifest.num_warps, 1)
        self.assertEqual(manifest.source_name, "pointwise")
        constexprs = {item.name: item.value for item in manifest.constexprs}
        self.assertEqual(constexprs, {"BLOCK": 256})

        source = generate_source(lowered)
        self.assertIn("@triton.jit", source)
        self.assertIn("def pointwise(", source)
        self.assertIn("tl.program_id(0)", source)
        self.assertIn("tl.arange(0, BLOCK)", source)
        self.assertIn("tl.load(", source)
        self.assertIn("tl.store(", source)

    def test_codegen_is_deterministic(self):
        kernel = _pointwise_kernel(1024)
        first = lower_kernel(
            kernel,
            _schedule(kernel, tile=(256,)),
            source_name="pointwise",
        )
        second = lower_kernel(
            kernel,
            _schedule(kernel, tile=(256,)),
            source_name="pointwise",
        )
        self.assertEqual(generate_source(first), generate_source(second))
        self.assertEqual(
            generate_program([first]), generate_program([second])
        )

    def test_masked_tile_emits_a_boundary_mask(self):
        kernel = _pointwise_kernel(1000)
        lowered = lower_kernel(
            kernel,
            _schedule(kernel, tile=(256,)),
            source_name="pointwise",
        )
        source = generate_source(lowered)
        self.assertIn("mask=", source)
        self.assertIn("1000", source)

    def test_per_axis_tiles_use_separate_block_sizes(self):
        x = Buffer("x", (8, 16), torch.float32, role="input")
        y = Buffer("y", (8, 16), torch.float32, role="output")
        i, j = Var("i"), Var("j")
        phase = Phase(
            "pointwise2d",
            [
                Parallel(
                    [LoopVar("i", 8), LoopVar("j", 16)],
                    [
                        Assign(
                            "v",
                            BinaryOp("mul", Load(x, (i, j)), LoopConst(2.0)),
                        ),
                        Store(y, (i, j), Var("v")),
                    ],
                )
            ],
        )
        kernel = Kernel(
            name="pointwise2d",
            body=[phase],
            inputs=[x],
            outputs=[y],
        )
        block = _schedule(kernel, tile=(4, 8))
        lowered = lower_kernel(kernel, block, source_name="pointwise2d")

        constexprs = {
            item.name: item.value for item in lowered.manifest.constexprs
        }
        self.assertEqual(constexprs, {"BLOCK_0": 4, "BLOCK_1": 8})
        self.assertEqual(lowered.manifest.grid, (2, 2))
        source = generate_source(lowered)
        self.assertIn("tl.program_id(0)", source)
        self.assertIn("tl.program_id(1)", source)


class TestReductionLowering(unittest.TestCase):
    def test_intra_block_reduction(self):
        kernel = _reduction_kernel(output_extent=64, reduce_extent=1024)
        block = _schedule(kernel, tile=(64,))
        lowered = lower_kernel(kernel, block, source_name="reduce")

        constexprs = {
            item.name: item.value for item in lowered.manifest.constexprs
        }
        self.assertEqual(constexprs, {"BLOCK": 64, "BLOCK_R": 1024})

        source = generate_source(lowered)
        self.assertIn("tl.sum(", source)
        self.assertIn("axis=1", source)
        self.assertIn("BLOCK_R", source)

    def test_reduction_padding_uses_identity(self):
        kernel = _reduction_kernel(output_extent=64, reduce_extent=1000)
        block = _schedule(kernel, tile=(64,))
        lowered = lower_kernel(kernel, block, source_name="reduce")
        source = generate_source(lowered)

        self.assertIn("tl.where(", source)
        self.assertIn("1000", source)
        self.assertIn("tl.sum(", source)

    def test_two_pass_reduction_kernels_are_separate_launches(self):
        partial, final = _two_pass_reduction_kernels(
            output_extent=64, reduce_extent=1024
        )
        partial_block = _schedule(partial, tile=(64,))
        final_block = _schedule(final, tile=(64,))

        partial_ir = lower_kernel(
            partial, partial_block, source_name="reduce_partial"
        )
        final_ir = lower_kernel(final, final_block, source_name="reduce_final")

        self.assertIn("tl.sum(", generate_source(partial_ir))
        self.assertNotIn("tl.sum(", generate_source(final_ir))
        self.assertEqual(final_ir.manifest.grid, (1,))
        self.assertEqual(
            [arg.name for arg in final_ir.manifest.tensor_args],
            ["partial", "y"],
        )

    def test_unsupported_symbolic_reduction_extent_fails_clearly(self):
        from gBite.shape import ShapeEnv

        env = ShapeEnv()
        n = env.symbol("n")
        x = Buffer("x", (4, n), torch.float32, role="input")
        y = Buffer("y", (4,), torch.float32, role="output")
        i, k = Var("i"), Var("k")
        reduction = Reduce(
            LoopVar("k", n),
            op="sum",
            scope="block",
            value=Load(x, (i, k)),
            extent=n,
        )
        kernel = Kernel(
            name="symbolic_reduce",
            body=[
                Phase(
                    "symbolic_reduce",
                    [
                        Parallel(
                            [LoopVar("i", 4)],
                            [
                                Assign("acc", reduction),
                                Store(y, (i,), Var("acc")),
                            ],
                        )
                    ],
                )
            ],
            inputs=[x],
            outputs=[y],
        )
        block = _schedule(kernel, tile=(4,))
        with self.assertRaises(Exception) as ctx:
            lower_kernel(kernel, block)
        self.assertIn("symbolic", str(ctx.exception))


# ---------------------------------------------------------------------------
# Lazy compilation and cache
# ---------------------------------------------------------------------------


class TestLazyCompilation(unittest.TestCase):
    def _broken_kernel(self):
        manifest = KernelManifest(
            name="broken",
            grid=(1,),
            source_name="broken_kernel",
        )
        return TritonKernel(name="broken", manifest=manifest, body=())

    def test_failure_reports_kernel_and_ir_dump(self):
        kernel = self._broken_kernel()
        lazy = LazyKernel(
            kernel,
            source="def broken_kernel(:\n    pass\n",
        )
        self.assertFalse(lazy.compiled)
        with self.assertRaises(TritonCompileError) as ctx:
            lazy.get()
        message = str(ctx.exception)
        self.assertIn("broken", message)
        self.assertIn("Triton Blocked IR", message)
        self.assertIn("TritonKernel broken", message)

    def test_cache_key_is_content_addressed(self):
        kernel = self._broken_kernel()
        cache = KernelCache()
        first = cache.get(kernel)
        second = cache.get(kernel)
        self.assertIs(first, second)
        self.assertEqual(KernelCache.key(kernel), KernelCache.key(kernel))
        self.assertEqual(len(cache), 1)

    def test_codegen_result_carries_the_manifest(self):
        kernel = lower_kernel(
            _pointwise_kernel(64),
            _schedule(_pointwise_kernel(64), tile=(64,)),
            source_name="pointwise",
        )
        result = generate(kernel)
        self.assertIs(result.manifest, kernel.manifest)
        self.assertIn("@triton.jit", result.source)


# ---------------------------------------------------------------------------
# Runtime wrapper
# ---------------------------------------------------------------------------


class TestWrapper(unittest.TestCase):
    def test_binds_inputs_allocates_outputs_and_returns_output(self):
        kernel = _pointwise_kernel(16)
        recorder = _Recorder(
            simulate=lambda tensors: tensors[1].copy_(tensors[0] + 1)
        )
        compiled = compile_program(kernels=[kernel], launcher=recorder)

        self.assertIsInstance(compiled, CompiledProgram)
        self.assertEqual(len(compiled.manifest.kernels), 1)
        self.assertEqual([spec.name for spec in compiled.manifest.inputs], ["x"])
        self.assertEqual([spec.name for spec in compiled.manifest.outputs], ["y"])

        x = torch.arange(16, dtype=torch.float32)
        y = compiled(x)

        self.assertEqual(y.shape, (16,))
        self.assertTrue(torch.allclose(y, x + 1))
        self.assertEqual(len(recorder.calls), 1)
        call = recorder.calls[0]
        self.assertEqual(call["grid"], (1,))
        self.assertEqual(call["scalars"], [])
        self.assertEqual(call["constexprs"], {"BLOCK": 16})
        self.assertEqual(
            [tensor.shape for tensor in call["tensors"]],
            [(16,), (16,)],
        )

    def test_rejects_out_of_class_shapes(self):
        kernel = _pointwise_kernel(16)
        compiled = compile_program(
            kernels=[kernel], launcher=_Recorder()
        )
        with self.assertRaises(ShapeClassError):
            compiled(torch.zeros(8, dtype=torch.float32))

    def test_rejects_wrong_input_count(self):
        kernel = _pointwise_kernel(16)
        compiled = compile_program(
            kernels=[kernel], launcher=_Recorder()
        )
        with self.assertRaises(WrapperError):
            compiled()

    def test_binds_constants(self):
        kernel = _constant_kernel(16)
        recorder = _Recorder(
            simulate=lambda tensors: tensors[2].copy_(
                tensors[0] + tensors[1]
            )
        )
        compiled = compile_program(
            kernels=[kernel],
            constants={"c": torch.ones(16, dtype=torch.float32)},
            launcher=recorder,
        )
        x = torch.arange(16, dtype=torch.float32)
        y = compiled(x)
        self.assertTrue(torch.allclose(y, x + 1))

    def test_missing_constant_fails_at_call_time(self):
        kernel = _constant_kernel(16)
        compiled = compile_program(
            kernels=[kernel], launcher=_Recorder()
        )
        with self.assertRaises(WrapperError):
            compiled(torch.zeros(16, dtype=torch.float32))

    def test_launches_in_fission_order_and_reuses_workspace_storage(self):
        first, second = _workspace_kernels(8)
        recorder = _Recorder()
        compiled = compile_program(
            kernels=[first, second], launcher=recorder
        )

        self.assertEqual(
            [kernel.name for kernel in compiled.manifest.kernels],
            ["first", "second"],
        )
        self.assertEqual(
            [spec.name for spec in compiled.manifest.workspaces],
            ["w1", "w2"],
        )
        compiled(torch.zeros(8, dtype=torch.float32))

        self.assertEqual(
            [call["manifest"].name for call in recorder.calls],
            ["first", "second"],
        )

        first_workspace = self._workspace_tensor(recorder.calls[0], "w1")
        second_workspace = self._workspace_tensor(recorder.calls[1], "w2")
        self.assertIs(first_workspace, second_workspace)

    def _workspace_tensor(self, call, name):
        names = [arg.name for arg in call["manifest"].tensor_args]
        return call["tensors"][names.index(name)]

    def test_workspace_reuse_requires_a_strictly_dead_interval(self):
        # w1 is last touched in kernel 1 and w2 is first written in kernel 1,
        # so they overlap and must not share storage.
        first, second = _workspace_lifetime_kernels(
            [("w1", (0, 1)), ("w2", (1, 2))]
        )
        recorder = _Recorder()
        compiled = compile_program(
            kernels=[first, second], launcher=recorder
        )
        compiled(torch.zeros(8, dtype=torch.float32))
        self.assertIsNot(
            self._workspace_tensor(recorder.calls[0], "w1"),
            self._workspace_tensor(recorder.calls[1], "w2"),
        )

    def test_workspace_reuse_tracks_the_whole_storage_lifetime(self):
        # w1 (0, 0) and w2 (1, 3) may share storage, but w3 (2, 2) must not:
        # the shared tensor is still live through kernel 3.
        kernels = _workspace_lifetime_kernels(
            [("w1", (0, 0)), ("w2", (1, 3)), ("w3", (2, 2))]
        )
        recorder = _Recorder()
        compiled = compile_program(kernels=kernels, launcher=recorder)
        compiled(torch.zeros(8, dtype=torch.float32))
        w1 = self._workspace_tensor(recorder.calls[0], "w1")
        w2 = self._workspace_tensor(recorder.calls[1], "w2")
        w3 = self._workspace_tensor(recorder.calls[2], "w3")
        self.assertIs(w1, w2)
        self.assertIsNot(w1, w3)

    def test_multiple_outputs_return_a_tuple(self):
        extent = 8
        x = Buffer("x", (extent,), torch.float32, role="input")
        y1 = Buffer("y1", (extent,), torch.float32, role="output")
        y2 = Buffer("y2", (extent,), torch.float32, role="output")
        i = Var("i")
        phase = Phase(
            "two_outputs",
            [
                Parallel(
                    [LoopVar("i", extent)],
                    [
                        Assign("v", Load(x, (i,))),
                        Store(y1, (i,), Var("v")),
                        Store(
                            y2,
                            (i,),
                            BinaryOp("mul", Var("v"), LoopConst(2.0)),
                        ),
                    ],
                )
            ],
        )
        kernel = Kernel(
            name="two_outputs",
            body=[phase],
            inputs=[x],
            outputs=[y1, y2],
        )
        recorder = _Recorder(
            simulate=lambda tensors: (
                tensors[1].copy_(tensors[0]),
                tensors[2].copy_(tensors[0] * 2),
            )
        )
        compiled = compile_program(kernels=[kernel], launcher=recorder)
        x_value = torch.arange(extent, dtype=torch.float32)
        outputs = compiled(x_value)
        self.assertIsInstance(outputs, tuple)
        self.assertEqual(len(outputs), 2)
        self.assertTrue(torch.allclose(outputs[0], x_value))
        self.assertTrue(torch.allclose(outputs[1], x_value * 2))


class TestCompileGraph(unittest.TestCase):
    def _make_relu_gm(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty(2, 3)
        out = graph.call_function(torch.relu, (x,))
        out.meta["val"] = torch.empty(2, 3)
        graph.output(out)
        return torch.fx.GraphModule(torch.nn.Module(), graph)

    def test_compile_graph_produces_a_callable_program(self):
        gm = self._make_relu_gm()
        recorder = _Recorder()
        compiled = compile_graph(
            gm,
            [torch.empty(2, 3)],
            launcher=recorder,
        )
        self.assertIsInstance(compiled, CompiledProgram)
        self.assertIs(gm._gbite_program, compiled)
        self.assertGreaterEqual(len(compiled.manifest.kernels), 1)
        self.assertIn("@triton.jit", compiled.manifest.source)

        x = torch.randn(2, 3)
        result = compiled(x)
        self.assertEqual(result.shape, (2, 3))
        self.assertGreaterEqual(len(recorder.calls), 1)

    def _make_tuple_output_gm(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty(2, 3)
        out = graph.call_function(torch.relu, (x,))
        out.meta["val"] = torch.empty(2, 3)
        graph.output((out,))
        return torch.fx.GraphModule(torch.nn.Module(), graph)

    def test_compile_graph_preserves_tuple_output_structure(self):
        # Dynamo emits ``output((x,))`` even for a single tensor.  Returning a
        # bare tensor here makes the caller index the batch dimension away.
        gm = self._make_tuple_output_gm()
        compiled = compile_graph(
            gm,
            [torch.empty(2, 3)],
            launcher=_Recorder(),
        )
        result = compiled(torch.randn(2, 3))
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].shape, (2, 3))


# ---------------------------------------------------------------------------
# GPU parity (user-run)
# ---------------------------------------------------------------------------


def _triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


@unittest.skipUnless(
    torch.cuda.is_available() and _triton_available(),
    "requires CUDA and Triton",
)
class TestGpuParity(unittest.TestCase):
    def test_pointwise_matches_torch(self):
        kernel = _pointwise_kernel(1024)
        compiled = compile_program(kernels=[kernel])
        x = torch.randn(1024, device="cuda")
        result = compiled(x)
        self.assertTrue(torch.allclose(result, x + 1, atol=1e-5))

    def test_intra_block_reduction_matches_torch(self):
        kernel = _reduction_kernel(output_extent=64, reduce_extent=1024)
        compiled = compile_program(kernels=[kernel])
        x = torch.randn(64, 1024, device="cuda")
        result = compiled(x)
        self.assertTrue(
            torch.allclose(result, x.sum(dim=1), atol=1e-4, rtol=1e-4)
        )

    def test_two_pass_reduction_matches_torch(self):
        partial, final = _two_pass_reduction_kernels(
            output_extent=64, reduce_extent=1024
        )
        compiled = compile_program(kernels=[partial, final])
        x = torch.randn(64, 1024, device="cuda")
        result = compiled(x)
        self.assertTrue(
            torch.allclose(result, x.sum(dim=1), atol=1e-4, rtol=1e-4)
        )


if __name__ == "__main__":
    unittest.main()
