"""M10 corpus: target-agnostic Block IR for pointwise and reduction kernels."""

from __future__ import annotations

import json
import re
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import torch

import gBite.block as block_api
from gBite.block import (
    CUDA_TARGET,
    BlockIR,
    BlockScheduleError,
    BlockVerifyError,
    ConfigPolicy,
    DEFAULT_CONFIG_POLICY,
    DimBridge,
    DomainAxis,
    MaskPlan,
    MaskPredicate,
    ReductionPlan,
    ReductionSpec,
    ScheduleConfig,
    SharedAllocation,
    Target,
    collect_reductions,
    cuda_target,
    enumerate_configs,
    kernel_domain,
    schedule,
    schedule_all,
    verify_block,
)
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
    Reduce,
    Store,
    Var,
)
from gBite.shape import ShapeEnv


# ---------------------------------------------------------------------------
# Corpus helpers
# ---------------------------------------------------------------------------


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
                    Assign("v", BinaryOp("add", Load(x, (i,)), Const(1.0))),
                    Store(y, (i,), Var("v")),
                ],
            )
        ],
    )
    return Kernel(name=name, body=[phase], inputs=[x], outputs=[y])


def _pointwise_kernel_2d(extent_i=8, extent_j=16, *, name="pointwise2d"):
    x = Buffer("x", (extent_i, extent_j), torch.float32, role="input")
    y = Buffer("y", (extent_i, extent_j), torch.float32, role="output")
    i, j = Var("i"), Var("j")
    phase = Phase(
        name,
        [
            Parallel(
                [LoopVar("i", extent_i), LoopVar("j", extent_j)],
                [
                    Assign(
                        "v",
                        BinaryOp("mul", Load(x, (i, j)), Const(2.0)),
                    ),
                    Store(y, (i, j), Var("v")),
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
    intra_block=False,
):
    x = Buffer("x", (output_extent, reduce_extent), torch.float32, role="input")
    partial = Buffer("partial", (output_extent,), torch.float32, role="workspace")
    y = Buffer("y", (output_extent,), torch.float32, role="output")
    i = Var("i")
    k = Var("k")
    reduction = Reduce(
        LoopVar("k", reduce_extent),
        op="sum",
        scope="block",
        value=Load(x, (i, k)),
        extent=reduce_extent,
    )
    if intra_block:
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

    partial_phase = Phase(
        f"{name}:partial",
        [
            Parallel(
                [LoopVar("i", output_extent)],
                [
                    Assign("acc", reduction),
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
    return Kernel(
        name=name,
        body=[partial_phase, final_phase],
        inputs=[x],
        outputs=[y],
        workspaces=[partial],
    )


def _fused_pointwise_reduction_kernel(output_extent=64, reduce_extent=1024):
    x = Buffer("x", (output_extent, reduce_extent), torch.float32, role="input")
    partial = Buffer("partial", (output_extent,), torch.float32, role="workspace")
    y = Buffer("y", (output_extent,), torch.float32, role="output")
    i = Var("i")
    k = Var("k")
    pointwise = Phase(
        "bias:pointwise",
        [
            Parallel(
                [LoopVar("i", output_extent)],
                [
                    Assign("b", BinaryOp("add", Load(x, (i, 0)), Const(1.0))),
                    Store(partial, (i,), Var("b")),
                ],
            )
        ],
    )
    partial_phase = Phase(
        "sum:partial",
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
                            value=Load(partial, (i,)),
                            extent=reduce_extent,
                        ),
                    ),
                    Store(partial, (i,), Var("acc")),
                ],
            )
        ],
    )
    final_phase = Phase(
        "sum:final",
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
    return Kernel(
        name="fused",
        body=[pointwise, partial_phase, final_phase],
        inputs=[x],
        outputs=[y],
        workspaces=[partial],
    )


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------


class TestTarget(unittest.TestCase):
    def test_cuda_target_is_data(self):
        target = CUDA_TARGET
        self.assertIsInstance(target, Target)
        self.assertEqual(target.name, "cuda")
        self.assertEqual(target.sm_version, (80, 0))
        self.assertEqual(target.max_warps_per_block, 32)
        self.assertTrue(target.supports(torch.float32))
        self.assertFalse(target.supports(torch.float64))

        data = target.to_dict()
        self.assertEqual(data["name"], "cuda")
        self.assertEqual(data["sm_version"], [80, 0])
        self.assertIn("torch.float32", data["supported_dtypes"])

    def test_target_is_frozen_and_validated(self):
        with self.assertRaises(FrozenInstanceError):
            CUDA_TARGET.name = "other"  # type: ignore[misc]

        custom = cuda_target((90, 0), max_threads_per_block=512)
        self.assertEqual(custom.sm_version, (90, 0))
        self.assertEqual(custom.max_threads_per_block, 512)
        self.assertEqual(custom.max_warps_per_block, 16)

        with self.assertRaises(ValueError):
            Target(max_threads_per_block=100)
        with self.assertRaises(ValueError):
            Target(warp_size=0)
        with self.assertRaises(ValueError):
            Target(max_shared_memory=-1)


# ---------------------------------------------------------------------------
# Config data and enumeration
# ---------------------------------------------------------------------------


class TestConfigEnumeration(unittest.TestCase):
    def test_enumerates_deterministic_bounded_configs(self):
        kernel = _pointwise_kernel()
        first = enumerate_configs(kernel, CUDA_TARGET)
        second = enumerate_configs(kernel, CUDA_TARGET)

        self.assertEqual(first, second)
        self.assertGreater(len(first), 0)
        self.assertLessEqual(len(first), DEFAULT_CONFIG_POLICY.max_configs)
        self.assertTrue(all(isinstance(config, ScheduleConfig) for config in first))
        self.assertEqual(first[0], ScheduleConfig(tile=(256,), num_warps=1, num_stages=1, vector_width=4))

    def test_policy_changes_the_candidate_space(self):
        kernel = _pointwise_kernel()
        policy = ConfigPolicy(
            tiles=((64,),),
            num_warps=(2,),
            num_stages=(1,),
            vector_widths=(1,),
            max_configs=4,
        )
        configs = enumerate_configs(kernel, CUDA_TARGET, policy=policy)

        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0], ScheduleConfig(tile=(64,), num_warps=2, num_stages=1, vector_width=1))

    def test_reduction_configs_reserve_shared_memory_budget(self):
        kernel = _reduction_kernel()
        configs = enumerate_configs(kernel, CUDA_TARGET)
        self.assertGreater(len(configs), 0)
        for config in configs:
            threads = config.num_warps * CUDA_TARGET.warp_size
            estimate = threads * 4
            if config.num_stages > 1:
                estimate += config.tile_elems * 4
            self.assertLessEqual(estimate, CUDA_TARGET.max_shared_memory)

    def test_reduction_configs_bound_materialized_lanes(self):
        kernel = _reduction_kernel(output_extent=64, reduce_extent=1024)
        configs = enumerate_configs(kernel, CUDA_TARGET)

        self.assertGreater(len(configs), 0)
        for config in configs:
            lanes = config.tile_elems * 1024
            threads = config.num_warps * CUDA_TARGET.warp_size
            self.assertLessEqual(lanes, DEFAULT_CONFIG_POLICY.max_reduction_lanes)
            self.assertLessEqual(
                lanes,
                threads * DEFAULT_CONFIG_POLICY.reduction_lanes_per_thread,
            )

    def test_schedule_uses_config_data_not_hard_coded_tiles(self):
        kernel = _pointwise_kernel(extent=1024)
        config = ScheduleConfig(tile=(128,), num_warps=2, num_stages=1, vector_width=2)
        block = schedule(kernel, CUDA_TARGET, config=config)

        self.assertIs(block.config, config)
        self.assertEqual(block.tile, (128,))
        self.assertEqual(block.warps, 2)
        self.assertEqual(block.threads, 64)
        self.assertEqual(block.grid, (8,))
        block.verify()

    def test_illegal_config_is_rejected(self):
        kernel = _pointwise_kernel()
        config = ScheduleConfig(tile=(128,), num_warps=64, num_stages=1, vector_width=1)
        with self.assertRaises(BlockScheduleError):
            schedule(kernel, CUDA_TARGET, config=config)

    def test_schedule_rejects_non_kernel(self):
        with self.assertRaises(BlockScheduleError):
            schedule("not a kernel")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Pointwise scheduling
# ---------------------------------------------------------------------------


class TestPointwiseSchedule(unittest.TestCase):
    def test_static_pointwise_schedule(self):
        kernel = _pointwise_kernel(extent=1024)
        block = schedule(kernel, CUDA_TARGET)

        self.assertIsInstance(block, BlockIR)
        self.assertEqual(block.kernel, "pointwise")
        self.assertEqual(block.domain, (DomainAxis("i", 1024),))
        self.assertEqual(block.extent, 1024)
        self.assertEqual(block.tile, (256,))
        self.assertEqual(block.grid, (4,))
        self.assertEqual(block.warps, 1)
        self.assertEqual(block.threads, 32)
        self.assertEqual(block.warp_size, 32)
        self.assertEqual(block.layout, (0,))
        self.assertEqual(block.vector_width, 4)
        self.assertEqual(block.reduction.kind, "none")
        self.assertFalse(block.mask.needed)
        self.assertEqual(block.shared_memory, ())
        self.assertEqual(block.staging, ())
        self.assertEqual(block.elements_per_thread, 8)
        self.assertTrue(block.attrs["flattened"])

    def test_pointwise_schedule_is_printable_and_serializable(self):
        kernel = _pointwise_kernel(extent=1024)
        block = schedule(kernel, CUDA_TARGET)
        text = block.print()

        self.assertIn("BlockIR kernel='pointwise'", text)
        self.assertIn("tile: (256,)", text)
        self.assertIn("reduction: none", text)
        self.assertNotIn("tl.", text)
        self.assertEqual(text, block.print())
        self.assertEqual(str(block), text)

        data = block.to_dict()
        self.assertEqual(data["kernel"], "pointwise")
        self.assertEqual(data["tile"], [256])
        self.assertEqual(data["mask"]["needed"], False)
        self.assertEqual(data["reduction"]["kind"], "none")

        decoded = json.loads(block.to_json())
        self.assertEqual(decoded["kernel"], "pointwise")
        self.assertEqual(decoded["grid"], [4])

    def test_schedule_all_preserves_launch_order(self):
        kernels = [_pointwise_kernel(extent=1024, name="first"), _pointwise_kernel(extent=512, name="second")]
        blocks = schedule_all(kernels, CUDA_TARGET)
        self.assertEqual([block.kernel for block in blocks], ["first", "second"])

    def test_domain_discovery_uses_outermost_parallel(self):
        kernel = _pointwise_kernel(extent=1024)
        domain = kernel_domain(kernel)
        self.assertEqual([(var.name, var.extent) for var in domain], [("i", 1024)])

    def test_two_dimensional_per_axis_tile(self):
        kernel = _pointwise_kernel_2d(8, 16)
        config = ScheduleConfig(tile=(4, 8), num_warps=1, num_stages=1, vector_width=4)
        block = schedule(kernel, CUDA_TARGET, config=config)

        self.assertEqual(block.domain, (DomainAxis("i", 8), DomainAxis("j", 16)))
        self.assertEqual(block.extent, 128)
        self.assertEqual(block.tile, (4, 8))
        self.assertEqual(block.grid, (2, 2))
        self.assertEqual(block.layout, (0, 1))
        self.assertEqual(block.vector_width, 4)
        self.assertFalse(block.mask.needed)
        self.assertFalse(block.attrs["flattened"])
        block.verify()

    def test_two_dimensional_flattened_tile(self):
        kernel = _pointwise_kernel_2d(8, 16)
        config = ScheduleConfig(tile=(256,), num_warps=1, num_stages=1, vector_width=4)
        block = schedule(kernel, CUDA_TARGET, config=config)

        self.assertEqual(block.tile, (128,))
        self.assertEqual(block.grid, (1,))
        self.assertEqual(block.layout, (0, 1))
        self.assertFalse(block.mask.needed)
        self.assertTrue(block.attrs["flattened"])
        block.verify()

    def test_per_axis_masks_name_each_axis(self):
        kernel = _pointwise_kernel_2d(10, 15)
        config = ScheduleConfig(tile=(4, 8), num_warps=1, num_stages=1, vector_width=1)
        block = schedule(kernel, CUDA_TARGET, config=config)

        self.assertEqual(block.grid, (3, 2))
        self.assertTrue(block.mask.needed)
        self.assertEqual(
            [
                (predicate.program_axis, predicate.tile, predicate.bound, predicate.axis)
                for predicate in block.mask.predicates
            ],
            [(0, 4, 10, 0), (1, 8, 15, 1)],
        )
        block.verify()


# ---------------------------------------------------------------------------
# Masks and symbolic extents
# ---------------------------------------------------------------------------


class TestMasks(unittest.TestCase):
    def test_static_indivisible_extent_emits_mask(self):
        block = schedule(_pointwise_kernel(extent=1000), CUDA_TARGET)

        self.assertEqual(block.tile, (256,))
        self.assertEqual(block.grid, (4,))
        self.assertTrue(block.mask.needed)
        self.assertEqual(len(block.mask.predicates), 1)
        predicate = block.mask.predicates[0]
        self.assertEqual(predicate.program_axis, 0)
        self.assertEqual(predicate.tile, 256)
        self.assertEqual(predicate.bound, 1000)
        self.assertIn("1000", block.mask.text())

    def test_static_divisible_extent_elides_mask(self):
        block = schedule(_pointwise_kernel(extent=1024), CUDA_TARGET)
        self.assertFalse(block.mask.needed)
        self.assertEqual(block.mask.predicates, ())
        self.assertIn("divisible", block.mask.reason)

    def test_symbolic_extent_emits_mask_without_proof(self):
        env = ShapeEnv()
        n = env.symbol("n")
        block = schedule(_pointwise_kernel(extent=Var("n")), CUDA_TARGET, env)

        self.assertTrue(block.mask.needed)
        self.assertEqual(block.mask.predicates[0].bound, n)
        self.assertIn("n", block.mask.text())
        self.assertEqual(block.vector_width, 1)

    def test_symbolic_divisibility_proof_elides_mask(self):
        env = ShapeEnv()
        n = env.symbol("n")
        env.divisible(n, 256)
        block = schedule(_pointwise_kernel(extent=Var("n")), CUDA_TARGET, env)

        self.assertFalse(block.mask.needed)
        self.assertEqual(block.vector_width, 4)
        self.assertIn("divisible", block.mask.reason)
        block.verify()

    def test_symbolic_vector_alignment_requires_its_own_proof(self):
        env = ShapeEnv()
        n = env.symbol("n")
        env.divisible(n, 4)
        block = schedule(_pointwise_kernel(extent=Var("n")), CUDA_TARGET, env)

        # The tile does not divide n, so the boundary mask stays; the vector
        # width is still legal because n is provably 4-aligned.
        self.assertTrue(block.mask.needed)
        self.assertEqual(block.vector_width, 4)

    def test_dim_bridge_reuses_named_symbols(self):
        env = ShapeEnv()
        n = env.symbol("n")
        bridge = DimBridge(env)
        self.assertIs(bridge.to_dim(Var("n")), n)
        self.assertIs(bridge.symbol("n"), n)
        self.assertTrue(bridge.is_divisible(256, 256))
        self.assertEqual(bridge.ceil_div(1000, 256), 4)


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------


class TestReductionSchedule(unittest.TestCase):
    def test_two_phase_reduction_schedule(self):
        kernel = _reduction_kernel(output_extent=64, reduce_extent=1024)
        reductions = collect_reductions(kernel.body)
        self.assertEqual(len(reductions), 1)

        block = schedule(kernel, CUDA_TARGET)

        self.assertEqual(block.domain, (DomainAxis("i", 64),))
        self.assertEqual(block.extent, 64)
        # The default policy bounds the materialized reduction lanes, so the
        # 64-row output tile is split across programs instead of forcing a
        # 64x1024 block into one launch.
        self.assertLessEqual(
            block.tile[0] * 1024, DEFAULT_CONFIG_POLICY.max_reduction_lanes
        )
        self.assertEqual(
            block.grid, ((64 + block.tile[0] - 1) // block.tile[0],)
        )
        self.assertEqual(block.reduction.kind, "two_pass")
        self.assertEqual(block.reduction.phase, "partial")
        self.assertEqual(len(block.reduction.specs), 1)

        spec = block.reduction.specs[0]
        self.assertEqual(spec.op, "sum")
        self.assertEqual(spec.axes, ("k",))
        self.assertEqual(spec.extent, 1024)
        self.assertEqual(spec.scope, "block")
        self.assertEqual(block.reduction.reduce_extent, 1024)

        self.assertEqual(len(block.shared_memory), 1)
        allocation = block.shared_memory[0]
        self.assertEqual(allocation.purpose, "reduction")
        self.assertEqual(allocation.shape, (block.threads,))
        self.assertEqual(allocation.bytes, block.threads * 4)
        block.verify()

    def test_final_reduction_phase_is_marked(self):
        kernel = _reduction_kernel(output_extent=64, reduce_extent=1024)
        final_only = Kernel(
            name="reduce-final",
            body=[kernel.body[1]],
            inputs=[kernel.inputs[0]],
            outputs=kernel.outputs,
            workspaces=kernel.workspaces,
        )
        block = schedule(final_only, CUDA_TARGET)

        self.assertEqual(block.reduction.kind, "two_pass")
        self.assertEqual(block.reduction.phase, "final")
        self.assertEqual(block.reduction.specs, ())

    def test_intra_block_reduction_schedule(self):
        kernel = _reduction_kernel(output_extent=64, reduce_extent=1024, intra_block=True)
        block = schedule(kernel, CUDA_TARGET)

        self.assertEqual(block.reduction.kind, "intra_block")
        self.assertEqual(block.reduction.phase, "single")
        self.assertEqual(block.reduction.specs[0].scope, "block")
        block.verify()

    def test_fused_pointwise_reduction_schedule(self):
        kernel = _fused_pointwise_reduction_kernel()
        block = schedule(kernel, CUDA_TARGET)

        self.assertEqual(block.kernel, "fused")
        self.assertEqual(block.attrs["domain_rank"], 1)
        self.assertEqual(block.reduction.kind, "two_pass")
        self.assertEqual(block.reduction.phase, "partial")
        self.assertEqual(block.reduction.specs[0].extent, 1024)
        block.verify()

    def test_reduction_with_staging_models_shared_memory(self):
        kernel = _reduction_kernel()
        config = ScheduleConfig(tile=(64,), num_warps=2, num_stages=2, vector_width=4)
        block = schedule(kernel, CUDA_TARGET, config=config)

        purposes = {allocation.purpose for allocation in block.shared_memory}
        self.assertEqual(purposes, {"reduction", "staging"})
        self.assertEqual(len(block.staging), 1)
        self.assertEqual(block.staging[0].kind, "pipeline")
        self.assertEqual(block.staging[0].stages, 2)
        self.assertLessEqual(block.shared_bytes, CUDA_TARGET.max_shared_memory)
        block.verify()


# ---------------------------------------------------------------------------
# Verifier invariants
# ---------------------------------------------------------------------------


class TestVerifier(unittest.TestCase):
    def _block(self):
        return schedule(_pointwise_kernel(extent=1024), CUDA_TARGET)

    def test_verifier_rejects_bad_thread_count(self):
        block = replace(self._block(), threads=33)
        with self.assertRaises(BlockVerifyError):
            verify_block(block)

    def test_verifier_rejects_bad_layout(self):
        block = replace(self._block(), layout=(1,))
        with self.assertRaises(BlockVerifyError):
            verify_block(block)

    def test_verifier_rejects_mask_inconsistency(self):
        block = replace(self._block(), mask=MaskPlan(needed=True, predicates=()))
        with self.assertRaises(BlockVerifyError):
            verify_block(block)

    def test_verifier_rejects_inconsistent_reduction_scope(self):
        spec = ReductionSpec(op="sum", axes=("k",), extent=1024, scope="grid")
        reduction = ReductionPlan(kind="intra_block", phase="single", specs=(spec,))
        block = replace(self._block(), reduction=reduction)
        with self.assertRaises(BlockVerifyError):
            verify_block(block)

    def test_verifier_rejects_shared_memory_over_budget(self):
        allocation = SharedAllocation(
            name="too_big",
            shape=(1,),
            dtype=torch.float32,
            purpose="staging",
            bytes=CUDA_TARGET.max_shared_memory + 1,
        )
        block = replace(self._block(), shared_memory=(allocation,))
        with self.assertRaises(BlockVerifyError):
            verify_block(block)

    def test_verifier_rejects_non_block(self):
        with self.assertRaises(BlockVerifyError):
            verify_block(object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Target-agnostic invariant
# ---------------------------------------------------------------------------


class TestNoTriton(unittest.TestCase):
    def test_block_package_has_no_triton_import(self):
        package = Path(block_api.__file__).resolve().parent
        pattern = re.compile(r"(?m)^\s*(?:from|import)\s+triton\b")
        for source in package.glob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertIsNone(
                pattern.search(text),
                f"{source.name} imports Triton",
            )

    def test_block_ir_has_no_triton_syntax(self):
        block = schedule(_reduction_kernel(), CUDA_TARGET)
        self.assertNotIn("tl.", block.print())
        self.assertFalse(hasattr(block, "triton"))
        self.assertNotIn("tl.", block.to_json())


if __name__ == "__main__":
    unittest.main()
