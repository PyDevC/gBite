"""Build Block IR from a Loop IR kernel.

The scheduler is deliberately small and deterministic.  It reads the kernel's
launch domain and reductions, then applies a :class:`ScheduleConfig` chosen
from the legal config space.  All tile/warp/stage/vector choices are data in
that config; the only hard-coded behaviour here is how a chosen config maps to
grid extents, masks, and shared-memory allocations.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch

from gBite.ir.loop import Kernel, LoopVar

from .analysis import (
    ContractionInfo,
    DimBridge,
    collect_reductions,
    dim_data,
    dim_text,
    dtype_size,
    find_contraction,
    kernel_domain,
    kernel_element_bytes,
    kernel_output_dtype,
    kernel_phase_names,
)
from .config import ScheduleConfig, enumerate_configs
from .ir import (
    BlockIR,
    BlockVerifyError,
    DomainAxis,
    MaskPlan,
    MaskPredicate,
    ReductionPlan,
    ReductionSpec,
    SharedAllocation,
    StagingOp,
    verify_block,
)
from .target import CUDA_TARGET, Target


class BlockScheduleError(RuntimeError):
    """No legal Block IR schedule exists for a kernel/config pair."""


def _product(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def _mask_plan(
    bridge: DimBridge,
    extents: tuple[Any, ...],
    extent: Any,
    tile: tuple[int, ...],
    per_axis: bool,
) -> MaskPlan:
    predicates: list[MaskPredicate] = []
    reasons: list[str] = []
    if per_axis:
        for axis, (axis_extent, axis_tile) in enumerate(zip(extents, tile)):
            if axis_tile <= 1:
                continue
            if bridge.is_divisible(axis_extent, axis_tile):
                continue
            predicates.append(
                MaskPredicate(
                    program_axis=axis,
                    tile=axis_tile,
                    bound=axis_extent,
                    axis=axis,
                )
            )
            reasons.append(
                f"extent {dim_text(axis_extent)} is not proven divisible "
                f"by tile {axis_tile}"
            )
    else:
        flat_tile = tile[0]
        if flat_tile > 1 and not bridge.is_divisible(extent, flat_tile):
            predicates.append(
                MaskPredicate(
                    program_axis=0,
                    tile=flat_tile,
                    bound=extent,
                    axis=0,
                )
            )
            reasons.append(
                f"extent {dim_text(extent)} is not proven divisible "
                f"by tile {flat_tile}"
            )
    if predicates:
        return MaskPlan(
            needed=True,
            predicates=tuple(predicates),
            reason="; ".join(reasons),
        )
    if not per_axis and tile[0] == 1:
        reason = "tile 1 covers every element"
    else:
        reason = "all extents are divisible by their tiles"
    return MaskPlan(needed=False, predicates=(), reason=reason)


def _reduction_plan(
    bridge: DimBridge,
    reductions: tuple[Any, ...],
    phase_names: tuple[str, ...],
    output_extent: Any,
) -> ReductionPlan:
    if not reductions:
        if any(name.endswith(":final") for name in phase_names):
            return ReductionPlan(
                kind="two_pass",
                phase="final",
                output_extent=output_extent,
            )
        return ReductionPlan(
            kind="none",
            phase="single",
            output_extent=output_extent,
        )

    specs: list[ReductionSpec] = []
    for reduction in reductions:
        axes = tuple(
            axis.name if isinstance(axis, LoopVar) else str(axis)
            for axis in reduction.axes
        )
        reduce_extents: list[Any] = []
        if reduction.extent is not None:
            raw = reduction.extent
            items = raw if isinstance(raw, (tuple, list)) else (raw,)
            reduce_extents.extend(bridge.to_dim(item) for item in items)
        else:
            for axis in reduction.axes:
                if isinstance(axis, LoopVar) and axis.extent is not None:
                    reduce_extents.append(bridge.to_dim(axis.extent))
        reduce_extent = (
            bridge.product(reduce_extents) if reduce_extents else 1
        )
        specs.append(
            ReductionSpec(
                op=reduction.op,
                axes=axes,
                extent=reduce_extent,
                scope=reduction.scope,
            )
        )

    if any(name.endswith(":partial") for name in phase_names):
        kind, phase = "two_pass", "partial"
    elif any(name.endswith(":final") for name in phase_names):
        kind, phase = "two_pass", "final"
    elif all(reduction.scope == "block" for reduction in reductions):
        kind, phase = "intra_block", "single"
    else:
        kind, phase = "two_pass", "partial"

    return ReductionPlan(
        kind=kind,
        phase=phase,
        specs=tuple(specs),
        output_extent=output_extent,
        reduce_extent=specs[0].extent if specs else None,
    )


def _contraction_attrs(
    contraction: ContractionInfo,
    domain: tuple[LoopVar, ...],
    grid: tuple[Any, ...],
) -> dict[str, Any]:
    """Describe the dot launch grid for the Triton lowerer.

    ``grid`` is the per-domain-axis grid required by :class:`BlockIR`; the
    Triton launch grid flattens leading batch axes because Triton grids have at
    most three dimensions.  ``grid_map`` records which domain axes each launch
    axis covers so the lowerer can decode program ids.
    """

    rank = len(domain)
    batch_axes = tuple(range(max(0, rank - 2)))
    if not batch_axes:
        launch_grid: tuple[Any, ...] = (grid[rank - 2], grid[rank - 1])
        grid_map: tuple[tuple[int, ...], ...] = (
            (rank - 2,),
            (rank - 1,),
        )
    else:
        batch_grid = tuple(grid[index] for index in batch_axes)
        launch_grid = (
            _product(batch_grid),
            grid[rank - 2],
            grid[rank - 1],
        )
        grid_map = (batch_axes, (rank - 2,), (rank - 1,))
    return {
        "matmul": True,
        "contraction": {
            "m_axis": contraction.m_axis,
            "n_axis": contraction.n_axis,
            "k_axis": contraction.k_axis,
            "m_extent": dim_data(contraction.m_extent),
            "n_extent": dim_data(contraction.n_extent),
            "k_extent": dim_data(contraction.k_extent),
            "left": contraction.left.buffer_name,
            "right": contraction.right.buffer_name,
        },
        "launch_grid": launch_grid,
        "grid_map": grid_map,
    }


def _build_block(
    kernel: Kernel,
    target: Target,
    bridge: DimBridge,
    domain: tuple[LoopVar, ...],
    extents: tuple[Any, ...],
    extent: Any,
    config: ScheduleConfig,
) -> BlockIR:
    rank = len(domain)
    requested_tile = tuple(config.tile)
    contraction = find_contraction(kernel)

    if rank == 0:
        per_axis = False
        tile = (1,)
        tile_elems = 1
    elif rank > 1 and len(requested_tile) == rank:
        per_axis = True
        tile = requested_tile
        tile_elems = _product(tile)
    else:
        per_axis = False
        tile_elems = _product(requested_tile)
        tile = (tile_elems,)

    if per_axis:
        tile = tuple(
            min(axis_tile, axis_extent)
            if isinstance(axis_extent, int) and axis_extent > 0
            else axis_tile
            for axis_tile, axis_extent in zip(tile, extents)
        )
        tile_elems = _product(tile)
    elif isinstance(extent, int) and extent > 0:
        tile_elems = min(tile_elems, extent)
        tile = (tile_elems,)

    if per_axis:
        grid = tuple(
            bridge.ceil_div(axis_extent, axis_tile)
            for axis_extent, axis_tile in zip(extents, tile)
        )
    else:
        grid = (bridge.ceil_div(extent, tile_elems),)

    mask = _mask_plan(bridge, extents, extent, tile, per_axis)

    vector_width = config.vector_width
    if tile_elems % vector_width:
        vector_width = 1
    innermost = extents[-1] if extents else extent
    if vector_width > 1 and not bridge.is_divisible(innermost, vector_width):
        vector_width = 1

    reductions = collect_reductions(kernel.body)
    if contraction is not None:
        # The contraction is realized by ``tl.dot``; it is not a generic block
        # reduction and must not seed the reduction plan.
        reductions = tuple(
            reduction
            for reduction in reductions
            if reduction is not contraction.reduce
        )
    phase_names = kernel_phase_names(kernel)
    reduction = _reduction_plan(bridge, reductions, phase_names, extent)

    warps = config.num_warps
    threads = warps * target.warp_size
    if threads <= 0 or threads > target.max_threads_per_block:
        raise BlockScheduleError(
            f"{warps} warps require {threads} threads, over the target "
            f"limit {target.max_threads_per_block}"
        )

    shared_memory: list[SharedAllocation] = []
    staging: list[StagingOp] = []
    if reduction.kind != "none" and reduction.specs:
        dtype = kernel_output_dtype(kernel) or torch.float32
        shared_memory.append(
            SharedAllocation(
                name=f"{kernel.name}.reduce",
                shape=(threads,),
                dtype=dtype,
                purpose="reduction",
                bytes=threads * dtype_size(dtype),
            )
        )
    if config.num_stages > 1:
        dtype = kernel_output_dtype(kernel) or torch.float32
        shared_memory.append(
            SharedAllocation(
                name=f"{kernel.name}.stage",
                shape=(tile_elems,),
                dtype=dtype,
                purpose="staging",
                bytes=tile_elems * dtype_size(dtype),
            )
        )
        staging.append(
            StagingOp(
                kind="pipeline",
                source="global",
                destination="shared",
                stages=config.num_stages,
            )
        )

    if config.layout is not None:
        layout = tuple(config.layout)
        if len(layout) != rank:
            raise BlockScheduleError(
                f"Config layout rank {len(layout)} does not match domain "
                f"rank {rank}"
            )
    else:
        layout = tuple(range(rank))

    axes = tuple(
        DomainAxis(loop_var.name, axis_extent)
        for loop_var, axis_extent in zip(domain, extents)
    )
    configured_tile_elems = _product(requested_tile)
    attrs = {
        "flattened": not per_axis,
        "elements_per_thread": (tile_elems + threads - 1) // threads,
        "vector_alignment": vector_width,
        "tile_clamped": (
            tile_elems != configured_tile_elems
            or (per_axis and tuple(tile) != requested_tile)
        ),
        "domain_rank": rank,
    }
    if contraction is not None:
        attrs.update(_contraction_attrs(contraction, domain, grid))

    return BlockIR(
        kernel=kernel.name,
        target=target,
        domain=axes,
        extent=extent,
        grid=grid,
        tile=tile,
        threads=threads,
        warps=warps,
        warp_size=target.warp_size,
        layout=layout,
        vector_width=vector_width,
        mask=mask,
        reduction=reduction,
        shared_memory=tuple(shared_memory),
        staging=tuple(staging),
        config=config,
        attrs=attrs,
    )


def schedule(
    kernel: Kernel,
    target: Target | None = None,
    shape_env: Any = None,
    *,
    config: ScheduleConfig | None = None,
    policy: Any = None,
) -> BlockIR:
    """Return a verified Block IR schedule for ``kernel``.

    If ``config`` is omitted, the first legal config from
    :func:`enumerate_configs` is used.  Configs that violate a target limit
    are skipped and the next candidate is tried.
    """

    if not isinstance(kernel, Kernel):
        raise BlockScheduleError(
            f"schedule() expects a Kernel, got {type(kernel).__name__}"
        )
    target = target if target is not None else CUDA_TARGET
    bridge = DimBridge(shape_env)
    domain = kernel_domain(kernel)
    extents = tuple(
        bridge.to_dim(loop_var.extent)
        if loop_var.extent is not None
        else bridge.symbol(loop_var.name)
        for loop_var in domain
    )
    extent = bridge.product(extents) if extents else 1

    if config is not None:
        candidates = (config,)
    else:
        candidates = enumerate_configs(
            kernel,
            target,
            shape_env,
            policy=policy,
            element_bytes=kernel_element_bytes(kernel),
        )
        if not candidates:
            reductions = collect_reductions(kernel.body)
            summary = ", ".join(
                f"{reduction.op}:{reduction.extent!r}"
                for reduction in reductions
            )
            raise BlockScheduleError(
                f"No legal config for kernel {kernel.name!r} on target "
                f"{target.name!r} (domain={[dim_text(dim) for dim in extents]}, "
                f"reductions=[{summary}], phases={list(kernel_phase_names(kernel))})"
            )

    failures: list[str] = []
    for candidate in candidates:
        try:
            block = _build_block(
                kernel,
                target,
                bridge,
                domain,
                extents,
                extent,
                candidate,
            )
            verify_block(block)
        except (BlockVerifyError, BlockScheduleError) as exc:
            failures.append(f"{candidate}: {exc}")
            continue
        return block

    detail = "; ".join(failures[:4])
    if len(failures) > 4:
        detail += f"; ... ({len(failures)} candidates rejected)"
    raise BlockScheduleError(
        f"No legal Block IR schedule for kernel {kernel.name!r}: {detail}"
    )


def schedule_all(
    kernels: Iterable[Kernel],
    target: Target | None = None,
    shape_env: Any = None,
    *,
    policy: Any = None,
) -> tuple[BlockIR, ...]:
    """Schedule every kernel in launch order."""

    return tuple(
        schedule(kernel, target, shape_env, policy=policy) for kernel in kernels
    )


__all__ = ["BlockScheduleError", "schedule", "schedule_all"]
