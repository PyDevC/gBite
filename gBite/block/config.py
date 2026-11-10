"""Schedule configuration data and legal-config enumeration.

Block IR never hard-codes a tile, warp count, stage count, or vector width.
The scheduler consumes :class:`ScheduleConfig` records produced here.  A
different policy is a different data value, not a different code path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .analysis import (
    collect_reductions,
    find_contraction,
    kernel_element_bytes,
    kernel_rank,
)
from .target import CUDA_TARGET, Target


def _product(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _reduction_lanes(reductions: Iterable[Any]) -> int | None:
    """Total padded lane count materialized by the kernel's reductions.

    The Triton lowerer gives each reduction axis its own block dimension padded
    to a power of two, so one reduction materializes the product of its
    per-axis padded extents.  A kernel may contain several *independent*
    reductions (for example LayerNorm's explicit mean and the mean inside its
    std decomposition); they are summed because their results can be live at
    the same time.  Non-concrete extents are reported as ``None``; the
    scheduler then leaves the candidate space alone.
    """

    total = 0
    found = False
    for reduction in reductions:
        raw = getattr(reduction, "extent", None)
        if raw is None:
            items: tuple[Any, ...] = tuple(
                axis.extent
                for axis in getattr(reduction, "axes", ())
                if getattr(axis, "extent", None) is not None
            )
        elif isinstance(raw, (tuple, list)):
            items = tuple(raw)
        else:
            items = (raw,)
        if not items:
            return None
        lanes = 1
        for item in items:
            if (
                not isinstance(item, int)
                or isinstance(item, bool)
                or item <= 0
            ):
                return None
            lanes *= _next_power_of_two(item)
        total += lanes
        found = True
    return total if found else None


@dataclass(frozen=True)
class ScheduleConfig:
    """One candidate schedule: data only, never code."""

    tile: tuple[int, ...] = (256,)
    num_warps: int = 1
    num_stages: int = 1
    vector_width: int = 4
    layout: tuple[int, ...] | None = None
    block_k: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tile", tuple(int(value) for value in self.tile))
        if not self.tile:
            raise ValueError("ScheduleConfig.tile must not be empty")
        if any(value <= 0 for value in self.tile):
            raise ValueError(f"Tile sizes must be positive, got {self.tile!r}")
        if self.num_warps <= 0:
            raise ValueError("num_warps must be positive")
        if self.num_stages <= 0:
            raise ValueError("num_stages must be positive")
        if not _is_power_of_two(self.vector_width):
            raise ValueError(
                f"vector_width must be a power of two, got {self.vector_width!r}"
            )
        if self.layout is not None:
            object.__setattr__(
                self, "layout", tuple(int(value) for value in self.layout)
            )
        if self.block_k is not None:
            object.__setattr__(self, "block_k", int(self.block_k))
            if self.block_k <= 0:
                raise ValueError(
                    f"block_k must be positive, got {self.block_k!r}"
                )

    @property
    def tile_elems(self) -> int:
        return _product(self.tile)

    def key(self) -> tuple[Any, ...]:
        return (
            self.tile,
            self.num_warps,
            self.num_stages,
            self.vector_width,
            self.layout,
            self.block_k,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile": list(self.tile),
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "vector_width": self.vector_width,
            "layout": None if self.layout is None else list(self.layout),
            "block_k": self.block_k,
        }


@dataclass(frozen=True)
class ConfigPolicy:
    """A deterministic, bounded candidate space."""

    tiles: tuple[tuple[int, ...], ...] = (
        (256,),
        (128,),
        (64,),
        (512,),
        (32,),
        (1024,),
        # Small flattened tiles let a block reduction stay inside a register
        # budget: the output tile is multiplied by the padded reduction lanes.
        (16,),
        (8,),
        (4,),
        (2,),
        (1,),
    )
    num_warps: tuple[int, ...] = (1, 2, 4, 8)
    num_stages: tuple[int, ...] = (1, 2)
    vector_widths: tuple[int, ...] = (4, 2, 1)
    max_configs: int = 64

    # Block-reduction candidates materialize ``tile_elems * padded_reduction``
    # lanes per program.  Both limits are data: a different target or policy
    # can widen them without touching the scheduler or the lowerer.
    max_reduction_lanes: int = 8192
    reduction_lanes_per_thread: int = 32

    # Matmul candidates.  These are data too: a different policy can pick a
    # different tile/K/warp space without touching the scheduler.
    matmul_tiles: tuple[tuple[int, int], ...] = (
        (32, 32),
        (64, 64),
        (32, 64),
        (64, 32),
        (16, 16),
    )
    matmul_block_k: tuple[int, ...] = (32, 64, 16)
    matmul_warps: tuple[int, ...] = (4, 2, 8)
    matmul_stages: tuple[int, ...] = (1, 2)
    min_dot_extent: int = 16

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "tiles", tuple(tuple(tile) for tile in self.tiles)
        )
        object.__setattr__(
            self,
            "matmul_tiles",
            tuple(tuple(int(value) for value in tile) for tile in self.matmul_tiles),
        )
        if not self.tiles:
            raise ValueError("ConfigPolicy.tiles must not be empty")
        if not self.matmul_tiles:
            raise ValueError("ConfigPolicy.matmul_tiles must not be empty")
        if self.max_configs <= 0:
            raise ValueError("max_configs must be positive")
        if self.min_dot_extent < 1:
            raise ValueError("min_dot_extent must be positive")
        if self.max_reduction_lanes < 1:
            raise ValueError("max_reduction_lanes must be positive")
        if self.reduction_lanes_per_thread < 1:
            raise ValueError("reduction_lanes_per_thread must be positive")


DEFAULT_CONFIG_POLICY = ConfigPolicy()


def _shared_estimate(
    tile_elems: int,
    threads: int,
    num_stages: int,
    is_reduction: bool,
    element_bytes: int,
) -> int:
    """Conservative shared-memory estimate for a candidate config."""

    total = 0
    if is_reduction:
        total += threads * element_bytes
    if num_stages > 1:
        total += tile_elems * element_bytes
    return total


def _enumerate_matmul_configs(
    rank: int,
    m_extent: int,
    n_extent: int,
    k_extent: int,
    target: Target,
    policy: ConfigPolicy,
    element_bytes: int,
) -> tuple[ScheduleConfig, ...]:
    """Enumerate dot-friendly configs for one contraction kernel."""

    batch_rank = rank - 2
    if batch_rank < 0:
        return ()
    configs: list[ScheduleConfig] = []
    seen: set[tuple[Any, ...]] = set()
    for block_m, block_n in policy.matmul_tiles:
        for block_k in policy.matmul_block_k:
            # The dot tile must be large enough for ``tl.dot`` and it must not
            # exceed the concrete contraction extents.
            if min(block_m, block_n, block_k) < policy.min_dot_extent:
                continue
            if block_m > m_extent or block_n > n_extent or block_k > k_extent:
                continue
            tile = (1,) * batch_rank + (block_m, block_n)
            tile_elems = _product(tile)
            for warps in policy.matmul_warps:
                threads = warps * target.warp_size
                if threads <= 0 or threads > target.max_threads_per_block:
                    continue
                for stages in policy.matmul_stages:
                    estimate = (
                        block_m * block_k + block_k * block_n
                    ) * element_bytes
                    if stages > 1:
                        estimate *= stages
                    if estimate > target.max_shared_memory:
                        continue
                    config = ScheduleConfig(
                        tile=tile,
                        num_warps=warps,
                        num_stages=stages,
                        vector_width=1,
                        block_k=block_k,
                    )
                    key = config.key()
                    if key in seen:
                        continue
                    seen.add(key)
                    configs.append(config)
                    if len(configs) >= policy.max_configs:
                        return tuple(configs)
    return tuple(configs)


def enumerate_configs(
    kernel: Any,
    target: Target | None = None,
    shape_env: Any = None,
    *,
    policy: ConfigPolicy | None = None,
    element_bytes: int | None = None,
) -> tuple[ScheduleConfig, ...]:
    """Enumerate legal configs in a deterministic order.

    ``shape_env`` is accepted for interface symmetry and future
    divisibility-aware pruning; tile legality here depends only on the target
    limits and the kernel's rank.
    """

    del shape_env  # reserved for future shape-aware pruning
    target = target if target is not None else CUDA_TARGET
    policy = policy if policy is not None else DEFAULT_CONFIG_POLICY
    rank = kernel_rank(kernel)
    reductions = collect_reductions(kernel.body)
    is_reduction = bool(reductions)
    if element_bytes is None:
        element_bytes = kernel_element_bytes(kernel)

    contraction = find_contraction(kernel)
    if contraction is not None:
        extents = (
            contraction.m_extent,
            contraction.n_extent,
            contraction.k_extent,
        )
        if all(
            isinstance(extent, int)
            and not isinstance(extent, bool)
            and extent >= policy.min_dot_extent
            for extent in extents
        ):
            matmul = _enumerate_matmul_configs(
                rank,
                int(extents[0]),
                int(extents[1]),
                int(extents[2]),
                target,
                policy,
                element_bytes,
            )
            if matmul:
                return matmul

    reduction_lanes = _reduction_lanes(reductions) if is_reduction else None

    def collect(
        enforce_lane_budget: bool,
        tiles: tuple[tuple[int, ...], ...],
        warps_order: tuple[int, ...],
    ) -> list[ScheduleConfig]:
        configs: list[ScheduleConfig] = []
        seen: set[tuple[Any, ...]] = set()
        for tile in tiles:
            if rank == 0:
                if len(tile) != 1:
                    continue
            elif len(tile) not in (1, rank):
                continue
            tile_elems = _product(tile)
            lanes = (
                tile_elems * reduction_lanes
                if reduction_lanes is not None
                else None
            )
            if (
                enforce_lane_budget
                and lanes is not None
                and lanes > policy.max_reduction_lanes
            ):
                continue
            for warps in warps_order:
                threads = warps * target.warp_size
                if threads <= 0 or threads > target.max_threads_per_block:
                    continue
                if (
                    enforce_lane_budget
                    and lanes is not None
                    and lanes > threads * policy.reduction_lanes_per_thread
                ):
                    continue
                for stages in policy.num_stages:
                    for vector in policy.vector_widths:
                        if not _is_power_of_two(vector):
                            continue
                        if tile_elems % vector:
                            continue
                        estimate = _shared_estimate(
                            tile_elems,
                            threads,
                            stages,
                            is_reduction,
                            element_bytes,
                        )
                        if estimate > target.max_shared_memory:
                            continue
                        config = ScheduleConfig(
                            tile=tuple(tile),
                            num_warps=warps,
                            num_stages=stages,
                            vector_width=vector,
                        )
                        key = config.key()
                        if key in seen:
                            continue
                        seen.add(key)
                        configs.append(config)
                        if len(configs) >= policy.max_configs:
                            return configs
        return configs

    configs = collect(
        enforce_lane_budget=True,
        tiles=policy.tiles,
        warps_order=policy.num_warps,
    )
    if not configs:
        # The lane limits are a resource preference, not a legality rule.  If a
        # kernel genuinely needs more lanes than the policy allows, keep the
        # candidate space non-empty so scheduling can still make progress; the
        # Triton lowerer will report a concrete resource error if the shape is
        # truly infeasible.  Small tiles and many warps keep that fallback as
        # cheap per thread as possible.
        configs = collect(
            enforce_lane_budget=False,
            tiles=tuple(sorted(policy.tiles, key=_product)),
            warps_order=tuple(sorted(policy.num_warps, reverse=True)),
        )
    return tuple(configs)


__all__ = [
    "ConfigPolicy",
    "DEFAULT_CONFIG_POLICY",
    "ScheduleConfig",
    "enumerate_configs",
]
