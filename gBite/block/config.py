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


@dataclass(frozen=True)
class ScheduleConfig:
    """One candidate schedule: data only, never code."""

    tile: tuple[int, ...] = (256,)
    num_warps: int = 1
    num_stages: int = 1
    vector_width: int = 4
    layout: tuple[int, ...] | None = None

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
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile": list(self.tile),
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "vector_width": self.vector_width,
            "layout": None if self.layout is None else list(self.layout),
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
    )
    num_warps: tuple[int, ...] = (1, 2, 4, 8)
    num_stages: tuple[int, ...] = (1, 2)
    vector_widths: tuple[int, ...] = (4, 2, 1)
    max_configs: int = 64

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "tiles", tuple(tuple(tile) for tile in self.tiles)
        )
        if not self.tiles:
            raise ValueError("ConfigPolicy.tiles must not be empty")
        if self.max_configs <= 0:
            raise ValueError("max_configs must be positive")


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

    configs: list[ScheduleConfig] = []
    seen: set[tuple[Any, ...]] = set()
    for tile in policy.tiles:
        if rank == 0:
            if len(tile) != 1:
                continue
        elif len(tile) not in (1, rank):
            continue
        tile_elems = _product(tile)
        for warps in policy.num_warps:
            threads = warps * target.warp_size
            if threads <= 0 or threads > target.max_threads_per_block:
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
                        return tuple(configs)
    return tuple(configs)


__all__ = [
    "ConfigPolicy",
    "DEFAULT_CONFIG_POLICY",
    "ScheduleConfig",
    "enumerate_configs",
]
