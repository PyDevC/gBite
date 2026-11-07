"""Target description consumed by Block IR scheduling.

The target is data, not a set of ``if`` statements scattered through passes.
Block IR reads limits and capabilities from this record; adding another GPU
class means adding another record, not editing the scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import torch


@dataclass(frozen=True)
class Target:
    """One scheduling target.

    ``sm_version`` is ``(major, minor)``.  ``max_shared_memory`` is bytes per
    block.  ``supported_dtypes`` is a frozen set so a target is hashable and
    safe to use as a cache key.
    """

    name: str = "cuda"
    sm_version: tuple[int, int] = (80, 0)
    max_threads_per_block: int = 1024
    max_shared_memory: int = 49152
    warp_size: int = 32
    supports_tensor_cores: bool = True
    supported_dtypes: frozenset[Any] = field(
        default_factory=lambda: frozenset(
            {torch.float16, torch.bfloat16, torch.float32}
        )
    )
    triton_version: str = "unknown"

    def __post_init__(self) -> None:
        object.__setattr__(self, "sm_version", tuple(self.sm_version))
        object.__setattr__(self, "supported_dtypes", frozenset(self.supported_dtypes))
        if not self.name:
            raise ValueError("Target name must be non-empty")
        if len(self.sm_version) != 2:
            raise ValueError(
                f"sm_version must be (major, minor), got {self.sm_version!r}"
            )
        if self.max_threads_per_block <= 0:
            raise ValueError("max_threads_per_block must be positive")
        if self.max_shared_memory < 0:
            raise ValueError("max_shared_memory must be non-negative")
        if self.warp_size <= 0:
            raise ValueError("warp_size must be positive")
        if self.max_threads_per_block % self.warp_size:
            raise ValueError(
                "max_threads_per_block must be a multiple of warp_size"
            )

    @property
    def max_warps_per_block(self) -> int:
        return self.max_threads_per_block // self.warp_size

    def supports(self, dtype: Any) -> bool:
        return dtype in self.supported_dtypes

    def with_sm_version(self, sm_version: tuple[int, int]) -> "Target":
        return replace(self, sm_version=tuple(sm_version))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sm_version": list(self.sm_version),
            "max_threads_per_block": self.max_threads_per_block,
            "max_shared_memory": self.max_shared_memory,
            "warp_size": self.warp_size,
            "supports_tensor_cores": self.supports_tensor_cores,
            "supported_dtypes": sorted(
                str(dtype) for dtype in self.supported_dtypes
            ),
            "triton_version": self.triton_version,
        }


# First-stage target: one NVIDIA CUDA class (Ampere by default).
CUDA_TARGET = Target(name="cuda", sm_version=(80, 0))


def cuda_target(
    sm_version: tuple[int, int] = (80, 0), **overrides: Any
) -> Target:
    """Build a CUDA target, optionally overriding limits for tests/autotune."""

    return Target(name="cuda", sm_version=tuple(sm_version), **overrides)


__all__ = ["CUDA_TARGET", "Target", "cuda_target"]
