from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Target:
    name: str = "cuda"
    sm_version: tuple[int, int] = (80, 0)
    max_threads_per_block: int = 1024
    max_shared_memory: int = 49152
    warp_size: int = 32
    supports_tensor_cores: bool = True
    supported_dtypes: set = None
    triton_version: str = "unknown"


@dataclass
class BlockIR:
    grid: Any = None
    tile: Any = None
    attrs: dict[str, Any] = None

    def __post_init__(self):
        if self.attrs is None:
            self.attrs = {}


def schedule(kernel: Any, target: Target | None = None, shape_env: Any = None) -> BlockIR:
    return BlockIR()
