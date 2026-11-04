"""Shape, dtype, device, and layout metadata for graph values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class Layout:
    """Optional layout facts attached to a value.

    The first stage only needs enough information to tell whether a layout is
    known and whether it is contiguous. A ``None`` stride/order means the fact
    is unknown and must not be assumed.
    """

    strides: tuple[Any, ...] | None = None
    offset: int = 0
    order: tuple[int, ...] | None = None

    def is_contiguous(self, shape: tuple[Any, ...]) -> bool | None:
        """Return True/False when known, or None when the layout is unknown."""
        if self.strides is None or self.order is not None:
            return None

        expected = 1
        for size, stride in zip(reversed(shape), reversed(self.strides)):
            if size == 0:
                # Empty tensors are trivially contiguous under PyTorch rules.
                return True
            if stride != expected:
                return False
            expected *= size
        return self.offset == 0


@dataclass(frozen=True)
class Meta:
    """The type of a tensor value: shape, dtype, device, and optional layout."""

    shape: tuple[Any, ...]
    dtype: torch.dtype
    device: torch.device
    layout: Layout | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.shape, tuple):
            object.__setattr__(self, "shape", tuple(self.shape))
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(f"Meta.dtype must be a torch.dtype, got {self.dtype!r}")
        if not isinstance(self.device, torch.device):
            object.__setattr__(self, "device", torch.device(self.device))
        if self.layout is not None and not isinstance(self.layout, Layout):
            raise TypeError(
                f"Meta.layout must be a Layout or None, got {self.layout!r}"
            )

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "Meta":
        """Build metadata from a real tensor without retaining the tensor."""
        return cls(
            shape=tuple(tensor.shape),
            dtype=tensor.dtype,
            device=tensor.device,
            layout=Layout(
                strides=tuple(tensor.stride()),
                offset=tensor.storage_offset(),
                order=None,
            ),
        )

    def key(self) -> tuple[Any, ...]:
        """A stable-enough structural representation used by graph hashing."""
        layout_key = None
        if self.layout is not None:
            layout_key = (
                self.layout.strides,
                self.layout.offset,
                self.layout.order,
            )
        return (self.shape, str(self.dtype), str(self.device), layout_key)
