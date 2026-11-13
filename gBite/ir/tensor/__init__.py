"""Tensor IR shows the computation as tensor operations."""

from .tensors import TensorType, TensorView
from .tensors import (
    MatmulOp,
    PointwiseOp,
    ShapeOp,
    TensorCloneOp,
    TensorConstructOp,
    TensorIndexOp,
    TensorOp,
    TensorReduceOp,
    TensorSliceOp,
)

__all__ = [
    "MatmulOp",
    "PointwiseOp",
    "ShapeOp",
    "TensorCloneOp",
    "TensorConstructOp",
    "TensorIndexOp",
    "TensorOp",
    "TensorReduceOp",
    "TensorSliceOp",
    "TensorType",
    "TensorView",
]
