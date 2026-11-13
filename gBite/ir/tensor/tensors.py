from enum import Enum, auto
from typing import Any

import torch

class TensorType:
    def __init__(self, shape, dtype: torch.dtype, name: str):
        self.shape = list(shape) if isinstance(shape, (list, tuple)) else shape
        self.dtype = dtype
        self.name = name

class TensorView:
    def __init__(self, tensor: TensorType):
        self.view_of = tensor

class TensorOp(Enum):
    # Pointwise ops
    Add = auto()
    Sub = auto()
    Mul = auto()
    Div = auto()
    Pow = auto()
    LT = auto()
    GT = auto()
    LE = auto()
    GE = auto()
    EQ = auto()
    NE = auto()
    Tanh = auto()

    # Shape ops
    View = auto()
    Reshape = auto()
    Flatten = auto()
    Squeeze = auto()
    UnSqueeze = auto()
    Transpose = auto()
    Permute = auto()
    Expand = auto()
    Repeat = auto()
    Slice = auto()
    BroadcastTo = auto()

    # Tensor Construction ops
    Tensor = auto()
    Empty = auto()
    Zeros = auto()
    Ones = auto()
    Full = auto()
    Arange = auto()
    ToDtype = auto()

    # Tensor Index ops
    Index = auto()
    IndexPut = auto()
    Gather = auto()
    Scatter = auto()
    ScatterAdd = auto()
    MaskedFill = auto()
    Where = auto()
    Cat = auto()
    Stack = auto()
    Split = auto()
    Chunk = auto()

    # Tensor Reduce ops
    Sum = auto()
    Mean = auto()
    Prod = auto()
    Max = auto()
    Min = auto()
    ArgMax = auto()
    ArgMin = auto()
    Var = auto()
    Std = auto()
    Any = auto()
    All = auto()

    # Additional unary/binary pointwise ops
    Neg = auto()
    Exp = auto()
    Log = auto()
    Sqrt = auto()
    Erf = auto()
    Sigmoid = auto()
    Relu = auto()
    Gelu = auto()
    Silu = auto()
    Reciprocal = auto()
    Abs = auto()
    Cos = auto()
    Sin = auto()
    Rsqrt = auto()
    FloorDiv = auto()

class PointwiseOp:
    def __init__(
        self,
        op: TensorOp,
        tensor: Any = None,
        other: Any = None,
        inplace: bool = False,
    ):
        self.op = op
        self.tensor = tensor
        self.other = other
        self.inplace = inplace
        self.shape = None
        self.dtype = None
        self.result: TensorType

class ShapeOp:
    def __init__(
        self,
        op: TensorOp,
        tensor: TensorType | TensorView,
        dim: int | None = None,
        dims: tuple | None = None,
        shape=None,
    ):
        self.op = op
        self.tensor = tensor
        self.dim = dim
        self.dims = dims
        self.shape_arg = shape
        self.result: TensorType

class TensorIndexOp:
    def __init__(self, op: TensorOp, tensors: TensorType | TensorView | list[TensorType] | list[TensorView]):
        self.op = op
        self.tensors = tensors
        self.result: TensorType

class TensorReduceOp:
    def __init__(self, op: TensorOp, tensor: TensorType, dim=None, keepdim=False, dtype=None, correction=None):
        self.op = op
        self.tensor = tensor
        self.dim = dim
        self.keepdim = keepdim
        self.dtype = tensor.dtype if dtype is None else dtype
        self.correction = correction
        self.result: TensorType

class TensorSliceOp:
    def __init__(self, tensor: TensorType, slice: tuple):
        self.tensor = tensor
        self.slice = slice
        self.result: TensorType

class TensorCloneOp:
    def __init__(self, tensor: TensorType):
        self.tensor = tensor
        self.result: TensorType

class TensorConstructOp:
    def __init__(self, op: TensorOp, tensor_like: TensorType):
        self.op = op
        self.tensor_like = tensor_like
        self.result: TensorType

class MatmulOp:
    def __init__(self, x_tensor: TensorType, y_tensor: TensorType):
        self.x_tensor = x_tensor
        self.y_tensor = y_tensor
        self.result: TensorType
