from enum import Enum
from typing import Any

import torch

class TensorType:
    def __init__(self, dtype: torch.dtype, shape):
        self.dtype = dtype
        self.shape = shape

class TensorView:
    def __init__(self, tensor: TensorType):
        self.view_of = tensor

class TensorOp(Enum):
    # Pointwise ops
    Add = 1
    Sub = 2
    Mul = 3
    Div = 4
    Pow = 5
    LT = 6
    GT = 7
    LE = 8
    GE = 9
    EQ = 10
    NE = 11
    TanH = 12

    # Shape ops
    View = 13
    Reshape = 14
    Flatten = 15
    Squeeze = 16
    UnSqueeze = 17
    Transpose = 18
    Premute = 19
    Expand = 20
    Repeat = 21
    Slice = 22

    # Tensor Construction ops
    Tensor = 23
    Empty = 24
    Zeros = 25
    Ones = 26
    Full = 27
    Arange = 28
    ToDtype = 30

    # Tensor Index ops
    Index = 31
    IndexPut = 32
    Gather = 33
    Scatter = 34
    ScatterAdd = 35
    MaskedFill = 36
    Where = 37
    Cat = 38
    Stack = 39
    Split = 40
    Chunk = 41

    # Tensor Reduce ops
    Sum = 42
    Mean = 43
    Prod = 44
    Max = 45
    Min = 46
    ArgMax = 47
    ArgMin = 48
    Var = 49
    Std = 50
    Any = 51
    All = 52

class PointwiseOp:
    def __init__(self, op: TensorOp, tensor: TensorType, other: Any=None, inplace=False):
        self.op = op
        self.tensor = tensor
        self.other = other
        self.inplace = inplace

class ShapeOp:
    def __init__(self, op: TensorOp, tensor: TensorType | TensorView):
        self.op = op
        self.tensor = tensor

class TensorConstructOp:
    def __init__(self, op: TensorOp, tensor_like: TensorType | None=None):
        self.op = op
        self.tensor_like = tensor_like

class TensorIndexOp:
    def __init__(self, op: TensorOp, tensors: TensorType | TensorView | list[TensorType] | list[TensorView]):
        self.op = op
        self.tensors = tensors

class TensorReduceOp:
    def __init__(self, op: TensorOp, tensor: TensorType):
        self.op = op
        self.tensor = tensor
