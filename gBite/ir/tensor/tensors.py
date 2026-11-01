from enum import Enum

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

    # Shape ops
    View = 12
    Reshape = 13
    Flatten = 14
    Squeeze = 15
    UnSqueeze = 16
    Transpose = 17
    Premute = 18
    Expand = 19
    Repeat = 20
    Slice = 21

    # Tensor Construction ops
    Tensor = 22
    Empty = 23
    Zeros = 24
    Ones = 25
    Full = 26
    Arange = 27
    ToDtype = 29

    # Tensor Index ops
    Index = 30
    IndexPut = 31
    Gather = 32
    Scatter = 33
    ScatterAdd = 34
    MaskedFill = 35
    Where = 36
    Cat = 37
    Stack = 38
    Split = 39
    Chunk = 40

    # Tensor Reduce ops
    Sum = 41
    Mean = 42
    Prod = 43
    Max = 44
    Min = 45
    ArgMax = 46
    ArgMin = 47
    Var = 48
    Std = 49
    Any = 50
    All = 51

class PointwiseOp:
    def __init__(self, op: TensorOp, tensor: TensorType, inplace=False):
        self.op = op
        self.tensor = tensor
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
