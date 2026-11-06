from ..tensor import TensorType


class SoftmaxOp:
    def __init__(self, tensor: TensorType, dims=1):
        self.tensor = tensor
        self.dims = dims
        self.result: TensorType

class MatmulOp:
    def __init__(self, x_tensor: TensorType, y_tensor: TensorType):
        self.x_tensor = x_tensor
        self.y_tensor = y_tensor
        self.result: TensorType

class BatchNormOp:
    def __init__(self, tensor: TensorType):
        self.tensor = tensor
        self.result: TensorType

class LayerNormOp:
    def __init__(self, tensor: TensorType):
        self.tensor = tensor
        self.result: TensorType

class BMatmulOp:
    def __init__(self, x_tensor: TensorType, y_tensor: TensorType):
        self.x_tensor = x_tensor
        self.y_tensor = y_tensor
        self.result: TensorType

class AddmmOp:
    def __init__(self, tensor, weight, bias):
        self.tensor = tensor
        self.weight = weight
        self.bias = bias
        self.result: TensorType

class LinearOp:
    def __init__(self, tensor: TensorType, weight: TensorType):
        self.tensor = tensor
        self.weight = weight
        self.result: TensorType

class EmbeddingOp:
    def __init__(
        self,
        tensor: TensorType,
        weight: TensorType,
        padding_idx: int | None = None,
        max_norm: float | None = None,
        norm_type: float = 2,
        scale_grad_by_freq: bool = False,
        sparse: bool = False
    ):
        self.tensor = tensor
        self.weight = weight
        self.padding_idx = padding_idx
        self.max_norm = max_norm
        self.norm_type = norm_type
        self.scale_grad_by_freq = scale_grad_by_freq
        self.sparse = sparse
        self.result: TensorType

class DropoutOp:
    def __init__(self, tensor: TensorType, p: float=0.0):
        self.tensor = tensor
        self.p = p
        self.result: TensorType
