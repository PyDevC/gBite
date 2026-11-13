from gBite.ir.module import IRModule
from gBite.ir.tensor.tensors import TensorType


class IRBuilder:
    def __init__(self, ops, prefix: str):
        self.operations = ops
        self.prefix = prefix # maybe not needed
        self.n = 0

    def emit(self, op, shape, dtype) -> TensorType:
        self.n += 1
        op.result = TensorType(shape, dtype, f"{self.prefix}_{self.n}")
        self.operations.append(op)
        return op.result
