from dataclasses import dataclass

import torch

@dataclass(frozen=True)
class TensorType:
    dtype: torch.dtype
    shape: torch.ShapesSpec

    @staticmethod
    def create(shape_, dtype_):
        dtype = dtype_
        shape = shape_
