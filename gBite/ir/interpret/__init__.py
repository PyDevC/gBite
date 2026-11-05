"""Reference executors for IR."""

from .compare import assert_allclose, compare, default_tolerances
from .tensor import TensorInterpreter, run_tensor_ir

__all__ = [
    "TensorInterpreter",
    "run_tensor_ir",
    "compare",
    "assert_allclose",
    "default_tolerances",
]
