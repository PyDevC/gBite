"""Reference executors for IR."""

from .compare import assert_allclose, compare, default_tolerances
from .loop import LoopInterpreter, run_loop_ir
from .tensor import TensorInterpreter, run_tensor_ir

__all__ = [
    "TensorInterpreter",
    "run_tensor_ir",
    "LoopInterpreter",
    "run_loop_ir",
    "compare",
    "assert_allclose",
    "default_tolerances",
]
