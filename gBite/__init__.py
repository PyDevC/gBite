import torch
import torch_mlir.fx as fx

from . import gbite_runtime as runtime
from .cache import memoize

__all__ = ["bite_compile_mlir"]


@memoize
def _export(model: torch.nn.Module, example_inputs: list[torch.Tensor]):
    return fx.export_and_import(
        model,
        *example_inputs,
        output_type=fx.OutputType.LINALG_ON_TENSORS,
        func_name=model._get_name(),
    )


def bite_compile_mlir(
    model: torch.nn.Module,
    example_inputs: list[torch.Tensor],
    device: str = "rocm",
    chipset: str = "gfx1101",
    blas_backend: str = "rocblas",
):
    module = _export(model, example_inputs)
    return runtime.compile(module, model._get_name(), device, chipset,
                           blas_backend)
