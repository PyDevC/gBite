import torch
import torch_mlir.fx as fx

from . import gbite_runtime as runtime

__all__ = ["bite_compile_mlir"]


def bite_compile_mlir(
    model: torch.nn.Module,
    example_inputs: list[torch.Tensor],
    device: str = "rocm",
    chipset: str = "gfx1101",
    blas_backend: str = "rocblas",
):
    module = fx.export_and_import(
        model,
        *example_inputs,
        output_type=fx.OutputType.LINALG_ON_TENSORS,
        func_name=model._get_name(),
    )

    return runtime.compile(module, model._get_name(), device, chipset,
                           blas_backend)
