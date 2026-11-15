import os
from typing import Callable
import torch
from torch._dynamo import register_backend

__all__ = [
    "bite_compile",
    "bite_compile_mlir",
]


def _find_runtime_lib(target: str) -> str:
    """Locate MLIR's GPU runtime wrapper shared library (ROCm or CUDA)."""
    if target == "rocm":
        env_path = os.environ.get("MLIR_ROCM_RUNTIME_LIB")
        default_path = "/home/pydevc/work/contrib/llvm-project/build/lib/libmlir_rocm_runtime.so"
        lib_name = "libmlir_rocm_runtime.so"
    elif target == "cuda":
        env_path = os.environ.get("MLIR_CUDA_RUNTIME_LIB")
        default_path = "/home/pydevc/work/contrib/llvm-project/build/lib/libmlir_cuda_runtime.so"
        lib_name = "libmlir_cuda_runtime.so"
    else:
        raise ValueError(f"Unsupported target '{target}'. Expected 'rocm' or 'cuda'.")

    if env_path and os.path.exists(env_path):
        return env_path
    if os.path.exists(default_path):
        return default_path

    raise FileNotFoundError(
        f"Could not find {lib_name} at '{default_path}'. "
        f"Build it in llvm-project/build (e.g., `ninja mlir_rocm_runtime`) "
        f"or set the MLIR_{target.upper()}_RUNTIME_LIB environment variable."
    )


@register_backend
def bite_compile(
    gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs
) -> Callable:
    from gBite.frontend import compile_trace

    compiled = compile_trace(gm, example_inputs, kwargs=kwargs)
    return gm


def bite_compile_mlir(
    model: torch.nn.Module,
    example_inputs: list[torch.Tensor],
    target: str = "rocm",
    chip: str = "gfx1101",
) -> Callable:
    import torch_mlir.fx as fx
    from gBite import gbite_mlir

    # 1. Export the PyTorch module to Torch-MLIR (TORCH dialect)
    module = fx.export_and_import(
        model,
        *example_inputs,
        output_type=fx.OutputType.TORCH,
        func_name="main",
    )

    # 2. Lower Torch -> Linalg -> GPU -> ROCDL/NVVM and JIT-compile in C++
    runtime_lib = _find_runtime_lib(target)
    kernel = gbite_mlir.RocmKernel(
        str(module),
        target=target,
        chip=chip,
        runtime_lib=runtime_lib,
    )

    # 3. Determine output tensor metadata (shape, dtype, device) from example inputs
    with torch.no_grad():
        ref_out = model(*example_inputs)
        if not isinstance(ref_out, torch.Tensor):
            raise TypeError(
                "bite_compile_mlir currently expects the model to return a single torch.Tensor."
            )
        out_shape = ref_out.shape
        out_dtype = ref_out.dtype
        out_device = ref_out.device

    # 4. Return a callable wrapper that executes the JIT-compiled GPU kernel
    def compiled_model(*args: torch.Tensor) -> torch.Tensor:
        if len(args) != 2:
            raise ValueError(
                f"run_2d currently expects 2 input tensors, got {len(args)}."
            )

        lhs = args[0].contiguous()
        rhs = args[1].contiguous()
        out = torch.empty(out_shape, dtype=out_dtype, device=out_device)

        # Ensure PyTorch's stream finishes preparing inputs before MLIR's GPU stream launches
        torch.cuda.synchronize()
        kernel.run_2d("main", lhs, rhs, out)
        torch.cuda.synchronize()

        return out

    return compiled_model
