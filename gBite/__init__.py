import torch
from torch._dynamo import register_backend

__all__ = [
    "bite_compile",
    "bite_compile_mlir",
]

@register_backend
def bite_compile(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs) -> Callable:
    from gBite.frontend import compile_trace

    compiled = compile_trace(gm, example_inputs, kwargs=kwargs)
    return gm

class GbiteCompiledModule:
    def __init__(self):
        pass

    def __call__(self, *tensors):
        pass


def bite_compile_mlir(
    model: torch.nn.Module,
    example_inputs: list[torch.Tensor],
    device: str = "cuda",
    chipset: str = "sm_89",
) -> CompiledModule:
    module = fx.export_and_import(
        model,
        *example_inputs,
        output_type=fx.OutputType.LINALG_ON_TENSORS,
        func_name=model._get_name(),
    )

    compiler = runtime.CompileToLLVM(module)
    compiler.lower_to_gpu(device, chipset, blas_backend)
    obj_code = compiler.build_obj_code()

    return GbiteCompiledModule()
