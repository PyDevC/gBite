from typing import Callable
from torch._dynamo import register_backend

import torch

__all__ = [
    "bite_compile",
    "bite_compile_mlir"
]

@register_backend
def bite_compile(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs) -> Callable:
    from gBite.frontend import compile_trace

    compiled = compile_trace(gm, example_inputs, kwargs=kwargs)
    return gm

def bite_compile_mlir(model: torch.nn.Module, example_inputs: list[torch.Tensor]):
    import torch_mlir.fx as fx
    from gBite import gbite_mlir

    module = fx.export_and_import(
        model,
        *example_inputs,
        output_type=fx.OutputType.TORCH
    )
