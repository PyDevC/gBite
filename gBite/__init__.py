from typing import Callable
from torch._dynamo import register_backend

import torch

__all__ = [
    "bite_compile"
]

@register_backend
def bite_compile(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs) -> Callable:
    from frontend import compile_trace

    return compile_trace(gm, example_inputs, kwargs=kwargs)
