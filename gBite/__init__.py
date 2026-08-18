import torch

__all__ = [
    "bite_compile"
]

def bite_compile(gm: torch.fx.GraphModule, example_inputs=list[torch.Tensor]):
    return gm
