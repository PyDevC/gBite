from typing import Callable

import torch

from .graph import FxGraphLowering

def compile_trace(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs) -> Callable:
    graph_lowering = FxGraphLowering(gm, example_inputs, False)
    return graph_lowering.run()
