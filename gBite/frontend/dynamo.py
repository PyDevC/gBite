from typing import Callable

import torch
from torch._dynamo.backends.common import aot_autograd

from .graph import FxGraphLowering

def fw_compile(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs) -> Callable:
    graph_lowering = FxGraphLowering(gm, example_inputs, False)
    graph_lowering.run()
    for op in graph_lowering.operations:
        print(type(op).__name__, vars(op))
    return gm

def compile_trace(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs) -> Callable:
    return aot_autograd(
        fw_compiler=fw_compile,
        inference_compiler=fw_compile,
        decompositions=None,
        keep_inference_input_mutations=None
    )(gm, example_inputs)
