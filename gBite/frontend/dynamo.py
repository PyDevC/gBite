from typing import Callable

import torch
from torch._dynamo.backends.common import aot_autograd

from gBite.ir.compute.lower import DecomposePass, rules

from .graph import FxGraphLowering
from gBite.ir.printer import TensorComputeIRPrinter, TensorIRPrinter

def fw_compile(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs) -> Callable:
    graph_lowering = FxGraphLowering(gm, example_inputs, full_lowering=True)
    graph_lowering.run()
    ir_module = graph_lowering.get_ir_module()
    TensorComputeIRPrinter(ir_module).print()
    func = DecomposePass(rules).run(ir_module.lookup_funcs("main"))
    ir_module.kernel_funcs["main"] = func
    TensorIRPrinter(ir_module).print()
    return gm

def compile_trace(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor], **kwargs) -> Callable:
    return aot_autograd(
        fw_compiler=fw_compile,
        inference_compiler=fw_compile,
        decompositions=None,
        keep_inference_input_mutations=None
    )(gm, example_inputs)
