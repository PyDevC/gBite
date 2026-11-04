import operator
import contextlib
from typing import Any, Iterator
from typing_extensions import override

import torch
from torch.fx.node import Argument, Target

from gBite.ir import TensorType
from .lowering import lowerings

# inspired by inductor GraphLowering
class FxGraphLowering(torch.fx.Interpreter):
    """Translates FxGraph into Middle lvl IR for Triton Codegen."""
    graph_outputs: list

    def __init__(self, gm, example_inputs, full_lowering=False):
        super().__init__(gm)
        self.example_inputs = example_inputs
        self.full_lowering = full_lowering
        self.graph_input_names = [] # to be propagated inorder to produce function signatures
        self.graph_inputs = {}
        self.graph_outputs = []
        self.operations = []
        self.current_node = None
        self.scheduler = None
        self.current_device = None
        self.placeholder_idx = -1

    def get_current_device_or_throw(self):
        if device := self.current_device:
            return device
        else:
            raise RuntimeError("No current device")

    @contextlib.contextmanager
    def set_current_device(self, device: torch.device) -> Iterator[None]:
        prior = self.current_device
        self.current_device = device
        try:
            yield
        finally:
            self.current_device = prior

    @override
    def run(self, *args, **kwargs) -> Any:
        if not args and self.example_inputs:
            if isinstance(self.example_inputs, (list, tuple)):
                args = self.example_inputs
            else:
                args = (self.example_inputs)

        return super().run(*args, **kwargs)

    @override
    def run_node(self, n: torch.fx.Node) -> Any:
        self.current_node = n
        return super().run_node(n)

    @override
    def placeholder(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        self.placeholder_idx += 1
        example = super().placeholder(target, args, kwargs=kwargs)

        if self.current_node is not None:
            meta_val = self.current_node.meta.get("val")
        else:
            meta_val = None

        if meta_val is not None:
            tensor = TensorType(meta_val.shape, meta_val.dtype)
        else:
            tensor = TensorType(example.shape, example.dtype)

        self.graph_inputs[target] = tensor
        self.graph_input_names.append(target)
        return tensor

    @override
    def get_attr(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        def get_recursive_attr(target: Target):
            target_attrs = str(target).split(".")
            attr_itr = self.module
            for attr in target_attrs:
                if not hasattr(attr_itr, attr):
                    raise RuntimeError("Node referenced nonexistant target.")

                attr_itr = getattr(attr_itr, attr)
            return attr_itr

        return get_recursive_attr(target)

    @override
    def call_function(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        if target is operator.getitem and isinstance(args[0], (list, tuple, dict)):
            return super().call_function(target, args, kwargs)

        if target not in lowerings:
            if self.full_lowering:
                raise ValueError(f"Function call {target} is not lowerable from {lowerings.keys()}")

            return super().call_function(target, args, kwargs)

        ir_op = lowerings[target](*args) # type: ignore
        self.operations.append(ir_op)
        return ir_op

    @override
    def call_method(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        pass

    @override
    def call_module(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        pass

    @override
    def output(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        result = super().output(target, args, kwargs)
        if not isinstance(result, (tuple, list)):  
            result = (result,)  
        self.graph_outputs = list(result)
