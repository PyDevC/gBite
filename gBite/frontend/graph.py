import operator
import contextlib
from typing import Any, Iterator
from typing_extensions import override

import torch
from torch.fx.node import Argument, Target, map_arg

from gBite.ir import IRFunction, IRModule, TensorType
from .lowering import lowerings

# inspired by inductor GraphLowering
class FxGraphLowering(torch.fx.Interpreter):
    """Fx Interpreter to lower fx graph nodes to Tensor + Compute IR.

    Interpreter runs node by node to emit Tensor types, and relevant lowered
    operations.
    """
    def __init__(self, gm, example_inputs, full_lowering=False):
        super().__init__(gm)
        self.gm = gm
        self.example_inputs = example_inputs
        self.full_lowering = full_lowering
        # arg id: TensorType
        self.graph_inputs: dict[int, TensorType] = {}
        self.graph_outputs: list[TensorType] = []
        self.operations = []
        self.unlowered: dict[str, list[str]] = {}
        self.current_node: torch.fx.Node | None = None
        self.current_device = None
        self.placeholder_idx = -1
        self.ir_env = {}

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
        n = self.current_node
        if n is None:
            raise ValueError("Couldn't get current node.")

        self.placeholder_idx += 1
        example = super().placeholder(target, args, kwargs)

        meta_val = n.meta.get("val", example)
        tensor = TensorType(meta_val.shape, meta_val.dtype, n.name)
        self.graph_inputs[self.placeholder_idx] = tensor
        self.ir_env[n] = tensor
        return example

    @override
    def call_function(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        n = self.current_node
        assert n is not None
        out = super().call_function(target, args, kwargs)

        if target is operator.getitem or target not in lowerings:
            if target is not operator.getitem:
                if self.full_lowering:
                    raise ValueError(f"target '{str(target)}' is not lowerable")

                self.unlowered.setdefault(str(target), []).append(n.name)
            if isinstance(out, torch.Tensor):
                self.ir_env[n] = TensorType(out.shape, out.dtype, n.name)
            return out

        ir_args = map_arg(n.args, lambda a: self.ir_env[a])
        ir_kwargs = map_arg(n.kwargs, lambda a: self.ir_env[a])
        op = lowerings[target](*ir_args, **ir_kwargs) # type: ignore
        # return store alias op and return the output
        # ex: aten.detach
        if isinstance(op, (TensorType)):
            self.ir_env[n] = op
            return out
        op.result = TensorType(out.shape, out.dtype, n.name)
        self.operations.append(op)
        self.ir_env[n] = op.result
        return out

    @override
    def call_method(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        raise NotImplementedError

    @override
    def call_module(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        raise NotImplementedError

    @override
    def output(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        result = super().output(target, args, kwargs)
        if not isinstance(result, (tuple, list)):  
            result = (result,)  
        self.graph_outputs = list(result)
        return result

    def get_ir_module(self) -> IRModule:
        main_func = IRFunction("main", tuple(self.graph_inputs.values()), self.operations)
        funcs = {"main": main_func}
        return IRModule(funcs, self.gm)
