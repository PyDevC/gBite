from typing import Dict

import torch

from .func import IRFunction

class IRModule:
    """IRModule is used to hold and compile the kernels

    It holds more than one kernel at a time and keeps track of it.
    """
    def __init__(self, kernel_funcs: Dict[str, IRFunction], gm: torch.fx.GraphModule):
        self.kernel_funcs = kernel_funcs
        self.gm = gm

    def lookup_funcs(self, kernel_name: str):
        if kernel_name in self.kernel_funcs:
            return self.kernel_funcs[kernel_name]

        raise KeyError(
            f"Kernel you are trying to call is not part of existing kernels."
            f"List of available {list(self.kernel_funcs.keys())}"
        )

    def add_kernel_funcs(self, name: str, kernel: IRFunction):
        if name not in self.kernel_funcs:
            self.kernel_funcs[name] = kernel
        else:
            raise ValueError(f"Kernel {name} already exists in the module.")

    def get_start_point(self):
        return self.lookup_funcs("main")
