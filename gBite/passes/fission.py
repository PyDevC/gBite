from __future__ import annotations

from typing import Any

from gBite.ir.loop import Barrier, Kernel, Phase, Program


class FissionPass:
    def __init__(self, program: Program, shape_env: Any = None):
        self.program = program
        self.shape_env = shape_env

    def run(self) -> list[Kernel]:
        self.program.verify()
        kernels: list[Kernel] = []
        current_body: list[Any] = []
        for item in getattr(self.program, "body", []):
            if isinstance(item, Barrier):
                if current_body:
                    kernels.append(Kernel(name=f"kernel{len(kernels)}", body=list(current_body)))
                    current_body = []
                continue
            if isinstance(item, Phase):
                current_body.append(item)
                continue
            current_body.append(item)
        if current_body:
            kernels.append(Kernel(name=f"kernel{len(kernels)}", body=list(current_body)))
        return kernels


def fission(program: Program, shape_env: Any = None) -> list[Kernel]:
    return FissionPass(program, shape_env).run()

