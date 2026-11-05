from __future__ import annotations

from typing import Any

from gBite.ir.loop import Barrier, Program


class FusionPass:
    def __init__(self, program: Program, shape_env: Any = None):
        self.program = program
        self.shape_env = shape_env

    def run(self) -> Program:
        # Simple fusion: can merge adjacent phases if legal (conservative)
        self.program.verify()
        return self.program


def fuse(program: Program, shape_env: Any = None) -> Program:
    return FusionPass(program, shape_env).run()

