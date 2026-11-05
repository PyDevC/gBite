from __future__ import annotations

from typing import Any


class TritonCodegen:
    def __init__(self, target: Any = None):
        self.target = target

    def generate(self, block_ir: Any) -> str:
        return "# triton kernel placeholder\n"


def generate(block_ir: Any) -> str:
    return TritonCodegen().generate(block_ir)
