"""Compatibility shim for Triton codegen.

The implementation lives in :mod:`gBite.triton.codegen`.  This module keeps the
historical import path working for callers that used ``gBite.codegen.triton``.
"""

from __future__ import annotations

from typing import Any

from gBite.triton.codegen import (
    TritonCodegen,
    TritonCodegenError,
    codegen,
    dtype_text,
    generate as _generate,
    generate_program,
    generate_source,
)
from gBite.triton.program import TritonKernel


def generate(kernel: Any) -> str:
    if isinstance(kernel, TritonKernel):
        return generate_source(kernel)
    raise TypeError(
        "generate() expects a TritonKernel; lower a Block IR schedule with "
        "gBite.triton.lower_kernel() first"
    )


__all__ = [
    "TritonCodegen",
    "TritonCodegenError",
    "codegen",
    "dtype_text",
    "generate",
    "generate_program",
    "generate_source",
]
