"""Tensor IR -> per-op Loop IR phase formation.

The implementation lives on :mod:`gBite.ir.loop.lower` so it can be reused by
the pipeline and by direct IR tests. This module keeps the historical pass
entry point stable.
"""

from __future__ import annotations

from gBite.ir.loop import (
    LoopFormation,
    LoopLoweringError,
    PhaseDependencyGraph,
    PhaseRecord,
    buffer_usage,
    form_loops,
    lower_graph,
)

__all__ = [
    "LoopFormation",
    "LoopLoweringError",
    "PhaseDependencyGraph",
    "PhaseRecord",
    "buffer_usage",
    "form_loops",
    "lower_graph",
]
