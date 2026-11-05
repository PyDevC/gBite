from __future__ import annotations

from typing import Any

from gBite.graph import Graph
from gBite.ir.loop import Barrier, Phase, Program


def form_loops(graph: Graph, shape_env: Any = None) -> Program:
    prog = Program()
    # Build one phase per node as baseline (bottom-up per plan)
    if hasattr(graph, "_nodes"):
        for node in graph._nodes:  # type: ignore[attr-defined]
            phase = Phase(name=getattr(node, "name", "phase"))
            prog.body.append(phase)
            # Insert barriers conservatively between phases
            prog.body.append(Barrier())
    prog.verify()
    return prog

