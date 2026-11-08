from typing import Any, Callable

import torch
from torch._dynamo import register_backend

__all__ = [
    "bite_compile",
    "compile_graph",
    "compile_program",
]


def compile_graph(*args: Any, **kwargs: Any) -> Any:
    """Compile an FX graph through the full gBite pipeline.

    Imported lazily so importing :mod:`gBite` does not pull in the runtime
    wrapper until it is needed.
    """

    from gBite.runtime import compile_graph as _compile_graph

    return _compile_graph(*args, **kwargs)


def compile_program(*args: Any, **kwargs: Any) -> Any:
    """Compile a Loop IR program or explicit kernels into a callable."""

    from gBite.runtime import compile_program as _compile_program

    return _compile_program(*args, **kwargs)


@register_backend
def bite_compile(
    gm: torch.fx.GraphModule,
    example_inputs: list[torch.Tensor],
    **kwargs: Any,
) -> Callable:
    """Compile entry point.

    The codegen/wrapper stage does not exist yet, so this always returns the
    original runnable ``GraphModule``. While the pipeline is incomplete the
    default is diagnostic mode: lowering still runs, but a lowering failure is
    attached to the module instead of aborting execution.

    Pass ``diagnostic=False`` (and optionally ``strict=True``) to make lowering
    failures propagate.
    """
    from gBite.frontend import compile_trace
    from gBite.frontend.errors import LoweringError
    from gBite.graph import GraphError

    diagnostic = bool(kwargs.pop("diagnostic", True))
    strict = bool(kwargs.pop("strict", not diagnostic))

    try:
        graph = compile_trace(
            gm,
            example_inputs,
            strict=strict,
            diagnostic=diagnostic,
        )
    except (LoweringError, GraphError) as exc:
        if not diagnostic:
            raise
        gm._gbite_graph = None
        gm._gbite_error = exc
        return gm

    gm._gbite_graph = graph
    gm._gbite_error = None
    return gm
