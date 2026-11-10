from typing import Any, Callable

import torch
from torch._dynamo import register_backend

__all__ = [
    "bite_compile",
    "compile_graph",
    "compile_program",
    "last_compiled_program",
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


def last_compiled_program() -> Any:
    """Return the most recently built :class:`~gBite.runtime.CompiledProgram`."""

    from gBite.runtime import last_compiled_program as _last

    return _last()


def bite_compile(
    gm: torch.fx.GraphModule,
    example_inputs: list[torch.Tensor],
    **kwargs: Any,
) -> Callable:
    """Compile ``gm`` into a runnable :class:`~gBite.runtime.CompiledProgram`.

    This is the ``torch.compile`` backend entry point.  It runs the complete
    gBite pipeline (frontend lowering, Compute IR decomposition, fusion,
    fission, scheduling, Triton lowering, and wrapper construction) and
    returns the resulting program.

    The default is *strict*: an unsupported operation raises instead of
    silently falling back to eager.  Callers that want a diagnostic graph
    without executing gBite kernels can pass ``diagnostic=True`` explicitly.
    """

    from gBite.frontend.errors import LoweringError
    from gBite.graph import GraphError
    from gBite.runtime import compile_graph as _compile_graph

    diagnostic = bool(kwargs.pop("diagnostic", False))
    strict = bool(kwargs.pop("strict", not diagnostic))
    try:
        compiled = _compile_graph(
            gm,
            example_inputs,
            strict=strict,
            diagnostic=diagnostic,
            **kwargs,
        )
    except (LoweringError, GraphError) as exc:
        if not diagnostic:
            raise
        # Explicit diagnostic mode: attach the failure to the module and let
        # the caller inspect it.  This is never the default path, so a normal
        # ``torch.compile(..., backend=bite_compile)`` cannot fall back
        # silently to eager.
        gm._gbite_program = None
        gm._gbite_graph = None
        gm._gbite_error = exc
        return gm
    gm._gbite_program = compiled
    gm._gbite_error = None
    return compiled


register_backend(bite_compile)
register_backend(bite_compile, name="gbite")
