from typing import Any

import torch

from gBite.graph import Graph

from .graph import FxGraphLowering


def compile_trace(
    gm: torch.fx.GraphModule,
    example_inputs: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    *,
    strict: bool = True,
    diagnostic: bool = False,
    **kwargs: Any,
) -> Graph:
    """Lower ``gm`` into the shared gBite graph.

    ``strict`` controls whether an unsupported FX target raises or becomes an
    explicit fallback node. ``diagnostic`` is carried on the lowering for
    opt-in dumps; it does not change the lowered graph.
    """
    lowering = FxGraphLowering(
        gm,
        example_inputs,
        strict=strict,
        diagnostic=diagnostic,
    )
    return lowering.run()
