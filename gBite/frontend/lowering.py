from typing import Any, Callable
import functools

import torch

from gBite.ir import *

aten = torch.ops.aten
lowerings: dict[Callable[..., Any], str | Callable[..., Any]] = {}

def _register_lowering(fx_target_op, ir_op, lowering_dict):
    """Register Aten ops as keys in lowerings and ir ops as values

    It makes easier for `FXGraphLowering` to call the lowering methods directly to lower ops.
    """
    @functools.wraps(ir_op)
    def wrapped(*args, **kwargs):
        args = list(args)
        kwargs = dict(kwargs)
        out = ir_op(*args, *kwargs)
        return out

    lowering_dict.update(dict.fromkeys(fx_target_op, wrapped))
    return wrapped

def register_lowering(fx_target_op, lowering_dict=lowerings):
    """Shim to make decorator"""
    return functools.partial(
        _register_lowering,
        fx_target_op,
        lowering_dict=lowering_dict
    )

@register_lowering(aten.where)
def where(cond, a, b):
    where_ir_op = TensorIndexOp(TensorOp.Where, [a, b])
    return where_ir_op
