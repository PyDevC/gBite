from typing import Any, Callable
import functools

import torch

from gBite.ir import *

aten = torch.ops.aten
lowerings: dict[Callable[..., Any], str | Callable[..., Any]] = {}

def get_overloads(fn):
    # get correct overloads from op_overloads
    if not isinstance(fn, (list, tuple)):
        fn = [fn]

    fn_list = list(fn)
    for f in fn_list:
        if isinstance(f, torch._ops.OpOverloadPacket):
            for other_fn in f.op_overloads():
                if other_fn not in lowerings:
                    fn_list.append(other_fn)

    return fn_list


def _register_lowering(fx_target_op, ir_op, lowering_dict):
    """Register Aten ops as keys in lowerings and ir ops as values

    It makes easier for `FXGraphLowering` to call the lowering methods directly to lower ops.
    """
    @functools.wraps(ir_op)
    def wrapped(*args, **kwargs):
        out = ir_op(*args, **kwargs)
        return out

    fx_target_op = get_overloads(fx_target_op)
    lowering_dict.update(dict.fromkeys(fx_target_op, wrapped))
    return wrapped

def register_lowering(fx_target_op, lowering_dict=lowerings):
    """Shim to make decorator"""
    return functools.partial(
        _register_lowering,
        fx_target_op,
        lowering_dict=lowering_dict
    )

@register_lowering(aten.where.default)
def where(cond, a, b):
    print(cond, a, b)
    where_ir_op = TensorIndexOp(TensorOp.Where, [a, b])
    return where_ir_op

@register_lowering(aten.linear.default)
def linear(x, weight):
    print(x, weight)
    linear_ir_op = LinearOp(x, weight)
    return linear_ir_op
