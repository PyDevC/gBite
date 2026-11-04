import functools
import operator
from typing import Any, Callable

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
    where_ir_op = TensorIndexOp(TensorOp.Where, [a, b])
    return where_ir_op

@register_lowering(aten.linear.default)
def linear(x, weight):
    linear_ir_op = LinearOp(x, weight)
    return linear_ir_op

@register_lowering(torch._C._nn.linear) # type: ignore
def builtin_linear(x, weight):
    return LinearOp(x, weight)

@register_lowering(torch.matmul)
def matmul(x, y):
    return MatmulOp(x, y)

@register_lowering(torch.nn.functional.dropout)
def dropout(x, p):
    return DropoutOp(x, p)

torch_nn_functional_ops = {
    torch.nn.functional.dropout: DropoutOp,
    torch.nn.functional.softmax: SoftmaxOp,
}

@register_lowering(aten.embedding)
def embedding(x, w, pad=None, norm=None, norm_type=2, scale=False, sparse=False):
    return EmbeddingOp(x, w, pad, norm, norm_type, scale, sparse)

@register_lowering(aten.slice)
def slice(x, *args):
    return TensorSliceOp(x, args)

for torch_nn_func, ir_op in torch_nn_functional_ops.items():
    @register_lowering(torch_nn_func)
    def _make_ir_op(x, weight):
        return ir_op(x, weight)

pointwise_ops = {
    aten.gt: TensorOp.GT,
    aten.lt: TensorOp.LT,
    aten.ge: TensorOp.GE,
    aten.le: TensorOp.LE,
    aten.eq: TensorOp.EQ,
    aten.ne: TensorOp.NE,
    aten.add: TensorOp.Add,
    aten.sub: TensorOp.Sub,
    aten.mul: TensorOp.Mul,
    aten.div: TensorOp.Div,
    torch.pow: TensorOp.Pow,
    torch.tanh: TensorOp.TanH,
}

for op, ir in pointwise_ops.items():
    @register_lowering(op)
    def _make_ir_op(x, a, op_enum=ir):
        return PointwiseOp(op_enum, x, a)

reduce_ops = {
    aten.mean: TensorOp.Mean
}

for op, ir in reduce_ops.items():
    @register_lowering(op)
    def _make_ir_op(x, dim, keepdim=False, dtype=None):
        return TensorReduceOp(ir, x, dim, keepdim, dtype)

@register_lowering(aten.unsqueeze)
def unsqueeze(x, dim):
    return ShapeOp(TensorOp.UnSqueeze, x, dim=dim)

@register_lowering(aten.clone)
def clone(x):
    return x

@register_lowering(aten.repeat)
def repeat(x, shape):
    return ShapeOp(TensorOp.Repeat, x, shape=shape) 
