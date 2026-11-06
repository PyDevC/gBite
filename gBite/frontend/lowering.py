from typing import Any, Callable

import torch

from gBite.ir import *

aten = torch.ops.aten
lowerings: dict[Callable[..., Any], Callable[..., Any]] = {}

def get_overloads(fn) -> list[Callable[..., Any]]:
    """Expand OpOverloadPackets into all of their OpOverloads."""
    fns = list(fn) if isinstance(fn, (list, tuple)) else [fn]
    out: list[Callable[..., Any]] = []
    for f in fns:
        if isinstance(f, torch._ops.OpOverloadPacket):
            out.extend(getattr(f, name) for name in f.overloads())
        else:
            out.append(f)
    return out

def register_lowering(fx_target_op) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator: register `fn` as the lowering for every overload of `fx_target_op`.

    Returns `fn` unchanged so decorators can be stacked.
    """
    targets = get_overloads(fx_target_op)

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        for t in targets:
            lowerings[t] = fn
        return fn

    return decorator

def _register_pointwise(target, op_enum: TensorOp) -> None:
    @register_lowering(target)
    def _lower(x, other=None, *args, **kwargs):
        return PointwiseOp(op_enum, x, other)

def _register_binary_pointwise(target, op_enum: TensorOp) -> None:
    @register_lowering(target)
    def _lower(x, other, *args, **kwargs):
        return PointwiseOp(op_enum, x, other)

def _register_unary_pointwise(target, op_enum: TensorOp) -> None:
    @register_lowering(target)
    def _lower(x, *args, **kwargs):
        return PointwiseOp(op_enum, x)

_binary_pointwise = {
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
    aten.pow: TensorOp.Pow,
    torch.pow: TensorOp.Pow,
}
for _aten, _t_op in _binary_pointwise.items():
    _register_binary_pointwise(_aten, _t_op)

_unary_pointwise = {
    aten.tanh: TensorOp.Tanh,
    torch.tanh: TensorOp.Tanh,
}
for _t, _e in _unary_pointwise.items():
    _register_unary_pointwise(_t, _e)

def _register_reduce(target, op_enum: TensorOp) -> None:
    @register_lowering(target)
    def _lower(x, dim=None, keepdim=False, *args, dtype=None, **kwargs):
        return TensorReduceOp(op_enum, x, dim, keepdim, dtype)

_register_reduce(aten.mean, TensorOp.Mean)

@register_lowering(aten.where)
def where(cond, a, b, *args, **kwargs):
    return TensorIndexOp(TensorOp.Where, [cond, a, b])

@register_lowering(aten.embedding)
def embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False, *args, **kwargs):
    return EmbeddingOp(indices, weight, padding_idx, None, 2.0, scale_grad_by_freq, sparse)

@register_lowering(aten.slice)
def slice_(x, dim=0, start=None, end=None, step=1, *args, **kwargs):
    return TensorSliceOp(x, (dim, start, end, step))

@register_lowering(aten.select.int)
def select(x, dim, index, *args, **kwargs):
    return ShapeOp(TensorOp.Slice, x, dim=dim, shape=index)

@register_lowering(aten.linear)
def linear(x, weight, bias=None, *args, **kwargs):
    if bias is not None:
        raise NotImplementedError("linear with bias: LinearOp has no bias operand")
    return LinearOp(x, weight)

@register_lowering(torch._C._nn.linear)  # type: ignore[attr-defined]
def builtin_linear(x, weight, bias=None, *args, **kwargs):
    return linear(x, weight, bias)

@register_lowering(aten.mm)
def mm(x, y, *args, **kwargs):
    return MatmulOp(x, y)

@register_lowering(torch.matmul)
def matmul(x, y, *args, **kwargs):
    return MatmulOp(x, y)

@register_lowering(torch.nn.functional.dropout)
def dropout(x, p=0.5, *args, **kwargs):
    return DropoutOp(x, p)

@register_lowering(torch.nn.functional.softmax)
def softmax(x, dims, *args, **kwargs):
    return SoftmaxOp(x, dims)

@register_lowering(aten._softmax)
def _softmax(x, dims, *args, **kwargs):
    return SoftmaxOp(x, dims)

@register_lowering(aten.unsqueeze)
def unsqueeze(x, dim, *args, **kwargs):
    return ShapeOp(TensorOp.UnSqueeze, x, dim=dim)

@register_lowering(aten.repeat)
def repeat(x, repeats, *args, **kwargs):
    return ShapeOp(TensorOp.Repeat, x, shape=repeats)

@register_lowering(aten.expand)
def expand(x, size, *args, **kwargs):
    return ShapeOp(TensorOp.Expand, x, shape=size)

@register_lowering(aten.view.default)
@register_lowering(aten.reshape.default)
def reshape(x, shape, *args, **kwargs):
    return ShapeOp(TensorOp.Reshape, x, shape=shape)

@register_lowering(aten.permute.default)
def permute(x, dims, *args, **kwargs):
    return ShapeOp(TensorOp.Permute, x, dims=tuple(dims))

@register_lowering(aten.transpose)
def transpose(x, dim0, dim1, *args, **kwargs):
    return ShapeOp(TensorOp.Transpose, x, dims=(dim0, dim1))

@register_lowering(aten.t)
def t(x, *args, **kwargs):
    return ShapeOp(TensorOp.Transpose, x, dims=(0, 1))

@register_lowering(aten.clone)
def clone(x, *args, **kwargs):
    return TensorCloneOp(x)

@register_lowering(aten.detach)
def detach(x, *args, **kwargs):
    return x

@register_lowering(aten.std.correction)
def std_correction(x, dim=None, *args, correction=None, keepdim=False, **kwargs):
    correction = 1 if correction is None else correction
    return TensorReduceOp(TensorOp.Std, x, dim, keepdim, correction)

@register_lowering(aten.std.dim)
def std_dim(x, dim, unbiased=True, keepdim=False, *args, **kwargs):
    correction = 1 if unbiased else 0
    return TensorReduceOp(TensorOp.Std, x, dim, keepdim, correction)

@register_lowering(aten.addmm)
def addmm(bias, x, weight, *args, beta=1, alpha=1, **kwargs):
    return AddmmOp(x, weight, bias)

@register_lowering(aten.bmm)
def bmm(x, y, *args, **kwargs):
    return BMatmulOp(x, y)

@register_lowering(aten.masked_fill)
def masked_fill(x, mask, value, *args, **kwargs):
    return TensorIndexOp(TensorOp.MaskedFill, [x, mask, value])
