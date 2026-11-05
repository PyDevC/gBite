"""FX target lowerings.

A lowering is a pure constructor: it turns FX arguments into a dialect operation
and an explicit operand tuple. The frontend asks the dialect operation to infer
output metadata and validates the result against the FX node's ``meta["val"]``;
the FX metadata is a hint, not the source of truth.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from gBite.ir import (
    BMatmulOp,
    BatchNormOp,
    DropoutOp,
    EmbeddingOp,
    LayerNormOp,
    LinearOp,
    MatmulOp,
    PointwiseOp,
    ShapeOp,
    SoftmaxOp,
    TensorIndexOp,
    TensorOp,
    TensorReduceOp,
)

from .routing import OpRoute, register_route

try:
    aten = torch.ops.aten
except AttributeError:  # pragma: no cover - very old torch
    aten = None


@dataclass(frozen=True)
class LoweredOp:
    """A dialect operation plus the graph operands and semantic attributes."""

    op: Any
    operands: tuple[Any, ...]
    attrs: dict[str, Any] = field(default_factory=dict)

    def with_attrs(self, **attrs: Any) -> "LoweredOp":
        merged = dict(self.attrs)
        merged.update(attrs)
        return LoweredOp(self.op, self.operands, merged)


lowerings: dict[Any, Callable[..., LoweredOp]] = {}


def _is_value(obj: Any) -> bool:
    return hasattr(obj, "producer") and hasattr(obj, "meta") and hasattr(obj, "users")


def _operands(*items: Any) -> tuple[Any, ...]:
    """Flatten nested argument containers and keep only graph values."""
    collected: list[Any] = []

    def visit(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
            return
        if _is_value(item):
            collected.append(item)

    for item in items:
        visit(item)
    return tuple(collected)


def get_overloads(fn: Any) -> list[Any]:
    """Expand an OpOverloadPacket without emitting debug output."""
    pending = list(fn) if isinstance(fn, (list, tuple, set, frozenset)) else [fn]
    result: list[Any] = []
    seen: set[Any] = set()
    while pending:
        item = pending.pop(0)
        if item is None:
            continue
        if item in seen:
            continue
        seen.add(item)
        packet_type = getattr(torch._ops, "OpOverloadPacket", ())
        if packet_type and isinstance(item, packet_type):
            for overload in item.op_overloads():
                schema = getattr(overload, "_schema", None)
                if getattr(schema, "overload_name", "") == "out":
                    continue
                pending.append(overload)
        else:
            result.append(item)
    return result


def register_lowering(
    targets: Any,
    route: OpRoute = OpRoute.TENSOR,
    note: str = "",
) -> Callable[[Callable[..., LoweredOp]], Callable[..., LoweredOp]]:
    """Register a lowering for one or more FX targets."""

    def decorator(fn: Callable[..., LoweredOp]) -> Callable[..., LoweredOp]:
        for target in get_overloads(targets):
            register_route(target, route, fn, note)
            lowerings[target] = fn
        return fn

    return decorator


# ---------------------------------------------------------------------------
# Elementwise
# ---------------------------------------------------------------------------

_BINARY_POINTWISE: dict[Any, TensorOp] = {
    operator.add: TensorOp.Add,
    operator.sub: TensorOp.Sub,
    operator.mul: TensorOp.Mul,
    operator.truediv: TensorOp.Div,
    operator.floordiv: TensorOp.FloorDiv,
    operator.pow: TensorOp.Pow,
    operator.gt: TensorOp.GT,
    operator.lt: TensorOp.LT,
    operator.ge: TensorOp.GE,
    operator.le: TensorOp.LE,
    operator.eq: TensorOp.EQ,
    operator.ne: TensorOp.NE,
    torch.add: TensorOp.Add,
    torch.sub: TensorOp.Sub,
    torch.mul: TensorOp.Mul,
    torch.div: TensorOp.Div,
    torch.pow: TensorOp.Pow,
}

_UNARY_POINTWISE: dict[Any, TensorOp] = {
    operator.neg: TensorOp.Neg,
    torch.neg: TensorOp.Neg,
    torch.exp: TensorOp.Exp,
    torch.log: TensorOp.Log,
    torch.sqrt: TensorOp.Sqrt,
    torch.erf: TensorOp.Erf,
    torch.tanh: TensorOp.TanH,
    torch.sigmoid: TensorOp.Sigmoid,
    torch.relu: TensorOp.Relu,
    torch.nn.functional.gelu: TensorOp.Gelu,
    torch.nn.functional.silu: TensorOp.Silu,
    torch.reciprocal: TensorOp.Reciprocal,
    torch.abs: TensorOp.Abs,
    torch.cos: TensorOp.Cos,
    torch.sin: TensorOp.Sin,
}

def _add_aten_variants(
    mapping: dict[Any, TensorOp],
    packet: Any,
    tensor_op: TensorOp,
    names: tuple[str, ...],
) -> None:
    """Add only the overloads that exist in this torch version.

    Registering tensor and scalar variants explicitly avoids treating
    scalar-first overloads (for example ``aten.pow.Scalar``) as if the tensor
    were the first operand.
    """
    for name in names:
        overload = getattr(packet, name, None)
        if overload is not None:
            mapping.setdefault(overload, tensor_op)


if aten is not None:
    for _packet, _tensor_op in {
        aten.add: TensorOp.Add,
        aten.sub: TensorOp.Sub,
        aten.mul: TensorOp.Mul,
        aten.div: TensorOp.Div,
        aten.pow: TensorOp.Pow,
        aten.gt: TensorOp.GT,
        aten.lt: TensorOp.LT,
        aten.ge: TensorOp.GE,
        aten.le: TensorOp.LE,
        aten.eq: TensorOp.EQ,
        aten.ne: TensorOp.NE,
    }.items():
        _add_aten_variants(
            _BINARY_POINTWISE,
            _packet,
            _tensor_op,
            (
                "Tensor",
                "Scalar",
                "Tensor_Tensor",
                "Tensor_Scalar",
                "Scalar_Tensor",
                "Tensor_mode",
                "Scalar_mode",
            ),
        )

    for _packet, _tensor_op in {
        aten.neg: TensorOp.Neg,
        aten.exp: TensorOp.Exp,
        aten.log: TensorOp.Log,
        aten.sqrt: TensorOp.Sqrt,
        aten.rsqrt: TensorOp.Rsqrt,
        aten.erf: TensorOp.Erf,
        aten.tanh: TensorOp.TanH,
        aten.sigmoid: TensorOp.Sigmoid,
        aten.relu: TensorOp.Relu,
        aten.gelu: TensorOp.Gelu,
        aten.silu: TensorOp.Silu,
        aten.reciprocal: TensorOp.Reciprocal,
        aten.abs: TensorOp.Abs,
        aten.cos: TensorOp.Cos,
        aten.sin: TensorOp.Sin,
    }.items():
        _add_aten_variants(_UNARY_POINTWISE, _packet, _tensor_op, ("default",))


def _binary_lowering(tensor_op: TensorOp) -> Callable[..., LoweredOp]:
    def lower(x: Any, other: Any, *extra: Any, **kwargs: Any) -> LoweredOp:
        inplace = bool(kwargs.pop("inplace", False))
        attrs = dict(kwargs)
        if extra:
            attrs["extra_args"] = extra
        return LoweredOp(
            PointwiseOp(tensor_op, x, other, inplace=inplace),
            _operands(x, other),
            attrs,
        )

    return lower


def _unary_lowering(tensor_op: TensorOp) -> Callable[..., LoweredOp]:
    def lower(x: Any, *args: Any, **kwargs: Any) -> LoweredOp:
        attrs = dict(kwargs)
        if args:
            attrs["args"] = args
        return LoweredOp(PointwiseOp(tensor_op, x), _operands(x), attrs)

    return lower


for _target, _tensor_op in _BINARY_POINTWISE.items():
    register_lowering(_target)(_binary_lowering(_tensor_op))
for _target, _tensor_op in _UNARY_POINTWISE.items():
    register_lowering(_target)(_unary_lowering(_tensor_op))


# ---------------------------------------------------------------------------
# Compute ops
# ---------------------------------------------------------------------------


@register_lowering(
    [aten.linear.default if aten else None, torch._C._nn.linear],  # type: ignore[arg-type]
    route=OpRoute.COMPUTE,
)
def linear(x: Any, weight: Any, bias: Any = None) -> LoweredOp:
    return LoweredOp(
        LinearOp(x, weight, bias),
        _operands(x, weight, bias),
        {"bias": bias is not None},
    )


@register_lowering(
    [
        aten.matmul.default if aten else None,
        aten.mm.default if aten else None,
        torch.matmul,
        torch.mm,
    ],
    route=OpRoute.COMPUTE,
)
def matmul(x: Any, y: Any) -> LoweredOp:
    return LoweredOp(MatmulOp(x, y), _operands(x, y))


@register_lowering(
    [aten.bmm.default if aten else None, torch.bmm],
    route=OpRoute.COMPUTE,
)
def bmm(x: Any, y: Any) -> LoweredOp:
    return LoweredOp(BMatmulOp(x, y), _operands(x, y))


@register_lowering(
    [
        aten.softmax.int if aten else None,
        aten._softmax.default if aten else None,
        torch.nn.functional.softmax,
    ],
    route=OpRoute.COMPUTE,
)
def softmax(x: Any, dim: int | None = None, *extra: Any, **kwargs: Any) -> LoweredOp:
    dtype = kwargs.pop("dtype", None)
    attrs = dict(kwargs)
    if extra:
        attrs["extra_args"] = extra
    attrs.update({"dim": dim, "dtype": dtype})
    return LoweredOp(SoftmaxOp(x, dims=dim, dtype=dtype), _operands(x), attrs)


@register_lowering(
    [
        aten.dropout.default if aten else None,
        torch.nn.functional.dropout,
    ],
    route=OpRoute.COMPUTE,
)
def dropout(
    x: Any,
    p: float = 0.5,
    training: bool = True,
    inplace: bool = False,
) -> LoweredOp:
    return LoweredOp(
        DropoutOp(x, p, training=training, inplace=inplace),
        _operands(x),
        {"p": p, "training": training, "inplace": inplace},
    )


@register_lowering(
    [aten.embedding.default if aten else None, torch.nn.functional.embedding],
    route=OpRoute.COMPUTE,
)
def embedding(
    x: Any,
    weight: Any,
    padding_idx: int | None = None,
    max_norm: float | None = None,
    norm_type: float = 2.0,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
) -> LoweredOp:
    attrs = {
        "padding_idx": padding_idx,
        "max_norm": max_norm,
        "norm_type": norm_type,
        "scale_grad_by_freq": scale_grad_by_freq,
        "sparse": sparse,
    }
    return LoweredOp(EmbeddingOp(x, weight, **attrs), _operands(x, weight), attrs)


@register_lowering(
    [
        aten.layer_norm.default if aten else None,
        torch.nn.functional.layer_norm,
    ],
    route=OpRoute.COMPUTE,
)
def layer_norm(
    x: Any,
    normalized_shape: Any,
    weight: Any = None,
    bias: Any = None,
    eps: float = 1e-5,
) -> LoweredOp:
    return LoweredOp(
        LayerNormOp(x, normalized_shape, weight, bias, eps),
        _operands(x, weight, bias),
        {
            "normalized_shape": normalized_shape,
            "has_weight": weight is not None,
            "has_bias": bias is not None,
            "eps": eps,
        },
    )


if aten is not None:

    @register_lowering([aten.native_layer_norm.default], route=OpRoute.COMPUTE)
    def native_layer_norm(
        x: Any,
        normalized_shape: Any,
        weight: Any = None,
        bias: Any = None,
        eps: float = 1e-5,
    ) -> LoweredOp:
        """Lower the three-output native form used by AOTAutograd."""
        return LoweredOp(
            LayerNormOp(x, normalized_shape, weight, bias, eps, return_stats=True),
            _operands(x, weight, bias),
            {
                "normalized_shape": normalized_shape,
                "has_weight": weight is not None,
                "has_bias": bias is not None,
                "eps": eps,
                "return_stats": True,
            },
        )


@register_lowering(
    [aten.batch_norm.default if aten else None, torch.nn.functional.batch_norm],
    route=OpRoute.COMPUTE,
)
def batch_norm(
    x: Any,
    running_mean: Any = None,
    running_var: Any = None,
    weight: Any = None,
    bias: Any = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> LoweredOp:
    return LoweredOp(
        BatchNormOp(
            x,
            running_mean,
            running_var,
            weight,
            bias,
            training,
            momentum,
            eps,
        ),
        _operands(x, running_mean, running_var, weight, bias),
        {
            "training": training,
            "momentum": momentum,
            "eps": eps,
        },
    )


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------


def _reduction_lowering(tensor_op: TensorOp) -> Callable[..., LoweredOp]:
    def lower(x: Any, *args: Any, **kwargs: Any) -> LoweredOp:
        dim = kwargs.pop("dim", None)
        keepdim = kwargs.pop("keepdim", False)
        dtype = kwargs.pop("dtype", None)

        if args:
            dim = args[0] if dim is None else dim
        if len(args) > 1 and isinstance(args[1], bool):
            keepdim = args[1]

        attrs = {
            "dim": dim,
            "keepdim": keepdim,
            "dtype": dtype,
        }
        attrs.update(kwargs)
        return LoweredOp(TensorReduceOp(tensor_op, x), _operands(x), attrs)

    return lower


_REDUCTIONS: dict[Any, TensorOp] = {
    torch.mean: TensorOp.Mean,
    torch.sum: TensorOp.Sum,
    torch.prod: TensorOp.Prod,
    torch.max: TensorOp.Max,
    torch.min: TensorOp.Min,
    torch.argmax: TensorOp.ArgMax,
    torch.argmin: TensorOp.ArgMin,
    torch.var: TensorOp.Var,
    torch.std: TensorOp.Std,
    torch.any: TensorOp.Any,
    torch.all: TensorOp.All,
}

if aten is not None:
    _REDUCTIONS.update(
        {
            aten.mean.default: TensorOp.Mean,
            aten.mean.dim: TensorOp.Mean,
            aten.sum.default: TensorOp.Sum,
            aten.sum.dim_IntList: TensorOp.Sum,
            aten.prod.default: TensorOp.Prod,
            aten.prod.dim_int: TensorOp.Prod,
            aten.max.default: TensorOp.Max,
            aten.max.dim: TensorOp.Max,
            aten.min.default: TensorOp.Min,
            aten.min.dim: TensorOp.Min,
            aten.argmax.default: TensorOp.ArgMax,
            aten.argmin.default: TensorOp.ArgMin,
            aten.var.default: TensorOp.Var,
            aten.var.correction: TensorOp.Var,
            aten.var.dim: TensorOp.Var,
            aten.std.default: TensorOp.Std,
            aten.std.correction: TensorOp.Std,
            aten.std.dim: TensorOp.Std,
            aten.any.default: TensorOp.Any,
            aten.any.dim: TensorOp.Any,
            aten.all.default: TensorOp.All,
            aten.all.dim: TensorOp.All,
        }
    )

for _target, _tensor_op in _REDUCTIONS.items():
    register_lowering(_target)(_reduction_lowering(_tensor_op))


# ---------------------------------------------------------------------------
# Layout, views, and indexing
# ---------------------------------------------------------------------------


def _shape_lowering(tensor_op: TensorOp) -> Callable[..., LoweredOp]:
    def lower(x: Any, *args: Any, **kwargs: Any) -> LoweredOp:
        attrs = dict(kwargs)
        if args:
            attrs["args"] = args
        return LoweredOp(ShapeOp(tensor_op, x), _operands(x), attrs)

    return lower


_LAYOUT_OPS: dict[Any, TensorOp] = {
    torch.reshape: TensorOp.Reshape,
    torch.transpose: TensorOp.Transpose,
    torch.unsqueeze: TensorOp.UnSqueeze,
    torch.squeeze: TensorOp.Squeeze,
    torch.flatten: TensorOp.Flatten,
}

if aten is not None:
    _LAYOUT_OPS.update(
        {
            aten.view.default: TensorOp.View,
            aten._unsafe_view.default: TensorOp.View,
            aten.reshape.default: TensorOp.Reshape,
            aten.permute.default: TensorOp.Premute,
            aten.transpose.int: TensorOp.Transpose,
            aten.unsqueeze.default: TensorOp.UnSqueeze,
            aten.squeeze.default: TensorOp.Squeeze,
            aten.squeeze.dim: TensorOp.Squeeze,
            aten.flatten.using_ints: TensorOp.Flatten,
            aten.expand.default: TensorOp.Expand,
            aten.slice.Tensor: TensorOp.Slice,
            aten.repeat.default: TensorOp.Repeat,
            aten.narrow.default: TensorOp.Slice,
        }
    )

for _target, _tensor_op in _LAYOUT_OPS.items():
    register_lowering(_target, route=OpRoute.LAYOUT)(_shape_lowering(_tensor_op))


def _index_lowering(tensor_op: TensorOp) -> Callable[..., LoweredOp]:
    def lower(x: Any, *args: Any, **kwargs: Any) -> LoweredOp:
        attrs = dict(kwargs)
        if args:
            attrs["args"] = args
        # A tensor-list first argument (cat/stack) is the operand list itself,
        # not a single container wrapped around the other arguments.
        tensors = [*x, *args] if isinstance(x, (list, tuple)) else [x, *args]
        return LoweredOp(
            TensorIndexOp(tensor_op, tensors),
            _operands(x, *args),
            attrs,
        )

    return lower


_INDEX_OPS: dict[Any, TensorOp] = {
    torch.gather: TensorOp.Gather,
    torch.cat: TensorOp.Cat,
    torch.stack: TensorOp.Stack,
    torch.split: TensorOp.Split,
    torch.chunk: TensorOp.Chunk,
    torch.where: TensorOp.Where,
}

if aten is not None:
    _INDEX_OPS.update(
        {
            aten.select.int: TensorOp.Index,
            aten.gather.default: TensorOp.Gather,
            aten.cat.default: TensorOp.Cat,
            aten.stack.default: TensorOp.Stack,
            aten.split.Tensor: TensorOp.Split,
            aten.split_with_sizes.default: TensorOp.Split,
            aten.chunk.default: TensorOp.Chunk,
            aten.scatter.src: TensorOp.Scatter,
            aten.scatter.value: TensorOp.Scatter,
            aten.scatter_add.default: TensorOp.ScatterAdd,
            aten.masked_fill.Scalar: TensorOp.MaskedFill,
            aten.masked_fill.Tensor: TensorOp.MaskedFill,
            aten.where.self: TensorOp.Where,
            aten.where.default: TensorOp.Where,
        }
    )

for _target, _tensor_op in _INDEX_OPS.items():
    register_lowering(_target)(_index_lowering(_tensor_op))


# ---------------------------------------------------------------------------
# Dtype and alias-like ops
# ---------------------------------------------------------------------------


@register_lowering(
    [
        aten.to.dtype if aten else None,
        aten.to.device if aten else None,
        aten._to_copy.default if aten else None,
    ],
    route=OpRoute.LAYOUT,
)
def to_dtype(x: Any, *args: Any, **kwargs: Any) -> LoweredOp:
    attrs = dict(kwargs)
    if args:
        attrs["args"] = args
    for argument in args:
        if isinstance(argument, torch.dtype):
            attrs.setdefault("dtype", argument)
            break
    return LoweredOp(
        ShapeOp(TensorOp.ToDtype, x),
        _operands(x),
        attrs,
    )


@register_lowering(
    [
        aten.clone.default if aten else None,
        aten.detach.default if aten else None,
        aten.alias.default if aten else None,
        torch.clone,
        torch.detach,
    ],
    route=OpRoute.LAYOUT,
)
def alias(x: Any, *args: Any, **kwargs: Any) -> LoweredOp:
    attrs = dict(kwargs)
    if args:
        attrs["args"] = args
    return LoweredOp(ShapeOp(TensorOp.View, x), _operands(x), attrs)


# ---------------------------------------------------------------------------
# Methods and modules
# ---------------------------------------------------------------------------

method_lowerings: dict[str, Callable[..., LoweredOp]] = {}


def register_method(name: str) -> Callable[[Callable[..., LoweredOp]], Callable[..., LoweredOp]]:
    def decorator(fn: Callable[..., LoweredOp]) -> Callable[..., LoweredOp]:
        if name in method_lowerings:
            raise ValueError(f"Method lowering already registered for {name!r}")
        method_lowerings[name] = fn
        return fn

    return decorator


for _name, _tensor_op in {
    "view": TensorOp.View,
    "reshape": TensorOp.Reshape,
    "permute": TensorOp.Premute,
    "transpose": TensorOp.Transpose,
    "unsqueeze": TensorOp.UnSqueeze,
    "squeeze": TensorOp.Squeeze,
    "flatten": TensorOp.Flatten,
    "expand": TensorOp.Expand,
    "repeat": TensorOp.Repeat,
    "contiguous": TensorOp.View,
}.items():
    register_method(_name)(_shape_lowering(_tensor_op))


_CAST_DTYPES = {
    "float": torch.float32,
    "double": torch.float64,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "long": torch.int64,
    "int": torch.int32,
    "short": torch.int16,
    "char": torch.int8,
    "bool": torch.bool,
}


def _cast_lowering(method: str) -> Callable[..., LoweredOp]:
    default_dtype = _CAST_DTYPES.get(method)

    def lower(x: Any, *args: Any, **kwargs: Any) -> LoweredOp:
        attrs = dict(kwargs)
        if args:
            attrs["args"] = args

        dtype = kwargs.get("dtype")
        if dtype is None and args:
            first = args[0]
            if isinstance(first, torch.dtype):
                dtype = first
            elif _is_value(first):
                # ``x.to(other)`` / ``x.type_as(other)`` take the dtype of the
                # value; the other tensor is a type hint, not a data operand.
                dtype = first.dtype
        if dtype is None:
            dtype = default_dtype
        if dtype is not None:
            attrs["dtype"] = dtype
        return LoweredOp(ShapeOp(TensorOp.ToDtype, x), _operands(x), attrs)

    return lower


for _name in ("to", "type_as", *_CAST_DTYPES):
    register_method(_name)(_cast_lowering(_name))

register_method("dropout")(
    lambda x, p=0.5, training=True, inplace=False: LoweredOp(
        DropoutOp(x, p, training=training, inplace=inplace),
        _operands(x),
        {"p": p, "training": training, "inplace": inplace},
    )
)
