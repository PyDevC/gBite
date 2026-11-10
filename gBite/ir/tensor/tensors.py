"""Tensor IR op definitions with shape/dtype inference and reference execution.

Shapes are inferred from the operation and its semantic attributes without
materialising tensors. Reference execution uses PyTorch on the same operation,
which keeps parity checks honest: if inference and execution disagree, the
graph is wrong.

Illegal broadcasts, reshapes, and contractions raise during inference. A
``None`` dimension or dtype is never produced.
"""

from __future__ import annotations

import math
import numbers
from enum import Enum, auto
from typing import Any, Iterable

import torch

from gBite.graph import Meta

from .common import (
    _as_tuple,
    _broadcast_shape,
    _is_concrete,
    check_matmul_shapes,
    meta_from_shape_dtype,
    normalize_dim,
    normalize_dims,
    promote_dtype,
    promote_tensor_scalar,
    resolve_reshape,
)


class TensorType:
    def __init__(self, dtype: torch.dtype, shape):
        self.dtype = dtype
        self.shape = shape


class TensorView:
    def __init__(self, tensor: TensorType):
        self.view_of = tensor


class TensorOp(Enum):
    # Pointwise ops
    Add = auto()
    Sub = auto()
    Mul = auto()
    Div = auto()
    Pow = auto()
    LT = auto()
    GT = auto()
    LE = auto()
    GE = auto()
    EQ = auto()
    NE = auto()
    TanH = auto()
    Tanh = auto()  # alias

    # Shape ops
    View = auto()
    Reshape = auto()
    Flatten = auto()
    Squeeze = auto()
    Unsqueeze = auto()
    UnSqueeze = auto()  # alias for compatibility
    Transpose = auto()
    Permute = auto()
    Premute = auto()  # alias
    Expand = auto()
    Repeat = auto()
    Slice = auto()
    BroadcastTo = auto()

    # Tensor Construction ops
    Tensor = auto()
    Empty = auto()
    Zeros = auto()
    Ones = auto()
    Full = auto()
    Arange = auto()
    ToDtype = auto()

    # Tensor Index ops
    Index = auto()
    IndexPut = auto()
    Gather = auto()
    EmbeddingLookup = auto()
    Scatter = auto()
    ScatterAdd = auto()
    MaskedFill = auto()
    Where = auto()
    Cat = auto()
    Stack = auto()
    Split = auto()
    Chunk = auto()

    # Tensor Reduce ops
    Sum = auto()
    Mean = auto()
    Prod = auto()
    Max = auto()
    Min = auto()
    ArgMax = auto()
    ArgMin = auto()
    Var = auto()
    Std = auto()
    Any = auto()
    All = auto()

    # Additional unary/binary pointwise ops
    Neg = auto()
    Exp = auto()
    Log = auto()
    Sqrt = auto()
    Erf = auto()
    Sigmoid = auto()
    Relu = auto()
    Gelu = auto()
    Silu = auto()
    Reciprocal = auto()
    Abs = auto()
    Cos = auto()
    Sin = auto()
    Rsqrt = auto()
    FloorDiv = auto()
    Softmax = auto()
    LayerNorm = auto()
    Embedding = auto()
    Linear = auto()
    Matmul = auto()
    BatchMatmul = auto()


_MISSING = object()

_COMPARISONS = {
    TensorOp.LT,
    TensorOp.GT,
    TensorOp.LE,
    TensorOp.GE,
    TensorOp.EQ,
    TensorOp.NE,
}

_FLOAT_RESULT_UNARY = {
    TensorOp.Exp,
    TensorOp.Log,
    TensorOp.Sqrt,
    TensorOp.Erf,
    TensorOp.Sigmoid,
    TensorOp.Gelu,
    TensorOp.Silu,
    TensorOp.Cos,
    TensorOp.Sin,
    TensorOp.Rsqrt,
    TensorOp.TanH,
    TensorOp.Tanh,
    TensorOp.Reciprocal,
}


def _get(attrs: dict[str, Any], op: Any, name: str, default: Any = _MISSING) -> Any:
    if name in attrs:
        return attrs[name]
    if hasattr(op, name):
        return getattr(op, name)
    if default is not _MISSING:
        return default
    raise ValueError(f"{type(op).__name__}.{name} is missing")


def _args(attrs: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(attrs.get("args", ()))


def _repeat_dims(attrs: dict[str, Any], op: Any) -> tuple[Any, ...]:
    """Normalize ``Tensor.repeat`` sizes from the method and aten forms.

    The method form passes one positional integer per dimension, as in
    ``x.repeat(1, 128, 1)``.  The aten form passes a single sequence, as in
    ``aten.repeat(x, [1, 128, 1])``.
    """

    repeats = attrs.get("repeats", getattr(op, "repeats", None))
    if repeats is not None:
        return tuple(repeats)
    args = _args(attrs)
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return tuple(args[0])
    return tuple(args)


def _shape_target(op: Any, attrs: dict[str, Any]) -> tuple[Any, ...] | None:
    if "shape" in attrs:
        return _as_tuple(attrs["shape"])
    if hasattr(op, "shape"):
        return _as_tuple(getattr(op, "shape"))
    args = _args(attrs)
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return _as_tuple(args[0])
    if args and all(isinstance(arg, int) for arg in args):
        return tuple(args)
    return None


def _dims_arg(op: Any, attrs: dict[str, Any], name: str = "dims") -> tuple[int, ...] | None:
    args = _args(attrs)
    value = attrs.get(name, getattr(op, name, _MISSING))
    if value is _MISSING:
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            value = args[0]
        elif args and all(isinstance(arg, int) for arg in args):
            value = args
        else:
            value = None
    if value is None:
        return None
    if isinstance(value, int):
        return (value,)
    return tuple(value)


def _int_arg(op: Any, attrs: dict[str, Any], name: str, default: Any = _MISSING) -> Any:
    value = attrs.get(name, getattr(op, name, _MISSING))
    if value is not _MISSING:
        return value
    args = _args(attrs)
    if args and isinstance(args[0], int):
        return args[0]
    if default is not _MISSING:
        return default
    raise ValueError(f"{type(op).__name__}.{name} is missing")


def _float_result_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype.is_floating_point:
        return dtype
    return torch.get_default_dtype()


def _is_tensor_like(value: Any) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype")


class _BaseTensorOp:
    def structural_attrs(self) -> dict[str, Any]:
        attrs = {}
        for key, value in vars(self).items():
            if key.startswith("_"):
                continue
            if key == "op" and isinstance(value, Enum):
                attrs[key] = value.name
                continue
            attrs[key] = value
        return attrs

    def decompose(self) -> list[Any]:
        return []

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:  # type: ignore[override]
        raise NotImplementedError

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        raise NotImplementedError


class PointwiseOp(_BaseTensorOp):
    def __init__(
        self,
        op: TensorOp,
        tensor: Any = None,
        other: Any = None,
        inplace: bool = False,
        **kwargs: Any,
    ):
        self.op = op
        self.tensor = tensor
        self.other = other
        self.inplace = inplace
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        if not operands:
            raise ValueError("PointwiseOp requires at least one operand")
        first = operands[0]
        shape = _as_tuple(first.shape)
        dtype = first.dtype
        device = first.device
        env = attrs.get("shape_env")

        if self.op == TensorOp.Where:
            if len(operands) != 3:
                raise ValueError("Where requires condition, true, and false operands")
            condition, true_value, false_value = operands
            shape = _broadcast_shape(
                _as_tuple(condition.shape),
                _as_tuple(true_value.shape),
                _as_tuple(false_value.shape),
                env=env,
            )
            dtype = promote_dtype(true_value.dtype, false_value.dtype)
        elif len(operands) >= 2:
            second = operands[1]
            shape = _broadcast_shape(shape, _as_tuple(second.shape), env=env)
            dtype = promote_dtype(dtype, second.dtype)
        elif self.other is not None and not _is_tensor_like(self.other):
            dtype = promote_tensor_scalar(dtype, self.other)

        if self.op in _COMPARISONS:
            dtype = torch.bool
        elif self.op == TensorOp.Div:
            dtype = _float_result_dtype(dtype)
        elif self.op in _FLOAT_RESULT_UNARY:
            dtype = _float_result_dtype(dtype)

        return [meta_from_shape_dtype(shape, dtype, device)]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        op = self.op
        if op == TensorOp.Where:
            return torch.where(arrays[0].bool(), arrays[1], arrays[2])

        scalar = self.other if len(arrays) == 1 and not _is_tensor_like(self.other) else None
        operand = arrays[0]
        second = arrays[1] if len(arrays) >= 2 else scalar
        if scalar is not None and getattr(self, "scalar_first", False):
            # ``0.5 * x`` / ``1 - x``: the constant was written first.
            operand, second = second, operand

        if op == TensorOp.Add:
            return operand + second
        if op == TensorOp.Sub:
            return operand - second
        if op == TensorOp.Mul:
            return operand * second
        if op == TensorOp.Div:
            return operand / second
        if op == TensorOp.FloorDiv:
            return torch.div(operand, second, rounding_mode="floor")
        if op == TensorOp.Pow:
            return operand ** second
        if op == TensorOp.LT:
            return operand < second
        if op == TensorOp.GT:
            return operand > second
        if op == TensorOp.LE:
            return operand <= second
        if op == TensorOp.GE:
            return operand >= second
        if op == TensorOp.EQ:
            return operand == second
        if op == TensorOp.NE:
            return operand != second
        if op == TensorOp.Neg:
            return -operand
        if op == TensorOp.Exp:
            return torch.exp(operand)
        if op == TensorOp.Log:
            return torch.log(operand)
        if op == TensorOp.Sqrt:
            return torch.sqrt(operand)
        if op == TensorOp.Erf:
            return torch.erf(operand)
        if op == TensorOp.Sigmoid:
            return torch.sigmoid(operand)
        if op == TensorOp.Relu:
            return torch.relu(operand)
        if op == TensorOp.Gelu:
            return torch.nn.functional.gelu(
                operand, approximate=_gelu_approximate(attrs)
            )
        if op == TensorOp.Silu:
            return torch.nn.functional.silu(operand)
        if op in (TensorOp.TanH, TensorOp.Tanh):
            return torch.tanh(operand)
        if op == TensorOp.Reciprocal:
            return torch.reciprocal(operand)
        if op == TensorOp.Abs:
            return torch.abs(operand)
        if op == TensorOp.Cos:
            return torch.cos(operand)
        if op == TensorOp.Sin:
            return torch.sin(operand)
        if op == TensorOp.Rsqrt:
            return torch.rsqrt(operand)
        raise NotImplementedError(f"PointwiseOp.forward not implemented for {op}")


class TensorContractionOp(_BaseTensorOp):
    """A Tensor IR contraction primitive.

    ``Matmul`` follows ``torch.matmul`` broadcasting semantics. ``BatchMatmul``
    follows the stricter ``torch.bmm`` contract used by ``BMatmulOp``.
    """

    def __init__(
        self,
        op: TensorOp = TensorOp.Matmul,
        left: Any = None,
        right: Any = None,
        **kwargs: Any,
    ):
        if op not in (TensorOp.Matmul, TensorOp.BatchMatmul):
            raise ValueError(f"Unsupported contraction kind {op!r}")
        self.op = op
        self.left = left
        self.right = right
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        if len(operands) < 2:
            raise ValueError("Contraction requires two operands")
        left, right = operands[0], operands[1]
        if left.dtype != right.dtype:
            raise ValueError(
                f"Contraction operands have different dtypes: "
                f"{left.dtype} and {right.dtype}"
            )

        if self.op == TensorOp.BatchMatmul:
            left_shape = _as_tuple(left.shape)
            right_shape = _as_tuple(right.shape)
            if len(left_shape) != 3 or len(right_shape) != 3:
                raise ValueError(
                    f"bmm requires rank-3 operands, got {left_shape} and {right_shape}"
                )
            if left_shape[0] != right_shape[0]:
                raise ValueError(
                    f"bmm batch mismatch: {left_shape[0]} != {right_shape[0]}"
                )
            if left_shape[2] != right_shape[1]:
                raise ValueError(
                    f"bmm contraction mismatch: {left_shape[2]} != {right_shape[1]}"
                )
            output = (left_shape[0], left_shape[1], right_shape[2])
        else:
            _, output, _ = check_matmul_shapes(
                left.shape, right.shape, env=attrs.get("shape_env")
            )

        return [meta_from_shape_dtype(output, left.dtype, left.device)]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        if self.op == TensorOp.BatchMatmul:
            return torch.bmm(arrays[0], arrays[1])
        return torch.matmul(arrays[0], arrays[1])


class ShapeOp(_BaseTensorOp):
    def __init__(self, op: TensorOp, tensor: Any = None, **kwargs: Any):
        self.op = op
        self.tensor = tensor
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        if not operands:
            raise ValueError("ShapeOp requires an operand")
        first = operands[0]
        shape = list(_as_tuple(first.shape))
        dtype = first.dtype
        device = first.device
        op = self.op

        if op in (TensorOp.View, TensorOp.Reshape):
            target = _shape_target(self, attrs)
            if target is not None:
                shape = list(
                    resolve_reshape(shape, target, env=attrs.get("shape_env"))
                )
        elif op in (TensorOp.Permute, TensorOp.Premute):
            dims = _dims_arg(self, attrs)
            if dims is None:
                raise ValueError("Permute requires dims")
            normalized = tuple(normalize_dim(dim, len(shape)) for dim in dims)
            if len(normalized) != len(shape) or len(set(normalized)) != len(normalized):
                raise ValueError(f"Invalid permutation {dims} for shape {tuple(shape)}")
            shape = [shape[dim] for dim in normalized]
        elif op == TensorOp.Transpose:
            args = _args(attrs)
            dim0 = attrs.get("dim0", getattr(self, "dim0", args[0] if len(args) > 0 else 0))
            dim1 = attrs.get("dim1", getattr(self, "dim1", args[1] if len(args) > 1 else 1))
            dim0 = normalize_dim(int(dim0), len(shape))
            dim1 = normalize_dim(int(dim1), len(shape))
            shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
        elif op == TensorOp.Squeeze:
            dim = attrs.get("dim", getattr(self, "dim", _MISSING))
            args = _args(attrs)
            if dim is _MISSING and args and isinstance(args[0], int):
                dim = args[0]
            if dim is _MISSING or dim is None:
                shape = [size for size in shape if not (_is_concrete(size) and size == 1)]
            else:
                dim = normalize_dim(int(dim), len(shape))
                if _is_concrete(shape[dim]) and shape[dim] == 1:
                    shape.pop(dim)
        elif op in (TensorOp.Unsqueeze, TensorOp.UnSqueeze):
            dim = _int_arg(self, attrs, "dim", 0)
            dim = normalize_dim(int(dim), len(shape), allow_end=True)
            shape.insert(dim, 1)
        elif op in (TensorOp.Expand, TensorOp.BroadcastTo):
            sizes = attrs.get("sizes", getattr(self, "sizes", None))
            if sizes is None:
                args = _args(attrs)
                sizes = args[0] if args else None
            if sizes is None:
                raise ValueError("Expand requires target sizes")
            sizes = tuple(sizes)
            if len(sizes) < len(shape):
                raise ValueError(f"Expand sizes {sizes} have lower rank than {tuple(shape)}")
            aligned = [1] * (len(sizes) - len(shape)) + shape
            for axis, (source, target) in enumerate(zip(aligned, sizes)):
                if _is_concrete(target) and target == -1:
                    continue
                if (
                    _is_concrete(source)
                    and _is_concrete(target)
                    and source != target
                    and source != 1
                ):
                    raise ValueError(
                        f"Cannot expand {tuple(shape)} to {sizes} at axis {axis}"
                    )
            shape = [source if target == -1 else target for source, target in zip(aligned, sizes)]
        elif op == TensorOp.Repeat:
            repeats = _repeat_dims(attrs, self)
            if not repeats:
                raise ValueError("Repeat requires repeats")
            repeats = tuple(repeats)
            if len(repeats) < len(shape):
                raise ValueError(
                    f"Repeat {repeats} has fewer dimensions than rank {len(shape)}"
                )
            # ``Tensor.repeat`` aligns repeats to the trailing dimensions and
            # prepends size-one dimensions when more repeats are given.
            shape = [1] * (len(repeats) - len(shape)) + shape
            shape = [size * repeat for size, repeat in zip(shape, repeats)]
        elif op == TensorOp.Flatten:
            args = _args(attrs)
            start_dim = attrs.get(
                "start_dim", getattr(self, "start_dim", args[0] if len(args) > 0 else 0)
            )
            end_dim = attrs.get(
                "end_dim", getattr(self, "end_dim", args[1] if len(args) > 1 else -1)
            )
            start_dim = normalize_dim(int(start_dim), len(shape))
            end_dim = normalize_dim(int(end_dim), len(shape))
            if start_dim > end_dim:
                raise ValueError(f"Invalid flatten range {start_dim}..{end_dim}")
            flat = 1
            concrete = True
            for size in shape[start_dim : end_dim + 1]:
                if _is_concrete(size):
                    flat *= size
                else:
                    concrete = False
            if concrete:
                shape = shape[:start_dim] + [flat] + shape[end_dim + 1 :]
        elif op == TensorOp.Slice:
            shape = list(_slice_shape(shape, attrs))
        elif op == TensorOp.ToDtype:
            dtype = _to_dtype(self, attrs, dtype)

        return [meta_from_shape_dtype(tuple(shape), dtype, device)]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        attrs = attrs or {}
        tensor = arrays[0]
        op = self.op

        if op in (TensorOp.View, TensorOp.Reshape):
            target = _shape_target(self, attrs)
            return tensor.reshape(tuple(target)) if target is not None else tensor
        if op in (TensorOp.Permute, TensorOp.Premute):
            dims = _dims_arg(self, attrs)
            return tensor.permute(*dims)
        if op == TensorOp.Transpose:
            args = _args(attrs)
            dim0 = attrs.get("dim0", getattr(self, "dim0", args[0] if len(args) > 0 else 0))
            dim1 = attrs.get("dim1", getattr(self, "dim1", args[1] if len(args) > 1 else 1))
            return tensor.transpose(int(dim0), int(dim1))
        if op == TensorOp.Squeeze:
            dim = attrs.get("dim", getattr(self, "dim", _MISSING))
            args = _args(attrs)
            if dim is _MISSING and args and isinstance(args[0], int):
                dim = args[0]
            if dim is _MISSING or dim is None:
                return tensor.squeeze()
            return tensor.squeeze(int(dim))
        if op in (TensorOp.Unsqueeze, TensorOp.UnSqueeze):
            dim = _int_arg(self, attrs, "dim", 0)
            return tensor.unsqueeze(int(dim))
        if op in (TensorOp.Expand, TensorOp.BroadcastTo):
            sizes = attrs.get("sizes", getattr(self, "sizes", None))
            if sizes is None:
                args = _args(attrs)
                sizes = args[0]
            return tensor.expand(tuple(sizes))
        if op == TensorOp.Repeat:
            repeats = _repeat_dims(attrs, self)
            return tensor.repeat(tuple(repeats))
        if op == TensorOp.Flatten:
            args = _args(attrs)
            start_dim = attrs.get(
                "start_dim", getattr(self, "start_dim", args[0] if len(args) > 0 else 0)
            )
            end_dim = attrs.get(
                "end_dim", getattr(self, "end_dim", args[1] if len(args) > 1 else -1)
            )
            return tensor.flatten(int(start_dim), int(end_dim))
        if op == TensorOp.Slice:
            index = _slice_index(attrs)
            return tensor[index]
        if op == TensorOp.ToDtype:
            target = _to_dtype(self, attrs, tensor.dtype)
            return tensor.to(target)
        raise NotImplementedError(f"ShapeOp.forward not implemented for {op}")


class TensorConstructOp(_BaseTensorOp):
    def __init__(self, op: TensorOp, tensor_like: Any = None, **kwargs: Any):
        self.op = op
        self.tensor_like = tensor_like
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        dtype = attrs.get("dtype", getattr(self, "dtype", None))
        device = attrs.get("device", getattr(self, "device", "cpu"))
        if device is None and operands:
            device = operands[0].device
        if self.op == TensorOp.Arange:
            start, end, step, dtype = _arange_params(self, attrs, dtype)
            if dtype is None:
                dtype = _default_arange_dtype(start, end, step)
            count = _arange_length(start, end, step)
            return [meta_from_shape_dtype((count,), dtype, device)]

        shape = attrs.get("shape", getattr(self, "shape", None))
        if shape is None and operands:
            shape = operands[0].shape
        if shape is None:
            raise ValueError(f"{type(self).__name__} requires a shape")
        if dtype is None:
            if operands:
                dtype = operands[0].dtype
            else:
                dtype = torch.get_default_dtype()
        return [meta_from_shape_dtype(_as_tuple(shape), dtype, device)]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        attrs = attrs or {}
        dtype = attrs.get("dtype", getattr(self, "dtype", None))
        device = attrs.get("device", getattr(self, "device", None))
        if self.op == TensorOp.Arange:
            start, end, step, dtype = _arange_params(self, attrs, dtype)
            if dtype is None:
                dtype = _default_arange_dtype(start, end, step)
            return torch.arange(start, end, step, dtype=dtype, device=device)
        shape = attrs.get("shape", getattr(self, "shape", None))
        if shape is None and arrays:
            shape = arrays[0].shape
        if dtype is None:
            dtype = torch.get_default_dtype()
        if self.op == TensorOp.Zeros:
            return torch.zeros(tuple(shape), dtype=dtype, device=device)
        if self.op == TensorOp.Ones:
            return torch.ones(tuple(shape), dtype=dtype, device=device)
        if self.op == TensorOp.Empty:
            return torch.empty(tuple(shape), dtype=dtype, device=device)
        if self.op == TensorOp.Full:
            fill = attrs.get("fill_value", getattr(self, "fill_value", 0))
            return torch.full(tuple(shape), fill, dtype=dtype, device=device)
        raise NotImplementedError(f"TensorConstructOp.forward not implemented for {self.op}")


class TensorIndexOp(_BaseTensorOp):
    def __init__(self, op: TensorOp, tensors: Any = None, **kwargs: Any):
        self.op = op
        self.tensors = tensors
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        if not operands:
            raise ValueError("TensorIndexOp requires operands")
        op = self.op
        if op in (TensorOp.Split, TensorOp.Chunk):
            return _split_metas(op, operands[0], attrs)
        if op == TensorOp.Cat:
            return [_cat_meta(operands, attrs)]
        if op == TensorOp.Stack:
            return [_stack_meta(operands, attrs)]
        if op == TensorOp.EmbeddingLookup:
            if len(operands) < 2:
                raise ValueError("EmbeddingLookup requires indices and weight")
            indices, weight = operands[0], operands[1]
            weight_shape = _as_tuple(weight.shape)
            if len(weight_shape) != 2:
                raise ValueError(
                    f"EmbeddingLookup weight must be rank 2, got {weight_shape}"
                )
            if indices.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    f"EmbeddingLookup indices must be integer, got {indices.dtype}"
                )
            output = _as_tuple(indices.shape) + (weight_shape[1],)
            return [meta_from_shape_dtype(output, weight.dtype, weight.device)]

        first = operands[0]
        shape = _as_tuple(first.shape)
        dtype = first.dtype
        device = first.device

        if op == TensorOp.Gather:
            if len(operands) < 2:
                raise ValueError("Gather requires input and index")
            index = operands[1]
            dim = _dim_from_attrs(attrs, default=0)
            dim = normalize_dim(dim, len(shape))
            if len(index.shape) != len(shape):
                raise ValueError(
                    f"Gather index rank {len(index.shape)} must equal input rank {len(shape)}"
                )
            for axis, (source, target) in enumerate(zip(shape, index.shape)):
                if axis != dim and _is_concrete(source) and _is_concrete(target) and target > source:
                    raise ValueError(
                        f"Gather index shape {index.shape} exceeds input {shape} at axis {axis}"
                    )
            shape = _as_tuple(index.shape)
            dtype = first.dtype
        elif op == TensorOp.Where:
            if len(operands) != 3:
                raise ValueError("Where requires condition, true, and false operands")
            shape = _broadcast_shape(
                _as_tuple(operands[0].shape),
                _as_tuple(operands[1].shape),
                _as_tuple(operands[2].shape),
                env=attrs.get("shape_env"),
            )
            dtype = promote_dtype(operands[1].dtype, operands[2].dtype)
        elif op in (TensorOp.Scatter, TensorOp.ScatterAdd):
            if len(operands) < 2:
                raise ValueError("Scatter requires input and index")
            index = operands[1]
            dim = _dim_from_attrs(attrs, default=0)
            dim = normalize_dim(dim, len(shape))
            if len(index.shape) != len(shape):
                raise ValueError("Scatter index rank must equal input rank")
            for axis, (source, target) in enumerate(zip(shape, index.shape)):
                if axis != dim and _is_concrete(source) and _is_concrete(target) and target > source:
                    raise ValueError("Scatter index shape exceeds input shape")
        elif op == TensorOp.MaskedFill:
            if len(operands) < 2:
                raise ValueError("MaskedFill requires input and mask")
            shape = _broadcast_shape(
                shape, _as_tuple(operands[1].shape), env=attrs.get("shape_env")
            )
            dtype = first.dtype
            if len(operands) >= 3:
                # PyTorch's tensor overload accepts only a zero-dimensional
                # fill value; a shaped value fails in eager execution.
                if len(_as_tuple(operands[2].shape)) != 0:
                    raise ValueError(
                        "MaskedFill value tensor must be zero-dimensional, got "
                        f"{_as_tuple(operands[2].shape)}"
                    )
        elif op == TensorOp.Index:
            select = _select_params(attrs)
            if select is not None:
                dim, position = select
                dim = normalize_dim(dim, len(shape))
                size = shape[dim]
                if _is_concrete(size) and (position < -size or position >= size):
                    raise IndexError(
                        f"select index {position} is out of range for dimension "
                        f"of size {size}"
                    )
                shape = shape[:dim] + shape[dim + 1 :]
            else:
                index = attrs.get("index", getattr(self, "index", None))
                if index is None:
                    raise NotImplementedError(
                        "Index requires an 'index' attribute or select arguments"
                    )
                shape = _index_shape(shape, index)
        else:
            raise NotImplementedError(f"TensorIndexOp.infer_output_meta not implemented for {op}")

        return [meta_from_shape_dtype(shape, dtype, device)]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        attrs = attrs or {}
        op = self.op
        if op == TensorOp.Split:
            split_size, dim = _split_params(attrs)
            return tuple(torch.split(arrays[0], split_size, dim=dim))
        if op == TensorOp.Chunk:
            chunks, dim = _chunk_params(attrs)
            return tuple(torch.chunk(arrays[0], chunks, dim=dim))
        if op == TensorOp.Cat:
            dim = _dim_from_attrs(attrs, default=0)
            return torch.cat(list(arrays), dim=dim)
        if op == TensorOp.Stack:
            dim = _dim_from_attrs(attrs, default=0)
            return torch.stack(list(arrays), dim=dim)
        if op == TensorOp.Gather:
            dim = _dim_from_attrs(attrs, default=0)
            return torch.gather(arrays[0], dim, arrays[1])
        if op == TensorOp.EmbeddingLookup:
            return torch.nn.functional.embedding(
                arrays[0],
                arrays[1],
                padding_idx=attrs.get(
                    "padding_idx", getattr(self, "padding_idx", None)
                ),
                max_norm=attrs.get("max_norm", getattr(self, "max_norm", None)),
                norm_type=attrs.get("norm_type", getattr(self, "norm_type", 2.0)),
                scale_grad_by_freq=attrs.get(
                    "scale_grad_by_freq",
                    getattr(self, "scale_grad_by_freq", False),
                ),
                sparse=attrs.get("sparse", getattr(self, "sparse", False)),
            )
        if op == TensorOp.Where:
            return torch.where(arrays[0].bool(), arrays[1], arrays[2])
        if op in (TensorOp.Scatter, TensorOp.ScatterAdd):
            dim = _dim_from_attrs(attrs, default=0)
            result = arrays[0].clone()
            if len(arrays) >= 3:
                source = arrays[2]
                if op == TensorOp.ScatterAdd:
                    return result.scatter_add(dim, arrays[1], source)
                return result.scatter(dim, arrays[1], source)
            value = _argument_after_values(attrs, len(arrays))
            if op == TensorOp.ScatterAdd:
                return result.scatter_add(dim, arrays[1], value)
            return result.scatter(dim, arrays[1], value)
        if op == TensorOp.MaskedFill:
            if len(arrays) >= 3:
                value = arrays[2]
            else:
                value = _argument_after_values(attrs, len(arrays))
            return arrays[0].masked_fill(arrays[1].bool(), value)
        if op == TensorOp.Index:
            select = _select_params(attrs)
            if select is not None:
                dim, position = select
                return arrays[0].select(int(dim), int(position))
            index = attrs.get("index", getattr(self, "index", None))
            return arrays[0][index]
        raise NotImplementedError(f"TensorIndexOp.forward not implemented for {op}")


class TensorReduceOp(_BaseTensorOp):
    def __init__(self, op: TensorOp, tensor: Any = None, **kwargs: Any):
        self.op = op
        self.tensor = tensor
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        if not operands:
            raise ValueError("TensorReduceOp requires an operand")
        first = operands[0]
        shape = list(_as_tuple(first.shape))
        dtype = first.dtype
        device = first.device
        op = self.op

        dim = attrs.get("dim", getattr(self, "dim", _MISSING))
        if dim is _MISSING:
            dim = attrs.get("dims", getattr(self, "dims", None))
        keepdim = bool(attrs.get("keepdim", getattr(self, "keepdim", False)))
        dtype_override = attrs.get("dtype", getattr(self, "dtype", None))

        normalized_dims = normalize_dims(dim, len(shape)) if dim is not None else None
        output_shape = _reduced_shape(shape, normalized_dims, keepdim)
        output_dtype = _reduction_dtype(op, dtype, dtype_override)

        if op in (TensorOp.ArgMax, TensorOp.ArgMin):
            output_dtype = torch.int64
        elif op in (TensorOp.Any, TensorOp.All):
            output_dtype = torch.bool
        elif op in (TensorOp.Max, TensorOp.Min) and normalized_dims is not None:
            values = meta_from_shape_dtype(tuple(output_shape), output_dtype, device)
            indices = meta_from_shape_dtype(tuple(output_shape), torch.int64, device)
            return [values, indices]

        return [meta_from_shape_dtype(tuple(output_shape), output_dtype, device)]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        attrs = attrs or {}
        tensor = arrays[0]
        op = self.op
        dim = attrs.get("dim", getattr(self, "dim", _MISSING))
        if dim is _MISSING:
            dim = attrs.get("dims", getattr(self, "dims", None))
        keepdim = bool(attrs.get("keepdim", getattr(self, "keepdim", False)))
        dtype_override = attrs.get("dtype", getattr(self, "dtype", None))

        if op == TensorOp.Sum:
            if dim is None:
                return torch.sum(tensor, dtype=dtype_override)
            return torch.sum(tensor, dim=dim, keepdim=keepdim, dtype=dtype_override)
        if op == TensorOp.Mean:
            if dim is None:
                return torch.mean(tensor, dtype=dtype_override)
            return torch.mean(tensor, dim=dim, keepdim=keepdim, dtype=dtype_override)
        if op == TensorOp.Prod:
            if dim is None:
                return torch.prod(tensor, dtype=dtype_override)
            return torch.prod(tensor, dim=dim, keepdim=keepdim, dtype=dtype_override)
        if op in (TensorOp.Max, TensorOp.Min):
            function = torch.max if op == TensorOp.Max else torch.min
            if dim is None:
                return function(tensor)
            return function(tensor, dim=dim, keepdim=keepdim)
        if op in (TensorOp.ArgMax, TensorOp.ArgMin):
            function = torch.argmax if op == TensorOp.ArgMax else torch.argmin
            if dim is None:
                return function(tensor)
            return function(tensor, dim=dim, keepdim=keepdim)
        if op in (TensorOp.Var, TensorOp.Std):
            function = torch.var if op == TensorOp.Var else torch.std
            correction = attrs.get("correction", attrs.get("unbiased", None))
            if isinstance(correction, bool):
                correction = 1 if correction else 0
            if dim is None:
                if correction is None:
                    return function(tensor)
                return function(tensor, correction=correction)
            if correction is None:
                return function(tensor, dim=dim, keepdim=keepdim)
            return function(
                tensor, dim=dim, keepdim=keepdim, correction=correction
            )
        if op == TensorOp.Any:
            if dim is None:
                return torch.any(tensor)
            return torch.any(tensor, dim=dim, keepdim=keepdim)
        if op == TensorOp.All:
            if dim is None:
                return torch.all(tensor)
            return torch.all(tensor, dim=dim, keepdim=keepdim)
        raise NotImplementedError(f"TensorReduceOp.forward not implemented for {op}")


# ---------------------------------------------------------------------------
# Shared shape helpers
# ---------------------------------------------------------------------------


def _reduced_shape(shape: list[Any], dims: tuple[int, ...] | None, keepdim: bool) -> list[Any]:
    if dims is None:
        # PyTorch ignores ``keepdim`` when every dimension is reduced.
        return []
    result = list(shape)
    if keepdim:
        for dim in dims:
            result[dim] = 1
    else:
        for dim in sorted(dims, reverse=True):
            result.pop(dim)
    return result


def _reduction_dtype(
    op: TensorOp, dtype: torch.dtype, override: torch.dtype | None
) -> torch.dtype:
    if override is not None:
        return override
    if op in (TensorOp.Mean, TensorOp.Var, TensorOp.Std):
        return _float_result_dtype(dtype)
    if op in (TensorOp.Sum, TensorOp.Prod) and not dtype.is_floating_point:
        return torch.int64
    return dtype


def _dim_from_attrs(attrs: dict[str, Any], *, default: int | None) -> int:
    dim = attrs.get("dim", _MISSING)
    if dim is _MISSING:
        args = _args(attrs)
        if args and isinstance(args[0], int):
            dim = args[0]
        else:
            dim = default
    if dim is None:
        raise ValueError("Operation requires a dimension")
    return int(dim)


def _select_params(attrs: dict[str, Any]) -> tuple[int, int] | None:
    """Return ``(dim, index)`` for ``aten.select.int``-style arguments."""
    args = _args(attrs)
    if len(args) >= 2 and isinstance(args[0], int) and isinstance(args[1], int):
        return int(args[0]), int(args[1])
    return None


def _slice_params(attrs: dict[str, Any]) -> tuple[int, Any, Any, int]:
    args = _args(attrs)
    if "dim" in attrs:
        dim = int(attrs["dim"])
        start = attrs.get("start", None)
        end = attrs.get("end", None)
        step = attrs.get("step", 1)
        step = 1 if step is None else int(step)
        return dim, start, end, step
    if len(args) >= 4:
        step = 1 if args[3] is None else int(args[3])
        return int(args[0]), args[1], args[2], step
    if len(args) == 3:
        # aten.narrow.default: (dim, start, length)
        return int(args[0]), int(args[1]), int(args[1]) + int(args[2]), 1
    if len(args) == 2:
        return int(args[0]), args[1], None, 1
    raise ValueError(f"Cannot parse slice arguments {args!r}")


def _slice_shape(shape: list[Any], attrs: dict[str, Any]) -> tuple[Any, ...]:
    dim, start, end, step = _slice_params(attrs)
    if step == 0:
        raise ValueError("Slice step cannot be zero")
    dim = normalize_dim(dim, len(shape))
    size = shape[dim]
    if not _is_concrete(size):
        return tuple(shape)
    start = 0 if start is None else (int(start) + size if int(start) < 0 else int(start))
    end = size if end is None else (int(end) + size if int(end) < 0 else int(end))
    start = max(0, min(start, size))
    end = max(0, min(end, size))
    if step > 0:
        length = max(0, (end - start + step - 1) // step)
    else:
        raise ValueError("Negative slice steps are not supported in the first stage")
    result = list(shape)
    result[dim] = length
    return tuple(result)


def _slice_index(attrs: dict[str, Any]) -> tuple[Any, ...]:
    dim, start, end, step = _slice_params(attrs)
    index: list[Any] = [slice(None)] * dim
    index.append(slice(start, end, step))
    return tuple(index)


def _split_params(attrs: dict[str, Any]) -> tuple[int | list[int], int]:
    args = _args(attrs)
    if not args:
        raise ValueError("Split requires a split size or sections")
    split_size = args[0]
    dim = int(args[1]) if len(args) > 1 else int(attrs.get("dim", 0))
    return split_size, dim


def _chunk_params(attrs: dict[str, Any]) -> tuple[int, int]:
    args = _args(attrs)
    if not args:
        raise ValueError("Chunk requires a chunk count")
    chunks = int(args[0])
    dim = int(args[1]) if len(args) > 1 else int(attrs.get("dim", 0))
    return chunks, dim


def _split_metas(op: TensorOp, first: Any, attrs: dict[str, Any]) -> list[Meta]:
    shape = list(_as_tuple(first.shape))
    dtype = first.dtype
    device = first.device
    if op == TensorOp.Split:
        split_size, dim = _split_params(attrs)
        dim = normalize_dim(dim, len(shape))
        if isinstance(split_size, int):
            if split_size <= 0:
                raise ValueError("Split size must be positive")
            remaining = shape[dim]
            if not _is_concrete(remaining):
                raise ValueError("Cannot infer split sizes for a symbolic dimension")
            sizes = []
            while remaining > 0:
                chunk = min(split_size, remaining)
                sizes.append(chunk)
                remaining -= chunk
        else:
            sizes = [int(size) for size in split_size]
            if _is_concrete(shape[dim]) and sum(sizes) != shape[dim]:
                raise ValueError(
                    f"Split sections {sizes} do not cover dimension {shape[dim]}"
                )
    else:
        chunks, dim = _chunk_params(attrs)
        dim = normalize_dim(dim, len(shape))
        if chunks <= 0:
            raise ValueError("Chunk count must be positive")
        total = shape[dim]
        if not _is_concrete(total):
            raise ValueError("Cannot infer chunk sizes for a symbolic dimension")
        chunk_size = (total + chunks - 1) // chunks
        if total == 0:
            # PyTorch returns one empty chunk for a zero-sized dimension.
            sizes = [0]
        elif chunk_size == 0:
            sizes = []
        else:
            count = (total + chunk_size - 1) // chunk_size
            sizes = [chunk_size] * count
            sizes[-1] = total - chunk_size * (count - 1)

    metas = []
    for size in sizes:
        out_shape = list(shape)
        out_shape[dim] = size
        metas.append(meta_from_shape_dtype(tuple(out_shape), dtype, device))
    return metas


def _cat_meta(operands: list[Any], attrs: dict[str, Any]) -> Meta:
    dim = _dim_from_attrs(attrs, default=0)
    first_shape = list(_as_tuple(operands[0].shape))
    dim = normalize_dim(dim, len(first_shape))
    total = 0
    for operand in operands:
        shape = _as_tuple(operand.shape)
        if len(shape) != len(first_shape):
            raise ValueError("Cat operands must have equal rank")
        for axis, (left, right) in enumerate(zip(first_shape, shape)):
            if axis == dim:
                continue
            if _is_concrete(left) and _is_concrete(right) and left != right:
                raise ValueError(f"Cat operands differ at axis {axis}: {left} != {right}")
        if not _is_concrete(shape[dim]):
            raise ValueError("Cannot infer cat length for a symbolic dimension")
        total += shape[dim]
    out_shape = list(first_shape)
    out_shape[dim] = total
    return meta_from_shape_dtype(tuple(out_shape), operands[0].dtype, operands[0].device)


def _stack_meta(operands: list[Any], attrs: dict[str, Any]) -> Meta:
    first_shape = _as_tuple(operands[0].shape)
    for operand in operands[1:]:
        if _as_tuple(operand.shape) != first_shape:
            raise ValueError("Stack operands must have identical shapes")
    dim = _dim_from_attrs(attrs, default=0)
    dim = normalize_dim(dim, len(first_shape), allow_end=True)
    out_shape = list(first_shape)
    out_shape.insert(dim, len(operands))
    return meta_from_shape_dtype(
        tuple(out_shape), operands[0].dtype, operands[0].device
    )


def _index_shape(shape: Iterable[Any], index: Any) -> tuple[Any, ...]:
    shape_list = list(_as_tuple(shape))
    if index is None:
        return tuple(shape_list)
    if not isinstance(index, tuple):
        index = (index,)
    result: list[Any] = []
    axis = 0
    seen_ellipsis = False
    for item in index:
        if item is Ellipsis:
            if seen_ellipsis:
                raise ValueError("Only one ellipsis is allowed in an index")
            seen_ellipsis = True
            remaining = len(shape_list) - axis
            consumed = len([part for part in index if part is not None and part is not Ellipsis])
            result.extend(shape_list[axis : axis + remaining - consumed])
            axis += remaining - consumed
            continue
        if item is None:
            result.append(1)
            continue
        if axis >= len(shape_list):
            raise IndexError("Too many indices")
        if isinstance(item, slice):
            if not _is_concrete(shape_list[axis]):
                result.append(shape_list[axis])
            else:
                size = shape_list[axis]
                step = item.step or 1
                start = 0 if item.start is None else item.start
                stop = size if item.stop is None else item.stop
                if start < 0:
                    start += size
                if stop < 0:
                    stop += size
                result.append(max(0, (min(stop, size) - min(start, size) + step - 1) // step))
            axis += 1
            continue
        if isinstance(item, bool):
            raise NotImplementedError("Boolean mask indexing is not inferred in the first stage")
        if isinstance(item, int):
            axis += 1
            continue
        raise NotImplementedError(f"Unsupported index element {item!r}")
    result.extend(shape_list[axis:])
    return tuple(result)


def _arange_params(
    op: Any, attrs: dict[str, Any], dtype: torch.dtype | None
) -> tuple[Any, Any, Any, torch.dtype | None]:
    args = _args(attrs)
    if len(args) >= 3:
        start, end, step = args[0], args[1], args[2]
        if len(args) >= 4 and dtype is None:
            dtype = args[3]
    elif len(args) == 2:
        start, end, step = args[0], args[1], 1
    elif len(args) == 1:
        start, end, step = 0, args[0], 1
    else:
        start = attrs.get("start", getattr(op, "start", 0))
        end = attrs.get("end", getattr(op, "end", _MISSING))
        step = attrs.get("step", getattr(op, "step", 1))
        if end is _MISSING:
            raise ValueError("Arange requires an end value")
    return start, end, step, dtype


def _default_arange_dtype(start: Any, end: Any, step: Any) -> torch.dtype:
    if any(isinstance(value, float) for value in (start, end, step)):
        return torch.get_default_dtype()
    return torch.int64


def _arange_length(start: Any, end: Any, step: Any) -> int:
    if not all(isinstance(value, (int, float)) for value in (start, end, step)):
        raise ValueError("Cannot infer symbolic arange length")
    if step == 0:
        raise ValueError("Arange step cannot be zero")
    length = math.ceil((end - start) / step)
    return max(0, int(length))


def _to_dtype(op: Any, attrs: dict[str, Any], current: torch.dtype) -> torch.dtype:
    dtype = attrs.get("dtype", getattr(op, "dtype", None))
    if isinstance(dtype, torch.dtype):
        return dtype
    for argument in _args(attrs):
        if isinstance(argument, torch.dtype):
            return argument
    if "dtype" in attrs and isinstance(attrs["dtype"], torch.dtype):
        return attrs["dtype"]
    return current


def _gelu_approximate(attrs: dict[str, Any]) -> str:
    value = attrs.get("approximate")
    return value if value in {"none", "tanh"} else "none"


def _argument_after_values(attrs: dict[str, Any], value_count: int) -> Any:
    """Find the first scalar following the tensor arguments in a call."""
    seen_tensor = False
    for argument in _args(attrs):
        if _is_tensor_like(argument):
            seen_tensor = True
            continue
        if seen_tensor:
            return argument
    return None
