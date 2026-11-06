"""Shared helpers for Tensor IR shape/dtype inference.

Inference in this module is concrete but not eager: it never materialises a
tensor. Symbolic dimensions may appear as ``str``/``SymDim`` values, in which
case only constraints that can be checked from the values themselves are
enforced. A concrete mismatch always raises, so illegal broadcasts, reshapes,
and contractions fail at graph construction rather than at run time.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch

from gBite.graph import Layout, Meta


def _as_tuple(shape: Any) -> tuple[Any, ...]:
    if shape is None:
        return ()
    if isinstance(shape, tuple):
        return shape
    if isinstance(shape, list):
        return tuple(shape)
    return (shape,)


def _is_concrete(dim: Any) -> bool:
    return isinstance(dim, int) and not isinstance(dim, bool)


def _broadcast_shape(
    *shapes: tuple[Any, ...], env: Any = None
) -> tuple[Any, ...]:
    """Broadcast concrete or symbolic shapes.

    When a :class:`gBite.shape.ShapeEnv` is supplied, unprovable symbolic
    equalities are recorded as constraints instead of being assumed. The
    concrete-only behavior (``env is None``) is unchanged.
    """
    if env is not None:
        from gBite.shape.infer import broadcast_shape

        return broadcast_shape(*shapes, env=env)
    if not shapes:
        return ()
    reverse = [list(reversed(shape)) for shape in shapes]
    ndim = max(len(shape) for shape in reverse)
    out_reverse: list[Any] = []
    for axis in range(ndim):
        dims = [shape[axis] for shape in reverse if axis < len(shape)]
        out_dim: Any = None
        for dim in dims:
            if _is_concrete(dim) and dim == 1:
                continue
            if out_dim is None:
                out_dim = dim
            elif (
                _is_concrete(out_dim)
                and _is_concrete(dim)
                and out_dim != dim
            ):
                raise ValueError(
                    f"Cannot broadcast dimensions {dims} along axis {axis}"
                )
            elif _is_concrete(out_dim) and out_dim == 1:
                out_dim = dim
        out_reverse.append(1 if out_dim is None else out_dim)
    return tuple(reversed(out_reverse))


def promote_dtype(a: torch.dtype, b: torch.dtype | None = None) -> torch.dtype:
    if b is None:
        return a
    try:
        return torch.promote_types(a, b)
    except Exception:
        float_types = {torch.float64, torch.float32, torch.float16, torch.bfloat16}
        if a in float_types or b in float_types:
            order = [torch.float64, torch.float32, torch.float16, torch.bfloat16]
            for dtype in order:
                if a == dtype or b == dtype:
                    return dtype
            return torch.float32
        if a == torch.bool or b == torch.bool:
            return torch.bool
        if a == torch.int64 or b == torch.int64:
            return torch.int64
        if a == torch.int32 or b == torch.int32:
            return torch.int32
        return a


def promote_tensor_scalar(tensor_dtype: torch.dtype, scalar: Any) -> torch.dtype:
    """Promote a tensor dtype against a Python scalar.

    PyTorch treats Python scalars as "wrapped numbers": they participate in
    value promotion but do not upcast a tensor of the same kind. An ``int``
    added to an ``int32`` tensor keeps ``int32``; a ``float`` added to an
    integer tensor produces the default floating dtype.
    """
    if isinstance(scalar, bool):
        return tensor_dtype
    if isinstance(scalar, int):
        if tensor_dtype == torch.bool:
            return torch.int64
        return tensor_dtype
    if isinstance(scalar, float):
        if tensor_dtype == torch.bool or not tensor_dtype.is_floating_point:
            return torch.get_default_dtype()
        return tensor_dtype
    if isinstance(scalar, complex):
        if not tensor_dtype.is_complex:
            return torch.complex64
        return tensor_dtype
    return tensor_dtype


def meta_from_shape_dtype(
    shape: Iterable[Any],
    dtype: torch.dtype,
    device: torch.device | str | None = "cpu",
) -> Meta:
    """Build a Meta, rejecting missing shapes or dtypes.

    ``None`` in a shape means "unknown", which the first stage does not allow:
    inference must be total for every op it accepts.
    """
    shape_tuple = _as_tuple(shape)
    if dtype is None:
        raise ValueError("Tensor IR inference produced a None dtype")
    for axis, dim in enumerate(shape_tuple):
        if dim is None:
            raise ValueError(
                f"Tensor IR inference produced None for axis {axis} of {shape_tuple}"
            )
    return Meta(shape_tuple, dtype, torch.device(device) if device is not None else torch.device("cpu"))


def normalize_dim(dim: int, ndim: int, *, allow_end: bool = False) -> int:
    """Normalize one dimension index, rejecting out-of-range values."""
    if not isinstance(dim, int):
        raise TypeError(f"Expected an integer dimension, got {dim!r}")
    limit = ndim + 1 if allow_end else ndim
    if dim < -limit or dim >= limit:
        raise IndexError(f"Dimension {dim} is out of range for rank {ndim}")
    return dim + ndim if dim < 0 else dim


def normalize_dims(dims: Any, ndim: int) -> tuple[int, ...]:
    """Normalize a dim/list-of-dims argument, rejecting duplicates."""
    if dims is None:
        return tuple(range(ndim))
    if isinstance(dims, int):
        dims_tuple = (normalize_dim(dims, ndim),)
    else:
        dims_tuple = tuple(normalize_dim(dim, ndim) for dim in dims)
    if len(set(dims_tuple)) != len(dims_tuple):
        raise ValueError(f"Duplicate reduction dimensions {dims_tuple}")
    return dims_tuple


def numel(shape: Iterable[Any]) -> int | None:
    total = 1
    for dim in shape:
        if not _is_concrete(dim):
            return None
        total *= dim
    return total


def resolve_reshape(
    current: Iterable[Any],
    requested: Any,
    *,
    allow_zero: bool = False,
    env: Any = None,
) -> tuple[Any, ...]:
    """Resolve a reshape target, including one ``-1`` dimension.

    A concrete input and output must have the same number of elements. A zero
    in the target is treated as "copy this dimension from the input" when
    ``allow_zero`` is set (the PyTorch ``reshape`` convention is otherwise not
    inferred here). When ``env`` is supplied, symbolic matches are proven or
    recorded instead of assumed.
    """
    if env is not None:
        from gBite.shape.infer import resolve_reshape as symbolic_reshape

        return symbolic_reshape(current, requested, allow_zero=allow_zero, env=env)
    current_shape = _as_tuple(current)
    target = list(_as_tuple(requested))
    if not target and current_shape:
        raise ValueError("Reshape target cannot be empty for a non-scalar input")
    if not target:
        target = []
    if not all(isinstance(dim, int) for dim in target):
        return tuple(target)

    source_numel = numel(current_shape)
    if allow_zero and source_numel is not None and 0 in target:
        # Replace a single zero with the source size inferred from the rest.
        known = 1
        for dim in target:
            if dim != 0:
                known *= dim
        for index, dim in enumerate(target):
            if dim == 0:
                if known == 0 or source_numel % known != 0:
                    raise ValueError(
                        f"Cannot infer zero dimension in reshape {target} "
                        f"for shape {current_shape}"
                    )
                target[index] = source_numel // known
                break
    negatives = [index for index, dim in enumerate(target) if dim == -1]
    if len(negatives) > 1:
        raise ValueError(f"Reshape target {target} has more than one -1")
    if negatives:
        known = 1
        for dim in target:
            if dim != -1:
                known *= dim
        if source_numel is None:
            return tuple(target)
        if known == 0 or source_numel % known != 0:
            raise ValueError(
                f"Cannot reshape {current_shape} to {target}: "
                f"{source_numel} is not divisible by {known}"
            )
        target[negatives[0]] = source_numel // known
    if source_numel is not None and numel(target) != source_numel:
        raise ValueError(
            f"Cannot reshape {current_shape} ({source_numel} elements) to "
            f"{target} ({numel(target)} elements)"
        )
    return tuple(target)


def check_matmul_shapes(
    left: Iterable[Any],
    right: Iterable[Any],
    *,
    env: Any = None,
) -> tuple[tuple[Any, ...], tuple[Any, ...], Any]:
    """Return broadcast batch shape, output shape, and the contraction size.

    Follows ``torch.matmul`` for vectors, matrices, and batched inputs. When
    ``env`` is supplied, unprovable symbolic equalities are recorded as
    constraints.
    """
    if env is not None:
        from gBite.shape.infer import check_matmul_shapes as symbolic_matmul

        return symbolic_matmul(left, right, env=env)
    left_shape = list(_as_tuple(left))
    right_shape = list(_as_tuple(right))
    if not left_shape or not right_shape:
        raise ValueError("matmul requires non-scalar operands")

    left_vector = len(left_shape) == 1
    right_vector = len(right_shape) == 1
    left_matrix = left_shape if not left_vector else [1, left_shape[0]]
    right_matrix = right_shape if not right_vector else [right_shape[0], 1]

    left_k = left_matrix[-1]
    right_k = right_matrix[-2]
    if _is_concrete(left_k) and _is_concrete(right_k) and left_k != right_k:
        raise ValueError(
            f"matmul contraction mismatch: {left_shape} x {right_shape} "
            f"({left_k} != {right_k})"
        )

    batch = _broadcast_shape(
        tuple(left_matrix[:-2]), tuple(right_matrix[:-2])
    )
    out = list(batch)
    if not left_vector:
        out.append(left_matrix[-2])
    if not right_vector:
        out.append(right_matrix[-1])
    return tuple(batch), tuple(out), left_k
