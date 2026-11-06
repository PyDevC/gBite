"""Shape inference helpers that consult a :class:`ShapeEnv`.

The M3 Tensor IR helpers infer concrete shapes and reject concrete
incompatibilities. These helpers keep the same guarantees but, when a fact is
not provable, they record the equality/divisibility constraint that a runtime
shape must satisfy instead of silently assuming it. That is the constraint
collection path used by the frontend and by later passes.

Every function fails loudly when the expression cannot be represented. A
symbolic expression is never replaced by ``None``.
"""

from __future__ import annotations

from typing import Any, Iterable

from .env import (
    Dim,
    ShapeEnv,
    ShapeError,
    ShapeExpr,
    SymDim,
    divisible,
    equal,
    evaluate,
    free_symbols,
)


class ShapeInferenceError(ShapeError):
    """A shape pattern is illegal or cannot be represented."""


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


def _numel(shape: Iterable[Any]) -> Dim:
    result: Dim = 1
    for dim in shape:
        result = result * dim  # type: ignore[operator]
    return result


def broadcast_shape(
    *shapes: Iterable[Any],
    env: ShapeEnv | None = None,
) -> tuple[Dim, ...]:
    """Broadcast shapes, adding equality constraints for symbolic axes.

    Two symbolic dimensions are compatible when the environment proves them
    equal. If it cannot, the environment records the equality; a runtime shape
    that violates it is out of class. Concrete dimensions that differ and are
    neither 1 nor equal are an immediate inference error.
    """
    env = env or ShapeEnv()
    shapes = tuple(_as_tuple(shape) for shape in shapes)
    if not shapes:
        return ()
    if any(not shape for shape in shapes[:-1]) and all(shape for shape in shapes):
        # Scalars broadcast against everything; no special case needed, but the
        # empty shape must not be treated as rank mismatch below.
        pass

    reverse = [list(reversed(shape)) for shape in shapes]
    ndim = max(len(shape) for shape in reverse)
    out_reverse: list[Dim] = []
    for axis in range(ndim):
        dims = [shape[axis] for shape in reverse if axis < len(shape)]
        if not dims:
            raise ShapeInferenceError(f"No dimensions on axis {axis}")
        out: Dim | None = None
        for dim in dims:
            if _is_concrete(dim) and dim == 1:
                continue
            if out is None:
                out = dim
                continue
            if env.is_equal(out, dim):
                continue
            if _is_concrete(out) and out == 1:
                out = dim
                continue
            if _is_concrete(dim) and dim == 1:
                continue
            if _is_concrete(out) and _is_concrete(dim):
                raise ShapeInferenceError(
                    f"Cannot broadcast dimensions {dims} along axis {axis}"
                )
            if isinstance(out, (SymDim, ShapeExpr)) and isinstance(dim, (SymDim, ShapeExpr)):
                env.add_constraint(equal(out, dim))
            else:
                raise ShapeInferenceError(
                    f"Cannot prove broadcast equality {out!r} == {dim!r} "
                    f"along axis {axis}"
                )
        out_reverse.append(1 if out is None else out)
    return tuple(reversed(out_reverse))


def check_matmul_shapes(
    left: Iterable[Any],
    right: Iterable[Any],
    *,
    env: ShapeEnv | None = None,
) -> tuple[tuple[Dim, ...], tuple[Dim, ...], Dim]:
    """Return broadcast batch shape, output shape, and contraction size.

    The contraction dimensions must be equal. A symbolic mismatch is recorded
    as an equality constraint; a concrete mismatch raises immediately.
    """
    env = env or ShapeEnv()
    left_shape = list(_as_tuple(left))
    right_shape = list(_as_tuple(right))
    if not left_shape or not right_shape:
        raise ShapeInferenceError("matmul requires non-scalar operands")

    left_vector = len(left_shape) == 1
    right_vector = len(right_shape) == 1
    left_matrix = left_shape if not left_vector else [1, left_shape[0]]
    right_matrix = right_shape if not right_vector else [right_shape[0], 1]

    left_k = left_matrix[-1]
    right_k = right_matrix[-2]
    if not env.is_equal(left_k, right_k):
        if _is_concrete(left_k) and _is_concrete(right_k):
            raise ShapeInferenceError(
                f"matmul contraction mismatch: {left_shape} x {right_shape} "
                f"({left_k} != {right_k})"
            )
        if isinstance(left_k, (SymDim, ShapeExpr)) and isinstance(right_k, (SymDim, ShapeExpr)):
            env.add_constraint(equal(left_k, right_k))
        else:
            raise ShapeInferenceError(
                f"Cannot prove matmul contraction equality {left_k!r} == {right_k!r}"
            )

    batch = broadcast_shape(
        tuple(left_matrix[:-2]), tuple(right_matrix[:-2]), env=env
    )
    out = list(batch)
    if not left_vector:
        out.append(left_matrix[-2])
    if not right_vector:
        out.append(right_matrix[-1])
    return tuple(batch), tuple(out), left_k


def resolve_reshape(
    current: Iterable[Any],
    requested: Any,
    *,
    env: ShapeEnv | None = None,
    allow_zero: bool = False,
) -> tuple[Dim, ...]:
    """Resolve a reshape target with ``-1`` and optional zero handling.

    The element-count equality is proven or recorded as a constraint. A
    symbolic ``-1`` is represented as the quotient of the source element count
    by the known target factors, so it remains a first-class symbolic value.
    """
    env = env or ShapeEnv()
    current_shape = _as_tuple(current)
    target = [_dim_from_target(item) for item in _as_tuple(requested)]
    if not target and current_shape:
        raise ShapeInferenceError("Reshape target cannot be empty for a non-scalar input")

    source_numel = _numel(current_shape)

    if allow_zero and any(_is_concrete(dim) and dim == 0 for dim in target):
        if sum(1 for dim in target if _is_concrete(dim) and dim == 0) > 1:
            raise ShapeInferenceError(f"Reshape target {target} has more than one 0")
        known: Dim = 1
        for dim in target:
            if not (_is_concrete(dim) and dim == 0):
                known = known * dim  # type: ignore[operator]
        inferred: Dim = source_numel // known  # type: ignore[operator]
        target[target.index(0)] = inferred

    negatives = [
        index for index, dim in enumerate(target) if _is_concrete(dim) and dim == -1
    ]
    if len(negatives) > 1:
        raise ShapeInferenceError(f"Reshape target {target} has more than one -1")
    if negatives:
        known = 1
        for index, dim in enumerate(target):
            if index != negatives[0]:
                known = known * dim  # type: ignore[operator]
        if isinstance(known, int) and known == 0:
            raise ShapeInferenceError(f"Cannot infer -1 with a zero-sized factor in {target}")
        if isinstance(known, int):
            if _is_concrete(source_numel) and source_numel % known != 0:
                raise ShapeInferenceError(
                    f"Cannot infer reshape dimension: {source_numel!r} is not "
                    f"divisible by {known!r}"
                )
            if not _is_concrete(source_numel):
                env.add_constraint(divisible(source_numel, known))
        inferred = source_numel // known  # type: ignore[operator]
        target[negatives[0]] = env.simplify(inferred)

    target_numel = _numel(target)
    if not env.is_equal(source_numel, target_numel):
        if env.is_concrete(source_numel) and env.is_concrete(target_numel):
            try:
                if env.evaluate(source_numel) != env.evaluate(target_numel):
                    raise ShapeInferenceError(
                        f"Cannot reshape {tuple(current_shape)} ({source_numel}) to "
                        f"{tuple(target)} ({target_numel})"
                    )
            except ShapeError as exc:
                raise ShapeInferenceError(str(exc)) from exc
        elif isinstance(source_numel, (SymDim, ShapeExpr)) and isinstance(
            target_numel, (SymDim, ShapeExpr)
        ):
            env.add_constraint(equal(source_numel, target_numel))
        else:
            raise ShapeInferenceError(
                f"Cannot prove reshape element count {source_numel!r} == "
                f"{target_numel!r}"
            )
    return tuple(target)


def _dim_from_target(value: Any) -> Dim:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, (SymDim, ShapeExpr)):
        return value
    raise ShapeInferenceError(
        f"Reshape target dimension {value!r} is not an int or symbolic dimension"
    )


def concrete_shape(shape: Iterable[Any], bindings: dict[Any, Any] | None = None) -> tuple[int, ...]:
    """Evaluate a shape under concrete bindings, raising if any symbol is free."""
    supplied = dict(bindings or {})
    result: list[int] = []
    for dim in shape:
        if isinstance(dim, bool):
            result.append(int(dim))
            continue
        if isinstance(dim, int):
            result.append(dim)
            continue
        mapping: dict[Any, Any] = {}
        for symbol in free_symbols(dim):
            if symbol in supplied:
                mapping[symbol] = supplied[symbol]
            elif symbol.id in supplied:
                mapping[symbol] = supplied[symbol.id]
            elif symbol.name in supplied:
                mapping[symbol] = supplied[symbol.name]
        result.append(evaluate(dim, mapping))
    return tuple(result)


def mask_required(
    dim: Any,
    block: int,
    *,
    env: ShapeEnv | None = None,
) -> bool:
    """Return whether a boundary mask is required for ``dim`` at ``block``.

    A mask is elided only when divisibility is proven. This is the decision
    point later consumed by Block IR; it is intentionally conservative.
    """
    env = env or ShapeEnv()
    if _is_concrete(dim):
        return dim % block != 0
    return not env.is_divisible(dim, block)


__all__ = [
    "ShapeInferenceError",
    "broadcast_shape",
    "check_matmul_shapes",
    "resolve_reshape",
    "concrete_shape",
    "mask_required",
]
