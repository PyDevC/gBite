"""Optional arity and operand-type contracts for graph operations.

An operation may declare a :class:`Signature` to make its operand count, output
count, and accepted operand dtypes explicit. Operations without a signature are
left alone; the graph only enforces contracts that the operation states.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import torch

from .errors import GraphError


# The maximum is exclusive when it is an int, matching range()/slice semantics.
Arity = int | tuple[int, int | None]
DTypeSpec = torch.dtype | tuple[torch.dtype, ...] | None


@dataclass(frozen=True)
class Signature:
    """Declared operand/output arity and operand dtypes for an operation.

    ``operands`` is either an exact count or a ``(min, max)`` pair where ``max``
    is ``None`` for an unbounded upper limit. ``operand_dtypes``, when present,
    must contain one entry per operand; an entry may be a dtype, a tuple of
    accepted dtypes, or ``None`` to accept any dtype.
    """

    operands: Arity | None = None
    outputs: int | None = None
    operand_dtypes: tuple[DTypeSpec, ...] | None = None

    def __post_init__(self) -> None:
        if self.operands is not None:
            if isinstance(self.operands, int):
                if self.operands < 0:
                    raise GraphError("Signature.operands must be non-negative")
            elif (
                isinstance(self.operands, tuple)
                and len(self.operands) == 2
                and isinstance(self.operands[0], int)
                and (
                    self.operands[1] is None
                    or isinstance(self.operands[1], int)
                )
                and self.operands[0] >= 0
                and (
                    self.operands[1] is None
                    or self.operands[1] >= self.operands[0]
                )
            ):
                pass
            else:
                raise GraphError(
                    "Signature.operands must be an int or (min, max) with "
                    f"max=None for unbounded, got {self.operands!r}"
                )
        if self.outputs is not None and (
            not isinstance(self.outputs, int) or self.outputs < 0
        ):
            raise GraphError(
                f"Signature.outputs must be a non-negative int, got {self.outputs!r}"
            )
        if self.operand_dtypes is not None:
            if not isinstance(self.operand_dtypes, tuple):
                raise GraphError(
                    "Signature.operand_dtypes must be a tuple, got "
                    f"{type(self.operand_dtypes).__name__}"
                )
            for spec in self.operand_dtypes:
                _check_dtype_spec(spec)


def validate_signature(
    op: Any,
    operands: Iterable[Any],
    output_count: int,
    *,
    error_type: type[Exception] = GraphError,
    node_name: str | None = None,
) -> None:
    """Validate an operation's declared signature.

    ``error_type`` lets callers raise construction errors (``GraphError``) or
    verification errors (``GraphVerifyError``) from the same checks.
    """
    signature = getattr(op, "signature", None)
    if signature is None:
        return
    if not isinstance(signature, Signature):
        raise error_type(
            f"{node_name or type(op).__name__} has an invalid signature "
            f"{signature!r}; expected a Signature"
        )

    operands = list(operands)
    label = node_name or type(op).__name__

    if signature.operands is not None and not _arity_matches(
        len(operands), signature.operands
    ):
        raise error_type(
            f"{label} expects {_describe_arity(signature.operands)} operand(s), "
            f"got {len(operands)}"
        )

    if signature.outputs is not None and output_count != signature.outputs:
        raise error_type(
            f"{label} expects {signature.outputs} output(s), got {output_count}"
        )

    if signature.operand_dtypes is not None:
        if len(signature.operand_dtypes) != len(operands):
            raise error_type(
                f"{label} declares operand types for "
                f"{len(signature.operand_dtypes)} operand(s), but has {len(operands)}"
            )
        for index, (operand, spec) in enumerate(
            zip(operands, signature.operand_dtypes)
        ):
            if spec is None:
                continue
            allowed = spec if isinstance(spec, tuple) else (spec,)
            actual = getattr(operand, "dtype", None)
            if actual not in allowed:
                expected = ", ".join(str(dtype) for dtype in allowed)
                raise error_type(
                    f"{label} operand {index} expects dtype {expected}, "
                    f"got {actual}"
                )


def _check_dtype_spec(spec: DTypeSpec) -> None:
    if spec is None or isinstance(spec, torch.dtype):
        return
    if isinstance(spec, tuple) and spec and all(
        isinstance(dtype, torch.dtype) for dtype in spec
    ):
        return
    raise GraphError(
        "Signature operand dtype specs must be a torch.dtype, a non-empty "
        f"tuple of dtypes, or None, got {spec!r}"
    )


def _arity_matches(actual: int, expected: Arity) -> bool:
    if isinstance(expected, int):
        return actual == expected
    minimum, maximum = expected
    return actual >= minimum and (maximum is None or actual <= maximum)


def _describe_arity(expected: Arity) -> str:
    if isinstance(expected, int):
        return str(expected)
    minimum, maximum = expected
    if maximum is None:
        return f"at least {minimum}"
    if minimum == maximum:
        return str(minimum)
    return f"between {minimum} and {maximum}"
