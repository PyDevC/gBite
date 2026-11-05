"""Comparison helpers for reference execution.

Tensor IR reference tests compare three things:

* inference against the eager PyTorch operation,
* the interpreter against eager PyTorch,
* two compiled graphs against each other.

All three want the same rules: dtype-aware tolerances, exact matching for
integral and boolean results, NaN/Inf awareness, and recursion through tuples
and lists for multi-output operations.
"""

from __future__ import annotations

from typing import Any

import torch


# Default tolerances follow the precision of the result dtype. Integer and
# boolean results are compared exactly; a tolerance for them is meaningless.
_DEFAULT_TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float64: (1e-7, 1e-9),
    torch.float32: (1e-4, 1e-5),
    torch.float16: (1e-2, 1e-2),
    torch.bfloat16: (2e-2, 2e-2),
    torch.complex128: (1e-7, 1e-9),
    torch.complex64: (1e-4, 1e-5),
}


def default_tolerances(dtype: torch.dtype) -> tuple[float, float]:
    """Return ``(rtol, atol)`` for a result dtype."""
    if dtype in _DEFAULT_TOLERANCES:
        return _DEFAULT_TOLERANCES[dtype]
    if dtype.is_complex:
        return _DEFAULT_TOLERANCES[torch.complex64]
    if dtype.is_floating_point:
        return _DEFAULT_TOLERANCES[torch.float32]
    return (0.0, 0.0)


def compare(
    actual: Any,
    expected: Any,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    equal_nan: bool = True,
    check_dtype: bool = True,
) -> bool:
    """Return True when ``actual`` matches ``expected`` recursively.

    Tuples and lists are compared element by element. Scalars are promoted to
    zero-dimensional tensors so one code path covers tensors, numbers, and
    multi-output results.
    """
    try:
        _assert_allclose(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            equal_nan=equal_nan,
            check_dtype=check_dtype,
            path="output",
        )
    except AssertionError:
        return False
    return True


def assert_allclose(
    actual: Any,
    expected: Any,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    equal_nan: bool = True,
    check_dtype: bool = True,
    msg: str | None = None,
) -> None:
    """Raise ``AssertionError`` when ``actual`` differs from ``expected``."""
    prefix = f"{msg}: " if msg else ""
    try:
        _assert_allclose(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            equal_nan=equal_nan,
            check_dtype=check_dtype,
            path="output",
        )
    except AssertionError as exc:
        raise AssertionError(f"{prefix}{exc}") from None


def _assert_allclose(
    actual: Any,
    expected: Any,
    *,
    rtol: float | None,
    atol: float | None,
    equal_nan: bool,
    check_dtype: bool,
    path: str,
) -> None:
    if isinstance(expected, (tuple, list)):
        if not isinstance(actual, (tuple, list)):
            raise AssertionError(
                f"{path}: expected {type(expected).__name__}, "
                f"got {type(actual).__name__}"
            )
        if len(actual) != len(expected):
            raise AssertionError(
                f"{path}: expected {len(expected)} value(s), got {len(actual)}"
            )
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            _assert_allclose(
                actual_item,
                expected_item,
                rtol=rtol,
                atol=atol,
                equal_nan=equal_nan,
                check_dtype=check_dtype,
                path=f"{path}[{index}]",
            )
        return

    if isinstance(actual, (tuple, list)):
        raise AssertionError(
            f"{path}: expected a single value, got {type(actual).__name__}"
        )

    actual_tensor = _to_tensor(actual)
    expected_tensor = _to_tensor(expected)

    if actual_tensor.shape != expected_tensor.shape:
        raise AssertionError(
            f"{path}: shape mismatch: expected {tuple(expected_tensor.shape)}, "
            f"got {tuple(actual_tensor.shape)}"
        )
    if check_dtype and actual_tensor.dtype != expected_tensor.dtype:
        raise AssertionError(
            f"{path}: dtype mismatch: expected {expected_tensor.dtype}, "
            f"got {actual_tensor.dtype}"
        )

    expected_dtype = expected_tensor.dtype
    resolved_rtol, resolved_atol = default_tolerances(expected_dtype)
    if rtol is not None:
        resolved_rtol = rtol
    if atol is not None:
        resolved_atol = atol

    if not (expected_dtype.is_floating_point or expected_dtype.is_complex):
        if not torch.equal(actual_tensor, expected_tensor):
            mismatches = _mismatch_count(actual_tensor, expected_tensor)
            raise AssertionError(
                f"{path}: {mismatches} mismatched value(s) for dtype "
                f"{expected_dtype}"
            )
        return

    close = torch.isclose(
        actual_tensor,
        expected_tensor,
        rtol=resolved_rtol,
        atol=resolved_atol,
        equal_nan=equal_nan,
    )
    if bool(close.all()):
        return

    mismatches = _mismatch_count(actual_tensor, expected_tensor, close=close)
    difference = (actual_tensor - expected_tensor).abs()
    finite = difference[torch.isfinite(difference)]
    max_difference = (
        float(finite.max()) if finite.numel() else float("inf")
    )
    raise AssertionError(
        f"{path}: {mismatches} mismatched value(s): "
        f"max abs difference {max_difference:.6g} "
        f"(rtol={resolved_rtol:g}, atol={resolved_atol:g})"
    )


def _to_tensor(value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().cpu()
    return torch.as_tensor(value)


def _mismatch_count(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    close: torch.Tensor | None = None,
) -> int:
    if close is None:
        close = actual == expected
    return int((~close).sum().item())
