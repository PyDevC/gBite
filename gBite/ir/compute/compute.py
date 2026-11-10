"""Compute IR ops: semantic tensor operations with inference and references."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from gBite.graph import Meta
from gBite.ir.tensor import (
    PointwiseOp,
    ShapeOp,
    TensorContractionOp,
    TensorIndexOp,
    TensorOp,
    TensorReduceOp,
)
from gBite.ir.tensor.common import (
    _as_tuple,
    check_matmul_shapes,
    meta_from_shape_dtype,
    normalize_dim,
    normalize_dims,
    promote_dtype,
)


@dataclass(frozen=True)
class OperandRef:
    """Reference one of the compute node's original operands by position."""

    index: int


@dataclass(frozen=True)
class ResultRef:
    """Reference an output slot produced by an earlier decomposition step."""

    step: int
    slot: int = 0


@dataclass(frozen=True)
class DecompositionStep:
    """One primitive node in a decomposition recipe.

    ``operands`` contains :class:`OperandRef` and :class:`ResultRef` entries.
    The decomposition pass resolves them against the original node and the
    values produced by earlier steps.
    """

    op: Any
    operands: tuple[Any, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)
    output_names: str | tuple[str, ...] | None = None


@dataclass(frozen=True)
class Decomposition:
    """A deterministic primitive subgraph and its replacement outputs.

    ``results`` is aligned with the semantic output slots of the original op,
    in their original order. It is not aligned with ``Node.outputs`` after a
    dead-slot prune; the pass maps each surviving output to its recorded
    :attr:`gBite.graph.Node.output_indices` entry.
    """

    steps: tuple[DecompositionStep, ...]
    results: tuple[Any, ...]


class _BaseComputeOp:
    # Marker used by the decomposition pass: every semantic op is a compute
    # op, and the pass must not let one through silently.
    is_compute_op = True

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        raise NotImplementedError

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        raise NotImplementedError

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition | None:
        """Return the primitive replacement, or ``None`` to retain the op.

        A ``None`` result is only legal when the op carries an explicit
        ``retain = True`` marker; the pass rejects silent retention.
        """
        raise NotImplementedError(f"{type(self).__name__} has no decomposition")

    def schedule(self, target: Any = None, shape_env: Any = None) -> Any:
        """Direct scheduling hook; explicit no-op until Block IR exists."""
        return None

    def can_fuse(self, producer_or_consumer: Any = None, shape_env: Any = None) -> bool:
        return True

    def structural_attrs(self) -> dict[str, Any]:
        attrs = {}
        for key, value in vars(self).items():
            if key.startswith("_"):
                continue
            attrs[key] = value
        return attrs


def _first(operands: list[Any]) -> Any:
    if not operands:
        raise ValueError("Operation requires at least one tensor operand")
    return operands[0]


def _same_meta(operands: list[Any], dtype: torch.dtype | None = None) -> Meta:
    first = _first(operands)
    return meta_from_shape_dtype(
        first.shape, first.dtype if dtype is None else dtype, first.device
    )


def _matmul_dtype(left: Any, right: Any) -> torch.dtype:
    if left.dtype != right.dtype:
        raise ValueError(
            f"Matmul operands have different dtypes: {left.dtype} and {right.dtype}"
        )
    return left.dtype


def _operand_dtype(
    operands: list[Any] | None, index: int, fallback: Any
) -> torch.dtype | None:
    """Read an operand dtype from the graph view, falling back to the op field."""
    if operands is not None and index < len(operands):
        dtype = getattr(operands[index], "dtype", None)
        if dtype is not None:
            return dtype
    return getattr(fallback, "dtype", None)


def _accumulation_dtype(dtype: torch.dtype | None) -> torch.dtype | None:
    """Reduction accumulation dtype for softmax and layer norm."""
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


class SoftmaxOp(_BaseComputeOp):
    def __init__(
        self,
        tensor: Any = None,
        dims: int | None = None,
        dim: int | None = None,
        dtype: Any = None,
        **kwargs: Any,
    ):
        self.tensor = tensor
        self.dims = dim if dim is not None else dims
        self.dtype = dtype
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)

    def _dim(self, attrs: dict[str, Any], ndim: int) -> int:
        dim = attrs.get("dim", attrs.get("dims", self.dims))
        if dim is None:
            dim = -1
        return normalize_dim(int(dim), ndim)

    def _dtype(self, attrs: dict[str, Any], current: torch.dtype) -> torch.dtype:
        dtype = attrs.get("dtype", self.dtype)
        return dtype if isinstance(dtype, torch.dtype) else current

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        first = _first(operands)
        self._dim(attrs, len(_as_tuple(first.shape)))
        return [_same_meta(operands, self._dtype(attrs, first.dtype))]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        attrs = attrs or {}
        first = arrays[0]
        dim = self._dim(attrs, first.dim())
        dtype = self._dtype(attrs, first.dtype)
        return torch.softmax(first, dim=dim, dtype=dtype)

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition:
        dim = self.dims if self.dims is not None else -1
        input_dtype = _operand_dtype(operands, 0, self.tensor)
        requested = self.dtype if isinstance(self.dtype, torch.dtype) else None

        if requested is not None:
            compute_dtype = requested
            output_dtype = requested
        else:
            compute_dtype = _accumulation_dtype(input_dtype)
            output_dtype = input_dtype

        steps: list[DecompositionStep] = []
        current: Any = OperandRef(0)
        if compute_dtype is not None and compute_dtype != input_dtype:
            steps.append(
                DecompositionStep(
                    ShapeOp(TensorOp.ToDtype, dtype=compute_dtype), (current,)
                )
            )
            current = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(
                TensorReduceOp(TensorOp.Max, dim=dim, keepdim=True), (current,)
            )
        )
        maximum = ResultRef(len(steps) - 1, 0)

        steps.append(DecompositionStep(PointwiseOp(TensorOp.Sub), (current, maximum)))
        shifted = ResultRef(len(steps) - 1, 0)

        steps.append(DecompositionStep(PointwiseOp(TensorOp.Exp), (shifted,)))
        exponent = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(
                TensorReduceOp(TensorOp.Sum, dim=dim, keepdim=True), (exponent,)
            )
        )
        total = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(PointwiseOp(TensorOp.Div), (exponent, total))
        )
        result = ResultRef(len(steps) - 1, 0)

        if output_dtype is not None and output_dtype != compute_dtype:
            steps.append(
                DecompositionStep(
                    ShapeOp(TensorOp.ToDtype, dtype=output_dtype), (result,)
                )
            )
            result = ResultRef(len(steps) - 1, 0)

        return Decomposition(tuple(steps), (result,))


class MatmulOp(_BaseComputeOp):
    def __init__(self, x_tensor: Any = None, y_tensor: Any = None, **kwargs: Any):
        self.x_tensor = x_tensor
        self.y_tensor = y_tensor
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        if len(operands) < 2:
            raise ValueError("Matmul requires two operands")
        left, right = operands[0], operands[1]
        _, output, _ = check_matmul_shapes(
            left.shape, right.shape, env=attrs.get("shape_env")
        )
        return [
            meta_from_shape_dtype(
                output, _matmul_dtype(left, right), left.device
            )
        ]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        return torch.matmul(arrays[0], arrays[1])

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition:
        return Decomposition(
            (
                DecompositionStep(
                    TensorContractionOp(TensorOp.Matmul),
                    (OperandRef(0), OperandRef(1)),
                ),
            ),
            (ResultRef(0, 0),),
        )


class BMatmulOp(_BaseComputeOp):
    """Batched matrix multiply with ``torch.bmm``'s strict rank contract."""

    def __init__(self, x_tensor: Any = None, y_tensor: Any = None, **kwargs: Any):
        self.x_tensor = x_tensor
        self.y_tensor = y_tensor
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        if len(operands) < 2:
            raise ValueError("Batched matmul requires two operands")
        left, right = operands[0], operands[1]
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
        if left_shape[2] != right_shape[2 - 1]:
            raise ValueError(
                f"bmm contraction mismatch: {left_shape[2]} != {right_shape[1]}"
            )
        output = (left_shape[0], left_shape[1], right_shape[2])
        return [
            meta_from_shape_dtype(
                output, _matmul_dtype(left, right), left.device
            )
        ]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        return torch.bmm(arrays[0], arrays[1])

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition:
        return Decomposition(
            (
                DecompositionStep(
                    TensorContractionOp(TensorOp.BatchMatmul),
                    (OperandRef(0), OperandRef(1)),
                ),
            ),
            (ResultRef(0, 0),),
        )


class BatchedMatmulOp(BMatmulOp):
    """Broadcasting batched matmul (``torch.matmul`` semantics)."""

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        if len(operands) < 2:
            raise ValueError("Batched matmul requires two operands")
        left, right = operands[0], operands[1]
        _, output, _ = check_matmul_shapes(
            left.shape, right.shape, env=attrs.get("shape_env")
        )
        return [
            meta_from_shape_dtype(
                output, _matmul_dtype(left, right), left.device
            )
        ]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        return torch.matmul(arrays[0], arrays[1])

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition:
        return Decomposition(
            (
                DecompositionStep(
                    TensorContractionOp(TensorOp.Matmul),
                    (OperandRef(0), OperandRef(1)),
                ),
            ),
            (ResultRef(0, 0),),
        )


class LinearOp(_BaseComputeOp):
    def __init__(
        self,
        tensor: Any = None,
        weight: Any = None,
        bias: Any = None,
        **kwargs: Any,
    ):
        self.tensor = tensor
        self.weight = weight
        self.bias = bias
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        if len(operands) < 2:
            raise ValueError("Linear requires input and weight")
        x, weight = operands[0], operands[1]
        x_shape = _as_tuple(x.shape)
        weight_shape = _as_tuple(weight.shape)
        if len(weight_shape) != 2:
            raise ValueError(f"Linear weight must be rank 2, got {weight_shape}")
        if not x_shape:
            raise ValueError("Linear input must have rank >= 1")
        if x_shape[-1] != weight_shape[1]:
            raise ValueError(
                f"Linear input features {x_shape[-1]} do not match weight "
                f"features {weight_shape[1]}"
            )
        if len(operands) == 3:
            bias_shape = _as_tuple(operands[2].shape)
            if bias_shape != (weight_shape[0],):
                raise ValueError(
                    f"Linear bias shape {bias_shape} does not match "
                    f"output features {weight_shape[0]}"
                )
        return [
            meta_from_shape_dtype(
                tuple(x_shape[:-1]) + (weight_shape[0],), x.dtype, x.device
            )
        ]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        bias = arrays[2] if len(arrays) >= 3 else None
        return torch.nn.functional.linear(arrays[0], arrays[1], bias)

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition:
        if self.weight is None:
            raise ValueError("Linear decomposition requires a weight operand")

        steps: list[DecompositionStep] = [
            DecompositionStep(
                ShapeOp(TensorOp.Transpose, dim0=0, dim1=1), (OperandRef(1),)
            ),
            DecompositionStep(
                TensorContractionOp(
                    TensorOp.Matmul, transposed_weight="view"
                ),
                (OperandRef(0), ResultRef(0, 0)),
            ),
        ]
        result: Any = ResultRef(1, 0)

        if self.bias is not None:
            steps.append(
                DecompositionStep(
                    PointwiseOp(TensorOp.Add), (result, OperandRef(2))
                )
            )
            result = ResultRef(len(steps) - 1, 0)

        return Decomposition(tuple(steps), (result,))


class LayerNormOp(_BaseComputeOp):
    def __init__(
        self,
        tensor: Any = None,
        normalized_shape: Any = None,
        weight: Any = None,
        bias: Any = None,
        eps: float = 1e-5,
        return_stats: bool = False,
        **kwargs: Any,
    ):
        self.tensor = tensor
        self.normalized_shape = normalized_shape
        self.weight = weight
        self.bias = bias
        self.eps = eps
        self.return_stats = return_stats
        for key, value in kwargs.items():
            setattr(self, key, value)

    def _normalized_shape(self, attrs: dict[str, Any]) -> tuple[int, ...]:
        shape = attrs.get("normalized_shape", self.normalized_shape)
        if shape is None:
            raise ValueError("LayerNorm requires normalized_shape")
        return _as_tuple(shape)

    def _affine_operands(
        self, operands: list[Any], attrs: dict[str, Any]
    ) -> tuple[Any, Any, Any]:
        """Return ``(input, weight, bias)`` from the filtered operand list.

        Optional operands are dropped from the graph, so a positional read
        cannot assume that weight and bias occupy indices 1 and 2. The
        ``has_weight``/``has_bias`` attrs recorded by the frontend disambiguate
        the roles; direct construction can infer them from the op fields.
        """
        has_weight = bool(attrs.get("has_weight", self.weight is not None))
        has_bias = bool(attrs.get("has_bias", self.bias is not None))
        index = 1
        weight = None
        bias = None
        if has_weight:
            if index >= len(operands):
                raise ValueError("LayerNorm declares a weight operand but none was given")
            weight = operands[index]
            index += 1
        if has_bias:
            if index >= len(operands):
                raise ValueError("LayerNorm declares a bias operand but none was given")
            bias = operands[index]
            index += 1
        return operands[0], weight, bias

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        first, weight, bias = self._affine_operands(operands, attrs)
        input_shape = _as_tuple(first.shape)
        normalized = self._normalized_shape(attrs)
        if len(normalized) > len(input_shape):
            raise ValueError(
                f"LayerNorm normalized_shape {normalized} is longer than input {input_shape}"
            )
        if len(normalized) == 0:
            raise ValueError("LayerNorm requires a non-empty normalized_shape")
        if tuple(input_shape[-len(normalized) :]) != tuple(normalized):
            raise ValueError(
                f"LayerNorm normalized_shape {normalized} does not match "
                f"input trailing shape {input_shape}"
            )
        if weight is not None:
            weight_shape = _as_tuple(weight.shape)
            if weight_shape != tuple(normalized):
                raise ValueError(
                    f"LayerNorm weight shape {weight_shape} does not match {normalized}"
                )
        if bias is not None:
            bias_shape = _as_tuple(bias.shape)
            if bias_shape != tuple(normalized):
                raise ValueError(
                    f"LayerNorm bias shape {bias_shape} does not match {normalized}"
                )
        output = meta_from_shape_dtype(input_shape, first.dtype, first.device)
        if not self.return_stats:
            return [output]
        # ``native_layer_norm`` returns statistics with the normalized axes
        # kept as size-1 dimensions, and in the accumulation dtype (fp32 for
        # half and bfloat16 inputs).
        stats_shape = (
            tuple(input_shape[: -len(normalized)]) + (1,) * len(normalized)
            if normalized
            else input_shape
        )
        stats_dtype = (
            torch.float32
            if first.dtype in (torch.float16, torch.bfloat16)
            else first.dtype
        )
        stats = meta_from_shape_dtype(stats_shape, stats_dtype, first.device)
        return [output, stats, stats]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        attrs = attrs or {}
        normalized = self._normalized_shape(attrs)
        _, weight, bias = self._affine_operands(list(arrays), attrs)
        if self.return_stats:
            return torch.ops.aten.native_layer_norm.default(
                arrays[0], tuple(normalized), weight, bias, self.eps
            )
        return torch.nn.functional.layer_norm(
            arrays[0], tuple(normalized), weight, bias, self.eps
        )

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition:
        normalized = tuple(_as_tuple(self.normalized_shape))
        if not normalized:
            raise ValueError("LayerNorm requires a non-empty normalized_shape")
        dims = tuple(range(-len(normalized), 0))

        input_dtype = _operand_dtype(operands, 0, self.tensor)
        stats_dtype = _accumulation_dtype(input_dtype)

        weight_index = 1 if self.weight is not None else None
        bias_index = (
            (weight_index + 1 if weight_index is not None else 1)
            if self.bias is not None
            else None
        )

        steps: list[DecompositionStep] = []
        current: Any = OperandRef(0)
        if stats_dtype is not None and stats_dtype != input_dtype:
            steps.append(
                DecompositionStep(
                    ShapeOp(TensorOp.ToDtype, dtype=stats_dtype), (current,)
                )
            )
            current = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(
                TensorReduceOp(TensorOp.Mean, dim=dims, keepdim=True), (current,)
            )
        )
        mean = ResultRef(len(steps) - 1, 0)

        steps.append(DecompositionStep(PointwiseOp(TensorOp.Sub), (current, mean)))
        centered = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(PointwiseOp(TensorOp.Mul), (centered, centered))
        )
        squared = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(
                TensorReduceOp(TensorOp.Mean, dim=dims, keepdim=True), (squared,)
            )
        )
        variance = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(
                PointwiseOp(TensorOp.Add, other=float(self.eps)), (variance,)
            )
        )
        stabilized = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(PointwiseOp(TensorOp.Rsqrt), (stabilized,))
        )
        rstd = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(PointwiseOp(TensorOp.Mul), (centered, rstd))
        )
        result: Any = ResultRef(len(steps) - 1, 0)

        if weight_index is not None:
            steps.append(
                DecompositionStep(
                    PointwiseOp(TensorOp.Mul), (result, OperandRef(weight_index))
                )
            )
            result = ResultRef(len(steps) - 1, 0)

        if bias_index is not None:
            steps.append(
                DecompositionStep(
                    PointwiseOp(TensorOp.Add), (result, OperandRef(bias_index))
                )
            )
            result = ResultRef(len(steps) - 1, 0)

        # The affine transform is applied in the accumulation dtype; only the
        # final normalized output is converted back to the input dtype.
        if stats_dtype is not None and stats_dtype != input_dtype:
            steps.append(
                DecompositionStep(
                    ShapeOp(TensorOp.ToDtype, dtype=input_dtype), (result,)
                )
            )
            result = ResultRef(len(steps) - 1, 0)

        results: tuple[Any, ...] = (result,)
        if self.return_stats:
            results = (result, mean, rstd)

        return Decomposition(tuple(steps), results)


class VarianceOp(_BaseComputeOp):
    """Sample variance (and, via :class:`StdOp`, standard deviation).

    The op exists so ``torch.var`` / ``torch.std`` have a semantics-preserving
    decomposition instead of leaking an unsupported Tensor IR reduction into
    loop formation.  The recipe is the textbook two-pass form and preserves
    PyTorch's ``correction`` (``unbiased``) scaling.
    """

    def __init__(
        self,
        tensor: Any = None,
        dim: Any = None,
        keepdim: bool = False,
        correction: Any = 1,
        **kwargs: Any,
    ):
        self.tensor = tensor
        self.dims = dim
        self.keepdim = keepdim
        self.correction = correction
        for key, value in kwargs.items():
            if not hasattr(self, key):
                setattr(self, key, value)

    # -- shape / forward ------------------------------------------------
    def _dim(self, attrs: dict[str, Any]) -> Any:
        return attrs.get("dim", attrs.get("dims", self.dims))

    def _keepdim(self, attrs: dict[str, Any]) -> bool:
        return bool(attrs.get("keepdim", self.keepdim))

    def _correction(self, attrs: dict[str, Any]) -> int:
        value = attrs.get("correction", self.correction)
        if value is None:
            return 1
        return int(value)

    def _output_shape(
        self, shape: tuple[Any, ...], attrs: dict[str, Any]
    ) -> tuple[Any, ...]:
        dim = self._dim(attrs)
        keepdim = self._keepdim(attrs)
        if dim is None:
            # PyTorch ignores keepdim when every dimension is reduced.
            return ()
        dims = normalize_dims(dim, len(shape))
        result = list(shape)
        if keepdim:
            for axis in dims:
                result[axis] = 1
        else:
            for axis in sorted(dims, reverse=True):
                result.pop(axis)
        return tuple(result)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        first = _first(operands)
        shape = _as_tuple(first.shape)
        output = self._output_shape(shape, attrs)
        dtype = attrs.get("dtype", getattr(self, "dtype", None))
        if not isinstance(dtype, torch.dtype):
            dtype = first.dtype
        return [meta_from_shape_dtype(output, dtype, first.device)]

    def _torch_reduce(self, tensor: Any, attrs: dict[str, Any], *, std: bool) -> Any:
        dim = self._dim(attrs)
        keepdim = self._keepdim(attrs)
        correction = self._correction(attrs)
        function = torch.std if std else torch.var
        if dim is None:
            return function(tensor, correction=correction)
        return function(
            tensor, dim=dim, correction=correction, keepdim=keepdim
        )

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        return self._torch_reduce(arrays[0], attrs or {}, std=False)

    # -- decomposition --------------------------------------------------
    def _reduced_count(
        self,
        operands: list[Any] | None,
        attrs: dict[str, Any],
    ) -> int | None:
        if not operands:
            return None
        shape = _as_tuple(operands[0].shape)
        dim = self._dim(attrs)
        dims = (
            tuple(range(len(shape)))
            if dim is None
            else normalize_dims(dim, len(shape))
        )
        total = 1
        for axis in dims:
            extent = shape[axis]
            if not isinstance(extent, int) or isinstance(extent, bool):
                return None
            total *= int(extent)
        return total

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition:
        dim = self.dims
        keepdim = bool(self.keepdim)
        correction = 1 if self.correction is None else int(self.correction)
        steps: list[DecompositionStep] = []

        steps.append(
            DecompositionStep(
                TensorReduceOp(TensorOp.Mean, dim=dim, keepdim=True),
                (OperandRef(0),),
            )
        )
        mean = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(
                PointwiseOp(TensorOp.Sub), (OperandRef(0), mean)
            )
        )
        centered = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(
                PointwiseOp(TensorOp.Mul), (centered, centered)
            )
        )
        squared = ResultRef(len(steps) - 1, 0)

        steps.append(
            DecompositionStep(
                TensorReduceOp(TensorOp.Mean, dim=dim, keepdim=keepdim),
                (squared,),
            )
        )
        result: Any = ResultRef(len(steps) - 1, 0)

        if correction:
            count = self._reduced_count(operands, {})
            if count is None:
                raise ValueError(
                    "Variance decomposition needs a concrete reduced extent "
                    f"for correction={correction}"
                )
            denominator = count - correction
            if denominator <= 0:
                # Match PyTorch's nan/inf behaviour without a division by zero.
                scale = float("inf")
            else:
                scale = float(count) / float(denominator)
            steps.append(
                DecompositionStep(
                    PointwiseOp(TensorOp.Mul, other=scale), (result,)
                )
            )
            result = ResultRef(len(steps) - 1, 0)

        return Decomposition(tuple(steps), (result,))


class StdOp(VarianceOp):
    """Standard deviation: ``sqrt(var(...))`` with PyTorch's correction."""

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        return self._torch_reduce(arrays[0], attrs or {}, std=True)

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition:
        variance = super().decompose(shape_env, operands)
        steps = list(variance.steps)
        steps.append(
            DecompositionStep(PointwiseOp(TensorOp.Sqrt), (variance.results[0],))
        )
        return Decomposition(tuple(steps), (ResultRef(len(steps) - 1, 0),))


class EmbeddingOp(_BaseComputeOp):
    def __init__(
        self,
        tensor: Any = None,
        weight: Any = None,
        padding_idx: int | None = None,
        max_norm: float | None = None,
        norm_type: float = 2.0,
        scale_grad_by_freq: bool = False,
        sparse: bool = False,
        **kwargs: Any,
    ):
        self.tensor = tensor
        self.weight = weight
        self.padding_idx = padding_idx
        self.max_norm = max_norm
        self.norm_type = norm_type
        self.scale_grad_by_freq = scale_grad_by_freq
        self.sparse = sparse
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        if len(operands) < 2:
            raise ValueError("Embedding requires indices and weight")
        indices, weight = operands[0], operands[1]
        weight_shape = _as_tuple(weight.shape)
        if len(weight_shape) != 2:
            raise ValueError(f"Embedding weight must be rank 2, got {weight_shape}")
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Embedding indices must be integer, got {indices.dtype}")
        output = tuple(_as_tuple(indices.shape)) + (weight_shape[1],)
        return [
            meta_from_shape_dtype(output, weight.dtype, weight.device)
        ]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        return torch.nn.functional.embedding(
            arrays[0],
            arrays[1],
            padding_idx=self.padding_idx,
            max_norm=self.max_norm,
            norm_type=self.norm_type,
            scale_grad_by_freq=self.scale_grad_by_freq,
            sparse=self.sparse,
        )

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition:
        lookup = TensorIndexOp(
            TensorOp.EmbeddingLookup,
            padding_idx=self.padding_idx,
            max_norm=self.max_norm,
            norm_type=self.norm_type,
            scale_grad_by_freq=self.scale_grad_by_freq,
            sparse=self.sparse,
        )
        return Decomposition(
            (DecompositionStep(lookup, (OperandRef(0), OperandRef(1))),),
            (ResultRef(0, 0),),
        )


class BatchNormOp(_BaseComputeOp):
    def __init__(
        self,
        tensor: Any = None,
        running_mean: Any = None,
        running_var: Any = None,
        weight: Any = None,
        bias: Any = None,
        training: bool = False,
        momentum: float = 0.1,
        eps: float = 1e-5,
        **kwargs: Any,
    ):
        self.tensor = tensor
        self.running_mean = running_mean
        self.running_var = running_var
        self.weight = weight
        self.bias = bias
        self.training = training
        self.momentum = momentum
        self.eps = eps
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        return [_same_meta(operands)]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        values = list(arrays)
        running_mean = values[1] if len(values) > 1 else None
        running_var = values[2] if len(values) > 2 else None
        weight = values[3] if len(values) > 3 else None
        bias = values[4] if len(values) > 4 else None
        return torch.nn.functional.batch_norm(
            values[0],
            running_mean,
            running_var,
            weight,
            bias,
            self.training,
            self.momentum,
            self.eps,
        )


class DropoutOp(_BaseComputeOp):
    def __init__(
        self,
        tensor: Any = None,
        p: float = 0.0,
        training: bool = True,
        inplace: bool = False,
        **kwargs: Any,
    ):
        self.tensor = tensor
        self.p = p
        self.training = training
        self.inplace = inplace
        for key, value in kwargs.items():
            setattr(self, key, value)

    def infer_output_meta(self, operands: list[Any], attrs: dict[str, Any]) -> list[Meta]:
        return [_same_meta(operands)]

    def forward(self, *arrays: Any, attrs: dict[str, Any] | None = None) -> Any:
        if not self.training or self.p == 0.0:
            return arrays[0]
        return torch.nn.functional.dropout(arrays[0], self.p, True, self.inplace)

    def decompose(
        self,
        shape_env: Any = None,
        operands: list[Any] | None = None,
    ) -> Decomposition:
        # gBite targets inference: an eval-mode dropout is exactly the
        # identity.  Stochastic training dropout would need an RNG primitive.
        if self.training and self.p > 0.0:
            raise ValueError(
                "Dropout decomposition only supports inference mode"
            )
        return Decomposition((), (OperandRef(0),))
