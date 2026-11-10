"""Runtime wrapper: bind buffers, allocate outputs, launch Triton kernels.

The wrapper is intentionally separate from codegen.  It consumes a
:class:`gBite.triton.ProgramManifest` and a sequence of lazy kernels, validates
the incoming shape against the compiled shape class, and launches kernels in
fission order.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

from gBite.block import CUDA_TARGET, Target, schedule
from gBite.ir.loop import Buffer, Kernel, Program
from gBite.passes.decompose import decompose_compute_ops
from gBite.passes.fission import FissionPlan, plan_fission
from gBite.passes.fusion import plan_fusion
from gBite.shape import (
    ShapeClass,
    ShapeEnv,
    ShapeError,
    ShapeExpr,
    SymDim,
)
from gBite.triton import (
    BufferSpec,
    KernelManifest,
    LazyKernel,
    ProgramManifest,
    TritonKernel,
    generate_program,
    lower_kernel,
)


class WrapperError(RuntimeError):
    """The runtime wrapper cannot bind or launch a compiled program."""


class ShapeClassError(WrapperError, ValueError):
    """A runtime shape is outside the compiled shape class."""


# ---------------------------------------------------------------------------
# Dimension helpers
# ---------------------------------------------------------------------------


def _dim_name(dim: Any) -> str | None:
    if isinstance(dim, str):
        return dim
    if isinstance(dim, SymDim):
        return dim.name
    return None


def _iter_dim_names(dim: Any, found: list[str]) -> None:
    if isinstance(dim, str):
        if dim not in found:
            found.append(dim)
        return
    if isinstance(dim, SymDim):
        if dim.name not in found:
            found.append(dim.name)
        return
    if isinstance(dim, ShapeExpr):
        for argument in dim.args:
            _iter_dim_names(argument, found)


def _eval_dim(dim: Any, bindings: Mapping[str, int]) -> int:
    if isinstance(dim, bool):
        return int(dim)
    if isinstance(dim, int):
        return dim
    name = _dim_name(dim)
    if name is not None:
        if name not in bindings:
            raise WrapperError(f"Shape parameter {name!r} is not bound")
        return int(bindings[name])
    if isinstance(dim, ShapeExpr):
        args = [_eval_dim(argument, bindings) for argument in dim.args]
        op = dim.op
        if op == "neg":
            return -args[0]
        if op == "add":
            return args[0] + args[1]
        if op == "sub":
            return args[0] - args[1]
        if op == "mul":
            return args[0] * args[1]
        if op == "floordiv":
            return args[0] // args[1]
        if op == "mod":
            return args[0] % args[1]
        if op == "pow":
            return args[0] ** args[1]
        if op == "min":
            return min(args)
        if op == "max":
            return max(args)
        raise WrapperError(f"Unsupported shape expression operator {op!r}")
    raise WrapperError(f"Cannot evaluate dimension {dim!r}")


def _try_eval_dim(dim: Any, bindings: Mapping[str, int]) -> int | None:
    try:
        return _eval_dim(dim, bindings)
    except (WrapperError, KeyError):
        return None


def _bind_dim(
    dim: Any,
    actual: int,
    bindings: dict[str, int],
    deferred: list[tuple[Any, int]],
) -> None:
    name = _dim_name(dim)
    if name is not None:
        if name in bindings and int(bindings[name]) != actual:
            raise ShapeClassError(
                f"Shape parameter {name!r} was bound to {bindings[name]} "
                f"but a later dimension requires {actual}"
            )
        bindings[name] = actual
        return
    if isinstance(dim, bool) or isinstance(dim, int):
        if int(dim) != actual:
            raise ShapeClassError(
                f"Expected dimension {dim} but the runtime shape has {actual}"
            )
        return
    if isinstance(dim, ShapeExpr):
        value = _try_eval_dim(dim, bindings)
        if value is not None:
            if value != actual:
                raise ShapeClassError(
                    f"Expected dimension {dim!r} to evaluate to {actual}, "
                    f"got {value}"
                )
            return
        # Solve the common affine forms so a symbolic class can still be
        # inferred from a non-leading dimension.
        solved = _solve_dim(dim, actual, bindings)
        if solved is not None:
            name, value = solved
            if name in bindings and int(bindings[name]) != value:
                raise ShapeClassError(
                    f"Shape parameter {name!r} was bound to {bindings[name]} "
                    f"but {dim!r} requires {value}"
                )
            bindings[name] = value
            return
        deferred.append((dim, actual))
        return
    raise ShapeClassError(f"Unsupported dimension {dim!r}")


def _solve_dim(
    dim: ShapeExpr,
    actual: int,
    bindings: Mapping[str, int],
) -> tuple[str, int] | None:
    if dim.op == "mul" and len(dim.args) == 2:
        left, right = dim.args
        for factor, unknown in ((left, right), (right, left)):
            if isinstance(factor, int) and factor != 0 and actual % factor == 0:
                name = _dim_name(unknown)
                if name is not None:
                    return name, actual // factor
    if dim.op == "add" and len(dim.args) == 2:
        left, right = dim.args
        for offset, unknown in ((left, right), (right, left)):
            if isinstance(offset, int):
                name = _dim_name(unknown)
                if name is not None:
                    return name, actual - offset
    if dim.op == "sub" and len(dim.args) == 2:
        left, right = dim.args
        if isinstance(right, int):
            name = _dim_name(left)
            if name is not None:
                return name, actual + right
    return None


def _shape_names(shape: Iterable[Any], found: list[str]) -> None:
    for dim in shape:
        _iter_dim_names(dim, found)


def _normalize_shape_params(items: Iterable[Any]) -> list[str]:
    names: list[str] = []
    for item in items:
        if isinstance(item, tuple) and len(item) == 2:
            name = str(item[0])
        else:
            name = str(item)
        if name not in names:
            names.append(name)
    return names


def _fallback_is_empty(diagnostics: Mapping[str, Any]) -> bool:
    """True when every reported fallback counter is zero (or absent)."""

    counts = [
        value
        for key, value in diagnostics.items()
        if "fallback" in key
        and isinstance(value, int)
        and not isinstance(value, bool)
    ]
    return not counts or all(value == 0 for value in counts)


# ---------------------------------------------------------------------------
# Program construction helpers
# ---------------------------------------------------------------------------


def _collect_buffers(kernels: Iterable[Kernel]):
    seen: dict[str, Buffer] = {}
    order: list[str] = []
    for kernel in kernels:
        for buffer in (
            list(kernel.inputs)
            + list(kernel.outputs)
            + list(kernel.workspaces)
        ):
            if buffer.name not in seen:
                seen[buffer.name] = buffer
                order.append(buffer.name)
    buffers = [seen[name] for name in order]
    inputs = [buffer for buffer in buffers if buffer.role == "input"]
    constants = [buffer for buffer in buffers if buffer.role == "constant"]
    outputs = [buffer for buffer in buffers if buffer.role == "output"]
    workspaces = [buffer for buffer in buffers if buffer.role == "workspace"]
    return inputs, constants, outputs, workspaces


def _program_buffers(program: Program | None, kernels: Iterable[Kernel]):
    if program is None:
        inputs, constants, outputs, workspaces = _collect_buffers(kernels)
    else:
        inputs = list(program.inputs)
        constants = list(program.constants)
        outputs = list(program.outputs)
        workspaces = list(program.workspaces)

    # Fission attaches a live range to every workspace copy it emits.  Merge
    # those ranges back onto the program-level buffer metadata so the wrapper
    # can reuse allocations across launches.
    lifetimes: dict[str, tuple[int, int]] = {}
    for kernel in kernels:
        for buffer in kernel.workspaces:
            if buffer.lifetime is not None:
                lifetimes[buffer.name] = buffer.lifetime
    if lifetimes:
        workspaces = [
            replace(
                buffer,
                lifetime=(
                    buffer.lifetime
                    if buffer.lifetime is not None
                    else lifetimes.get(buffer.name)
                ),
            )
            for buffer in workspaces
        ]
        workspaces.sort(
            key=lambda buffer: (
                buffer.lifetime[0] if buffer.lifetime is not None else -1,
                buffer.name,
            )
        )
    return inputs, constants, outputs, workspaces


def _shape_param_names(
    program: Program | None,
    kernels: Iterable[Kernel],
    triton_kernels: Iterable[TritonKernel],
    buffers: Iterable[Buffer],
) -> tuple[str, ...]:
    names: list[str] = []
    for kernel in triton_kernels:
        for name in kernel.manifest.shape_params:
            if name not in names:
                names.append(name)
    for buffer in buffers:
        _shape_names(buffer.shape, names)
    return tuple(dict.fromkeys(names))


def _resolve_constants(
    gm: Any,
    program: Program,
    provided: Mapping[str, Any] | None,
) -> dict[str, Any]:
    values: dict[str, Any] = dict(provided or {})
    for buffer in program.constants:
        if buffer.name in values or (
            buffer.binding_path is not None
            and buffer.binding_path in values
        ):
            continue
        resolved = _resolve_constant_tensor(gm, buffer.binding_path)
        if resolved is not None:
            values[buffer.name] = resolved
    return values


def _resolve_constant_tensor(gm: Any, path: str | None) -> Any:
    if gm is None or path is None:
        return None
    candidates = [path]
    if path.startswith("self."):
        candidates.append(path[len("self.") :])
    for candidate in candidates:
        for getter_name in ("get_parameter", "get_buffer"):
            getter = getattr(gm, getter_name, None)
            if getter is None:
                continue
            try:
                return getter(candidate)
            except Exception:
                pass
        try:
            return getattr(gm, candidate)
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Compiled program
# ---------------------------------------------------------------------------


class CompiledProgram:
    """A callable compiled program with a fixed kernel manifest."""

    def __init__(
        self,
        manifest: ProgramManifest,
        kernels: Sequence[Any],
        *,
        shape_env: ShapeEnv | None = None,
        constants: Mapping[str, Any] | None = None,
        launcher: Callable[..., Any] | None = None,
        diagnostics: Mapping[str, Any] | None = None,
        loop_kernels: Sequence[Any] = (),
    ) -> None:
        self.manifest = manifest
        self.kernels = tuple(kernels)
        # The Loop IR kernels stay available for diagnostics.  ``kernels`` are
        # the generated Triton programs, so without this a profiler cannot ask
        # why a kernel fell back to the generic reduction path.
        self.loop_kernels = tuple(loop_kernels)
        self.shape_env = shape_env if shape_env is not None else ShapeEnv()
        self.constants = dict(constants or {})
        self.diagnostics = dict(diagnostics or {})
        self._launcher = launcher
        self._shape_class = ShapeClass(
            tuple((name, name) for name in manifest.shape_params),
            manifest.constraints,
        )
        self.last_bindings: dict[str, int] = {}
        self.last_inputs: tuple[Any, ...] = ()
        self.last_buffers: dict[str, Any] = {}
        self.graph: Any = None
        self.fx_graph: Any = None
        self.output_treedef: Any = None
        self._profiler: list[tuple[str, Any, Any]] | None = None
        self._timings: dict[str, float] | None = None

    # -- public ---------------------------------------------------------
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(
                f"CompiledProgram does not accept keyword arguments: "
                f"{unexpected}"
            )
        inputs = self._normalize_inputs(args)
        bindings = self._bind_inputs(inputs)
        self._check_shape_class(bindings)
        self.last_bindings = dict(bindings)

        device = self._device(inputs)
        buffers: dict[str, Any] = {}
        for spec, tensor in zip(self.manifest.inputs, inputs):
            buffers[spec.name] = tensor
        for spec in self.manifest.constants:
            buffers[spec.name] = self._constant_tensor(spec, bindings, device)
        for spec in self.manifest.outputs:
            buffers[spec.name] = self._allocate(spec, bindings, device)
        for spec, tensor in self._allocate_workspaces(
            self.manifest.workspaces, bindings, device
        ).items():
            buffers[spec] = tensor

        self._launch(buffers, bindings)
        self.last_inputs = tuple(inputs)
        self.last_buffers = buffers
        outputs = tuple(
            buffers[spec.name] for spec in self.manifest.outputs
        )
        if self.output_treedef is not None:
            from torch.utils._pytree import tree_unflatten

            return tree_unflatten(self.output_treedef, list(outputs))
        if len(outputs) == 1:
            return outputs[0]
        return outputs

    # -- diagnostics ----------------------------------------------------
    def report(
        self, timings: Mapping[str, float] | None = None
    ) -> dict[str, Any]:
        """Kernel count, manifest summary, fallback state, and timings.

        ``timings`` is an optional ``{kernel_name: milliseconds}`` mapping such
        as the one returned by :meth:`profile`.
        """

        timings = dict(timings or {})
        kernels: list[dict[str, Any]] = []
        for spec in self.manifest.kernels:
            entry: dict[str, Any] = {
                "name": spec.name,
                "grid": list(spec.grid),
                "num_warps": spec.num_warps,
                "num_stages": spec.num_stages,
                "workspaces": list(spec.workspaces),
            }
            if spec.name in timings:
                entry["time_ms"] = float(timings[spec.name])
            kernels.append(entry)
        fallback = dict(self.diagnostics)
        return {
            "kernel_count": len(self.manifest.kernels),
            "kernels": kernels,
            "fallback": fallback,
            "fallback_empty": _fallback_is_empty(fallback),
            "timings": timings,
        }

    def profile(
        self,
        *args: Any,
        warmup: int = 5,
        iterations: int = 20,
    ) -> dict[str, float]:
        """Time each kernel with CUDA events and return per-kernel milliseconds.

        Returns an empty mapping on CPU.  The measurement is per launch site,
        so a kernel name that appears twice is reported once with the summed
        time.
        """

        if not torch.cuda.is_available():
            return {}
        if not args:
            args = self.last_inputs
        if not args:
            return {}
        warmup = max(0, int(warmup))
        iterations = max(1, int(iterations))
        for _ in range(warmup):
            self(*args)
        torch.cuda.synchronize()

        totals: dict[str, float] = {}
        for _ in range(iterations):
            self._profiler = []
            self(*args)
            profiler = self._profiler
            self._profiler = None
            assert profiler is not None
            torch.cuda.synchronize()
            for name, start, end in profiler:
                totals[name] = totals.get(name, 0.0) + float(
                    start.elapsed_time(end)
                )
        return {
            name: total / iterations for name, total in totals.items()
        }

    # -- binding --------------------------------------------------------
    def _normalize_inputs(self, args: tuple[Any, ...]) -> list[Any]:
        if (
            len(args) == 1
            and isinstance(args[0], (tuple, list))
            and len(self.manifest.inputs) != 1
        ):
            inputs = list(args[0])
        else:
            inputs = list(args)
        if len(inputs) != len(self.manifest.inputs):
            raise WrapperError(
                f"Expected {len(self.manifest.inputs)} input(s), got "
                f"{len(inputs)}"
            )
        for spec, tensor in zip(self.manifest.inputs, inputs):
            if not torch.is_tensor(tensor):
                raise TypeError(
                    f"Input {spec.name!r} must be a torch.Tensor, got "
                    f"{type(tensor).__name__}"
                )
        return inputs

    def _bind_inputs(self, inputs: Sequence[Any]) -> dict[str, int]:
        bindings: dict[str, int] = {}
        deferred: list[tuple[Any, int]] = []

        for spec, tensor in zip(self.manifest.inputs, inputs):
            self._bind_tensor_shape(spec, tensor, bindings, deferred)
        for spec in self.manifest.constants:
            value = self._lookup_constant(spec)
            if value is None:
                continue
            self._bind_tensor_shape(spec, value, bindings, deferred)

        for dim, actual in deferred:
            value = _try_eval_dim(dim, bindings)
            if value is None:
                raise ShapeClassError(
                    f"Could not infer shape expression {dim!r} from the "
                    f"runtime input shapes"
                )
            if value != actual:
                raise ShapeClassError(
                    f"Shape expression {dim!r} evaluated to {value}, but the "
                    f"runtime shape has {actual}"
                )

        missing = [
            name
            for name in self.manifest.shape_params
            if name not in bindings
        ]
        if missing:
            raise ShapeClassError(
                "Could not infer shape parameter(s) "
                + ", ".join(repr(name) for name in missing)
                + " from the runtime input shapes"
            )
        return bindings

    def _bind_tensor_shape(
        self,
        spec: BufferSpec,
        tensor: Any,
        bindings: dict[str, int],
        deferred: list[tuple[Any, int]],
    ) -> None:
        if not torch.is_tensor(tensor):
            tensor = torch.as_tensor(tensor)
        if tensor.ndim != len(spec.shape):
            raise ShapeClassError(
                f"Input {spec.name!r} expects rank {len(spec.shape)}, got "
                f"{tensor.ndim}"
            )
        for dim, actual in zip(spec.shape, tensor.shape):
            _bind_dim(dim, int(actual), bindings, deferred)

    def _check_shape_class(self, bindings: Mapping[str, int]) -> None:
        try:
            bucket = self.shape_env.classify(self._shape_class, bindings)
        except (ShapeError, KeyError) as exc:
            raise ShapeClassError(
                f"Could not classify runtime shape {dict(bindings)!r}: {exc}"
            ) from exc
        if bucket is None:
            raise ShapeClassError(
                f"Runtime shape {dict(bindings)!r} is outside the compiled "
                f"shape class {self._shape_class!r}"
            )

    # -- constants / allocation ----------------------------------------
    def _lookup_constant(self, spec: BufferSpec) -> Any:
        candidates = [spec.name]
        if spec.binding_path is not None:
            candidates.append(spec.binding_path)
        for candidate in candidates:
            if candidate in self.constants:
                return self.constants[candidate]
        return None

    def _constant_tensor(
        self,
        spec: BufferSpec,
        bindings: Mapping[str, int],
        device: torch.device,
    ) -> torch.Tensor:
        value = self._lookup_constant(spec)
        if value is None:
            raise WrapperError(
                f"Constant {spec.name!r} (binding "
                f"{spec.binding_path!r}) is not bound"
            )
        if torch.is_tensor(value):
            tensor = value
        else:
            tensor = torch.as_tensor(value, dtype=spec.dtype)
        if tensor.device != device:
            tensor = tensor.to(device)
        return tensor

    def _device(self, inputs: Sequence[Any]) -> torch.device:
        if inputs:
            return inputs[0].device
        for spec in self.manifest.inputs:
            if spec.device not in (None, "cpu"):
                return torch.device(spec.device)
        return torch.device("cpu")

    def _allocate(
        self,
        spec: BufferSpec,
        bindings: Mapping[str, int],
        device: torch.device,
    ) -> torch.Tensor:
        shape = tuple(_eval_dim(dim, bindings) for dim in spec.shape)
        return torch.empty(shape, dtype=spec.dtype, device=device)

    def _allocate_workspaces(
        self,
        specs: Sequence[BufferSpec],
        bindings: Mapping[str, int],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        # ``pool`` tracks the *storage* lifetime, not the lifetime of whichever
        # buffer first claimed it.  Several buffers may share one tensor, so the
        # end is the maximum over all of them.
        pool: list[list[Any]] = []
        result: dict[str, torch.Tensor] = {}
        for spec in specs:
            shape = tuple(_eval_dim(dim, bindings) for dim in spec.shape)
            reused: torch.Tensor | None = None
            if spec.lifetime is not None:
                start, end = spec.lifetime
                for entry in pool:
                    pool_end, tensor = entry
                    if (
                        pool_end is not None
                        and pool_end < start
                        and tuple(tensor.shape) == shape
                        and tensor.dtype == spec.dtype
                        and tensor.device == device
                    ):
                        reused = tensor
                        entry[0] = max(pool_end, end)
                        break
            if reused is None:
                reused = torch.empty(shape, dtype=spec.dtype, device=device)
                pool.append(
                    [None if spec.lifetime is None else spec.lifetime[1], reused]
                )
            result[spec.name] = reused
        return result

    # -- launch ---------------------------------------------------------
    def _launch(
        self,
        buffers: Mapping[str, Any],
        bindings: Mapping[str, int],
    ) -> None:
        profiler = self._profiler
        for lazy in self.kernels:
            manifest = self._manifest_of(lazy)
            tensor_values = [
                buffers[argument.name] for argument in manifest.tensor_args
            ]
            scalar_values: list[int] = []
            for argument in manifest.scalar_args:
                if argument.name not in bindings:
                    raise WrapperError(
                        f"Kernel {manifest.name!r} requires shape parameter "
                        f"{argument.name!r}, which is not bound"
                    )
                scalar_values.append(int(bindings[argument.name]))
            constexprs = {
                spec.param_name: spec.value for spec in manifest.constexprs
            }
            grid = tuple(
                _eval_dim(dim, bindings) for dim in manifest.grid
            )
            if not grid:
                grid = (1,)

            start = end = None
            if profiler is not None:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()

            if self._launcher is not None:
                self._launcher(
                    lazy,
                    None,
                    grid,
                    tensor_values,
                    scalar_values,
                    constexprs,
                    manifest,
                )
            else:
                function = lazy.get()
                function[grid](
                    *tensor_values,
                    *scalar_values,
                    **constexprs,
                    num_warps=manifest.num_warps,
                    num_stages=manifest.num_stages,
                )

            if profiler is not None:
                assert start is not None and end is not None
                end.record()
                profiler.append((manifest.name, start, end))

    @staticmethod
    def _manifest_of(lazy: Any) -> KernelManifest:
        manifest = getattr(lazy, "manifest", None)
        if manifest is not None:
            return manifest
        return lazy.kernel.manifest


# ---------------------------------------------------------------------------
# Compilation entry points
# ---------------------------------------------------------------------------


def _unique_source_names(kernels: Sequence[Kernel]) -> list[str]:
    used: set[str] = set()
    names: list[str] = []
    for index, kernel in enumerate(kernels):
        base = "".join(
            character
            if character.isalnum() or character == "_"
            else "_"
            for character in str(kernel.name)
        ) or f"kernel{index}"
        if base[0].isdigit():
            base = f"kernel_{base}"
        candidate = base
        suffix = 1
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        names.append(candidate)
    return names


def compile_program(
    program: Any = None,
    *,
    kernels: Sequence[Kernel] | None = None,
    shape_env: ShapeEnv | None = None,
    target: Target | None = None,
    constants: Mapping[str, Any] | None = None,
    policy: Any = None,
    fuse: bool = True,
    fission_policy: Mapping[str, Any] | None = None,
    cache: Any = None,
    launcher: Callable[..., Any] | None = None,
    diagnostics: Mapping[str, Any] | None = None,
) -> CompiledProgram:
    """Compile a Loop IR program (or explicit kernels) into a callable.

    ``program`` may be a :class:`~gBite.ir.loop.Program`, a
    :class:`~gBite.passes.fission.FissionPlan`, or ``None`` when ``kernels`` is
    supplied directly.
    """

    loop_program: Program | None = None
    if isinstance(program, FissionPlan):
        loop_program = program.program
        kernel_list = list(program.kernels)
    elif isinstance(program, Program):
        env = shape_env if shape_env is not None else ShapeEnv()
        current = plan_fusion(program, env).program if fuse else program
        plan = plan_fission(current, env, **dict(fission_policy or {}))
        loop_program = plan.program
        kernel_list = list(plan.kernels)
    elif program is None and kernels is not None:
        kernel_list = list(kernels)
    elif isinstance(program, (list, tuple)) and all(
        isinstance(item, Kernel) for item in program
    ):
        kernel_list = list(program)
    else:
        raise TypeError(
            "compile_program expects a Loop IR Program, a FissionPlan, an "
            "iterable of Kernels, or kernels=..."
        )

    if kernels is not None:
        kernel_list = list(kernels)

    env = shape_env if shape_env is not None else ShapeEnv()
    target = target if target is not None else CUDA_TARGET

    blocks = [
        schedule(kernel, target, env, policy=policy)
        for kernel in kernel_list
    ]
    source_names = _unique_source_names(kernel_list)
    triton_kernels = [
        lower_kernel(
            kernel,
            block,
            env,
            source_name=source_name,
        )
        for kernel, block, source_name in zip(
            kernel_list, blocks, source_names
        )
    ]

    if cache is None:
        lazy = [LazyKernel(kernel) for kernel in triton_kernels]
    else:
        lazy = [cache.get(kernel) for kernel in triton_kernels]

    input_buffers, constant_buffers, output_buffers, workspace_buffers = (
        _program_buffers(loop_program, kernel_list)
    )
    shape_params = _shape_param_names(
        loop_program,
        kernel_list,
        triton_kernels,
        list(input_buffers)
        + list(constant_buffers)
        + list(output_buffers)
        + list(workspace_buffers),
    )
    constraints = tuple(
        getattr(loop_program, "constraints", ()) or ()
    )
    manifest = ProgramManifest(
        kernels=tuple(kernel.manifest for kernel in triton_kernels),
        inputs=tuple(BufferSpec.from_buffer(item) for item in input_buffers),
        constants=tuple(
            BufferSpec.from_buffer(item) for item in constant_buffers
        ),
        outputs=tuple(BufferSpec.from_buffer(item) for item in output_buffers),
        workspaces=tuple(
            BufferSpec.from_buffer(item) for item in workspace_buffers
        ),
        shape_params=shape_params,
        target=target,
        source=generate_program(triton_kernels),
        constraints=constraints,
    )

    input_names = {spec.name for spec in manifest.inputs}
    output_names = {spec.name for spec in manifest.outputs}
    if input_names & output_names:
        raise WrapperError(
            "A compiled program may not write an input buffer in place: "
            + ", ".join(sorted(input_names & output_names))
        )

    global _LAST_COMPILED_PROGRAM
    compiled = CompiledProgram(
        manifest,
        lazy,
        shape_env=env,
        constants=constants,
        launcher=launcher,
        diagnostics=diagnostics,
        loop_kernels=kernel_list,
    )
    _LAST_COMPILED_PROGRAM = compiled
    _COMPILED_PROGRAMS.append(compiled)
    return compiled


_LAST_COMPILED_PROGRAM: CompiledProgram | None = None
_COMPILED_PROGRAMS: list[CompiledProgram] = []


def last_compiled_program() -> CompiledProgram | None:
    """Return the most recently built :class:`CompiledProgram`."""

    return _LAST_COMPILED_PROGRAM


def compiled_programs() -> tuple[CompiledProgram, ...]:
    """Return every :class:`CompiledProgram` built in this process."""

    return tuple(_COMPILED_PROGRAMS)


def compile_graph(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[Any] | None = None,
    *,
    constants: Mapping[str, Any] | None = None,
    shape_env: ShapeEnv | None = None,
    target: Target | None = None,
    policy: Any = None,
    strict: bool = True,
    diagnostic: bool = False,
    cache: Any = None,
    launcher: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> CompiledProgram:
    """Lower, fuse, fission, schedule, lower to Triton, and wrap ``gm``."""

    from gBite.frontend import compile_trace
    from gBite.ir.loop import form_loops

    graph = compile_trace(
        gm,
        example_inputs,
        strict=strict,
        diagnostic=diagnostic,
    )
    env = shape_env if shape_env is not None else ShapeEnv()
    decompose_compute_ops(graph, env)
    diagnostics = dict(getattr(graph, "diagnostics", {}) or {})
    gm._gbite_graph = graph
    naive = form_loops(graph, env)
    fused = plan_fusion(naive, env).program
    plan = plan_fission(fused, env)
    resolved = _resolve_constants(gm, plan.program, constants)
    compiled = compile_program(
        plan,
        shape_env=env,
        target=target,
        policy=policy,
        constants=resolved,
        cache=cache,
        launcher=launcher,
        diagnostics=diagnostics,
        **kwargs,
    )
    gm._gbite_program = compiled
    compiled.graph = graph
    compiled.fx_graph = gm
    compiled.output_treedef = getattr(graph, "output_treedef", None)
    return compiled


# ---------------------------------------------------------------------------
# Compatibility facade
# ---------------------------------------------------------------------------


class Wrapper:
    """Compatibility wrapper around a :class:`CompiledProgram`."""

    def __init__(
        self,
        kernels: list[Any] | None = None,
        *,
        compiled: CompiledProgram | None = None,
    ) -> None:
        self.kernels = kernels or []
        self.compiled = compiled

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.compiled is None:
            raise NotImplementedError(
                "Wrapper has no compiled program; use compile_program() or "
                "compile_graph()"
            )
        return self.compiled(*args, **kwargs)


def compile_and_run(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[Any] | None = None,
    **kwargs: Any,
) -> CompiledProgram:
    return compile_graph(gm, example_inputs, **kwargs)


__all__ = [
    "CompiledProgram",
    "ShapeClassError",
    "Wrapper",
    "WrapperError",
    "compile_and_run",
    "compile_graph",
    "compile_program",
    "compiled_programs",
    "last_compiled_program",
]
