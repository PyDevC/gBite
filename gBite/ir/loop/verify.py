"""Structural verifier for Loop IR.

The verifier is deliberately conservative. It enforces the invariants that make
fission mechanical and safe:

* every buffer is declared exactly once;
* a barrier is never inside a device loop or a phase;
* a phase-local value cannot cross a barrier;
* loads/stores address declared buffers with the right rank;
* reductions name in-scope axes with explicit scopes;
* no tile/warp/autotune decision leaks into Loop IR.
"""

from __future__ import annotations

from typing import Any, Iterable

from .ir import (
    Alloc,
    Assign,
    Barrier,
    BinaryOp,
    Call,
    Const,
    If,
    Index,
    Load,
    LoopVar,
    Parallel,
    Phase,
    Program,
    Reduce,
    Repeat,
    Select,
    Serial,
    Store,
    UnaryOp,
    Var,
    While,
)


class LoopVerifyError(ValueError):
    """The Loop IR program violates a structural invariant."""


_FORBIDDEN_ATTRS = {
    "tile",
    "tile_size",
    "tile_sizes",
    "tile_shape",
    "num_warps",
    "warps",
    "num_stages",
    "stages",
    "shared_memory",
    "smem",
    "split_k",
    "tl",
    "tl_dot",
}


def verify_program(program: Program) -> None:
    """Validate a whole super-program in place."""
    declared: dict[str, Any] = {}
    for buffer in program.all_buffers():
        if buffer.name in declared:
            raise LoopVerifyError(f"Duplicate buffer name {buffer.name!r}")
        declared[buffer.name] = buffer

    _check_attrs(program.attrs, "Program")
    state = _State(program, declared)
    # Declared shape parameters are program-wide constants. Symbolic extents
    # and index expressions may reference them from any phase.
    scope: set[str] = set(state.shape_params)
    phase_locals: set[str] = set()
    _walk_items(program.body, state, scope, phase_locals, in_phase=False, in_device_loop=False)


class _State:
    def __init__(self, program: Program, declared: dict[str, Any]) -> None:
        self.program = program
        self.declared = declared
        self.shape_params = {_param_name(item) for item in program.shape_params}
        self.phase_locals: set[str] = set()
        self.barriers = 0


def _param_name(item: Any) -> str:
    if isinstance(item, tuple) and len(item) == 2:
        return str(item[0])
    return str(item)


def _walk_items(
    items: Iterable[Any],
    state: _State,
    scope: set[str],
    phase_locals: set[str],
    *,
    in_phase: bool,
    in_device_loop: bool,
) -> None:
    for item in items:
        _walk_statement(
            item,
            state,
            scope,
            phase_locals,
            in_phase=in_phase,
            in_device_loop=in_device_loop,
        )


def _walk_statement(
    item: Any,
    state: _State,
    scope: set[str],
    phase_locals: set[str],
    *,
    in_phase: bool,
    in_device_loop: bool,
) -> None:
    if isinstance(item, Barrier):
        if in_device_loop:
            raise LoopVerifyError("Barrier inside a device loop is not allowed")
        if in_phase:
            raise LoopVerifyError("Barrier inside a Phase is not allowed; use a phase boundary")
        _check_attrs(item.attrs, "Barrier")
        state.barriers += 1
        return

    if isinstance(item, Phase):
        if in_phase:
            raise LoopVerifyError("Nested Phase is not allowed")
        if in_device_loop:
            raise LoopVerifyError("Phase inside a device loop is not allowed")
        _check_attrs(item.attrs, f"Phase {item.name!r}")
        phase_scope = set(scope)
        local_scope = set(phase_locals)
        _walk_items(
            item.body,
            state,
            phase_scope,
            local_scope,
            in_phase=True,
            in_device_loop=False,
        )
        # Values assigned in this phase are visible only through a global
        # buffer in later phases. Remember them so a later Var use produces a
        # precise error instead of an unexplained unbound name.
        assigned = _assigned_names(item.body)
        phase_locals.update(assigned)
        return

    if isinstance(item, (Parallel, Serial)):
        if in_device_loop:
            # Nested device loops are legal (e.g. outer parallel, inner serial),
            # but this verifier keeps the first-stage form explicit.
            pass
        _check_attrs(item.attrs, type(item).__name__)
        for loop_var in item.domain:
            if not isinstance(loop_var, LoopVar):
                raise LoopVerifyError(f"Invalid loop variable {loop_var!r}")
            if loop_var.extent is None and loop_var.name not in state.shape_params:
                raise LoopVerifyError(
                    f"Loop variable {loop_var.name!r} has no extent and is not a "
                    "declared shape parameter"
                )
            if loop_var.extent is not None:
                _check_expr(loop_var.extent, state, scope, phase_locals)
            scope.add(loop_var.name)
        _walk_items(
            item.body,
            state,
            scope,
            phase_locals,
            in_phase=in_phase,
            in_device_loop=True,
        )
        return

    if isinstance(item, Repeat):
        _check_attrs(item.attrs, "Repeat")
        _check_expr(item.count, state, scope, phase_locals)
        _walk_items(
            item.body,
            state,
            scope,
            phase_locals,
            in_phase=in_phase,
            in_device_loop=in_device_loop,
        )
        return

    if isinstance(item, While):
        _check_attrs(item.attrs, "While")
        _check_expr(item.cond, state, scope, phase_locals)
        _walk_items(
            item.body,
            state,
            scope,
            phase_locals,
            in_phase=in_phase,
            in_device_loop=in_device_loop,
        )
        return

    if isinstance(item, If):
        _check_attrs(item.attrs, "If")
        _check_expr(item.cond, state, scope, phase_locals)
        _walk_items(
            item.then_body,
            state,
            scope,
            phase_locals,
            in_phase=in_phase,
            in_device_loop=in_device_loop,
        )
        _walk_items(
            item.else_body,
            state,
            scope,
            phase_locals,
            in_phase=in_phase,
            in_device_loop=in_device_loop,
        )
        return

    if isinstance(item, Assign):
        _check_expr(item.value, state, scope, phase_locals)
        if not isinstance(item.target, str) or not item.target:
            raise LoopVerifyError(f"Assign target must be a name, got {item.target!r}")
        scope.add(item.target)
        if in_phase:
            phase_locals.add(item.target)
        return

    if isinstance(item, Store):
        _check_attrs(item.attrs, "Store")
        buffer = _declared_buffer(state, item.buffer_name)
        if buffer.role in {"input", "constant"}:
            raise LoopVerifyError(
                f"Store targets {buffer.role} buffer {buffer.name!r}; "
                "first-stage graphs may not mutate inputs or constants"
            )
        _check_index(item.index, buffer, state, scope, phase_locals)
        _check_expr(item.value, state, scope, phase_locals)
        return

    if isinstance(item, Alloc):
        _check_attrs(item.attrs, "Alloc")
        if item.scope not in {"register", "shared", "global"}:
            raise LoopVerifyError(f"Unsupported Alloc scope {item.scope!r}")
        if item.shape is None:
            raise LoopVerifyError("Alloc requires a shape")
        _check_expr(item.shape, state, scope, phase_locals)
        if item.target:
            scope.add(item.target)
        return

    if isinstance(item, Call):
        _check_attrs(item.attrs, "Call")
        for argument in item.args:
            _check_expr(argument, state, scope, phase_locals)
        return

    raise LoopVerifyError(f"Unsupported Loop IR statement {item!r}")


def _declared_buffer(state: _State, name: str) -> Any:
    buffer = state.declared.get(name)
    if buffer is None:
        raise LoopVerifyError(f"Buffer {name!r} is not declared in the program")
    return buffer


def _check_index(
    index: Any,
    buffer: Any,
    state: _State,
    scope: set[str],
    phase_locals: set[str],
) -> None:
    _check_expr(index, state, scope, phase_locals)
    components = _index_components(index)
    if components is not None:
        if len(components) != buffer.rank:
            raise LoopVerifyError(
                f"Index rank {len(components)} does not match buffer "
                f"{buffer.name!r} rank {buffer.rank}"
            )
    elif buffer.rank > 1:
        raise LoopVerifyError(
            f"Scalar index used for rank-{buffer.rank} buffer {buffer.name!r}"
        )


def _index_components(index: Any) -> tuple[Any, ...] | None:
    if isinstance(index, Index):
        return index.components
    if isinstance(index, (tuple, list)):
        return tuple(index)
    return None


def _check_expr(
    value: Any,
    state: _State,
    scope: set[str],
    phase_locals: set[str],
) -> None:
    if isinstance(value, Var):
        if value.name in scope:
            return
        if value.name in phase_locals:
            raise LoopVerifyError(
                f"Value {value.name!r} is defined in a previous phase and used "
                "after a barrier; materialize it in a global buffer first"
            )
        raise LoopVerifyError(f"Unbound Loop IR value {value.name!r}")
    if isinstance(value, Const):
        return
    if isinstance(value, Load):
        buffer = _declared_buffer(state, value.buffer_name)
        _check_attrs(value.attrs, "Load")
        _check_index(value.index, buffer, state, scope, phase_locals)
        return
    if isinstance(value, Reduce):
        if value.value is None:
            raise LoopVerifyError("Reduce requires a value expression")
        axes = value.axes
        axis_names: list[str] = []
        for axis in axes:
            name = axis.name if isinstance(axis, LoopVar) else axis
            if not isinstance(name, str):
                raise LoopVerifyError(f"Invalid reduction axis {axis!r}")
            has_extent = value.extent is not None or (
                isinstance(axis, LoopVar) and axis.extent is not None
            )
            if name not in scope and name not in state.shape_params and not has_extent:
                raise LoopVerifyError(
                    f"Reduction axis {name!r} is not an enclosing loop variable"
                )
            axis_names.append(name)
        if value.extent is not None:
            _check_expr(value.extent, state, scope, phase_locals)
        elif isinstance(value.axis, LoopVar) and value.axis.extent is None:
            raise LoopVerifyError(f"Reduction axis {value.axis.name!r} has no extent")
        inner_scope = set(scope)
        inner_scope.update(axis_names)
        _check_expr(value.value, state, inner_scope, phase_locals)
        return
    if isinstance(value, BinaryOp):
        _check_expr(value.left, state, scope, phase_locals)
        _check_expr(value.right, state, scope, phase_locals)
        return
    if isinstance(value, UnaryOp):
        _check_expr(value.operand, state, scope, phase_locals)
        return
    if isinstance(value, Select):
        _check_expr(value.condition, state, scope, phase_locals)
        _check_expr(value.if_true, state, scope, phase_locals)
        _check_expr(value.if_false, state, scope, phase_locals)
        return
    if isinstance(value, Index):
        for component in value.components:
            _check_expr(component, state, scope, phase_locals)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _check_expr(item, state, scope, phase_locals)
        return
    if isinstance(value, (int, float, bool, str, type(None))):
        return
    if isinstance(value, LoopVar):
        if value.name not in scope:
            raise LoopVerifyError(f"Unbound loop variable {value.name!r}")
        return
    raise LoopVerifyError(f"Unsupported Loop IR expression {value!r}")


def _assigned_names(items: Iterable[Any]) -> set[str]:
    names: set[str] = set()

    def walk(seq: Iterable[Any]) -> None:
        for item in seq:
            if isinstance(item, Assign):
                names.add(item.target)
            elif isinstance(item, (Parallel, Serial)):
                walk(item.body)
            elif isinstance(item, (Repeat, While)):
                walk(item.body)
            elif isinstance(item, If):
                walk(item.then_body)
                walk(item.else_body)

    walk(items)
    return names


def _check_attrs(attrs: dict[str, Any], owner: str) -> None:
    for key in attrs or {}:
        if key in _FORBIDDEN_ATTRS:
            raise LoopVerifyError(
                f"Loop IR attribute {key!r} on {owner} is a block/scheduling "
                "decision; those belong after fission"
            )


__all__ = ["LoopVerifyError", "verify_program"]
