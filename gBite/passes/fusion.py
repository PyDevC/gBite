"""Fusion and loop-level optimization for Loop IR.

The pass works bottom-up on the naive super-program produced by loop
formation.  It repeatedly looks at a pair of phases separated by a barrier,
tries to inline the producer into the consumer, and removes the barrier when
the dependency becomes phase-local.  Everything that is *not* proven legal is
reported as a rejection instead of being fused.

Fusion never makes a tile-size, warp, or shared-memory decision.  The only
policy knob is ``max_live_buffers``, which is a semantic live-range budget
expressed in buffers, not in bytes of a particular target.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Iterator, Sequence

from gBite.ir.loop import (
    Alloc,
    Assign,
    Barrier,
    BinaryOp,
    Buffer,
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
    buffer_usage,
)
from gBite.block.analysis import collect_parallel_domains, is_contraction_reduce


DEFAULT_MAX_LIVE_BUFFERS = 16


# ---------------------------------------------------------------------------
# Report records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FusionRejection:
    """One producer/consumer pair that was not fused."""

    producer: str
    consumer: str
    gate: str
    reason: str


@dataclass(frozen=True)
class FusionGroup:
    """A barrier-delimited group of phases executed as one kernel candidate."""

    phases: tuple[str, ...]
    reads: frozenset[str]
    writes: frozenset[str]
    barrier_before: bool = False
    kind: str = "single"


@dataclass
class FusionPlan:
    """The fused program plus the deterministic fusion report."""

    program: Program
    groups: tuple[FusionGroup, ...] = ()
    rejections: tuple[FusionRejection, ...] = ()
    fusions: tuple[str, ...] = ()
    phases_before: int = 0
    phases_after: int = 0
    barriers_before: int = 0
    barriers_after: int = 0

    @property
    def group_count(self) -> int:
        return len(self.groups)

    def summary(self) -> str:
        lines = [
            (
                f"fusion: {self.phases_before} phases -> {self.phases_after} "
                f"phases in {self.group_count} groups; "
                f"barriers {self.barriers_before} -> {self.barriers_after}"
            )
        ]
        for index, group in enumerate(self.groups):
            label = "+".join(group.phases)
            lines.append(f"  group {index}: {label} [{group.kind}]")
        for rejection in self.rejections:
            lines.append(
                f"  reject {rejection.producer} -> {rejection.consumer} "
                f"({rejection.gate}): {rejection.reason}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Expression / statement rewriting
# ---------------------------------------------------------------------------


class _FusionError(Exception):
    """Internal: a candidate pair cannot be fused for the recorded reason."""

    def __init__(self, gate: str, reason: str) -> None:
        super().__init__(reason)
        self.gate = gate
        self.reason = reason


def _as_components(index: Any) -> tuple[Any, ...]:
    if isinstance(index, Index):
        return index.components
    if isinstance(index, (tuple, list)):
        return tuple(index)
    return (index,)


def _iterate_phases(items: Iterable[Any]) -> Iterator[Phase]:
    for item in items:
        if isinstance(item, Phase):
            yield item
        elif isinstance(item, (Repeat, While)):
            yield from _iterate_phases(item.body)


def _count_phases(items: Iterable[Any]) -> int:
    return sum(1 for _ in _iterate_phases(items))


def _count_barriers(items: Iterable[Any]) -> int:
    total = 0
    for item in items:
        if isinstance(item, Barrier):
            total += 1
        elif isinstance(item, (Repeat, While)):
            total += _count_barriers(item.body)
    return total


def _walk_values(value: Any) -> Iterator[Any]:
    """Yield every expression node reachable from ``value``."""
    yield value
    if isinstance(value, Index):
        for component in value.components:
            yield from _walk_values(component)
    elif isinstance(value, BinaryOp):
        yield from _walk_values(value.left)
        yield from _walk_values(value.right)
    elif isinstance(value, UnaryOp):
        yield from _walk_values(value.operand)
    elif isinstance(value, Select):
        yield from _walk_values(value.condition)
        yield from _walk_values(value.if_true)
        yield from _walk_values(value.if_false)
    elif isinstance(value, Load):
        yield from _walk_values(value.index)
    elif isinstance(value, Reduce):
        yield from _walk_values(value.axis)
        yield from _walk_values(value.extent)
        yield from _walk_values(value.value)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _walk_values(item)
    elif isinstance(value, LoopVar):
        yield from _walk_values(value.extent)


def _contains_dynamic_load(value: Any) -> bool:
    """True when a load index is itself computed from another buffer load."""
    for node in _walk_values(value):
        if not isinstance(node, Load):
            continue
        for component in _walk_values(node.index):
            if isinstance(component, Load):
                return True
    return False


def _contains_call(value: Any) -> bool:
    return any(isinstance(node, Call) for node in _walk_values(value))


def _contains_contraction(value: Any) -> bool:
    return any(
        isinstance(node, Reduce) and is_contraction_reduce(node)
        for node in _walk_values(value)
    )


def _contains_contraction_in(items: Iterable[Any]) -> bool:
    """True when a statement sequence contains a contraction reduction."""

    for item in items:
        if isinstance(item, Assign):
            if _contains_contraction(item.value):
                return True
        elif isinstance(item, Store):
            if _contains_contraction(item.value):
                return True
        elif isinstance(item, (Parallel, Serial, Repeat, While)):
            if _contains_contraction_in(item.body):
                return True
        elif isinstance(item, If):
            if _contains_contraction_in(item.then_body):
                return True
            if _contains_contraction_in(item.else_body):
                return True
    return False


def _is_contraction_operand_value(value: Any) -> bool:
    """True when inlining ``value`` preserves a matmul operand's index lanes.

    A contraction is recognized from the operand loads' last two index
    components being loop variables.  Fusing a reshape, broadcast, or
    elementwise producer would replace those variables with computed indices
    and hide the contraction, so such producers stay materialized.
    """

    if not isinstance(value, Load):
        return False
    return all(isinstance(component, Var) for component in _as_components(value.index))


def _contains_reduction(items: Iterable[Any]) -> bool:
    """True when a statement sequence contains any reduction expression."""

    for item in items:
        if isinstance(item, Assign):
            if any(isinstance(node, Reduce) for node in _walk_values(item.value)):
                return True
        elif isinstance(item, Store):
            if any(
                isinstance(node, Reduce)
                for node in _walk_values(item.value)
            ):
                return True
        elif isinstance(item, (Parallel, Serial, Repeat, While)):
            if _contains_reduction(item.body):
                return True
        elif isinstance(item, If):
            if _contains_reduction(item.then_body):
                return True
            if _contains_reduction(item.else_body):
                return True
    return False


def _expand(value: Any, bindings: dict[str, Any], subst: dict[str, Any]) -> Any:
    """Inline local assignments and substitute loop variables."""
    if isinstance(value, Var):
        if value.name in subst:
            return subst[value.name]
        if value.name in bindings:
            return _expand(bindings[value.name], bindings, subst)
        return value
    if isinstance(value, Const):
        return value
    if isinstance(value, BinaryOp):
        return BinaryOp(
            value.op,
            _expand(value.left, bindings, subst),
            _expand(value.right, bindings, subst),
        )
    if isinstance(value, UnaryOp):
        return UnaryOp(
            value.op,
            _expand(value.operand, bindings, subst),
            dtype=value.dtype,
        )
    if isinstance(value, Select):
        return Select(
            _expand(value.condition, bindings, subst),
            _expand(value.if_true, bindings, subst),
            _expand(value.if_false, bindings, subst),
        )
    if isinstance(value, Index):
        return Index(tuple(_expand(item, bindings, subst) for item in value.components))
    if isinstance(value, Load):
        return replace(
            value,
            index=_expand(value.index, bindings, subst),
        )
    if isinstance(value, Reduce):
        return replace(
            value,
            axis=_expand(value.axis, bindings, subst),
            extent=_expand(value.extent, bindings, subst),
            value=_expand(value.value, bindings, subst),
        )
    if isinstance(value, LoopVar):
        return replace(value, extent=_expand(value.extent, bindings, subst))
    if isinstance(value, (tuple, list)):
        return type(value)(_expand(item, bindings, subst) for item in value)
    return value


def _rewrite_value(value: Any, buffer_name: str, inline: Any) -> Any:
    """Replace every ``Load(buffer_name, idx)`` with ``inline(idx)``."""
    if isinstance(value, Load):
        index = _rewrite_value(value.index, buffer_name, inline)
        if value.buffer_name == buffer_name:
            return inline(index)
        return replace(value, index=index)
    if isinstance(value, BinaryOp):
        return BinaryOp(
            value.op,
            _rewrite_value(value.left, buffer_name, inline),
            _rewrite_value(value.right, buffer_name, inline),
        )
    if isinstance(value, UnaryOp):
        return UnaryOp(
            value.op,
            _rewrite_value(value.operand, buffer_name, inline),
            dtype=value.dtype,
        )
    if isinstance(value, Select):
        return Select(
            _rewrite_value(value.condition, buffer_name, inline),
            _rewrite_value(value.if_true, buffer_name, inline),
            _rewrite_value(value.if_false, buffer_name, inline),
        )
    if isinstance(value, Index):
        return Index(
            tuple(_rewrite_value(item, buffer_name, inline) for item in value.components)
        )
    if isinstance(value, Reduce):
        return replace(
            value,
            axis=_rewrite_value(value.axis, buffer_name, inline),
            extent=_rewrite_value(value.extent, buffer_name, inline),
            value=_rewrite_value(value.value, buffer_name, inline),
        )
    if isinstance(value, LoopVar):
        return replace(
            value,
            extent=_rewrite_value(value.extent, buffer_name, inline),
        )
    if isinstance(value, (tuple, list)):
        return type(value)(_rewrite_value(item, buffer_name, inline) for item in value)
    return value


def _rewrite_statement(statement: Any, buffer_name: str, inline: Any) -> Any:
    if isinstance(statement, Assign):
        return Assign(
            statement.target,
            _rewrite_value(statement.value, buffer_name, inline),
        )
    if isinstance(statement, Store):
        return replace(
            statement,
            index=_rewrite_value(statement.index, buffer_name, inline),
            value=_rewrite_value(statement.value, buffer_name, inline),
        )
    if isinstance(statement, Alloc):
        return replace(
            statement,
            shape=_rewrite_value(statement.shape, buffer_name, inline),
        )
    if isinstance(statement, (Parallel, Serial)):
        return replace(
            statement,
            body=[
                _rewrite_statement(item, buffer_name, inline)
                for item in statement.body
            ],
        )
    if isinstance(statement, If):
        return replace(
            statement,
            cond=_rewrite_value(statement.cond, buffer_name, inline),
            then_body=[
                _rewrite_statement(item, buffer_name, inline)
                for item in statement.then_body
            ],
            else_body=[
                _rewrite_statement(item, buffer_name, inline)
                for item in statement.else_body
            ],
        )
    if isinstance(statement, Repeat):
        return replace(
            statement,
            count=_rewrite_value(statement.count, buffer_name, inline),
            body=[
                _rewrite_statement(item, buffer_name, inline)
                for item in statement.body
            ],
        )
    if isinstance(statement, While):
        return replace(
            statement,
            cond=_rewrite_value(statement.cond, buffer_name, inline),
            body=[
                _rewrite_statement(item, buffer_name, inline)
                for item in statement.body
            ],
        )
    if isinstance(statement, Call):
        return replace(
            statement,
            args=tuple(
                _rewrite_value(item, buffer_name, inline) for item in statement.args
            ),
        )
    return statement


def _count_loads(items: Iterable[Any], buffer_name: str) -> int:
    total = 0
    for item in items:
        if isinstance(item, Phase):
            total += _count_loads(item.body, buffer_name)
        elif isinstance(item, Assign):
            total += sum(
                1
                for node in _walk_values(item.value)
                if isinstance(node, Load) and node.buffer_name == buffer_name
            )
        elif isinstance(item, Store):
            total += sum(
                1
                for node in _walk_values(item.index)
                if isinstance(node, Load) and node.buffer_name == buffer_name
            )
            total += sum(
                1
                for node in _walk_values(item.value)
                if isinstance(node, Load) and node.buffer_name == buffer_name
            )
        elif isinstance(item, (Parallel, Serial, Repeat, While)):
            total += _count_loads(item.body, buffer_name)
        elif isinstance(item, If):
            total += _count_loads(item.then_body, buffer_name)
            total += _count_loads(item.else_body, buffer_name)
    return total


def _map_vars(value: Any, rename: dict[str, str]) -> Any:
    """Rename phase-local variables inside an expression."""
    if isinstance(value, Var):
        return Var(rename.get(value.name, value.name))
    if isinstance(value, Const):
        return value
    if isinstance(value, BinaryOp):
        return BinaryOp(
            value.op,
            _map_vars(value.left, rename),
            _map_vars(value.right, rename),
        )
    if isinstance(value, UnaryOp):
        return UnaryOp(
            value.op,
            _map_vars(value.operand, rename),
            dtype=value.dtype,
        )
    if isinstance(value, Select):
        return Select(
            _map_vars(value.condition, rename),
            _map_vars(value.if_true, rename),
            _map_vars(value.if_false, rename),
        )
    if isinstance(value, Index):
        return Index(tuple(_map_vars(item, rename) for item in value.components))
    if isinstance(value, Load):
        return replace(value, index=_map_vars(value.index, rename))
    if isinstance(value, Reduce):
        return replace(
            value,
            axis=_map_vars(value.axis, rename),
            extent=_map_vars(value.extent, rename),
            value=_map_vars(value.value, rename),
        )
    if isinstance(value, LoopVar):
        return replace(value, extent=_map_vars(value.extent, rename))
    if isinstance(value, (tuple, list)):
        return type(value)(_map_vars(item, rename) for item in value)
    return value


def _map_statement_vars(statement: Any, rename: dict[str, str]) -> Any:
    if isinstance(statement, Assign):
        return Assign(statement.target, _map_vars(statement.value, rename))
    if isinstance(statement, Store):
        return replace(
            statement,
            index=_map_vars(statement.index, rename),
            value=_map_vars(statement.value, rename),
        )
    if isinstance(statement, Alloc):
        return replace(statement, shape=_map_vars(statement.shape, rename))
    if isinstance(statement, (Parallel, Serial)):
        return replace(
            statement,
            domain=tuple(
                LoopVar(loop_var.name, _map_vars(loop_var.extent, rename))
                for loop_var in statement.domain
            ),
            body=[
                _map_statement_vars(item, rename) for item in statement.body
            ],
        )
    if isinstance(statement, If):
        return replace(
            statement,
            cond=_map_vars(statement.cond, rename),
            then_body=[
                _map_statement_vars(item, rename)
                for item in statement.then_body
            ],
            else_body=[
                _map_statement_vars(item, rename)
                for item in statement.else_body
            ],
        )
    if isinstance(statement, Repeat):
        return replace(
            statement,
            count=_map_vars(statement.count, rename),
            body=[
                _map_statement_vars(item, rename) for item in statement.body
            ],
        )
    if isinstance(statement, While):
        return replace(
            statement,
            cond=_map_vars(statement.cond, rename),
            body=[
                _map_statement_vars(item, rename) for item in statement.body
            ],
        )
    if isinstance(statement, Call):
        return replace(
            statement,
            args=tuple(_map_vars(item, rename) for item in statement.args),
        )
    return statement


def _cse_items(items: Iterable[Any]) -> list[Any]:
    """Drop duplicate local assignments in a statement sequence.

    The pass is deliberately conservative: the candidate set is cleared after
    any statement that may mutate or branch, so two loads are only merged when
    no intervening effect can change them.
    """

    rename: dict[str, str] = {}
    canonical: list[tuple[Any, str]] = []
    result: list[Any] = []
    for item in items:
        item = _map_statement_vars(item, rename)
        if isinstance(item, Assign):
            duplicate = None
            for value, target in canonical:
                if value == item.value:
                    duplicate = target
                    break
            if duplicate is not None:
                rename[item.target] = duplicate
                continue
            canonical.append((item.value, item.target))
            result.append(item)
            continue

        result.append(_cse_statement(item))
        canonical.clear()
    return result


def _cse_statement(statement: Any) -> Any:
    if isinstance(statement, (Parallel, Serial)):
        return replace(statement, body=_cse_items(statement.body))
    if isinstance(statement, If):
        return replace(
            statement,
            then_body=_cse_items(statement.then_body),
            else_body=_cse_items(statement.else_body),
        )
    if isinstance(statement, (Repeat, While)):
        return replace(statement, body=_cse_items(statement.body))
    if isinstance(statement, Phase):
        return replace(statement, body=_cse_items(statement.body))
    return statement


# ---------------------------------------------------------------------------
# Group report
# ---------------------------------------------------------------------------


def _group_kind(phases: Sequence[Phase]) -> str:
    if len(phases) <= 1:
        return "single"
    usages = [buffer_usage(phase.body) for phase in phases]
    for left in range(len(phases)):
        left_reads, left_writes = usages[left]
        for right in range(left + 1, len(phases)):
            right_reads, right_writes = usages[right]
            if left_writes & (right_reads | right_writes):
                return "fused"
            if left_reads & right_writes:
                return "fused"
    return "multi_output_siblings"


def _collect_groups(items: Iterable[Any]) -> tuple[FusionGroup, ...]:
    groups: list[FusionGroup] = []
    current: list[Phase] = []
    barrier_before = False

    def flush() -> None:
        nonlocal current, barrier_before
        if not current:
            barrier_before = False
            return
        reads: set[str] = set()
        writes: set[str] = set()
        for phase in current:
            phase_reads, phase_writes = buffer_usage(phase.body)
            reads |= phase_reads
            writes |= phase_writes
        groups.append(
            FusionGroup(
                phases=tuple(phase.name for phase in current),
                reads=frozenset(reads),
                writes=frozenset(writes),
                barrier_before=barrier_before,
                kind=_group_kind(current),
            )
        )
        current = []
        barrier_before = False

    for item in items:
        if isinstance(item, Phase):
            current.append(item)
            continue
        flush()
        if isinstance(item, Barrier):
            barrier_before = True
        elif isinstance(item, (Repeat, While)):
            groups.extend(_collect_groups(item.body))
            barrier_before = True
        else:
            barrier_before = True
    flush()
    return tuple(groups)


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------


@dataclass
class _Producer:
    """The inlineable shape of a producer phase."""

    parallel: Parallel
    store: Store
    buffer: Buffer
    bindings: dict[str, Any]


class FusionPass:
    def __init__(
        self,
        program: Program,
        shape_env: Any = None,
        *,
        max_live_buffers: int = DEFAULT_MAX_LIVE_BUFFERS,
    ) -> None:
        self.program = program
        self.shape_env = shape_env
        self.max_live_buffers = max_live_buffers

    # -- public entry ---------------------------------------------------
    def plan(self) -> FusionPlan:
        self.program.verify()
        items = list(self.program.body)
        phases_before = _count_phases(items)
        barriers_before = _count_barriers(items)
        items = self._remove_dead_phases(items)
        fusions: list[str] = []
        rejections: list[FusionRejection] = []
        seen_rejections: set[tuple[str, str, str]] = set()

        def record(producer: Phase, consumer: Phase, gate: str, reason: str) -> None:
            key = (producer.name, consumer.name, gate)
            if key in seen_rejections:
                return
            seen_rejections.add(key)
            rejections.append(FusionRejection(producer.name, consumer.name, gate, reason))

        while True:
            changed = False
            for index in range(1, len(items) - 1):
                if not isinstance(items[index], Barrier):
                    continue
                producer = items[index - 1]
                consumer = items[index + 1]
                if not isinstance(producer, Phase) or not isinstance(consumer, Phase):
                    continue
                try:
                    fused = self._fuse_pair(producer, consumer, items)
                except _FusionError as error:
                    record(producer, consumer, error.gate, error.reason)
                    continue
                fusions.append(f"{producer.name} -> {consumer.name}")
                items[index - 1] = fused
                del items[index : index + 2]
                changed = True
                break
            if not changed:
                break

        items = self._prune_barriers(items)
        items = [_cse_statement(item) for item in items]
        program = self._rebuild(items)
        program.verify()
        return FusionPlan(
            program=program,
            groups=_collect_groups(program.body),
            rejections=tuple(rejections),
            fusions=tuple(fusions),
            phases_before=phases_before,
            phases_after=_count_phases(program.body),
            barriers_before=barriers_before,
            barriers_after=_count_barriers(program.body),
        )

    def run(self) -> Program:
        return self.plan().program

    # -- fusion legality -------------------------------------------------
    def _fuse_pair(self, producer: Phase, consumer: Phase, items: list[Any]) -> Phase:
        candidate = self._producer(producer)
        buffer = candidate.buffer
        if buffer.role == "output":
            raise _FusionError(
                "output_buffer",
                "producer writes a program output; keep it materialized",
            )
        if buffer.role != "workspace":
            raise _FusionError(
                "non_workspace_output",
                f"producer writes a {buffer.role} buffer {buffer.name!r}",
            )

        consumer_reads, consumer_writes = buffer_usage(consumer.body)
        if buffer.name not in consumer_reads:
            raise _FusionError(
                "no_dependency",
                f"consumer does not read {buffer.name!r}",
            )
        if buffer.name in consumer_writes:
            raise _FusionError(
                "output_overwrite",
                "consumer also writes the producer output",
            )

        producer_reads, producer_writes = buffer_usage(producer.body)
        producer_value = _expand(candidate.store.value, candidate.bindings, {})
        if (producer_reads - {buffer.name}) & consumer_writes:
            raise _FusionError(
                "write_after_read",
                "consumer writes a buffer the producer reads",
            )
        if _contains_call(producer_value):
            raise _FusionError(
                "opaque_call",
                "producer contains an opaque call",
            )
        if producer.name.endswith(":partial"):
            raise _FusionError(
                "reduction_scope",
                "consumer needs the producer's finalized grid reduction",
            )
        if _contains_dynamic_load(producer_value):
            raise _FusionError(
                "dynamic_gather",
                "producer contains a data-dependent load that cannot be proven tileable",
            )
        for node in _walk_values(producer_value):
            if isinstance(node, Reduce) and node.scope != "block":
                raise _FusionError(
                    "reduction_scope",
                    f"producer has a {node.scope!r}-scoped reduction",
                )

        contraction_producer = _contains_contraction(producer_value)
        if contraction_producer and _contains_reduction(consumer.body):
            raise _FusionError(
                "contraction_reduction",
                "fusing would nest a reduction inside a matmul epilogue; "
                "keep the contraction kernel dot-schedulable",
            )
        if contraction_producer and _count_loads(consumer.body, buffer.name) > 1:
            # A pointwise consumer may read the producer several times (the
            # tanh GELU approximation is the common case: ``0.5*x*(1+tanh(
            # ...x...))``).  Inlining the producer once per read would
            # duplicate the contraction, and a kernel with more than one
            # reduction is no longer dot-schedulable.  Keep the matmul
            # materialized so it stays a single ``tl.dot`` kernel.
            raise _FusionError(
                "contraction_duplication",
                "consumer reads the contraction result more than once; "
                "inlining would duplicate the matmul and hide it from the "
                "dot scheduler",
            )
        if _contains_contraction_in(consumer.body) and _contains_reduction(
            producer.body
        ):
            raise _FusionError(
                "contraction_operand_reduction",
                "fusing a reduction into a matmul operand hides the "
                "contraction; keep the producer materialized",
            )
        if _contains_contraction_in(
            consumer.body
        ) and not _is_contraction_operand_value(producer_value):
            raise _FusionError(
                "contraction_operand_layout",
                "fusing would replace a matmul operand load with a computed "
                "index and hide the contraction; keep the producer "
                "materialized",
            )

        for other in _iterate_phases(items):
            if other is producer or other is consumer:
                continue
            other_reads, other_writes = buffer_usage(other.body)
            if buffer.name in other_reads:
                raise _FusionError(
                    "multiple_consumers",
                    "producer output has another consumer; keep it materialized",
                )
            if buffer.name in other_writes:
                raise _FusionError(
                    "multiple_writers",
                    "producer output has another writer",
                )

        external = (
            (producer_reads - {buffer.name})
            | (consumer_reads - {buffer.name})
            | (producer_writes - {buffer.name})
            | (consumer_writes - {buffer.name})
        )
        if len(external) > self.max_live_buffers:
            raise _FusionError(
                "live_range",
                f"combined live range uses {len(external)} buffers "
                f"(budget {self.max_live_buffers})",
            )

        def inline(index: Any) -> Any:
            components = _as_components(index)
            domain = candidate.parallel.domain
            if len(components) != len(domain):
                raise _FusionError(
                    "index_rank",
                    "consumer load index rank does not match the producer domain",
                )
            if contraction_producer:
                # The dot lowering needs the contraction's M/N lanes to line
                # up with the fused kernel's launch domain.  A permuted or
                # computed read index would hide them, so keep the producer
                # materialized instead.
                if len(components) < 2 or not all(
                    isinstance(component, Var)
                    for component in components[-2:]
                ):
                    raise _FusionError(
                        "contraction_layout",
                        "consumer load index is not an identity layout; "
                        "fusing would obscure the matmul M/N lanes",
                    )
                # The fused phase is launched over the consumer's domain, and
                # the reduce's M/N axes become the last two read components.
                # They must therefore *be* the consumer domain's last two
                # axes; otherwise the fused kernel cannot be dot-scheduled.
                fused_axes = tuple(
                    component.name for component in components[-2:]
                )
                consumer_domains = collect_parallel_domains([consumer])
                if not any(
                    len(domain) >= 2
                    and (domain[-2].name, domain[-1].name) == fused_axes
                    for domain in consumer_domains
                ):
                    raise _FusionError(
                        "contraction_layout",
                        "consumer launch domain does not end with the fused "
                        "matmul M/N axes; keep the contraction kernel "
                        "dot-schedulable",
                    )
            subst = {
                loop_var.name: component
                for loop_var, component in zip(domain, components)
            }
            return _expand(producer_value, {}, subst)

        body = [
            _rewrite_statement(item, buffer.name, inline)
            for item in consumer.body
        ]
        if _count_loads(body, buffer.name) != 0:
            raise _FusionError(
                "remaining_load",
                "not every consumer load of the producer output could be inlined",
            )

        names = list(producer.attrs.get("fusion", (producer.name,)))
        names.extend(consumer.attrs.get("fusion", (consumer.name,)))
        return Phase(
            name=f"{producer.name}+{consumer.name}",
            body=body,
            attrs={**consumer.attrs, "fusion": names},
        )

    def _producer(self, phase: Phase) -> _Producer:
        if len(phase.body) != 1 or not isinstance(phase.body[0], Parallel):
            raise _FusionError(
                "producer_shape",
                "producer body is not a single parallel region",
            )
        parallel = phase.body[0]
        body = parallel.body
        if not body or not isinstance(body[-1], Store):
            raise _FusionError(
                "producer_shape",
                "producer does not end in a single store",
            )
        stores = [item for item in body if isinstance(item, Store)]
        if len(stores) != 1:
            raise _FusionError(
                "multiple_outputs",
                "producer has more than one store",
            )
        if any(not isinstance(item, (Assign, Store)) for item in body[:-1]):
            raise _FusionError(
                "producer_shape",
                "producer body contains control flow or nested loops",
            )

        store = body[-1]
        buffer = store.buffer
        if not isinstance(buffer, Buffer):
            declared = self.program.buffer(buffer)
            if declared is None:
                raise _FusionError(
                    "unknown_buffer",
                    f"producer store target {buffer!r} is not declared",
                )
            buffer = declared

        domain = parallel.domain
        components = _as_components(store.index)
        if len(components) != len(domain) or len(domain) != buffer.rank:
            raise _FusionError(
                "write_index",
                "producer write index does not cover its iteration domain",
            )
        for component, loop_var in zip(components, domain):
            if not isinstance(component, Var) or component.name != loop_var.name:
                raise _FusionError(
                    "layout_conflict",
                    "producer write index is not the identity map; "
                    "fusing would need an expensive layout transform",
                )

        bindings: dict[str, Any] = {}
        for item in body[:-1]:
            bindings[item.target] = item.value
        return _Producer(parallel=parallel, store=store, buffer=buffer, bindings=bindings)

    # -- program rebuilding ---------------------------------------------
    def _remove_dead_phases(self, items: list[Any]) -> list[Any]:
        """Drop top-level phases whose workspace outputs are never read."""

        output_names = {buffer.name for buffer in self.program.outputs}
        changed = True
        while changed:
            changed = False
            reads, _ = buffer_usage(items)
            kept: list[Any] = []
            for item in items:
                if isinstance(item, Phase):
                    _, writes = buffer_usage(item.body)
                    if writes and not (writes & (reads | output_names)):
                        changed = True
                        continue
                kept.append(item)
            items = kept
        return items

    def _prune_barriers(self, items: list[Any]) -> list[Any]:
        """Recompute barriers with a real RAW/WAW/WAR hazard scan.

        Existing barriers are not trusted: after fusion a phase may have lost
        its dependency on the producer output, and a barrier that is no longer
        needed should disappear.  Unlike loop formation's deliberately
        conservative ``reads | writes`` adjacency scan, this scan does not put
        a barrier between two phases that only *read* the same buffer, which is
        what lets independent sibling consumers share a group.
        """

        result: list[Any] = []
        segment: list[Any] = []

        def flush_segment() -> None:
            if not segment:
                return
            # Barriers at the edges separate this segment from a non-phase
            # item (Repeat/While/Call); those are not ours to remove.
            starts_with_barrier = isinstance(segment[0], Barrier)
            ends_with_barrier = isinstance(segment[-1], Barrier)
            phases = [item for item in segment if isinstance(item, Phase)]
            if not phases:
                if starts_with_barrier or ends_with_barrier:
                    result.append(Barrier())
                segment.clear()
                return
            if starts_with_barrier:
                result.append(Barrier())

            reads: set[str] = set()
            writes: set[str] = set()
            for index, phase in enumerate(phases):
                phase_reads, phase_writes = buffer_usage(phase.body)
                hazard = bool(
                    (phase_reads & writes)
                    or (phase_writes & writes)
                    or (phase_writes & reads)
                )
                if index > 0 and hazard:
                    result.append(Barrier())
                    reads = set()
                    writes = set()
                result.append(phase)
                reads |= phase_reads
                writes |= phase_writes

            if ends_with_barrier:
                result.append(Barrier())
            segment.clear()

        for item in items:
            if isinstance(item, (Phase, Barrier)):
                segment.append(item)
                continue
            flush_segment()
            result.append(item)
        flush_segment()
        return result

    def _rebuild(self, items: list[Any]) -> Program:
        program = Program(
            shape_params=list(self.program.shape_params),
            buffers={
                key: list(value)
                for key, value in self.program.buffers.items()
            },
            body=items,
            attrs=dict(self.program.attrs),
            constraints=list(self.program.constraints),
        )
        reads, writes = buffer_usage(program.body)
        used = reads | writes
        program.buffers["workspaces"] = [
            buffer
            for buffer in program.buffers.get("workspaces", ())
            if buffer.name in used
        ]
        return program


def interchange_parallel_axes(phase: Phase, first: int, second: int) -> Phase:
    """Reorder two axes of a phase's parallel region(s).

    ``Parallel`` promises independence across its domain, so its axes have no
    observable order.  Reordering the domain metadata is legal and lets a
    later stage choose a different loop order without touching the body.
    ``Serial`` nests are deliberately not interchanged because their order is
    observable.
    """

    body: list[Any] = []
    for item in phase.body:
        if not isinstance(item, Parallel):
            raise ValueError(
                "interchange_parallel_axes requires a phase made of Parallel regions"
            )
        domain = list(item.domain)
        if not domain:
            body.append(item)
            continue
        rank = len(domain)
        left = first % rank
        right = second % rank
        if left == right:
            body.append(item)
            continue
        domain[left], domain[right] = domain[right], domain[left]
        body.append(replace(item, domain=tuple(domain)))
    return replace(phase, body=body)


def fuse(program: Program, shape_env: Any = None) -> Program:
    """Return a fused copy of ``program`` (kept for the original pass API)."""

    return FusionPass(program, shape_env).run()


def plan_fusion(program: Program, shape_env: Any = None) -> FusionPlan:
    """Return the fused program together with the deterministic fusion report."""

    return FusionPass(program, shape_env).plan()


__all__ = [
    "DEFAULT_MAX_LIVE_BUFFERS",
    "FusionGroup",
    "FusionPass",
    "FusionPlan",
    "FusionRejection",
    "fuse",
    "interchange_parallel_axes",
    "plan_fusion",
]
