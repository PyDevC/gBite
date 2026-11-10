"""Fission and workspace materialization for Loop IR.

Fission turns the post-fusion super-program into an ordered list of kernels.
It never schedules a kernel: every kernel body is a barrier-free phase
sequence, and the only decisions made here are structural.

The pass also performs the semantic half of the workspace problem:

* live-in/live-out analysis around every launch boundary;
* a materialize-vs-recompute decision for every cross-kernel value;
* workspace shape/dtype/alignment metadata and liveness;
* greedy reuse of workspace slots with proven non-overlapping lifetimes;
* aliasing checks that keep inputs, constants, and observable outputs out of
  the reuse pool.

No tile size, warp count, shared-memory budget, or autotune parameter is
produced here.  Those belong to Block IR.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

from gBite.block.analysis import is_contraction_reduce
from gBite.ir.loop import (
    Barrier,
    Buffer,
    Call,
    Const,
    If,
    Kernel,
    Parallel,
    Phase,
    Program,
    Reduce,
    Repeat,
    Serial,
    While,
    buffer_usage,
)
from gBite.ir.loop.printer import program_to_text


MAX_UNROLL = 64


class FissionError(RuntimeError):
    """A super-program cannot be fissioned without losing materialized values."""


# ---------------------------------------------------------------------------
# Report records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FissionDecision:
    """A structural choice made while splitting the super-program."""

    kind: str
    subject: str
    action: str
    reason: str


@dataclass(frozen=True)
class MaterializationDecision:
    """What fission did with one cross-kernel value."""

    buffer: str
    action: str
    reason: str
    lifetime: tuple[int, int]
    recompute_eligible: bool = False


@dataclass(frozen=True)
class WorkspaceSlot:
    """One reusable workspace allocation."""

    index: int
    buffers: tuple[str, ...]
    shape: tuple[Any, ...]
    dtype: Any
    alignment: int | None
    first_kernel: int
    last_kernel: int


@dataclass
class FissionPlan:
    """The fissioned launch sequence plus its workspace plan."""

    program: Program
    kernels: tuple[Kernel, ...]
    workspaces: tuple[WorkspaceSlot, ...] = ()
    materializations: tuple[MaterializationDecision, ...] = ()
    decisions: tuple[FissionDecision, ...] = ()

    @property
    def kernel_count(self) -> int:
        return len(self.kernels)

    def summary(self) -> str:
        lines = [
            (
                f"fission: {len(self.kernels)} kernels, "
                f"{len(self.materializations)} materialized value(s), "
                f"{len(self.workspaces)} workspace slot(s)"
            )
        ]
        for index, kernel in enumerate(self.kernels):
            lines.append(
                f"  kernel {index}: {kernel.name} "
                f"in={list(kernel.attrs.get('live_in', ()))} "
                f"out={list(kernel.attrs.get('live_out', ()))}"
            )
        for decision in self.materializations:
            marker = " (recompute candidate)" if decision.recompute_eligible else ""
            lines.append(
                f"  {decision.action} {decision.buffer} "
                f"[{decision.lifetime[0]}..{decision.lifetime[1]}]: "
                f"{decision.reason}{marker}"
            )
        for slot in self.workspaces:
            lines.append(
                f"  slot {slot.index}: {list(slot.buffers)} "
                f"lifetime={slot.first_kernel}..{slot.last_kernel}"
            )
        for decision in self.decisions:
            lines.append(
                f"  {decision.kind} {decision.subject}: "
                f"{decision.action} ({decision.reason})"
            )
        return "\n".join(lines)

    def to_program(self) -> Program:
        """Rebuild the launch sequence as a runnable reference program.

        Concrete ``Repeat`` bodies were unrolled into individual kernels, so
        this returns a flat phase/barrier program in true launch order.
        Symbolic loops are reconstructed as host loops around their grouped
        kernels.
        """

        body: list[Any] = []
        index = 0
        while index < len(self.kernels):
            kernel = self.kernels[index]
            loop_id = kernel.attrs.get("repeat_id")
            symbolic = (
                loop_id is not None
                and not kernel.attrs.get("repeat_unrolled", False)
            )
            if symbolic:
                group: list[Kernel] = []
                while (
                    index < len(self.kernels)
                    and self.kernels[index].attrs.get("repeat_id") == loop_id
                    and not self.kernels[index].attrs.get(
                        "repeat_unrolled", False
                    )
                ):
                    group.append(self.kernels[index])
                    index += 1
                if body:
                    body.append(Barrier())
                loop_body: list[Any] = []
                for position, item in enumerate(group):
                    if position > 0 or item.attrs.get("barrier_before", False):
                        loop_body.append(Barrier())
                    loop_body.extend(item.body)
                loop_body.append(Barrier())
                if kernel.attrs.get("repeat_kind") == "while":
                    body.append(
                        While(kernel.attrs["repeat_condition"], loop_body)
                    )
                else:
                    body.append(
                        Repeat(kernel.attrs["repeat_count"], loop_body)
                    )
                continue

            if body:
                body.append(Barrier())
            body.extend(kernel.body)
            index += 1

        program = Program(
            shape_params=list(self.program.shape_params),
            buffers={
                key: list(value)
                for key, value in self.program.buffers.items()
            },
            body=body,
            attrs=dict(self.program.attrs),
            constraints=list(self.program.constraints),
        )
        program.verify()
        return program


# ---------------------------------------------------------------------------
# Internal segmentation types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LoopContext:
    identifier: int
    kind: str
    count: Any = None
    condition: Any = None
    iteration: int | None = None


@dataclass
class _Segment:
    items: list[Any]
    barrier_before: bool = False
    loop: _LoopContext | None = None
    position: int = 0
    length: int = 1


@dataclass
class _SlotBuilder:
    shape: tuple[Any, ...]
    dtype: Any
    alignment: int | None
    buffers: list[str] = field(default_factory=list)
    first_kernel: int = 0
    last_kernel: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _contains_barrier(items: Iterable[Any]) -> bool:
    for item in items:
        if isinstance(item, Barrier):
            return True
        if isinstance(item, (Repeat, While)) and _contains_barrier(item.body):
            return True
    return False


def _contains_nested_barrier_loop(items: Iterable[Any]) -> bool:
    for item in items:
        if isinstance(item, (Repeat, While)):
            if _contains_barrier(item.body):
                return True
    return False


def _concrete_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, Const) and isinstance(value.value, int):
        return value.value
    return None


def _buffer_names(items: Iterable[Any]) -> frozenset[str]:
    reads, writes = buffer_usage(items)
    return reads | writes


def _phase_names(items: Iterable[Any]) -> tuple[str, ...]:
    names: list[str] = []
    for item in items:
        if isinstance(item, Phase):
            names.append(item.name)
        elif isinstance(item, (Repeat, While)):
            names.extend(_phase_names(item.body))
    return tuple(names)


def _contains_reduce(items: Iterable[Any]) -> bool:
    for item in items:
        if isinstance(item, (Phase, Parallel, Serial, Repeat, While)):
            if _contains_reduce(item.body):
                return True
        elif isinstance(item, If):
            if (
                _value_has_reduce(item.cond)
                or _contains_reduce(item.then_body)
                or _contains_reduce(item.else_body)
            ):
                return True
        elif isinstance(item, Call):
            if any(_value_has_reduce(argument) for argument in item.args):
                return True
        elif hasattr(item, "value") and _value_has_reduce(item.value):
            return True
    return False


def _value_has_reduce(value: Any) -> bool:
    if isinstance(value, Reduce):
        return True
    if isinstance(value, (tuple, list)):
        return any(_value_has_reduce(item) for item in value)
    for name in (
        "left",
        "right",
        "operand",
        "condition",
        "if_true",
        "if_false",
        "index",
        "components",
        "axis",
        "extent",
        "value",
    ):
        if hasattr(value, name):
            if _value_has_reduce(getattr(value, name)):
                return True
    return False


def _contains_contraction(items: Iterable[Any]) -> bool:
    for item in items:
        if isinstance(item, (Phase, Parallel, Serial, Repeat, While)):
            if _contains_contraction(item.body):
                return True
        elif isinstance(item, If):
            if (
                _value_has_contraction(item.cond)
                or _contains_contraction(item.then_body)
                or _contains_contraction(item.else_body)
            ):
                return True
        elif isinstance(item, Call):
            if any(_value_has_contraction(argument) for argument in item.args):
                return True
        elif hasattr(item, "value") and _value_has_contraction(item.value):
            return True
    return False


def _value_has_contraction(value: Any) -> bool:
    if isinstance(value, Reduce):
        return is_contraction_reduce(value) or _value_has_contraction(
            value.value
        )
    if isinstance(value, (tuple, list)):
        return any(_value_has_contraction(item) for item in value)
    for name in (
        "left",
        "right",
        "operand",
        "condition",
        "if_true",
        "if_false",
        "index",
        "components",
        "axis",
        "extent",
        "value",
    ):
        if hasattr(value, name):
            if _value_has_contraction(getattr(value, name)):
                return True
    return False


def _layout_key(phase: Phase) -> tuple[Any, Any] | None:
    layout = phase.attrs.get("layout")
    order = phase.attrs.get("order")
    if layout is None and order is None:
        return None
    return (layout, order)


def _parallel_extent_signature(phase: Phase) -> tuple[tuple[Any, ...], ...]:
    """Return the extents of every parallel region in ``phase``.

    A kernel is launched over one grid, so every phase in a segment must
    iterate over the same domain shape.  Loop-variable *names* are irrelevant
    (sibling phases are lowered independently and mapped positionally); the
    rank and per-axis extents are what must agree.
    """

    signatures: list[tuple[Any, ...]] = []

    def visit(items: Iterable[Any]) -> None:
        for item in items:
            if isinstance(item, Parallel):
                signatures.append(
                    tuple(loop_var.extent for loop_var in item.domain)
                )
            elif isinstance(item, (Phase, Serial, Repeat, While)):
                visit(item.body)
            elif isinstance(item, If):
                visit(item.then_body)
                visit(item.else_body)

    visit(phase.body)
    return tuple(signatures)


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------


class FissionPass:
    def __init__(
        self,
        program: Program,
        shape_env: Any = None,
        *,
        max_kernel_buffers: int | None = None,
        max_unroll: int = MAX_UNROLL,
        max_recompute_consumers: int = 2,
    ) -> None:
        self.program = program
        self.shape_env = shape_env
        self.max_kernel_buffers = max_kernel_buffers
        self.max_unroll = max_unroll
        self.max_recompute_consumers = max_recompute_consumers
        self._loop_ids = 0
        self._decisions: list[FissionDecision] = []

    # -- public entry ---------------------------------------------------
    def plan(self) -> FissionPlan:
        self.program.verify()
        self._decisions = []
        self._loop_ids = 0
        segments = self._segment(self.program.body, None, False)
        segments = self._apply_layout_split(segments)
        segments = self._apply_domain_split(segments)
        segments = self._apply_reduction_split(segments)
        segments = self._apply_resource_split(segments)
        self._refresh_positions(segments)
        return self._build(segments)

    def run(self) -> list[Kernel]:
        return list(self.plan().kernels)

    # -- segmentation ---------------------------------------------------
    def _next_loop_id(self) -> int:
        identifier = self._loop_ids
        self._loop_ids += 1
        return identifier

    def _segment(
        self,
        items: Iterable[Any],
        loop: _LoopContext | None,
        barrier_before: bool,
    ) -> list[_Segment]:
        segments: list[_Segment] = []
        current: list[Any] = []
        pending = barrier_before

        def flush() -> None:
            nonlocal current, pending
            if not current:
                return
            segments.append(
                _Segment(items=list(current), barrier_before=pending, loop=loop)
            )
            current = []
            pending = False

        for item in items:
            if isinstance(item, Barrier):
                flush()
                pending = True
                continue

            if isinstance(item, (Repeat, While)) and _contains_barrier(item.body):
                if _contains_nested_barrier_loop(item.body):
                    raise FissionError(
                        "nested Repeat/While containing a barrier is not "
                        "supported by M9 fission; flatten the loop before fission"
                    )
                loop_barrier = pending
                flush()
                pending = False
                identifier = self._next_loop_id()
                if isinstance(item, Repeat):
                    count = _concrete_count(item.count)
                    if count is not None and 0 <= count <= self.max_unroll:
                        for iteration in range(count):
                            context = _LoopContext(
                                identifier,
                                "repeat",
                                count=count,
                                iteration=iteration,
                            )
                            segments.extend(
                                self._segment(
                                    item.body,
                                    context,
                                    loop_barrier or iteration > 0,
                                )
                            )
                        self._decisions.append(
                            FissionDecision(
                                "repeat",
                                f"loop{identifier}",
                                "unroll",
                                f"concrete count {count} becomes an ordered "
                                "launch sequence",
                            )
                        )
                    else:
                        context = _LoopContext(
                            identifier, "repeat", count=item.count
                        )
                        segments.extend(
                            self._segment(item.body, context, loop_barrier)
                        )
                        self._decisions.append(
                            FissionDecision(
                                "repeat",
                                f"loop{identifier}",
                                "host-loop",
                                "count is symbolic; its kernels stay grouped",
                            )
                        )
                else:
                    context = _LoopContext(
                        identifier, "while", condition=item.cond
                    )
                    segments.extend(
                        self._segment(item.body, context, loop_barrier)
                    )
                    self._decisions.append(
                        FissionDecision(
                            "while",
                            f"loop{identifier}",
                            "host-loop",
                            "condition is a host-level predicate",
                        )
                    )
                pending = True
                continue

            current.append(item)
        flush()
        return segments

    # -- split policies -------------------------------------------------
    def _apply_layout_split(self, segments: list[_Segment]) -> list[_Segment]:
        result: list[_Segment] = []
        for segment in segments:
            if not all(isinstance(item, Phase) for item in segment.items):
                result.append(segment)
                continue
            chunks: list[list[Any]] = [[segment.items[0]]] if segment.items else []
            for previous, item in zip(segment.items, segment.items[1:]):
                left = _layout_key(previous)
                right = _layout_key(item)
                if left is not None and right is not None and left != right:
                    chunks.append([item])
                    self._decisions.append(
                        FissionDecision(
                            "layout",
                            f"{previous.name}/{item.name}",
                            "split",
                            "phases declare incompatible layout metadata",
                        )
                    )
                else:
                    chunks[-1].append(item)
            result.extend(self._chunks_to_segments(segment, chunks))
        return result

    def _apply_domain_split(self, segments: list[_Segment]) -> list[_Segment]:
        """Split phases that cannot share one launch grid.

        Independent sibling phases are allowed in the same segment, but they
        must have identical parallel-domain shapes.  Their loop variables have
        different names (each phase comes from a different graph node), so the
        Triton lowerer maps them onto the scheduled domain positionally; that
        is only sound when rank and extents agree.  Keeping incompatible
        domains in one kernel would either read out of bounds or silently
        compute the wrong iteration space.
        """

        result: list[_Segment] = []
        for segment in segments:
            if not all(isinstance(item, Phase) for item in segment.items):
                result.append(segment)
                continue
            chunks: list[list[Any]] = []
            signature: tuple[tuple[Any, ...], ...] | None = None
            for item in segment.items:
                item_signature = _parallel_extent_signature(item)
                if chunks and item_signature != signature:
                    chunks.append([item])
                    self._decisions.append(
                        FissionDecision(
                            "domain",
                            f"{chunks[-2][-1].name}/{item.name}",
                            "split",
                            f"parallel-domain shape {signature!r} != "
                            f"{item_signature!r}",
                        )
                    )
                else:
                    if not chunks:
                        chunks.append([])
                    chunks[-1].append(item)
                signature = item_signature
            result.extend(self._chunks_to_segments(segment, chunks))
        return result

    def _apply_reduction_split(self, segments: list[_Segment]) -> list[_Segment]:
        """Keep at most one reduction phase per launch.

        A contraction kernel is dot-schedulable only when the contraction is
        its *only* reduction.  Independent sibling phases can otherwise share
        a launch (for example the three QKV projections, which have identical
        domains); grouping them would make the scheduler fall back to the
        generic block-reduction path for every one of them.  Pointwise phases
        stay with their neighbour so epilogues still share the launch.

        Only segments that mix a contraction with another reduction are
        split, so independent generic reductions keep sharing a launch.
        """

        result: list[_Segment] = []
        for segment in segments:
            if not all(isinstance(item, Phase) for item in segment.items):
                result.append(segment)
                continue
            chunks: list[list[Any]] = []
            has_reduction = False
            has_contraction = False
            for item in segment.items:
                item_reduction = _contains_reduce(item.body)
                item_contraction = _contains_contraction(item.body)
                if (
                    chunks
                    and has_reduction
                    and item_reduction
                    and (has_contraction or item_contraction)
                ):
                    chunks.append([item])
                    self._decisions.append(
                        FissionDecision(
                            "reduction",
                            f"{chunks[-2][-1].name}/{item.name}",
                            "split",
                            "a dot-schedulable contraction must be the "
                            "kernel's only reduction; independent reductions "
                            "become separate launches",
                        )
                    )
                    has_reduction = True
                    has_contraction = item_contraction
                else:
                    if not chunks:
                        chunks.append([])
                    chunks[-1].append(item)
                    has_reduction = has_reduction or item_reduction
                    has_contraction = has_contraction or item_contraction
            result.extend(self._chunks_to_segments(segment, chunks))
        return result

    def _apply_resource_split(self, segments: list[_Segment]) -> list[_Segment]:
        if self.max_kernel_buffers is None:
            return segments
        result: list[_Segment] = []
        for segment in segments:
            if not all(isinstance(item, Phase) for item in segment.items):
                result.append(segment)
                continue
            chunks: list[list[Any]] = []
            names: set[str] = set()
            for item in segment.items:
                item_names = set(_buffer_names([item]))
                if chunks and len(names | item_names) > self.max_kernel_buffers:
                    chunks.append([])
                    names = set()
                if not chunks:
                    chunks.append([])
                chunks[-1].append(item)
                names |= item_names
                if len(names) > self.max_kernel_buffers:
                    self._decisions.append(
                        FissionDecision(
                            "resource",
                            item.name,
                            "unsplittable",
                            f"single phase uses {len(names)} buffers, over the "
                            f"budget {self.max_kernel_buffers}",
                        )
                    )
            if len(chunks) > 1:
                self._decisions.append(
                    FissionDecision(
                        "resource",
                        "+".join(item.name for item in segment.items),
                        "split",
                        f"kernel buffer budget {self.max_kernel_buffers}",
                    )
                )
            result.extend(self._chunks_to_segments(segment, chunks))
        return result

    def _chunks_to_segments(
        self, segment: _Segment, chunks: list[list[Any]]
    ) -> list[_Segment]:
        if not chunks:
            return []
        return [
            _Segment(
                items=list(chunk),
                barrier_before=segment.barrier_before if index == 0 else False,
                loop=segment.loop,
            )
            for index, chunk in enumerate(chunks)
        ]

    def _refresh_positions(self, segments: list[_Segment]) -> None:
        index = 0
        while index < len(segments):
            loop = segments[index].loop
            if loop is None:
                index += 1
                continue
            end = index
            while (
                end < len(segments)
                and segments[end].loop is not None
                and segments[end].loop.identifier == loop.identifier
                and segments[end].loop.iteration == loop.iteration
            ):
                end += 1
            length = end - index
            for position in range(index, end):
                segments[position].position = position - index
                segments[position].length = length
            index = end

    # -- kernel construction --------------------------------------------
    def _build(self, segments: list[_Segment]) -> FissionPlan:
        buffers = {buffer.name: buffer for buffer in self.program.all_buffers()}
        output_names = {buffer.name for buffer in self.program.outputs}
        usages = [buffer_usage(segment.items) for segment in segments]

        first_write: dict[str, int] = {}
        last_write: dict[str, int] = {}
        last_read: dict[str, int] = {}
        readers: dict[str, list[int]] = {}
        writers: dict[str, list[int]] = {}
        for index, (reads, writes) in enumerate(usages):
            for name in reads:
                last_read[name] = index
                readers.setdefault(name, []).append(index)
            for name in writes:
                first_write.setdefault(name, index)
                last_write[name] = index
                writers.setdefault(name, []).append(index)

        self._validate_cross_kernel(
            usages,
            buffers,
            first_write,
            output_names,
        )

        lifetimes: dict[str, tuple[int, int]] = {}
        for name, first in first_write.items():
            # A workspace must stay alive until its *last* touch, not just its
            # last read: buffers written by several kernels would otherwise be
            # handed to another buffer while a later kernel still writes them.
            last = max(
                last_read.get(name, first),
                last_write.get(name, first),
            )
            lifetimes[name] = (first, last)

        materializations = self._materialization_decisions(
            segments,
            buffers,
            output_names,
            first_write,
            last_write,
            lifetimes,
            writers,
            readers,
        )
        slots = self._workspace_slots(buffers, lifetimes, output_names)

        kernels: list[Kernel] = []
        for index, segment in enumerate(segments):
            reads, writes = usages[index]
            kernel_workspaces = [
                replace(buffers[name], lifetime=lifetimes[name])
                for name in sorted(writes)
                if name in buffers
                and buffers[name].role == "workspace"
                and name in lifetimes
            ]
            kernel_inputs = [
                buffer
                for buffer in self.program.all_buffers()
                if buffer.name in reads
            ]
            kernel_outputs = [
                buffer
                for buffer in self.program.outputs
                if buffer.name in writes
            ]
            future_reads = {
                name
                for name in writes
                if any(reader > index for reader in readers.get(name, ()))
            }
            # A kernel binds every buffer it reads.  Read-modify-write of a
            # workspace is legal inside one launch and still needs the value
            # at entry, so this is reads, not reads-minus-writes.
            live_in = tuple(sorted(reads))
            live_out = tuple(sorted(future_reads | (writes & output_names)))
            attrs: dict[str, Any] = {
                "structural_key": self._structural_key(segment.items),
                "live_in": live_in,
                "live_out": live_out,
                "barrier_before": segment.barrier_before,
                "source_phases": _phase_names(segment.items),
                "reads": tuple(sorted(reads)),
                "writes": tuple(sorted(writes)),
            }
            if segment.loop is not None:
                attrs["repeat_id"] = segment.loop.identifier
                attrs["repeat_kind"] = segment.loop.kind
                attrs["repeat_position"] = segment.position
                attrs["repeat_length"] = segment.length
                attrs["repeat_unrolled"] = (
                    segment.loop.kind == "repeat"
                    and segment.loop.iteration is not None
                )
                if segment.loop.kind == "repeat":
                    attrs["repeat_count"] = segment.loop.count
                else:
                    attrs["repeat_condition"] = segment.loop.condition
                if segment.loop.iteration is not None:
                    attrs["repeat_iteration"] = segment.loop.iteration
            kernels.append(
                Kernel(
                    name=f"kernel{index}",
                    body=list(segment.items),
                    inputs=kernel_inputs,
                    outputs=kernel_outputs,
                    workspaces=kernel_workspaces,
                    shape_params=list(self.program.shape_params),
                    attrs=attrs,
                    provenance=_phase_names(segment.items),
                )
            )

        return FissionPlan(
            program=self.program,
            kernels=tuple(kernels),
            workspaces=tuple(slots),
            materializations=tuple(materializations),
            decisions=tuple(self._decisions),
        )

    # -- analysis -------------------------------------------------------
    def _validate_cross_kernel(
        self,
        usages: list[tuple[frozenset[str], frozenset[str]]],
        buffers: Mapping[str, Buffer],
        first_write: Mapping[str, int],
        output_names: set[str],
    ) -> None:
        for index, (reads, _) in enumerate(usages):
            for name in reads:
                buffer = buffers.get(name)
                if buffer is None:
                    raise FissionError(
                        f"kernel {index} reads undeclared buffer {name!r}"
                    )
                if buffer.role in {"input", "constant"}:
                    continue
                first = first_write.get(name)
                if first is None:
                    raise FissionError(
                        f"cross-kernel value {name!r} is read by kernel "
                        f"{index} but never materialized"
                    )
                if first < index:
                    continue
                if first == index and buffer.role in {"workspace", "output"}:
                    # In-place read-modify-write inside one launch.  The value
                    # is either supplied as a workspace or produced by this
                    # kernel's own write; no cross-kernel copy is implied.
                    continue
                raise FissionError(
                    f"kernel {index} reads {name!r} before it is materialized "
                    f"(first write is kernel {first})"
                )

        for name, index in first_write.items():
            buffer = buffers.get(name)
            if buffer is None:
                raise FissionError(f"kernel {index} writes undeclared buffer {name!r}")
            if buffer.role in {"input", "constant"}:
                raise FissionError(
                    f"kernel {index} writes {buffer.role} buffer {name!r}"
                )

    def _materialization_decisions(
        self,
        segments: list[_Segment],
        buffers: Mapping[str, Buffer],
        output_names: set[str],
        first_write: Mapping[str, int],
        last_write: Mapping[str, int],
        lifetimes: Mapping[str, tuple[int, int]],
        writers: Mapping[str, list[int]],
        readers: Mapping[str, list[int]],
    ) -> list[MaterializationDecision]:
        decisions: list[MaterializationDecision] = []
        for name in sorted(first_write):
            buffer = buffers[name]
            if buffer.role != "workspace":
                continue
            first, last = lifetimes[name]
            if last <= first:
                # Written but not read by a later kernel: there is no
                # cross-kernel value to materialize.
                continue
            producers = writers.get(name, ())
            consumer_phases: list[str] = []
            for index in readers.get(name, ()):
                if index <= first:
                    continue
                for item in segments[index].items:
                    if isinstance(item, Phase):
                        item_reads, _ = buffer_usage(item.body)
                        if name in item_reads:
                            consumer_phases.append(item.name)
                    else:
                        item_reads, _ = buffer_usage([item])
                        if name in item_reads:
                            consumer_phases.append(
                                f"{type(item).__name__}@{index}"
                            )
            reason = "barrier remains after fusion"
            if len(producers) > 1:
                reason = "workspace has multiple writers"
            elif len(consumer_phases) > 1:
                reason = (
                    f"multiple consumers ({len(consumer_phases)}); one "
                    "materialized copy keeps the launch boundary explicit"
                )
            elif any(
                item.name.endswith(":partial")
                for index in producers
                for item in segments[index].items
                if isinstance(item, Phase)
            ):
                reason = "canonical partial/final reduction pair requires a barrier"
            elif any(_contains_reduce(segments[index].items) for index in producers):
                reason = "grid-scoped reduction must finish before its consumer"
            elif name in output_names:
                reason = "observable program output must remain distinct"
            recompute = (
                len(producers) == 1
                and len(consumer_phases) <= self.max_recompute_consumers
                and all(
                    isinstance(item, Phase) for item in segments[producers[0]].items
                )
                and not any(
                    _contains_reduce(segments[index].items) for index in producers
                )
            )
            decisions.append(
                MaterializationDecision(
                    name,
                    "materialize",
                    reason,
                    lifetimes[name],
                    recompute_eligible=recompute and not name.endswith(":partial"),
                )
            )
        return decisions

    def _workspace_slots(
        self,
        buffers: Mapping[str, Buffer],
        lifetimes: Mapping[str, tuple[int, int]],
        output_names: set[str],
    ) -> list[WorkspaceSlot]:
        candidates = sorted(
            (
                (first, last, name)
                for name, (first, last) in lifetimes.items()
                if buffers[name].role == "workspace"
                and name not in output_names
            ),
            key=lambda item: (item[0], item[1], item[2]),
        )
        builders: list[_SlotBuilder] = []
        for first, last, name in candidates:
            buffer = buffers[name]
            slot = None
            for builder in builders:
                if (
                    builder.last_kernel < first
                    and builder.shape == buffer.shape
                    and builder.dtype == buffer.dtype
                    and builder.alignment == buffer.alignment
                ):
                    slot = builder
                    break
            if slot is None:
                slot = _SlotBuilder(
                    shape=buffer.shape,
                    dtype=buffer.dtype,
                    alignment=buffer.alignment,
                    first_kernel=first,
                    last_kernel=last,
                )
                builders.append(slot)
            slot.buffers.append(name)
            slot.last_kernel = max(slot.last_kernel, last)

        self._validate_slots(builders, buffers, lifetimes, output_names)
        return [
            WorkspaceSlot(
                index=index,
                buffers=tuple(builder.buffers),
                shape=builder.shape,
                dtype=builder.dtype,
                alignment=builder.alignment,
                first_kernel=builder.first_kernel,
                last_kernel=builder.last_kernel,
            )
            for index, builder in enumerate(builders)
        ]

    def _validate_slots(
        self,
        builders: list[_SlotBuilder],
        buffers: Mapping[str, Buffer],
        lifetimes: Mapping[str, tuple[int, int]],
        output_names: set[str],
    ) -> None:
        seen: set[str] = set()
        for builder in builders:
            endpoint = -1
            for name in sorted(
                builder.buffers,
                key=lambda item: (lifetimes[item][0], item),
            ):
                buffer = buffers[name]
                if buffer.role != "workspace" or name in output_names:
                    raise FissionError(
                        f"workspace slot aliases non-workspace buffer {name!r}"
                    )
                if name in seen:
                    raise FissionError(
                        f"workspace {name!r} appears in more than one slot"
                    )
                seen.add(name)
                if (
                    buffer.shape != builder.shape
                    or buffer.dtype != builder.dtype
                    or buffer.alignment != builder.alignment
                ):
                    raise FissionError(
                        f"workspace {name!r} has incompatible shape/dtype/"
                        "alignment for its reuse slot"
                    )
                first, last = lifetimes[name]
                if first <= endpoint:
                    raise FissionError(
                        f"workspace reuse for {name!r} violates non-overlapping "
                        "lifetimes"
                    )
                endpoint = last

    # -- structural key -------------------------------------------------
    def _structural_key(self, items: Iterable[Any]) -> str:
        items = list(items)
        names = _buffer_names(items)
        mini = Program(
            shape_params=list(self.program.shape_params),
            buffers={
                key: [buffer for buffer in buffers if buffer.name in names]
                for key, buffers in self.program.buffers.items()
            },
            body=list(items),
            attrs={},
            constraints=[],
        )
        text = program_to_text(mini)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def fission(program: Program, shape_env: Any = None, **policy: Any) -> list[Kernel]:
    """Return the ordered kernels for ``program``."""

    return FissionPass(program, shape_env, **policy).run()


def plan_fission(
    program: Program, shape_env: Any = None, **policy: Any
) -> FissionPlan:
    """Return the kernels together with the workspace/materialization plan."""

    return FissionPass(program, shape_env, **policy).plan()


__all__ = [
    "FissionDecision",
    "FissionError",
    "FissionPass",
    "FissionPlan",
    "MAX_UNROLL",
    "MaterializationDecision",
    "WorkspaceSlot",
    "fission",
    "plan_fission",
]
