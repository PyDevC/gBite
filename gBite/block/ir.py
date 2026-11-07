"""Target-agnostic Block IR.

Block IR answers "how does this kernel map onto the GPU" without Triton
syntax: grid extents, tile shapes, threads/warps, shared memory, staging,
masks, vector width, reduction strategy, and layout.

It is intentionally printable and serializable so schedules can be cached and
golden-tested.  The verifier is the single place that checks invariants such
as thread limits, shared-memory budgets, mask consistency, and reduction scope
compatibility.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .analysis import dim_data, dim_text
from .config import ScheduleConfig
from .target import Target


class BlockVerifyError(ValueError):
    """A Block IR record violates a scheduling invariant."""


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainAxis:
    """One axis of the launch iteration domain."""

    name: str
    extent: Any

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "extent": dim_data(self.extent)}


@dataclass(frozen=True)
class SharedAllocation:
    """One abstract shared-memory allocation."""

    name: str
    shape: tuple[Any, ...]
    dtype: Any
    purpose: str = "staging"
    bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.purpose not in {"staging", "reduction"}:
            raise ValueError(f"Unknown shared-memory purpose {self.purpose!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": [dim_data(dim) for dim in self.shape],
            "dtype": str(self.dtype),
            "purpose": self.purpose,
            "bytes": self.bytes,
        }


@dataclass(frozen=True)
class StagingOp:
    """An abstract staging/pipelining operation."""

    kind: str
    source: str
    destination: str
    stages: int = 1

    def __post_init__(self) -> None:
        if self.kind not in {"cp_async", "tma", "pipeline"}:
            raise ValueError(f"Unknown staging kind {self.kind!r}")
        if self.stages < 1:
            raise ValueError("StagingOp.stages must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "source": self.source,
            "destination": self.destination,
            "stages": self.stages,
        }


@dataclass(frozen=True)
class MaskPredicate:
    """One boundary predicate: ``pid * tile + arange(tile) < bound``."""

    program_axis: int
    tile: int
    bound: Any
    axis: int = 0

    def text(self) -> str:
        return (
            f"pid{self.program_axis} * {self.tile} + "
            f"arange({self.tile}) < {dim_text(self.bound)}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_axis": self.program_axis,
            "tile": self.tile,
            "bound": dim_data(self.bound),
            "axis": self.axis,
        }


@dataclass(frozen=True)
class MaskPlan:
    """Whether a boundary mask is required, and why."""

    needed: bool = False
    predicates: tuple[MaskPredicate, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "predicates", tuple(self.predicates))

    def text(self) -> str:
        if not self.needed:
            return f"none ({self.reason})"
        body = "; ".join(predicate.text() for predicate in self.predicates)
        return f"{body} ({self.reason})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "needed": self.needed,
            "predicates": [predicate.to_dict() for predicate in self.predicates],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ReductionSpec:
    """One semantic reduction inside the kernel."""

    op: str
    axes: tuple[str, ...]
    extent: Any
    scope: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "axes", tuple(self.axes))
        if self.scope not in {"block", "phase", "grid"}:
            raise ValueError(f"Unknown reduction scope {self.scope!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "axes": list(self.axes),
            "extent": dim_data(self.extent),
            "scope": self.scope,
        }


@dataclass(frozen=True)
class ReductionPlan:
    """How the kernel's reductions are realized.

    ``kind`` is ``none``, ``intra_block`` (a block-scoped reduction completed
    in one launch), or ``two_pass`` (the canonical partial/final pair).
    ``phase`` is ``single``, ``partial``, or ``final``.
    """

    kind: str = "none"
    phase: str = "single"
    specs: tuple[ReductionSpec, ...] = ()
    output_extent: Any = None
    reduce_extent: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "specs", tuple(self.specs))

    @property
    def present(self) -> bool:
        return self.kind != "none"

    def text(self) -> str:
        if self.kind == "none":
            return "none"
        if self.kind == "intra_block":
            spec = self.specs[0]
            return (
                f"intra_block op={spec.op} axes={spec.axes} "
                f"extent={dim_text(spec.extent)} scope={spec.scope}"
            )
        if self.specs:
            spec = self.specs[0]
            return (
                f"two_pass/{self.phase} op={spec.op} axes={spec.axes} "
                f"extent={dim_text(spec.extent)} scope={spec.scope}"
            )
        return f"two_pass/{self.phase}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "phase": self.phase,
            "specs": [spec.to_dict() for spec in self.specs],
            "output_extent": (
                None if self.output_extent is None else dim_data(self.output_extent)
            ),
            "reduce_extent": (
                None if self.reduce_extent is None else dim_data(self.reduce_extent)
            ),
        }


@dataclass(frozen=True)
class BlockIR:
    """One kernel's target-agnostic schedule."""

    kernel: str
    target: Target
    domain: tuple[DomainAxis, ...]
    extent: Any
    grid: tuple[Any, ...]
    tile: tuple[int, ...]
    threads: int
    warps: int
    warp_size: int
    layout: tuple[int, ...]
    vector_width: int
    mask: MaskPlan
    reduction: ReductionPlan
    shared_memory: tuple[SharedAllocation, ...] = ()
    staging: tuple[StagingOp, ...] = ()
    config: ScheduleConfig = field(default_factory=ScheduleConfig)
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain", tuple(self.domain))
        object.__setattr__(self, "grid", tuple(self.grid))
        object.__setattr__(self, "tile", tuple(int(value) for value in self.tile))
        object.__setattr__(self, "layout", tuple(int(value) for value in self.layout))
        object.__setattr__(self, "shared_memory", tuple(self.shared_memory))
        object.__setattr__(self, "staging", tuple(self.staging))
        object.__setattr__(self, "attrs", dict(self.attrs))

    # -- queries -------------------------------------------------------
    @property
    def tile_elems(self) -> int:
        result = 1
        for value in self.tile:
            result *= value
        return result

    @property
    def shared_bytes(self) -> int:
        return sum(allocation.bytes or 0 for allocation in self.shared_memory)

    @property
    def elements_per_thread(self) -> int:
        if self.threads <= 0:
            return 0
        return (self.tile_elems + self.threads - 1) // self.threads

    # -- printing / serialization --------------------------------------
    def print(self) -> str:
        domain = ", ".join(
            f"{axis.name}: {dim_text(axis.extent)}" for axis in self.domain
        )
        grid = ", ".join(dim_text(extent) for extent in self.grid)
        lines = [
            f"BlockIR kernel={self.kernel!r} target={self.target.name}",
            f"  domain: ({domain})",
            f"  extent: {dim_text(self.extent)}",
            f"  grid: ({grid})",
            f"  tile: {self.tile}",
            (
                f"  threads: {self.threads} "
                f"({self.warps} warps x {self.warp_size})"
            ),
            f"  layout: {self.layout}",
            f"  vector_width: {self.vector_width}",
            f"  mask: {self.mask.text()}",
        ]
        if self.shared_memory:
            allocations = ", ".join(
                f"{item.name}:{item.purpose}{item.shape}"
                for item in self.shared_memory
            )
            lines.append(f"  shared: {allocations}")
        else:
            lines.append("  shared: none")
        if self.staging:
            operations = ", ".join(
                f"{item.kind}({item.source}->{item.destination}, "
                f"stages={item.stages})"
                for item in self.staging
            )
            lines.append(f"  staging: {operations}")
        else:
            lines.append("  staging: none")
        lines.append(f"  reduction: {self.reduction.text()}")
        lines.append(
            "  config: "
            f"tile={self.config.tile} warps={self.config.num_warps} "
            f"stages={self.config.num_stages} "
            f"vector={self.config.vector_width}"
        )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.print()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel,
            "target": self.target.to_dict(),
            "domain": [axis.to_dict() for axis in self.domain],
            "extent": dim_data(self.extent),
            "grid": [dim_data(extent) for extent in self.grid],
            "tile": list(self.tile),
            "threads": self.threads,
            "warps": self.warps,
            "warp_size": self.warp_size,
            "layout": list(self.layout),
            "vector_width": self.vector_width,
            "mask": self.mask.to_dict(),
            "reduction": self.reduction.to_dict(),
            "shared_memory": [
                allocation.to_dict() for allocation in self.shared_memory
            ],
            "staging": [operation.to_dict() for operation in self.staging],
            "config": self.config.to_dict(),
            "attrs": dict(self.attrs),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    # -- verification ---------------------------------------------------
    def verify(self) -> None:
        verify_block(self)


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def verify_block(block: BlockIR) -> None:
    """Validate ``block`` against its target and its own invariants."""

    if not isinstance(block, BlockIR):
        raise BlockVerifyError(f"Expected BlockIR, got {type(block).__name__}")
    if not isinstance(block.target, Target):
        raise BlockVerifyError("BlockIR.target must be a Target record")
    if not block.kernel:
        raise BlockVerifyError("BlockIR.kernel must be non-empty")

    if not block.tile or any(not _positive_int(value) for value in block.tile):
        raise BlockVerifyError(f"Invalid tile shape {block.tile!r}")
    if len(block.tile) not in (1, len(block.domain)):
        raise BlockVerifyError(
            f"Tile rank {len(block.tile)} does not match domain rank "
            f"{len(block.domain)} (or a flattened 1-D tile)"
        )
    if len(block.grid) != len(block.tile):
        raise BlockVerifyError(
            f"Grid rank {len(block.grid)} must match tile rank "
            f"{len(block.tile)}"
        )
    for extent in block.grid:
        if isinstance(extent, int) and extent <= 0:
            raise BlockVerifyError(f"Grid extent must be positive, got {extent!r}")
    if isinstance(block.extent, int) and block.extent <= 0:
        raise BlockVerifyError(
            f"Kernel extent must be positive, got {block.extent!r}"
        )

    if block.warp_size != block.target.warp_size:
        raise BlockVerifyError(
            f"Warp size {block.warp_size} does not match target "
            f"{block.target.warp_size}"
        )
    if not _positive_int(block.warps):
        raise BlockVerifyError(f"warps must be positive, got {block.warps!r}")
    if block.threads != block.warps * block.warp_size:
        raise BlockVerifyError(
            f"threads={block.threads} must equal warps*warp_size="
            f"{block.warps * block.warp_size}"
        )
    if block.threads > block.target.max_threads_per_block:
        raise BlockVerifyError(
            f"threads={block.threads} exceeds target limit "
            f"{block.target.max_threads_per_block}"
        )

    if not _positive_int(block.vector_width):
        raise BlockVerifyError(
            f"vector_width must be positive, got {block.vector_width!r}"
        )
    if block.vector_width & (block.vector_width - 1):
        raise BlockVerifyError(
            f"vector_width must be a power of two, got {block.vector_width}"
        )
    if block.tile_elems % block.vector_width:
        raise BlockVerifyError(
            f"vector_width {block.vector_width} does not divide tile "
            f"{block.tile_elems}"
        )
    if block.vector_width > block.config.vector_width:
        raise BlockVerifyError(
            "Effective vector width exceeds the configured vector width"
        )

    if len(block.layout) != len(block.domain):
        raise BlockVerifyError(
            f"layout rank {len(block.layout)} does not match domain rank "
            f"{len(block.domain)}"
        )
    if sorted(block.layout) != list(range(len(block.domain))):
        raise BlockVerifyError(
            f"layout {block.layout} is not a permutation of the domain axes"
        )

    if block.mask.needed != bool(block.mask.predicates):
        raise BlockVerifyError(
            "mask.needed must be true exactly when predicates are present"
        )
    for predicate in block.mask.predicates:
        if not _positive_int(predicate.tile):
            raise BlockVerifyError(
                f"Mask tile must be positive, got {predicate.tile!r}"
            )
        if predicate.program_axis < 0 or predicate.program_axis >= len(block.grid):
            raise BlockVerifyError(
                f"Mask program axis {predicate.program_axis} is out of range"
            )
        if isinstance(predicate.bound, int) and predicate.bound <= 0:
            raise BlockVerifyError(
                f"Mask bound must be positive, got {predicate.bound!r}"
            )

    if block.reduction.kind not in {"none", "intra_block", "two_pass"}:
        raise BlockVerifyError(
            f"Unknown reduction strategy {block.reduction.kind!r}"
        )
    if block.reduction.phase not in {"single", "partial", "final"}:
        raise BlockVerifyError(
            f"Unknown reduction phase {block.reduction.phase!r}"
        )
    if block.reduction.kind == "none":
        if block.reduction.specs:
            raise BlockVerifyError("A 'none' reduction plan cannot carry specs")
        if block.reduction.phase != "single":
            raise BlockVerifyError("A 'none' reduction plan must use phase='single'")
    elif block.reduction.kind == "intra_block":
        if not block.reduction.specs:
            raise BlockVerifyError(
                "An intra_block reduction plan requires at least one spec"
            )
        if block.reduction.phase != "single":
            raise BlockVerifyError(
                "An intra_block reduction plan must use phase='single'"
            )
        if any(spec.scope != "block" for spec in block.reduction.specs):
            raise BlockVerifyError(
                "intra_block scheduling is only legal for block-scoped reductions"
            )
    else:  # two_pass
        if block.reduction.phase not in {"partial", "final"}:
            raise BlockVerifyError(
                "A two_pass reduction plan must be a partial or final phase"
            )
        if block.reduction.phase == "partial" and not block.reduction.specs:
            raise BlockVerifyError(
                "A two_pass partial phase requires a reduction spec"
            )

    for allocation in block.shared_memory:
        if allocation.purpose not in {"staging", "reduction"}:
            raise BlockVerifyError(
                f"Unknown shared-memory purpose {allocation.purpose!r}"
            )
        if allocation.bytes is not None and allocation.bytes < 0:
            raise BlockVerifyError(
                f"Shared allocation {allocation.name!r} has negative bytes"
            )
    if block.shared_bytes > block.target.max_shared_memory:
        raise BlockVerifyError(
            f"Shared memory {block.shared_bytes} exceeds target limit "
            f"{block.target.max_shared_memory}"
        )

    for operation in block.staging:
        if operation.stages < 1:
            raise BlockVerifyError(
                f"Staging op {operation.kind!r} must have at least one stage"
            )

    if block.config.num_warps != block.warps:
        raise BlockVerifyError(
            "BlockIR.warps must match the selected config's num_warps"
        )
    if block.config.tile_elems < block.tile_elems:
        raise BlockVerifyError(
            "Effective tile is larger than the configured tile"
        )

    if "tl." in block.print():
        raise BlockVerifyError("Block IR must not contain Triton syntax")


__all__ = [
    "BlockIR",
    "BlockVerifyError",
    "DomainAxis",
    "MaskPlan",
    "MaskPredicate",
    "ReductionPlan",
    "ReductionSpec",
    "SharedAllocation",
    "StagingOp",
    "verify_block",
]
