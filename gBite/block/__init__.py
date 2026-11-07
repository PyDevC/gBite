"""Target-agnostic Block IR.

Block IR is the schedule layer between Loop IR and Triton codegen.  It records
grid/tile/thread/shared-memory/mask/reduction decisions as printable,
serializable data and never imports Triton.
"""

from .analysis import (
    BlockAnalysisError,
    DimBridge,
    collect_parallel_domains,
    collect_reductions,
    dim_data,
    dim_text,
    dtype_size,
    kernel_domain,
    kernel_element_bytes,
    kernel_output_dtype,
    kernel_phase_names,
    kernel_rank,
)
from .config import (
    ConfigPolicy,
    DEFAULT_CONFIG_POLICY,
    ScheduleConfig,
    enumerate_configs,
)
from .ir import (
    BlockIR,
    BlockVerifyError,
    DomainAxis,
    MaskPlan,
    MaskPredicate,
    ReductionPlan,
    ReductionSpec,
    SharedAllocation,
    StagingOp,
    verify_block,
)
from .schedule import BlockScheduleError, schedule, schedule_all
from .target import CUDA_TARGET, Target, cuda_target

__all__ = [
    "BlockAnalysisError",
    "BlockIR",
    "BlockScheduleError",
    "BlockVerifyError",
    "CUDA_TARGET",
    "ConfigPolicy",
    "DEFAULT_CONFIG_POLICY",
    "DimBridge",
    "DomainAxis",
    "MaskPlan",
    "MaskPredicate",
    "ReductionPlan",
    "ReductionSpec",
    "ScheduleConfig",
    "SharedAllocation",
    "StagingOp",
    "Target",
    "collect_parallel_domains",
    "collect_reductions",
    "cuda_target",
    "dim_data",
    "dim_text",
    "dtype_size",
    "enumerate_configs",
    "kernel_domain",
    "kernel_element_bytes",
    "kernel_output_dtype",
    "kernel_phase_names",
    "kernel_rank",
    "schedule",
    "schedule_all",
    "verify_block",
]
