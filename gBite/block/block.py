"""Compatibility shim for the early Block IR scaffold.

New code should import from :mod:`gBite.block` or the focused modules
``target``/``ir``/``schedule``.  This module only re-exports the public names so
older imports keep working.
"""

from __future__ import annotations

from .ir import BlockIR, BlockVerifyError, verify_block
from .schedule import BlockScheduleError, schedule, schedule_all
from .target import CUDA_TARGET, Target, cuda_target

__all__ = [
    "BlockIR",
    "BlockScheduleError",
    "BlockVerifyError",
    "CUDA_TARGET",
    "Target",
    "cuda_target",
    "schedule",
    "schedule_all",
    "verify_block",
]
