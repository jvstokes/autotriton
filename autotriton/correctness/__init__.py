"""Correctness verification: tolerances and multi-layer harness."""

from autotriton.correctness.harness import check_correctness
from autotriton.correctness.tolerances import (
    DTYPE_TOLERANCES,
    OP_TOLERANCE_OVERRIDES,
    get_tolerance,
)

__all__ = [
    "check_correctness",
    "get_tolerance",
    "DTYPE_TOLERANCES",
    "OP_TOLERANCE_OVERRIDES",
]
