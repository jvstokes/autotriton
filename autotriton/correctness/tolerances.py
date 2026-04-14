"""Numerical tolerance configuration for correctness verification."""

from __future__ import annotations


# Base tolerances keyed by dtype string.
DTYPE_TOLERANCES: dict[str, tuple[float, float]] = {
    "float32": (1e-5, 1e-5),
    "float16": (1e-3, 1e-3),
    "bfloat16": (1e-2, 1e-2),
    "float64": (1e-10, 1e-10),
}

# Multipliers applied on top of the base tolerance when the op name matches.
# Values < 1 tighten; values > 1 loosen.
OP_TOLERANCE_OVERRIDES: dict[str, float] = {
    "softmax": 0.5,
    "layernorm": 1.0,
    "matmul": 2.0,
}


def get_tolerance(dtype: str, op_name: str | None = None) -> tuple[float, float]:
    """Return ``(rtol, atol)`` for the given dtype and optional op name.

    If *op_name* contains a key from :data:`OP_TOLERANCE_OVERRIDES` (substring
    match, case-insensitive), the base tolerance is scaled by the corresponding
    multiplier.
    """
    rtol, atol = DTYPE_TOLERANCES.get(dtype, (1e-5, 1e-5))

    if op_name is not None:
        op_lower = op_name.lower()
        for pattern, multiplier in OP_TOLERANCE_OVERRIDES.items():
            if pattern in op_lower:
                rtol *= multiplier
                atol *= multiplier
                break

    return rtol, atol
