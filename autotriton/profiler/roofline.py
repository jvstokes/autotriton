"""Roofline analysis utilities for classifying ops and selecting optimization candidates."""

from __future__ import annotations

from autotriton.types import CandidateOp, ProfileReport, ProfileResult

# Bytes per element for common dtype strings.
_DTYPE_BYTES: dict[str, int] = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "int8": 1,
    "int16": 2,
    "int32": 4,
    "int64": 8,
    "bool": 1,
    "uint8": 1,
}


def compute_arithmetic_intensity(flops: float, bytes_accessed: float) -> float:
    """Compute arithmetic intensity (flops / byte).

    Returns 0.0 if *bytes_accessed* is zero or negative.
    """
    if bytes_accessed <= 0:
        return 0.0
    return flops / bytes_accessed


def classify_bound(ai: float, ridge_point: float) -> str:
    """Classify an op as memory-bound or compute-bound relative to the ridge point.

    Parameters
    ----------
    ai:
        Arithmetic intensity (flops/byte).
    ridge_point:
        Device ridge point (flops/byte) where the roofline transitions
        from memory-bound to compute-bound.

    Returns
    -------
    ``"memory-bound"`` or ``"compute-bound"``.
    """
    if ridge_point <= 0:
        # Cannot classify without a valid ridge point; default to memory-bound
        # since most custom ops are.
        return "memory-bound"
    return "memory-bound" if ai < ridge_point else "compute-bound"


def estimate_bytes_accessed(shapes: list[list[int]], dtype: str) -> float:
    """Estimate total bytes accessed from a list of tensor shapes and a dtype string.

    Parameters
    ----------
    shapes:
        List of shape lists, e.g. ``[[2, 128, 256], [2, 128, 256]]``.
    dtype:
        Dtype string such as ``"bfloat16"`` or ``"float32"``.

    Returns
    -------
    Total estimated bytes as a float.
    """
    bytes_per_elem = _DTYPE_BYTES.get(dtype, 4)
    total = 0.0
    for shape in shapes:
        numel = 1
        for dim in shape:
            numel *= dim
        total += numel * bytes_per_elem
    return total


def _improvement_potential(op: ProfileResult) -> float:
    """Heuristic score for how much improvement a Triton kernel could yield.

    Memory-bound ops with low arithmetic intensity have the most headroom
    because kernel fusion and memory access optimization can help significantly.
    """
    if op.memory_bound:
        # Lower AI means more memory-bound, so more potential.
        ai_factor = max(1.0 - (op.arithmetic_intensity / 300.0), 0.1)
        return ai_factor * 2.0
    # Compute-bound ops: modest potential (mainly autotuning).
    return 0.5


def select_candidates(
    profile: ProfileReport,
    top_k: int = 3,
) -> list[CandidateOp]:
    """Rank profiled ops and return the top-k candidates for optimization.

    Ranking is by ``cuda_time * improvement_potential``.  Non-candidate ops
    are filtered out first.

    Parameters
    ----------
    profile:
        The full profiling report from Stage 2.
    top_k:
        Maximum number of candidates to return.
    """
    candidates = [op for op in profile.ops if op.candidate]
    if not candidates:
        # Fall back: pick the ops with the largest CUDA time even if not
        # explicitly flagged, so the pipeline can still proceed.
        candidates = sorted(profile.ops, key=lambda o: o.self_cuda_ms, reverse=True)

    scored: list[tuple[float, ProfileResult]] = []
    for op in candidates:
        score = op.self_cuda_ms * _improvement_potential(op)
        scored.append((score, op))

    scored.sort(key=lambda t: t[0], reverse=True)

    result: list[CandidateOp] = []
    for rank, (score, op) in enumerate(scored[:top_k], start=1):
        result.append(CandidateOp(profile=op, rank=rank, priority_score=round(score, 4)))
    return result
