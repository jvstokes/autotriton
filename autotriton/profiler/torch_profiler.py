"""Stage 2: PyTorch profiler integration -- profile a module and extract per-op stats."""

from __future__ import annotations

from typing import Any

import torch

from autotriton.profiler.roofline import (
    classify_bound,
    compute_arithmetic_intensity,
    estimate_bytes_accessed,
)
from autotriton.types import ModuleContext, ProfileReport, ProfileResult

# Bytes per element for common dtypes.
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
}

# Minimum CUDA time (ms) for an op to be considered a candidate.
_MIN_CUDA_MS = 0.01
# Minimum percentage of total time for an op to be interesting.
_MIN_PCT = 0.5


def profile_module(
    ctx: ModuleContext,
    warmup: int = 5,
    active: int = 3,
    use_ncu: bool = False,
) -> ProfileReport:
    """Profile the module described by *ctx* and return a :class:`ProfileReport`.

    Parameters
    ----------
    ctx:
        Module context from Stage 1 (loader).
    warmup:
        Number of warm-up iterations before profiling.
    active:
        Number of profiling iterations.
    use_ncu:
        If True, attempt to augment results with NCU metrics.
    """
    instance = ctx.metadata.get("_module_instance")
    if instance is None:
        raise RuntimeError(
            "ModuleContext.metadata is missing '_module_instance'. "
            "Did you use autotriton.loader.load_module()?"
        )

    fn = getattr(instance, ctx.entrypoint)
    device = ctx.device

    # Fall back to CPU profiling if CUDA is not available.
    has_cuda = torch.cuda.is_available()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if has_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    schedule = torch.profiler.schedule(
        wait=0,
        warmup=warmup,
        active=active,
        repeat=1,
    )

    all_events: list[Any] = []

    with torch.profiler.profile(
        activities=activities,
        schedule=schedule,
        record_shapes=True,
        with_stack=True,
        with_flops=True,
    ) as prof:
        for _ in range(warmup + active):
            with torch.no_grad():
                fn(*ctx.example_inputs, **ctx.example_kwargs)
            prof.step()

    # Extract key table sorted by CUDA time (self).
    events = prof.key_averages()

    # Compute total CUDA time (fall back to CPU time if no CUDA).
    total_cuda_us = 0.0
    for e in events:
        cuda_time = getattr(e, "self_cuda_time_total", 0) or 0
        if cuda_time > 0:
            total_cuda_us += cuda_time
    if total_cuda_us == 0:
        # Fall back to CPU time.
        total_cuda_us = sum(
            e.self_cpu_time_total for e in events if e.self_cpu_time_total > 0
        )

    total_ms = total_cuda_us / 1000.0 if total_cuda_us > 0 else 1.0

    ridge_point: float = ctx.metadata.get("ridge_point_flops_per_byte", 0)

    ops: list[ProfileResult] = []
    for ev in events:
        if ev.key.startswith("profiler::") or ev.key.startswith("Optimizer"):
            continue

        cuda_us = getattr(ev, "self_cuda_time_total", 0) or 0
        cpu_us = ev.self_cpu_time_total

        # Use CUDA time if available, otherwise fall back to CPU time.
        time_us = cuda_us if cuda_us > 0 else cpu_us
        cuda_ms = time_us / 1000.0
        pct = (time_us / total_cuda_us * 100.0) if total_cuda_us > 0 else 0.0

        # Gather input shapes.
        input_shapes: list[list[int]] = []
        if hasattr(ev, "input_shapes") and ev.input_shapes:
            for s in ev.input_shapes:
                if isinstance(s, (list, tuple)) and len(s) > 0:
                    input_shapes.append(list(s))

        # Determine dtype string from event or context default.
        dtype_str = ctx.dtype

        # Estimate flops.
        flops = float(ev.flops) if hasattr(ev, "flops") and ev.flops else 0.0

        # Estimate bytes accessed.
        est_bytes = estimate_bytes_accessed(input_shapes, dtype_str) if input_shapes else 0.0
        # Double-count for read + write approximation (outputs roughly same size as largest input).
        if est_bytes > 0 and input_shapes:
            largest = max(
                (s for s in input_shapes),
                key=lambda s: _product(s),
                default=[],
            )
            out_bytes = _product(largest) * _DTYPE_BYTES.get(dtype_str, 4)
            est_bytes += out_bytes

        ai = compute_arithmetic_intensity(flops, est_bytes) if est_bytes > 0 else 0.0
        bound = classify_bound(ai, ridge_point)
        is_memory_bound = bound == "memory-bound"

        # Decide candidacy.
        candidate = False
        reason = ""
        if cuda_ms >= _MIN_CUDA_MS and pct >= _MIN_PCT:
            if is_memory_bound:
                candidate = True
                reason = "memory-bound with significant CUDA time"
            elif flops > 0 and ai < ridge_point * 2:
                candidate = True
                reason = "near ridge point, may benefit from fusion"
            elif cuda_ms > 0.1:
                candidate = True
                reason = "significant CUDA time"

        source_file: str | None = None
        source_line: int | None = None
        if hasattr(ev, "stack") and ev.stack:
            for frame in ev.stack:
                if isinstance(frame, str) and "/" in frame:
                    source_file = frame
                    break

        ops.append(
            ProfileResult(
                name=ev.key,
                file=source_file,
                line=source_line,
                self_cuda_ms=cuda_ms,
                pct_of_total=round(pct, 2),
                input_shapes=input_shapes,
                dtype=dtype_str,
                estimated_flops=flops,
                estimated_bytes=est_bytes,
                arithmetic_intensity=round(ai, 2),
                memory_bound=is_memory_bound,
                candidate=candidate,
                reason=reason,
            )
        )

    # Sort by CUDA time descending.
    ops.sort(key=lambda o: o.self_cuda_ms, reverse=True)

    # Optionally augment with NCU data.
    ncu_meta: dict[str, Any] = {}
    if use_ncu:
        try:
            from autotriton.profiler.ncu_profiler import ncu_available, ncu_profile

            if ncu_available():
                ncu_meta = ncu_profile(ctx)
        except Exception:
            pass

    return ProfileReport(
        gpu=ctx.metadata.get("gpu_name", "unknown"),
        ridge_point_flops_per_byte=ridge_point,
        total_ms=total_ms,
        ops=ops,
        metadata={"ncu": ncu_meta} if ncu_meta else {},
    )


def _product(shape: list[int]) -> int:
    """Return the product of a shape list."""
    result = 1
    for s in shape:
        result *= s
    return result
