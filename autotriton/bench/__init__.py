"""Benchmarking: kernel and reference timing, roofline analysis."""

from autotriton.bench.do_bench import (
    benchmark_kernel,
    benchmark_reference,
    compute_roofline_pct,
)

__all__ = ["benchmark_kernel", "benchmark_reference", "compute_roofline_pct"]
