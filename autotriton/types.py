"""Shared data types used across all AutoTriton pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModuleContext:
    """Output of Stage 1 (Module Loader). Contains everything needed to profile and extract ops."""

    module_path: str
    class_name: str
    entrypoint: str
    example_inputs: list[Any]
    example_kwargs: dict[str, Any]
    device: str
    dtype: str
    metadata: dict[str, Any] = field(default_factory=dict)
    context_path: Path | None = None


@dataclass
class ProfileResult:
    """A single profiled op from Stage 2 (Profiler)."""

    name: str
    file: str | None = None
    line: int | None = None
    self_cuda_ms: float = 0.0
    pct_of_total: float = 0.0
    input_shapes: list[list[int]] = field(default_factory=list)
    dtype: str = "float32"
    estimated_flops: float = 0.0
    estimated_bytes: float = 0.0
    arithmetic_intensity: float = 0.0
    memory_bound: bool = False
    candidate: bool = False
    reason: str = ""


@dataclass
class ProfileReport:
    """Complete profiling output from Stage 2."""

    gpu: str
    ridge_point_flops_per_byte: float
    total_ms: float
    ops: list[ProfileResult]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateOp:
    """A profiled op selected for optimization."""

    profile: ProfileResult
    rank: int
    priority_score: float


@dataclass
class ExtractedOp:
    """Output of Stage 3 (Op Extractor). A self-contained op ready for refinement."""

    op_name: str
    reference_source: str
    input_fixtures_path: Path
    expected_output_path: Path
    calling_convention: str
    shape_info: dict[str, list[int]]
    dtype_info: dict[str, str]
    meta: dict[str, Any] = field(default_factory=dict)
    op_dir: Path | None = None


@dataclass
class KernelResult:
    """Result of a single refinement iteration from Stage 4/5."""

    iteration: int
    kernel_source: str
    wrapper_source: str
    rationale: str = ""
    expected_impact: str = ""
    compiled: bool = False
    correct: bool = False
    speedup: float | None = None
    latency_ms: float | None = None
    ref_latency_ms: float | None = None
    error: str | None = None
    correctness_details: dict[str, Any] = field(default_factory=dict)
    autotune_configs: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RefinementOutcome:
    """Final result of the refinement loop for one op."""

    op: ExtractedOp
    best_kernel: KernelResult | None = None
    all_iterations: list[KernelResult] = field(default_factory=list)
    converged: bool = False
    stop_reason: str = ""
    total_api_calls: int = 0
    total_tokens: int = 0


@dataclass
class OptimizationReport:
    """Top-level output of the full pipeline, consumed by the report builder."""

    run_id: str
    model_name: str
    device_info: dict[str, Any]
    profile: ProfileReport
    outcomes: list[RefinementOutcome]
    total_speedup: float | None = None
    wall_time_s: float = 0.0
    output_dir: Path | None = None
