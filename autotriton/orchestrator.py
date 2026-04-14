"""Top-level pipeline orchestrator that runs all stages in sequence."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from rich.console import Console

from autotriton.config import AutoTritonConfig
from autotriton.types import (
    CandidateOp,
    ExtractedOp,
    OptimizationReport,
    ProfileReport,
    RefinementOutcome,
)

console = Console()


class Pipeline:
    """Orchestrates the full AutoTriton optimization pipeline."""

    def __init__(self, config: AutoTritonConfig) -> None:
        self.config = config
        self.run_id = config.resume or str(uuid.uuid4())[:8]
        self.output_dir = Path(config.output_dir) / self.run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> OptimizationReport:
        """Run the full pipeline: load -> profile -> extract -> refine -> report."""
        start = time.time()

        # Stage 1: Load module
        console.print("[bold]Stage 1:[/] Loading module...")
        ctx = self._load_module()

        # Stage 2: Profile
        console.print("[bold]Stage 2:[/] Profiling...")
        profile = self._profile(ctx)

        # Stage 3: Select and extract candidate ops
        console.print("[bold]Stage 3:[/] Extracting candidate ops...")
        candidates = self._select_candidates(profile)
        extracted = [self._extract_op(ctx, c) for c in candidates]

        # Stage 4-6: Refine each op
        outcomes: list[RefinementOutcome] = []
        for i, op in enumerate(extracted):
            console.print(
                f"[bold]Stage 4:[/] Refining op {i + 1}/{len(extracted)}: {op.op_name}"
            )
            outcome = self._refine(op)
            outcomes.append(outcome)

        # Stage 7: Build report
        console.print("[bold]Stage 7:[/] Building report...")
        from autotriton.gpu_info import get_device_info

        device_info = get_device_info(self.config.device)

        report = OptimizationReport(
            run_id=self.run_id,
            model_name=self.config.module_class,
            device_info=device_info,
            profile=profile,
            outcomes=outcomes,
            total_speedup=self._compute_total_speedup(outcomes),
            wall_time_s=time.time() - start,
            output_dir=self.output_dir,
        )
        self._build_report(report)
        self._save_summary(report)

        return report

    def run_profile_only(self) -> ProfileReport:
        """Run only the profiling stage."""
        ctx = self._load_module()
        return self._profile(ctx)

    def _load_module(self):
        from autotriton.loader import load_module

        return load_module(
            module_path=self.config.module_path,
            class_name=self.config.module_class,
            entrypoint=self.config.entrypoint,
            example_input_path=self.config.example_input or None,
            device=self.config.device,
            dtype=self.config.dtype,
        )

    def _profile(self, ctx) -> ProfileReport:
        from autotriton.profiler.torch_profiler import profile_module

        return profile_module(
            ctx,
            warmup=self.config.warmup_iterations,
            active=self.config.profile_iterations,
            use_ncu=self.config.use_ncu,
        )

    def _select_candidates(self, profile: ProfileReport) -> list[CandidateOp]:
        from autotriton.profiler.roofline import select_candidates

        return select_candidates(profile, top_k=self.config.top_k)

    def _extract_op(self, ctx, candidate: CandidateOp) -> ExtractedOp:
        from autotriton.extractor.hook_extractor import extract_op

        ops_dir = self.output_dir / "ops"
        ops_dir.mkdir(exist_ok=True)
        return extract_op(ctx, candidate, output_dir=ops_dir)

    def _refine(self, op: ExtractedOp) -> RefinementOutcome:
        from autotriton.refine.loop import refinement_loop

        return refinement_loop(
            op=op,
            max_steps=self.config.steps,
            model=self.config.model,
            api_key=self.config.anthropic_api_key,
            device=self.config.device,
            sandbox_timeout=self.config.sandbox_timeout_s,
            output_dir=self.output_dir,
        )

    def _build_report(self, report: OptimizationReport) -> None:
        from autotriton.report.html_builder import build_report

        build_report(report, self.output_dir)

    def _save_summary(self, report: OptimizationReport) -> None:
        summary = {
            "run_id": report.run_id,
            "model_name": report.model_name,
            "device": report.device_info.get("gpu_name", "unknown"),
            "wall_time_s": round(report.wall_time_s, 1),
            "total_speedup": report.total_speedup,
            "ops_optimized": len([o for o in report.outcomes if o.best_kernel]),
            "ops_attempted": len(report.outcomes),
        }
        with open(self.output_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    @staticmethod
    def _compute_total_speedup(outcomes: list[RefinementOutcome]) -> float | None:
        speedups = [o.best_kernel.speedup for o in outcomes if o.best_kernel and o.best_kernel.speedup]
        if not speedups:
            return None
        # Geometric mean of per-op speedups
        from functools import reduce
        import operator

        product = reduce(operator.mul, speedups, 1.0)
        return product ** (1.0 / len(speedups))
