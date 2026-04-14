"""Report builder: generates HTML reports, optimized model files, and standalone kernels."""

from __future__ import annotations

import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from autotriton.types import OptimizationReport, RefinementOutcome

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(enabled_extensions=("html.j2",), default=False),
        trim_blocks=True,
        lstrip_blocks=True,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_report(report: OptimizationReport, output_dir: Path) -> None:
    """Generate all report artefacts into *output_dir*.

    Creates:
        output_dir/report.html          -- visual HTML report
        output_dir/optimized_model.py   -- drop-in replacement model file
        output_dir/kernels/<op>.py      -- one file per optimised kernel
        output_dir/summary.json         -- machine-readable summary
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    _render_html(report, output_dir)
    _generate_optimized_model(report, output_dir)
    _generate_kernel_files(report, output_dir)
    _generate_summary_json(report, output_dir)


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

def _render_html(report: OptimizationReport, output_dir: Path) -> None:
    env = _env()
    template = env.get_template("report.html.j2")

    successful = _successful_outcomes(report)
    attempted = len(report.outcomes)

    html = template.render(
        report=report,
        successful=successful,
        attempted=attempted,
        optimized_count=len(successful),
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )
    (output_dir / "report.html").write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# Optimized model
# ---------------------------------------------------------------------------

def _generate_optimized_model(report: OptimizationReport, output_dir: Path) -> None:
    env = _env()
    template = env.get_template("optimized_model.py.j2")

    successful = _successful_outcomes(report)

    kernel_imports: list[str] = []
    autograd_wrappers: list[str] = []
    patch_lines: list[str] = []

    for outcome in successful:
        assert outcome.best_kernel is not None
        safe_name = _safe_identifier(outcome.op.op_name)
        kernel_imports.append(
            f"from .kernels.{safe_name} import triton_wrapper as {safe_name}_kernel"
        )
        autograd_wrappers.append(_build_autograd_wrapper(outcome))
        patch_lines.append(
            f"# Patch {outcome.op.op_name}\n"
            f"    # model.{safe_name} = {safe_name}_kernel"
        )

    text = template.render(
        model_name=report.model_name,
        run_id=report.run_id,
        total_speedup=_fmt_speedup(report.total_speedup),
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        kernel_imports="\n".join(kernel_imports),
        autograd_wrappers="\n\n".join(autograd_wrappers),
        patch_code="\n    ".join(patch_lines) if patch_lines else "pass  # no ops were optimized",
        successful=successful,
    )
    (output_dir / "optimized_model.py").write_text(text, encoding="utf-8")


def _build_autograd_wrapper(outcome: RefinementOutcome) -> str:
    safe = _safe_identifier(outcome.op.op_name)
    calling = outcome.op.calling_convention or "*args"
    return textwrap.dedent(f"""\
        class {safe}_AutogradOp(torch.autograd.Function):
            @staticmethod
            def forward(ctx, {calling}):
                return {safe}_kernel({calling})

            @staticmethod
            def backward(ctx, grad_output):
                raise NotImplementedError(
                    "AutoTriton kernel '{outcome.op.op_name}' does not support backward. "
                    "Use torch.no_grad() or detach inputs."
                )""")


# ---------------------------------------------------------------------------
# Standalone kernel files
# ---------------------------------------------------------------------------

def _generate_kernel_files(report: OptimizationReport, output_dir: Path) -> None:
    kernels_dir = output_dir / "kernels"
    kernels_dir.mkdir(parents=True, exist_ok=True)

    env = _env()
    template = env.get_template("kernel.py.j2")

    for outcome in _successful_outcomes(report):
        assert outcome.best_kernel is not None
        safe_name = _safe_identifier(outcome.op.op_name)

        shapes_str = ", ".join(
            f"{k}: {v}" for k, v in outcome.op.shape_info.items()
        ) if outcome.op.shape_info else "dynamic"

        text = template.render(
            op_name=outcome.op.op_name,
            speedup=_fmt_speedup(outcome.best_kernel.speedup),
            validated_shapes=shapes_str,
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            kernel_code=outcome.best_kernel.kernel_source,
            wrapper_code=outcome.best_kernel.wrapper_source,
            calling_convention=outcome.op.calling_convention or "*args",
            reference_source=outcome.op.reference_source,
            latency_ms=outcome.best_kernel.latency_ms,
            ref_latency_ms=outcome.best_kernel.ref_latency_ms,
            shape_info=outcome.op.shape_info,
            dtype_info=outcome.op.dtype_info,
        )
        (kernels_dir / f"{safe_name}.py").write_text(text, encoding="utf-8")

    # Write an __init__.py that re-exports every kernel.
    successful = _successful_outcomes(report)
    init_lines = ['"""Auto-generated kernel package."""\n']
    for outcome in successful:
        safe = _safe_identifier(outcome.op.op_name)
        init_lines.append(f"from .{safe} import triton_wrapper as {safe}_kernel  # noqa: F401")
    (kernels_dir / "__init__.py").write_text("\n".join(init_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Summary JSON
# ---------------------------------------------------------------------------

def _generate_summary_json(report: OptimizationReport, output_dir: Path) -> None:
    successful = _successful_outcomes(report)

    ops_summary = []
    for outcome in report.outcomes:
        entry: dict[str, object] = {
            "op_name": outcome.op.op_name,
            "converged": outcome.converged,
            "stop_reason": outcome.stop_reason,
            "iterations": len(outcome.all_iterations),
            "speedup": outcome.best_kernel.speedup if outcome.best_kernel else None,
            "latency_ms": outcome.best_kernel.latency_ms if outcome.best_kernel else None,
            "ref_latency_ms": outcome.best_kernel.ref_latency_ms if outcome.best_kernel else None,
        }
        ops_summary.append(entry)

    summary = {
        "run_id": report.run_id,
        "model_name": report.model_name,
        "device_info": report.device_info,
        "total_speedup": report.total_speedup,
        "wall_time_s": report.wall_time_s,
        "ops_attempted": len(report.outcomes),
        "ops_optimized": len(successful),
        "ops": ops_summary,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _successful_outcomes(report: OptimizationReport) -> list[RefinementOutcome]:
    """Return outcomes that produced a valid, faster kernel."""
    return [
        o for o in report.outcomes
        if o.best_kernel is not None
        and o.best_kernel.correct
        and o.best_kernel.speedup is not None
        and o.best_kernel.speedup > 1.0
    ]


def _safe_identifier(name: str) -> str:
    """Convert an op name like ``aten::mm`` to a valid Python identifier."""
    return name.replace("::", "_").replace(".", "_").replace("-", "_").replace(" ", "_")


def _fmt_speedup(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val:.2f}"
