"""Main refinement loop: iteratively proposes, tests, and improves Triton kernels."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from autotriton.gpu_info import get_device_info
from autotriton.refine.claude_client import ClaudeClient
from autotriton.refine.history import IterationHistory
from autotriton.types import ExtractedOp, KernelResult, RefinementOutcome

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).parent / "prompts"

# ---------------------------------------------------------------------------
# Op classification -> pattern file mapping
# ---------------------------------------------------------------------------

_OP_PATTERN_MAP: list[tuple[list[str], str]] = [
    (["attention", "attn", "sdpa", "scaled_dot"], "patterns_attention.md"),
    (["norm", "layer_norm", "rms_norm", "group_norm", "batch_norm"], "patterns_norm.md"),
    (["matmul", "mm", "linear", "gemm", "addmm", "bmm"], "patterns_matmul.md"),
    (
        [
            "gelu",
            "silu",
            "swiglu",
            "relu",
            "softmax",
            "elementwise",
            "sigmoid",
            "tanh",
            "add",
            "mul",
            "dropout",
        ],
        "patterns_elementwise.md",
    ),
]


def classify_op(op_name: str) -> str | None:
    """Return the pattern filename for a given op name, or None if no match."""
    name_lower = op_name.lower()
    for keywords, pattern_file in _OP_PATTERN_MAP:
        for kw in keywords:
            if kw in name_lower:
                return pattern_file
    return None


from autotriton.runner.sandbox import static_analysis_check as _ast_static_check


# ---------------------------------------------------------------------------
# Sandbox runner
# ---------------------------------------------------------------------------


def _run_in_sandbox(
    kernel_code: str,
    wrapper_code: str,
    fixtures_path: Path,
    timeout: float,
    benchmark: bool = False,
) -> dict[str, Any]:
    """Write kernel+wrapper to a temp file and execute via the worker subprocess.

    Returns the worker's JSON result dict with keys: output_path, latency_ms, error.
    """
    # Combine kernel and wrapper into a single module
    combined = kernel_code + "\n\n" + wrapper_code

    with tempfile.TemporaryDirectory(prefix="autotriton_sandbox_") as tmpdir:
        kernel_file = Path(tmpdir) / "kernel.py"
        kernel_file.write_text(combined)

        output_file = Path(tmpdir) / "result.json"

        cmd = [
            sys.executable,
            "-m",
            "autotriton.runner.worker",
            "--kernel-file",
            str(kernel_file),
            "--fixtures-file",
            str(fixtures_path),
            "--output-file",
            str(output_file),
        ]
        if benchmark:
            cmd.append("--benchmark")

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"output_path": None, "latency_ms": None, "error": f"Kernel timed out after {timeout}s"}

        # Try to read the result file
        if output_file.exists():
            try:
                with open(output_file) as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                return {
                    "output_path": None,
                    "latency_ms": None,
                    "error": f"Failed to read worker result: {exc}\nstderr: {proc.stderr[-2000:] if proc.stderr else '(none)'}",
                }

        # No result file -- the worker crashed before writing
        stderr = proc.stderr[-2000:] if proc.stderr else "(no stderr)"
        return {
            "output_path": None,
            "latency_ms": None,
            "error": f"Worker exited with code {proc.returncode}.\nstderr: {stderr}",
        }


# ---------------------------------------------------------------------------
# Correctness harness (delegates to autotriton.correctness.harness if available)
# ---------------------------------------------------------------------------


def _check_correctness(
    output_path: str | None,
    expected_output_path: Path,
) -> dict[str, Any]:
    """Compare kernel output against expected output.

    Returns a dict with keys: correct (bool), details (dict).
    """
    if output_path is None:
        return {"correct": False, "details": {"error": "No output produced"}}

    try:
        import torch

        actual = torch.load(output_path, map_location="cpu", weights_only=True)
        expected = torch.load(str(expected_output_path), map_location="cpu", weights_only=True)

        # Normalize to list of tensors
        if isinstance(actual, torch.Tensor):
            actual = [actual]
        elif isinstance(actual, dict):
            actual = list(actual.values())
        elif isinstance(actual, (list, tuple)):
            actual = list(actual)

        if isinstance(expected, torch.Tensor):
            expected = [expected]
        elif isinstance(expected, dict):
            expected = list(expected.values())
        elif isinstance(expected, (list, tuple)):
            expected = list(expected)

        if len(actual) != len(expected):
            return {
                "correct": False,
                "details": {
                    "error": f"Output count mismatch: got {len(actual)}, expected {len(expected)}"
                },
            }

        all_close = True
        max_abs_diff = 0.0
        max_rel_diff = 0.0
        per_tensor: list[dict[str, Any]] = []

        for i, (a, e) in enumerate(zip(actual, expected)):
            if not isinstance(a, torch.Tensor) or not isinstance(e, torch.Tensor):
                per_tensor.append({"index": i, "error": "Non-tensor output"})
                all_close = False
                continue

            if a.shape != e.shape:
                per_tensor.append({
                    "index": i,
                    "error": f"Shape mismatch: got {list(a.shape)}, expected {list(e.shape)}",
                })
                all_close = False
                continue

            a_f = a.float()
            e_f = e.float()
            abs_diff = (a_f - e_f).abs()
            cur_max_abs = abs_diff.max().item()
            denom = e_f.abs().clamp(min=1e-8)
            cur_max_rel = (abs_diff / denom).max().item()

            max_abs_diff = max(max_abs_diff, cur_max_abs)
            max_rel_diff = max(max_rel_diff, cur_max_rel)

            # Tolerance: atol=1e-2, rtol=1e-2 (generous for half precision)
            close = torch.allclose(a_f, e_f, atol=1e-2, rtol=1e-2)
            if not close:
                all_close = False
                per_tensor.append({
                    "index": i,
                    "max_abs_diff": cur_max_abs,
                    "max_rel_diff": cur_max_rel,
                    "close": False,
                })

        return {
            "correct": all_close,
            "details": {
                "max_abs_diff": max_abs_diff,
                "max_rel_diff": max_rel_diff,
                "per_tensor": per_tensor if per_tensor else "all within tolerance",
            },
        }

    except Exception as exc:
        return {"correct": False, "details": {"error": str(exc)}}


# ---------------------------------------------------------------------------
# Benchmark helper
# ---------------------------------------------------------------------------


def _benchmark_reference(
    op: ExtractedOp,
    device: str,
    timeout: float,
) -> float | None:
    """Benchmark the reference op to get baseline latency. Returns ms or None."""
    # If we already have a reference latency cached in meta, use it
    if "ref_latency_ms" in op.meta:
        return op.meta["ref_latency_ms"]

    # Otherwise try running the reference source through the worker
    ref_code = op.reference_source
    if not ref_code:
        return None

    result = _run_in_sandbox(
        kernel_code="",
        wrapper_code=ref_code,
        fixtures_path=op.input_fixtures_path,
        timeout=timeout,
        benchmark=True,
    )
    latency = result.get("latency_ms")
    if latency is not None:
        op.meta["ref_latency_ms"] = latency
    return latency


# ---------------------------------------------------------------------------
# Message builders
# ---------------------------------------------------------------------------


def _load_prompt(name: str) -> str:
    """Load a markdown prompt from the prompts directory."""
    path = _PROMPTS_DIR / name
    if not path.exists():
        logger.warning("Prompt file not found: %s", path)
        return ""
    return path.read_text()


def build_bootstrap_message(op: ExtractedOp, device_info: dict[str, Any]) -> str:
    """Build the first-iteration user message."""
    parts = [
        "## Target Operation\n",
        f"**Op name**: `{op.op_name}`\n",
        f"**Calling convention**: `{op.calling_convention}`\n",
    ]

    if op.shape_info:
        parts.append("\n### Input Shapes\n")
        for name, shape in op.shape_info.items():
            parts.append(f"- `{name}`: {shape}\n")

    if op.dtype_info:
        parts.append("\n### Dtypes\n")
        for name, dtype in op.dtype_info.items():
            parts.append(f"- `{name}`: {dtype}\n")

    parts.append("\n### Reference Implementation\n```python\n")
    parts.append(op.reference_source)
    parts.append("\n```\n")

    parts.append("\n### GPU Device\n")
    parts.append(f"- **GPU**: {device_info.get('gpu_name', 'unknown')}\n")
    parts.append(f"- **SMs**: {device_info.get('sm_count', '?')}\n")
    parts.append(
        f"- **Memory BW**: {device_info.get('peak_bandwidth_gb_s', '?')} GB/s\n"
    )
    parts.append(
        f"- **BF16 Compute**: {device_info.get('peak_bf16_tflops', '?')} TFLOPS\n"
    )
    parts.append(
        f"- **Compute Capability**: {device_info.get('compute_capability', '?')}\n"
    )

    parts.append(
        "\nWrite a high-performance Triton kernel to replace this operation. "
        "Use the `propose_kernel` tool to submit your implementation.\n"
    )

    return "".join(parts)


def build_iteration_message(
    op: ExtractedOp,
    last_result: KernelResult,
    best: KernelResult | None,
    history: IterationHistory,
    device_info: dict[str, Any],
) -> str:
    """Build a follow-up user message with results from the last iteration."""
    parts = [f"## Iteration {last_result.iteration} Results\n\n"]

    if not last_result.compiled:
        parts.append(f"**Status**: COMPILATION / RUNTIME ERROR\n\n")
        parts.append(f"```\n{last_result.error}\n```\n\n")
        parts.append(
            "Fix the error and try again. Common issues: missing imports, "
            "incorrect BLOCK_SIZE (must be power of 2), wrong number of kernel arguments, "
            "or shape mismatches in tl.dot.\n"
        )
    elif not last_result.correct:
        parts.append(f"**Status**: INCORRECT OUTPUT\n\n")
        details = last_result.correctness_details
        if details:
            parts.append(f"Correctness details:\n```json\n{json.dumps(details, indent=2, default=str)}\n```\n\n")
        parts.append(
            "Fix the correctness issue. Common causes: missing boundary mask, "
            "wrong stride calculation, FP16 accumulation causing precision loss, "
            "or incorrect grid dimensions.\n"
        )
    else:
        speedup_str = f"{last_result.speedup:.2f}x" if last_result.speedup else "N/A"
        parts.append(f"**Status**: CORRECT, speedup = {speedup_str}\n")
        if last_result.latency_ms is not None:
            parts.append(f"- Kernel latency: {last_result.latency_ms:.3f} ms\n")
        if last_result.ref_latency_ms is not None:
            parts.append(f"- Reference latency: {last_result.ref_latency_ms:.3f} ms\n")
        parts.append("\n")

        if best and best.speedup and last_result.speedup:
            if last_result.speedup < best.speedup:
                parts.append(
                    f"Note: this is slower than the best so far ({best.speedup:.2f}x at iteration {best.iteration}). "
                    "Consider reverting to that approach and making incremental changes.\n\n"
                )

        parts.append(
            "Try to improve performance further. Consider:\n"
            "- Larger or smaller block sizes\n"
            "- Different tiling strategies\n"
            "- Fusing adjacent operations\n"
            "- Better memory access patterns\n"
            "- Autotune configurations\n\n"
        )

    # History summary
    history_summary = history.format_for_prompt()
    if history_summary:
        parts.append(f"### Iteration History\n{history_summary}\n\n")

    # Remind of target
    parts.append(
        f"### Target: `{op.op_name}` on {device_info.get('gpu_name', 'unknown')}\n"
    )

    parts.append("\nUse the `propose_kernel` tool to submit your next attempt.\n")

    return "".join(parts)


# ---------------------------------------------------------------------------
# Main refinement loop
# ---------------------------------------------------------------------------


def refinement_loop(
    op: ExtractedOp,
    max_steps: int = 10,
    model: str = "claude-opus-4-6-20250414",
    api_key: str = "",
    device: str = "cuda:0",
    sandbox_timeout: float = 120.0,
    output_dir: Path | None = None,
) -> RefinementOutcome:
    """Run the iterative refinement loop for a single extracted op.

    Returns a RefinementOutcome with the best kernel found and convergence info.
    """
    wall_start = time.monotonic()

    # Initialize client and history
    client = ClaudeClient(model=model, api_key=api_key)
    history = IterationHistory()
    device_info = get_device_info(device)

    # Load system prompt
    system_prompt = _load_prompt("system.md")

    # Load relevant pattern file
    pattern_file = classify_op(op.op_name)
    if pattern_file:
        pattern_content = _load_prompt(pattern_file)
        if pattern_content:
            system_prompt += "\n\n# Relevant Patterns\n\n" + pattern_content

    # Prepare output directory
    iter_dir: Path | None = None
    if output_dir:
        iter_dir = output_dir / "iterations" / _safe_filename(op.op_name)
        iter_dir.mkdir(parents=True, exist_ok=True)

    # Build initial message
    bootstrap_msg = build_bootstrap_message(op, device_info)
    conversation: list[dict[str, Any]] = [{"role": "user", "content": bootstrap_msg}]

    # Get reference latency for speedup calculation
    ref_latency = _benchmark_reference(op, device, sandbox_timeout)

    outcome = RefinementOutcome(op=op)

    for step in range(max_steps):
        logger.info("Refinement step %d/%d for %s", step + 1, max_steps, op.op_name)

        # ---- Call Claude ----
        try:
            proposal = client.propose_kernel(
                system_prompt=system_prompt,
                messages=conversation,
            )
        except Exception as exc:
            logger.error("Claude API call failed at step %d: %s", step, exc)
            # Record as a failed iteration and continue
            result = KernelResult(
                iteration=step,
                kernel_source="",
                wrapper_source="",
                compiled=False,
                error=f"API call failed: {exc}",
            )
            history.add(result)
            outcome.all_iterations.append(result)
            break

        kernel_code = proposal.get("kernel_code", "")
        wrapper_code = proposal.get("wrapper_code", "")
        rationale = proposal.get("rationale", "")
        expected_impact = proposal.get("expected_impact", "")
        autotune_configs = proposal.get("autotune_configs", [])

        # Add assistant response to conversation (tool use representation)
        conversation.append({
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": f"toolu_iter{step}",
                    "name": "propose_kernel",
                    "input": proposal,
                }
            ],
        })

        # ---- Static analysis ----
        combined_code = kernel_code + "\n" + wrapper_code
        safe, unsafe_reason = _ast_static_check(combined_code)
        if not safe:
            error_msg = f"Static analysis rejected: {unsafe_reason}"
            logger.warning("Step %d: %s", step, error_msg)
            result = KernelResult(
                iteration=step,
                kernel_source=kernel_code,
                wrapper_source=wrapper_code,
                rationale=rationale,
                expected_impact=expected_impact,
                compiled=False,
                error=error_msg,
                autotune_configs=autotune_configs,
            )
            history.add(result)
            outcome.all_iterations.append(result)
            _save_iteration(iter_dir, step, result)

            # Feed back to Claude
            conversation.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_iter{step}",
                        "content": error_msg,
                        "is_error": True,
                    }
                ],
            })
            feedback = build_iteration_message(op, result, history.best_so_far(), history, device_info)
            conversation.append({"role": "user", "content": feedback})
            continue

        # ---- Run in sandbox ----
        sandbox_result = _run_in_sandbox(
            kernel_code=kernel_code,
            wrapper_code=wrapper_code,
            fixtures_path=op.input_fixtures_path,
            timeout=sandbox_timeout,
            benchmark=False,
        )

        if sandbox_result.get("error"):
            error_msg = sandbox_result["error"]
            logger.info("Step %d: sandbox error: %s", step, error_msg[:200])
            result = KernelResult(
                iteration=step,
                kernel_source=kernel_code,
                wrapper_source=wrapper_code,
                rationale=rationale,
                expected_impact=expected_impact,
                compiled=False,
                error=error_msg,
                autotune_configs=autotune_configs,
            )
            history.add(result)
            outcome.all_iterations.append(result)
            _save_iteration(iter_dir, step, result)

            conversation.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_iter{step}",
                        "content": f"Kernel execution failed:\n{error_msg}",
                        "is_error": True,
                    }
                ],
            })
            feedback = build_iteration_message(op, result, history.best_so_far(), history, device_info)
            conversation.append({"role": "user", "content": feedback})
            continue

        # ---- Correctness check ----
        correctness = _check_correctness(
            sandbox_result.get("output_path"),
            op.expected_output_path,
        )

        if not correctness["correct"]:
            logger.info("Step %d: incorrect output", step)
            result = KernelResult(
                iteration=step,
                kernel_source=kernel_code,
                wrapper_source=wrapper_code,
                rationale=rationale,
                expected_impact=expected_impact,
                compiled=True,
                correct=False,
                correctness_details=correctness["details"],
                autotune_configs=autotune_configs,
            )
            history.add(result)
            outcome.all_iterations.append(result)
            _save_iteration(iter_dir, step, result)

            conversation.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_iter{step}",
                        "content": f"Kernel compiled but output is incorrect:\n{json.dumps(correctness['details'], indent=2, default=str)}",
                        "is_error": True,
                    }
                ],
            })
            feedback = build_iteration_message(op, result, history.best_so_far(), history, device_info)
            conversation.append({"role": "user", "content": feedback})
            continue

        # ---- Benchmark (correct kernel) ----
        bench_result = _run_in_sandbox(
            kernel_code=kernel_code,
            wrapper_code=wrapper_code,
            fixtures_path=op.input_fixtures_path,
            timeout=sandbox_timeout,
            benchmark=True,
        )

        latency_ms = bench_result.get("latency_ms")
        speedup: float | None = None
        if latency_ms is not None and ref_latency is not None and latency_ms > 0:
            speedup = ref_latency / latency_ms

        logger.info(
            "Step %d: correct, latency=%.3f ms, ref=%.3f ms, speedup=%s",
            step,
            latency_ms or 0,
            ref_latency or 0,
            f"{speedup:.2f}x" if speedup else "N/A",
        )

        result = KernelResult(
            iteration=step,
            kernel_source=kernel_code,
            wrapper_source=wrapper_code,
            rationale=rationale,
            expected_impact=expected_impact,
            compiled=True,
            correct=True,
            speedup=speedup,
            latency_ms=latency_ms,
            ref_latency_ms=ref_latency,
            autotune_configs=autotune_configs,
        )
        history.add(result)
        outcome.all_iterations.append(result)
        _save_iteration(iter_dir, step, result)

        # ---- Stopping conditions ----
        stop_reason = _check_stop_conditions(history, speedup, wall_start)
        if stop_reason:
            logger.info("Stopping: %s", stop_reason)
            outcome.stop_reason = stop_reason
            outcome.converged = "stalled" not in stop_reason.lower()
            break

        # ---- Feed success back to Claude ----
        conversation.append({
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": f"toolu_iter{step}",
                    "content": f"Kernel is correct. Speedup: {speedup:.2f}x, latency: {latency_ms:.3f}ms" if speedup and latency_ms else "Kernel is correct.",
                }
            ],
        })
        feedback = build_iteration_message(op, result, history.best_so_far(), history, device_info)
        conversation.append({"role": "user", "content": feedback})
    else:
        outcome.stop_reason = f"Reached max iterations ({max_steps})"

    # Finalize outcome
    outcome.best_kernel = history.best_so_far()
    usage = client.usage_summary
    outcome.total_api_calls = usage["api_calls"]
    outcome.total_tokens = usage["input_tokens"] + usage["output_tokens"]

    # Save final summary
    if iter_dir:
        summary_path = iter_dir / "summary.json"
        summary = {
            "op_name": op.op_name,
            "total_iterations": len(history),
            "best_speedup": outcome.best_kernel.speedup if outcome.best_kernel else None,
            "best_iteration": outcome.best_kernel.iteration if outcome.best_kernel else None,
            "stop_reason": outcome.stop_reason,
            "converged": outcome.converged,
            "api_calls": outcome.total_api_calls,
            "total_tokens": outcome.total_tokens,
            "wall_time_s": time.monotonic() - wall_start,
        }
        summary_path.write_text(json.dumps(summary, indent=2))

    return outcome


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_stop_conditions(
    history: IterationHistory,
    last_speedup: float | None,
    wall_start: float,
    max_wall_s: float = 3600.0,
) -> str | None:
    """Return a stop reason string, or None to continue."""
    # Stalled: no meaningful improvement in last 3 correct iterations
    if history.stalled(window=3, threshold=0.02):
        return "Performance stalled (< 0.02x improvement over last 3 correct iterations)"

    # Roofline ceiling: > 80% of peak (heuristic using speedup > 5x as proxy)
    # In practice, this would use actual roofline analysis from profiling data
    if last_speedup is not None and last_speedup > 5.0:
        return f"Achieved {last_speedup:.1f}x speedup (likely near roofline)"

    # Wall clock budget
    elapsed = time.monotonic() - wall_start
    if elapsed > max_wall_s:
        return f"Wall clock budget exceeded ({elapsed:.0f}s > {max_wall_s:.0f}s)"

    return None


def _safe_filename(name: str) -> str:
    """Convert an op name to a filesystem-safe directory name."""
    return re.sub(r"[^\w\-.]", "_", name)[:100]


def _save_iteration(iter_dir: Path | None, step: int, result: KernelResult) -> None:
    """Persist a single iteration result to disk."""
    if iter_dir is None:
        return
    path = iter_dir / f"iter{step}.json"
    data = {
        "iteration": result.iteration,
        "rationale": result.rationale,
        "expected_impact": result.expected_impact,
        "compiled": result.compiled,
        "correct": result.correct,
        "speedup": result.speedup,
        "latency_ms": result.latency_ms,
        "ref_latency_ms": result.ref_latency_ms,
        "error": result.error,
        "correctness_details": result.correctness_details,
        "kernel_source": result.kernel_source,
        "wrapper_source": result.wrapper_source,
        "autotune_configs": result.autotune_configs,
    }
    try:
        path.write_text(json.dumps(data, indent=2, default=str))
    except OSError as exc:
        logger.warning("Failed to save iteration %d: %s", step, exc)
