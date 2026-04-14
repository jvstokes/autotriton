"""Iteration history tracking for the refinement loop."""

from __future__ import annotations

from typing import Any

from autotriton.types import KernelResult


class IterationHistory:
    """Stores and queries the sequence of kernel refinement results."""

    def __init__(self) -> None:
        self._results: list[KernelResult] = []

    def __len__(self) -> int:
        return len(self._results)

    def add(self, result: KernelResult) -> None:
        """Append a new iteration result."""
        self._results.append(result)

    def best_so_far(self) -> KernelResult | None:
        """Return the result with highest speedup among correct iterations, or None."""
        correct = [r for r in self._results if r.correct and r.speedup is not None]
        if not correct:
            return None
        return max(correct, key=lambda r: r.speedup)  # type: ignore[arg-type,return-value]

    def format_for_prompt(self) -> str:
        """Format history as a concise summary for Claude's context.

        Full details for last 2 iterations, one-line summaries for older ones.
        """
        if not self._results:
            return "No previous iterations."

        lines: list[str] = []
        cutoff = max(0, len(self._results) - 2)

        # Older iterations: one-line summaries
        for r in self._results[:cutoff]:
            status = _status_label(r)
            speedup_str = f"{r.speedup:.2f}x" if r.speedup is not None else "N/A"
            approach = r.rationale.split(".")[0] if r.rationale else "no rationale"
            lines.append(f"iter {r.iteration}: {approach}, {speedup_str}, {status}")

        # Last 2 iterations: full details
        for r in self._results[cutoff:]:
            status = _status_label(r)
            speedup_str = f"{r.speedup:.2f}x" if r.speedup is not None else "N/A"
            lines.append(f"\n--- Iteration {r.iteration} ({status}, speedup={speedup_str}) ---")
            if r.rationale:
                lines.append(f"Rationale: {r.rationale}")
            if r.expected_impact:
                lines.append(f"Expected: {r.expected_impact}")
            if r.error:
                # Truncate long errors
                err = r.error if len(r.error) <= 800 else r.error[:800] + "...(truncated)"
                lines.append(f"Error: {err}")
            if r.correctness_details:
                lines.append(f"Correctness: {r.correctness_details}")

        return "\n".join(lines)

    def stalled(self, window: int = 3, threshold: float = 0.02) -> bool:
        """Check if best speedup improved by less than threshold over last *window* correct iterations."""
        correct = [r for r in self._results if r.correct and r.speedup is not None]
        if len(correct) < window:
            return False

        recent = correct[-window:]
        best_in_window = max(r.speedup for r in recent)  # type: ignore[arg-type]
        worst_in_window = min(r.speedup for r in recent)  # type: ignore[arg-type]
        return (best_in_window - worst_in_window) < threshold  # type: ignore[operator]

    def to_json(self) -> list[dict[str, Any]]:
        """Serialize all results for persistence."""
        out: list[dict[str, Any]] = []
        for r in self._results:
            out.append({
                "iteration": r.iteration,
                "kernel_source": r.kernel_source,
                "wrapper_source": r.wrapper_source,
                "rationale": r.rationale,
                "expected_impact": r.expected_impact,
                "compiled": r.compiled,
                "correct": r.correct,
                "speedup": r.speedup,
                "latency_ms": r.latency_ms,
                "ref_latency_ms": r.ref_latency_ms,
                "error": r.error,
                "correctness_details": r.correctness_details,
                "autotune_configs": r.autotune_configs,
            })
        return out

    @classmethod
    def from_json(cls, data: list[dict[str, Any]]) -> IterationHistory:
        """Deserialize from JSON list."""
        history = cls()
        for entry in data:
            history.add(KernelResult(**entry))
        return history


def _status_label(r: KernelResult) -> str:
    if not r.compiled:
        return "compile_error"
    if not r.correct:
        return "incorrect"
    return "correct"
