"""Canned replay test for the refinement loop.

This test replaces the Claude client and sandbox with deterministic fakes,
then runs the full refinement loop to verify:
- Conversation protocol (message building, tool_use / tool_result format)
- History tracking and best-kernel selection
- Stopping conditions (stall detection, step exhaustion)
- Correct/incorrect/error iteration handling

No API key, no GPU, no network required.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from autotriton.refine.history import IterationHistory
from autotriton.refine.loop import (
    build_bootstrap_message,
    build_iteration_message,
    classify_op,
    refinement_loop,
)
from autotriton.types import ExtractedOp, KernelResult, RefinementOutcome


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_extracted_op(tmp_path: Path) -> ExtractedOp:
    """Create a fake ExtractedOp with fixture files on disk."""
    import torch

    op_dir = tmp_path / "ops" / "RMSNorm"
    op_dir.mkdir(parents=True)

    # Create fake fixture tensors
    x = torch.randn(2, 128, 256)
    expected = x / x.norm(dim=-1, keepdim=True)
    torch.save((x,), op_dir / "inputs.pt")
    torch.save(expected, op_dir / "expected_output.pt")

    return ExtractedOp(
        op_name="RMSNorm",
        reference_source="""\
class RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x):
        variance = x.float().pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)
        return self.weight * x_normed.to(self.weight.dtype)
""",
        input_fixtures_path=op_dir / "inputs.pt",
        expected_output_path=op_dir / "expected_output.pt",
        calling_convention="forward(x)",
        shape_info={"input_0": [2, 128, 256], "output_0": [2, 128, 256]},
        dtype_info={"input_0": "bfloat16", "output_0": "bfloat16"},
        meta={"device": "cuda:0"},
        op_dir=op_dir,
    )


# Canned Claude responses: a 4-step sequence simulating a real optimization run.
# Step 0: compile error (bad kernel)
# Step 1: compiles, but incorrect output
# Step 2: correct, 1.5x speedup
# Step 3: correct, 1.8x speedup (best)
CANNED_PROPOSALS = [
    {
        "kernel_code": "@triton.jit\ndef rms_kernel_v1(): pass  # broken",
        "wrapper_code": "def wrapper(x): return x",
        "rationale": "Initial attempt with basic block structure.",
        "expected_impact": "Should be ~1.5x faster, memory-bound op.",
        "autotune_configs": [],
    },
    {
        "kernel_code": "@triton.jit\ndef rms_kernel_v2(x_ptr, out_ptr, N, BLOCK: tl.constexpr): pass",
        "wrapper_code": "def wrapper(x): return x * 2  # wrong output",
        "rationale": "Fixed compilation, using single-pass reduction.",
        "expected_impact": "~1.5x, limited by HBM bandwidth.",
        "autotune_configs": [],
    },
    {
        "kernel_code": "@triton.jit\ndef rms_kernel_v3(x_ptr, w_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):\n    pass",
        "wrapper_code": "def wrapper(x, weight, eps=1e-6): return x",
        "rationale": "Added FP32 accumulation and boundary masking.",
        "expected_impact": "~1.8x, approaching roofline.",
        "autotune_configs": [{"BLOCK_SIZE": 1024}],
    },
    {
        "kernel_code": "@triton.jit\ndef rms_kernel_v4(x_ptr, w_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):\n    pass",
        "wrapper_code": "def wrapper(x, weight, eps=1e-6): return x",
        "rationale": "Tuned block size to 2048, added vectorized loads.",
        "expected_impact": "~2x, near peak bandwidth.",
        "autotune_configs": [{"BLOCK_SIZE": 2048}],
    },
]

# Canned sandbox results matching the proposals above.
CANNED_SANDBOX_RESULTS = [
    # Step 0: compile error
    {"output_path": None, "latency_ms": None, "error": "TritonCompilationError: invalid kernel"},
    # Step 1: runs but wrong output
    {"output_path": "/tmp/fake_output.pt", "latency_ms": None, "error": None},
    # Step 2: correct, benchmark run
    {"output_path": "/tmp/fake_output.pt", "latency_ms": None, "error": None},
    {"output_path": "/tmp/fake_output.pt", "latency_ms": 2.0, "error": None},  # benchmark pass
    # Step 3: correct, faster benchmark
    {"output_path": "/tmp/fake_output.pt", "latency_ms": None, "error": None},
    {"output_path": "/tmp/fake_output.pt", "latency_ms": 1.7, "error": None},  # benchmark pass
]

# Canned correctness results.
CANNED_CORRECTNESS = [
    # Step 0: never reached (compile error)
    None,
    # Step 1: incorrect
    {"correct": False, "details": {"max_abs_diff": 0.5, "max_rel_diff": 0.3}},
    # Step 2: correct
    {"correct": True, "details": {"max_abs_diff": 0.001, "max_rel_diff": 0.0005}},
    # Step 3: correct
    {"correct": True, "details": {"max_abs_diff": 0.0008, "max_rel_diff": 0.0004}},
]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMessageBuilding:
    """Verify that the prompt messages contain required context."""

    def test_bootstrap_message_contains_reference(self, tmp_path: Path) -> None:
        op = _make_extracted_op(tmp_path)
        device_info = {"gpu_name": "NVIDIA H100", "sm_count": 132, "peak_bandwidth_gb_s": 3350}
        msg = build_bootstrap_message(op, device_info)

        assert "RMSNorm" in msg
        assert "forward(x)" in msg
        assert "class RMSNorm" in msg
        assert "NVIDIA H100" in msg
        assert "propose_kernel" in msg

    def test_bootstrap_message_contains_shapes(self, tmp_path: Path) -> None:
        op = _make_extracted_op(tmp_path)
        msg = build_bootstrap_message(op, {"gpu_name": "test"})

        assert "[2, 128, 256]" in msg
        assert "bfloat16" in msg

    def test_iteration_message_compile_error(self, tmp_path: Path) -> None:
        op = _make_extracted_op(tmp_path)
        result = KernelResult(
            iteration=0, kernel_source="", wrapper_source="",
            compiled=False, error="TritonCompilationError: bad kernel",
        )
        history = IterationHistory()
        history.add(result)

        msg = build_iteration_message(op, result, None, history, {"gpu_name": "test"})
        assert "COMPILATION" in msg or "ERROR" in msg
        assert "TritonCompilationError" in msg

    def test_iteration_message_incorrect(self, tmp_path: Path) -> None:
        op = _make_extracted_op(tmp_path)
        result = KernelResult(
            iteration=1, kernel_source="k", wrapper_source="w",
            compiled=True, correct=False,
            correctness_details={"max_abs_diff": 0.5},
        )
        history = IterationHistory()
        history.add(result)

        msg = build_iteration_message(op, result, None, history, {"gpu_name": "test"})
        assert "INCORRECT" in msg

    def test_iteration_message_correct_with_speedup(self, tmp_path: Path) -> None:
        op = _make_extracted_op(tmp_path)
        result = KernelResult(
            iteration=2, kernel_source="k", wrapper_source="w",
            compiled=True, correct=True, speedup=1.5,
            latency_ms=2.0, ref_latency_ms=3.0,
        )
        history = IterationHistory()
        history.add(result)

        msg = build_iteration_message(op, result, result, history, {"gpu_name": "test"})
        assert "CORRECT" in msg
        assert "1.50x" in msg


class TestOpClassification:
    """Verify op name -> pattern file mapping."""

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("RMSNorm", "patterns_norm.md"),
            ("layer_norm_forward", "patterns_norm.md"),
            ("Attention.forward", "patterns_attention.md"),
            ("aten::mm", "patterns_matmul.md"),
            ("linear_projection", "patterns_matmul.md"),
            ("silu_gate", "patterns_elementwise.md"),
            ("SwiGLU", "patterns_elementwise.md"),
            ("softmax", "patterns_elementwise.md"),
            ("CustomUnknownOp", None),
        ],
    )
    def test_classify_op(self, name: str, expected: str | None) -> None:
        assert classify_op(name) == expected


class TestHistoryTracking:
    """Verify history bookkeeping, serialization, and stall detection."""

    def test_best_so_far_picks_highest_speedup(self) -> None:
        h = IterationHistory()
        h.add(KernelResult(iteration=0, kernel_source="", wrapper_source="", compiled=True, correct=True, speedup=1.5))
        h.add(KernelResult(iteration=1, kernel_source="", wrapper_source="", compiled=True, correct=True, speedup=2.0))
        h.add(KernelResult(iteration=2, kernel_source="", wrapper_source="", compiled=True, correct=True, speedup=1.8))
        assert h.best_so_far().iteration == 1
        assert h.best_so_far().speedup == 2.0

    def test_best_so_far_ignores_incorrect(self) -> None:
        h = IterationHistory()
        h.add(KernelResult(iteration=0, kernel_source="", wrapper_source="", compiled=True, correct=False, speedup=5.0))
        h.add(KernelResult(iteration=1, kernel_source="", wrapper_source="", compiled=True, correct=True, speedup=1.2))
        assert h.best_so_far().iteration == 1

    def test_best_so_far_returns_none_when_empty(self) -> None:
        h = IterationHistory()
        assert h.best_so_far() is None

    def test_stalled_detects_plateau(self) -> None:
        h = IterationHistory()
        for i in range(5):
            h.add(KernelResult(
                iteration=i, kernel_source="", wrapper_source="",
                compiled=True, correct=True, speedup=1.50 + i * 0.001,
            ))
        assert h.stalled(window=3, threshold=0.02) is True

    def test_stalled_false_when_improving(self) -> None:
        h = IterationHistory()
        for i in range(5):
            h.add(KernelResult(
                iteration=i, kernel_source="", wrapper_source="",
                compiled=True, correct=True, speedup=1.0 + i * 0.5,
            ))
        assert h.stalled(window=3, threshold=0.02) is False

    def test_stalled_false_when_not_enough_data(self) -> None:
        h = IterationHistory()
        h.add(KernelResult(iteration=0, kernel_source="", wrapper_source="", compiled=True, correct=True, speedup=1.5))
        assert h.stalled(window=3) is False

    def test_json_roundtrip(self) -> None:
        h = IterationHistory()
        h.add(KernelResult(
            iteration=0, kernel_source="@triton.jit\ndef k(): pass",
            wrapper_source="def w(): pass", rationale="test",
            compiled=True, correct=True, speedup=1.5,
            latency_ms=2.0, ref_latency_ms=3.0,
            autotune_configs=[{"BLOCK": 1024}],
        ))
        data = h.to_json()
        h2 = IterationHistory.from_json(data)
        assert len(h2) == 1
        assert h2.best_so_far().speedup == 1.5
        assert h2.best_so_far().autotune_configs == [{"BLOCK": 1024}]

    def test_format_for_prompt_recent_detailed(self) -> None:
        h = IterationHistory()
        for i in range(5):
            h.add(KernelResult(
                iteration=i, kernel_source="", wrapper_source="",
                compiled=True, correct=True, speedup=1.0 + i * 0.1,
                rationale=f"Attempt {i}.",
            ))
        summary = h.format_for_prompt()
        # Older iters should be one-line, recent ones detailed
        assert "iter 0:" in summary
        assert "--- Iteration 4" in summary
        assert "Attempt 4" in summary


class TestRefinementLoopReplay:
    """Full loop replay with canned Claude responses and sandbox results."""

    def test_four_step_replay(self, tmp_path: Path) -> None:
        op = _make_extracted_op(tmp_path)

        proposal_idx = 0

        def fake_propose_kernel(**kwargs):
            nonlocal proposal_idx
            result = CANNED_PROPOSALS[proposal_idx]
            proposal_idx += 1
            return result

        # Track sandbox calls with a sequence that matches the loop's call pattern:
        # Step 0: sandbox(benchmark=False) -> error (never benchmarks)
        # Step 1: sandbox(benchmark=False) -> ok, correctness fails (never benchmarks)
        # Step 2: sandbox(benchmark=False) -> ok, correctness passes, sandbox(benchmark=True) -> latency
        # Step 3: sandbox(benchmark=False) -> ok, correctness passes, sandbox(benchmark=True) -> latency
        sandbox_responses = iter([
            {"output_path": None, "latency_ms": None, "error": "TritonCompilationError: invalid kernel"},
            {"output_path": "/tmp/fake_output.pt", "latency_ms": None, "error": None},
            {"output_path": "/tmp/fake_output.pt", "latency_ms": None, "error": None},
            {"output_path": "/tmp/fake_output.pt", "latency_ms": 2.0, "error": None},
            {"output_path": "/tmp/fake_output.pt", "latency_ms": None, "error": None},
            {"output_path": "/tmp/fake_output.pt", "latency_ms": 1.7, "error": None},
        ])

        def fake_sandbox(kernel_code, wrapper_code, fixtures_path, timeout, benchmark=False):
            return next(sandbox_responses)

        # Correctness is only called for steps 1, 2, 3 (step 0 errors before reaching it)
        correctness_responses = iter([
            {"correct": False, "details": {"max_abs_diff": 0.5, "max_rel_diff": 0.3}},
            {"correct": True, "details": {"max_abs_diff": 0.001}},
            {"correct": True, "details": {"max_abs_diff": 0.0008}},
        ])

        def fake_correctness(output_path, expected_output_path):
            return next(correctness_responses)

        with (
            patch("autotriton.refine.loop.ClaudeClient") as MockClient,
            patch("autotriton.refine.loop._run_in_sandbox", side_effect=fake_sandbox),
            patch("autotriton.refine.loop._check_correctness", side_effect=fake_correctness),
            patch("autotriton.refine.loop._benchmark_reference", return_value=3.0),
            patch("autotriton.refine.loop.get_device_info", return_value={
                "gpu_name": "NVIDIA H100 80GB HBM3",
                "sm_count": 132,
                "peak_bandwidth_gb_s": 3350,
                "peak_bf16_tflops": 989,
                "compute_capability": "9.0",
            }),
        ):
            mock_client = MockClient.return_value
            mock_client.propose_kernel.side_effect = fake_propose_kernel
            mock_client.usage_summary = {"input_tokens": 5000, "output_tokens": 2000, "api_calls": 4}

            outcome = refinement_loop(
                op=op,
                max_steps=4,
                model="test-model",
                api_key="test-key",
                device="cuda:0",
                sandbox_timeout=10.0,
                output_dir=tmp_path / "out",
            )

        # Verify outcome structure
        assert isinstance(outcome, RefinementOutcome)
        assert outcome.op.op_name == "RMSNorm"
        assert len(outcome.all_iterations) == 4

        # Step 0: compile error
        assert outcome.all_iterations[0].compiled is False
        assert "TritonCompilationError" in outcome.all_iterations[0].error

        # Step 1: incorrect
        assert outcome.all_iterations[1].compiled is True
        assert outcome.all_iterations[1].correct is False

        # Step 2: correct, 1.5x (3.0 / 2.0)
        assert outcome.all_iterations[2].compiled is True
        assert outcome.all_iterations[2].correct is True
        assert outcome.all_iterations[2].speedup == pytest.approx(1.5, abs=0.01)

        # Step 3: correct, ~1.76x (3.0 / 1.7)
        assert outcome.all_iterations[3].compiled is True
        assert outcome.all_iterations[3].correct is True
        assert outcome.all_iterations[3].speedup > 1.5

        # Best kernel should be step 3
        assert outcome.best_kernel is not None
        assert outcome.best_kernel.iteration == 3

        # API usage tracked
        assert outcome.total_api_calls == 4
        assert outcome.total_tokens > 0

    def test_loop_stops_on_stall(self, tmp_path: Path) -> None:
        """If every correct iteration returns the same speedup, the loop should stop early."""
        op = _make_extracted_op(tmp_path)

        call_count = 0

        def fake_propose(**kwargs):
            nonlocal call_count
            call_count += 1
            return {
                "kernel_code": f"@triton.jit\ndef k{call_count}(): pass",
                "wrapper_code": "def wrapper(x): return x",
                "rationale": f"Attempt {call_count}",
                "expected_impact": "marginal",
                "autotune_configs": [],
            }

        def fake_sandbox(kernel_code, wrapper_code, fixtures_path, timeout, benchmark=False):
            if benchmark:
                return {"output_path": "/tmp/out.pt", "latency_ms": 2.0, "error": None}
            return {"output_path": "/tmp/out.pt", "latency_ms": None, "error": None}

        def fake_correctness(output_path, expected_output_path):
            return {"correct": True, "details": {"max_abs_diff": 0.001}}

        with (
            patch("autotriton.refine.loop.ClaudeClient") as MockClient,
            patch("autotriton.refine.loop._run_in_sandbox", side_effect=fake_sandbox),
            patch("autotriton.refine.loop._check_correctness", side_effect=fake_correctness),
            patch("autotriton.refine.loop._benchmark_reference", return_value=3.0),
            patch("autotriton.refine.loop.get_device_info", return_value={"gpu_name": "test"}),
        ):
            mock_client = MockClient.return_value
            mock_client.propose_kernel.side_effect = fake_propose
            mock_client.usage_summary = {"input_tokens": 0, "output_tokens": 0, "api_calls": 0}

            outcome = refinement_loop(
                op=op, max_steps=20, model="test", api_key="test",
                output_dir=tmp_path / "out",
            )

        # Should stop well before 20 steps due to stall detection
        assert len(outcome.all_iterations) < 20
        assert "stall" in outcome.stop_reason.lower() or "plateau" in outcome.stop_reason.lower()

    def test_static_analysis_rejection_fed_back(self, tmp_path: Path) -> None:
        """If a kernel contains unsafe code, it's rejected and the error is fed back."""
        op = _make_extracted_op(tmp_path)

        proposals = [
            {
                "kernel_code": "import os\nos.system('echo pwned')",
                "wrapper_code": "def wrapper(x): return x",
                "rationale": "Trying something sneaky.",
                "expected_impact": "N/A",
                "autotune_configs": [],
            },
            {
                "kernel_code": "@triton.jit\ndef k(): pass",
                "wrapper_code": "def wrapper(x): return x",
                "rationale": "Fixed, removed os import.",
                "expected_impact": "~1.5x",
                "autotune_configs": [],
            },
        ]
        proposal_idx = 0

        def fake_propose(**kwargs):
            nonlocal proposal_idx
            r = proposals[proposal_idx]
            proposal_idx += 1
            return r

        def fake_sandbox(kernel_code, wrapper_code, fixtures_path, timeout, benchmark=False):
            if benchmark:
                return {"output_path": "/tmp/out.pt", "latency_ms": 2.0, "error": None}
            return {"output_path": "/tmp/out.pt", "latency_ms": None, "error": None}

        def fake_correctness(output_path, expected_output_path):
            return {"correct": True, "details": {}}

        with (
            patch("autotriton.refine.loop.ClaudeClient") as MockClient,
            patch("autotriton.refine.loop._run_in_sandbox", side_effect=fake_sandbox),
            patch("autotriton.refine.loop._check_correctness", side_effect=fake_correctness),
            patch("autotriton.refine.loop._benchmark_reference", return_value=3.0),
            patch("autotriton.refine.loop.get_device_info", return_value={"gpu_name": "test"}),
        ):
            mock_client = MockClient.return_value
            mock_client.propose_kernel.side_effect = fake_propose
            mock_client.usage_summary = {"input_tokens": 0, "output_tokens": 0, "api_calls": 0}

            outcome = refinement_loop(
                op=op, max_steps=2, model="test", api_key="test",
                output_dir=tmp_path / "out",
            )

        # First iteration should be rejected by static analysis
        assert outcome.all_iterations[0].compiled is False
        assert "static analysis" in outcome.all_iterations[0].error.lower()

        # Second iteration should proceed normally
        assert len(outcome.all_iterations) == 2
        assert outcome.all_iterations[1].correct is True
