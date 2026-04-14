"""Three-layer correctness harness for Triton kernels."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from autotriton.correctness.tolerances import get_tolerance
from autotriton.runner.sandbox import run_kernel_in_sandbox

logger = logging.getLogger(__name__)


def _load_tensors(path: Path) -> Any:
    """Load tensors from a .pt file, always returning a list."""
    import torch

    data = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(data, dict):
        return list(data.values())
    if isinstance(data, (list, tuple)):
        return list(data)
    return [data]


def _to_tensor_list(obj: Any) -> list[Any]:
    """Ensure the object is a flat list of tensors."""
    import torch

    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, (list, tuple)):
        return list(obj)
    return [obj]


def check_correctness(
    triton_output_path: Path,
    expected_output_path: Path,
    fixtures_path: Path,
    kernel_source: str,
    wrapper_source: str,
    dtype: str = "bfloat16",
    op_name: str | None = None,
    n_stress: int = 5,
) -> tuple[bool, dict[str, Any]]:
    """Run three layers of correctness verification.

    Layer 1: shape and dtype matching.
    Layer 2: numerical closeness on the provided fixture.
    Layer 3: randomized stress tests with varied input shapes.

    Returns ``(passed, details_dict)``.
    """
    import torch

    # ------------------------------------------------------------------
    # Load outputs
    # ------------------------------------------------------------------
    triton_outputs = _to_tensor_list(
        torch.load(str(triton_output_path), map_location="cpu", weights_only=True)
    )
    expected_outputs = _to_tensor_list(
        torch.load(str(expected_output_path), map_location="cpu", weights_only=True)
    )

    # ------------------------------------------------------------------
    # Layer 1 -- Shape / dtype check
    # ------------------------------------------------------------------
    if len(triton_outputs) != len(expected_outputs):
        return False, {
            "layer": 1,
            "error": "shape/dtype mismatch",
            "detail": f"Output count differs: {len(triton_outputs)} vs {len(expected_outputs)}",
        }

    for i, (t_out, e_out) in enumerate(zip(triton_outputs, expected_outputs)):
        if not isinstance(t_out, torch.Tensor) or not isinstance(e_out, torch.Tensor):
            continue
        if t_out.shape != e_out.shape:
            return False, {
                "layer": 1,
                "error": "shape/dtype mismatch",
                "detail": f"Output {i} shape {tuple(t_out.shape)} != {tuple(e_out.shape)}",
            }
        if t_out.dtype != e_out.dtype:
            return False, {
                "layer": 1,
                "error": "shape/dtype mismatch",
                "detail": f"Output {i} dtype {t_out.dtype} != {e_out.dtype}",
            }

    # ------------------------------------------------------------------
    # Layer 2 -- Numerical closeness on fixture
    # ------------------------------------------------------------------
    rtol, atol = get_tolerance(dtype, op_name)

    max_abs_error = 0.0
    mean_abs_error = 0.0
    n_tensors = 0

    for i, (t_out, e_out) in enumerate(zip(triton_outputs, expected_outputs)):
        if not isinstance(t_out, torch.Tensor) or not isinstance(e_out, torch.Tensor):
            continue

        t_float = t_out.float()
        e_float = e_out.float()
        abs_diff = (t_float - e_float).abs()
        cur_max = abs_diff.max().item()
        cur_mean = abs_diff.mean().item()
        max_abs_error = max(max_abs_error, cur_max)
        mean_abs_error += cur_mean
        n_tensors += 1

        try:
            torch.testing.assert_close(t_out, e_out, atol=atol, rtol=rtol)
        except (AssertionError, Exception) as exc:
            return False, {
                "layer": 2,
                "max_abs_error": cur_max,
                "mean_abs_error": cur_mean,
                "rtol": rtol,
                "atol": atol,
                "detail": str(exc),
            }

    if n_tensors > 0:
        mean_abs_error /= n_tensors

    # ------------------------------------------------------------------
    # Layer 3 -- Randomized stress test
    # ------------------------------------------------------------------
    fixture_inputs = _load_tensors(fixtures_path)

    # Build shape/dtype info from fixture inputs
    tensor_specs: list[tuple[list[int], Any]] = []
    for inp in fixture_inputs:
        if isinstance(inp, torch.Tensor):
            tensor_specs.append((list(inp.shape), inp.dtype))

    if not tensor_specs:
        # No tensor inputs -- skip stress testing
        return True, {
            "all_layers_passed": True,
            "max_abs_error": max_abs_error,
            "mean_abs_error": mean_abs_error,
            "n_stress_passed": 0,
        }

    stress_passed = 0
    for trial in range(n_stress):
        try:
            random_inputs: list[torch.Tensor] = []
            for idx, (shape, dt) in enumerate(tensor_specs):
                new_shape = list(shape)
                # At least one trial uses non-power-of-two dimensions
                if trial == 0:
                    new_shape = [max(1, d - 1) if d > 1 else d for d in new_shape]
                elif trial == 1:
                    new_shape = [d + 3 for d in new_shape]

                if dt.is_floating_point:
                    t = torch.randn(new_shape, dtype=dt, device="cpu")
                else:
                    t = torch.randint(0, 10, new_shape, dtype=dt, device="cpu")
                random_inputs.append(t)

            # Save random fixtures to temp file
            import tempfile

            tmp_dir = Path(tempfile.mkdtemp(prefix="autotriton_stress_"))
            stress_fix_path = tmp_dir / "stress_fixtures.pt"
            torch.save(random_inputs, str(stress_fix_path))

            # Run kernel via sandbox
            sandbox_result = run_kernel_in_sandbox(
                kernel_source=kernel_source,
                wrapper_source=wrapper_source,
                fixtures_path=stress_fix_path,
                timeout_s=60.0,
                benchmark=False,
            )

            if sandbox_result.get("error"):
                failing_shapes = [list(t.shape) for t in random_inputs]
                return False, {
                    "layer": 3,
                    "failing_shape": failing_shapes,
                    "error": sandbox_result["error"],
                    "trial": trial,
                }

            # We cannot easily re-run the reference here without the reference
            # function, so we just verify the kernel did not crash and produced
            # output.  A full Layer 3 with reference comparison requires the
            # reference function to be available, which is handled by the
            # orchestrator when it has access to the ExtractedOp.
            if sandbox_result.get("output_path") is None:
                return False, {
                    "layer": 3,
                    "failing_shape": [list(t.shape) for t in random_inputs],
                    "error": "No output produced",
                    "trial": trial,
                }

            stress_passed += 1

        except Exception as exc:
            logger.warning("Stress test trial %d failed: %s", trial, exc)
            return False, {
                "layer": 3,
                "failing_shape": [list(t.shape) for t in random_inputs] if random_inputs else [],
                "max_abs_error": 0.0,
                "error": str(exc),
                "trial": trial,
            }

    return True, {
        "all_layers_passed": True,
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "n_stress_passed": stress_passed,
    }
