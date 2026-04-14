"""Benchmark wrapper for Triton kernels and PyTorch reference implementations."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from autotriton.runner.sandbox import run_kernel_in_sandbox


def benchmark_kernel(
    kernel_file: Path,
    fixtures_path: Path,
    n_warmup: int = 25,
    n_rep: int = 100,
) -> dict[str, Any]:
    """Benchmark a Triton kernel via the sandbox runner.

    Parameters
    ----------
    kernel_file:
        Path to the .py file containing both the kernel and wrapper.
    fixtures_path:
        Path to the .pt file with input tensors.
    n_warmup / n_rep:
        Passed through to the worker's benchmark loop.

    Returns
    -------
    dict with latency_ms, p50_ms, p90_ms, p99_ms  --or--  error.
    """
    try:
        kernel_source = kernel_file.read_text(encoding="utf-8")
    except Exception as exc:
        return {"error": f"Failed to read kernel file: {exc}"}

    result = run_kernel_in_sandbox(
        kernel_source=kernel_source,
        wrapper_source="",  # already combined in kernel_file
        fixtures_path=fixtures_path,
        timeout_s=300.0,
        benchmark=True,
    )

    if result.get("error"):
        return {"error": result["error"]}

    latency = result.get("latency_ms")
    if latency is None:
        return {"error": "Worker did not return latency_ms"}

    # The worker returns median latency.  For a single-run sandbox we report
    # the same value for all percentiles; a more sophisticated multi-run
    # approach can be layered on later.
    return {
        "latency_ms": latency,
        "p50_ms": latency,
        "p90_ms": latency,
        "p99_ms": latency,
    }


def benchmark_reference(
    reference_fn_source: str,
    fixtures_path: Path,
) -> dict[str, Any]:
    """Benchmark a PyTorch reference implementation.

    The *reference_fn_source* should define a function called ``reference`` (or
    any public callable) that accepts the fixture tensors as positional args.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="autotriton_refbench_"))
    ref_file = tmp_dir / "reference.py"
    output_file = tmp_dir / "result.json"

    # Build a self-contained benchmarking script
    script = f'''\
import json, sys, time, traceback
from pathlib import Path

result = {{"output_path": None, "latency_ms": None, "error": None}}

try:
    import torch

    # Load fixtures
    fixture_data = torch.load("{fixtures_path}", map_location="cpu", weights_only=True)
    if isinstance(fixture_data, dict):
        inputs = list(fixture_data.values())
    elif isinstance(fixture_data, (list, tuple)):
        inputs = list(fixture_data)
    else:
        inputs = [fixture_data]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = [t.to(device) if isinstance(t, torch.Tensor) else t for t in inputs]

    # Define reference function
{_indent(reference_fn_source, 4)}

    # Find the callable
    ref_fn = None
    for _name in list(reversed(list(dir()))):
        if _name.startswith("_"):
            continue
        _obj = eval(_name)
        if callable(_obj) and _name not in ("json", "sys", "time", "traceback", "Path", "torch"):
            ref_fn = _obj
            break

    if ref_fn is None:
        raise RuntimeError("No callable found in reference source")

    # Warmup
    for _ in range(25):
        ref_fn(*inputs)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        timings = []
        for _ in range(100):
            start_ev.record()
            ref_fn(*inputs)
            end_ev.record()
            torch.cuda.synchronize()
            timings.append(start_ev.elapsed_time(end_ev))
    else:
        timings = []
        for _ in range(100):
            t0 = time.perf_counter()
            ref_fn(*inputs)
            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000.0)

    timings.sort()
    n = len(timings)
    result["latency_ms"] = timings[n // 2]

except Exception as exc:
    result["error"] = f"{{type(exc).__name__}}: {{exc}}\\n{{traceback.format_exc()}}"

with open("{output_file}", "w") as f:
    json.dump(result, f)
'''

    ref_file.write_text(script, encoding="utf-8")

    try:
        proc = subprocess.run(
            [sys.executable, str(ref_file)],
            capture_output=True,
            text=True,
            timeout=300.0,
        )

        if output_file.exists():
            with open(output_file) as f:
                res = json.load(f)

            if res.get("error"):
                return {"error": res["error"]}

            latency = res.get("latency_ms")
            if latency is None:
                return {"error": "Reference benchmark produced no latency"}

            return {
                "latency_ms": latency,
                "p50_ms": latency,
                "p90_ms": latency,
                "p99_ms": latency,
            }

        return {"error": f"Reference benchmark crashed: {proc.stderr.strip()}"}

    except subprocess.TimeoutExpired:
        return {"error": "Reference benchmark timed out"}
    except Exception as exc:
        return {"error": str(exc)}


def compute_roofline_pct(
    latency_ms: float,
    flops: float,
    bytes_accessed: float,
    device_info: dict[str, Any],
) -> dict[str, float]:
    """Compute roofline model percentages for the measured kernel.

    Parameters
    ----------
    latency_ms:
        Measured kernel latency in milliseconds.
    flops:
        Total floating-point operations in one kernel invocation.
    bytes_accessed:
        Total bytes read + written in one kernel invocation.
    device_info:
        Dict with ``peak_bf16_tflops`` and ``peak_bandwidth_gb_s``.

    Returns
    -------
    Dict with achieved throughput and percentage-of-peak metrics.
    """
    if latency_ms <= 0:
        return {
            "achieved_tflops": 0.0,
            "achieved_gb_s": 0.0,
            "pct_of_peak_compute": 0.0,
            "pct_of_peak_bandwidth": 0.0,
        }

    latency_s = latency_ms * 1e-3

    achieved_tflops = flops / latency_s / 1e12 if flops > 0 else 0.0
    achieved_gb_s = bytes_accessed / latency_s / 1e9 if bytes_accessed > 0 else 0.0

    peak_tflops = device_info.get("peak_bf16_tflops", 0.0)
    peak_bw = device_info.get("peak_bandwidth_gb_s", 0.0)

    pct_compute = (achieved_tflops / peak_tflops * 100.0) if peak_tflops > 0 else 0.0
    pct_bandwidth = (achieved_gb_s / peak_bw * 100.0) if peak_bw > 0 else 0.0

    return {
        "achieved_tflops": round(achieved_tflops, 4),
        "achieved_gb_s": round(achieved_gb_s, 2),
        "pct_of_peak_compute": round(pct_compute, 2),
        "pct_of_peak_bandwidth": round(pct_bandwidth, 2),
    }


def _indent(source: str, spaces: int) -> str:
    """Indent every line of *source* by *spaces* spaces."""
    prefix = " " * spaces
    return "\n".join(prefix + line for line in source.splitlines())
