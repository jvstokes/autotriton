"""Standalone subprocess worker that executes a Triton kernel in isolation.

Invoked as: python -m autotriton.runner.worker --kernel-file <path> --fixtures-file <path> --output-file <path> [--benchmark]

This module is deliberately self-contained: it does not import from the rest of
autotriton so that it can run inside a sandboxed subprocess without coupling.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any


def _load_module_from_file(path: Path, module_name: str = "_kernel_mod") -> Any:
    """Dynamically load a Python module from a file path."""
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_wrapper(mod: Any) -> Any:
    """Locate the wrapper function inside the loaded module.

    Convention: the wrapper is the first public callable whose name contains
    'wrapper' (case-insensitive), or failing that, the last public function
    defined in the module that is not decorated with @triton.jit.
    """
    # First pass: look for an explicit "wrapper" function
    for name in dir(mod):
        if name.startswith("_"):
            continue
        obj = getattr(mod, name)
        if callable(obj) and "wrapper" in name.lower():
            return obj

    # Second pass: last public callable that is not a triton JIT kernel
    candidates = []
    for name in dir(mod):
        if name.startswith("_"):
            continue
        obj = getattr(mod, name)
        if callable(obj) and not getattr(obj, "__wrapped__", False):
            # triton.jit kernels have a 'run' attribute
            if not hasattr(obj, "run"):
                candidates.append(obj)

    if candidates:
        return candidates[-1]

    raise RuntimeError("No wrapper function found in kernel module")


def _run_benchmark(wrapper_fn: Any, fixture_inputs: list[Any], device: str) -> float:
    """Benchmark the wrapper function, returning median latency in ms."""
    import torch

    # Try triton.testing.do_bench first
    try:
        from triton.testing import do_bench

        def _bench_fn() -> None:
            wrapper_fn(*fixture_inputs)

        latency_ms: float = do_bench(_bench_fn, warmup=25, rep=100)
        return latency_ms
    except (ImportError, Exception):
        pass

    # Fallback: manual CUDA event timing
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        # Warmup
        for _ in range(25):
            wrapper_fn(*fixture_inputs)
        torch.cuda.synchronize()

        timings = []
        for _ in range(100):
            start.record()
            wrapper_fn(*fixture_inputs)
            end.record()
            torch.cuda.synchronize()
            timings.append(start.elapsed_time(end))

        timings.sort()
        return timings[len(timings) // 2]  # median

    # No GPU -- just wall-clock
    import time

    # Warmup
    for _ in range(25):
        wrapper_fn(*fixture_inputs)

    timings_wall = []
    for _ in range(100):
        t0 = time.perf_counter()
        wrapper_fn(*fixture_inputs)
        t1 = time.perf_counter()
        timings_wall.append((t1 - t0) * 1000.0)

    timings_wall.sort()
    return timings_wall[len(timings_wall) // 2]


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoTriton kernel worker")
    parser.add_argument("--kernel-file", type=str, required=True, help="Path to kernel .py file")
    parser.add_argument("--fixtures-file", type=str, required=True, help="Path to fixtures .pt file")
    parser.add_argument("--output-file", type=str, required=True, help="Path to write JSON result")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmarking")
    args = parser.parse_args()

    result: dict[str, Any] = {"output_path": None, "latency_ms": None, "error": None}

    try:
        import torch

        # Load fixtures
        fixtures_path = Path(args.fixtures_file)
        fixture_data = torch.load(str(fixtures_path), map_location="cpu", weights_only=True)

        # Normalize fixtures to a list of tensors
        if isinstance(fixture_data, dict):
            fixture_inputs = list(fixture_data.values())
        elif isinstance(fixture_data, (list, tuple)):
            fixture_inputs = list(fixture_data)
        else:
            fixture_inputs = [fixture_data]

        # Move to GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        fixture_inputs = [
            t.to(device) if isinstance(t, torch.Tensor) else t for t in fixture_inputs
        ]

        # Load kernel module
        kernel_path = Path(args.kernel_file)
        mod = _load_module_from_file(kernel_path)

        # Find and call wrapper
        wrapper_fn = _find_wrapper(mod)
        outputs = wrapper_fn(*fixture_inputs)

        # Save outputs
        output_dir = Path(tempfile.mkdtemp(prefix="autotriton_out_"))
        output_tensor_path = output_dir / "output.pt"
        torch.save(outputs, str(output_tensor_path))
        result["output_path"] = str(output_tensor_path)

        # Benchmark if requested
        if args.benchmark:
            latency = _run_benchmark(wrapper_fn, fixture_inputs, device)
            result["latency_ms"] = latency

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    # Always write result
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
