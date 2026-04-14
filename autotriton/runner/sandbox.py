"""Subprocess isolation layer for running Triton kernels safely."""

from __future__ import annotations

import ast
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


# Imports considered dangerous inside generated kernel code.
_BLOCKED_MODULES = frozenset({"os", "subprocess", "socket", "shutil", "pathlib"})

# Built-in calls that must not appear in kernel source.
_BLOCKED_CALLS = frozenset({"exec", "eval", "__import__"})


def static_analysis_check(kernel_source: str) -> tuple[bool, str]:
    """Parse *kernel_source* and reject dangerous constructs.

    Returns (True, "") if the source looks safe, or (False, reason) otherwise.
    """
    try:
        tree = ast.parse(kernel_source)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        # Check imports: import os / from os import ...
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _BLOCKED_MODULES:
                    return False, f"Blocked import: {alias.name}"

        elif isinstance(node, ast.ImportFrom):
            if node.module is not None:
                top = node.module.split(".")[0]
                if top in _BLOCKED_MODULES:
                    return False, f"Blocked import: {node.module}"

        # Check dangerous calls: exec(), eval(), __import__()
        elif isinstance(node, ast.Call):
            func = node.func
            name: str | None = None
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name is not None and name in _BLOCKED_CALLS:
                return False, f"Blocked call: {name}()"

    return True, ""


def run_kernel_in_sandbox(
    kernel_source: str,
    wrapper_source: str,
    fixtures_path: Path,
    timeout_s: float = 120.0,
    mem_limit_mb: int = 8192,
    benchmark: bool = False,
) -> dict[str, Any]:
    """Execute a Triton kernel in an isolated subprocess.

    Parameters
    ----------
    kernel_source:
        The full source code including the @triton.jit kernel.
    wrapper_source:
        Source of the Python wrapper function that calls the kernel.
    fixtures_path:
        Path to a .pt file containing input tensors.
    timeout_s:
        Maximum wall-clock seconds before the subprocess is killed.
    mem_limit_mb:
        RSS memory cap (Linux only, silently skipped elsewhere).
    benchmark:
        If True the worker will also benchmark the kernel.

    Returns
    -------
    dict with keys: output_path (str|None), latency_ms (float|None), error (str|None)
    """
    # Static safety check
    combined_source = kernel_source + "\n" + wrapper_source
    safe, reason = static_analysis_check(combined_source)
    if not safe:
        return {"output_path": None, "latency_ms": None, "error": f"Static analysis rejected: {reason}"}

    tmp_dir = Path(tempfile.mkdtemp(prefix="autotriton_sandbox_"))
    kernel_file = tmp_dir / "kernel.py"
    output_file = tmp_dir / "result.json"

    try:
        # Write kernel + wrapper to a single file
        kernel_file.write_text(combined_source, encoding="utf-8")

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

        # Build preexec_fn for Linux memory limits
        preexec_fn = None
        if platform.system() == "Linux":
            import resource

            mem_bytes = mem_limit_mb * 1024 * 1024

            def _set_limits() -> None:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))

            preexec_fn = _set_limits

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=preexec_fn,
        )

        # Read result JSON
        if output_file.exists():
            with open(output_file) as f:
                result: dict[str, Any] = json.load(f)

            # Detect OOM from error message
            if result.get("error") and "out of memory" in result["error"].lower():
                result["error"] = f"OOM: {result['error']}"

            return result

        # No output file -- process crashed
        stderr = proc.stderr.strip() if proc.stderr else "Unknown error"
        return {"output_path": None, "latency_ms": None, "error": f"Crash (rc={proc.returncode}): {stderr}"}

    except subprocess.TimeoutExpired:
        return {"output_path": None, "latency_ms": None, "error": f"Timeout after {timeout_s}s"}

    except Exception as exc:
        return {"output_path": None, "latency_ms": None, "error": str(exc)}

    finally:
        # Clean up temp kernel file (leave output tensors for caller)
        if kernel_file.exists():
            kernel_file.unlink()
