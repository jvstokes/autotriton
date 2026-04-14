"""Optional NVIDIA Nsight Compute (ncu) integration for detailed kernel metrics."""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from autotriton.types import ModuleContext


def ncu_available() -> bool:
    """Check whether the ``ncu`` binary is on PATH."""
    return shutil.which("ncu") is not None


def ncu_profile(ctx: ModuleContext) -> dict[str, Any]:
    """Spawn an NCU subprocess to collect hardware metrics for the module.

    This is best-effort: if anything goes wrong the function returns an empty
    dict rather than raising.

    Returns a dict with keys like ``"dram_bytes_read"``, ``"dram_bytes_write"``,
    ``"achieved_occupancy"``, etc., or ``{}`` on failure.
    """
    if not ncu_available():
        return {}

    try:
        return _run_ncu(ctx)
    except Exception:
        return {}


def _run_ncu(ctx: ModuleContext) -> dict[str, Any]:
    """Internal: write a tiny driver script, run ncu, parse CSV output."""
    driver = _build_driver_script(ctx)

    with tempfile.TemporaryDirectory(prefix="autotriton_ncu_") as tmpdir:
        script_path = Path(tmpdir) / "ncu_driver.py"
        script_path.write_text(driver)

        csv_path = Path(tmpdir) / "ncu_output.csv"

        cmd = [
            "ncu",
            "--set", "basic",
            "--csv",
            "--log-file", str(csv_path),
            "--target-processes", "all",
            "python", str(script_path),
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )

        if result.returncode != 0:
            return {"error": result.stderr[:500]}

        if not csv_path.exists():
            return {}

        return _parse_ncu_csv(csv_path.read_text())


def _build_driver_script(ctx: ModuleContext) -> str:
    """Generate a small Python script that NCU will profile."""
    return f"""\
import sys
sys.path.insert(0, ".")
import torch

# Import and instantiate the module.
import importlib.util
spec = importlib.util.spec_from_file_location("target", "{ctx.module_path}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

cls = getattr(mod, "{ctx.class_name}")
instance = cls().to("{ctx.device}", torch.{ctx.dtype}).eval()

# Build dummy inputs matching shapes.
inputs = []
for shape_repr in {[list(t.shape) if hasattr(t, 'shape') else [] for t in ctx.example_inputs]}:
    inputs.append(torch.randn(shape_repr, device="{ctx.device}", dtype=torch.{ctx.dtype}))

with torch.no_grad():
    for _ in range(3):
        instance.{ctx.entrypoint}(*inputs)
"""


def _parse_ncu_csv(raw: str) -> dict[str, Any]:
    """Parse NCU CSV output and extract key metrics."""
    metrics: dict[str, Any] = {}
    try:
        reader = csv.DictReader(io.StringIO(raw))
        for row in reader:
            name = row.get("Metric Name", "")
            value = row.get("Metric Value", "")

            if "dram__bytes_read" in name:
                metrics["dram_bytes_read"] = _parse_float(value)
            elif "dram__bytes_write" in name:
                metrics["dram_bytes_write"] = _parse_float(value)
            elif "sm__warps_active" in name and "avg" in name.lower():
                metrics["achieved_occupancy"] = _parse_float(value)
            elif "sm__throughput" in name:
                metrics["sm_throughput_pct"] = _parse_float(value)
            elif "dram__throughput" in name:
                metrics["dram_throughput_pct"] = _parse_float(value)
    except Exception:
        pass
    return metrics


def _parse_float(s: str) -> float:
    """Best-effort float parse, stripping commas and units."""
    s = s.strip().replace(",", "")
    # Remove trailing units like "bytes", "%", etc.
    parts = s.split()
    try:
        return float(parts[0])
    except (ValueError, IndexError):
        return 0.0
