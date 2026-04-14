"""Stage 3: Hook-based op extractor -- isolate a candidate op into a self-contained directory."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import torch

from autotriton.extractor.fixtures import save_fixtures
from autotriton.types import CandidateOp, ExtractedOp, ModuleContext


def extract_op(
    ctx: ModuleContext,
    candidate: CandidateOp,
    output_dir: Path,
) -> ExtractedOp:
    """Extract a candidate op into a self-contained directory with fixtures and source.

    Parameters
    ----------
    ctx:
        Module context from Stage 1 (must contain ``_module_instance`` in metadata).
    candidate:
        The profiled op selected for optimization.
    output_dir:
        Parent directory under which to create ``op_name/``.
    """
    instance = ctx.metadata.get("_module_instance")
    if instance is None:
        raise RuntimeError(
            "ModuleContext.metadata is missing '_module_instance'. "
            "Did you use autotriton.loader.load_module()?"
        )

    op_name = _sanitize_name(candidate.profile.name)
    op_dir = output_dir / op_name
    op_dir.mkdir(parents=True, exist_ok=True)

    # --- Locate the target submodule ---
    target_module, target_name = _find_submodule(instance, candidate.profile.name)

    # --- Register a forward hook to capture I/O ---
    captured_inputs: list[Any] = []
    captured_outputs: list[Any] = []

    def _hook(mod, inp, out):
        captured_inputs.append(inp)
        captured_outputs.append(out)

    if target_module is not None:
        handle = target_module.register_forward_hook(_hook)
    else:
        # Fall back: hook the top-level module.
        handle = instance.register_forward_hook(_hook)
        target_module = instance
        target_name = ctx.class_name

    # --- Run one forward pass to trigger the hook ---
    try:
        fn = getattr(instance, ctx.entrypoint)
        with torch.no_grad():
            fn(*ctx.example_inputs, **ctx.example_kwargs)
    finally:
        handle.remove()

    if not captured_inputs:
        raise RuntimeError(
            f"Hook for '{candidate.profile.name}' was never triggered. "
            f"The op may not correspond to a submodule."
        )

    inputs = captured_inputs[0]
    output = captured_outputs[0]

    # --- Save fixtures ---
    save_fixtures(inputs, output, op_dir)

    # --- Extract source code ---
    reference_source = _extract_source(target_module)
    (op_dir / "reference.py").write_text(reference_source)

    # --- Build shape / dtype info ---
    shape_info: dict[str, list[int]] = {}
    dtype_info: dict[str, str] = {}
    for i, t in enumerate(_flatten_tensors(inputs)):
        key = f"input_{i}"
        shape_info[key] = list(t.shape)
        dtype_info[key] = str(t.dtype).replace("torch.", "")
    for i, t in enumerate(_flatten_tensors(output)):
        key = f"output_{i}"
        shape_info[key] = list(t.shape)
        dtype_info[key] = str(t.dtype).replace("torch.", "")

    # --- Calling convention ---
    calling_convention = _infer_calling_convention(target_module, ctx.entrypoint)

    # --- Write meta.json ---
    meta: dict[str, Any] = {
        "op_name": op_name,
        "original_name": candidate.profile.name,
        "rank": candidate.rank,
        "priority_score": candidate.priority_score,
        "self_cuda_ms": candidate.profile.self_cuda_ms,
        "pct_of_total": candidate.profile.pct_of_total,
        "memory_bound": candidate.profile.memory_bound,
        "arithmetic_intensity": candidate.profile.arithmetic_intensity,
        "reason": candidate.profile.reason,
        "shape_info": shape_info,
        "dtype_info": dtype_info,
        "calling_convention": calling_convention,
        "device": ctx.device,
    }
    (op_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    # --- Optionally try FX extraction ---
    fx_graph: str | None = None
    try:
        from autotriton.extractor.fx_extractor import try_fx_extract

        fx_graph = try_fx_extract(target_module, op_name)
        if fx_graph:
            (op_dir / "fx_graph.txt").write_text(fx_graph)
    except Exception:
        pass

    return ExtractedOp(
        op_name=op_name,
        reference_source=reference_source,
        input_fixtures_path=op_dir / "inputs.pt",
        expected_output_path=op_dir / "expected_output.pt",
        calling_convention=calling_convention,
        shape_info=shape_info,
        dtype_info=dtype_info,
        meta=meta,
        op_dir=op_dir,
    )


def _find_submodule(
    root: torch.nn.Module,
    op_name: str,
) -> tuple[torch.nn.Module | None, str]:
    """Walk named_modules() to find a submodule whose name best matches *op_name*."""
    # Normalize the op name for matching.
    op_lower = op_name.lower().replace("::", ".").replace("/", ".")

    best: torch.nn.Module | None = None
    best_name = ""
    best_score = -1

    for name, mod in root.named_modules():
        if not name:
            continue
        # Score by how much of the op name this module name covers.
        mod_lower = name.lower()
        cls_lower = type(mod).__name__.lower()

        score = 0
        if mod_lower in op_lower or cls_lower in op_lower:
            score = len(mod_lower) + len(cls_lower)
        elif op_lower in mod_lower or op_lower in cls_lower:
            score = len(op_lower)

        if score > best_score:
            best_score = score
            best = mod
            best_name = name

    return best, best_name


def _extract_source(module: torch.nn.Module) -> str:
    """Try to get the source code of a module's class."""
    try:
        return inspect.getsource(type(module))
    except (OSError, TypeError):
        # Fallback: return a stub with the class structure.
        cls = type(module)
        lines = [f"class {cls.__name__}(torch.nn.Module):"]
        lines.append(f"    # Source code not available via inspect.")
        lines.append(f"    # Module type: {cls.__module__}.{cls.__qualname__}")
        if hasattr(module, "forward"):
            try:
                sig = inspect.signature(module.forward)
                lines.append(f"    def forward{sig}: ...")
            except (ValueError, TypeError):
                lines.append(f"    def forward(self, *args, **kwargs): ...")
        return "\n".join(lines)


def _infer_calling_convention(module: torch.nn.Module, entrypoint: str) -> str:
    """Build a calling convention string from the forward signature."""
    fn = getattr(module, entrypoint, None) or getattr(module, "forward", None)
    if fn is None:
        return "forward(*args, **kwargs)"
    try:
        sig = inspect.signature(fn)
        params = []
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            if param.default is inspect.Parameter.empty:
                params.append(name)
            else:
                params.append(f"{name}={param.default!r}")
        return f"{entrypoint}({', '.join(params)})"
    except (ValueError, TypeError):
        return f"{entrypoint}(*args, **kwargs)"


def _flatten_tensors(x: Any) -> list[torch.Tensor]:
    """Recursively extract all tensors from a nested structure."""
    tensors: list[torch.Tensor] = []
    if isinstance(x, torch.Tensor):
        tensors.append(x)
    elif isinstance(x, (tuple, list)):
        for item in x:
            tensors.extend(_flatten_tensors(item))
    elif isinstance(x, dict):
        for v in x.values():
            tensors.extend(_flatten_tensors(v))
    return tensors


def _sanitize_name(name: str) -> str:
    """Turn a profiler op name into a filesystem-safe directory name."""
    safe = name.replace("::", "_").replace("/", "_").replace(" ", "_")
    safe = "".join(c for c in safe if c.isalnum() or c in ("_", "-", "."))
    return safe[:80] or "unknown_op"
