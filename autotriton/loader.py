"""Stage 1: Module Loader -- dynamically import a PyTorch module and prepare inputs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch

from autotriton.gpu_info import get_device_info
from autotriton.types import ModuleContext

# Map dtype string names to torch dtypes.
DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
}


def _import_module_from_path(file_path: str, module_name: str | None = None):
    """Import a Python module from a filesystem path.

    If the module lives inside a package (sibling ``__init__.py`` exists),
    the parent directory is added to ``sys.path`` and the module is imported
    as ``package.module`` so that relative imports work.
    """
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Module file not found: {path}")
    if not path.suffix == ".py":
        raise ValueError(f"Expected a .py file, got: {path}")

    # Check if this file is inside a package (has __init__.py sibling).
    parent = path.parent
    init_file = parent / "__init__.py"
    if init_file.exists():
        # Import as package.module so relative imports work.
        pkg_name = parent.name
        pkg_parent = str(parent.parent)
        if pkg_parent not in sys.path:
            sys.path.insert(0, pkg_parent)
        import importlib

        full_name = f"{pkg_name}.{path.stem}"
        if full_name in sys.modules:
            return sys.modules[full_name]
        return importlib.import_module(full_name)

    # Standalone file -- import directly.
    name = module_name or path.stem
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec from {path}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _resolve_dtype(dtype: str) -> torch.dtype:
    """Convert a dtype string to a torch.dtype."""
    if dtype in DTYPE_MAP:
        return DTYPE_MAP[dtype]
    # Try torch attribute lookup as fallback.
    td = getattr(torch, dtype, None)
    if isinstance(td, torch.dtype):
        return td
    raise ValueError(
        f"Unknown dtype '{dtype}'. Supported: {list(DTYPE_MAP.keys())}"
    )


def _default_example_inputs(
    device: str, dtype: torch.dtype, batch: int = 2, seq_len: int = 128, dim: int = 256
) -> list[torch.Tensor]:
    """Create a simple default input tensor when no example is provided."""
    return [torch.randn(batch, seq_len, dim, device=device, dtype=dtype)]


def load_module(
    module_path: str,
    class_name: str,
    entrypoint: str = "forward",
    example_input_path: str | None = None,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
) -> ModuleContext:
    """Load a PyTorch module, prepare inputs, run one forward pass, and return a ModuleContext.

    Parameters
    ----------
    module_path:
        Path to the Python file containing the nn.Module.
    class_name:
        Name of the nn.Module class inside that file.
    entrypoint:
        Method name to call (default ``"forward"``).
    example_input_path:
        Optional path to a Python file that defines ``get_example_inputs()``.
        That function should return ``(args: tuple, kwargs: dict)`` or just a
        tuple/list of tensors (in which case kwargs defaults to ``{}``).
    device:
        Target device string, e.g. ``"cuda:0"`` or ``"cpu"``.
    dtype:
        Target dtype string, e.g. ``"bfloat16"``.
    """
    torch_dtype = _resolve_dtype(dtype)

    # Resolve device -- fall back to CPU when CUDA is unavailable.
    if "cuda" in device and not torch.cuda.is_available():
        print(
            f"[autotriton] CUDA not available, falling back to CPU "
            f"(requested {device})"
        )
        device = "cpu"

    # --- Import the target module and class ---
    user_mod = _import_module_from_path(module_path)
    cls = getattr(user_mod, class_name, None)
    if cls is None:
        available = [
            n for n in dir(user_mod) if not n.startswith("_")
        ]
        raise AttributeError(
            f"Class '{class_name}' not found in {module_path}. "
            f"Available names: {available}"
        )

    # --- Instantiate and move to device/dtype ---
    try:
        instance = cls()
    except TypeError as exc:
        raise TypeError(
            f"Could not instantiate {class_name}() with no arguments. "
            f"Provide a factory via example_input_path or fix the constructor. "
            f"Original error: {exc}"
        ) from exc

    instance = instance.to(device=device, dtype=torch_dtype)
    instance.eval()

    # --- Prepare inputs ---
    example_inputs: list[Any] = []
    example_kwargs: dict[str, Any] = {}

    if example_input_path:
        input_mod = _import_module_from_path(example_input_path, "autotriton_example_inputs")
        get_fn = getattr(input_mod, "get_example_inputs", None)
        if get_fn is None:
            raise AttributeError(
                f"example_input file {example_input_path} must define "
                f"get_example_inputs()"
            )
        result = get_fn()
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
            example_inputs = list(result[0])
            example_kwargs = result[1]
        elif isinstance(result, (tuple, list)):
            example_inputs = list(result)
        else:
            example_inputs = [result]
    else:
        example_inputs = _default_example_inputs(device, torch_dtype)

    # Move input tensors to the correct device/dtype.
    moved: list[Any] = []
    for inp in example_inputs:
        if isinstance(inp, torch.Tensor):
            t = inp.to(device=device)
            if t.is_floating_point():
                t = t.to(dtype=torch_dtype)
            moved.append(t)
        else:
            moved.append(inp)
    example_inputs = moved

    moved_kwargs: dict[str, Any] = {}
    for k, v in example_kwargs.items():
        if isinstance(v, torch.Tensor):
            t = v.to(device=device)
            if t.is_floating_point():
                t = t.to(dtype=torch_dtype)
            moved_kwargs[k] = t
        else:
            moved_kwargs[k] = v
    example_kwargs = moved_kwargs

    # --- Validate: run one forward pass ---
    fn = getattr(instance, entrypoint, None)
    if fn is None:
        raise AttributeError(
            f"Module {class_name} has no method '{entrypoint}'"
        )
    try:
        with torch.no_grad():
            fn(*example_inputs, **example_kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Forward pass failed for {class_name}.{entrypoint}(). "
            f"Error: {exc}"
        ) from exc

    # --- Collect metadata ---
    device_info = get_device_info(device)
    device_info["module_parameters"] = sum(p.numel() for p in instance.parameters())
    device_info["module_buffers"] = sum(b.numel() for b in instance.buffers())

    ctx = ModuleContext(
        module_path=str(Path(module_path).resolve()),
        class_name=class_name,
        entrypoint=entrypoint,
        example_inputs=example_inputs,
        example_kwargs=example_kwargs,
        device=device,
        dtype=dtype,
        metadata=device_info,
    )
    # Stash the live instance for later stages.
    ctx.metadata["_module_instance"] = instance
    return ctx
