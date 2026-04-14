"""Fixture utilities -- save, load, and generate test fixtures for extracted ops."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch

# Bytes per element for dtype strings.
_DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
}


def save_fixtures(inputs: tuple | list, output: Any, path: Path) -> None:
    """Save input tensors and expected output as ``.pt`` files.

    Parameters
    ----------
    inputs:
        Tuple or list of input tensors (may contain non-tensor items).
    output:
        The expected output (tensor, tuple of tensors, etc.).
    path:
        Directory to save into (must already exist).
    """
    path.mkdir(parents=True, exist_ok=True)

    # Detach tensors to avoid saving the computation graph.
    clean_inputs = _detach_recursive(inputs)
    clean_output = _detach_recursive(output)

    torch.save(clean_inputs, path / "inputs.pt")
    torch.save(clean_output, path / "expected_output.pt")


def load_fixtures(path: Path) -> tuple[Any, Any]:
    """Load fixtures previously saved by :func:`save_fixtures`.

    Returns
    -------
    ``(inputs, expected_output)`` -- the raw objects as saved by ``torch.save``.
    """
    inputs_path = path / "inputs.pt"
    output_path = path / "expected_output.pt"

    if not inputs_path.exists():
        raise FileNotFoundError(f"Inputs fixture not found: {inputs_path}")
    if not output_path.exists():
        raise FileNotFoundError(f"Output fixture not found: {output_path}")

    inputs = torch.load(inputs_path, map_location="cpu", weights_only=False)
    output = torch.load(output_path, map_location="cpu", weights_only=False)
    return inputs, output


def generate_random_variants(
    shapes: dict[str, list[int]],
    dtypes: dict[str, str],
    n: int = 5,
) -> list[dict[str, torch.Tensor]]:
    """Generate *n* random input variants with the same structure but varied shapes.

    At least one variant uses non-power-of-two dimensions to stress-test
    alignment handling in generated kernels.

    Parameters
    ----------
    shapes:
        Mapping from tensor name (e.g. ``"input_0"``) to shape list.
    dtypes:
        Mapping from tensor name to dtype string.
    n:
        Number of variants to generate.

    Returns
    -------
    A list of dicts, each mapping tensor name to a random tensor.
    """
    variants: list[dict[str, torch.Tensor]] = []

    for i in range(n):
        variant: dict[str, torch.Tensor] = {}
        for name, base_shape in shapes.items():
            if not name.startswith("input"):
                continue

            dtype_str = dtypes.get(name, "float32")
            td = _DTYPE_MAP.get(dtype_str, torch.float32)

            new_shape = _vary_shape(base_shape, i, n)
            if td.is_floating_point:
                variant[name] = torch.randn(new_shape, dtype=td)
            else:
                variant[name] = torch.randint(0, 127, new_shape, dtype=td)

        variants.append(variant)

    return variants


def _vary_shape(base_shape: list[int], index: int, total: int) -> list[int]:
    """Create a shape variant. Guarantees at least one non-power-of-two variant."""
    if index == 0:
        # First variant: original shape.
        return list(base_shape)

    if index == 1:
        # Second variant: non-power-of-two dimensions.
        return [_make_non_pow2(d) for d in base_shape]

    # Remaining variants: randomly scale dimensions.
    result: list[int] = []
    for d in base_shape:
        factor = random.choice([0.5, 0.75, 1.0, 1.5, 2.0])
        new_d = max(1, int(d * factor))
        result.append(new_d)
    return result


def _make_non_pow2(d: int) -> int:
    """Turn a dimension into a nearby non-power-of-two value."""
    if d <= 1:
        return 3
    # If d is a power of 2, offset it.
    if d & (d - 1) == 0:
        return d + 1
    return d


def _detach_recursive(x: Any) -> Any:
    """Recursively detach tensors and move to CPU."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    elif isinstance(x, tuple):
        return tuple(_detach_recursive(item) for item in x)
    elif isinstance(x, list):
        return [_detach_recursive(item) for item in x]
    elif isinstance(x, dict):
        return {k: _detach_recursive(v) for k, v in x.items()}
    return x
