"""Example inputs for the NanoLlama model."""

from __future__ import annotations

import torch
from torch import Tensor

from .config import NanoLlamaConfig


def get_example_inputs(
    device: str = "cpu", dtype: torch.dtype = torch.bfloat16
) -> tuple[Tensor]:
    """Return example inputs for NanoLlama.

    Tensors are created on CPU by default; the loader will move them
    to the target device.

    Args:
        device: Device to place tensors on.
        dtype: Data type (used for the model, not input_ids which are always long).

    Returns:
        Tuple of (input_ids,) with shape (batch_size, seq_len).
    """
    config = NanoLlamaConfig()
    batch_size = 2
    seq_len = config.max_seq_len
    input_ids = torch.randint(
        0, config.vocab_size, (batch_size, seq_len), device=device
    )
    return (input_ids,)
