"""NanoLlama: A deliberately unoptimized ~10M param Llama-style model.

Every operation uses the naive/slow approach so that AutoTriton's optimization
pipeline has clear targets to improve.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import NanoLlamaConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (naive implementation).

    Deliberately avoids torch.nn.functional.rms_norm or any fused variant.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        # Cast to float32 for numerical stability (slow: extra cast)
        x_float = x.float()
        # Compute variance manually (slow: pow then mean, not fused)
        variance = x_float.pow(2).mean(-1, keepdim=True)
        # Normalize
        x_normed = x_float * torch.rsqrt(variance + self.eps)
        # Cast back and scale by learned weight
        return self.weight * x_normed.to(self.weight.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (naive element-pair implementation).

    Deliberately applies cos/sin to explicit pairs of elements instead of using
    the efficient complex-number or rotate_half trick.
    """

    def __init__(self, dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len

        # Precompute frequency bands: shape (dim // 2,)
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Precompute cos/sin tables: shape (max_seq_len, dim // 2)
        positions = torch.arange(max_seq_len).float()
        freqs = torch.outer(positions, inv_freq)  # (seq, dim//2)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, x: Tensor, seq_len: int) -> tuple[Tensor, Tensor]:
        """Return (cos, sin) tables sliced to seq_len."""
        return (
            self.cos_cached[:seq_len].to(x.dtype),
            self.sin_cached[:seq_len].to(x.dtype),
        )


def apply_rotary_emb_naive(
    x: Tensor, cos: Tensor, sin: Tensor
) -> Tensor:
    """Apply rotary embeddings to x by explicitly rotating pairs of elements.

    x: (batch, n_heads, seq_len, head_dim)
    cos, sin: (seq_len, head_dim // 2)

    Deliberately slow: slices individual even/odd pairs in a Python loop.
    """
    batch, n_heads, seq_len, head_dim = x.shape
    half = head_dim // 2

    # Reshape cos/sin for broadcasting: (1, 1, seq_len, half)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    # Split into even and odd indexed elements (slow: explicit slicing)
    x_even = x[..., 0::2]  # (batch, n_heads, seq, half)
    x_odd = x[..., 1::2]   # (batch, n_heads, seq, half)

    # Apply rotation as explicit cos/sin multiplications on pairs
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos

    # Interleave back (slow: stack + reshape instead of in-place)
    out = torch.stack([out_even, out_odd], dim=-1)  # (..., half, 2)
    return out.reshape(batch, n_heads, seq_len, head_dim)


class Attention(nn.Module):
    """Multi-head attention with explicit matmul + softmax + matmul.

    Deliberately avoids F.scaled_dot_product_attention and any flash/memory-
    efficient kernel.
    """

    def __init__(self, config: NanoLlamaConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.dim // config.n_heads

        # Separate linear projections (not fused QKV)
        self.wq = nn.Linear(config.dim, config.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_heads * self.head_dim, config.dim, bias=False)

        self.rotary_emb = RotaryEmbedding(
            self.head_dim, config.max_seq_len, config.rope_theta
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, _ = x.shape

        # Project Q, K, V separately (slow: three separate matmuls)
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)

        # Reshape to (batch, n_heads, seq_len, head_dim)
        q = q.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Apply rotary embeddings (naive pair-wise)
        cos, sin = self.rotary_emb(q, seq_len)
        q = apply_rotary_emb_naive(q, cos, sin)
        k = apply_rotary_emb_naive(k, cos, sin)

        # Compute attention scores via explicit matmul (slow: materializes full NxN)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Build and apply causal mask manually (slow: creates mask every call)
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=scores.dtype),
            diagonal=1,
        )
        scores = scores + mask

        # Softmax (not fused with matmul)
        attn = torch.softmax(scores, dim=-1)

        # Weighted sum via explicit matmul
        output = torch.matmul(attn, v)

        # Reshape and project output
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.wo(output)


class FeedForward(nn.Module):
    """SwiGLU feed-forward network with three separate operations.

    Deliberately does NOT fuse the gate activation with the up-projection.
    """

    def __init__(self, config: NanoLlamaConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.dim, config.hidden_dim, bias=False)  # gate proj
        self.w2 = nn.Linear(config.hidden_dim, config.dim, bias=False)  # down proj
        self.w3 = nn.Linear(config.dim, config.hidden_dim, bias=False)  # up proj

    def forward(self, x: Tensor) -> Tensor:
        # Three separate operations (slow: not fused)
        gate = self.w1(x)
        up = self.w3(x)
        gate = F.silu(gate)   # separate silu call
        out = gate * up       # separate elementwise multiply
        return self.w2(out)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: RMSNorm -> Attention -> residual -> RMSNorm -> FFN -> residual."""

    def __init__(self, config: NanoLlamaConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.dim, config.norm_eps)
        self.attention = Attention(config)
        self.ffn_norm = RMSNorm(config.dim, config.norm_eps)
        self.feed_forward = FeedForward(config)

    def forward(self, x: Tensor) -> Tensor:
        # Pre-norm attention with residual
        h = x + self.attention(self.attention_norm(x))
        # Pre-norm FFN with residual
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


class NanoLlama(nn.Module):
    """A deliberately unoptimized ~10M parameter Llama-style language model.

    Designed as the primary test case for AutoTriton's optimization pipeline.
    Every component uses naive implementations that the optimizer can improve.
    """

    def __init__(self, config: Optional[NanoLlamaConfig] = None) -> None:
        super().__init__()
        if config is None:
            config = NanoLlamaConfig()
        self.config = config

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.dim, config.norm_eps)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)

        # Weight tying: share embedding and output projection weights
        self.output.weight = self.tok_embeddings.weight

    def forward(self, input_ids: Tensor) -> Tensor:
        """Run forward pass and return logits.

        Args:
            input_ids: Integer token IDs, shape (batch_size, seq_len).

        Returns:
            Logits of shape (batch_size, seq_len, vocab_size).
        """
        x = self.tok_embeddings(input_ids)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        logits = self.output(x)
        return logits
