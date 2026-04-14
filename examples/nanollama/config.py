from dataclasses import dataclass


@dataclass
class NanoLlamaConfig:
    """Configuration for the NanoLlama model (~10M params)."""

    dim: int = 384
    n_heads: int = 6
    n_kv_heads: int = 6  # no GQA in nano version
    n_layers: int = 6
    vocab_size: int = 1000
    max_seq_len: int = 128
    hidden_dim: int = 896  # ~2.3x dim, SwiGLU convention
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
