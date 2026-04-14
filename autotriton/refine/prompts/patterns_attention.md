# Attention Kernel Patterns

## Overview

Self-attention is compute-bound for large sequence lengths and memory-bound for short sequences. The key insight from FlashAttention is to tile the computation to keep intermediate attention matrices in SRAM rather than writing them to HBM.

## Standard Attention (Naive)

For reference, standard attention computes:
```
Q, K, V: [batch, heads, seq_len, head_dim]
S = Q @ K^T / sqrt(d)     # [batch, heads, seq_len, seq_len]
P = softmax(S, dim=-1)
O = P @ V                  # [batch, heads, seq_len, head_dim]
```

This materializes the full S matrix in HBM, which is O(seq_len^2) memory.

## Tiled Flash-Style Attention

### Core Algorithm
The flash attention approach processes K and V in tiles, maintaining a running softmax:

```python
import triton
import triton.language as tl

@triton.jit
def flash_attention_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    stride_qb, stride_qh, stride_qm, stride_qk,
    stride_kb, stride_kh, stride_kn, stride_kk,
    stride_vb, stride_vh, stride_vn, stride_vk,
    stride_ob, stride_oh, stride_om, stride_ok,
    seq_len, head_dim,
    scale,  # 1/sqrt(head_dim)
    BLOCK_M: tl.constexpr,  # tile size for queries
    BLOCK_N: tl.constexpr,  # tile size for keys/values
    BLOCK_K: tl.constexpr,  # head_dim tile (often == head_dim)
):
    pid_m = tl.program_id(0)  # query tile index
    pid_bh = tl.program_id(1)  # batch * num_heads

    # Decompose pid_bh into batch and head indices
    # (depends on layout)

    # Load Q tile: [BLOCK_M, BLOCK_K]
    q_offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    q_offsets_k = tl.arange(0, BLOCK_K)
    q_ptrs = Q_ptr + pid_bh * stride_qh + q_offsets_m[:, None] * stride_qm + q_offsets_k[None, :] * stride_qk
    q_mask = q_offsets_m[:, None] < seq_len
    q = tl.load(q_ptrs, mask=q_mask, other=0.0).to(tl.float32)

    # Running softmax state
    m_i = tl.full([BLOCK_M], float('-inf'), dtype=tl.float32)  # row max
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)                # row sum of exp
    o_i = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)       # output accumulator

    # Loop over K/V tiles
    for start_n in range(0, seq_len, BLOCK_N):
        k_offsets_n = start_n + tl.arange(0, BLOCK_N)
        k_mask = k_offsets_n[None, :] < seq_len

        # Load K tile: [BLOCK_K, BLOCK_N] (transposed)
        k_ptrs = K_ptr + pid_bh * stride_kh + k_offsets_n[None, :] * stride_kn + q_offsets_k[:, None] * stride_kk
        k = tl.load(k_ptrs, mask=k_mask, other=0.0).to(tl.float32)

        # S = Q @ K^T, scaled: [BLOCK_M, BLOCK_N]
        s = tl.dot(q, k) * scale
        # Mask out-of-bounds positions
        s = tl.where(q_offsets_m[:, None] < seq_len, s, float('-inf'))
        s = tl.where(k_offsets_n[None, :] < seq_len, s, float('-inf'))

        # Online softmax update
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        o_i = o_i * alpha[:, None]

        # Load V tile: [BLOCK_N, BLOCK_K]
        v_ptrs = V_ptr + pid_bh * stride_vh + k_offsets_n[:, None] * stride_vn + q_offsets_k[None, :] * stride_vk
        v_mask = k_offsets_n[:, None] < seq_len
        v = tl.load(v_ptrs, mask=v_mask, other=0.0).to(tl.float32)

        # Accumulate: O += P @ V
        o_i += tl.dot(p.to(tl.float16), v.to(tl.float16)).to(tl.float32)
        m_i = m_new

    # Final normalization
    o_i = o_i / l_i[:, None]

    # Store output
    out_ptrs = Out_ptr + pid_bh * stride_oh + q_offsets_m[:, None] * stride_om + q_offsets_k[None, :] * stride_ok
    out_mask = q_offsets_m[:, None] < seq_len
    tl.store(out_ptrs, o_i.to(tl.float16), mask=out_mask)
```

### Key Details

1. **Online Softmax**: The running max `m_i` and sum `l_i` track the softmax normalization without materializing the full attention matrix. The rescaling factor `alpha = exp(m_old - m_new)` adjusts previous accumulations when a new max is found.

2. **Grid**: `(cdiv(seq_len, BLOCK_M), batch * num_heads)` -- one program per query tile per batch-head pair.

3. **Block Sizes**: Typical choices:
   - BLOCK_M = 64-128 (query tiles)
   - BLOCK_N = 64-128 (key/value tiles)
   - BLOCK_K = head_dim (often 64 or 128, fits in registers)

## Causal Masking

For autoregressive (causal) attention, apply a causal mask so that position i cannot attend to position j > i:

```python
# Inside the K/V tile loop:
causal_mask = q_offsets_m[:, None] >= k_offsets_n[None, :]
s = tl.where(causal_mask, s, float('-inf'))
```

**Optimization**: Skip entire K/V tiles where all positions are masked:
```python
# Only iterate up to the relevant K/V tiles for this query block
kv_upper = min(seq_len, (pid_m + 1) * BLOCK_M)
for start_n in range(0, kv_upper, BLOCK_N):
    ...
```

This halves the computation for causal attention.

## Multi-Query Attention (MQA) and Grouped-Query Attention (GQA)

In MQA, all query heads share one K/V head. In GQA, groups of query heads share one K/V head.

```python
# Decompose batch-head index
pid_bh = tl.program_id(1)
batch_idx = pid_bh // num_q_heads
q_head_idx = pid_bh % num_q_heads
kv_head_idx = q_head_idx // num_q_heads_per_kv_group

# Use kv_head_idx to index into K and V
k_base = K_ptr + batch_idx * stride_kb + kv_head_idx * stride_kh
v_base = V_ptr + batch_idx * stride_vb + kv_head_idx * stride_vh
```

## Autotune Configs for Attention

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_stages=2, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64}, num_stages=3, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128}, num_stages=2, num_warps=8),
    ],
    key=['seq_len', 'head_dim'],
)
```

## Wrapper Pattern

```python
def flash_attention_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
) -> torch.Tensor:
    batch, num_heads, seq_len, head_dim = q.shape
    output = torch.empty_like(q)
    scale = head_dim ** -0.5

    grid = (triton.cdiv(seq_len, BLOCK_M), batch * num_heads)
    flash_attention_kernel[grid](
        q, k, v, output,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        seq_len, head_dim, scale,
    )
    return output
```

## Performance Checklist
- [ ] Online softmax with running max and sum (never materialize full attention matrix)
- [ ] FP32 accumulation for softmax and output accumulator
- [ ] Causal mask: skip tiles that are fully masked
- [ ] Pass all strides as kernel arguments
- [ ] BLOCK_K should match or tile the head dimension
- [ ] GQA: correctly map query heads to KV heads
- [ ] Scale factor: 1/sqrt(head_dim) applied to S before softmax
- [ ] Output dtype matches input dtype
