# Normalization Kernel Patterns

## Overview

Normalization operations (LayerNorm, RMSNorm, GroupNorm) are memory-bandwidth-bound for typical hidden dimensions (1024-8192). The key optimization is to fuse the entire normalization + optional affine scaling into a single kernel pass.

## RMSNorm Pattern

RMSNorm computes: `output = x * weight / sqrt(mean(x^2) + eps)`

### Single-Pass RMSNorm Kernel
```python
import triton
import triton.language as tl

@triton.jit
def rms_norm_kernel(
    X_ptr, W_ptr, Out_ptr,
    stride_x_row, stride_out_row,
    N,  # number of columns (hidden dimension)
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    x_row_ptr = X_ptr + row * stride_x_row
    out_row_ptr = Out_ptr + row * stride_out_row

    # Accumulate sum of squares in FP32
    sum_sq = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        sum_sq += x * x

    # Reduce across the block
    mean_sq = tl.sum(sum_sq, axis=0) / N
    rrms = 1.0 / tl.sqrt(mean_sq + eps)

    # Second pass: normalize and scale
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        result = x * rrms * w
        tl.store(out_row_ptr + cols, result.to(tl.float16), mask=mask)
```

### Key Optimization Points
- **One program per row**: Each program handles one row of the input (one normalization instance). Grid size = number of rows (batch * seq_len).
- **FP32 accumulation**: Always accumulate `sum_sq` in float32 even if inputs are float16/bfloat16. This is critical for numerical accuracy.
- **Loop over columns**: For hidden dimensions larger than BLOCK_SIZE, loop with masking on the last tile.
- **Fused scale**: Load the weight vector and multiply in the same pass as the normalization.

## LayerNorm Pattern

LayerNorm computes: `output = (x - mean) * weight / sqrt(var + eps) + bias`

### Two-Pass LayerNorm (Mean + Variance, then Normalize)
```python
@triton.jit
def layer_norm_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    stride_x_row, stride_out_row,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    x_row_ptr = X_ptr + row * stride_x_row
    out_row_ptr = Out_ptr + row * stride_out_row

    # Pass 1: compute mean
    _sum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        _sum += x
    mean = tl.sum(_sum, axis=0) / N

    # Pass 2: compute variance
    _var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        diff = x - mean
        _var += diff * diff
    var = tl.sum(_var, axis=0) / N
    inv_std = 1.0 / tl.sqrt(var + eps)

    # Pass 3: normalize, scale, shift
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        result = (x - mean) * inv_std * w + b
        tl.store(out_row_ptr + cols, result.to(tl.float16), mask=mask)
```

### Welford Online Single-Pass Variant
For large hidden dimensions, a Welford online algorithm can compute mean and variance in a single pass, reducing memory traffic:

```python
# Inside kernel: online mean and variance
mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
m2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
count = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

for off in range(0, N, BLOCK_SIZE):
    cols = off + tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    count += mask.to(tl.float32)
    delta = x - mean
    mean += tl.where(mask, delta / tl.maximum(count, 1.0), 0.0)
    delta2 = x - mean
    m2 += tl.where(mask, delta * delta2, 0.0)
```

## Fused Norm + Residual Add

A common pattern in transformers: `output = norm(x + residual)`. Fusing the residual addition eliminates one memory round-trip:

```python
@triton.jit
def fused_add_rms_norm_kernel(
    X_ptr, Residual_ptr, W_ptr, Out_ptr,
    stride_row, N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    # ... load x and residual, add them, then normalize
```

## Autotune Configs for Normalization

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 2048}, num_warps=8),
        triton.Config({'BLOCK_SIZE': 4096}, num_warps=8),
        triton.Config({'BLOCK_SIZE': 8192}, num_warps=16),
    ],
    key=['N'],
)
```

Choose BLOCK_SIZE based on hidden dimension N. For typical LLM sizes (4096-8192), a single tile often suffices. When N <= BLOCK_SIZE, the loop body executes only once, eliminating loop overhead.

## Performance Checklist
- [ ] FP32 accumulation for reduction (sum_sq, mean, variance)
- [ ] Proper masking for non-power-of-2 hidden dimensions
- [ ] Strides passed as arguments (do not assume contiguous)
- [ ] Output dtype matches input dtype (cast back after FP32 compute)
- [ ] Grid = (num_rows,) where num_rows = batch_size * seq_len
- [ ] Weight and bias loaded once per row (they are shared across rows)
