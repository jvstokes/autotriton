# Elementwise and Activation Kernel Patterns

## Overview

Elementwise operations (activations, fused add/multiply, type casts) are purely memory-bandwidth-bound. The kernel does minimal compute per element, so optimization focuses on maximizing memory throughput: large block sizes, vectorized loads, and fusing adjacent elementwise ops into a single kernel pass.

## Basic Elementwise Pattern

```python
import triton
import triton.language as tl

@triton.jit
def elementwise_kernel(
    X_ptr, Out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)
    result = _activation(x)
    tl.store(Out_ptr + offsets, result, mask=mask)
```

## Activation Functions

### GELU (Gaussian Error Linear Unit)

Two common approximations:

**Tanh approximation** (used by PyTorch `gelu(approximate='tanh')`):
```python
@triton.jit
def _gelu_tanh(x):
    # GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654  # sqrt(2/pi)
    x_f32 = x.to(tl.float32)
    inner = c * (x_f32 + 0.044715 * x_f32 * x_f32 * x_f32)
    # tanh via: 1 - 2 / (1 + exp(2*inner))
    tanh_val = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * inner))
    return (0.5 * x_f32 * (1.0 + tanh_val)).to(x.dtype)
```

**Exact GELU** (erf-based):
```python
@triton.jit
def _gelu_exact(x):
    # GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    x_f32 = x.to(tl.float32)
    # Triton does not have tl.erf, so use the sigmoid approximation:
    # erf(x/sqrt(2)) ~ 2*sigmoid(1.702*x) - 1
    return (x_f32 * tl.sigmoid(1.702 * x_f32)).to(x.dtype)
```

### SiLU (Swish)

```python
@triton.jit
def _silu(x):
    x_f32 = x.to(tl.float32)
    return (x_f32 * tl.sigmoid(x_f32)).to(x.dtype)
```

### SwiGLU (Gated Linear Unit with SiLU)

SwiGLU takes two inputs and computes: `output = silu(gate) * up`

```python
@triton.jit
def swiglu_kernel(
    Gate_ptr, Up_ptr, Out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(Gate_ptr + offsets, mask=mask).to(tl.float32)
    up = tl.load(Up_ptr + offsets, mask=mask).to(tl.float32)

    activated = gate * tl.sigmoid(gate)  # silu(gate)
    result = activated * up

    tl.store(Out_ptr + offsets, result.to(tl.float16), mask=mask)
```

**Fused variant**: When gate and up are packed as a single tensor of shape `[batch, 2*hidden]`:
```python
@triton.jit
def swiglu_fused_kernel(
    X_ptr, Out_ptr,
    stride_row, hidden,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = X_ptr + row * stride_row

    for off in range(0, hidden, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < hidden
        gate = tl.load(x_base + cols, mask=mask).to(tl.float32)
        up = tl.load(x_base + hidden + cols, mask=mask).to(tl.float32)
        result = gate * tl.sigmoid(gate) * up
        tl.store(Out_ptr + row * hidden + cols, result.to(tl.float16), mask=mask)
```

## Fused Elementwise Patterns

### Fused Add + Activation
Combining residual add with activation eliminates a memory round-trip:

```python
@triton.jit
def fused_add_gelu_kernel(
    X_ptr, Residual_ptr, Out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask).to(tl.float32)
    r = tl.load(Residual_ptr + offsets, mask=mask).to(tl.float32)
    combined = x + r
    result = combined * tl.sigmoid(1.702 * combined)  # approx GELU

    tl.store(Out_ptr + offsets, result.to(tl.float16), mask=mask)
```

### Fused Multiply + Add (FMA)
```python
@triton.jit
def fma_kernel(X_ptr, Scale_ptr, Bias_ptr, Out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask).to(tl.float32)
    s = tl.load(Scale_ptr + offsets, mask=mask).to(tl.float32)
    b = tl.load(Bias_ptr + offsets, mask=mask).to(tl.float32)
    tl.store(Out_ptr + offsets, (x * s + b).to(tl.float16), mask=mask)
```

## Softmax Pattern

Softmax is a reduction followed by elementwise division. For row-wise softmax on a 2D tensor:

```python
@triton.jit
def softmax_kernel(
    X_ptr, Out_ptr,
    stride_row, N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = X_ptr + row * stride_row
    out_base = Out_ptr + row * stride_row

    # Pass 1: find row max (for numerical stability)
    row_max = tl.full([BLOCK_SIZE], float('-inf'), dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_base + cols, mask=mask, other=float('-inf')).to(tl.float32)
        row_max = tl.maximum(row_max, x)
    row_max = tl.max(row_max, axis=0)

    # Pass 2: compute exp(x - max) and sum
    row_sum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_base + cols, mask=mask, other=float('-inf')).to(tl.float32)
        ex = tl.exp(x - row_max)
        row_sum += tl.where(mask, ex, 0.0)
    row_sum = tl.sum(row_sum, axis=0)

    # Pass 3: normalize and store
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_base + cols, mask=mask, other=float('-inf')).to(tl.float32)
        result = tl.exp(x - row_max) / row_sum
        tl.store(out_base + cols, result.to(tl.float16), mask=mask)
```

**Online softmax** (single pass for max and sum) can reduce this to 2 passes instead of 3 using the same technique as flash attention.

## Vectorized Loads

For maximum memory throughput, ensure coalesced access and use large block sizes:

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 2048}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 4096}, num_warps=8),
        triton.Config({'BLOCK_SIZE': 8192}, num_warps=8),
    ],
    key=['n_elements'],
)
```

Larger BLOCK_SIZE means fewer programs and less launch overhead, but also means fewer programs to fill the GPU. For very large tensors, BLOCK_SIZE=1024-4096 is typical.

## Wrapper Pattern

```python
def activation_wrapper(x: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(x)
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    activation_kernel[grid](x, output, n_elements)
    return output
```

## Performance Checklist
- [ ] FP32 intermediate computation for numerical stability
- [ ] Cast back to input dtype before store
- [ ] Large BLOCK_SIZE for bandwidth-bound ops (1024+)
- [ ] Boundary masking for non-divisible tensor sizes
- [ ] Fuse adjacent elementwise ops when possible (add+activation, scale+bias)
- [ ] For softmax: FP32 accumulation, subtract max for stability
- [ ] Grid = (cdiv(n_elements, BLOCK_SIZE),) for 1D or (num_rows,) for row-wise ops
