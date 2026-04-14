# Matrix Multiplication Kernel Patterns

## Overview

Matrix multiplication (GEMM) is compute-bound for large matrices and benefits heavily from tensor core utilization. The canonical Triton GEMM uses a 2D tiling strategy with cooperative fetching from global memory into shared memory (managed automatically by Triton's compiler).

## Standard Tiled GEMM

Computes `C = A @ B` where A is [M, K] and B is [K, N].

```python
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # Program ID with L2-friendly grouping
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # Swizzle for L2 cache locality
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Pointers to first tiles of A and B
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # Accumulator in FP32
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    # Main loop over K dimension
    for k in range(0, K, BLOCK_K):
        a_mask = (offs_m[:, None] < M) & ((k + offs_k[None, :]) < K)
        b_mask = ((k + offs_k[:, None]) < K) & (offs_n[None, :] < N)

        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)

        acc += tl.dot(a, b)

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Cast and store
    c = acc.to(tl.float16)
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)
```

### Key Optimization: L2 Cache Swizzling (GROUP_SIZE_M)

The `GROUP_SIZE_M` parameter groups adjacent output tile rows together so that they share the same B tile columns in L2 cache. Without this, programs at distant row indices would evict each other's B tiles.

## Linear Layer (GEMM + Bias)

Fuse bias addition into the GEMM store:

```python
# After accumulation loop:
if HAS_BIAS:
    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc += bias[None, :]
```

Use a `tl.constexpr` flag `HAS_BIAS` so the compiler can eliminate the branch entirely when bias is not present.

## Split-K Parallelism

For tall-skinny matrices (large K, small M or N), the standard GEMM underutilizes the GPU because there are not enough output tiles. Split-K divides the K dimension among multiple programs that each compute a partial sum, then a second kernel reduces them.

```python
@triton.jit
def matmul_splitk_kernel(
    A_ptr, B_ptr, Partial_ptr,
    M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn,
    stride_pm, stride_pn, stride_pk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)  # split-K index

    # Each program computes K // SPLIT_K elements
    k_start = pid_k * tl.cdiv(K, SPLIT_K)
    k_end = min(k_start + tl.cdiv(K, SPLIT_K), K)

    # ... standard GEMM loop from k_start to k_end ...

    # Store partial result
    partial_ptrs = Partial_ptr + pid_k * stride_pk + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn
    tl.store(partial_ptrs, acc.to(tl.float32), mask=mask)


@triton.jit
def reduce_splitk_kernel(Partial_ptr, C_ptr, M, N, SPLIT_K, ...):
    # Sum partials along the split-K dimension
    ...
```

**When to use Split-K**: When `cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N) < num_SMs` (the GPU is underutilized).

## Tensor Core Alignment

For maximum tensor core utilization:
- BLOCK_M, BLOCK_N should be multiples of 16 (ideally 64 or 128)
- BLOCK_K should be a multiple of 16 for FP16/BF16, or 32 for FP8
- Use `tl.dot(a, b)` which maps to `mma` instructions automatically

## Wrapper Pattern

```python
def matmul_wrapper(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.dim() == 2 and b.dim() == 2
    M, K = a.shape
    K2, N = b.shape
    assert K == K2

    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    grid = lambda meta: (
        triton.cdiv(M, meta['BLOCK_M']) * triton.cdiv(N, meta['BLOCK_N']),
    )
    matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
    )
    return c
```

## Batched GEMM

For batched matrix multiply `C[b] = A[b] @ B[b]`, add a batch dimension to the grid:

```python
grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), batch_size)
# In kernel:
pid_batch = tl.program_id(1)
a_base = A_ptr + pid_batch * stride_ab
b_base = B_ptr + pid_batch * stride_bb
c_base = C_ptr + pid_batch * stride_cb
```

## Autotune Configs by GPU

### H100
```python
configs=[
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
    triton.Config({'BLOCK_M': 256, 'BLOCK_N': 128, 'BLOCK_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
]
```

### A100
```python
configs=[
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
]
```

## Performance Checklist
- [ ] FP32 accumulator for dot product
- [ ] L2 swizzle via GROUP_SIZE_M
- [ ] Boundary masking on all three dimensions (M, N, K)
- [ ] Stride arguments (do not assume contiguous)
- [ ] Tensor core-friendly block sizes (multiples of 16)
- [ ] Consider Split-K for undersized problems
- [ ] Fuse bias add when applicable
