# AutoTriton: Design Spec

A CLI tool that takes poorly-optimized PyTorch code and automatically produces faster Triton kernels via a Claude-driven profiling -> refinement loop. This spec is written to be handed to a coding agent; it covers architecture, data flow, interfaces, and a concrete test plan.

## 1. Goals and non-goals

**Goals**
- Point `autotriton` at a Python file or module containing a PyTorch `nn.Module` and have it return a drop-in replacement with faster custom kernels.
- Automatically identify which ops are worth optimizing (profile-guided, not guess-based).
- Use Claude Opus 4.6 as the "kernel engineer in the loop" -- generating kernels, reading profiler output, and iterating.
- Guarantee numerical correctness at every step; never ship a faster-but-wrong kernel.
- Produce a final report with before/after numbers, the generated kernels, and the full iteration trace so users can audit what changed.

**Non-goals (v1)**
- Distributed training kernels (no NCCL, no tensor parallel fusion).
- Training-loop integration; v1 focuses on forward pass, with backward as a stretch goal.
- Exotic hardware (v1 targets H100 and B200; A100 as a fallback test target).
- Replacing cuBLAS for vanilla dense matmul -- we skip ops where we can't plausibly win.

## 2. High-level architecture

```
+-------------------------------------------------------------+
|                    autotriton CLI                            |
|  $ autotriton run model.py --module MyLlama --steps 10 |
+-----------------------------+-------------------------------+
                              |
        +---------------------+---------------------+
        |          Orchestrator (Python)             |
        |   - Manages the pipeline end-to-end        |
        |   - Owns run state, artifacts, logging     |
        +---------------------+---------------------+
                              |
     +-----------+-----------+-----------+------------+
     |           |           |           |            |
     v           v           v           v            v
+---------+ +---------+ +---------+ +----------+ +---------+
| Module  | | Profiler| | Op      | | Refine-  | | Report  |
| Loader  | | Module  | | Extract | | ment Loop| | Builder |
+---------+ +---------+ +---------+ +----+-----+ +---------+
                                         |
                          +--------------+--------------+
                          v              v              v
                    +----------+  +----------+  +------------+
                    | Claude   |  | Kernel   |  | Correctness|
                    | Client   |  | Runner   |  | Harness    |
                    |(Opus 4.6)|  |(sandbox) |  |            |
                    +----------+  +----------+  +------------+
```

Everything runs locally on the user's GPU machine except Claude API calls. No server component.

## 3. CLI surface

```bash
autotriton run <path> \
    --module ClassName           # which nn.Module to target
    --entrypoint forward         # method to trace (default: forward)
    --example-input examples.py  # provides get_example_inputs()
    --device cuda:0
    --dtype bfloat16
    --steps 10                   # max refinement iterations per op
    --top-k 3                    # how many ops to optimize
    --budget-minutes 60          # wall-clock cap
    --output ./autotriton_out
    --model claude-opus-4-6      # LLM model to use
    --resume <run_id>            # resume a killed run

autotriton profile <path> --module ClassName       # just the profiling step
```

Config can also come from `autotriton.toml` in the project root so users don't retype flags.

## 4. Pipeline stages

### Stage 1: Module loader

**Input:** a Python file path and a class/module name.

**Responsibilities:**
- Import the target module in a subprocess (so we don't pollute the orchestrator's interpreter).
- Instantiate it using a user-provided `get_example_inputs()` function or a sensible default (random tensors matching the module's signature).
- Move to the requested device and dtype.
- Record metadata: PyTorch version, CUDA version, GPU name, SM count, HBM bandwidth, Triton version.

**Output:** a pickled "model context" containing the instantiated module, example inputs, and metadata, saved to `./autotriton_out/<run_id>/context.pkl`.

### Stage 2: Profiler

**Input:** model context.

**Responsibilities:**
- Warm up (5 iterations), then run the entrypoint under `torch.profiler` with `record_shapes=True`, `with_stack=True`, `with_flops=True`.
- Also capture per-op HBM traffic estimates (from shapes and dtypes -- we compute this ourselves rather than relying on the profiler).
- Compute arithmetic intensity (FLOPs / bytes) for each op and compare against the GPU's ridge point. Ops below the ridge are fusion candidates; ops well above it and already hitting tensor cores get deprioritized.
- Optionally, if `ncu` is available on PATH, run a second pass with Nsight Compute on the top N kernels for real memory throughput numbers. This is best-effort -- many users won't have it.

**Output:** `profile.json` with a ranked list of ops:

```json
{
  "gpu": "NVIDIA H100 80GB HBM3",
  "ridge_point_flops_per_byte": 295,
  "total_ms": 42.1,
  "ops": [
    {
      "name": "LlamaAttention.forward",
      "file": "model.py",
      "line": 184,
      "self_cuda_ms": 12.8,
      "pct_of_total": 30.4,
      "input_shapes": [[2, 2048, 4096]],
      "dtype": "bfloat16",
      "estimated_flops": 1.1e11,
      "estimated_bytes": 4.3e8,
      "arithmetic_intensity": 255,
      "memory_bound": true,
      "candidate": true,
      "reason": "Below ridge point; multiple small kernels in sequence"
    }
  ]
}
```

### Stage 3: Op extractor

This is the trickiest stage and deserves care. We need to take a nominated op (say, `LlamaRMSNorm.forward`) and produce three artifacts:

1. **Reference implementation** -- the original PyTorch code, isolated and runnable.
2. **Shape/dtype fixtures** -- realistic inputs captured from a real forward pass.
3. **Calling convention** -- exactly which tensors go in and come out, in what order.

**How:**
- Use `torch.fx.symbolic_trace` when the module is traceable; fall back to hooks on `nn.Module.forward` when it isn't (Llama-style code with dynamic control flow usually needs hooks).
- Register a forward hook on the target submodule that records input tensors and output tensors on the first call, then raises to short-circuit the rest of the forward.
- Save captured inputs to disk as a `.pt` file. These become the correctness fixtures.
- Extract the source code of the target submodule using `inspect.getsource`, and write it into a standalone `reference.py` that imports only what's needed.

**Output per op:** a directory `ops/<op_name>/` containing `reference.py`, `inputs.pt`, `expected_output.pt`, and a `meta.json`.

### Stage 4: Refinement loop

This is where Claude Opus 4.6 comes in. For each candidate op (up to `--top-k`), we run up to `--steps` iterations of the following loop:

```
+----------------------------------------------------------+
|                    Refinement loop                       |
|                                                          |
|  iter 0: bootstrap                                       |
|    -> Claude generates initial Triton kernel from ref    |
|    -> verify correctness                                 |
|    -> benchmark vs reference                             |
|                                                          |
|  iter 1..N:                                              |
|    -> assemble context: kernel, bench, profile, history  |
|    -> Claude proposes revision + rationale               |
|    -> verify correctness (hard gate)                     |
|    -> benchmark                                          |
|    -> if faster: accept, update "best"                   |
|    -> if slower/equal: keep "best", Claude sees result   |
|    -> if broken: revert, Claude sees error               |
|                                                          |
|  stop when:                                              |
|    - steps exhausted                                     |
|    - speedup plateaus (< 2% gain over 3 iterations)      |
|    - roofline reached (>80% of peak bandwidth/flops)     |
|    - budget-minutes elapsed                              |
+----------------------------------------------------------+
```

**Context sent to Claude on each iteration:**
- The reference PyTorch implementation.
- The current best Triton kernel and its benchmark numbers.
- The previous attempt's kernel, benchmark, and correctness status (if different from best).
- Profiler output for the current best kernel -- specifically `triton.testing.do_bench` timings, computed TFLOP/s and GB/s, and percent of roofline achieved.
- GPU metadata (name, SM count, peak HBM bandwidth, peak BF16/FP8 TFLOP/s).
- A history summary of what's been tried and what failed/succeeded.
- When available: `ncu` section output for memory throughput, warp stalls, tensor core utilization.

**What Claude returns (enforced by structured output / tool use):**
- `kernel_code`: the full Triton kernel source.
- `wrapper_code`: the Python function that calls the kernel (handles strides, grid calculation, etc.).
- `rationale`: what they changed and why, in 2-4 sentences.
- `expected_impact`: a hypothesis like "should be ~1.3x faster, limited by HBM bandwidth on the K reduction."

This forces Claude to commit to a hypothesis that later iterations can see was right or wrong -- which improves the loop's decision-making over time.

**Prompting strategy:**
The system prompt primes Claude as a Triton/CUDA performance engineer and includes: the full Triton language reference snippets relevant to the op class, canonical patterns from FlashAttention and the Triton matmul tutorial, and common pitfalls (FP32 accumulation, boundary masking, autotune configs for H100/B200). We keep this prompt under ~8k tokens and load op-specific patterns (attention patterns vs. norm patterns vs. matmul patterns) conditionally.

### Stage 5: Kernel runner (sandbox)

Every kernel Claude produces must be compiled and executed in isolation -- we don't trust generated code to not segfault the orchestrator.

**Implementation:** spawn a subprocess per kernel evaluation with `multiprocessing` using the `spawn` start method. The subprocess:
1. Imports the kernel.
2. Loads the input fixtures.
3. Runs the correctness harness.
4. If correct, runs `triton.testing.do_bench` with warmup=25, rep=100.
5. Writes results to a JSON file and exits.

The orchestrator reads the JSON, times out the subprocess after 120s, and captures stderr on crash. This gives us clean isolation from CUDA context corruption, OOM, and infinite loops.

### Stage 6: Correctness harness

Three-layer test, run on every candidate kernel, in this order (fast checks first so we fail cheaply):

1. **Shape and dtype check.** Output shape and dtype must exactly match the reference. Fail fast.
2. **Numerical closeness on the captured fixture.**
   ```python
   torch.testing.assert_close(out_triton, out_ref, atol=atol, rtol=rtol)
   ```
   Tolerances scale with dtype: FP32 -> 1e-5/1e-4, BF16 -> 1e-2/1e-2, FP16 -> 1e-3/1e-3. Slightly looser for reductions over large K.
3. **Randomized stress test.** Generate 5 additional random inputs with varied shapes -- including at least one non-power-of-two shape to catch masking bugs -- and verify all pass. This is the check that catches "works on the fixture, breaks on anything else."

For ops with backward, add a fourth layer: FP64 `torch.autograd.gradcheck` on a small instance. v1 can skip backward; this is a flag.

If any layer fails, the kernel is rejected, the error (with the failing shape and max abs/rel diff) is fed back to Claude, and the loop continues with the previous best kernel unchanged.

### Stage 7: Report builder

At the end of a run, produce:
- **`report.html`** -- interactive report with per-op speedup charts, roofline plots (achieved vs peak), the reference and final kernel side-by-side with syntax highlighting, and the full iteration history with Claude's rationales.
- **`optimized_model.py`** -- a drop-in replacement module that monkey-patches the original model's ops with the new kernels via `torch.autograd.Function` wrappers.
- **`kernels/`** -- a directory of standalone Triton kernels with docstrings explaining what they do and which input shapes they've been validated on.
- **`summary.json`** -- machine-readable summary for CI integration.

## 5. Project layout

```
autotriton/
├── pyproject.toml
├── README.md
├── autotriton/
│   ├── __init__.py
│   ├── cli.py                    # click/typer entry point
│   ├── config.py                 # TOML + CLI merging
│   ├── orchestrator.py           # the top-level state machine
│   ├── loader.py                 # stage 1
│   ├── profiler/
│   │   ├── torch_profiler.py     # stage 2a
│   │   ├── ncu_profiler.py       # stage 2b (optional)
│   │   └── roofline.py           # arithmetic intensity analysis
│   ├── extractor/
│   │   ├── hook_extractor.py     # nn.Module hook path
│   │   ├── fx_extractor.py       # fx tracing path
│   │   └── fixtures.py           # capture and save input tensors
│   ├── refine/
│   │   ├── loop.py               # stage 4 main loop
│   │   ├── claude_client.py      # Anthropic API wrapper
│   │   ├── prompts/              # system prompts, few-shot examples
│   │   │   ├── system.md
│   │   │   ├── patterns_attention.md
│   │   │   ├── patterns_norm.md
│   │   │   ├── patterns_matmul.md
│   │   │   └── patterns_elementwise.md
│   │   └── history.py            # iteration bookkeeping
│   ├── runner/
│   │   ├── sandbox.py            # subprocess execution
│   │   └── worker.py             # the script that runs inside the subprocess
│   ├── correctness/
│   │   ├── harness.py            # the three-layer test
│   │   └── tolerances.py
│   ├── bench/
│   │   └── do_bench.py           # wraps triton.testing.do_bench, computes roofline %
│   ├── report/
│   │   ├── html_builder.py
│   │   └── templates/
│   └── gpu_info.py               # queries device for SM count, bandwidth, etc.
├── tests/
│   ├── unit/
│   └── integration/
└── examples/
    └── nanollama/                # the test repo
```

## 6. Claude integration details

**Model:** `claude-opus-4-6` via the Anthropic API. Use tool use / structured output to force the response schema so we never have to regex-parse kernel code out of markdown.

**Tool definition:**
```python
{
    "name": "propose_kernel",
    "input_schema": {
        "type": "object",
        "required": ["kernel_code", "wrapper_code", "rationale", "expected_impact"],
        "properties": {
            "kernel_code": {"type": "string"},
            "wrapper_code": {"type": "string"},
            "rationale": {"type": "string"},
            "expected_impact": {"type": "string"},
            "autotune_configs": {"type": "array", "items": {"type": "object"}}
        }
    }
}
```

**Context window management:** the full history of 10 iterations per op can get long. We keep the reference and current best in full, but summarize older rejected attempts to one line each ("iter 3: tried BLOCK_K=128, 0.92x, memory-bound; iter 4: tried swizzling, broke on shape 31x17, reverted").

**Cost controls:**
- Cache the system prompt (Anthropic prompt caching) -- it's the same across all iterations.
- Cap total API calls via `--budget-minutes` and a separate `--max-api-calls` flag.
- Log token usage per iteration to `summary.json`.

**Failure modes Claude must handle gracefully:**
- Kernel doesn't compile -> Triton error message fed back verbatim.
- Kernel compiles but wrong output -> shape, max abs diff, max rel diff, and the failing input shape fed back.
- Kernel correct but slower -> benchmark numbers and roofline % fed back, with a nudge to try a different direction.

## 7. Testing strategy

### Unit tests
Standard pytest coverage of each stage in isolation with mocks. The Claude client is mocked in unit tests -- we test the prompt-building and response-parsing, not the model itself.

### Integration tests with a canned kernel stream
We record (once, manually) a sequence of Claude responses for a known op, save them as a fixture, and replay them. This gives us a hermetic end-to-end test that doesn't require API calls or a GPU for CI. Runs on CPU with a fake do_bench.

### GPU integration tests (`tests/integration/gpu/`, gated on `CUDA_AVAILABLE`)
Small real runs on known ops where we know the answer:
- RMSNorm on a 1024-dim tensor -- should converge to a ~2-4x speedup over eager PyTorch within 3-5 iterations.
- SwiGLU on [B=4, S=512, D=2048] -- similar target.
- A toy softmax -- the Triton tutorial baseline, should match the tutorial's numbers.

### The main end-to-end test: nanoLlama

We ship a test repo at `examples/nanollama/` -- a deliberately unoptimized ~50M param Llama-style model. It uses:
- Plain PyTorch RMSNorm (no fused kernel).
- Vanilla scaled dot product attention written as explicit matmul + softmax + matmul (not SDPA).
- SwiGLU written as three separate ops.
- RoPE applied as standalone tensor ops.
- Cross-entropy via the default `F.cross_entropy` (which materializes logits).

**The test command:**
```bash
autotriton run examples/nanollama/model.py \
    --module NanoLlama \
    --example-input examples/nanollama/inputs.py \
    --steps 10 --top-k 4 \
    --output ./out
```

**Success criteria for the end-to-end test:**
- Correctness: outputs of the optimized model match the original to within BF16 tolerances on a held-out set of 100 random inputs.
- Speedup: end-to-end forward pass is at least 1.5x faster on H100 (the sum-of-parts should be better; we're conservative on the e2e because not every op gets fused).
- Per-op targets: RMSNorm >= 2x, SwiGLU >= 1.5x, attention >= 1.3x (we won't beat FlashAttention, but we should beat the naive version handily).
- No silent failures: every kernel that ships passes the three-layer correctness harness on at least 5 shapes.

### Negative tests
Deliberately give `autotriton` an op it shouldn't try to beat (e.g., a plain `torch.matmul` on a shape where cuBLAS dominates) and verify that either (a) the candidate selector excludes it, or (b) the refinement loop correctly concludes "baseline is better" and leaves the original op alone.

## 8. Safety and sandboxing

Generated code runs on the user's machine, so:
- All kernel execution is in subprocesses with per-call timeouts.
- Each subprocess runs with a memory cap (`resource.setrlimit` on Linux) to prevent OOM from taking the whole box down.
- Kernels are static-analyzed before execution to reject anything that imports `os`, `subprocess`, `socket`, or touches the filesystem outside a designated temp dir.
- The orchestrator never executes generated wrapper code in its own process; everything goes through the sandbox.

## 9. Observability

- Every iteration is logged to `./out/<run_id>/iterations/<op>/<iter>.json` with the prompt, the response, the kernel, the bench result, and the correctness verdict.
- A live TUI (optional, `--tui`) shows per-op progress: current best speedup, iterations remaining, last action, last verdict. Use `rich` or `textual`.
- Structured logs (`--log-format json`) for CI integration.

## 10. Milestones

1. **M1 -- Skeleton and loader.** CLI parses args, loads a module, runs a forward pass. No profiling yet.
2. **M2 -- Profiler + candidate selection.** Produces `profile.json` with ranked ops. Tested against nanoLlama.
3. **M3 -- Op extractor.** Captures fixtures and reference code for a nominated op.
4. **M4 -- Correctness harness + sandbox runner.** Given a hand-written kernel, can we verify and benchmark it? Test with the official Triton tutorial kernels.
5. **M5 -- Claude client + single-shot kernel generation.** One iteration, no loop. Verify the generated kernel for RMSNorm is correct.
6. **M6 -- Refinement loop.** Full 10-iteration loop with history and stopping criteria.
7. **M7 -- Report builder.** HTML output, optimized_model.py generation.
8. **M8 -- nanoLlama end-to-end.** The success criteria above must pass.
9. **M9 -- Polish.** TUI, resume, negative tests, docs.

## 11. Open questions

1. **Backward pass support timing.** v1 forward-only is simpler, but many users will want training speedups. Is M8 blocking on having backward work, or is backward a fast-follow?
2. **B200 CI access.** Nightly E2E is specified on H100. Do you have B200 capacity, and if so do we want a separate nightly there or shape-mocked tests only?
3. **Prompt caching scope.** Anthropic prompt caching is cheapest if we cache the full system prompt + reference implementation across iterations. Is it okay if that means the cache key is per-op-per-run (roughly one cache warmup per op)?
4. **License on generated kernels.** The tool generates code; users will ship it. We should decide what header/attribution (if any) autotriton stamps onto generated files.
