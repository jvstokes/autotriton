# AutoTriton

A CLI tool that takes poorly-optimized PyTorch code and automatically produces faster Triton kernels via a Claude-driven profiling-to-refinement loop.

Point `autotriton` at any `nn.Module` and it will:
1. **Profile** the module to find the slowest ops
2. **Extract** each candidate op into a self-contained fixture
3. **Generate** a Triton kernel replacement using Claude Opus 4.6
4. **Verify** numerical correctness against the original (3-layer harness)
5. **Iterate** up to N times, feeding benchmark results back to Claude
6. **Report** before/after numbers with an interactive HTML report

## Requirements

- Python >= 3.10
- PyTorch >= 2.1
- [Triton](https://github.com/triton-lang/triton) >= 3.0 (for kernel compilation; requires CUDA GPU)
- An [Anthropic API key](https://console.anthropic.com/) for Claude

## Install

```bash
git clone https://github.com/your-org/autotriton.git
cd autotriton
pip install -e ".[dev,triton]"
```

## Quick start

```bash
# Set your API key
export ANTHROPIC_API_KEY=sk-ant-...

# Run the full pipeline on the bundled test model
autotriton run examples/nanollama/model.py \
    --module NanoLlama \
    --example-input examples/nanollama/inputs.py \
    --steps 10 --top-k 3

# Or just profile to see which ops are worth optimizing
autotriton profile examples/nanollama/model.py \
    --module NanoLlama \
    --example-input examples/nanollama/inputs.py
```

## Commands

### `autotriton run`

Run the full optimization pipeline on a PyTorch module.

```
autotriton run <path> \
    --module ClassName           # which nn.Module to target
    --entrypoint forward         # method to trace (default: forward)
    --example-input examples.py  # provides get_example_inputs()
    --device cuda:0              # target device
    --dtype bfloat16             # target dtype
    --steps 10                   # max refinement iterations per op
    --top-k 3                    # how many ops to optimize
    --budget-minutes 60          # wall-clock cap
    --output ./autotriton_out    # output directory
    --model claude-opus-4-6-20250414  # Claude model
    --resume <run_id>            # resume a previous run
    --use-ncu                    # use Nsight Compute (optional)
    --config autotriton.toml     # config file
```

### `autotriton profile`

Profile a module and rank ops by optimization potential without running the refinement loop.

```
autotriton profile <path> --module ClassName
```

## Configuration

Flags can also be set in an `autotriton.toml` file:

```toml
module_path = "model.py"
module_class = "MyModel"
steps = 10
top_k = 3
device = "cuda:0"
dtype = "bfloat16"
model = "claude-opus-4-6-20250414"
```

Load order: defaults -> `autotriton.toml` -> environment variables (`AUTOTRITON_*`) -> CLI flags.

## Output

After a run, `autotriton_out/<run_id>/` contains:

| File | Description |
|------|-------------|
| `report.html` | Interactive HTML report with speedup charts, roofline plots, and side-by-side code comparison |
| `optimized_model.py` | Drop-in replacement module that patches the original model with optimized kernels |
| `kernels/<op>.py` | Standalone Triton kernels with docstrings and benchmark scripts |
| `summary.json` | Machine-readable summary for CI integration |
| `iterations/<op>/` | Full audit trail: every prompt, response, kernel, and benchmark result per iteration |
| `ops/<op>/` | Extracted fixtures: `reference.py`, `inputs.pt`, `expected_output.pt`, `meta.json` |

## How it works

### Profiling and candidate selection

AutoTriton uses `torch.profiler` with `record_shapes`, `with_stack`, and `with_flops` to measure per-op CUDA time. It estimates arithmetic intensity (FLOPs/byte) for each op and compares against the GPU's roofline ridge point to classify ops as memory-bound or compute-bound. Memory-bound ops with significant CUDA time are the best candidates for Triton kernels.

### Refinement loop

For each candidate op, Claude receives:
- The reference PyTorch source code
- Input shapes, dtypes, and GPU specs (SM count, peak bandwidth, peak TFLOP/s)
- Op-specific Triton patterns (attention, normalization, matmul, elementwise)

Claude proposes kernels via structured tool use (`propose_kernel`), which enforces that every response includes `kernel_code`, `wrapper_code`, `rationale`, and `expected_impact`. This forces Claude to commit to hypotheses that later iterations can evaluate.

The loop stops when:
- Steps are exhausted
- Speedup plateaus (< 2% gain over 3 iterations)
- Roofline is reached (> 80% of peak)
- Wall-clock budget is exceeded

### Safety

All generated kernels run in isolated subprocesses with:
- Per-call timeouts (default 120s)
- Memory caps via `resource.setrlimit` (Linux)
- Static analysis rejecting `os`, `subprocess`, `socket`, `exec`, `eval` imports

### Correctness

Every kernel must pass a 3-layer test before being accepted:
1. **Shape/dtype check** -- output shape and dtype must exactly match the reference
2. **Numerical closeness** -- `torch.testing.assert_close` with dtype-appropriate tolerances (BF16: atol/rtol=1e-2)
3. **Randomized stress test** -- 5 random input variants including non-power-of-two shapes

## Example model: nanoLlama

`examples/nanollama/` contains a deliberately unoptimized ~10M parameter Llama-style model with:
- Plain PyTorch RMSNorm (no fused kernel)
- Explicit matmul + softmax + matmul attention (no `F.scaled_dot_product_attention`)
- SwiGLU as three separate ops (no fusion)
- Naive rotary embeddings (element-pair slicing)

This is the primary test target. On H100, the optimization pipeline should achieve >= 1.5x end-to-end speedup.

## Project structure

```
autotriton/
    cli.py              # Typer CLI entry point
    config.py           # TOML + env + CLI config merging
    orchestrator.py     # Pipeline state machine
    loader.py           # Stage 1: module import and instantiation
    gpu_info.py         # GPU spec queries
    types.py            # Shared dataclasses
    profiler/           # Stage 2: torch.profiler + roofline analysis
    extractor/          # Stage 3: op isolation with hooks/FX
    refine/             # Stage 4: Claude client + refinement loop
        prompts/        # System prompt + op-specific patterns
    runner/             # Stage 5: subprocess sandbox
    correctness/        # Stage 6: 3-layer correctness harness
    bench/              # Benchmarking (triton.testing.do_bench)
    report/             # Stage 7: HTML report + code generation
        templates/      # Jinja2 templates
examples/
    nanollama/          # Test model
tests/
    unit/
    integration/
```

## Development

```bash
pip install -e ".[dev]"
pytest tests/
ruff check autotriton/
```

## Design spec

See [docs/SPEC.md](docs/SPEC.md) for the full design specification including architecture diagrams, JSON schemas, testing strategy, and milestones.
