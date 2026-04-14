"""AutoTriton CLI entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer(
    name="autotriton",
    help="Auto-optimize PyTorch code with Claude-driven Triton kernel generation.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def run(
    path: str = typer.Argument(..., help="Path to Python file containing the nn.Module"),
    module: str = typer.Option(..., "--module", help="Class name of the nn.Module to optimize"),
    entrypoint: str = typer.Option("forward", "--entrypoint", help="Method to trace"),
    example_input: Optional[str] = typer.Option(
        None, "--example-input", help="Python file providing get_example_inputs()"
    ),
    device: str = typer.Option("cuda:0", "--device", help="Target device"),
    dtype: str = typer.Option("bfloat16", "--dtype", help="Target dtype"),
    steps: int = typer.Option(10, "--steps", help="Max refinement iterations per op"),
    top_k: int = typer.Option(3, "--top-k", help="Number of ops to optimize"),
    budget_minutes: int = typer.Option(60, "--budget-minutes", help="Wall-clock cap in minutes"),
    output: str = typer.Option("./autotriton_out", "--output", help="Output directory"),
    model: str = typer.Option("claude-opus-4-6-20250414", "--model", help="Claude model to use"),
    resume: Optional[str] = typer.Option(None, "--resume", help="Resume a previous run by ID"),
    use_ncu: bool = typer.Option(False, "--use-ncu", help="Use Nsight Compute for profiling"),
    config_file: Optional[str] = typer.Option(None, "--config", help="Path to autotriton.toml"),
) -> None:
    """Run the full optimization pipeline on a PyTorch module."""
    from autotriton.config import AutoTritonConfig
    from autotriton.orchestrator import Pipeline

    overrides = {
        "module_path": path,
        "module_class": module,
        "entrypoint": entrypoint,
        "example_input": example_input,
        "device": device,
        "dtype": dtype,
        "steps": steps,
        "top_k": top_k,
        "budget_minutes": budget_minutes,
        "output_dir": output,
        "model": model,
        "resume": resume or "",
        "use_ncu": use_ncu,
    }

    toml_path = Path(config_file) if config_file else Path("autotriton.toml")
    cfg = AutoTritonConfig.from_toml(toml_path, overrides=overrides)

    pipeline = Pipeline(cfg)
    with console.status("[bold green]Running AutoTriton optimization pipeline..."):
        report = pipeline.run()

    console.print(f"\n[bold green]Optimization complete![/]")
    console.print(f"Output: {report.output_dir}")
    if report.total_speedup:
        console.print(f"Total speedup: [bold]{report.total_speedup:.2f}x[/]")


@app.command()
def profile(
    path: str = typer.Argument(..., help="Path to Python file containing the nn.Module"),
    module: str = typer.Option(..., "--module", help="Class name of the nn.Module"),
    entrypoint: str = typer.Option("forward", "--entrypoint", help="Method to trace"),
    example_input: Optional[str] = typer.Option(None, "--example-input"),
    device: str = typer.Option("cuda:0", "--device"),
    dtype: str = typer.Option("bfloat16", "--dtype"),
    output: str = typer.Option("./autotriton_out", "--output"),
    use_ncu: bool = typer.Option(False, "--use-ncu"),
) -> None:
    """Profile a PyTorch module and rank ops by optimization potential."""
    from autotriton.config import AutoTritonConfig
    from autotriton.orchestrator import Pipeline

    overrides = {
        "module_path": path,
        "module_class": module,
        "entrypoint": entrypoint,
        "example_input": example_input,
        "device": device,
        "dtype": dtype,
        "output_dir": output,
        "use_ncu": use_ncu,
    }

    toml_path = Path("autotriton.toml")
    cfg = AutoTritonConfig.from_toml(toml_path, overrides=overrides)

    pipeline = Pipeline(cfg)
    report = pipeline.run_profile_only()

    console.print(f"\n[bold green]Profiling complete![/]")
    console.print(f"Found {len([o for o in report.ops if o.candidate])} candidate ops")
    for op in report.ops[:10]:
        marker = "[green]*[/]" if op.candidate else " "
        console.print(f"  {marker} {op.name}: {op.self_cuda_ms:.2f}ms ({op.pct_of_total:.1f}%)")



if __name__ == "__main__":
    app()
