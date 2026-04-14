"""Configuration management: TOML file + CLI overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings


class AutoTritonConfig(BaseSettings):
    """AutoTriton configuration with layered loading: defaults -> TOML -> env -> CLI."""

    model_config = {"env_prefix": "AUTOTRITON_"}

    # Target
    module_path: str = ""
    module_class: str = ""
    entrypoint: str = "forward"
    example_input: str = ""
    device: str = "cuda:0"
    dtype: str = "bfloat16"

    # Optimization
    steps: int = 10
    top_k: int = 3
    budget_minutes: int = 60
    max_api_calls: int = 200

    # Claude
    model: str = "claude-opus-4-6-20250414"
    anthropic_api_key: str = ""

    # Output
    output_dir: str = "./autotriton_out"
    run_id: str = ""

    # Runner
    sandbox_timeout_s: float = 120.0
    sandbox_mem_limit_mb: int = 8192

    # Profiler
    use_ncu: bool = False
    warmup_iterations: int = 5
    profile_iterations: int = 3

    # Resume
    resume: str = ""

    @classmethod
    def from_toml(cls, path: Path, overrides: dict[str, Any] | None = None) -> AutoTritonConfig:
        """Load config from TOML file, with optional CLI overrides applied on top."""
        import tomllib

        values: dict[str, Any] = {}
        if path.exists():
            with open(path, "rb") as f:
                values = tomllib.load(f)
        if overrides:
            values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)
