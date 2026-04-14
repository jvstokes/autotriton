"""Claude API client for kernel proposal via tool use."""

from __future__ import annotations

import logging
import time
from typing import Any

import anthropic

logger = logging.getLogger(__name__)

PROPOSE_KERNEL_TOOL = {
    "name": "propose_kernel",
    "description": (
        "Propose a Triton kernel implementation for the target operation. "
        "You MUST use this tool to submit your kernel code."
    ),
    "input_schema": {
        "type": "object",
        "required": ["kernel_code", "wrapper_code", "rationale", "expected_impact"],
        "properties": {
            "kernel_code": {
                "type": "string",
                "description": (
                    "Complete Triton kernel code with @triton.jit decorator. "
                    "Must be self-contained."
                ),
            },
            "wrapper_code": {
                "type": "string",
                "description": (
                    "Python wrapper function that calls the Triton kernel. "
                    "Handles grid calculation, stride computation, and argument preparation."
                ),
            },
            "rationale": {
                "type": "string",
                "description": "2-4 sentences explaining what you changed and why.",
            },
            "expected_impact": {
                "type": "string",
                "description": (
                    "Your hypothesis about the expected speedup and what limits performance."
                ),
            },
            "autotune_configs": {
                "type": "array",
                "items": {"type": "object"},
                "description": "Optional triton.autotune configurations.",
            },
        },
    },
}

# Retry schedule: backoff in seconds for attempts 0, 1, 2
_RETRY_BACKOFFS = [1.0, 4.0, 16.0]
_MAX_RETRIES = 3


class ClaudeClient:
    """Thin wrapper around the Anthropic API for kernel proposal via structured tool use."""

    def __init__(self, model: str = "claude-opus-4-6-20250414", api_key: str = ""):
        self._model = model
        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self._input_tokens = 0
        self._output_tokens = 0
        self._api_calls = 0

    def propose_kernel(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        cache_system: bool = True,
    ) -> dict[str, Any]:
        """Call Claude with the propose_kernel tool and return the parsed proposal.

        Returns a dict with keys: kernel_code, wrapper_code, rationale,
        expected_impact, autotune_configs.
        """
        # Build system block with optional prompt caching
        if cache_system:
            system: Any = [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        else:
            system = system_prompt

        last_error: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                response = self._client.messages.create(
                    model=self._model,
                    max_tokens=16384,
                    system=system,
                    messages=messages,
                    tools=[PROPOSE_KERNEL_TOOL],
                    tool_choice={"type": "tool", "name": "propose_kernel"},
                )
                break
            except anthropic.RateLimitError as exc:
                last_error = exc
                if attempt < _MAX_RETRIES - 1:
                    wait = _RETRY_BACKOFFS[attempt]
                    logger.warning(
                        "Rate limited (attempt %d/%d), retrying in %.1fs",
                        attempt + 1,
                        _MAX_RETRIES,
                        wait,
                    )
                    time.sleep(wait)
                else:
                    raise
            except anthropic.APIStatusError as exc:
                last_error = exc
                if exc.status_code >= 500 and attempt < _MAX_RETRIES - 1:
                    wait = _RETRY_BACKOFFS[attempt]
                    logger.warning(
                        "Server error %d (attempt %d/%d), retrying in %.1fs",
                        exc.status_code,
                        attempt + 1,
                        _MAX_RETRIES,
                        wait,
                    )
                    time.sleep(wait)
                else:
                    raise
        else:
            raise last_error  # type: ignore[misc]

        # Track usage
        if hasattr(response, "usage") and response.usage:
            self._input_tokens += response.usage.input_tokens
            self._output_tokens += response.usage.output_tokens
        self._api_calls += 1

        # Extract the tool_use block
        for block in response.content:
            if block.type == "tool_use" and block.name == "propose_kernel":
                result = dict(block.input)
                # Ensure all expected keys exist
                result.setdefault("autotune_configs", [])
                return result

        raise RuntimeError(
            f"Claude did not return a propose_kernel tool call. "
            f"Response stop_reason={response.stop_reason}, "
            f"content types={[b.type for b in response.content]}"
        )

    @property
    def usage_summary(self) -> dict[str, int]:
        """Return cumulative token usage and API call count."""
        return {
            "input_tokens": self._input_tokens,
            "output_tokens": self._output_tokens,
            "api_calls": self._api_calls,
        }
