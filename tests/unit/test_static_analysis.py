"""Tests for the static analysis safety boundary.

These verify that generated kernel code is screened for dangerous constructs
before execution. If someone refactors the AST walker and breaks it, these
catch it immediately — no GPU or API key needed.
"""

import pytest

from autotriton.runner.sandbox import static_analysis_check


# ---- Safe code that must be allowed ----

SAFE_TRITON_KERNEL = """\
import torch
import triton
import triton.language as tl
import math

@triton.jit
def rms_norm_kernel(
    x_ptr, weight_ptr, output_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + row * N + offsets, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / N
    x_normed = x * tl.math.rsqrt(variance + eps)
    w = tl.load(weight_ptr + offsets, mask=mask)
    tl.store(output_ptr + row * N + offsets, x_normed * w, mask=mask)

def wrapper(x, weight, eps=1e-6):
    output = torch.empty_like(x)
    N = x.shape[-1]
    grid = (x.numel() // N,)
    rms_norm_kernel[grid](x, weight, output, N, eps, BLOCK_SIZE=1024)
    return output
"""

SAFE_SIMPLE = """\
import torch
import triton
import triton.language as tl
from torch import Tensor

x = torch.randn(10)
y = x * 2
"""

SAFE_MATH_IMPORTS = """\
import math
import functools
import operator
import torch
"""


@pytest.mark.parametrize("code", [SAFE_TRITON_KERNEL, SAFE_SIMPLE, SAFE_MATH_IMPORTS])
def test_safe_code_allowed(code: str) -> None:
    safe, reason = static_analysis_check(code)
    assert safe is True, f"Safe code was rejected: {reason}"
    assert reason == ""


# ---- Dangerous code that must be blocked ----

@pytest.mark.parametrize(
    "code, expected_substring",
    [
        ("import os", "os"),
        ("import os.path", "os"),
        ("from os import getcwd", "os"),
        ("from os.path import join", "os"),
        ("import subprocess", "subprocess"),
        ("from subprocess import run", "subprocess"),
        ("import socket", "socket"),
        ("from socket import create_connection", "socket"),
        ("import shutil", "shutil"),
        ("from shutil import rmtree", "shutil"),
        ("import pathlib", "pathlib"),
        ("from pathlib import Path", "pathlib"),
        ("exec('print(1)')", "exec"),
        ("eval('1+1')", "eval"),
        ("__import__('os')", "__import__"),
    ],
)
def test_dangerous_code_blocked(code: str, expected_substring: str) -> None:
    safe, reason = static_analysis_check(code)
    assert safe is False, f"Dangerous code was allowed: {code!r}"
    assert expected_substring in reason.lower(), (
        f"Expected '{expected_substring}' in reason, got: {reason}"
    )


# ---- Edge cases ----

def test_syntax_error_rejected() -> None:
    safe, reason = static_analysis_check("def foo(:\n  pass")
    assert safe is False
    assert "SyntaxError" in reason


def test_empty_code_allowed() -> None:
    safe, reason = static_analysis_check("")
    assert safe is True


def test_os_in_string_literal_allowed() -> None:
    """A string containing 'os' is not an import — don't flag it."""
    safe, reason = static_analysis_check('x = "import os"')
    assert safe is True


def test_os_in_variable_name_allowed() -> None:
    """A variable named 'os_version' is not an import."""
    safe, reason = static_analysis_check("os_version = 1")
    assert safe is True


def test_nested_dangerous_import() -> None:
    """Dangerous import inside a function body."""
    code = """\
def sneaky():
    import subprocess
    subprocess.run(["rm", "-rf", "/"])
"""
    safe, reason = static_analysis_check(code)
    assert safe is False


def test_attribute_exec_blocked() -> None:
    """obj.exec() should be caught."""
    safe, reason = static_analysis_check("obj.exec(code)")
    assert safe is False


def test_multiline_kernel_with_safe_imports() -> None:
    """A realistic kernel file with multiple safe imports."""
    code = """\
import torch
import triton
import triton.language as tl
from typing import Optional
import json  # for config parsing

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(output_ptr + offs, x + y, mask=mask)
"""
    safe, reason = static_analysis_check(code)
    assert safe is True
