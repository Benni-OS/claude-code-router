"""Diagnostic and benchmark matrix tools for claude-code-router."""

from __future__ import annotations

from claude_code_router.tools.bench_matrix import run_benchmark_matrix
from claude_code_router.tools.doctor import run_doctor

__all__ = ["run_benchmark_matrix", "run_doctor"]
