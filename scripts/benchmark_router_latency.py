"""Benchmark routing classification, AST compaction, and SQLite WAL cache lookup latency."""

from __future__ import annotations

import json

from claude_code_router.tools.bench_matrix import format_matrix_report, run_benchmark_matrix


def main() -> None:
    report = run_benchmark_matrix(scales=[2, 8, 24], reps=10)
    print(format_matrix_report(report))
    print("\nJSON Summary:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
