"""Multi-scale complexity scoring, AST compaction & cache lookup benchmark matrix."""

from __future__ import annotations

import time
from typing import Any

from claude_code_router.core.complexity_scorer import classify_turn
from claude_code_router.core.context_compactor import compact_messages_payload
from claude_code_router.core.semantic_cache import SemanticCache


def _build_synthetic_python_payload(num_functions: int) -> dict[str, Any]:
    blocks = []
    for i in range(num_functions):
        body = "\n".join(f"    val_{j} = {j} * 2" for j in range(18))
        blocks.append(f"def compute_stage_{i}(x: int) -> int:\n{body}\n    return x + val_0\n")
    code = "\n".join(blocks)
    return {
        "model": "claude-opus-4-6",
        "messages": [
            {
                "role": "user",
                "content": f"Refactor this module for concurrency:\n```python\n{code}\n```",
            }
        ],
    }


def run_benchmark_matrix(scales: list[int] | None = None, reps: int = 5) -> dict[str, Any]:
    """Run multi-scale benchmarks for complexity scoring, AST compaction, and SQLite WAL cache."""
    target_scales = scales or [2, 8, 24]
    reps = max(1, reps)
    rows: list[dict[str, Any]] = []

    cache = SemanticCache(":memory:")
    try:
        for n_funcs in target_scales:
            payload = _build_synthetic_python_payload(n_funcs)

            # 1. Complexity scoring latency
            t0 = time.perf_counter()
            decision = None
            for _ in range(reps):
                decision = classify_turn(payload)
            score_ms = round(((time.perf_counter() - t0) / reps) * 1000.0, 4)

            # 2. AST compaction throughput & savings
            t1 = time.perf_counter()
            comp_stats = None
            compacted = payload
            for _ in range(reps):
                compacted, comp_stats = compact_messages_payload(payload)
            compact_ms = round(((time.perf_counter() - t1) / reps) * 1000.0, 4)

            # 3. SQLite3 WAL cache write + hit lookup
            key = SemanticCache.compute_key(compacted, target_model=decision.target_model if decision else "")
            cache.put(key, "test-model", {"ok": True}, tokens_saved=comp_stats.estimated_tokens_saved if comp_stats else 0)
            t2 = time.perf_counter()
            for _ in range(reps):
                cache.get(key)
            cache_ms = round(((time.perf_counter() - t2) / reps) * 1000.0, 4)

            rows.append(
                {
                    "scale_functions": n_funcs,
                    "original_chars": comp_stats.original_chars if comp_stats else 0,
                    "compacted_chars": comp_stats.compacted_chars if comp_stats else 0,
                    "savings_pct": round((comp_stats.savings_ratio if comp_stats else 0.0) * 100.0, 1),
                    "tier": decision.tier.value if decision else "unknown",
                    "score_ms": score_ms,
                    "compact_ms": compact_ms,
                    "cache_lookup_ms": cache_ms,
                }
            )
    finally:
        cache.close()

    return {"reps": reps, "rows": rows}


def format_matrix_report(report: dict[str, Any]) -> str:
    """Format benchmark matrix results as a readable ASCII/Markdown table."""
    lines = [
        f"claude-code-router Benchmark Matrix (reps={report['reps']})",
        "| Functions | Orig Chars | Compact Chars | Savings | Tier | Score (ms) | Compact (ms) | Cache Hit (ms) |",
        "|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in report["rows"]:
        lines.append(
            f"| {r['scale_functions']} | {r['original_chars']} | {r['compacted_chars']} | "
            f"{r['savings_pct']}% | {r['tier']} | {r['score_ms']:.4f} | {r['compact_ms']:.4f} | {r['cache_lookup_ms']:.4f} |"
        )
    return "\n".join(lines)
