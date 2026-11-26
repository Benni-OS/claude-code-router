"""Tests for complexity_scorer and context_compactor."""

from __future__ import annotations

from claude_code_router.core.complexity_scorer import (
    ComplexityTier,
    RoutingConfig,
    classify_turn,
    estimate_cost_usd,
)
from claude_code_router.core.context_compactor import (
    compact_code_ast,
    compact_log_text,
    compact_messages_payload,
)


def test_classify_trivial_routes_to_local_when_available() -> None:
    decision = classify_turn({"messages": [{"role": "user", "content": "Fix typo in README.md"}]})
    assert decision.tier == ComplexityTier.TRIVIAL
    assert decision.provider == "local"
    assert decision.estimated_cost_usd == 0.0
    assert decision.usd_saved > 0.0


def test_classify_trivial_falls_back_to_haiku_when_local_offline() -> None:
    cfg = RoutingConfig(local_available=False)
    decision = classify_turn({"messages": [{"role": "user", "content": "Fix typo in comment"}]}, config=cfg)
    assert decision.tier == ComplexityTier.TRIVIAL
    assert decision.provider == "anthropic"
    assert decision.target_model == cfg.haiku_model


def test_classify_frontier_with_thinking_and_architecture_signals() -> None:
    payload = {
        "thinking": {"type": "enabled", "budget_tokens": 4096},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Architect a distributed consensus engine and perform a security audit for race condition and deadlock risks.",
                    },
                    {"type": "tool_use", "id": "t1", "name": "Edit", "input": {}},
                    {"type": "tool_use", "id": "t2", "name": "Bash", "input": {}},
                ],
            }
        ],
    }
    decision = classify_turn(payload)
    assert decision.tier == ComplexityTier.FRONTIER
    assert decision.target_model == "claude-opus-4-6"
    assert decision.score >= 0.68


def test_estimate_cost_usd_local_is_zero() -> None:
    assert estimate_cost_usd("bie/cyber-tiel-coder-35b", 10_000, 1000) == 0.0
    assert estimate_cost_usd("claude-opus-4-6", 10_000, 1000) > estimate_cost_usd("claude-sonnet-4-6", 10_000, 1000)


def test_compact_code_ast_preserves_signatures_and_reduces_size() -> None:
    body = "\n".join(f"    item_{i} = {i} * 3" for i in range(30))
    source = f"import os\n\ndef compute_metrics(data: list[int]) -> int:\n{body}\n    return item_0\n"
    compacted = compact_code_ast(source, max_body_lines=6)
    assert "import os" in compacted
    assert "def compute_metrics(data: list[int]) -> int:" in compacted
    assert "[L" in compacted
    assert len(compacted) < len(source)


def test_compact_log_text_collapses_repeats_and_preserves_error_frames() -> None:
    lines = ["INFO booting worker"] * 25
    lines.extend([f"DEBUG step {i}" for i in range(40)])
    lines.append('  File "app/main.py", line 42, in run')
    lines.append("RuntimeError: connection reset by peer")
    lines.extend(["INFO shutdown complete"] * 5)

    compacted = compact_log_text("\n".join(lines), max_lines=25)
    assert "[repeated" in compacted
    assert 'File "app/main.py", line 42' in compacted
    assert "RuntimeError: connection reset by peer" in compacted


def test_compact_messages_payload_handles_fenced_code_and_tool_results() -> None:
    long_fn = "def big():\n" + "\n".join(f"    x_{i} = {i}" for i in range(25)) + "\n    return x_0\n"
    long_log = "\n".join(f"line {i}" for i in range(80)) + "\nAssertionError: mismatch\n"
    payload = {
        "model": "claude-sonnet-4-6",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Check:\n```python\n{long_fn}\n```"},
                    {"type": "tool_result", "tool_use_id": "t1", "content": long_log},
                ],
            }
        ],
    }
    compacted, stats = compact_messages_payload(payload, max_body_lines=6, max_log_lines=25)
    assert stats.saved_chars > 0
    assert stats.segments_compacted == 2
    assert "AssertionError: mismatch" in compacted["messages"][0]["content"][1]["content"]
