"""Deterministic sub-millisecond prompt & tool-context complexity classifier."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any


class ComplexityTier(str, Enum):
    """Routing tier assigned to an incoming Claude Code turn."""

    TRIVIAL = "trivial"
    STANDARD = "standard"
    FRONTIER = "frontier"


# USD per 1M tokens (input, output) reference pricing for FinOps savings estimation
MODEL_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "claude-opus-4-6": (15.00, 75.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5-20251001": (0.80, 4.00),
    "ollama/qwen3-30b-a3b": (0.0, 0.0),
    "bie/cyber-tiel-coder-35b": (0.0, 0.0),
}

_FRONTIER_KEYWORDS = re.compile(
    r"\b("
    r"architect(?:ure)?|refactor(?:ing)?|security\s+audit|threat\s+model|"
    r"race\s+condition|deadlock|distributed|consensus|raft|paxos|"
    r"zero[- ]trust|cryptograph|memory\s+leak|kernel|compiler|"
    r"migrate|migration|root\s+cause|multi[- ]file|system\s+design"
    r")\b",
    re.IGNORECASE,
)

_TRIVIAL_KEYWORDS = re.compile(
    r"\b("
    r"typo|rename|format|lint|docstring|comment|explain\s+this|"
    r"what\s+does|summarize|hello|ping|status|list\s+files|git\s+status"
    r")\b",
    re.IGNORECASE,
)

_HEAVY_TOOLS = frozenset({"Edit", "MultiEdit", "Write", "Bash", "Agent", "WebSearch"})
_LIGHT_TOOLS = frozenset({"Read", "Glob", "Grep", "LS", "TodoRead"})


@dataclass(frozen=True)
class RoutingConfig:
    """Model targets and thresholds for hybrid local-cloud routing."""

    local_model: str = "bie/cyber-tiel-coder-35b"
    haiku_model: str = "claude-haiku-4-5-20251001"
    sonnet_model: str = "claude-sonnet-4-6"
    opus_model: str = "claude-opus-4-6"
    local_available: bool = True
    prefer_local_for_standard: bool = False
    trivial_threshold: float = 0.32
    frontier_threshold: float = 0.68


@dataclass(frozen=True)
class RoutingDecision:
    """Result of deterministic turn complexity classification."""

    tier: ComplexityTier
    score: float
    target_model: str
    provider: str
    reason: str
    estimated_tokens: int
    estimated_cost_usd: float
    baseline_opus_cost_usd: float
    usd_saved: float
    latency_ms: float


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int = 512) -> float:
    """Estimate USD cost for a single turn given model pricing."""
    in_rate, out_rate = MODEL_PRICING_USD_PER_M.get(model, (3.00, 15.00))
    if model.startswith(("ollama/", "bie/", "local/")):
        return 0.0
    cost = (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0
    return round(cost, 6)


def _extract_text_and_tools(payload: dict[str, Any]) -> tuple[str, list[str], int]:
    """Extract concatenated text, tool names used/declared, and message count."""
    parts: list[str] = []
    tool_names: list[str] = []

    system = payload.get("system")
    if isinstance(system, str):
        parts.append(system)
    elif isinstance(system, list):
        for block in system:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])

    messages = payload.get("messages") or []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type", "")
            if btype == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif btype == "tool_use":
                name = str(block.get("name", ""))
                if name:
                    tool_names.append(name)
            elif btype == "tool_result":
                rc = block.get("content", "")
                if isinstance(rc, str):
                    parts.append(rc)

    return "\n".join(parts), tool_names, len(messages)


def classify_turn(
    payload: dict[str, Any],
    config: RoutingConfig | None = None,
) -> RoutingDecision:
    """Score a Claude Code /v1/messages payload in sub-millisecond time."""
    t0 = time.perf_counter()
    cfg = config or RoutingConfig()

    text, tool_names, msg_count = _extract_text_and_tools(payload)
    est_tokens = max(1, len(text) // 4)

    # Base score components bounded in [0.0, 1.0]
    length_score = min(0.28, est_tokens / 18_000.0)
    depth_score = min(0.14, max(0, msg_count - 1) * 0.025)

    code_markers = text.count("```") + text.count("Traceback") + text.count("diff --git")
    code_score = min(0.18, code_markers * 0.045)

    heavy_count = sum(1 for t in tool_names if t in _HEAVY_TOOLS)
    light_count = sum(1 for t in tool_names if t in _LIGHT_TOOLS)
    tool_score = min(0.22, heavy_count * 0.06 + light_count * 0.015)

    frontier_hits = len(_FRONTIER_KEYWORDS.findall(text))
    trivial_hits = len(_TRIVIAL_KEYWORDS.findall(text))
    semantic_score = min(0.40, frontier_hits * 0.14) - min(0.18, trivial_hits * 0.08)

    # Thinking / explicit high max_tokens hint
    thinking = payload.get("thinking")
    thinking_boost = 0.30 if isinstance(thinking, dict) and thinking.get("type") == "enabled" else 0.0

    raw_score = length_score + depth_score + code_score + tool_score + semantic_score + thinking_boost
    score = round(max(0.0, min(1.0, raw_score)), 4)

    reasons: list[str] = []
    if frontier_hits:
        reasons.append(f"frontier_signals={frontier_hits}")
    if heavy_count:
        reasons.append(f"heavy_tools={heavy_count}")
    if thinking_boost > 0:
        reasons.append("extended_thinking")
    if est_tokens > 4000:
        reasons.append(f"large_ctx={est_tokens}tok")
    if trivial_hits and not frontier_hits:
        reasons.append("trivial_intent")
    if not reasons:
        reasons.append("baseline_heuristic")

    if score < cfg.trivial_threshold:
        tier = ComplexityTier.TRIVIAL
        if cfg.local_available:
            target_model = cfg.local_model
            provider = "local"
        else:
            target_model = cfg.haiku_model
            provider = "anthropic"
    elif score >= cfg.frontier_threshold:
        tier = ComplexityTier.FRONTIER
        target_model = cfg.opus_model
        provider = "anthropic"
    else:
        tier = ComplexityTier.STANDARD
        if cfg.local_available and cfg.prefer_local_for_standard:
            target_model = cfg.local_model
            provider = "local"
        else:
            target_model = cfg.sonnet_model
            provider = "anthropic"

    est_cost = estimate_cost_usd(target_model, est_tokens, output_tokens=512)
    opus_cost = estimate_cost_usd(cfg.opus_model, est_tokens, output_tokens=512)
    usd_saved = round(max(0.0, opus_cost - est_cost), 6)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return RoutingDecision(
        tier=tier,
        score=score,
        target_model=target_model,
        provider=provider,
        reason=", ".join(reasons),
        estimated_tokens=est_tokens,
        estimated_cost_usd=est_cost,
        baseline_opus_cost_usd=opus_cost,
        usd_saved=usd_saved,
        latency_ms=latency_ms,
    )
