"""Core routing, compaction, caching, wire translation, and circuit breaker primitives."""

from __future__ import annotations

from claude_code_router.core.circuit_breaker import CircuitBreaker, CircuitState
from claude_code_router.core.complexity_scorer import (
    ComplexityTier,
    RoutingConfig,
    RoutingDecision,
    classify_turn,
    estimate_cost_usd,
)
from claude_code_router.core.context_compactor import (
    CompactionStats,
    compact_code_ast,
    compact_log_text,
    compact_messages_payload,
)
from claude_code_router.core.injector import inject_claude_config
from claude_code_router.core.semantic_cache import CacheEntry, SemanticCache
from claude_code_router.core.wire_translator import (
    anthropic_to_openai_request,
    estimate_messages_tokens,
    openai_sse_to_anthropic_sse,
    openai_to_anthropic_response,
)

__all__ = [
    "CacheEntry",
    "CircuitBreaker",
    "CircuitState",
    "CompactionStats",
    "ComplexityTier",
    "RoutingConfig",
    "RoutingDecision",
    "SemanticCache",
    "anthropic_to_openai_request",
    "classify_turn",
    "compact_code_ast",
    "compact_log_text",
    "compact_messages_payload",
    "estimate_cost_usd",
    "estimate_messages_tokens",
    "inject_claude_config",
    "openai_sse_to_anthropic_sse",
    "openai_to_anthropic_response",
]
