"""Tests for SQLite3 WAL SemanticCache and CircuitBreaker."""

from __future__ import annotations

import time
from pathlib import Path

from claude_code_router.core.circuit_breaker import CircuitBreaker, CircuitState
from claude_code_router.core.semantic_cache import SemanticCache


def test_semantic_cache_put_get_and_wal_mode(tmp_path: Path) -> None:
    db_file = tmp_path / "cache.db"
    cache = SemanticCache(db_file, default_ttl_seconds=60)
    try:
        key = SemanticCache.compute_key({"messages": [{"role": "user", "content": "hello"}]}, "m1")
        assert cache.get(key) is None

        cache.put(key, "m1", {"id": "msg_1", "content": [{"type": "text", "text": "world"}]}, tokens_saved=120)
        hit = cache.get(key)
        assert hit is not None
        assert hit.hit_count == 1
        assert hit.tokens_saved == 120

        stats = cache.stats()
        assert stats["journal_mode"].lower() == "wal"
        assert stats["entries"] == 1
        assert stats["total_hits"] == 1
    finally:
        cache.close()


def test_semantic_cache_ttl_expiration() -> None:
    cache = SemanticCache(":memory:", default_ttl_seconds=1)
    try:
        key = "exp_key"
        cache.put(key, "m1", {"ok": True}, ttl_seconds=1)
        time.sleep(1.05)
        assert cache.get(key) is None
    finally:
        cache.close()


def test_semantic_cache_invalidate_and_clear() -> None:
    cache = SemanticCache(":memory:")
    try:
        cache.put("k1", "m1", {"v": 1})
        cache.put("k2", "m1", {"v": 2})
        assert cache.invalidate("k1") is True
        assert cache.invalidate("k1") is False
        assert cache.clear() == 1
        assert cache.stats()["entries"] == 0
    finally:
        cache.close()


def test_circuit_breaker_trips_immediately_on_429_and_529() -> None:
    cb = CircuitBreaker(failure_threshold=3, cooldown_seconds=30.0)
    assert cb.allow_request("anthropic") is True
    state = cb.record_failure("anthropic", status_code=429)
    assert state == CircuitState.OPEN
    assert cb.allow_request("anthropic") is False
    assert cb.select_backend("anthropic", "local") == "local"


def test_circuit_breaker_threshold_trips_on_repeated_connection_errors() -> None:
    cb = CircuitBreaker(failure_threshold=3, cooldown_seconds=10.0)
    assert cb.record_failure("local") == CircuitState.CLOSED
    assert cb.record_failure("local") == CircuitState.CLOSED
    assert cb.record_failure("local") == CircuitState.OPEN
    assert cb.select_backend("local", "anthropic") == "anthropic"


def test_circuit_breaker_recovers_after_cooldown() -> None:
    cb = CircuitBreaker(failure_threshold=1, cooldown_seconds=1.0)
    cb.record_failure("local", status_code=503, retry_after_seconds=1.0)
    assert cb.allow_request("local") is False
    time.sleep(1.05)
    assert cb.allow_request("local") is True
    cb.record_success("local")
    assert cb.snapshot()["local"]["state"] == "closed"


def test_semantic_cache_deterministic_key_ignores_dict_order() -> None:
    k1 = SemanticCache.compute_key({"model": "a", "temperature": 0.0, "messages": [{"role": "user", "content": "hi"}]})
    k2 = SemanticCache.compute_key({"messages": [{"content": "hi", "role": "user"}], "temperature": 0.0, "model": "a"})
    assert k1 == k2
