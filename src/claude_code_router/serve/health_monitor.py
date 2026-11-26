"""Backend reachability, SQLite3 WAL cache, and proxy health monitor."""

from __future__ import annotations

import urllib.error
import urllib.request
from typing import Any

from claude_code_router.core.circuit_breaker import CircuitBreaker
from claude_code_router.core.semantic_cache import SemanticCache


def probe_http_endpoint(url: str, timeout_s: float = 0.75) -> dict[str, Any]:
    """Probe a local or remote HTTP health endpoint with a short timeout."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return {"url": url, "reachable": True, "status": resp.status}
    except urllib.error.HTTPError as exc:
        return {"url": url, "reachable": True, "status": exc.code}
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return {"url": url, "reachable": False, "error": str(exc)}


def check_system_health(
    cache: SemanticCache | None = None,
    breaker: CircuitBreaker | None = None,
    local_bie_url: str = "http://127.0.0.1:8080/health",
    local_ollama_url: str = "http://127.0.0.1:11434/api/tags",
    probe_backends: bool = True,
) -> dict[str, Any]:
    """Collect overall proxy, SQLite WAL cache, circuit breaker, and backend health."""
    backends: dict[str, Any] = {}
    if probe_backends:
        backends["bie"] = probe_http_endpoint(local_bie_url)
        backends["ollama"] = probe_http_endpoint(local_ollama_url)

    cache_stats = cache.stats() if cache is not None else {"journal_mode": "not_initialized"}
    circuits = breaker.snapshot() if breaker is not None else {}

    return {
        "status": "ok",
        "cache": cache_stats,
        "circuits": circuits,
        "backends": backends,
    }
