"""Rolling P50/P90/P99 routing latency, local offload ratio, cache hit rate, and USD saved telemetry."""

from __future__ import annotations

import threading
from collections import deque
from typing import Any


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((pct / 100.0) * (len(sorted_vals) - 1)))
    idx = max(0, min(len(sorted_vals) - 1, idx))
    return round(sorted_vals[idx], 4)


class TelemetryCollector:
    """Thread-safe rolling telemetry for claude-code-router."""

    def __init__(self, window_size: int = 1000) -> None:
        self._lock = threading.RLock()
        self._latencies_ms: deque[float] = deque(maxlen=max(10, window_size))
        self._total_requests = 0
        self._local_requests = 0
        self._cloud_requests = 0
        self._cache_hits = 0
        self._compaction_tokens_saved = 0
        self._cache_tokens_saved = 0
        self._usd_saved = 0.0
        self._tier_counts: dict[str, int] = {"trivial": 0, "standard": 0, "frontier": 0}

    def record_turn(
        self,
        tier: str,
        provider: str,
        latency_ms: float,
        cache_hit: bool = False,
        compaction_tokens_saved: int = 0,
        cache_tokens_saved: int = 0,
        usd_saved: float = 0.0,
    ) -> None:
        """Record metrics for a single routed turn."""
        with self._lock:
            self._total_requests += 1
            self._latencies_ms.append(max(0.0, float(latency_ms)))
            if tier in self._tier_counts:
                self._tier_counts[tier] += 1
            if provider == "local":
                self._local_requests += 1
            else:
                self._cloud_requests += 1
            if cache_hit:
                self._cache_hits += 1
            self._compaction_tokens_saved += max(0, int(compaction_tokens_saved))
            self._cache_tokens_saved += max(0, int(cache_tokens_saved))
            self._usd_saved += max(0.0, float(usd_saved))

    def snapshot(self) -> dict[str, Any]:
        """Return aggregated rolling metrics and P50/P90/P99 latencies."""
        with self._lock:
            sorted_lat = sorted(self._latencies_ms)
            total = self._total_requests
            local_ratio = round(self._local_requests / total, 4) if total else 0.0
            cache_rate = round(self._cache_hits / total, 4) if total else 0.0
            return {
                "total_requests": total,
                "local_requests": self._local_requests,
                "cloud_requests": self._cloud_requests,
                "local_offload_ratio": local_ratio,
                "cache_hits": self._cache_hits,
                "cache_hit_rate": cache_rate,
                "compaction_tokens_saved": self._compaction_tokens_saved,
                "cache_tokens_saved": self._cache_tokens_saved,
                "total_usd_saved": round(self._usd_saved, 6),
                "tier_distribution": dict(self._tier_counts),
                "latency_ms": {
                    "p50": _percentile(sorted_lat, 50.0),
                    "p90": _percentile(sorted_lat, 90.0),
                    "p99": _percentile(sorted_lat, 99.0),
                },
            }
