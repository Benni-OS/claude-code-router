"""Automatic fallback & rate-limit (429/529) circuit breaker for local-cloud routing."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum


class CircuitState(str, Enum):
    """Standard circuit breaker state machine."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class _BackendTracker:
    state: CircuitState = CircuitState.CLOSED
    failures: int = 0
    last_failure_at: float = 0.0
    opened_until: float = 0.0
    total_trips: int = 0


class CircuitBreaker:
    """Thread-safe circuit breaker managing failover between local GPU and Anthropic Cloud."""

    RATE_LIMIT_CODES = frozenset({429, 502, 503, 504, 529})

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_seconds = max(1.0, float(cooldown_seconds))
        self._lock = threading.RLock()
        self._backends: dict[str, _BackendTracker] = {}

    def _get(self, backend: str) -> _BackendTracker:
        if backend not in self._backends:
            self._backends[backend] = _BackendTracker()
        return self._backends[backend]

    def allow_request(self, backend: str) -> bool:
        """Return True if the backend is healthy or ready for a half-open probe."""
        now = time.monotonic()
        with self._lock:
            tracker = self._get(backend)
            if tracker.state == CircuitState.CLOSED:
                return True
            if tracker.state == CircuitState.OPEN:
                if now >= tracker.opened_until:
                    tracker.state = CircuitState.HALF_OPEN
                    return True
                return False
            return True

    def record_success(self, backend: str) -> None:
        """Reset failure counters and close circuit on a successful response."""
        with self._lock:
            tracker = self._get(backend)
            tracker.state = CircuitState.CLOSED
            tracker.failures = 0
            tracker.opened_until = 0.0

    def record_failure(
        self,
        backend: str,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> CircuitState:
        """Record a failure or rate-limit (429/529) and open the circuit if threshold is reached."""
        now = time.monotonic()
        with self._lock:
            tracker = self._get(backend)
            tracker.failures += 1
            tracker.last_failure_at = now

            is_rate_limit = status_code in self.RATE_LIMIT_CODES
            if is_rate_limit or tracker.failures >= self._failure_threshold or tracker.state == CircuitState.HALF_OPEN:
                cooldown = float(retry_after_seconds) if retry_after_seconds else self._cooldown_seconds
                tracker.state = CircuitState.OPEN
                tracker.opened_until = now + max(1.0, cooldown)
                tracker.total_trips += 1
            return tracker.state

    def select_backend(self, preferred: str, fallback: str) -> str:
        """Return preferred backend if available, otherwise fallback."""
        if self.allow_request(preferred):
            return preferred
        return fallback

    def snapshot(self) -> dict[str, dict[str, object]]:
        """Return current circuit state for all tracked backends."""
        now = time.monotonic()
        with self._lock:
            return {
                name: {
                    "state": t.state.value,
                    "failures": t.failures,
                    "total_trips": t.total_trips,
                    "cooldown_remaining_s": round(max(0.0, t.opened_until - now), 2)
                    if t.state == CircuitState.OPEN
                    else 0.0,
                }
                for name, t in self._backends.items()
            }
