"""SQLite3 WAL prefix & tool-result semantic cache with SHA-256 keys and TTL."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CacheEntry:
    """Cached response payload returned on a semantic cache hit."""

    cache_key: str
    model: str
    response: dict[str, Any]
    tokens_saved: int
    created_at: float
    expires_at: float
    hit_count: int


class SemanticCache:
    """Thread-safe SQLite3 WAL cache for deduplicating repeated Claude Code turns & tool outputs."""

    def __init__(self, db_path: str | Path = ":memory:", default_ttl_seconds: int = 3600) -> None:
        self._db_path = str(db_path)
        self._default_ttl = max(1, int(default_ttl_seconds))
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    tokens_saved INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_expires ON cache_entries(expires_at)"
            )
            self._conn.commit()

    @staticmethod
    def compute_key(payload: dict[str, Any], target_model: str = "") -> str:
        """Compute deterministic SHA-256 cache key for a normalized request payload."""
        canonical = {
            "model": target_model or str(payload.get("model", "")),
            "system": payload.get("system", ""),
            "messages": payload.get("messages", []),
            "tools": payload.get("tools", []),
            "temperature": payload.get("temperature", 0.0),
        }
        raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> CacheEntry | None:
        """Fetch an unexpired entry and increment its hit counter."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM cache_entries WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                self._conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (cache_key,))
                self._conn.commit()
                return None

            new_hits = int(row["hit_count"]) + 1
            self._conn.execute(
                "UPDATE cache_entries SET hit_count = ? WHERE cache_key = ?",
                (new_hits, cache_key),
            )
            self._conn.commit()
            return CacheEntry(
                cache_key=str(row["cache_key"]),
                model=str(row["model"]),
                response=json.loads(str(row["response_json"])),
                tokens_saved=int(row["tokens_saved"]),
                created_at=float(row["created_at"]),
                expires_at=float(row["expires_at"]),
                hit_count=new_hits,
            )

    def put(
        self,
        cache_key: str,
        model: str,
        response: dict[str, Any],
        tokens_saved: int = 0,
        ttl_seconds: int | None = None,
    ) -> None:
        """Insert or replace a cached response with TTL."""
        now = time.time()
        ttl = self._default_ttl if ttl_seconds is None else max(1, int(ttl_seconds))
        expires_at = now + ttl
        serialized = json.dumps(response, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO cache_entries (cache_key, model, response_json, tokens_saved, created_at, expires_at, hit_count)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    model = excluded.model,
                    response_json = excluded.response_json,
                    tokens_saved = excluded.tokens_saved,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at,
                    hit_count = 0
                """,
                (cache_key, model, serialized, max(0, int(tokens_saved)), now, expires_at),
            )
            self._conn.commit()

    def invalidate(self, cache_key: str) -> bool:
        """Delete a specific cache key."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (cache_key,))
            self._conn.commit()
            return cur.rowcount > 0

    def purge_expired(self) -> int:
        """Remove all expired entries and return deleted row count."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute("DELETE FROM cache_entries WHERE expires_at <= ?", (now,))
            self._conn.commit()
            return cur.rowcount

    def clear(self) -> int:
        """Clear all cache entries."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM cache_entries")
            self._conn.commit()
            return cur.rowcount

    def stats(self) -> dict[str, Any]:
        """Return SQLite WAL cache statistics."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS entries,
                    COALESCE(SUM(hit_count), 0) AS total_hits,
                    COALESCE(SUM(hit_count * tokens_saved), 0) AS total_tokens_saved
                FROM cache_entries
                WHERE expires_at > ?
                """,
                (now,),
            ).fetchone()
            mode_row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            journal_mode = str(mode_row[0]) if mode_row else "unknown"
            return {
                "db_path": self._db_path,
                "journal_mode": journal_mode,
                "entries": int(row["entries"]) if row else 0,
                "total_hits": int(row["total_hits"]) if row else 0,
                "total_tokens_saved": int(row["total_tokens_saved"]) if row else 0,
            }

    def close(self) -> None:
        """Close underlying SQLite connection."""
        with self._lock:
            self._conn.close()
