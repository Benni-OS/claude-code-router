"""Lightweight threaded HTTP proxy server for Claude Code (/v1/messages)."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from claude_code_router.core.circuit_breaker import CircuitBreaker
from claude_code_router.core.complexity_scorer import RoutingConfig, classify_turn
from claude_code_router.core.context_compactor import compact_messages_payload
from claude_code_router.core.semantic_cache import SemanticCache
from claude_code_router.core.wire_translator import (
    anthropic_to_openai_request,
    estimate_messages_tokens,
    openai_to_anthropic_response,
)
from claude_code_router.serve.health_monitor import check_system_health
from claude_code_router.serve.telemetry import TelemetryCollector


class RouterContext:
    """Shared state for the threaded HTTP proxy handler."""

    def __init__(
        self,
        cache: SemanticCache | None = None,
        breaker: CircuitBreaker | None = None,
        telemetry: TelemetryCollector | None = None,
        routing_config: RoutingConfig | None = None,
        local_openai_url: str = "http://127.0.0.1:8080/v1/chat/completions",
        anthropic_api_url: str = "https://api.anthropic.com/v1/messages",
        dry_run: bool = False,
    ) -> None:
        self.cache = cache or SemanticCache()
        self.breaker = breaker or CircuitBreaker()
        self.telemetry = telemetry or TelemetryCollector()
        self.routing_config = routing_config or RoutingConfig()
        self.local_openai_url = local_openai_url
        self.anthropic_api_url = anthropic_api_url
        self.dry_run = dry_run


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float = 30.0) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(raw)
        except json.JSONDecodeError:
            err_json = {"error": {"message": raw}}
        return exc.code, err_json


def _build_dry_run_response(model: str, tier: str, compacted_tokens: int, reason: str) -> dict[str, Any]:
    return {
        "id": f"msg_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [
            {
                "type": "text",
                "text": f"[claude-code-router dry-run] routed tier={tier} model={model} ({reason}); compacted_tokens={compacted_tokens}",
            }
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": compacted_tokens, "output_tokens": 32},
    }


def _make_handler(ctx: RouterContext) -> type[BaseHTTPRequestHandler]:
    class _RouterHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            # Suppress noisy stderr logging during unit tests and MCP stdio
            return

        def _send_json(self, status: int, data: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else None
            except (json.JSONDecodeError, UnicodeDecodeError):
                return None

        def do_GET(self) -> None:
            if self.path == "/health":
                health = check_system_health(
                    cache=ctx.cache,
                    breaker=ctx.breaker,
                    probe_backends=not ctx.dry_run,
                )
                self._send_json(200, health)
                return
            if self.path == "/v1/router/metrics":
                metrics = ctx.telemetry.snapshot()
                metrics["cache"] = ctx.cache.stats()
                metrics["circuits"] = ctx.breaker.snapshot()
                self._send_json(200, metrics)
                return
            self._send_json(404, {"error": {"type": "not_found", "message": f"Unknown path: {self.path}"}})

        def do_POST(self) -> None:
            payload = self._read_json_body()
            if payload is None:
                self._send_json(400, {"error": {"type": "invalid_request_error", "message": "Invalid JSON body"}})
                return

            if self.path == "/v1/messages/count_tokens":
                count = estimate_messages_tokens(payload)
                self._send_json(200, {"input_tokens": count})
                return

            if self.path != "/v1/messages":
                self._send_json(404, {"error": {"type": "not_found", "message": f"Unknown path: {self.path}"}})
                return

            # 1. Complexity scoring
            decision = classify_turn(payload, config=ctx.routing_config)

            # 2. AST & log compaction
            compacted_payload, comp_stats = compact_messages_payload(payload)
            compacted_tokens = estimate_messages_tokens(compacted_payload)

            # 3. Semantic cache lookup
            cache_key = SemanticCache.compute_key(compacted_payload, target_model=decision.target_model)
            cached = ctx.cache.get(cache_key)
            if cached is not None:
                ctx.telemetry.record_turn(
                    tier=decision.tier.value,
                    provider="cache",
                    latency_ms=decision.latency_ms,
                    cache_hit=True,
                    compaction_tokens_saved=comp_stats.estimated_tokens_saved,
                    cache_tokens_saved=cached.tokens_saved,
                    usd_saved=decision.usd_saved,
                )
                self._send_json(
                    200,
                    cached.response,
                    extra_headers={
                        "X-Router-Cache": "HIT",
                        "X-Router-Tier": decision.tier.value,
                        "X-Router-Model": decision.target_model,
                    },
                )
                return

            # 4. Dry-run or upstream dispatch with circuit breaker
            backend = ctx.breaker.select_backend(decision.provider, "anthropic" if decision.provider == "local" else "local")
            if ctx.dry_run:
                resp_data = _build_dry_run_response(
                    model=decision.target_model,
                    tier=decision.tier.value,
                    compacted_tokens=compacted_tokens,
                    reason=decision.reason,
                )
                ctx.cache.put(cache_key, decision.target_model, resp_data, tokens_saved=compacted_tokens)
                ctx.telemetry.record_turn(
                    tier=decision.tier.value,
                    provider=backend,
                    latency_ms=decision.latency_ms,
                    cache_hit=False,
                    compaction_tokens_saved=comp_stats.estimated_tokens_saved,
                    usd_saved=decision.usd_saved,
                )
                self._send_json(
                    200,
                    resp_data,
                    extra_headers={
                        "X-Router-Cache": "MISS",
                        "X-Router-Tier": decision.tier.value,
                        "X-Router-Model": decision.target_model,
                    },
                )
                return

            status_code, resp_data = self._dispatch_upstream(backend, compacted_payload, decision.target_model)
            if status_code >= 400:
                ctx.breaker.record_failure(backend, status_code=status_code)
                self._send_json(status_code, resp_data)
                return

            ctx.breaker.record_success(backend)
            ctx.cache.put(cache_key, decision.target_model, resp_data, tokens_saved=compacted_tokens)
            ctx.telemetry.record_turn(
                tier=decision.tier.value,
                provider=backend,
                latency_ms=decision.latency_ms,
                cache_hit=False,
                compaction_tokens_saved=comp_stats.estimated_tokens_saved,
                usd_saved=decision.usd_saved,
            )
            self._send_json(
                200,
                resp_data,
                extra_headers={
                    "X-Router-Cache": "MISS",
                    "X-Router-Tier": decision.tier.value,
                    "X-Router-Model": decision.target_model,
                },
            )

        def _dispatch_upstream(self, backend: str, payload: dict[str, Any], target_model: str) -> tuple[int, dict[str, Any]]:
            if backend == "local":
                oai_req = anthropic_to_openai_request(payload, target_model=target_model)
                try:
                    status, oai_resp = _post_json(
                        ctx.local_openai_url,
                        oai_req,
                        {"Content-Type": "application/json"},
                    )
                except (urllib.error.URLError, OSError, TimeoutError) as exc:
                    return 503, {"error": {"type": "api_error", "message": f"Local backend unreachable: {exc}"}}
                if status >= 400:
                    return status, oai_resp
                return status, openai_to_anthropic_response(oai_resp, requested_model=target_model)

            api_key = self.headers.get("x-api-key") or os.environ.get("ANTHROPIC_API_KEY", "")
            headers = {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": self.headers.get("anthropic-version", "2023-06-01"),
            }
            cloud_payload = dict(payload)
            cloud_payload["model"] = target_model
            try:
                return _post_json(ctx.anthropic_api_url, cloud_payload, headers)
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                return 502, {"error": {"type": "api_error", "message": f"Anthropic upstream error: {exc}"}}

    return _RouterHandler


class RouterProxyServer:
    """Managed threaded HTTP proxy server."""

    def __init__(self, host: str = "127.0.0.1", port: int = 4100, ctx: RouterContext | None = None) -> None:
        self.ctx = ctx or RouterContext()
        self._httpd = ThreadingHTTPServer((host, port), _make_handler(self.ctx))
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[0], self._httpd.server_address[1]
        return f"http://{host}:{port}"

    def start_background(self) -> None:
        """Start serving in a daemon thread."""
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        """Block and serve HTTP requests until interrupted."""
        self._httpd.serve_forever()

    def stop(self) -> None:
        """Shut down HTTP server cleanly."""
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def create_proxy_server(
    host: str = "127.0.0.1",
    port: int = 4100,
    dry_run: bool = False,
    db_path: str = ":memory:",
) -> RouterProxyServer:
    """Factory creating a configured RouterProxyServer."""
    ctx = RouterContext(cache=SemanticCache(db_path=db_path), dry_run=dry_run)
    return RouterProxyServer(host=host, port=port, ctx=ctx)
