"""Tests for wire_translator and threaded HTTP proxy_server."""

from __future__ import annotations

import json
import urllib.request

from claude_code_router.core.wire_translator import (
    anthropic_to_openai_request,
    estimate_messages_tokens,
    openai_sse_to_anthropic_sse,
    openai_to_anthropic_response,
)
from claude_code_router.serve.proxy_server import create_proxy_server


def test_anthropic_to_openai_request_with_system_and_tools() -> None:
    payload = {
        "model": "claude-sonnet-4-6",
        "system": [{"type": "text", "text": "Be concise."}],
        "max_tokens": 1024,
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
            }
        ],
        "messages": [
            {"role": "user", "content": "Read main.py"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "main.py"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "print('ok')"}],
            },
        ],
    }
    oai = anthropic_to_openai_request(payload, target_model="bie/cyber-tiel-coder-35b")
    assert oai["model"] == "bie/cyber-tiel-coder-35b"
    assert oai["messages"][0] == {"role": "system", "content": "Be concise."}
    assert oai["tools"][0]["function"]["name"] == "read_file"
    assert oai["messages"][2]["tool_calls"][0]["id"] == "call_1"
    assert oai["messages"][3]["role"] == "tool"


def test_openai_to_anthropic_response_with_tool_calls() -> None:
    oai_resp = {
        "id": "chatcmpl-123",
        "model": "bie/local",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Running tool.",
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"cmd":"ls"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 25},
    }
    anth = openai_to_anthropic_response(oai_resp, requested_model="claude-sonnet-4-6")
    assert anth["type"] == "message"
    assert anth["stop_reason"] == "tool_use"
    assert anth["content"][0]["text"] == "Running tool."
    assert anth["content"][1]["type"] == "tool_use"
    assert anth["content"][1]["input"] == {"cmd": "ls"}
    assert anth["usage"] == {"input_tokens": 120, "output_tokens": 25}


def test_openai_sse_to_anthropic_sse_stream() -> None:
    chunks = [
        'data: {"choices":[{"delta":{"content":"Hello "}}]}',
        'data: {"choices":[{"delta":{"content":"world!"},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]
    events = "".join(openai_sse_to_anthropic_sse(chunks, message_id="msg_test"))
    assert "event: message_start" in events
    assert "event: content_block_delta" in events
    assert '"text":"Hello "' in events
    assert "event: message_stop" in events


def test_estimate_messages_tokens_positive() -> None:
    toks = estimate_messages_tokens({"messages": [{"role": "user", "content": "hello world " * 20}]})
    assert toks >= 50


def test_proxy_server_health_and_count_tokens() -> None:
    srv = create_proxy_server(host="127.0.0.1", port=0, dry_run=True)
    srv.start_background()
    try:
        with urllib.request.urlopen(f"{srv.base_url}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"

        req = urllib.request.Request(
            f"{srv.base_url}/v1/messages/count_tokens",
            data=json.dumps({"messages": [{"role": "user", "content": "count these tokens"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["input_tokens"] > 0
    finally:
        srv.stop()


def test_proxy_server_messages_cache_miss_then_hit_and_metrics() -> None:
    srv = create_proxy_server(host="127.0.0.1", port=0, dry_run=True)
    srv.start_background()
    try:
        body = json.dumps({"model": "claude-opus-4-6", "messages": [{"role": "user", "content": "Fix typo"}]}).encode("utf-8")
        req1 = urllib.request.Request(f"{srv.base_url}/v1/messages", data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req1, timeout=5) as r1:
            assert r1.headers.get("X-Router-Cache") == "MISS"
            assert r1.headers.get("X-Router-Tier") == "trivial"

        req2 = urllib.request.Request(f"{srv.base_url}/v1/messages", data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req2, timeout=5) as r2:
            assert r2.headers.get("X-Router-Cache") == "HIT"

        with urllib.request.urlopen(f"{srv.base_url}/v1/router/metrics", timeout=5) as mresp:
            metrics = json.loads(mresp.read().decode("utf-8"))
            assert metrics["total_requests"] == 2
            assert metrics["cache_hits"] == 1
            assert metrics["cache_hit_rate"] == 0.5
    finally:
        srv.stop()


def test_proxy_server_rejects_invalid_json_with_400() -> None:
    srv = create_proxy_server(host="127.0.0.1", port=0, dry_run=True)
    srv.start_background()
    try:
        req = urllib.request.Request(
            f"{srv.base_url}/v1/messages",
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("Expected HTTPError 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        srv.stop()
