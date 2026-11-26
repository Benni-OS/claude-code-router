"""Integrity gate verifying claude-code-router end-to-end without external dependencies."""

from __future__ import annotations

import json
import sys
import urllib.request

from claude_code_router.core.circuit_breaker import CircuitBreaker, CircuitState
from claude_code_router.core.complexity_scorer import ComplexityTier, classify_turn
from claude_code_router.core.context_compactor import compact_messages_payload
from claude_code_router.core.wire_translator import (
    anthropic_to_openai_request,
    openai_to_anthropic_response,
)
from claude_code_router.serve.mcp_server import handle_mcp_request
from claude_code_router.serve.proxy_server import create_proxy_server
from claude_code_router.tools.doctor import run_doctor


def main() -> int:
    # 1. Doctor check
    doc = run_doctor(probe_local=False)
    assert doc["overall_status"] == "HEALTHY", f"Doctor failed: {doc}"

    # 2. Complexity scorer tiers
    d_triv = classify_turn({"messages": [{"role": "user", "content": "Fix typo in comment"}]})
    assert d_triv.tier == ComplexityTier.TRIVIAL
    d_front = classify_turn(
        {
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "messages": [
                {
                    "role": "user",
                    "content": "Architect a distributed zero-trust security audit for race conditions and deadlocks",
                }
            ],
        }
    )
    assert d_front.tier == ComplexityTier.FRONTIER

    # 3. AST compaction
    code = "def heavy(x: int) -> int:\n" + "\n".join(f"    v_{i} = x + {i}" for i in range(25)) + "\n    return v_0\n"
    _, stats = compact_messages_payload({"messages": [{"role": "user", "content": f"```python\n{code}\n```"}]})
    assert stats.saved_chars > 0, "Expected AST compaction savings"

    # 4. Wire translator roundtrip
    oai = anthropic_to_openai_request({"model": "claude-sonnet-4-6", "system": "Be concise", "messages": [{"role": "user", "content": "hi"}]})
    assert oai["messages"][0]["role"] == "system"
    anth = openai_to_anthropic_response({"id": "c1", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}, requested_model="claude-sonnet-4-6")
    assert anth["content"][0]["text"] == "ok"

    # 5. Circuit breaker failover
    cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0)
    state = cb.record_failure("local", status_code=429)
    assert state == CircuitState.OPEN
    assert cb.select_backend("local", "anthropic") == "anthropic"

    # 6. Proxy server E2E (cache miss -> cache hit)
    srv = create_proxy_server(host="127.0.0.1", port=0, dry_run=True)
    srv.start_background()
    try:
        payload = json.dumps({"model": "claude-opus-4-6", "messages": [{"role": "user", "content": "ping"}]}).encode("utf-8")
        req1 = urllib.request.Request(f"{srv.base_url}/v1/messages", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req1, timeout=5) as r1:
            assert r1.headers.get("X-Router-Cache") == "MISS"
        req2 = urllib.request.Request(f"{srv.base_url}/v1/messages", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req2, timeout=5) as r2:
            assert r2.headers.get("X-Router-Cache") == "HIT"
    finally:
        srv.stop()

    # 7. MCP tools/list
    mcp_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert mcp_resp and len(mcp_resp["result"]["tools"]) == 4

    print("ALL ROUTER INTEGRITY GATES PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
