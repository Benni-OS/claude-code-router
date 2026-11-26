"""Zero-dependency JSON-RPC 2.0 stdio MCP server for claude-code-router."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from typing import Any, TextIO

from claude_code_router import __version__
from claude_code_router.core.complexity_scorer import classify_turn, estimate_cost_usd
from claude_code_router.core.context_compactor import compact_messages_payload
from claude_code_router.core.semantic_cache import SemanticCache

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "router_classify_turn",
        "description": "Classify a Claude Code turn into trivial/standard/frontier and select optimal local or cloud model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "User prompt text"},
                "tools": {"type": "array", "items": {"type": "string"}, "description": "Optional tool names"},
                "local_available": {"type": "boolean", "default": True},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "router_compact_context",
        "description": "Compact Python code blocks and log/traceback outputs using AST-aware compaction.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Code or log content to compact"},
                "max_body_lines": {"type": "integer", "default": 8},
                "max_log_lines": {"type": "integer", "default": 45},
            },
            "required": ["content"],
        },
    },
    {
        "name": "router_cache_stats",
        "description": "Return SQLite3 WAL semantic prefix cache statistics.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "router_estimate_savings",
        "description": "Estimate USD saved by routing a turn to a target model instead of Claude Opus.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "input_tokens": {"type": "integer"},
                "output_tokens": {"type": "integer", "default": 512},
            },
            "required": ["model", "input_tokens"],
        },
    },
]


def handle_mcp_request(request: dict[str, Any], cache: SemanticCache | None = None) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP request and return a response dict (or None for notifications)."""
    req_id = request.get("id")
    method = str(request.get("method", ""))
    params = request.get("params") or {}

    if method == "notifications/initialized" or req_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "claude-code-router", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _TOOLS}}

    if method == "tools/call":
        name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        result_data = _dispatch_tool(name, args, cache)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": json.dumps(result_data, ensure_ascii=False)}]},
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _dispatch_tool(name: str, args: dict[str, Any], cache: SemanticCache | None) -> dict[str, Any]:
    if name == "router_classify_turn":
        prompt = str(args.get("prompt", ""))
        tools = [{"type": "tool_use", "name": str(t), "id": "t1", "input": {}} for t in args.get("tools", [])]
        payload: dict[str, Any] = {"messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, *tools]}]}
        decision = classify_turn(payload)
        data = asdict(decision)
        data["tier"] = decision.tier.value
        return data

    if name == "router_compact_context":
        content = str(args.get("content", ""))
        max_body = int(args.get("max_body_lines", 8))
        max_log = int(args.get("max_log_lines", 45))
        compacted_payload, stats = compact_messages_payload(
            {"messages": [{"role": "user", "content": content}]},
            max_body_lines=max_body,
            max_log_lines=max_log,
        )
        return {
            "compacted_content": compacted_payload["messages"][0]["content"],
            "stats": asdict(stats),
        }

    if name == "router_cache_stats":
        active_cache = cache or SemanticCache()
        return active_cache.stats()

    if name == "router_estimate_savings":
        model = str(args.get("model", "claude-sonnet-4-6"))
        in_tok = int(args.get("input_tokens", 1000))
        out_tok = int(args.get("output_tokens", 512))
        target_cost = estimate_cost_usd(model, in_tok, out_tok)
        opus_cost = estimate_cost_usd("claude-opus-4-6", in_tok, out_tok)
        return {
            "model": model,
            "target_cost_usd": target_cost,
            "opus_baseline_usd": opus_cost,
            "usd_saved": round(max(0.0, opus_cost - target_cost), 6),
        }

    return {"error": f"Unknown tool: {name}"}


def run_mcp_stdio(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    cache: SemanticCache | None = None,
) -> None:
    """Run the JSON-RPC 2.0 MCP server loop over stdio."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    active_cache = cache or SemanticCache()

    for line in in_stream:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            req = json.loads(stripped)
        except json.JSONDecodeError:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            out_stream.write(json.dumps(err) + "\n")
            out_stream.flush()
            continue

        resp = handle_mcp_request(req, cache=active_cache)
        if resp is not None:
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
