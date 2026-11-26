"""Tests for MCP server, telemetry, health monitor, doctor, and bench_matrix."""

from __future__ import annotations

import io
import json

from claude_code_router.serve.health_monitor import check_system_health
from claude_code_router.serve.mcp_server import handle_mcp_request, run_mcp_stdio
from claude_code_router.serve.telemetry import TelemetryCollector
from claude_code_router.tools.bench_matrix import format_matrix_report, run_benchmark_matrix
from claude_code_router.tools.doctor import format_doctor_report, run_doctor


def test_mcp_initialize_and_tools_list() -> None:
    init_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "claude-code-router"

    list_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert names == {
        "router_classify_turn",
        "router_compact_context",
        "router_cache_stats",
        "router_estimate_savings",
    }


def test_mcp_tool_calls_and_stdio_loop() -> None:
    requests = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "router_classify_turn", "arguments": {"prompt": "Fix typo"}}}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "router_estimate_savings", "arguments": {"model": "bie/local", "input_tokens": 2000}}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    ]
    stdin = io.StringIO("\n".join(requests) + "\n")
    stdout = io.StringIO()
    run_mcp_stdio(stdin=stdin, stdout=stdout)

    lines = [json.loads(ln) for ln in stdout.getvalue().strip().splitlines()]
    assert len(lines) == 2
    r1 = json.loads(lines[0]["result"]["content"][0]["text"])
    assert r1["tier"] == "trivial"
    r2 = json.loads(lines[1]["result"]["content"][0]["text"])
    assert r2["usd_saved"] > 0


def test_telemetry_percentiles_and_ratios() -> None:
    tel = TelemetryCollector(window_size=50)
    for lat in [0.1, 0.2, 0.3, 0.4, 0.5]:
        tel.record_turn("trivial", "local", lat, cache_hit=False, compaction_tokens_saved=100, usd_saved=0.02)
    tel.record_turn("frontier", "anthropic", 1.2, cache_hit=True, cache_tokens_saved=500, usd_saved=0.0)

    snap = tel.snapshot()
    assert snap["total_requests"] == 6
    assert snap["local_requests"] == 5
    assert snap["cache_hits"] == 1
    assert snap["latency_ms"]["p50"] >= 0.3
    assert snap["latency_ms"]["p99"] >= 0.5
    assert snap["total_usd_saved"] > 0


def test_health_monitor_without_probing() -> None:
    health = check_system_health(probe_backends=False)
    assert health["status"] == "ok"


def test_doctor_report_formatting() -> None:
    report = run_doctor(probe_local=False)
    text = format_doctor_report(report)
    assert "HEALTHY" in text
    assert "SQLite3 WAL Cache" in text


def test_benchmark_matrix_and_formatting() -> None:
    report = run_benchmark_matrix(scales=[2, 6], reps=2)
    table = format_matrix_report(report)
    assert "| 2 |" in table
    assert "| 6 |" in table
