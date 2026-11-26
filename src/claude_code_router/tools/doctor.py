"""Full environment & routing pipeline diagnostic (`claude-router doctor`)."""

from __future__ import annotations

import os
import platform
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

from claude_code_router import __version__
from claude_code_router.core.complexity_scorer import classify_turn
from claude_code_router.core.context_compactor import compact_code_ast
from claude_code_router.core.semantic_cache import SemanticCache
from claude_code_router.core.wire_translator import anthropic_to_openai_request
from claude_code_router.serve.health_monitor import probe_http_endpoint


def run_doctor(project_dir: str | Path = ".", probe_local: bool = True) -> dict[str, Any]:
    """Run full environment, SQLite WAL, pipeline self-test, and backend reachability diagnostics."""
    root = Path(project_dir).resolve()

    # 1. SQLite3 WAL verification on a temporary file
    wal_ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cache = SemanticCache(Path(tmp) / "probe.db")
            stats = cache.stats()
            wal_ok = stats.get("journal_mode", "").lower() == "wal"
            cache.close()
    except (sqlite3.Error, OSError):
        wal_ok = False

    # 2. Pipeline self-test (scorer + AST compactor + wire translator)
    decision = classify_turn({"messages": [{"role": "user", "content": "Fix typo in README.md"}]})
    sample_py = "def foo():\n" + "\n".join(f"    x_{i} = {i}" for i in range(25)) + "\n    return x_0\n"
    compacted_py = compact_code_ast(sample_py, max_body_lines=6)
    oai_req = anthropic_to_openai_request({"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}]})

    pipeline_ok = (
        decision.tier.value == "trivial"
        and len(compacted_py) < len(sample_py)
        and "messages" in oai_req
    )

    # 3. Claude Code config presence
    settings_exists = (root / ".claude" / "settings.json").exists()
    mcp_exists = (root / ".mcp.json").exists()

    # 4. Local backend reachability
    backends: dict[str, Any] = {}
    if probe_local:
        backends["bie"] = probe_http_endpoint("http://127.0.0.1:8080/health", timeout_s=0.5)
        backends["ollama"] = probe_http_endpoint("http://127.0.0.1:11434/api/tags", timeout_s=0.5)

    return {
        "version": __version__,
        "python": platform.python_version(),
        "executable": sys.executable,
        "zero_runtime_deps": True,
        "sqlite_wal_supported": wal_ok,
        "pipeline_self_test": "PASS" if pipeline_ok else "FAIL",
        "scorer_latency_ms": decision.latency_ms,
        "anthropic_api_key_set": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "claude_settings_injected": settings_exists,
        "mcp_json_injected": mcp_exists,
        "backends": backends,
        "overall_status": "HEALTHY" if (wal_ok and pipeline_ok) else "DEGRADED",
    }


def format_doctor_report(report: dict[str, Any]) -> str:
    """Format doctor diagnostic dictionary into a crisp human-readable report."""
    lines = [
        f"claude-code-router v{report['version']} — Environment & Pipeline Doctor",
        "=" * 64,
        f"  Python Runtime       : {report['python']} (zero runtime deps)",
        f"  SQLite3 WAL Cache    : {'OK (WAL)' if report['sqlite_wal_supported'] else 'FAIL'}",
        f"  Routing Self-Test    : {report['pipeline_self_test']} ({report['scorer_latency_ms']} ms)",
        f"  ANTHROPIC_API_KEY    : {'configured' if report['anthropic_api_key_set'] else 'not set (local/dry-run ready)'}",
        f"  .claude/settings.json: {'present' if report['claude_settings_injected'] else 'not injected (run claude-router init)'}",
        f"  .mcp.json            : {'present' if report['mcp_json_injected'] else 'not injected (run claude-router init)'}",
    ]
    for name, info in report.get("backends", {}).items():
        status = f"ONLINE (HTTP {info.get('status')})" if info.get("reachable") else "OFFLINE"
        lines.append(f"  Local {name.upper():<14} : {status}")
    lines.append("=" * 64)
    lines.append(f"  Overall Status       : {report['overall_status']}")
    return "\n".join(lines)
