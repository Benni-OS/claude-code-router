"""Idempotent Claude Code .claude/settings.json, .mcp.json, and slash command injector."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_STATUS_CMD_MD = """---
description: Show claude-code-router live proxy health, circuit breaker, and local offload ratio
---

Run `claude-router doctor --json` or query `GET http://127.0.0.1:4100/health` to inspect active local/cloud routing health.
"""

_STATS_CMD_MD = """---
description: Show claude-code-router AST compaction savings, semantic cache hits, and USD saved
---

Query `GET http://127.0.0.1:4100/v1/router/metrics` or run `claude-router cache --stats` to inspect token & USD savings.
"""


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _write_json_pretty(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def inject_claude_config(
    project_dir: str | Path,
    proxy_url: str = "http://127.0.0.1:4100",
) -> dict[str, list[str]]:
    """Idempotently configure .claude/settings.json, .mcp.json, and router slash commands."""
    root = Path(project_dir).resolve()
    claude_dir = root / ".claude"
    commands_dir = claude_dir / "commands"
    commands_dir.mkdir(parents=True, exist_ok=True)

    updated: list[str] = []

    # 1. .claude/settings.json
    settings_path = claude_dir / "settings.json"
    settings = _read_json_safe(settings_path)
    env_block = settings.get("env")
    if not isinstance(env_block, dict):
        env_block = {}
    env_block["ANTHROPIC_BASE_URL"] = proxy_url
    settings["env"] = env_block
    _write_json_pretty(settings_path, settings)
    updated.append(str(settings_path))

    # 2. .mcp.json
    mcp_path = root / ".mcp.json"
    mcp_cfg = _read_json_safe(mcp_path)
    servers = mcp_cfg.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    servers["claude-code-router"] = {
        "command": sys.executable,
        "args": ["-m", "claude_code_router.cli", "mcp"],
    }
    mcp_cfg["mcpServers"] = servers
    _write_json_pretty(mcp_path, mcp_cfg)
    updated.append(str(mcp_path))

    # 3. Slash commands
    status_path = commands_dir / "router-status.md"
    stats_path = commands_dir / "router-stats.md"
    status_path.write_text(_STATUS_CMD_MD, encoding="utf-8")
    stats_path.write_text(_STATS_CMD_MD, encoding="utf-8")
    updated.extend([str(status_path), str(stats_path)])

    return {"updated_files": updated, "proxy_url": [proxy_url]}
