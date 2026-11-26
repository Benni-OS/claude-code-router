"""Tests for injector and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

from claude_code_router.cli import main
from claude_code_router.core.injector import inject_claude_config


def test_inject_claude_config_is_idempotent_and_preserves_existing(tmp_path: Path) -> None:
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir(parents=True)
    (claude_dir / "settings.json").write_text(json.dumps({"permissions": {"allow": ["Read"]}, "env": {"FOO": "bar"}}), encoding="utf-8")
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"other": {"command": "echo"}}}), encoding="utf-8")

    inject_claude_config(tmp_path, proxy_url="http://127.0.0.1:4100")
    inject_claude_config(tmp_path, proxy_url="http://127.0.0.1:4100")

    settings = json.loads((claude_dir / "settings.json").read_text(encoding="utf-8"))
    assert settings["permissions"] == {"allow": ["Read"]}
    assert settings["env"]["FOO"] == "bar"
    assert settings["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:4100"

    mcp_cfg = json.loads((tmp_path / ".mcp.json").read_text(encoding="utf-8"))
    assert "other" in mcp_cfg["mcpServers"]
    assert "claude-code-router" in mcp_cfg["mcpServers"]
    assert (claude_dir / "commands" / "router-status.md").exists()
    assert (claude_dir / "commands" / "router-stats.md").exists()


def test_cli_route_json(capsys: object) -> None:
    rc = main(["route", "Fix typo in docstring", "--json"])
    assert rc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    data = json.loads(captured.out)
    assert data["tier"] == "trivial"


def test_cli_compact_file(tmp_path: Path, capsys: object) -> None:
    py_file = tmp_path / "sample.py"
    py_file.write_text("def fn():\n" + "\n".join(f"    a_{i} = {i}" for i in range(20)) + "\n    return a_0\n", encoding="utf-8")
    rc = main(["compact", str(py_file), "--max-body-lines", "5"])
    assert rc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "def fn():" in captured.out
    assert "[L" in captured.out


def test_cli_cache_stats_and_clear(tmp_path: Path, capsys: object) -> None:
    db = tmp_path / "cli_cache.db"
    assert main(["cache", "--db", str(db), "--stats"]) == 0
    out1 = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out1["journal_mode"].lower() == "wal"
    assert main(["cache", "--db", str(db), "--clear"]) == 0
    out2 = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out2["cleared_entries"] == 0


def test_cli_doctor_json(capsys: object) -> None:
    rc = main(["doctor", "--no-probe", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert data["overall_status"] == "HEALTHY"
    assert data["zero_runtime_deps"] is True


def test_cli_matrix_json(capsys: object) -> None:
    rc = main(["matrix", "--scales", "2", "4", "--reps", "2", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert len(data["rows"]) == 2
