"""CLI entrypoint for claude-code-router (`claude-router`)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from claude_code_router import __version__
from claude_code_router.core.complexity_scorer import RoutingConfig, classify_turn
from claude_code_router.core.context_compactor import compact_messages_payload
from claude_code_router.core.injector import inject_claude_config
from claude_code_router.core.semantic_cache import SemanticCache
from claude_code_router.serve.mcp_server import run_mcp_stdio
from claude_code_router.serve.proxy_server import create_proxy_server
from claude_code_router.tools.bench_matrix import format_matrix_report, run_benchmark_matrix
from claude_code_router.tools.doctor import format_doctor_report, run_doctor


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="claude-router",
        description="Hybrid Local-Cloud Model Router & AST Context Compactor for Claude Code",
    )
    parser.add_argument("--version", action="version", version=f"claude-code-router {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="Inject .claude/settings.json, .mcp.json, and slash commands")
    p_init.add_argument("--project-dir", default=".", help="Target project directory")
    p_init.add_argument("--proxy-url", default="http://127.0.0.1:4100", help="Router proxy URL")

    # serve
    p_serve = sub.add_parser("serve", help="Start the Anthropic-compatible HTTP routing proxy")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=4100)
    p_serve.add_argument("--db", default=".claude/router_cache.db")
    p_serve.add_argument("--dry-run", action="store_true", help="Serve deterministic dry-run responses offline")

    # route
    p_route = sub.add_parser("route", help="Classify a prompt and inspect routing decision")
    p_route.add_argument("prompt", help="Prompt text to classify")
    p_route.add_argument("--no-local", action="store_true", help="Simulate offline local GPU")
    p_route.add_argument("--json", action="store_true", dest="as_json")

    # compact
    p_compact = sub.add_parser("compact", help="Compact a code or log file using AST/log compaction")
    p_compact.add_argument("file", help="Path to file to compact")
    p_compact.add_argument("--max-body-lines", type=int, default=8)

    # cache
    p_cache = sub.add_parser("cache", help="Inspect or clear the SQLite3 WAL semantic cache")
    p_cache.add_argument("--db", default=".claude/router_cache.db")
    p_cache.add_argument("--stats", action="store_true")
    p_cache.add_argument("--clear", action="store_true")

    # mcp
    sub.add_parser("mcp", help="Start the JSON-RPC 2.0 stdio MCP server")

    # doctor
    p_doc = sub.add_parser("doctor", help="Run environment & routing pipeline diagnostics")
    p_doc.add_argument("--project-dir", default=".")
    p_doc.add_argument("--no-probe", action="store_true")
    p_doc.add_argument("--json", action="store_true", dest="as_json")

    # matrix
    p_mat = sub.add_parser("matrix", help="Run multi-scale scorer, AST compactor & cache benchmark matrix")
    p_mat.add_argument("--scales", nargs="+", type=int, default=[2, 8, 24])
    p_mat.add_argument("--reps", type=int, default=5)
    p_mat.add_argument("--json", action="store_true", dest="as_json")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "init":
        res = inject_claude_config(args.project_dir, proxy_url=args.proxy_url)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "serve":
        srv = create_proxy_server(host=args.host, port=args.port, dry_run=args.dry_run, db_path=args.db)
        print(f"claude-code-router listening on {srv.base_url} (dry_run={args.dry_run})", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.stop()
        return 0

    if args.command == "route":
        cfg = RoutingConfig(local_available=not args.no_local)
        decision = classify_turn({"messages": [{"role": "user", "content": args.prompt}]}, config=cfg)
        data = asdict(decision)
        data["tier"] = decision.tier.value
        if args.as_json:
            print(json.dumps(data, indent=2))
        else:
            print(
                f"tier={decision.tier.value} score={decision.score} "
                f"model={decision.target_model} provider={decision.provider} "
                f"usd_saved=${decision.usd_saved:.6f} latency={decision.latency_ms}ms "
                f"reason=({decision.reason})"
            )
        return 0

    if args.command == "compact":
        raw = Path(args.file).read_text(encoding="utf-8", errors="replace")
        wrapped = f"```python\n{raw}\n```" if args.file.endswith(".py") else raw
        compacted_payload, stats = compact_messages_payload(
            {"messages": [{"role": "user", "content": wrapped}]},
            max_body_lines=args.max_body_lines,
        )
        print(compacted_payload["messages"][0]["content"])
        print(f"\n--- Compaction Stats: {asdict(stats)} ---", file=sys.stderr)
        return 0

    if args.command == "cache":
        cache = SemanticCache(args.db)
        try:
            if args.clear:
                removed = cache.clear()
                print(json.dumps({"cleared_entries": removed}))
            else:
                print(json.dumps(cache.stats(), indent=2))
        finally:
            cache.close()
        return 0

    if args.command == "mcp":
        run_mcp_stdio()
        return 0

    if args.command == "doctor":
        report = run_doctor(project_dir=args.project_dir, probe_local=not args.no_probe)
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_doctor_report(report))
        return 0

    if args.command == "matrix":
        report = run_benchmark_matrix(scales=args.scales, reps=args.reps)
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_matrix_report(report))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
