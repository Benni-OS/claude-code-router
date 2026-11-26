# Architecture — `claude-code-router`

`claude-code-router` is a zero-dependency, pure-stdlib Python HTTP & MCP routing layer for Claude Code (`ANTHROPIC_BASE_URL`).

## Request Pipeline

1. **Ingress (`POST /v1/messages`)**: Accepts standard Anthropic Messages API payloads from Claude Code.
2. **Complexity Scorer (`core/complexity_scorer.py`)**: Scores turn complexity in sub-millisecond time across prompt length, conversation depth, code/diff markers, tool-call weight (`Edit`/`Bash` vs `Read`/`Grep`), and architectural/security signals (`trivial`, `standard`, `frontier`).
3. **AST & Log Compactor (`core/context_compactor.py`)**: Parses Python blocks via `ast.parse` to collapse long function bodies while preserving imports, signatures, decorators, and line anchors (`# [L...-L...]`). Strips ANSI noise, collapses repeated log lines, and preserves traceback error frames.
4. **Semantic Prefix Cache (`core/semantic_cache.py`)**: Computes deterministic SHA-256 keys over normalized payloads and queries a thread-safe SQLite3 WAL (`PRAGMA journal_mode=WAL`) store with TTL expiration.
5. **Circuit Breaker & Wire Translator (`core/circuit_breaker.py`, `core/wire_translator.py`)**: Selects the healthy backend (`local` BIE/Ollama vs `anthropic` Cloud), tripping on `429`/`529` or connection errors, and translates Anthropic `/v1/messages` <-> OpenAI `/v1/chat/completions` payloads and SSE streams.
6. **Telemetry & MCP (`serve/telemetry.py`, `serve/mcp_server.py`)**: Tracks rolling P50/P90/P99 latency, local offload ratio, cache hit rate, and estimated USD saved.
