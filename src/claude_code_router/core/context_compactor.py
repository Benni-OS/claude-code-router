"""AST-aware Python code & log compactor preserving signatures, line numbers, and error frames."""

from __future__ import annotations

import ast
import copy
import re
from dataclasses import dataclass
from typing import Any

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mGKHF]")
_ERROR_FRAME_RE = re.compile(
    r"(Traceback \(most recent call last\)|^\s*File \".*\", line \d+|"
    r"^\s*at\s+.*:\d+|Error:|Exception:|FAILED|AssertionError|panic:)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CompactionStats:
    """Token and character savings produced by AST/log compaction."""

    original_chars: int
    compacted_chars: int
    saved_chars: int
    estimated_tokens_saved: int
    savings_ratio: float
    segments_compacted: int


def _compact_python_block(source: str, max_body_lines: int = 8) -> str:
    """Compact Python source using AST while preserving imports, signatures, and line numbers."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return compact_log_text(source, max_lines=40)

    lines = source.splitlines()
    keep_ranges: list[tuple[int, int, str | None]] = []

    for node in tree.body:
        start = node.lineno
        end = getattr(node, "end_lineno", start)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            keep_ranges.append((start, end, None))
            continue

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig_end = node.body[0].lineno - 1 if node.body else end
            body_len = end - sig_end
            if body_len > max_body_lines:
                keep_ranges.append((start, sig_end, f"    # [L{sig_end + 1}-L{end}: compacted {body_len} lines] ..."))
            else:
                keep_ranges.append((start, end, None))
            continue

        if isinstance(node, ast.ClassDef):
            header_end = node.body[0].lineno - 1 if node.body else end
            keep_ranges.append((start, header_end, None))
            for item in node.body:
                istart = item.lineno
                iend = getattr(item, "end_lineno", istart)
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.body:
                    isig_end = item.body[0].lineno - 1
                    ibody_len = iend - isig_end
                    if ibody_len > max_body_lines:
                        keep_ranges.append(
                            (istart, isig_end, f"        # [L{isig_end + 1}-L{iend}: compacted {ibody_len} lines] ...")
                        )
                        continue
                keep_ranges.append((istart, iend, None))
            continue

        if end - start + 1 > max_body_lines:
            keep_ranges.append((start, start + 2, f"# [L{start + 3}-L{end}: compacted {end - start - 2} lines] ..."))
        else:
            keep_ranges.append((start, end, None))

    if not keep_ranges:
        return source

    out: list[str] = []
    for start, end, placeholder in keep_ranges:
        slice_lines = lines[max(0, start - 1) : min(len(lines), end)]
        for idx, raw_line in enumerate(slice_lines, start=start):
            stripped = raw_line.rstrip()
            if not stripped:
                continue
            out.append(stripped)
        if placeholder:
            out.append(placeholder)

    compacted = "\n".join(out)
    return compacted if len(compacted) < len(source) else source


def compact_code_ast(source: str, max_body_lines: int = 8) -> str:
    """Public wrapper to compact Python code via AST without losing signatures or line anchors."""
    if not source or len(source) < 120:
        return source
    return _compact_python_block(source, max_body_lines=max_body_lines)


def compact_log_text(text: str, max_lines: int = 45) -> str:
    """Strip ANSI codes, collapse repeated log lines, and preserve error frames."""
    if not text:
        return text

    cleaned = _ANSI_RE.sub("", text)
    raw_lines = [ln.rstrip() for ln in cleaned.splitlines() if ln.strip()]
    if not raw_lines:
        return ""

    # Deduplicate consecutive identical lines
    deduped: list[str] = []
    prev: str | None = None
    repeat_count = 0
    for ln in raw_lines:
        if ln == prev:
            repeat_count += 1
            continue
        if prev is not None and repeat_count > 0:
            deduped.append(f"  [repeated {repeat_count} more times]")
            repeat_count = 0
        deduped.append(ln)
        prev = ln
    if prev is not None and repeat_count > 0:
        deduped.append(f"  [repeated {repeat_count} more times]")

    if len(deduped) <= max_lines:
        return "\n".join(deduped)

    # Preserve head, all error frames, and tail
    head_n = max(8, max_lines // 4)
    tail_n = max(10, max_lines // 3)
    head_idx = set(range(head_n))
    tail_idx = set(range(len(deduped) - tail_n, len(deduped)))
    error_idx = {i for i, ln in enumerate(deduped) if _ERROR_FRAME_RE.search(ln)}

    keep_idx = sorted(head_idx | error_idx | tail_idx)
    out: list[str] = []
    last_i = -1
    for i in keep_idx:
        if last_i != -1 and i > last_i + 1:
            skipped = i - last_i - 1
            out.append(f"... [{skipped} non-error log lines omitted] ...")
        out.append(deduped[i])
        last_i = i

    return "\n".join(out)


def _compact_text_segment(text: str, max_body_lines: int, max_log_lines: int) -> tuple[str, int]:
    """Compact fenced Python blocks and large log/output text."""
    segments = 0

    def _replace_py(match: re.Match[str]) -> str:
        nonlocal segments
        code = match.group(1)
        compacted = compact_code_ast(code, max_body_lines=max_body_lines)
        if len(compacted) < len(code):
            segments += 1
        return f"```python\n{compacted}\n```"

    updated = re.sub(r"```python\s*\n(.*?)```", _replace_py, text, flags=re.DOTALL)
    if len(updated.splitlines()) > max_log_lines and "```python" not in updated:
        compacted_log = compact_log_text(updated, max_lines=max_log_lines)
        if len(compacted_log) < len(updated):
            segments += 1
            updated = compacted_log

    return updated, segments


def compact_messages_payload(
    payload: dict[str, Any],
    max_body_lines: int = 8,
    max_log_lines: int = 45,
) -> tuple[dict[str, Any], CompactionStats]:
    """Return a compacted copy of an Anthropic /v1/messages payload and compaction stats."""
    new_payload = copy.deepcopy(payload)
    orig_chars = 0
    comp_chars = 0
    segments_compacted = 0

    messages = new_payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                orig_chars += len(content)
                compacted, segs = _compact_text_segment(content, max_body_lines, max_log_lines)
                msg["content"] = compacted
                comp_chars += len(compacted)
                segments_compacted += segs
                continue

            if not isinstance(content, list):
                continue

            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    raw = block["text"]
                    orig_chars += len(raw)
                    compacted, segs = _compact_text_segment(raw, max_body_lines, max_log_lines)
                    block["text"] = compacted
                    comp_chars += len(compacted)
                    segments_compacted += segs
                elif block.get("type") == "tool_result" and isinstance(block.get("content"), str):
                    raw = block["content"]
                    orig_chars += len(raw)
                    if len(raw.splitlines()) > max_log_lines:
                        compacted = compact_log_text(raw, max_lines=max_log_lines)
                        if len(compacted) < len(raw):
                            segments_compacted += 1
                        block["content"] = compacted
                        comp_chars += len(compacted)
                    else:
                        comp_chars += len(raw)

    saved_chars = max(0, orig_chars - comp_chars)
    ratio = round(saved_chars / orig_chars, 4) if orig_chars > 0 else 0.0
    stats = CompactionStats(
        original_chars=orig_chars,
        compacted_chars=comp_chars,
        saved_chars=saved_chars,
        estimated_tokens_saved=saved_chars // 4,
        savings_ratio=ratio,
        segments_compacted=segments_compacted,
    )
    return new_payload, stats
