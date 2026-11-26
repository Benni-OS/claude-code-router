"""Bidirectional Anthropic /v1/messages <-> OpenAI /v1/chat/completions wire translator."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Iterator
from typing import Any


def estimate_messages_tokens(payload: dict[str, Any]) -> int:
    """Fast deterministic token estimator for POST /v1/messages/count_tokens."""
    serialized = json.dumps(
        {
            "system": payload.get("system", ""),
            "messages": payload.get("messages", []),
            "tools": payload.get("tools", []),
        },
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return max(1, len(serialized) // 4)


def _system_to_text(system: Any) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = [
            str(b["text"])
            for b in system
            if isinstance(b, dict) and isinstance(b.get("text"), str)
        ]
        return "\n".join(parts)
    return ""


def _convert_anthropic_message(msg: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert a single Anthropic message into one or more OpenAI messages."""
    role = str(msg.get("role", "user"))
    content = msg.get("content", "")

    if isinstance(content, str):
        return [{"role": role, "content": content}]
    if not isinstance(content, list):
        return [{"role": role, "content": str(content)}]

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []

    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(str(block.get("text", "")))
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": str(block.get("id", f"call_{uuid.uuid4().hex[:12]}")),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name", "")),
                        "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                    },
                }
            )
        elif btype == "tool_result":
            rc = block.get("content", "")
            if isinstance(rc, list):
                rc = "\n".join(
                    str(item.get("text", ""))
                    for item in rc
                    if isinstance(item, dict)
                )
            tool_results.append(
                {
                    "role": "tool",
                    "tool_call_id": str(block.get("tool_use_id", "")),
                    "content": str(rc),
                }
            )

    out: list[dict[str, Any]] = []
    if role == "assistant" and (text_parts or tool_calls):
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "\n".join(text_parts) if text_parts else None,
        }
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        out.append(assistant_msg)
    elif text_parts:
        out.append({"role": role, "content": "\n".join(text_parts)})

    out.extend(tool_results)
    return out or [{"role": role, "content": ""}]


def anthropic_to_openai_request(payload: dict[str, Any], target_model: str | None = None) -> dict[str, Any]:
    """Translate an Anthropic /v1/messages payload into OpenAI /v1/chat/completions format."""
    oai_messages: list[dict[str, Any]] = []
    sys_text = _system_to_text(payload.get("system"))
    if sys_text:
        oai_messages.append({"role": "system", "content": sys_text})

    for msg in payload.get("messages") or []:
        if isinstance(msg, dict):
            oai_messages.extend(_convert_anthropic_message(msg))

    req: dict[str, Any] = {
        "model": target_model or str(payload.get("model", "")),
        "messages": oai_messages,
        "max_tokens": int(payload.get("max_tokens", 4096)),
        "stream": bool(payload.get("stream", False)),
    }
    if "temperature" in payload:
        req["temperature"] = payload["temperature"]
    if "stop_sequences" in payload and payload["stop_sequences"]:
        req["stop"] = payload["stop_sequences"]

    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        req["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": str(t.get("name", "")),
                    "description": str(t.get("description", "")),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
            if isinstance(t, dict)
        ]

    return req


def openai_to_anthropic_response(oai_resp: dict[str, Any], requested_model: str = "") -> dict[str, Any]:
    """Translate an OpenAI /v1/chat/completions response into Anthropic /v1/messages format."""
    choices = oai_resp.get("choices") or [{}]
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}

    content_blocks: list[dict[str, Any]] = []
    text = message.get("content")
    if isinstance(text, str) and text:
        content_blocks.append({"type": "text", "text": text})

    for tc in message.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            parsed_args = {"raw": str(raw_args)}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id", f"toolu_{uuid.uuid4().hex[:12]}")),
                "name": str(fn.get("name", "")),
                "input": parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
            }
        )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    finish_reason = str(choice.get("finish_reason", "stop"))
    stop_map = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "content_filter": "end_turn",
    }
    usage = oai_resp.get("usage") or {}

    return {
        "id": str(oai_resp.get("id", f"msg_{uuid.uuid4().hex[:16]}")),
        "type": "message",
        "role": "assistant",
        "model": requested_model or str(oai_resp.get("model", "")),
        "content": content_blocks,
        "stop_reason": stop_map.get(finish_reason, "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
        },
    }


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'), ensure_ascii=False)}\n\n"


def openai_sse_to_anthropic_sse(
    chunk_lines: Iterable[str],
    message_id: str | None = None,
    model: str = "claude-sonnet-4-6",
) -> Iterator[str]:
    """Translate an OpenAI SSE stream into Anthropic /v1/messages SSE events."""
    msg_id = message_id or f"msg_{uuid.uuid4().hex[:16]}"
    yield _sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )
    yield _sse_event(
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    )

    output_tokens = 0
    stop_reason = "end_turn"
    for raw_line in chunk_lines:
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if payload_str == "[DONE]":
            break
        try:
            chunk = json.loads(payload_str)
        except json.JSONDecodeError:
            continue
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        text = delta.get("content")
        if isinstance(text, str) and text:
            output_tokens += max(1, len(text) // 4)
            yield _sse_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
            )
        fr = choices[0].get("finish_reason")
        if fr == "length":
            stop_reason = "max_tokens"
        elif fr == "tool_calls":
            stop_reason = "tool_use"

    yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield _sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        },
    )
    yield _sse_event("message_stop", {"type": "message_stop"})
