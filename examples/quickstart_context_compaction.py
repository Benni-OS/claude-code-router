"""Quickstart: AST-aware Python code and log compaction."""

from __future__ import annotations

from dataclasses import asdict

from claude_code_router.core.context_compactor import compact_messages_payload


def main() -> None:
    long_fn = "def process_batch(items: list[int]) -> int:\n" + "\n".join(
        f"    step_{i} = sum(items) + {i}" for i in range(25)
    ) + "\n    return step_0\n"

    payload = {
        "model": "claude-sonnet-4-6",
        "messages": [
            {
                "role": "user",
                "content": f"Optimize this function:\n```python\n{long_fn}\n```",
            }
        ],
    }
    compacted, stats = compact_messages_payload(payload, max_body_lines=6)
    print("Compacted content:\n", compacted["messages"][0]["content"])
    print("\nStats:", asdict(stats))


if __name__ == "__main__":
    main()
