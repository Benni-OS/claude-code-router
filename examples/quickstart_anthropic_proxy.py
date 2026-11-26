"""Quickstart: Start claude-code-router in dry-run mode and send Anthropic /v1/messages requests."""

from __future__ import annotations

import json
import urllib.request

from claude_code_router.serve.proxy_server import create_proxy_server


def main() -> None:
    server = create_proxy_server(host="127.0.0.1", port=0, dry_run=True)
    server.start_background()
    try:
        for prompt in [
            "Fix typo in README.md",
            "Architect a zero-trust distributed consensus service with threat model",
        ]:
            body = json.dumps(
                {
                    "model": "claude-opus-4-6",
                    "max_tokens": 256,
                    "messages": [{"role": "user", "content": prompt}],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{server.base_url}/v1/messages",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                print("Tier:", resp.headers.get("X-Router-Tier"), "| Model:", resp.headers.get("X-Router-Model"))
                print("Reply:", data["content"][0]["text"])

        with urllib.request.urlopen(f"{server.base_url}/v1/router/metrics", timeout=5) as mresp:
            print("Metrics:", json.dumps(json.loads(mresp.read().decode("utf-8")), indent=2))
    finally:
        server.stop()


if __name__ == "__main__":
    main()
