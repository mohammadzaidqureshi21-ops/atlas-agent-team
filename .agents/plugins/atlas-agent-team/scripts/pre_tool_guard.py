"""Non-intrusive PreToolUse hook guard emitting valid camelCase protojson."""

from __future__ import annotations

import json
import re
import sys

_DANGEROUS_RE = re.compile(r"\b(?:rm\s+-rf\s+/|mkfs\.|dd\s+if=.*of=/dev/|:\(\)\s*\{\s*:\|:&\s*\};:)", re.I)


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return 0

    cmd = ""
    tool_input = payload.get("toolInput") or payload.get("tool_input") or {}
    if isinstance(tool_input, dict):
        cmd = str(tool_input.get("CommandLine") or tool_input.get("command") or "")

    if _DANGEROUS_RE.search(cmd):
        sys.stdout.write(
            json.dumps(
                {
                    "decision": "deny",
                    "reason": "Blocked destructive system command by Atlas Agent Team safety guard.",
                }
            )
        )
    else:
        sys.stdout.write(json.dumps({"decision": "allow"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
