"""PreInvocation hook gated on invocationNum == 0."""

from __future__ import annotations

import json
import sys


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return 0

    if int(payload.get("invocationNum", 0)) != 0:
        return 0
    sys.stdout.write(
        json.dumps(
            {
                "additionalContext": "Atlas Agent Team active: accept EN/HI/Hinglish input, always reply in English, and stay honest about execution mode."
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
