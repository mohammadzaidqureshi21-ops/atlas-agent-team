"""Module entry point for ``python3 -m agent_team``."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence

from agent_team import __app_name__, __version__


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Atlas Agent Team module entry point."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("--version", "-V"):
        print(f"{__app_name__} {__version__}")
        return 0

    try:
        cli_module = importlib.import_module("agent_team.cli")
    except ModuleNotFoundError as exc:
        if exc.name == "agent_team.cli":
            print(
                f"{__app_name__} CLI is not implemented yet (scheduled for Milestone M5).",
                file=sys.stderr,
            )
            return 1
        raise

    cli_main = cli_module.main
    if argv is None:
        return int(cli_main())
    return int(cli_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
