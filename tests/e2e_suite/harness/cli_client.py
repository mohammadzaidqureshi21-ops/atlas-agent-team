"""Subprocess CLI client wrapper with scrubbed env, timeouts, and JSON parsing."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from tests.e2e_suite.harness.workspace import REPO_ROOT, scrubbed_env


@dataclass
class CLIResult:
    """Captured result from executing the Atlas Agent Team CLI subprocess."""

    args: list[str]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    json_data: Any | None


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _try_parse_json(raw: str) -> Any | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        return None


def require_json(result: CLIResult) -> Any:
    """Assert that ``result.json_data`` is parsed JSON and return it."""
    if result.json_data is None:
        stdout_snippet = result.stdout[:400]
        stderr_snippet = result.stderr[:400]
        raise AssertionError(
            f"Expected valid JSON on stdout (rc={result.returncode}, args={result.args}).\n"
            f"stdout[:400]={stdout_snippet!r}\nstderr[:400]={stderr_snippet!r}"
        )
    return result.json_data


class CLIClient:
    """Opaque-box runner invoking ``python3 -m agent_team`` in an isolated subprocess."""

    def __init__(
        self,
        workspace: Path | None = None,
        data_dir: Path | None = None,
        env_extra: dict[str, str] | None = None,
        default_timeout: float = 30.0,
    ) -> None:
        self.workspace = Path(workspace).resolve() if workspace is not None else None
        self.data_dir = Path(data_dir).resolve() if data_dir is not None else None
        self.env_extra = dict(env_extra) if env_extra else {}
        self.default_timeout = float(default_timeout)

    def run(
        self,
        *subcommand_args: str,
        json_output: bool = True,
        non_interactive: bool = True,
        include_dirs: bool = True,
        stdin_text: str | None = None,
        env_extra: dict[str, str] | None = None,
        timeout: float | None = None,
        flags_before_subcommand: bool = False,
    ) -> CLIResult:
        """Execute ``python3 -m agent_team`` with scrubbed environment and return ``CLIResult``."""
        global_flags: list[str] = []
        if include_dirs:
            if self.workspace is not None:
                global_flags.extend(["--workspace", str(self.workspace)])
            if self.data_dir is not None:
                global_flags.extend(["--data-dir", str(self.data_dir)])
        if json_output:
            global_flags.append("--json")
        if non_interactive:
            global_flags.append("--non-interactive")

        sub_args = [str(arg) for arg in subcommand_args]
        if flags_before_subcommand:
            tail = global_flags + sub_args
        else:
            tail = sub_args + global_flags

        cmd = [sys.executable, "-m", "agent_team", *tail]
        merged_env = dict(self.env_extra)
        if env_extra:
            merged_env.update(env_extra)
        env = scrubbed_env(merged_env)
        eff_timeout = self.default_timeout if timeout is None else float(timeout)
        cwd = str(self.workspace if self.workspace is not None else REPO_ROOT)
        if not Path(cwd).exists():
            cwd = str(Path.cwd())

        start = time.monotonic()
        try:
            completed = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                input=stdin_text,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=eff_timeout,
            )
            duration_s = time.monotonic() - start
            stdout = completed.stdout
            stderr = completed.stderr
            return CLIResult(
                args=cmd,
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                duration_s=duration_s,
                json_data=_try_parse_json(stdout),
            )
        except subprocess.TimeoutExpired as exc:
            duration_s = time.monotonic() - start
            stdout = _coerce_text(exc.stdout)
            stderr = _coerce_text(exc.stderr)
            timeout_note = f"[CLI timeout after {eff_timeout:.2f}s]"
            full_stderr = f"{stderr}\n{timeout_note}" if stderr else timeout_note
            return CLIResult(
                args=cmd,
                returncode=124,
                stdout=stdout,
                stderr=full_stderr,
                duration_s=duration_s,
                json_data=None,
            )

    @staticmethod
    def require_json(result: CLIResult) -> Any:
        """Convenience alias for module-level ``require_json``."""
        return require_json(result)
