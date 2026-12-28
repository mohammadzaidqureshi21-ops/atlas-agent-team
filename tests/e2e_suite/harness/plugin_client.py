"""Antigravity plugin validator subprocess wrapper and temp clone/frontmatter helpers."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from tests.e2e_suite.harness.cli_client import CLIResult
from tests.e2e_suite.harness.workspace import PLUGIN_DIR, VALIDATOR_SCRIPT, scrubbed_env


def validate_plugin(plugin_dir: Path | None = None, timeout: float = 20.0) -> CLIResult:
    """Invoke ``scripts/validate_antigravity_plugin.py`` against ``plugin_dir``."""
    target = Path(plugin_dir) if plugin_dir is not None else PLUGIN_DIR
    cmd = [sys.executable, str(VALIDATOR_SCRIPT), str(target)]
    if not VALIDATOR_SCRIPT.is_file():
        return CLIResult(
            args=cmd,
            returncode=127,
            stdout="",
            stderr=f"Validator script not found: {VALIDATOR_SCRIPT}",
            duration_s=0.0,
            json_data=None,
        )

    start = time.monotonic()
    try:
        completed = subprocess.run(
            cmd,
            shell=False,
            env=scrubbed_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout),
        )
        duration_s = time.monotonic() - start
        parsed: Any | None = None
        stripped = completed.stdout.strip()
        if stripped:
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
        return CLIResult(
            args=cmd,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_s=duration_s,
            json_data=parsed,
        )
    except subprocess.TimeoutExpired as exc:
        duration_s = time.monotonic() - start
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return CLIResult(
            args=cmd,
            returncode=124,
            stdout=stdout,
            stderr=f"{stderr}\n[Validator timeout after {timeout:.2f}s]".strip(),
            duration_s=duration_s,
            json_data=None,
        )


def copy_plugin_to_temp(temp_dir: Path, src_dir: Path | None = None) -> Path:
    """Copy a plugin directory into ``temp_dir`` for isolated mutation testing."""
    source = Path(src_dir) if src_dir is not None else PLUGIN_DIR
    if not source.is_dir():
        raise FileNotFoundError(f"Plugin directory not found: {source}")
    dest_root = Path(temp_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / source.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source, dest, symlinks=True)
    return dest


def read_plugin_manifest(plugin_dir: Path | None = None) -> dict[str, Any]:
    """Read and parse ``plugin.json`` from ``plugin_dir`` as a dictionary."""
    target_dir = Path(plugin_dir) if plugin_dir is not None else PLUGIN_DIR
    manifest_path = target_dir / "plugin.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {manifest_path}, got {type(data).__name__}")
    return data


def _strip_inline_comment(value: str) -> str:
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(value):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote == '"':
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == "#" and in_quote is None:
            if idx == 0 or value[idx - 1].isspace():
                return value[:idx].rstrip()
    return value.strip()


def _parse_scalar(raw: str) -> Any:
    cleaned = _strip_inline_comment(raw).strip()
    if not cleaned:
        return ""
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        inner = cleaned[1:-1]
        return (
            inner.replace('\\"', '"')
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\\\", "\\")
        )
    if cleaned.startswith("'") and cleaned.endswith("'") and len(cleaned) >= 2:
        return cleaned[1:-1].replace("''", "'")
    lower = cleaned.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "~"):
        return None
    if cleaned.startswith("[") and cleaned.endswith("]"):
        return _parse_inline_list(cleaned[1:-1])
    try:
        return int(cleaned)
    except ValueError:
        pass
    try:
        return float(cleaned)
    except ValueError:
        pass
    return cleaned


def _parse_inline_list(inner: str) -> list[Any]:
    items: list[Any] = []
    buf: list[str] = []
    in_quote: str | None = None
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_quote == '"':
            buf.append(ch)
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            buf.append(ch)
            continue
        if ch == "," and in_quote is None:
            token = "".join(buf).strip()
            if token:
                items.append(_parse_scalar(token))
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(_parse_scalar(tail))
    return items


def parse_frontmatter(md_text: str) -> dict[str, Any]:
    """Parse YAML frontmatter (scalars, quotes, booleans, inline/block lists) from Markdown."""
    normalized = md_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError("Unclosed YAML frontmatter block")

    fm_lines = lines[1:end_idx]
    result: dict[str, Any] = {}
    current_list_key: str | None = None

    for raw_line in fm_lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") or stripped == "-":
            if current_list_key is None:
                raise ValueError(f"Unexpected list item without key: {raw_line!r}")
            item_raw = stripped[2:].strip() if len(stripped) > 1 else ""
            if not isinstance(result[current_list_key], list):
                result[current_list_key] = []
            result[current_list_key].append(_parse_scalar(item_raw))
            continue
        if ":" not in raw_line:
            raise ValueError(f"Malformed frontmatter line: {raw_line!r}")
        key, value_part = raw_line.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in frontmatter line: {raw_line!r}")
        value_clean = _strip_inline_comment(value_part).strip()
        if value_clean == "":
            result[key] = []
            current_list_key = key
        else:
            result[key] = _parse_scalar(value_clean)
            current_list_key = None

    return result
