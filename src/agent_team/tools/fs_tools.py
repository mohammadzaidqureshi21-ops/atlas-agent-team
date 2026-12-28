"""Workspace-sandboxed filesystem inspection and search tools."""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

from agent_team.schemas import Citation
from agent_team.tools.registry import RunContext, ToolResult, ToolSpec, ToolValidationError

_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", ".mypy_cache", ".ruff_cache", "node_modules", ".atlas", ".venv"}
)
_MAX_READ_BYTES = 262_144  # 256 KB cap per read
_MAX_SEARCH_FILE_BYTES = 524_288  # 512 KB cap per file scanned


def _rel_str(path_obj: Any, root: Any) -> str:
    return path_obj.relative_to(root).as_posix()


def _fs_list(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    rel_dir = str(args.get("path") or ".")
    max_entries = max(1, min(int(args.get("max_entries") or 200), 1000))
    recursive = bool(args.get("recursive", False))

    target = ctx.sandbox.resolve(rel_dir, write=False)
    if not target.exists():
        raise ToolValidationError(f"Directory does not exist: {rel_dir!r}.")
    if not target.is_dir():
        raise ToolValidationError(f"Path is not a directory: {rel_dir!r}.")

    entries: list[dict[str, Any]] = []
    truncated = False
    if recursive:
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for fname in sorted(filenames):
                full = os.path.join(dirpath, fname)
                if os.path.islink(full):
                    continue
                rel = os.path.relpath(full, ctx.sandbox.workspace_root).replace(os.sep, "/")
                try:
                    size = os.path.getsize(full)
                except OSError:
                    size = 0
                entries.append({"path": rel, "type": "file", "size_bytes": size})
                if len(entries) >= max_entries:
                    truncated = True
                    break
            if truncated:
                break
    else:
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if child.name in _SKIP_DIRS or child.is_symlink():
                continue
            rel = _rel_str(child, ctx.sandbox.workspace_root)
            entries.append(
                {
                    "path": rel,
                    "type": "dir" if child.is_dir() else "file",
                    "size_bytes": child.stat().st_size if child.is_file() else 0,
                }
            )
            if len(entries) >= max_entries:
                truncated = True
                break

    return ToolResult(
        tool_name="fs.list",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Listed {len(entries)} entries under '{rel_dir}'.",
            "path": rel_dir,
            "entries": entries,
            "truncated": truncated,
        },
    )


def _fs_read(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    rel_path = str(args.get("path") or "").strip()
    if not rel_path:
        raise ToolValidationError("Argument 'path' is required for fs.read.")
    start_line = max(1, int(args.get("start_line") or 1))
    end_line_raw = args.get("end_line")
    end_line = int(end_line_raw) if end_line_raw is not None else start_line + 299
    if end_line < start_line:
        raise ToolValidationError("end_line must be >= start_line.")

    target = ctx.sandbox.resolve(rel_path, write=False)
    if not target.is_file():
        raise ToolValidationError(f"File not found: {rel_path!r}.")

    raw_bytes = target.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    truncated = len(raw_bytes) > _MAX_READ_BYTES
    text = raw_bytes[:_MAX_READ_BYTES].decode("utf-8", errors="replace")
    all_lines = text.splitlines()
    total_lines = len(all_lines)
    slice_end = min(total_lines, end_line)
    selected = all_lines[start_line - 1 : slice_end]
    rel = _rel_str(target, ctx.sandbox.workspace_root)
    citation = Citation(
        source_type="workspace_file",
        source=rel,
        line_start=min(start_line, max(1, total_lines)),
        line_end=max(1, slice_end) if total_lines else 1,
        excerpt="\n".join(selected[:5])[:240],
        sha256=sha256,
    )
    return ToolResult(
        tool_name="fs.read",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Read {len(selected)} line(s) from '{rel}'.",
            "path": rel,
            "sha256": sha256,
            "total_lines": total_lines,
            "start_line": start_line,
            "end_line": slice_end,
            "truncated": truncated,
            "content": "\n".join(selected),
        },
        citations=[citation],
    )


def _fs_search(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    pattern = str(args.get("query") or args.get("pattern") or "")
    if not pattern:
        raise ToolValidationError("Argument 'query' is required for fs.search.")
    rel_dir = str(args.get("path") or ".")
    is_regex = bool(args.get("regex", False))
    case_sensitive = bool(args.get("case_sensitive", False))
    max_matches = max(1, min(int(args.get("max_matches") or 50), 200))

    target = ctx.sandbox.resolve(rel_dir, write=False)
    if not target.exists():
        raise ToolValidationError(f"Search path does not exist: {rel_dir!r}.")

    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        compiled = re.compile(pattern if is_regex else re.escape(pattern), flags)
    except re.error as exc:
        raise ToolValidationError(f"Invalid search regex: {exc}") from exc

    files_to_scan: list[str] = []
    if target.is_file():
        files_to_scan.append(str(target))
    else:
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for fname in sorted(filenames):
                full = os.path.join(dirpath, fname)
                if not os.path.islink(full):
                    files_to_scan.append(full)

    matches: list[dict[str, Any]] = []
    citations: list[Citation] = []
    for full in files_to_scan:
        try:
            if os.path.getsize(full) > _MAX_SEARCH_FILE_BYTES:
                continue
            with open(full, "rb") as fh:
                sample = fh.read(_MAX_SEARCH_FILE_BYTES)
            if b"\x00" in sample[:4096]:
                continue
            text = sample.decode("utf-8", errors="replace")
        except OSError:
            continue
        rel = os.path.relpath(full, ctx.sandbox.workspace_root).replace(os.sep, "/")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if compiled.search(line):
                excerpt = line.strip()[:240]
                matches.append({"path": rel, "line": line_no, "text": excerpt})
                if len(citations) < 20:
                    citations.append(
                        Citation(
                            source_type="workspace_file",
                            source=rel,
                            line_start=line_no,
                            line_end=line_no,
                            excerpt=excerpt,
                        )
                    )
                if len(matches) >= max_matches:
                    break
        if len(matches) >= max_matches:
            break

    return ToolResult(
        tool_name="fs.search",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Found {len(matches)} match(es) for {pattern!r}.",
            "query": pattern,
            "matches": matches,
            "files_scanned": len(files_to_scan),
        },
        citations=citations,
    )


def get_fs_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="fs.list",
            description="List files and directories inside the workspace sandbox.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "recursive": {"type": "boolean"},
                    "max_entries": {"type": "integer"},
                },
            },
            handler=_fs_list,
        ),
        ToolSpec(
            name="fs.read",
            description="Read a text file inside the workspace sandbox with line bounds and SHA-256.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
            },
            handler=_fs_read,
        ),
        ToolSpec(
            name="fs.search",
            description="Search text or regex patterns across workspace files safely.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string"},
                    "regex": {"type": "boolean"},
                    "case_sensitive": {"type": "boolean"},
                    "max_matches": {"type": "integer"},
                },
            },
            handler=_fs_search,
        ),
    ]


__all__ = ["get_fs_tools"]
