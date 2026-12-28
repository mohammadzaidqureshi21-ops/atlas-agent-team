"""Code AST inspection, git review, unified diff proposal, approval-gated apply, and test runner."""

from __future__ import annotations

import ast
import difflib
import hashlib
import os
import re
import shutil
import subprocess
from typing import Any

from agent_team.schemas import Citation
from agent_team.tools.registry import RunContext, ToolResult, ToolSpec, ToolValidationError

_SCRUB_ENV_RE = re.compile(r"(?:_API_KEY|_TOKEN|_SECRET|_PASSWORD|^AWS_|^GOOGLE_APPLICATION_CREDENTIALS)", re.I)
_MAX_OUTPUT_BYTES = 131_072  # 128 KB


def _scrubbed_env() -> dict[str, str]:
    clean: dict[str, str] = {}
    for key, val in os.environ.items():
        if _SCRUB_ENV_RE.search(key):
            continue
        clean[key] = val
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    return clean


def _run_safe_subprocess(
    argv: list[str],
    *,
    cwd: str,
    timeout: float = 30.0,
) -> tuple[int, str, str, bool]:
    try:
        proc = subprocess.run(  # noqa: S603
            argv,
            cwd=cwd,
            env=_scrubbed_env(),
            shell=False,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        out = proc.stdout[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        err = proc.stderr[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        return int(proc.returncode), out, err, False
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"")[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        err = (exc.stderr or b"")[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        return 124, out, err or f"Command timed out after {timeout:.1f}s.", True


def _code_ast_check(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    rel_path = str(args.get("path") or "").strip()
    source_arg = args.get("source")
    citations: list[Citation] = []
    if rel_path:
        target = ctx.sandbox.resolve(rel_path, write=False)
        if not target.is_file():
            raise ToolValidationError(f"File not found: {rel_path!r}.")
        raw = target.read_bytes()
        source = raw.decode("utf-8", errors="replace")
        citations.append(
            Citation(
                source_type="workspace_file",
                source=target.relative_to(ctx.sandbox.workspace_root).as_posix(),
                line_start=1,
                line_end=max(1, len(source.splitlines())),
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    elif isinstance(source_arg, str):
        source = source_arg
    else:
        raise ToolValidationError("Provide either 'path' or 'source' for code.ast_check.")

    try:
        tree = ast.parse(source, filename=rel_path or "<source>")
    except SyntaxError as exc:
        return ToolResult(
            tool_name="code.ast_check",
            agent_id="system",
            status="ok",
            output={
                "summary": f"Syntax error at line {exc.lineno}: {exc.msg}",
                "syntax_ok": False,
                "syntax_error": {"line": exc.lineno, "offset": exc.offset, "msg": exc.msg},
                "functions": [],
                "classes": [],
                "imports": [],
                "risk_flags": [],
            },
            citations=citations,
        )

    functions: list[dict[str, Any]] = []
    classes: list[dict[str, Any]] = []
    imports: list[str] = []
    risk_flags: list[dict[str, Any]] = []
    complexity = 1

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            branch_count = sum(
                1
                for sub in ast.walk(node)
                if isinstance(sub, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With))
            )
            functions.append(
                {
                    "name": node.name,
                    "line": node.lineno,
                    "args": len(node.args.args),
                    "async": isinstance(node, ast.AsyncFunctionDef),
                    "complexity": 1 + branch_count,
                }
            )
        elif isinstance(node, ast.ClassDef):
            classes.append({"name": node.name, "line": node.lineno})
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imports.extend(f"{mod}.{alias.name}".strip(".") for alias in node.names)
        elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler)):
            complexity += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "__import__"}:
                risk_flags.append(
                    {"line": node.lineno, "severity": "high", "rule": f"unsafe_call:{node.func.id}"}
                )
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                if (owner, attr) in {("os", "system"), ("os", "popen"), ("pickle", "loads"), ("pickle", "load")}:
                    risk_flags.append(
                        {"line": node.lineno, "severity": "high", "rule": f"unsafe_call:{owner}.{attr}"}
                    )
                if attr in {"run", "Popen", "call", "check_output"}:
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            risk_flags.append(
                                {"line": node.lineno, "severity": "critical", "rule": "subprocess_shell_true"}
                            )

    return ToolResult(
        tool_name="code.ast_check",
        agent_id="system",
        status="ok",
        output={
            "summary": (
                f"AST valid: {len(functions)} function(s), {len(classes)} class(es), "
                f"{len(risk_flags)} risk flag(s)."
            ),
            "syntax_ok": True,
            "functions": sorted(functions, key=lambda f: f["line"]),
            "classes": sorted(classes, key=lambda c: c["line"]),
            "imports": sorted(set(imports)),
            "complexity": complexity,
            "risk_flags": sorted(risk_flags, key=lambda r: r["line"]),
        },
        citations=citations,
    )


def _code_git_inspect(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    git_bin = shutil.which("git")
    if not git_bin:
        return ToolResult(
            tool_name="code.git_inspect",
            agent_id="system",
            status="ok",
            output={"summary": "git executable is not installed.", "is_git_repo": False},
            limitations=["git binary not found on PATH."],
        )
    include_diff = bool(args.get("include_diff", True))
    root = str(ctx.sandbox.workspace_root)
    rc_status, out_status, err_status, _ = _run_safe_subprocess(
        [git_bin, "status", "--short"], cwd=root, timeout=10.0
    )
    if rc_status != 0:
        return ToolResult(
            tool_name="code.git_inspect",
            agent_id="system",
            status="ok",
            output={
                "summary": "Workspace is not a git repository.",
                "is_git_repo": False,
                "stderr": err_status.strip(),
            },
            limitations=["Directory is not initialized as a git repository."],
        )
    diff_stat = ""
    diff_text = ""
    if include_diff:
        _, diff_stat, _, _ = _run_safe_subprocess([git_bin, "diff", "--stat"], cwd=root, timeout=10.0)
        _, diff_text, _, _ = _run_safe_subprocess([git_bin, "diff"], cwd=root, timeout=10.0)
        diff_text = diff_text[:32_768]
    return ToolResult(
        tool_name="code.git_inspect",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Inspected git status ({len(out_status.splitlines())} changed line(s)).",
            "is_git_repo": True,
            "status_short": out_status,
            "diff_stat": diff_stat,
            "diff": diff_text,
        },
        exit_code=rc_status,
    )


def _code_propose_patch(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    rel_path = str(args.get("path") or "").strip()
    new_content = args.get("new_content")
    if not rel_path or not isinstance(new_content, str):
        raise ToolValidationError("Arguments 'path' and string 'new_content' are required.")
    target = ctx.sandbox.resolve(rel_path, write=True)
    old_content = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
    rel = target.relative_to(ctx.sandbox.workspace_root).as_posix()
    diff_lines = list(
        difflib.unified_diff(
            old_content.splitlines(keepends=True),
            new_content.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        )
    )
    diff_text = "".join(diff_lines)
    base_sha = hashlib.sha256(old_content.encode("utf-8")).hexdigest() if target.is_file() else None
    return ToolResult(
        tool_name="code.propose_patch",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Proposed unified diff for '{rel}' ({len(diff_lines)} diff line(s)).",
            "path": rel,
            "diff": diff_text,
            "exists": target.is_file(),
            "base_sha256": base_sha,
            "new_sha256": hashlib.sha256(new_content.encode("utf-8")).hexdigest(),
        },
    )


def _code_apply_patch(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    rel_path = str(args.get("path") or "").strip()
    new_content = args.get("new_content")
    expected_sha = args.get("expected_base_sha256")
    if not rel_path or not isinstance(new_content, str):
        raise ToolValidationError("Arguments 'path' and string 'new_content' are required.")
    target = ctx.sandbox.resolve(rel_path, write=True)
    if expected_sha is not None and target.is_file():
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_sha != str(expected_sha):
            raise ToolValidationError(
                f"Base SHA mismatch for '{rel_path}': expected {expected_sha}, got {actual_sha}."
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.atlas_tmp")
    encoded = new_content.encode("utf-8")
    tmp_path.write_bytes(encoded)
    os.replace(tmp_path, target)
    rel = target.relative_to(ctx.sandbox.workspace_root).as_posix()
    new_sha = hashlib.sha256(encoded).hexdigest()
    return ToolResult(
        tool_name="code.apply_patch",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Applied write to '{rel}' ({len(encoded)} byte(s)).",
            "path": rel,
            "bytes_written": len(encoded),
            "sha256": new_sha,
        },
        citations=[Citation(source_type="workspace_file", source=rel, sha256=new_sha)],
    )


def _code_run_tests(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    runner = str(args.get("runner") or "unittest").strip().lower()
    target_path = str(args.get("target") or "tests").strip()
    timeout = max(1.0, min(float(args.get("timeout_seconds") or 30.0), 120.0))

    # Validate target stays inside workspace sandbox.
    resolved_target = ctx.sandbox.resolve(target_path, write=False)
    rel_target = resolved_target.relative_to(ctx.sandbox.workspace_root).as_posix()

    if runner == "unittest":
        py_bin = shutil.which("python3") or "python3"
        if resolved_target.is_file():
            argv = [py_bin, "-m", "unittest", rel_target]
        else:
            argv = [py_bin, "-m", "unittest", "discover", "-s", rel_target, "-v"]
    elif runner == "pytest":
        pytest_bin = shutil.which("pytest")
        if not pytest_bin:
            raise ToolValidationError("pytest is not installed; use runner='unittest'.")
        argv = [pytest_bin, rel_target, "-q"]
    elif runner == "node":
        node_bin = shutil.which("node")
        if not node_bin:
            raise ToolValidationError("node is not installed.")
        argv = [node_bin, "--test", rel_target]
    else:
        raise ToolValidationError(f"Unsupported test runner {runner!r}. Use unittest, pytest, or node.")

    rc, out, err, timed_out = _run_safe_subprocess(
        argv, cwd=str(ctx.sandbox.workspace_root), timeout=timeout
    )
    status = "timeout" if timed_out else ("ok" if rc == 0 else "error")
    return ToolResult(
        tool_name="code.run_tests",
        agent_id="system",
        status=status,
        exit_code=rc,
        output={
            "summary": (
                f"Test runner '{runner}' timed out."
                if timed_out
                else f"Test runner '{runner}' exited with code {rc}."
            ),
            "runner": runner,
            "target": rel_target,
            "stdout": out,
            "stderr": err,
        },
        error=f"Test command exited with code {rc}." if rc != 0 and not timed_out else (
            "Test command timed out." if timed_out else None
        ),
    )


def get_code_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="code.ast_check",
            description="Parse Python AST to report syntax, symbols, complexity, and unsafe calls.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}, "source": {"type": "string"}},
            },
            handler=_code_ast_check,
        ),
        ToolSpec(
            name="code.git_inspect",
            description="Inspect git status and diff safely without shell execution.",
            risk_tier="read",
            args_schema={"type": "object", "properties": {"include_diff": {"type": "boolean"}}},
            handler=_code_git_inspect,
        ),
        ToolSpec(
            name="code.propose_patch",
            description="Generate a unified diff proposal without modifying files.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "required": ["path", "new_content"],
                "properties": {"path": {"type": "string"}, "new_content": {"type": "string"}},
            },
            handler=_code_propose_patch,
        ),
        ToolSpec(
            name="code.apply_patch",
            description="Atomically write updated file content inside workspace (approval-gated).",
            risk_tier="write_local",
            args_schema={
                "type": "object",
                "required": ["path", "new_content"],
                "properties": {
                    "path": {"type": "string"},
                    "new_content": {"type": "string"},
                    "expected_base_sha256": {"type": "string"},
                },
            },
            handler=_code_apply_patch,
        ),
        ToolSpec(
            name="code.run_tests",
            description="Run unittest, pytest, or node tests safely with scrubbed env (approval-gated).",
            risk_tier="exec_local",
            requires_approval_in_trusted=True,
            args_schema={
                "type": "object",
                "properties": {
                    "runner": {"type": "string", "enum": ["unittest", "pytest", "node"]},
                    "target": {"type": "string"},
                    "timeout_seconds": {"type": "number"},
                },
            },
            handler=_code_run_tests,
        ),
    ]


__all__ = ["get_code_tools"]
