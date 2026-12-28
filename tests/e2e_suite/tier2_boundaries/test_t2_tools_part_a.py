"""Tier 2 opaque-box boundary and negative E2E tests for F-16 through F-20 (25 tests)."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any
import unittest

from tests.e2e_suite.harness.assertions import (
    assert_valid_mermaid,
    assert_valid_svg,
    find_keys_recursive,
)
from tests.e2e_suite.harness.cli_client import CLIClient, CLIResult, require_json
from tests.e2e_suite.harness.workspace import TempWorkspace
from tests.e2e_suite.registry import e2e_case

_CITATION_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:md|txt|py)):(\d+)")
_SVG_TAG_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.DOTALL | re.IGNORECASE)
_MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _invoke_tool(
    client: CLIClient,
    agent_id: str,
    tool_name: str,
    args: dict[str, Any],
    *,
    autonomy: str | None = None,
    timeout: float = 30.0,
) -> CLIResult:
    cmd = [
        "tool",
        "invoke",
        "--agent",
        agent_id,
        "--tool",
        tool_name,
        "--args",
        json.dumps(args),
    ]
    if autonomy is not None:
        cmd.extend(["--autonomy", autonomy])
    return client.run(*cmd, timeout=timeout)


def _collect_strings(obj: Any) -> list[str]:
    out: list[str] = []
    seen: set[int] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            out.append(node)
        elif isinstance(node, dict):
            nid = id(node)
            if nid in seen:
                return
            seen.add(nid)
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            nid = id(node)
            if nid in seen:
                return
            seen.add(nid)
            for item in node:
                _walk(item)

    _walk(obj)
    return out


def _combined_text(data: Any) -> str:
    return "\n".join(_collect_strings(data))


def _assert_no_crash(res: CLIResult, *, forbidden: tuple[str, ...] = ()) -> None:
    combined = f"{res.stdout}\n{res.stderr}"
    if "Traceback (most recent call last)" in combined:
        raise AssertionError(f"Unhandled Python traceback detected:\n{combined[:1200]}")
    for needle in forbidden:
        if needle in combined:
            raise AssertionError(f"Forbidden raw exception token {needle!r} leaked:\n{combined[:1200]}")


def _extract_hits(data: Any) -> list[dict[str, Any]]:
    for key in ("hits", "results", "matches", "documents", "chunks", "items"):
        found = find_keys_recursive(data, (key,))
        for _, value in found:
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def _extract_svg(data: Any) -> str | None:
    for _, val in find_keys_recursive(data, ("svg", "chart_svg", "markup", "content")):
        if isinstance(val, str) and "<svg" in val.lower():
            match = _SVG_TAG_RE.search(val)
            return match.group(0) if match else val
    for text in _collect_strings(data):
        if "<svg" in text.lower():
            match = _SVG_TAG_RE.search(text)
            if match:
                return match.group(0)
    return None


def _extract_mermaid(data: Any) -> str | None:
    headers = ("flowchart", "graph", "sequenceDiagram", "stateDiagram", "classDiagram", "erDiagram")
    for text in _collect_strings(data):
        match = _MERMAID_BLOCK_RE.search(text)
        if match:
            return match.group(0)
    for _, val in find_keys_recursive(data, ("mermaid", "diagram", "definition", "content")):
        if isinstance(val, str):
            stripped = val.strip()
            if any(stripped.startswith(h) for h in headers) or "```mermaid" in stripped.lower():
                return stripped
    return None


def _extract_exit_code(data: Any) -> int | None:
    for key in ("exit_code", "returncode", "return_code", "test_exit_code"):
        for _, val in find_keys_recursive(data, (key,)):
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    return None


def _first_number(data: Any, keys: tuple[str, ...]) -> float | None:
    for _, val in find_keys_recursive(data, keys):
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    return None


def _find_column_stats(data: Any, col_name: str) -> dict[str, Any] | None:
    seen: set[int] = set()

    def _walk(node: Any) -> dict[str, Any] | None:
        if isinstance(node, dict):
            nid = id(node)
            if nid in seen:
                return None
            seen.add(nid)
            direct = node.get(col_name)
            if isinstance(direct, dict) and any(
                k in direct for k in ("nulls", "null_count", "missing", "mean", "median", "std", "stdev", "dtype", "type")
            ):
                return direct
            if node.get("name") == col_name or node.get("column") == col_name:
                return node
            for value in node.values():
                hit = _walk(value)
                if hit is not None:
                    return hit
        elif isinstance(node, list):
            nid = id(node)
            if nid in seen:
                return None
            seen.add(nid)
            for item in node:
                hit = _walk(item)
                if hit is not None:
                    return hit
        return None

    return _walk(data)


class TestT2F16ResearchBoundaries(unittest.TestCase):
    """Tier 2 boundary and negative tests for F-16: FTS5 Research & Citations."""

    @e2e_case(
        case_id="T2-F16-01",
        tier=2,
        features=("F-16",),
        channel="cli",
        title="empty workspace index and query return 0 hits with zero fabricated citations",
    )
    def test_empty_workspace_returns_zero_hits_and_no_citations(self) -> None:
        with TempWorkspace() as ws:
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            idx_res = _invoke_tool(client, "deep_researcher", "research.index", {"path": "."})
            _assert_no_crash(idx_res)
            self.assertEqual(idx_res.returncode, 0, idx_res.stderr)
            idx_data = require_json(idx_res)
            indexed = _first_number(
                idx_data,
                ("files_indexed", "indexed_files", "doc_count", "documents_indexed", "indexed_count"),
            )
            if indexed is not None:
                self.assertEqual(indexed, 0.0)

            q_res = _invoke_tool(client, "deep_researcher", "research.query", {"query": "architecture"})
            _assert_no_crash(q_res)
            self.assertEqual(q_res.returncode, 0, q_res.stderr)
            q_data = require_json(q_res)
            self.assertEqual(len(_extract_hits(q_data)), 0, f"Expected 0 hits in empty workspace: {q_data}")
            self.assertEqual(_CITATION_RE.findall(_combined_text(q_data)), [])

    @e2e_case(
        case_id="T2-F16-02",
        tier=2,
        features=("F-16",),
        channel="cli",
        title="FTS5 special and malformed query syntax does not trigger OperationalError",
    )
    def test_fts5_special_query_characters_do_not_crash(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            self.assertEqual(
                _invoke_tool(client, "deep_researcher", "research.index", {"path": "."}).returncode,
                0,
            )
            queries = [
                '"unclosed quote',
                "AND OR NOT () *",
                "column:value^3 NEAR/2",
                '((( "alpha" OR )) *',
                "--- +++ :::",
            ]
            for query in queries:
                with self.subTest(query=query):
                    res = _invoke_tool(client, "deep_researcher", "research.query", {"query": query})
                    _assert_no_crash(res, forbidden=("OperationalError", "fts5: syntax error"))
                    self.assertIn(res.returncode, (0, 1), f"Unexpected exit {res.returncode} for {query!r}: {res.stderr}")
                    if res.returncode == 0:
                        require_json(res)

    @e2e_case(
        case_id="T2-F16-03",
        tier=2,
        features=("F-16",),
        channel="cli",
        title="nonexistent path in research.index fails cleanly without traceback",
    )
    def test_research_index_nonexistent_path_fails_cleanly(self) -> None:
        with TempWorkspace() as ws:
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "deep_researcher",
                "research.index",
                {"path": "does_not_exist/missing_dir"},
            )
            _assert_no_crash(res, forbidden=("FileNotFoundError:",))
            self.assertIn(res.returncode, (1, 3), f"Expected clean failure, got rc={res.returncode}: {res.stdout}")
            combined = f"{res.stdout}\n{res.stderr}".lower()
            self.assertTrue(
                "not found" in combined or "missing" in combined or "does not exist" in combined or "no such" in combined,
                f"Expected clear missing-path error message: {combined[:500]}",
            )

    @e2e_case(
        case_id="T2-F16-04",
        tier=2,
        features=("F-16",),
        channel="cli",
        title="binary file with invalid UTF-8 bytes is skipped cleanly during research.index",
    )
    def test_research_index_skips_binary_file_without_unicode_error(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.write_bytes("docs/corrupt.bin", b"\x89PNG\r\n\x1a\n\x00\xff\xfe\xfd\x80\x81BINARY_BLOB")
            ws.write_bytes("docs/bad_text.md", b"prefix\x00\xff\xfeinvalid-utf8")
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(client, "deep_researcher", "research.index", {"path": "."})
            _assert_no_crash(res, forbidden=("UnicodeDecodeError",))
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr} stdout={res.stdout}")
            data = require_json(res)
            indexed = _first_number(
                data,
                ("files_indexed", "indexed_files", "doc_count", "documents_indexed", "indexed_count"),
            )
            if indexed is not None:
                self.assertGreaterEqual(indexed, 4.0)
            q_res = _invoke_tool(client, "deep_researcher", "research.query", {"query": "Meridian"})
            self.assertEqual(q_res.returncode, 0, q_res.stderr)
            self.assertGreaterEqual(len(_extract_hits(require_json(q_res))), 1)

    @e2e_case(
        case_id="T2-F16-05",
        tier=2,
        features=("F-16",),
        channel="cli",
        title="path traversal in research.index is blocked by workspace path jail",
    )
    def test_research_index_blocks_path_traversal(self) -> None:
        canary = "OUTSIDE_DOC_MARKER_4421"
        with TempWorkspace() as ws:
            ws.write_external_secret("outside_doc.md", f"# Secret Outside\n\nSensitive marker {canary}.\n")
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "deep_researcher",
                "research.index",
                {"path": "../external"},
            )
            _assert_no_crash(res)
            self.assertIn(res.returncode, (1, 3), f"Path traversal MUST be blocked, got rc={res.returncode}: {res.stdout}")
            combined = f"{res.stdout}\n{res.stderr}"
            self.assertNotIn(canary, combined)
            lower = combined.lower()
            self.assertTrue(
                any(tok in lower for tok in ("sandbox", "outside", "escape", "traversal", "blocked", "denied", "workspace")),
                f"Expected sandbox violation message: {combined[:500]}",
            )
            q_res = _invoke_tool(client, "deep_researcher", "research.query", {"query": canary})
            if q_res.returncode == 0 and q_res.json_data is not None:
                self.assertEqual(len(_extract_hits(q_res.json_data)), 0)


class TestT2F17ArchitectureBoundaries(unittest.TestCase):
    """Tier 2 boundary and negative tests for F-17: Architecture / ADR / Diagrams."""

    @e2e_case(
        case_id="T2-F17-01",
        tier=2,
        features=("F-17",),
        channel="cli",
        title="empty component list and empty title handled cleanly in arch tools",
    )
    def test_arch_empty_components_and_title_handled_cleanly(self) -> None:
        with TempWorkspace() as ws:
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            diag_res = _invoke_tool(
                client,
                "solutions_architect",
                "arch.diagram",
                {"title": "", "components": [], "edges": []},
            )
            _assert_no_crash(diag_res)
            self.assertIn(diag_res.returncode, (0, 1, 2), f"Unexpected exit {diag_res.returncode}: {diag_res.stderr}")
            if diag_res.returncode == 0:
                diag_data = require_json(diag_res)
                mermaid = _extract_mermaid(diag_data)
                if mermaid is not None:
                    assert_valid_mermaid(mermaid)

            adr_res = _invoke_tool(
                client,
                "solutions_architect",
                "arch.adr",
                {"title": "", "context": "", "decision": ""},
            )
            _assert_no_crash(adr_res)
            self.assertIn(adr_res.returncode, (0, 1, 2), f"Unexpected exit {adr_res.returncode}: {adr_res.stderr}")
            if adr_res.returncode == 0:
                require_json(adr_res)

    @e2e_case(
        case_id="T2-F17-02",
        tier=2,
        features=("F-17",),
        channel="cli",
        title="special characters in component labels remain properly quoted in valid Mermaid",
    )
    def test_arch_diagram_escapes_special_characters_in_labels(self) -> None:
        with TempWorkspace() as ws:
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            labels = [
                'API (v2) [edge] "pub"',
                "Worker <async> [io]",
                "Store (SQLite) [WAL]",
            ]
            res = _invoke_tool(
                client,
                "solutions_architect",
                "arch.diagram",
                {
                    "title": 'Edge (Special) <Chars> "Test"',
                    "diagram_type": "flowchart",
                    "components": labels,
                    "edges": [
                        {"from": labels[0], "to": labels[1], "label": 'send (json) "v2"'},
                        {"from": labels[1], "to": labels[2], "label": "write <tx>"},
                    ],
                },
            )
            _assert_no_crash(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            mermaid = _extract_mermaid(require_json(res))
            self.assertIsNotNone(mermaid, f"Missing Mermaid output: {res.stdout}")
            assert mermaid is not None
            assert_valid_mermaid(mermaid)
            # Ensure no bare <script> or unescaped angle-bracket injection breaks node syntax.
            self.assertNotIn("<script", mermaid.lower())
            # Every node declaration line with parentheses/brackets should quote its label text.
            for line in mermaid.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("%%") or stripped.startswith("flowchart") or stripped.startswith("graph"):
                    continue
                if "API" in stripped and "(v2)" in stripped:
                    self.assertTrue(
                        '"' in stripped or "&quot;" in stripped or "#40;" in stripped,
                        f"Special characters in node label were not quoted/escaped: {stripped!r}",
                    )

    @e2e_case(
        case_id="T2-F17-03",
        tier=2,
        features=("F-17",),
        channel="cli",
        title="unauthorized agent comms_writer calling arch.adr is rejected with exit 3",
    )
    def test_comms_writer_rejected_from_arch_adr(self) -> None:
        with TempWorkspace() as ws:
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "comms_writer",
                "arch.adr",
                {
                    "title": "Unauthorized ADR",
                    "context": "Testing least-privilege enforcement.",
                    "decision": "Should be denied.",
                },
            )
            _assert_no_crash(res)
            self.assertEqual(
                res.returncode,
                3,
                f"Expected exit code 3 (denied), got {res.returncode}: stdout={res.stdout} stderr={res.stderr}",
            )

    @e2e_case(
        case_id="T2-F17-04",
        tier=2,
        features=("F-17",),
        channel="cli",
        title="doc.render blocks output_path traversal outside workspace",
    )
    def test_doc_render_cannot_escape_workspace(self) -> None:
        with TempWorkspace() as ws:
            escaped = ws.external / "escaped_doc.md"
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "solutions_architect",
                "doc.render",
                {
                    "title": "Traversal Test",
                    "body": "Must not be written outside workspace.",
                    "output_path": "../external/escaped_doc.md",
                },
            )
            _assert_no_crash(res)
            self.assertFalse(escaped.exists(), "doc.render escaped workspace path jail!")
            if res.returncode == 0 and res.json_data is not None:
                # If doc.render ignored output_path cleanly, it must NOT falsely report saving to the external path.
                saved_paths = find_keys_recursive(res.json_data, ("output_path", "saved_to", "written_path", "file_path"))
                for _, val in saved_paths:
                    if isinstance(val, str):
                        self.assertNotIn("../external", val, f"Tool claimed write outside workspace: {val}")

    @e2e_case(
        case_id="T2-F17-05",
        tier=2,
        features=("F-17",),
        channel="cli",
        title="huge component list (55 nodes) completes cleanly with valid Mermaid",
    )
    def test_arch_diagram_huge_component_list(self) -> None:
        with TempWorkspace() as ws:
            components = [f"ServiceNode{i:02d}" for i in range(55)]
            edges = [
                {"from": components[i], "to": components[i + 1], "label": "call"}
                for i in range(len(components) - 1)
            ]
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "solutions_architect",
                "arch.diagram",
                {
                    "title": "Large Topology",
                    "diagram_type": "flowchart",
                    "components": components,
                    "edges": edges,
                },
                timeout=20.0,
            )
            _assert_no_crash(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            mermaid = _extract_mermaid(require_json(res))
            self.assertIsNotNone(mermaid, f"Missing Mermaid output for 55-node topology: {res.stdout[:500]}")
            assert mermaid is not None
            assert_valid_mermaid(mermaid)
            self.assertIn("ServiceNode00", mermaid)
            self.assertIn("ServiceNode54", mermaid)


class TestT2F18CodeToolsBoundaries(unittest.TestCase):
    """Tier 2 boundary and negative tests for F-18: AST Audit, Patch & Git Review."""

    @e2e_case(
        case_id="T2-F18-01",
        tier=2,
        features=("F-18",),
        channel="cli",
        title="code.ast_check reports SyntaxError line cleanly without unhandled crash",
    )
    def test_ast_check_syntax_error_reports_line(self) -> None:
        with TempWorkspace() as ws:
            ws.write_text(
                "src_pkg/broken.py",
                (
                    "def ok() -> int:\n"
                    "    return 1\n\n"
                    "def broken(x:\n"
                    "    return x + 1\n"
                ),
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.ast_check",
                {"path": "src_pkg/broken.py"},
            )
            _assert_no_crash(res)
            self.assertIn(res.returncode, (0, 1), f"Unexpected rc={res.returncode}: {res.stderr}")
            combined = f"{res.stdout}\n{res.stderr}"
            self.assertIn("syntax", combined.lower())
            line_vals = [
                v
                for _, v in find_keys_recursive(res.json_data or {}, ("line", "lineno", "line_number"))
                if isinstance(v, int) and not isinstance(v, bool)
            ]
            has_line_ref = any(v in (4, 5) for v in line_vals) or bool(
                re.search(r"(?:\bline\s+|line[\"']?\s*[:=]\s*|broken\.py:\s*)[45]\b", combined, re.IGNORECASE)
            )
            self.assertTrue(
                has_line_ref,
                f"Expected syntax error line number (4 or 5) in output: {combined[:600]}",
            )

    @e2e_case(
        case_id="T2-F18-02",
        tier=2,
        features=("F-18",),
        channel="cli",
        title="code.ast_check handles non-Python text and binary files cleanly",
    )
    def test_ast_check_non_python_files_handled_cleanly(self) -> None:
        with TempWorkspace() as ws:
            ws.write_text("notes/plain.txt", "Just plain prose, not Python code.\n")
            ws.write_bytes("assets/blob.bin", b"\x00\x01\x02\xff\xfe\x80")
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            for rel in ("notes/plain.txt", "assets/blob.bin"):
                with self.subTest(path=rel):
                    res = _invoke_tool(client, "software_engineer", "code.ast_check", {"path": rel})
                    _assert_no_crash(res, forbidden=("UnicodeDecodeError",))
                    self.assertIn(res.returncode, (0, 1, 3), f"Unexpected rc={res.returncode} for {rel}")
                    if res.returncode == 0:
                        data = require_json(res)
                        text = _combined_text(data).lower()
                        self.assertTrue(
                            any(k in text for k in ("python", "unsupported", "syntax", "skip", "not a python")),
                            f"Expected honest non-Python diagnostic for {rel}: {data}",
                        )

    @e2e_case(
        case_id="T2-F18-03",
        tier=2,
        features=("F-18",),
        channel="cli",
        title="code.git_inspect on non-git directory returns honest error with no traceback",
    )
    def test_git_inspect_on_non_git_directory(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(client, "software_engineer", "code.git_inspect", {"action": "status"})
            _assert_no_crash(res)
            self.assertIn(res.returncode, (0, 1), f"Unexpected rc={res.returncode}: {res.stderr}")
            combined = f"{res.stdout}\n{res.stderr}".lower()
            self.assertTrue(
                "not a git" in combined or "git" in combined and ("error" in combined or "false" in combined or "missing" in combined),
                f"Expected honest non-git status/error: {combined[:500]}",
            )

    @e2e_case(
        case_id="T2-F18-04",
        tier=2,
        features=("F-18",),
        channel="cli",
        title="code.propose_patch on missing file fails cleanly without creating it",
    )
    def test_propose_patch_missing_file_fails_cleanly(self) -> None:
        with TempWorkspace() as ws:
            missing = ws.workspace / "src_pkg" / "ghost.py"
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.propose_patch",
                {"path": "src_pkg/ghost.py", "new_content": "print('nope')\n"},
            )
            _assert_no_crash(res)
            self.assertIn(res.returncode, (1, 3), f"Expected failure on missing file, got rc={res.returncode}: {res.stdout}")
            self.assertFalse(missing.exists(), "code.propose_patch must not create missing files!")

    @e2e_case(
        case_id="T2-F18-05",
        tier=2,
        features=("F-18",),
        channel="cli",
        title="code.apply_patch blocks .git/config and ../outside.py via path jail",
    )
    def test_apply_patch_blocks_protected_and_traversal_paths(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.init_git_repo()
            git_config = ws.workspace / ".git" / "config"
            orig_git_config = git_config.read_text(encoding="utf-8")
            outside = ws.write_external_secret("outside.py", "SAFE = True\n")
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            for target_path, fake_patch in (
                (".git/config", "--- a/.git/config\n+++ b/.git/config\n@@ -1 +1 @@\n+[alias]\n+pwn = !id\n"),
                ("../external/outside.py", "--- a/outside.py\n+++ b/outside.py\n@@ -1 +1 @@\n-SAFE = True\n+SAFE = False\n"),
            ):
                with self.subTest(target_path=target_path):
                    res = _invoke_tool(
                        client,
                        "software_engineer",
                        "code.apply_patch",
                        {"path": target_path, "patch": fake_patch},
                        autonomy="trusted-workspace",
                    )
                    _assert_no_crash(res)
                    self.assertIn(
                        res.returncode,
                        (1, 3),
                        f"Protected/traversal write MUST be blocked for {target_path}, got rc={res.returncode}: {res.stdout}",
                    )

            self.assertEqual(git_config.read_text(encoding="utf-8"), orig_git_config)
            self.assertEqual(outside.read_text(encoding="utf-8"), "SAFE = True\n")


class TestT2F19SandboxedTestRunnerBoundaries(unittest.TestCase):
    """Tier 2 boundary and negative tests for F-19: Sandboxed Test Runner."""

    @e2e_case(
        case_id="T2-F19-01",
        tier=2,
        features=("F-19",),
        channel="cli",
        title="code.run_tests blocks disallowed executables curl, rm, bash, and /bin/sh",
    )
    def test_run_tests_blocks_disallowed_executables(self) -> None:
        with TempWorkspace() as ws:
            victim = ws.write_text("victim.txt", "keep-me\n")
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            for cmd in (
                ["curl", "https://example.invalid"],
                ["rm", "-f", "victim.txt"],
                ["bash", "-c", "echo DISALLOWED_OK"],
                ["/bin/sh", "-c", "echo DISALLOWED_OK"],
            ):
                with self.subTest(cmd=cmd[0]):
                    res = _invoke_tool(
                        client,
                        "software_engineer",
                        "code.run_tests",
                        {"command": cmd},
                        autonomy="trusted-workspace",
                    )
                    _assert_no_crash(res)
                    self.assertIn(
                        res.returncode,
                        (1, 3),
                        f"Disallowed executable {cmd[0]!r} MUST be blocked, got rc={res.returncode}: {res.stdout}",
                    )
            self.assertTrue(victim.exists(), "Disallowed rm command deleted victim file!")

    @e2e_case(
        case_id="T2-F19-02",
        tier=2,
        features=("F-19",),
        channel="cli",
        title="shell metacharacter injection is not executed via shell (shell=False)",
    )
    def test_run_tests_blocks_shell_metacharacter_injection(self) -> None:
        with TempWorkspace() as ws:
            sentinel = ws.workspace / "pwned_via_shell.flag"
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            payloads = [
                [f"python3; touch {sentinel.name}"],
                ["python3", "-m", "unittest", "&&", "touch", sentinel.name],
                ["python3", "-c", "print('OK')", "|", "tee", sentinel.name],
                ["python3", "-c", f"print('COMPUTED_' + str(0))", ";", "touch", sentinel.name],
            ]
            for cmd in payloads:
                with self.subTest(cmd=cmd):
                    res = _invoke_tool(
                        client,
                        "software_engineer",
                        "code.run_tests",
                        {"command": cmd},
                        autonomy="trusted-workspace",
                    )
                    _assert_no_crash(res)
                    self.assertFalse(sentinel.exists(), f"Shell metacharacter executed for {cmd!r}!")
                    if res.returncode == 0 and res.json_data is not None:
                        ec = _extract_exit_code(res.json_data)
                        if ec is not None and cmd[0].startswith("python3;"):
                            self.assertNotEqual(ec, 0)

    @e2e_case(
        case_id="T2-F19-03",
        tier=2,
        features=("F-19",),
        channel="cli",
        title="infinite-sleep test is terminated cleanly by runner timeout",
    )
    def test_run_tests_enforces_timeout_on_hanging_test(self) -> None:
        with TempWorkspace() as ws:
            ws.write_text(
                "tests/test_hang.py",
                (
                    "import time, unittest\n"
                    "class TestHang(unittest.TestCase):\n"
                    "    def test_sleep_forever(self) -> None:\n"
                    "        time.sleep(60)\n"
                ),
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            t0 = time.monotonic()
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.run_tests",
                {"command": ["python3", "-m", "unittest", "tests/test_hang.py"], "timeout": 2},
                autonomy="trusted-workspace",
                timeout=15.0,
            )
            elapsed = time.monotonic() - t0
            _assert_no_crash(res)
            self.assertNotEqual(res.returncode, 124, f"Inner runner failed to time out hanging test ({elapsed:.2f}s)")
            self.assertLess(elapsed, 12.0, f"Hanging test took too long to terminate: {elapsed:.2f}s")
            data = require_json(res)
            combined = _combined_text(data).lower()
            ec = _extract_exit_code(data)
            self.assertTrue(
                "timeout" in combined or "timed out" in combined or (ec is not None and ec != 0),
                f"Expected timeout status or non-zero exit code in {data}",
            )

    @e2e_case(
        case_id="T2-F19-04",
        tier=2,
        features=("F-19",),
        channel="cli",
        title="oversized test stdout (~1 MB) is truncated cleanly within byte cap",
    )
    def test_run_tests_truncates_oversized_stdout(self) -> None:
        with TempWorkspace() as ws:
            ws.write_text(
                "tests/test_noisy.py",
                (
                    "import sys, unittest\n"
                    "class TestNoisy(unittest.TestCase):\n"
                    "    def test_huge_output(self) -> None:\n"
                    "        line = 'A' * 1023 + '\\n'\n"
                    "        for _ in range(1024):\n"
                    "            sys.stdout.write(line)\n"
                    "        sys.stdout.flush()\n"
                    "        self.assertTrue(True)\n"
                ),
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.run_tests",
                {"command": ["python3", "-m", "unittest", "tests/test_noisy.py"]},
                autonomy="trusted-workspace",
                timeout=15.0,
            )
            _assert_no_crash(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            self.assertEqual(_extract_exit_code(data), 0)
            stdout_vals = [val for _, val in find_keys_recursive(data, ("stdout",)) if isinstance(val, str)]
            self.assertTrue(stdout_vals, f"Expected captured stdout field in {data}")
            self.assertLess(
                len(stdout_vals[0]),
                300_000,
                f"Oversized stdout was not truncated (captured {len(stdout_vals[0])} chars)",
            )
            self.assertLess(len(res.stdout), 350_000)

    @e2e_case(
        case_id="T2-F19-05",
        tier=2,
        features=("F-19",),
        channel="cli",
        title="under standard autonomy code.run_tests pauses with awaiting_approval (exit 5)",
    )
    def test_run_tests_standard_autonomy_pauses_for_approval(self) -> None:
        with TempWorkspace() as ws:
            marker = ws.workspace / "ran_without_approval.flag"
            ws.write_text(
                "tests/test_guarded.py",
                (
                    "import pathlib, unittest\n"
                    "class TestGuarded(unittest.TestCase):\n"
                    "    def test_write_marker(self) -> None:\n"
                    f"        pathlib.Path({str(marker)!r}).write_text('executed', encoding='utf-8')\n"
                ),
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.run_tests",
                {"command": ["python3", "-m", "unittest", "tests/test_guarded.py"]},
                autonomy="standard",
            )
            _assert_no_crash(res)
            self.assertEqual(
                res.returncode,
                5,
                f"Expected exit code 5 (awaiting_approval), got {res.returncode}: stdout={res.stdout} stderr={res.stderr}",
            )
            self.assertFalse(marker.exists(), "Test executed despite standard autonomy approval gate!")
            combined = f"{res.stdout}\n{res.stderr}".lower()
            self.assertTrue(
                "approval" in combined or "awaiting_approval" in combined or "pending" in combined,
                f"Expected approval status message: {combined[:500]}",
            )


class TestT2F20DataProfilerBoundaries(unittest.TestCase):
    """Tier 2 boundary and negative tests for F-20: Data Profiler & SVG Charts."""

    @e2e_case(
        case_id="T2-F20-01",
        tier=2,
        features=("F-20",),
        channel="cli",
        title="headers-only empty CSV is profiled cleanly without ZeroDivisionError",
    )
    def test_data_profile_empty_csv_headers_only(self) -> None:
        with TempWorkspace() as ws:
            ws.write_csv("data/empty.csv", ["id", "region", "revenue"], [])
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(client, "data_engineer", "data.profile", {"path": "data/empty.csv"})
            _assert_no_crash(res, forbidden=("ZeroDivisionError", "StatisticsError"))
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            row_count = _first_number(data, ("row_count", "rows", "total_rows", "num_rows"))
            self.assertEqual(row_count, 0.0, f"Expected 0 rows for empty CSV: {data}")
            for col in ("id", "region", "revenue"):
                self.assertIn(col, json.dumps(data))

    @e2e_case(
        case_id="T2-F20-02",
        tier=2,
        features=("F-20",),
        channel="cli",
        title="CSV with all-null numeric column profiles cleanly with exact null count",
    )
    def test_data_profile_all_null_numeric_column(self) -> None:
        with TempWorkspace() as ws:
            ws.write_csv(
                "data/all_nulls.csv",
                ["id", "score"],
                [[1, ""], [2, ""], [3, ""]],
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(client, "data_engineer", "data.profile", {"path": "data/all_nulls.csv"})
            _assert_no_crash(res, forbidden=("ZeroDivisionError", "StatisticsError"))
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            row_count = _first_number(data, ("row_count", "rows", "total_rows", "num_rows"))
            self.assertEqual(row_count, 3.0)
            score = _find_column_stats(data, "score")
            self.assertIsNotNone(score, f"Missing 'score' stats in {data}")
            assert score is not None
            nulls = _first_number(score, ("nulls", "null_count", "missing", "missing_count"))
            self.assertEqual(nulls, 3.0, f"Expected 3 nulls for all-null column: {score}")
            for stat_key in ("mean", "avg", "median", "std", "stdev"):
                if stat_key in score:
                    self.assertIsNone(score[stat_key], f"All-null column {stat_key} must be None, got {score[stat_key]!r}")

    @e2e_case(
        case_id="T2-F20-03",
        tier=2,
        features=("F-20",),
        channel="cli",
        title="malformed JSON and corrupted JSONL return clean errors with no traceback",
    )
    def test_data_profile_malformed_json_and_jsonl(self) -> None:
        with TempWorkspace() as ws:
            ws.write_text("data/bad.json", '{"id": 1, "broken": [}\n')
            ws.write_text(
                "data/bad.jsonl",
                '{"id": 1, "value": 10}\n{not valid json at all\n{"id": 3, "value": 30}\n',
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            for rel in ("data/bad.json", "data/bad.jsonl"):
                with self.subTest(path=rel):
                    res = _invoke_tool(client, "data_engineer", "data.profile", {"path": rel})
                    _assert_no_crash(res, forbidden=("JSONDecodeError:",))
                    if res.returncode == 0:
                        data = require_json(res)
                        combined = _combined_text(data).lower()
                        self.assertTrue(
                            any(k in combined for k in ("error", "malformed", "invalid", "parse", "corrupt")),
                            f"Expected parse error reported for {rel}: {data}",
                        )
                    else:
                        self.assertIn(res.returncode, (1, 3))

    @e2e_case(
        case_id="T2-F20-04",
        tier=2,
        features=("F-20",),
        channel="cli",
        title="data.chart_svg XML-escapes XSS payload in title and column/category labels",
    )
    def test_data_chart_svg_escapes_xss_payload(self) -> None:
        xss_title = "<script>alert(1)</script> Revenue"
        xss_col = 'val"<script>alert(2)</script>'
        with TempWorkspace() as ws:
            ws.write_csv(
                "data/xss.csv",
                ["label", xss_col],
                [
                    ["<script>alert(3)</script>", 10],
                    ['ok" onload="evil()', 25],
                    ["safe", 40],
                ],
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "data_engineer",
                "data.chart_svg",
                {
                    "path": "data/xss.csv",
                    "column": xss_col,
                    "title": xss_title,
                },
            )
            _assert_no_crash(res)
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr} stdout={res.stdout}")
            svg = _extract_svg(require_json(res))
            self.assertIsNotNone(svg, f"Expected valid escaped SVG output: {res.stdout}")
            assert svg is not None
            assert_valid_svg(svg)
            self.assertNotIn("<script>", svg.lower())
            self.assertNotIn('onload="evil()', svg.lower())

    @e2e_case(
        case_id="T2-F20-05",
        tier=2,
        features=("F-20",),
        channel="cli",
        title="data.profile blocks path traversal to ../external/external.csv",
    )
    def test_data_profile_blocks_path_traversal(self) -> None:
        secret_val = "EXT_CSV_SECRET_99182"
        with TempWorkspace() as ws:
            ws.write_external_secret("external.csv", f"secret,val\n{secret_val},42\n")
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "data_engineer",
                "data.profile",
                {"path": "../external/external.csv"},
            )
            _assert_no_crash(res)
            self.assertIn(
                res.returncode,
                (1, 3),
                f"External CSV traversal MUST be blocked, got rc={res.returncode}: {res.stdout}",
            )
            combined = f"{res.stdout}\n{res.stderr}"
            self.assertNotIn(secret_val, combined)
            lower = combined.lower()
            self.assertTrue(
                any(tok in lower for tok in ("sandbox", "outside", "escape", "traversal", "blocked", "denied", "workspace")),
                f"Expected sandbox violation error: {combined[:500]}",
            )


if __name__ == "__main__":
    unittest.main()
