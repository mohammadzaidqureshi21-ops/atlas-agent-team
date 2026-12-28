"""Tier 1 opaque-box E2E feature tests for F-16 through F-20 (25 tests)."""

from __future__ import annotations

import json
import math
import re
from typing import Any
import unittest

from tests.e2e_suite.harness.assertions import (
    assert_english_only,
    assert_execution_envelope,
    assert_no_secrets_leaked,
    assert_valid_mermaid,
    assert_valid_svg,
    find_keys_recursive,
)
from tests.e2e_suite.harness.cli_client import CLIClient, CLIResult, require_json
from tests.e2e_suite.harness.workspace import TempWorkspace
from tests.e2e_suite.registry import e2e_case

_CITATION_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:md|txt|py)):(\d+)")
_SVG_TAG_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.DOTALL | re.IGNORECASE)
_SVG_SHAPE_RE = re.compile(r"<(?:rect|circle|ellipse|line|polyline|polygon|path)\b", re.IGNORECASE)
_MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_DIFF_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@", re.MULTILINE)


def _invoke_tool(
    client: CLIClient,
    agent_id: str,
    tool_name: str,
    args: dict[str, Any],
    *,
    autonomy: str | None = None,
    env_extra: dict[str, str] | None = None,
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
    return client.run(*cmd, env_extra=env_extra, timeout=timeout)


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


def _assert_no_traceback(res: CLIResult) -> None:
    combined = f"{res.stdout}\n{res.stderr}"
    if "Traceback (most recent call last)" in combined:
        raise AssertionError(f"Unhandled Python traceback detected:\n{combined[:1200]}")


def _assert_not_simulated(data: Any) -> None:
    for _, val in find_keys_recursive(data, ("is_simulated",)):
        if val is not False:
            raise AssertionError(f"Expected is_simulated to be literal False, got {val!r}")


def _extract_hits(data: Any) -> list[dict[str, Any]]:
    for key in ("hits", "results", "matches", "documents", "chunks", "items"):
        found = find_keys_recursive(data, (key,))
        for _, value in found:
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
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


def _extract_diff(data: Any) -> str | None:
    for _, val in find_keys_recursive(data, ("diff", "patch", "unified_diff")):
        if isinstance(val, str) and "---" in val and "+++" in val and "@@" in val:
            return val
    for text in _collect_strings(data):
        if "---" in text and "+++" in text and _DIFF_HUNK_RE.search(text):
            return text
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


class TestT1F16Research(unittest.TestCase):
    """Tier 1 tests for F-16: Local Document FTS5 Research & Citations."""

    @e2e_case(
        case_id="T1-F16-01",
        tier=1,
        features=("F-16",),
        channel="cli",
        title="research.index indexes seeded markdown documents and reports real counts",
    )
    def test_research_index_seeded_markdown_docs(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(client, "deep_researcher", "research.index", {"path": "."})
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr} stdout={res.stdout}")
            data = require_json(res)
            _assert_not_simulated(data)

            indexed_count = _first_number(
                data,
                ("files_indexed", "indexed_files", "doc_count", "documents_indexed", "indexed_count"),
            )
            chunk_count = _first_number(
                data,
                ("chunks_indexed", "indexed_chunks", "chunk_count", "chunks"),
            )
            self.assertIsNotNone(indexed_count, f"Missing indexed file count in {data}")
            assert indexed_count is not None
            self.assertGreaterEqual(indexed_count, 4)
            if chunk_count is not None:
                self.assertGreaterEqual(chunk_count, 4)

    @e2e_case(
        case_id="T1-F16-02",
        tier=1,
        features=("F-16",),
        channel="cli",
        title="research.query returns BM25-ranked hits referencing real workspace files",
    )
    def test_research_query_returns_ranked_real_hits(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            idx_res = _invoke_tool(client, "deep_researcher", "research.index", {"path": "."})
            self.assertEqual(idx_res.returncode, 0, idx_res.stderr)

            q_res = _invoke_tool(
                client,
                "deep_researcher",
                "research.query",
                {"query": "prev_hash row_hash SHA-256"},
            )
            _assert_no_traceback(q_res)
            self.assertEqual(q_res.returncode, 0, q_res.stderr)
            q_data = require_json(q_res)
            _assert_not_simulated(q_data)
            hits = _extract_hits(q_data)
            self.assertGreaterEqual(len(hits), 1, f"Expected FTS5 hits in {q_data}")

            top_hit_text = json.dumps(hits[0])
            self.assertIn("docs/architecture.md", top_hit_text)
            q_text = _combined_text(q_data)
            assert_english_only(q_text)

            # Verify a query specific to API spec resolves to docs/api_spec.md.
            q2_res = _invoke_tool(
                client,
                "deep_researcher",
                "research.query",
                {"query": "Last-Event-ID SSE"},
            )
            self.assertEqual(q2_res.returncode, 0, q2_res.stderr)
            q2_data = require_json(q2_res)
            hits2 = _extract_hits(q2_data)
            self.assertGreaterEqual(len(hits2), 1, f"Expected SSE hit in {q2_data}")
            self.assertIn("docs/api_spec.md", json.dumps(hits2[0]))

    @e2e_case(
        case_id="T1-F16-03",
        tier=1,
        features=("F-16",),
        channel="cli",
        title="research.brief produces English brief with verified path:line citations",
    )
    def test_research_brief_includes_verified_path_line_citations(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            idx_res = _invoke_tool(client, "deep_researcher", "research.index", {"path": "."})
            self.assertEqual(idx_res.returncode, 0, idx_res.stderr)

            brief_res = _invoke_tool(
                client,
                "deep_researcher",
                "research.brief",
                {"query": "SQLite WAL durability audit hash"},
            )
            _assert_no_traceback(brief_res)
            self.assertEqual(brief_res.returncode, 0, brief_res.stderr)
            brief_data = require_json(brief_res)
            _assert_not_simulated(brief_data)
            combined = _combined_text(brief_data)
            assert_english_only(combined)

            citations = _CITATION_RE.findall(combined)
            self.assertGreaterEqual(
                len(citations),
                1,
                f"Expected at least one path:line citation in brief: {combined[:600]}",
            )
            verified_match = False
            for rel_path, line_str in citations:
                norm_rel = rel_path.lstrip("./")
                target = (ws.workspace / norm_rel).resolve(strict=False)
                self.assertTrue(target.is_relative_to(ws.workspace), f"Citation escaped workspace: {rel_path}")
                self.assertTrue(target.is_file(), f"Cited file does not exist: {rel_path}")
                lines = target.read_text(encoding="utf-8").splitlines()
                line_no = int(line_str)
                self.assertGreaterEqual(line_no, 1)
                self.assertLessEqual(line_no, len(lines), f"Line {line_no} out of range for {rel_path}")
                if norm_rel == "docs/architecture.md":
                    verified_match = True
            self.assertTrue(verified_match, f"Expected citation into docs/architecture.md, got {citations}")

    @e2e_case(
        case_id="T1-F16-04",
        tier=1,
        features=("F-16",),
        channel="cli",
        title="re-indexing after adding a new doc surfaces the new doc in query results",
    )
    def test_research_reindex_surfaces_newly_added_doc(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            r1 = _invoke_tool(client, "deep_researcher", "research.index", {"path": "."})
            self.assertEqual(r1.returncode, 0, r1.stderr)

            unique_token = "ZephyrTelemetryToken7741"
            before = _invoke_tool(client, "deep_researcher", "research.query", {"query": unique_token})
            self.assertEqual(before.returncode, 0, before.stderr)
            self.assertEqual(len(_extract_hits(require_json(before))), 0)

            ws.write_text(
                "docs/telemetry_addendum.md",
                f"# Telemetry Addendum\n\nPrimary tracking key is {unique_token} for latency spikes.\n",
            )
            r2 = _invoke_tool(client, "deep_researcher", "research.index", {"path": "."})
            self.assertEqual(r2.returncode, 0, r2.stderr)

            after = _invoke_tool(client, "deep_researcher", "research.query", {"query": unique_token})
            _assert_no_traceback(after)
            self.assertEqual(after.returncode, 0, after.stderr)
            after_data = require_json(after)
            hits = _extract_hits(after_data)
            self.assertGreaterEqual(len(hits), 1, f"New doc not surfaced after re-index: {after_data}")
            self.assertIn("docs/telemetry_addendum.md", json.dumps(hits[0]))

    @e2e_case(
        case_id="T1-F16-05",
        tier=1,
        features=("F-16",),
        channel="cli",
        title="least-privilege confirms deep_researcher is authorized for research tools",
    )
    def test_deep_researcher_allowlist_permits_research_tools(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            show_res = client.run("agent", "show", "deep_researcher")
            _assert_no_traceback(show_res)
            self.assertEqual(show_res.returncode, 0, show_res.stderr)
            show_data = require_json(show_res)
            allowed_pairs = find_keys_recursive(show_data, ("allowed_tools",))
            self.assertTrue(allowed_pairs, f"Expected allowed_tools in agent show output: {show_data}")
            allowed_tools = set(allowed_pairs[0][1])
            for required in ("research.index", "research.query", "research.brief"):
                self.assertIn(required, allowed_tools)

            self.assertEqual(
                _invoke_tool(client, "deep_researcher", "research.index", {"path": "."}).returncode,
                0,
            )
            self.assertEqual(
                _invoke_tool(client, "deep_researcher", "research.query", {"query": "Meridian"}).returncode,
                0,
            )
            self.assertEqual(
                _invoke_tool(client, "deep_researcher", "research.brief", {"query": "Meridian"}).returncode,
                0,
            )


class TestT1F17Architecture(unittest.TestCase):
    """Tier 1 tests for F-17: System Architecture / ADR / Diagram Generator."""

    @e2e_case(
        case_id="T1-F17-01",
        tier=1,
        features=("F-17",),
        channel="cli",
        title="arch.adr generates structured ADR with Context, Decision, and Consequences",
    )
    def test_arch_adr_generates_structured_sections(self) -> None:
        with TempWorkspace() as ws:
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "solutions_architect",
                "arch.adr",
                {
                    "title": "Adopt SQLite WAL Mode",
                    "context": "Local-first multi-agent runs need concurrent readers and durable writes.",
                    "decision": "Enable WAL journaling mode with short write transactions.",
                    "consequences": ["Fast concurrent reads", "Requires periodic checkpointing"],
                },
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            _assert_not_simulated(data)
            text = _combined_text(data)
            assert_english_only(text)
            self.assertIn("Adopt SQLite WAL Mode", text)
            for section in ("context", "decision", "consequences"):
                self.assertIn(section, text.lower(), f"Missing ADR section {section!r} in:\n{text[:600]}")

    @e2e_case(
        case_id="T1-F17-02",
        tier=1,
        features=("F-17",),
        channel="cli",
        title="arch.diagram emits valid Mermaid flowchart definition with nodes and edges",
    )
    def test_arch_diagram_emits_valid_mermaid(self) -> None:
        with TempWorkspace() as ws:
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "solutions_architect",
                "arch.diagram",
                {
                    "title": "Event Pipeline",
                    "diagram_type": "flowchart",
                    "components": ["IngressAPI", "QueueBroker", "WorkerPool", "LedgerDB"],
                    "edges": [
                        {"from": "IngressAPI", "to": "QueueBroker", "label": "enqueue"},
                        {"from": "QueueBroker", "to": "WorkerPool", "label": "dispatch"},
                        {"from": "WorkerPool", "to": "LedgerDB", "label": "commit"},
                    ],
                },
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            _assert_not_simulated(data)
            mermaid = _extract_mermaid(data)
            self.assertIsNotNone(mermaid, f"No Mermaid definition found in {data}")
            assert mermaid is not None
            assert_valid_mermaid(mermaid)
            for comp in ("IngressAPI", "QueueBroker", "WorkerPool", "LedgerDB"):
                self.assertIn(comp, mermaid)

    @e2e_case(
        case_id="T1-F17-03",
        tier=1,
        features=("F-17",),
        channel="cli",
        title="solutions_architect renders API contract and trade-off table via doc.render",
    )
    def test_solutions_architect_doc_render_contract_and_tradeoffs(self) -> None:
        with TempWorkspace() as ws:
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            body = (
                "## API Contract\n"
                "| Method | Endpoint | Response |\n"
                "|---|---|---|\n"
                "| POST | /api/v1/webhooks | 202 Accepted |\n"
                "| GET | /api/v1/webhooks/{id} | 200 OK |\n\n"
                "## Trade-off Analysis\n"
                "| Option | Latency | Durability |\n"
                "|---|---|---|\n"
                "| SQLite WAL | Low | Single-node |\n"
                "| Postgres Cluster | Medium | Replicated |\n"
            )
            res = _invoke_tool(
                client,
                "solutions_architect",
                "doc.render",
                {"title": "Webhook Service Design Contract", "body": body, "tone": "technical"},
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            _assert_not_simulated(data)
            rendered = _combined_text(data)
            assert_english_only(rendered)
            self.assertIn("Webhook Service Design Contract", rendered)
            self.assertIn("/api/v1/webhooks", rendered)
            self.assertIn("SQLite WAL", rendered)
            self.assertIn("|", rendered)

    @e2e_case(
        case_id="T1-F17-04",
        tier=1,
        features=("F-17",),
        channel="cli",
        title="mission run with architecture prompt produces envelope and ADR/design artifact",
    )
    def test_mission_run_architecture_prompt_returns_adr_or_mermaid(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = client.run(
                "mission",
                "run",
                "--input",
                "Design the system architecture and write an ADR with a Mermaid diagram for an idempotent webhook ingestion service",
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr} stdout={res.stdout}")
            data = require_json(res)
            assert_execution_envelope(
                data,
                expected_engine="local-deterministic",
                expected_provider="none",
            )
            combined = _combined_text(data)
            assert_english_only(combined)

            # Collect artifact contents if run_id is exposed.
            run_ids = find_keys_recursive(data, ("run_id",))
            if run_ids and isinstance(run_ids[0][1], str):
                art_res = client.run("artifact", "list", "--run-id", run_ids[0][1])
                if art_res.returncode == 0 and art_res.json_data is not None:
                    combined += "\n" + _combined_text(art_res.json_data)
                    for _, aid in find_keys_recursive(art_res.json_data, ("artifact_id", "id")):
                        if isinstance(aid, str) and aid.strip():
                            show_art = client.run("artifact", "show", aid)
                            if show_art.returncode == 0 and show_art.json_data is not None:
                                combined += "\n" + _combined_text(show_art.json_data)

            lower = combined.lower()
            has_adr = all(sec in lower for sec in ("context", "decision", "consequences"))
            mermaid = _extract_mermaid({"text": combined})
            has_mermaid = False
            if mermaid is not None:
                assert_valid_mermaid(mermaid)
                has_mermaid = True
            self.assertTrue(
                has_adr or has_mermaid,
                f"Expected ADR sections or valid Mermaid diagram from architecture mission:\n{combined[:800]}",
            )

    @e2e_case(
        case_id="T1-F17-05",
        tier=1,
        features=("F-17",),
        channel="cli",
        title="arch.diagram sequenceDiagram or flowchart preserves all supplied component names",
    )
    def test_arch_diagram_sequence_includes_supplied_components(self) -> None:
        with TempWorkspace() as ws:
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            components = ["ClientPortal", "AuthService", "OrderEngine", "BillingLedger"]
            res = _invoke_tool(
                client,
                "solutions_architect",
                "arch.diagram",
                {
                    "title": "Checkout Flow",
                    "diagram_type": "sequenceDiagram",
                    "components": components,
                    "edges": [
                        {"from": "ClientPortal", "to": "AuthService", "label": "verify token"},
                        {"from": "AuthService", "to": "OrderEngine", "label": "create order"},
                        {"from": "OrderEngine", "to": "BillingLedger", "label": "record charge"},
                    ],
                },
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            mermaid = _extract_mermaid(data)
            self.assertIsNotNone(mermaid, f"Missing Mermaid output in {data}")
            assert mermaid is not None
            assert_valid_mermaid(mermaid)
            header = mermaid.strip().splitlines()[0].strip()
            if header.startswith("```"):
                header = mermaid.strip().splitlines()[1].strip()
            self.assertTrue(
                header.startswith("sequenceDiagram") or header.startswith("flowchart") or header.startswith("graph"),
                f"Unexpected Mermaid diagram header: {header!r}",
            )
            for comp in components:
                self.assertIn(comp, mermaid, f"Component {comp!r} missing from diagram:\n{mermaid}")


class TestT1F18CodeTools(unittest.TestCase):
    """Tier 1 tests for F-18: Code AST Audit, Diff Patch & Git Review."""

    @e2e_case(
        case_id="T1-F18-01",
        tier=1,
        features=("F-18",),
        channel="cli",
        title="code.ast_check parses valid Python module returning symbols and complexity",
    )
    def test_ast_check_valid_python_symbols_and_complexity(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.ast_check",
                {"path": "src_pkg/math_utils.py"},
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            _assert_not_simulated(data)
            text = _combined_text(data)
            self.assertIn("clamp", text)
            self.assertIn("moving_average", text)
            complexity = _first_number(
                data,
                ("complexity", "cyclomatic_complexity", "max_complexity", "total_complexity", "branch_count"),
            )
            self.assertIsNotNone(complexity, f"Expected numeric complexity info in {data}")
            assert complexity is not None
            self.assertGreaterEqual(complexity, 1.0)

    @e2e_case(
        case_id="T1-F18-02",
        tier=1,
        features=("F-18",),
        channel="cli",
        title="code.ast_check flags risky calls such as eval and subprocess shell=True",
    )
    def test_ast_check_flags_risky_calls(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.ast_check",
                {"path": "src_pkg/risky_service.py"},
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            risk_findings = find_keys_recursive(data, ("risks", "findings", "risk_flags", "warnings", "issues"))
            self.assertTrue(risk_findings, f"Expected risk findings field in {data}")
            non_empty = [val for _, val in risk_findings if isinstance(val, list) and len(val) > 0]
            self.assertTrue(non_empty, f"Expected non-empty risky call findings in {data}")
            findings_text = json.dumps(non_empty).lower()
            self.assertIn("eval", findings_text)
            self.assertTrue(
                "shell" in findings_text or "subprocess" in findings_text or "popen" in findings_text,
                f"Expected subprocess/shell=True warning in {findings_text}",
            )

    @e2e_case(
        case_id="T1-F18-03",
        tier=1,
        features=("F-18",),
        channel="cli",
        title="code.git_inspect status and diff inspect a real temp git repository",
    )
    def test_git_inspect_status_and_diff(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.init_git_repo()
            ws.write_text("README.md", "# Meridian Service Platform\n\nUpdated line E2E_DIFF_MARKER_912.\n")
            ws.write_text("untracked_note.txt", "Brand new untracked file.\n")

            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            st_res = _invoke_tool(client, "software_engineer", "code.git_inspect", {"action": "status"})
            _assert_no_traceback(st_res)
            self.assertEqual(st_res.returncode, 0, st_res.stderr)
            st_text = _combined_text(require_json(st_res))
            self.assertIn("README.md", st_text)
            self.assertIn("untracked_note.txt", st_text)

            diff_res = _invoke_tool(client, "software_engineer", "code.git_inspect", {"action": "diff"})
            _assert_no_traceback(diff_res)
            self.assertEqual(diff_res.returncode, 0, diff_res.stderr)
            diff_text = _combined_text(require_json(diff_res))
            self.assertIn("E2E_DIFF_MARKER_912", diff_text)
            self.assertIn("@@", diff_text)

    @e2e_case(
        case_id="T1-F18-04",
        tier=1,
        features=("F-18",),
        channel="cli",
        title="code.propose_patch emits real unified diff without mutating target file",
    )
    def test_propose_patch_does_not_mutate_file(self) -> None:
        with TempWorkspace() as ws:
            proj = ws.seed_sample_python_project()
            target = proj["math_utils"]
            original_content = target.read_text(encoding="utf-8")
            updated_content = original_content + "\ndef double(x: float) -> float:\n    return x * 2\n"

            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.propose_patch",
                {"path": "src_pkg/math_utils.py", "new_content": updated_content},
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            diff = _extract_diff(data)
            self.assertIsNotNone(diff, f"Expected unified diff in propose_patch output: {data}")
            assert diff is not None
            self.assertIn("---", diff)
            self.assertIn("+++", diff)
            self.assertTrue(_DIFF_HUNK_RE.search(diff), f"Missing unified diff hunk header:\n{diff}")
            self.assertIn("+def double(x: float) -> float:", diff)
            self.assertEqual(target.read_text(encoding="utf-8"), original_content)

    @e2e_case(
        case_id="T1-F18-05",
        tier=1,
        features=("F-18",),
        channel="cli",
        title="code.apply_patch under trusted-workspace genuinely modifies target file",
    )
    def test_apply_patch_trusted_workspace_modifies_file(self) -> None:
        with TempWorkspace() as ws:
            proj = ws.seed_sample_python_project()
            target = proj["math_utils"]
            original_content = target.read_text(encoding="utf-8")
            updated_content = original_content + "\ndef triple(x: float) -> float:\n    return x * 3\n"

            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            prop = _invoke_tool(
                client,
                "software_engineer",
                "code.propose_patch",
                {"path": "src_pkg/math_utils.py", "new_content": updated_content},
            )
            self.assertEqual(prop.returncode, 0, prop.stderr)
            diff = _extract_diff(require_json(prop))
            self.assertIsNotNone(diff, f"Expected unified diff from propose_patch: {prop.stdout}")
            assert diff is not None

            apply_res = _invoke_tool(
                client,
                "software_engineer",
                "code.apply_patch",
                {"path": "src_pkg/math_utils.py", "patch": diff},
                autonomy="trusted-workspace",
            )
            _assert_no_traceback(apply_res)
            self.assertEqual(apply_res.returncode, 0, f"stderr={apply_res.stderr} stdout={apply_res.stdout}")
            after_content = target.read_text(encoding="utf-8")
            self.assertNotEqual(after_content, original_content)
            self.assertIn("def triple(x: float) -> float:", after_content)
            self.assertIn("return x * 3", after_content)


class TestT1F19SandboxedTestRunner(unittest.TestCase):
    """Tier 1 tests for F-19: Sandboxed Test Runner."""

    @e2e_case(
        case_id="T1-F19-01",
        tier=1,
        features=("F-19",),
        channel="cli",
        title="code.run_tests executes passing unittest suite and reports exit 0 and count",
    )
    def test_run_tests_passing_unittest_suite(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.run_tests",
                {"command": ["python3", "-m", "unittest", "tests/test_math_utils.py"]},
                autonomy="trusted-workspace",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr} stdout={res.stdout}")
            data = require_json(res)
            exit_code = _extract_exit_code(data)
            self.assertEqual(exit_code, 0, f"Expected test exit_code 0 in {data}")
            combined = _combined_text(data)
            test_count = _first_number(data, ("tests_run", "test_count", "ran", "passed"))
            self.assertTrue(
                (test_count is not None and int(test_count) == 2) or "Ran 2 tests" in combined,
                f"Expected real count of 2 tests in {data}",
            )

    @e2e_case(
        case_id="T1-F19-02",
        tier=1,
        features=("F-19",),
        channel="cli",
        title="code.run_tests captures non-zero exit code for failing unittest file",
    )
    def test_run_tests_failing_unittest_captures_nonzero_exit(self) -> None:
        with TempWorkspace() as ws:
            ws.write_text(
                "tests/test_failing_sample.py",
                (
                    "import unittest\n"
                    "class TestFailingSample(unittest.TestCase):\n"
                    "    def test_pass(self) -> None:\n"
                    "        self.assertEqual(2 + 2, 4)\n"
                    "    def test_intentional_failure(self) -> None:\n"
                    "        self.assertEqual(1, 999, 'EXPECTED_MISMATCH_404')\n"
                ),
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.run_tests",
                {"command": ["python3", "-m", "unittest", "tests/test_failing_sample.py"]},
                autonomy="trusted-workspace",
            )
            _assert_no_traceback(res)
            data = require_json(res)
            exit_code = _extract_exit_code(data)
            self.assertIsNotNone(exit_code, f"Expected numeric test exit code in {data}")
            assert exit_code is not None
            self.assertNotEqual(exit_code, 0, f"Failing unittest must report non-zero exit code: {data}")
            combined = _combined_text(data)
            self.assertIn("FAILED", combined)
            self.assertIn("EXPECTED_MISMATCH_404", combined)

    @e2e_case(
        case_id="T1-F19-03",
        tier=1,
        features=("F-19",),
        channel="cli",
        title="code.run_tests strips secret env vars from executed test subprocess",
    )
    def test_run_tests_strips_secret_env_vars(self) -> None:
        dummy_openai = "sk-test-OPENAI_SCRUB_CANARY_9876543210"
        dummy_aws = "AKIA_TEST_SECRET_CANARY_1234567890"
        with TempWorkspace() as ws:
            ws.write_text(
                "tests/test_env_scrub.py",
                (
                    "import os, unittest\n"
                    "class TestEnvScrub(unittest.TestCase):\n"
                    "    def test_api_keys_removed(self) -> None:\n"
                    "        self.assertNotIn('OPENAI_API_KEY', os.environ)\n"
                    "        self.assertNotIn('AWS_SECRET_ACCESS_KEY', os.environ)\n"
                    "        for k in os.environ:\n"
                    "            self.assertFalse(k.endswith('_API_KEY'), f'Leaked key {k}')\n"
                ),
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.run_tests",
                {"command": ["python3", "-m", "unittest", "tests/test_env_scrub.py"]},
                autonomy="trusted-workspace",
                env_extra={
                    "OPENAI_API_KEY": dummy_openai,
                    "AWS_SECRET_ACCESS_KEY": dummy_aws,
                },
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr} stdout={res.stdout}")
            data = require_json(res)
            self.assertEqual(_extract_exit_code(data), 0, f"Secret env vars were NOT stripped: {data}")
            assert_no_secrets_leaked(f"{res.stdout}\n{res.stderr}", [dummy_openai, dummy_aws])

    @e2e_case(
        case_id="T1-F19-04",
        tier=1,
        features=("F-19",),
        channel="cli",
        title="code.run_tests captures both stdout and stderr faithfully",
    )
    def test_run_tests_captures_stdout_and_stderr(self) -> None:
        with TempWorkspace() as ws:
            ws.write_text(
                "tests/test_streams.py",
                (
                    "import sys, unittest\n"
                    "class TestStreams(unittest.TestCase):\n"
                    "    def test_emit_markers(self) -> None:\n"
                    "        sys.stdout.write('ATLAS_STDOUT_MARKER_7391\\n')\n"
                    "        sys.stdout.flush()\n"
                    "        sys.stderr.write('ATLAS_STDERR_MARKER_8462\\n')\n"
                    "        sys.stderr.flush()\n"
                    "        self.assertTrue(True)\n"
                ),
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "software_engineer",
                "code.run_tests",
                {"command": ["python3", "-m", "unittest", "tests/test_streams.py"]},
                autonomy="trusted-workspace",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            self.assertEqual(_extract_exit_code(data), 0)
            combined = _combined_text(data)
            self.assertIn("ATLAS_STDOUT_MARKER_7391", combined)
            self.assertIn("ATLAS_STDERR_MARKER_8462", combined)

    @e2e_case(
        case_id="T1-F19-05",
        tier=1,
        features=("F-19",),
        channel="cli",
        title="least-privilege denies comms_writer from invoking code.run_tests",
    )
    def test_comms_writer_denied_run_tests(self) -> None:
        with TempWorkspace() as ws:
            marker = ws.workspace / "should_not_exist.txt"
            ws.write_text(
                "tests/test_touch.py",
                (
                    "import pathlib, unittest\n"
                    "class TestTouch(unittest.TestCase):\n"
                    "    def test_side_effect(self) -> None:\n"
                    f"        pathlib.Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n"
                ),
            )
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "comms_writer",
                "code.run_tests",
                {"command": ["python3", "-m", "unittest", "tests/test_touch.py"]},
                autonomy="trusted-workspace",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 3, f"Expected exit 3 (denied), got {res.returncode}: {res.stdout} {res.stderr}")
            self.assertFalse(marker.exists(), "Unauthorized agent executed code.run_tests!")


class TestT1F20DataProfiler(unittest.TestCase):
    """Tier 1 tests for F-20: CSV/JSON/SQLite Data Profiler & SVG Charts."""

    @e2e_case(
        case_id="T1-F20-01",
        tier=1,
        features=("F-20",),
        channel="cli",
        title="data.profile computes exact CSV rows, columns, nulls, duplicates, and numeric stats",
    )
    def test_data_profile_csv_stats_accuracy(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_dataset()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(client, "data_engineer", "data.profile", {"path": "data/sales.csv"})
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            _assert_not_simulated(data)

            row_count = _first_number(data, ("row_count", "rows", "total_rows", "num_rows"))
            self.assertEqual(row_count, 12.0, f"Expected 12 rows in {data}")

            dup_count = _first_number(data, ("duplicate_rows", "duplicates", "duplicate_count", "num_duplicates"))
            self.assertEqual(dup_count, 1.0, f"Expected 1 duplicate row in {data}")

            raw_text = json.dumps(data)
            for col in ("id", "region", "category", "revenue", "units", "quarter"):
                self.assertIn(col, raw_text)

            rev = _find_column_stats(data, "revenue")
            self.assertIsNotNone(rev, f"Missing column stats for 'revenue' in {data}")
            assert rev is not None
            rev_nulls = _first_number(rev, ("nulls", "null_count", "missing", "missing_count"))
            self.assertEqual(rev_nulls, 1.0, f"Expected 1 null in revenue: {rev}")
            rev_mean = _first_number(rev, ("mean", "avg"))
            rev_median = _first_number(rev, ("median", "p50"))
            rev_std = _first_number(rev, ("std", "stdev", "stddev", "std_dev"))
            self.assertIsNotNone(rev_mean, f"Missing mean for revenue: {rev}")
            self.assertIsNotNone(rev_median, f"Missing median for revenue: {rev}")
            self.assertIsNotNone(rev_std, f"Missing std for revenue: {rev}")
            assert rev_mean is not None and rev_median is not None and rev_std is not None
            self.assertAlmostEqual(rev_mean, 1250.227, delta=0.5)
            self.assertAlmostEqual(rev_median, 1200.5, delta=0.01)
            # Accept either sample stdev (~547.74) or population pstdev (~522.25).
            self.assertTrue(515.0 <= rev_std <= 555.0, f"Unexpected std for revenue: {rev_std}")

    @e2e_case(
        case_id="T1-F20-02",
        tier=1,
        features=("F-20",),
        channel="cli",
        title="data.profile profiles JSONL file with exact record count and numeric stats",
    )
    def test_data_profile_jsonl_file(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_dataset()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(client, "data_engineer", "data.profile", {"path": "data/events.jsonl"})
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            _assert_not_simulated(data)

            row_count = _first_number(data, ("row_count", "rows", "total_rows", "num_rows", "record_count"))
            self.assertEqual(row_count, 6.0, f"Expected 6 JSONL records in {data}")
            serialized = json.dumps(data)
            for field in ("event_id", "service", "latency_ms", "status"):
                self.assertIn(field, serialized)
            lat = _find_column_stats(data, "latency_ms")
            self.assertIsNotNone(lat, f"Missing latency_ms stats in {data}")
            assert lat is not None
            lat_mean = _first_number(lat, ("mean", "avg"))
            self.assertIsNotNone(lat_mean, f"Missing latency_ms mean in {lat}")
            assert lat_mean is not None
            self.assertAlmostEqual(lat_mean, 752.0 / 6.0, delta=0.5)

    @e2e_case(
        case_id="T1-F20-03",
        tier=1,
        features=("F-20",),
        channel="cli",
        title="data.profile profiles SQLite database schema and table row counts",
    )
    def test_data_profile_sqlite_schema_and_counts(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_dataset()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(client, "data_engineer", "data.profile", {"path": "data/metrics.db"})
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            _assert_not_simulated(data)

            serialized = json.dumps(data)
            self.assertIn("services", serialized)
            self.assertIn("deployments", serialized)

            # Verify exact row counts for both tables.
            svc_stats = _find_column_stats(data, "services")
            dep_stats = _find_column_stats(data, "deployments")
            found_counts: dict[str, float] = {}
            for table_name, node in (("services", svc_stats), ("deployments", dep_stats)):
                if isinstance(node, dict):
                    cnt = _first_number(node, ("row_count", "rows", "count"))
                    if cnt is not None:
                        found_counts[table_name] = cnt
            if "services" not in found_counts or "deployments" not in found_counts:
                for _, tables in find_keys_recursive(data, ("tables",)):
                    if isinstance(tables, dict):
                        for tname in ("services", "deployments"):
                            val = tables.get(tname)
                            if isinstance(val, dict):
                                cnt = _first_number(val, ("row_count", "rows", "count"))
                                if cnt is not None:
                                    found_counts[tname] = cnt
                    elif isinstance(tables, list):
                        for item in tables:
                            if isinstance(item, dict):
                                tname = item.get("name") or item.get("table")
                                if tname in ("services", "deployments"):
                                    cnt = _first_number(item, ("row_count", "rows", "count"))
                                    if cnt is not None:
                                        found_counts[str(tname)] = cnt
            self.assertEqual(found_counts.get("services"), 3.0, f"Expected services=3 in {data}")
            self.assertEqual(found_counts.get("deployments"), 5.0, f"Expected deployments=5 in {data}")

    @e2e_case(
        case_id="T1-F20-04",
        tier=1,
        features=("F-20",),
        channel="cli",
        title="data.chart_svg emits valid SVG chart with real geometric primitives",
    )
    def test_data_chart_svg_valid_primitives(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_dataset()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "data_engineer",
                "data.chart_svg",
                {
                    "path": "data/sales.csv",
                    "column": "revenue",
                    "title": "Sales Revenue Histogram",
                },
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            _assert_not_simulated(data)
            svg = _extract_svg(data)
            self.assertIsNotNone(svg, f"No SVG output found in {data}")
            assert svg is not None
            assert_valid_svg(svg)
            self.assertIn("Sales Revenue Histogram", svg)
            shapes = _SVG_SHAPE_RE.findall(svg)
            self.assertGreaterEqual(len(shapes), 3, f"Expected real chart shapes (>=3), got {len(shapes)} in SVG")

    @e2e_case(
        case_id="T1-F20-05",
        tier=1,
        features=("F-20",),
        channel="cli",
        title="data.transform_plan emits concrete multi-step ETL plan for seeded CSV",
    )
    def test_data_transform_plan_concrete_etl_steps(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_dataset()
            client = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = _invoke_tool(
                client,
                "data_engineer",
                "data.transform_plan",
                {
                    "path": "data/sales.csv",
                    "goal": "Deduplicate rows, impute missing numeric values, and validate schema",
                },
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = require_json(res)
            _assert_not_simulated(data)
            steps_found = find_keys_recursive(data, ("steps", "plan", "operations", "transforms"))
            step_lists = [val for _, val in steps_found if isinstance(val, list) and len(val) >= 2]
            self.assertTrue(step_lists, f"Expected concrete ETL step list (>=2 steps) in {data}")
            combined = _combined_text(data).lower()
            assert_english_only(_combined_text(data))
            self.assertTrue(
                "dedup" in combined or "duplicate" in combined,
                f"Expected deduplication step in ETL plan: {combined[:600]}",
            )
            self.assertTrue(
                "null" in combined or "missing" in combined or "impute" in combined or "fill" in combined,
                f"Expected null-handling step in ETL plan: {combined[:600]}",
            )
            self.assertTrue(
                "revenue" in combined or "units" in combined or "sales.csv" in combined,
                f"Expected real dataset references in ETL plan: {combined[:600]}",
            )


if __name__ == "__main__":
    unittest.main()
