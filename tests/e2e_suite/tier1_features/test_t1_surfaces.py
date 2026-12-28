"""Tier 1 feature-coverage E2E tests for F-26 (CLI/REST/SSE), F-27 (Web SPA), and F-28 (Plugin/MCP)."""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
from typing import Any
import unittest

from tests.e2e_suite.harness.api_client import APIClient, LiveServerManager, SSEEvent
from tests.e2e_suite.harness.cli_client import CLIClient, require_json
from tests.e2e_suite.harness.mcp_client import MCPStdioClient
from tests.e2e_suite.harness.plugin_client import (
    parse_frontmatter,
    read_plugin_manifest,
    validate_plugin,
)
from tests.e2e_suite.harness.assertions import (
    assert_english_only,
    assert_no_secrets_leaked,
    assert_no_xss_sinks,
)
from tests.e2e_suite.harness.workspace import PLUGIN_DIR, TempWorkspace
from tests.e2e_suite.registry import e2e_case

EXPECTED_AGENT_IDS: frozenset[str] = frozenset(
    {
        "chief_of_staff",
        "deep_researcher",
        "solutions_architect",
        "software_engineer",
        "data_engineer",
        "comms_writer",
        "ops_manager",
        "qa_security_auditor",
    }
)

EXPECTED_VIEW_MODULES: tuple[str, ...] = (
    "/views/launcher.js",
    "/views/roster.js",
    "/views/dag_board.js",
    "/views/approvals.js",
    "/views/artifacts.js",
    "/views/memory_ops.js",
    "/views/replay_audit.js",
    "/views/settings.js",
)

EXPECTED_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "submit_mission",
        "get_run_status",
        "route_request",
        "search_memory",
        "profile_data",
        "scan_secrets",
        "list_approvals",
    }
)

_CORE_OPENAPI_PATHS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("/api/v1/health", ("get",)),
    ("/api/v1/agents", ("get",)),
    ("/api/v1/agents/route", ("post",)),
    ("/api/v1/missions", ("get", "post")),
    ("/api/v1/runs", ("get",)),
    ("/api/v1/runs/{run_id}/events", ("get",)),
    ("/api/v1/approvals", ("get",)),
    ("/api/v1/artifacts", ("get",)),
    ("/api/v1/memory", ("get", "post")),
    ("/api/v1/audit/verify", ("get",)),
    ("/api/v1/settings", ("get",)),
)

_MOCK_DATA_RE = re.compile(
    r"\b(?:mockData|MOCK_DATA|MOCK_MISSIONS|sampleRuns|SAMPLE_DATA|FAKE_DATA|dummyData|HARDCODED_[A-Z0-9_]+|lorem\s+ipsum)\b|TODO:\s*wire",
    re.IGNORECASE,
)

_FORBIDDEN_TECH_RE = re.compile(r"\b(?:FastAPI|Uvicorn|SQLite|Pydantic)\b", re.IGNORECASE)
_HYPHEN_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_JS_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_JS_STRING_RE = re.compile(r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')""")
_FIRST_SECOND_PERSON_RE = re.compile(r"^(?:i|we|you|my|our|your)\b", re.IGNORECASE)


class _VisibleHTMLTextExtractor(HTMLParser):
    """Extract visible text nodes and label attributes while skipping script/style bodies."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in ("script", "style", "noscript"):
            self._skip_depth += 1
            return
        for attr_name, attr_val in attrs:
            if attr_val and attr_name.lower() in ("aria-label", "placeholder", "title", "alt"):
                self.text_parts.append(attr_val)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self.text_parts.append(stripped)

    def combined(self) -> str:
        return "\n".join(self.text_parts)


def _extract_agents_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("agents"), list):
            items = payload["agents"]
        elif isinstance(payload.get("items"), list):
            items = payload["items"]
        else:
            raise AssertionError(f"Expected agents list in payload keys={sorted(payload.keys())}")
    else:
        raise AssertionError(f"Expected list or dict for agent list, got {type(payload).__name__}")
    out: list[dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            raise AssertionError(f"Expected dict agent entry, got {type(entry).__name__}")
        out.append(entry)
    return out


def _extract_run_id(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise AssertionError(f"Expected dict mission response, got {type(payload).__name__}")
    for key in ("run_id", "id"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    run_obj = payload.get("run")
    if isinstance(run_obj, dict):
        for key in ("run_id", "id"):
            val = run_obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    raise AssertionError(f"Could not find run_id in response keys={sorted(payload.keys())}")


def _extract_event_seq(ev: SSEEvent) -> int | None:
    if ev.id is not None and ev.id.strip().isdigit():
        return int(ev.id.strip())
    if isinstance(ev.json_data, dict):
        for key in ("seq", "sequence", "event_seq"):
            val = ev.json_data.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    return None


def _wait_for_run_terminal(client: APIClient, run_id: str, timeout: float = 15.0) -> None:
    terminal = {"completed", "succeeded", "done", "failed", "cancelled", "awaiting_approval", "budget_exceeded"}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/runs/{run_id}", timeout=5.0)
        if resp.status == 200 and isinstance(resp.json_data, dict):
            status_val = resp.json_data.get("status")
            if status_val is None and isinstance(resp.json_data.get("run"), dict):
                status_val = resp.json_data["run"].get("status")
            if isinstance(status_val, str) and status_val.lower() in terminal:
                return
        time.sleep(0.2)


def _start_team_mission(client: APIClient, prompt: str) -> str:
    resp = client.post(
        "/api/v1/missions",
        json_body={
            "input": prompt,
            "mode": "team",
            "engine": "local-deterministic",
        },
        timeout=30.0,
    )
    if resp.status not in (200, 201, 202):
        raise AssertionError(
            f"POST /api/v1/missions failed with HTTP {resp.status}: {resp.text[:400]}"
        )
    if not isinstance(resp.json_data, dict):
        raise AssertionError(f"Expected JSON dict from POST /api/v1/missions, got {resp.text[:300]!r}")
    return _extract_run_id(resp.json_data)


def _extract_mcp_result_payload(result: Any) -> Any:
    if not isinstance(result, dict):
        raise AssertionError(f"Expected dict MCP tool call result, got {type(result).__name__}")
    if result.get("isError") is True:
        raise AssertionError(f"MCP tool call returned isError=True: {result!r}")
    if "structuredContent" in result and result["structuredContent"] is not None:
        return result["structuredContent"]
    content = result.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict) and isinstance(first.get("text"), str):
            text = first["text"].strip()
            try:
                return json.loads(text)
            except ValueError:
                return text
    return result


def _choose_arg_name(tool_schema: dict[str, Any], candidates: tuple[str, ...]) -> str:
    props = tool_schema.get("properties")
    if isinstance(props, dict):
        for name in candidates:
            if name in props:
                return name
        required = tool_schema.get("required")
        if isinstance(required, list) and required and isinstance(required[0], str):
            return required[0]
    return candidates[0]


def _extract_js_ui_strings(js_source: str) -> list[str]:
    without_comments = _JS_COMMENT_RE.sub(" ", js_source)
    strings: list[str] = []
    for match in _JS_STRING_RE.finditer(without_comments):
        literal = match.group(0)[1:-1]
        if literal.startswith(("/api/", "./", "../", "http://", "https://")):
            continue
        strings.append(literal)
    return strings


class TestTier1Surfaces(unittest.TestCase):
    """Tier 1 isolated happy-path coverage for F-26, F-27, and F-28."""

    @e2e_case(
        case_id="T1-F26-01",
        tier=1,
        features=("F-26",),
        channel="cli",
        title="CLI agent list returns all 8 distinct specialist agent IDs",
    )
    def test_cli_agent_list_returns_all_eight_specialists(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run("agent", "list")
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr}\nstdout={res.stdout}")
            data = require_json(res)
            agents = _extract_agents_list(data)
            ids: list[str] = []
            for entry in agents:
                agent_id = entry.get("agent_id") or entry.get("id")
                self.assertIsInstance(agent_id, str)
                self.assertTrue(agent_id.strip())
                ids.append(agent_id.strip())
                display = entry.get("display_name") or entry.get("name") or ""
                self.assertIsInstance(display, str)
                self.assertTrue(display.strip(), f"Missing display name for agent {agent_id}")
            self.assertEqual(len(ids), 8, f"Expected 8 distinct agents, got {ids}")
            self.assertEqual(frozenset(ids), EXPECTED_AGENT_IDS)
            assert_english_only(res.stdout)

    @e2e_case(
        case_id="T1-F26-02",
        tier=1,
        features=("F-26",),
        channel="api",
        title="REST health endpoint returns status, version, engine_default, and db_ok=True",
    )
    def test_rest_health_contract(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            resp = server.client.get("/api/v1/health")
            self.assertEqual(resp.status, 200, resp.text)
            self.assertIn("application/json", resp.headers.get("content-type", "").lower())
            data = resp.json_data
            self.assertIsInstance(data, dict)
            for key in ("status", "version", "engine_default", "db_ok"):
                self.assertIn(key, data, f"Missing health key {key!r} in {data}")
            self.assertIn(str(data["status"]).lower(), {"ok", "healthy", "ready"})
            self.assertIsInstance(data["version"], str)
            self.assertTrue(data["version"].strip())
            self.assertIn(data["engine_default"], {"auto", "local-deterministic", "live-llm"})
            self.assertIs(data["db_ok"], True)

    @e2e_case(
        case_id="T1-F26-03",
        tier=1,
        features=("F-26",),
        channel="api",
        title="OpenAPI 3.x document and /docs expose core /api/v1 routes",
    )
    def test_openapi_schema_and_docs_served(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            schema_resp = server.client.get("/openapi.json")
            self.assertEqual(schema_resp.status, 200, schema_resp.text)
            self.assertIn("application/json", schema_resp.headers.get("content-type", "").lower())
            doc = schema_resp.json_data
            self.assertIsInstance(doc, dict)
            self.assertTrue(str(doc.get("openapi", "")).startswith("3."), doc.get("openapi"))
            info = doc.get("info")
            self.assertIsInstance(info, dict)
            self.assertTrue(str(info.get("title", "")).strip())
            self.assertTrue(str(info.get("version", "")).strip())
            paths = doc.get("paths")
            self.assertIsInstance(paths, dict)
            for route, methods in _CORE_OPENAPI_PATHS:
                self.assertIn(route, paths, f"Missing OpenAPI route {route}")
                route_spec = paths[route]
                self.assertIsInstance(route_spec, dict)
                for method in methods:
                    self.assertIn(method, route_spec, f"Missing {method.upper()} on {route}")

            docs_resp = server.client.get("/docs")
            self.assertEqual(docs_resp.status, 200)
            self.assertIn("text/html", docs_resp.headers.get("content-type", "").lower())
            lower_html = docs_resp.text.lower()
            self.assertTrue("<!doctype html" in lower_html or "<html" in lower_html)
            self.assertTrue("swagger" in lower_html or "openapi.json" in lower_html)

    @e2e_case(
        case_id="T1-F26-04",
        tier=1,
        features=("F-26",),
        channel="sse",
        title="SSE endpoint streams valid text/event-stream events for a real run",
    )
    def test_sse_streams_real_run_events(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            ws.seed_sample_docs()
            run_id = _start_team_mission(
                server.client,
                "Review README.md and docs/architecture.md and summarize key components",
            )
            status, headers, events = server.client.read_sse_response(
                f"/api/v1/runs/{run_id}/events",
                max_events=50,
                timeout=10.0,
            )
            self.assertEqual(status, 200, server.client.last_sse_body)
            self.assertIn("text/event-stream", headers.get("content-type", "").lower())
            self.assertGreaterEqual(len(events), 2, "Expected at least 2 SSE events for a team run")

            seqs: list[int] = []
            for ev in events:
                self.assertTrue(ev.event.strip())
                self.assertTrue(ev.data.strip())
                self.assertIsInstance(ev.json_data, dict, f"SSE event data must be JSON: {ev.data!r}")
                seq = _extract_event_seq(ev)
                if seq is not None:
                    self.assertGreaterEqual(seq, 1)
                    seqs.append(seq)
                assert_english_only(ev.data)

            self.assertGreaterEqual(len(seqs), 2, "Expected sequence numbers on SSE events")
            self.assertEqual(seqs, sorted(set(seqs)), f"SSE sequences not strictly increasing: {seqs}")

    @e2e_case(
        case_id="T1-F26-05",
        tier=1,
        features=("F-26",),
        channel="sse",
        title="SSE replay honors ?after_seq=N and Last-Event-ID header",
    )
    def test_sse_replay_skips_seen_sequence_numbers(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            ws.seed_sample_docs()
            run_id = _start_team_mission(
                server.client,
                "Inspect docs/api_spec.md and draft an executive summary of endpoints",
            )
            _wait_for_run_terminal(server.client, run_id, timeout=15.0)
            status, _, baseline_events = server.client.read_sse_response(
                f"/api/v1/runs/{run_id}/events",
                max_events=100,
                timeout=10.0,
            )
            self.assertEqual(status, 200)
            baseline_seqs = [
                seq for ev in baseline_events if (seq := _extract_event_seq(ev)) is not None
            ]
            self.assertGreaterEqual(len(baseline_seqs), 2, f"Need >=2 sequenced events, got {baseline_seqs}")
            self.assertEqual(baseline_seqs, sorted(set(baseline_seqs)))

            cutoff = baseline_seqs[1] if len(baseline_seqs) >= 3 else baseline_seqs[0]
            expected_after = [s for s in baseline_seqs if s > cutoff]
            self.assertTrue(expected_after)

            q_status, q_headers, q_events = server.client.read_sse_response(
                f"/api/v1/runs/{run_id}/events",
                after_seq=cutoff,
                max_events=100,
                timeout=4.0,
            )
            self.assertEqual(q_status, 200)
            self.assertIn("text/event-stream", q_headers.get("content-type", "").lower())
            q_seqs = [seq for ev in q_events if (seq := _extract_event_seq(ev)) is not None]
            self.assertTrue(all(s > cutoff for s in q_seqs), f"after_seq={cutoff} replayed old seqs: {q_seqs}")
            self.assertEqual(q_seqs, expected_after)

            h_status, h_headers, h_events = server.client.read_sse_response(
                f"/api/v1/runs/{run_id}/events",
                last_event_id=str(cutoff),
                max_events=100,
                timeout=4.0,
            )
            self.assertEqual(h_status, 200)
            self.assertIn("text/event-stream", h_headers.get("content-type", "").lower())
            h_seqs = [seq for ev in h_events if (seq := _extract_event_seq(ev)) is not None]
            self.assertTrue(all(s > cutoff for s in h_seqs), f"Last-Event-ID={cutoff} replayed old seqs: {h_seqs}")
            self.assertEqual(h_seqs, expected_after)

            tail_status, _, tail_events = server.client.read_sse_response(
                f"/api/v1/runs/{run_id}/events",
                after_seq=baseline_seqs[-1],
                max_events=20,
                timeout=1.5,
            )
            self.assertEqual(tail_status, 200)
            tail_seqs = [seq for ev in tail_events if (seq := _extract_event_seq(ev)) is not None]
            self.assertEqual(tail_seqs, [])

    @e2e_case(
        case_id="T1-F27-01",
        tier=1,
        features=("F-27",),
        channel="web",
        title="Dashboard root serves HTML with Content-Security-Policy header",
    )
    def test_dashboard_root_html_and_csp_header(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            resp = server.client.get("/")
            self.assertEqual(resp.status, 200, resp.text[:300])
            self.assertIn("text/html", resp.headers.get("content-type", "").lower())
            csp = resp.headers.get("content-security-policy", "")
            self.assertTrue(csp.strip(), "Missing Content-Security-Policy header on GET /")
            self.assertTrue(
                "default-src" in csp.lower() or "script-src" in csp.lower(),
                f"CSP missing default-src/script-src: {csp!r}",
            )
            html_lower = resp.text.lower()
            self.assertIn("<!doctype html", html_lower)
            self.assertIn("<html", html_lower)
            self.assertIn("<title", html_lower)
            self.assertIn("styles.css", resp.text)
            self.assertIn("app.js", resp.text)
            self.assertIn('type="module"', html_lower)

    @e2e_case(
        case_id="T1-F27-02",
        tier=1,
        features=("F-27",),
        channel="web",
        title="Static styles.css and app.js return valid MIME types with zero mock data",
    )
    def test_static_css_and_app_js_clean(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            css_resp = server.client.get("/styles.css")
            self.assertEqual(css_resp.status, 200)
            self.assertIn("text/css", css_resp.headers.get("content-type", "").lower())
            self.assertGreater(len(css_resp.text), 200)
            self.assertIn("--", css_resp.text)
            self.assertIsNone(_MOCK_DATA_RE.search(css_resp.text), "Mock marker found in styles.css")

            app_resp = server.client.get("/app.js")
            self.assertEqual(app_resp.status, 200)
            self.assertIn("javascript", app_resp.headers.get("content-type", "").lower())
            self.assertGreater(len(app_resp.text), 200)
            self.assertIn("/api/v1/", app_resp.text)
            mock_hit = _MOCK_DATA_RE.search(app_resp.text)
            self.assertIsNone(mock_hit, f"Mock/sample data indicator found in app.js: {mock_hit}")

    @e2e_case(
        case_id="T1-F27-03",
        tier=1,
        features=("F-27",),
        channel="web",
        title="All 8 dashboard view ES modules are served with valid exports and no mock data",
    )
    def test_all_eight_view_modules_served(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            app_resp = server.client.get("/app.js")
            self.assertEqual(app_resp.status, 200)
            for mod_path in EXPECTED_VIEW_MODULES:
                resp = server.client.get(mod_path)
                self.assertEqual(resp.status, 200, f"Failed fetching {mod_path}: HTTP {resp.status}")
                self.assertIn(
                    "javascript",
                    resp.headers.get("content-type", "").lower(),
                    f"Bad MIME type for {mod_path}",
                )
                self.assertGreater(len(resp.text.strip()), 100, f"Module {mod_path} looks empty")
                self.assertRegex(
                    resp.text,
                    r"\bexport\s+(?:default\s+|async\s+)?(?:function|const|class|\{)",
                    f"Module {mod_path} missing ES module export",
                )
                mock_hit = _MOCK_DATA_RE.search(resp.text)
                self.assertIsNone(mock_hit, f"Mock marker in {mod_path}: {mock_hit}")
                filename = Path(mod_path).name
                self.assertIn(filename, app_resp.text, f"app.js does not reference {filename}")

    @e2e_case(
        case_id="T1-F27-04",
        tier=1,
        features=("F-27",),
        channel="web",
        title="Dashboard HTML, app.js, and all 8 view modules pass XSS sink audit",
    )
    def test_dashboard_assets_have_no_xss_sinks(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            asset_paths = ("/", "/app.js", *EXPECTED_VIEW_MODULES)
            for path in asset_paths:
                resp = server.client.get(path)
                self.assertEqual(resp.status, 200, f"Failed fetching {path}: HTTP {resp.status}")
                with self.subTest(asset=path):
                    assert_no_xss_sinks(resp.text)

    @e2e_case(
        case_id="T1-F27-05",
        tier=1,
        features=("F-27",),
        channel="web",
        title="Dashboard UI copy excludes forbidden tech-stack callouts and stays English-only",
    )
    def test_dashboard_ui_copy_no_tech_stack_callouts(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            root_resp = server.client.get("/")
            self.assertEqual(root_resp.status, 200)
            extractor = _VisibleHTMLTextExtractor()
            extractor.feed(root_resp.text)
            visible_html = extractor.combined()
            self.assertTrue(visible_html.strip())
            hit = _FORBIDDEN_TECH_RE.search(visible_html)
            self.assertIsNone(hit, f"Forbidden tech-stack callout in visible HTML: {hit}")
            assert_english_only(visible_html)

            for path in ("/app.js", *EXPECTED_VIEW_MODULES):
                resp = server.client.get(path)
                self.assertEqual(resp.status, 200)
                for literal in _extract_js_ui_strings(resp.text):
                    match = _FORBIDDEN_TECH_RE.search(literal)
                    self.assertIsNone(
                        match,
                        f"Forbidden tech-stack callout {match.group(0)!r} in {path}: {literal!r}",
                    )

    @e2e_case(
        case_id="T1-F28-01",
        tier=1,
        features=("F-28",),
        channel="plugin",
        title="Plugin validator script and CLI plugin validate both exit 0",
    )
    def test_plugin_validator_and_cli_validate_pass(self) -> None:
        script_res = validate_plugin(PLUGIN_DIR)
        self.assertEqual(
            script_res.returncode,
            0,
            f"Validator failed (rc={script_res.returncode}):\nstdout={script_res.stdout}\nstderr={script_res.stderr}",
        )
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            cli_res = cli.run("plugin", "validate")
            self.assertEqual(
                cli_res.returncode,
                0,
                f"CLI plugin validate failed:\nstdout={cli_res.stdout}\nstderr={cli_res.stderr}",
            )
            payload = require_json(cli_res)
            self.assertIsInstance(payload, dict)
            if "valid" in payload:
                self.assertIs(payload["valid"], True)
            if "ok" in payload:
                self.assertIs(payload["ok"], True)
            if "status" in payload:
                self.assertIn(str(payload["status"]).lower(), {"ok", "valid", "pass", "passed"})
            if "errors" in payload:
                self.assertEqual(payload["errors"], [])

    @e2e_case(
        case_id="T1-F28-02",
        tier=1,
        features=("F-28",),
        channel="plugin",
        title="Antigravity plugin structure, manifest, rules, 9 skills, and 8 agents match spec",
    )
    def test_plugin_structure_and_frontmatter_valid(self) -> None:
        self.assertTrue(PLUGIN_DIR.is_dir(), f"Plugin directory missing: {PLUGIN_DIR}")

        manifest = read_plugin_manifest(PLUGIN_DIR)
        self.assertEqual(manifest.get("name"), "atlas-agent-team")
        for key in ("displayName", "version", "description", "skills", "rules", "hooks"):
            self.assertIn(key, manifest, f"Missing plugin.json key {key!r}")
        self.assertIs(manifest.get("disabled"), False)

        mcp_cfg_path = PLUGIN_DIR / "mcp_config.json"
        self.assertTrue(mcp_cfg_path.is_file(), "Missing mcp_config.json")
        mcp_cfg = json.loads(mcp_cfg_path.read_text(encoding="utf-8"))
        self.assertIsInstance(mcp_cfg, dict)
        servers = mcp_cfg.get("mcpServers")
        self.assertIsInstance(servers, dict)
        self.assertGreaterEqual(len(servers), 1)
        first_server = next(iter(servers.values()))
        self.assertIsInstance(first_server, dict)
        self.assertTrue(isinstance(first_server.get("command"), str) and first_server["command"].strip())
        self.assertIsInstance(first_server.get("args"), list)
        self.assertTrue(
            any("mcp_server" in str(a) or str(a) == "mcp" for a in first_server["args"]),
            f"Unexpected MCP args: {first_server['args']}",
        )
        self.assertNotIn("url", first_server)
        self.assertNotIn("serverUrl", first_server)

        hooks_path = PLUGIN_DIR / "hooks.json"
        self.assertTrue(hooks_path.is_file(), "hooks.json must sit directly at plugin root")
        self.assertFalse(
            (PLUGIN_DIR / "hooks" / "hooks.json").exists(),
            "hooks.json must not be nested under hooks/",
        )
        hooks_cfg = json.loads(hooks_path.read_text(encoding="utf-8"))
        self.assertIsInstance(hooks_cfg, dict)
        self.assertIs(hooks_cfg.get("enabled"), False)

        rules_path = PLUGIN_DIR / "rules" / "AGENTS.md"
        self.assertTrue(rules_path.is_file(), "Missing rules/AGENTS.md")
        rules_bytes = rules_path.read_bytes()
        self.assertGreater(len(rules_bytes), 100)
        self.assertLess(len(rules_bytes), 6144, f"rules/AGENTS.md exceeds 6 KB: {len(rules_bytes)} bytes")
        assert_english_only(rules_bytes.decode("utf-8"))

        skill_files = sorted((PLUGIN_DIR / "skills").glob("*/SKILL.md"))
        self.assertEqual(len(skill_files), 9, f"Expected 9 SKILL.md files, found {skill_files}")
        skill_names: set[str] = set()
        for skill_md in skill_files:
            fm = parse_frontmatter(skill_md.read_text(encoding="utf-8"))
            name = fm.get("name")
            desc = fm.get("description")
            self.assertIsInstance(name, str)
            self.assertRegex(name, _HYPHEN_NAME_RE, f"Invalid skill name {name!r}")
            self.assertEqual(name, skill_md.parent.name)
            self.assertIsInstance(desc, str)
            self.assertGreaterEqual(len(desc.strip()), 15)
            self.assertIsNone(
                _FIRST_SECOND_PERSON_RE.match(desc.strip()),
                f"Skill description must be third-person in {skill_md}: {desc!r}",
            )
            skill_names.add(name)
        self.assertIn("team-mission", skill_names)

        agent_files = sorted((PLUGIN_DIR / "agents").glob("*.md"))
        self.assertEqual(len(agent_files), 8, f"Expected 8 agent persona files, found {agent_files}")
        for agent_md in agent_files:
            fm = parse_frontmatter(agent_md.read_text(encoding="utf-8"))
            for key in ("name", "description", "tools", "mainAgent", "subagent", "commandExecutionPolicy"):
                self.assertIn(key, fm, f"Missing frontmatter key {key!r} in {agent_md}")
            self.assertRegex(str(fm["name"]), _HYPHEN_NAME_RE)
            self.assertIsInstance(fm["tools"], list)
            self.assertTrue(fm["tools"], f"Empty tools list in {agent_md}")

    @e2e_case(
        case_id="T1-F28-03",
        tier=1,
        features=("F-28",),
        channel="mcp",
        title="MCP Stdio initialize and ping return JSON-RPC 2.0 with clean stdout",
    )
    def test_mcp_initialize_and_ping_clean_stdout(self) -> None:
        with TempWorkspace() as ws:
            for use_cli_entry in (False, True):
                with self.subTest(use_cli_entry=use_cli_entry):
                    with MCPStdioClient(
                        ws.workspace, ws.data_dir, use_cli_entry=use_cli_entry
                    ) as mcp:
                        init_resp = mcp.initialize()
                        self.assertIsNotNone(init_resp.payload)
                        assert init_resp.payload is not None
                        self.assertEqual(init_resp.payload.get("jsonrpc"), "2.0")
                        self.assertIsNone(init_resp.error, f"initialize error: {init_resp.error}")
                        self.assertIsInstance(init_resp.result, dict)
                        self.assertTrue(str(init_resp.result.get("protocolVersion", "")).strip())
                        caps = init_resp.result.get("capabilities")
                        self.assertIsInstance(caps, dict)
                        self.assertIn("tools", caps)
                        server_info = init_resp.result.get("serverInfo")
                        self.assertIsInstance(server_info, dict)
                        self.assertTrue(str(server_info.get("name", "")).strip())

                        ping_resp = mcp.ping()
                        self.assertIsNotNone(ping_resp.payload)
                        assert ping_resp.payload is not None
                        self.assertEqual(ping_resp.payload.get("jsonrpc"), "2.0")
                        self.assertIsNone(ping_resp.error, f"ping error: {ping_resp.error}")
                        self.assertIsInstance(ping_resp.result, dict)
                        self.assertEqual(mcp.non_json_stdout_lines, [])

    @e2e_case(
        case_id="T1-F28-04",
        tier=1,
        features=("F-28",),
        channel="mcp",
        title="MCP tools/list exposes all 7 required tools with JSON Schema objects",
    )
    def test_mcp_tools_list_exposes_required_tools(self) -> None:
        with TempWorkspace() as ws, MCPStdioClient(ws.workspace, ws.data_dir) as mcp:
            init_resp = mcp.initialize()
            self.assertIsNone(init_resp.error)
            list_resp = mcp.list_tools()
            self.assertIsNone(list_resp.error, f"tools/list error: {list_resp.error}")
            self.assertIsInstance(list_resp.result, dict)
            tools = list_resp.result.get("tools")
            self.assertIsInstance(tools, list)
            seen_names: list[str] = []
            for tool in tools:
                self.assertIsInstance(tool, dict)
                name = tool.get("name")
                self.assertIsInstance(name, str)
                self.assertTrue(name.strip())
                self.assertTrue(str(tool.get("description", "")).strip())
                schema = tool.get("inputSchema")
                self.assertIsInstance(schema, dict)
                self.assertEqual(schema.get("type"), "object")
                seen_names.append(name)
            self.assertEqual(len(seen_names), len(set(seen_names)), f"Duplicate MCP tools: {seen_names}")
            missing = EXPECTED_MCP_TOOLS - set(seen_names)
            self.assertEqual(missing, set(), f"Missing required MCP tools: {sorted(missing)}")
            self.assertEqual(mcp.non_json_stdout_lines, [])

    @e2e_case(
        case_id="T1-F28-05",
        tier=1,
        features=("F-28",),
        channel="mcp",
        title="MCP tools/call executes route_request and scan_secrets genuinely",
    )
    def test_mcp_tools_call_route_and_scan_secrets(self) -> None:
        with TempWorkspace() as ws, MCPStdioClient(ws.workspace, ws.data_dir) as mcp:
            self.assertIsNone(mcp.initialize().error)
            list_resp = mcp.list_tools()
            self.assertIsNone(list_resp.error)
            schemas_by_name = {
                t["name"]: t.get("inputSchema", {})
                for t in list_resp.result["tools"]
                if isinstance(t, dict) and "name" in t
            }

            route_arg = _choose_arg_name(
                schemas_by_name.get("route_request", {}),
                ("input", "text", "request", "query"),
            )
            route_resp = mcp.call_tool(
                "route_request",
                {route_arg: "Profile sales.csv and generate an SVG revenue chart"},
            )
            self.assertIsNone(route_resp.error, f"route_request error: {route_resp.error}")
            route_data = _extract_mcp_result_payload(route_resp.result)
            route_text = json.dumps(route_data) if not isinstance(route_data, str) else route_data
            self.assertIn("data_engineer", route_text)
            assert_english_only(route_text)

            fake_key = "sk-" + "proj_" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
            scan_arg = _choose_arg_name(
                schemas_by_name.get("scan_secrets", {}),
                ("text", "content", "input"),
            )
            scan_resp = mcp.call_tool(
                "scan_secrets",
                {scan_arg: f"token={fake_key}"},
            )
            self.assertIsNone(scan_resp.error, f"scan_secrets error: {scan_resp.error}")
            scan_data = _extract_mcp_result_payload(scan_resp.result)
            self.assertIsInstance(scan_data, dict)
            findings = scan_data.get("findings")
            if isinstance(findings, list):
                self.assertGreaterEqual(len(findings), 1, f"Expected secret finding: {scan_data}")
            else:
                count_val = scan_data.get("count") or scan_data.get("finding_count") or 0
                self.assertGreaterEqual(int(count_val), 1, f"Expected secret finding count >=1: {scan_data}")
            assert_no_secrets_leaked(scan_resp.raw_line, [fake_key])
            self.assertEqual(mcp.non_json_stdout_lines, [])
