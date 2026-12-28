"""Tier 2 boundary and negative-security E2E tests for F-26, F-27, and F-28."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import queue
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from urllib.parse import urlsplit
import uuid

from tests.e2e_suite.harness.api_client import APIClient, LiveServerManager
from tests.e2e_suite.harness.assertions import assert_no_secrets_leaked, assert_no_xss_sinks
from tests.e2e_suite.harness.cli_client import CLIClient
from tests.e2e_suite.harness.mcp_client import MCPStdioClient
from tests.e2e_suite.harness.plugin_client import copy_plugin_to_temp, validate_plugin
from tests.e2e_suite.harness.workspace import (
    PLUGIN_DIR,
    TempWorkspace,
    pick_free_port,
    scrubbed_env,
)
from tests.e2e_suite.registry import e2e_case

_VIEW_MODULES: tuple[str, ...] = (
    "/views/launcher.js",
    "/views/roster.js",
    "/views/dag_board.js",
    "/views/approvals.js",
    "/views/artifacts.js",
    "/views/memory_ops.js",
    "/views/replay_audit.js",
    "/views/settings.js",
)

_EXTERNAL_RESOURCE_RE = re.compile(
    r"""(?:src|href)\s*=\s*['"](https?://[^'"]+)['"]|@import\s+(?:url\()?['"]?(https?://[^'")\s]+)""",
    re.IGNORECASE,
)

_CSS_CUSTOM_PROP_RE = re.compile(r"--[a-zA-Z0-9_-]+\s*:")
_DATA_HTML_RE = re.compile(r"data\s*:\s*text\s*/\s*html", re.IGNORECASE)


def _parse_csp_directives(csp_header: str) -> dict[str, list[str]]:
    directives: dict[str, list[str]] = {}
    for raw_part in csp_header.split(";"):
        part = raw_part.strip()
        if not part:
            continue
        tokens = part.split()
        directives[tokens[0].lower()] = [tok.lower() for tok in tokens[1:]]
    return directives


def _raw_http_get(base_url: str, raw_target: str, timeout: float = 10.0) -> tuple[int, dict[str, str], str]:
    parsed = urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    conn = http.client.HTTPConnection(host, port=port, timeout=timeout)
    try:
        conn.putrequest("GET", raw_target, skip_accept_encoding=True)
        conn.endheaders()
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def _is_port_accepting(host: str, port: int, timeout: float = 0.25) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def _is_external_url(url: str) -> bool:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1", "www.w3.org", "w3.org"):
        return False
    return bool(host)


class TestTier2Surfaces(unittest.TestCase):
    """Tier 2 boundary, failure-mode, and security E2E tests for F-26, F-27, and F-28."""

    @e2e_case(
        case_id="T2-F26-01",
        tier=2,
        features=("F-26",),
        channel="cli",
        title="Invalid CLI subcommands, flags, and missing args return exit code 2",
    )
    def test_cli_invalid_usage_returns_exit_two(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            cases = (
                ("nonexistent-subcommand",),
                ("agent", "list", "--bogus-unknown-flag"),
                ("mission", "run", "--mode", "invalid-mode", "--input", "test"),
                ("mission", "run"),
            )
            for args in cases:
                with self.subTest(args=args):
                    res = cli.run(*args)
                    self.assertEqual(
                        res.returncode,
                        2,
                        f"Expected exit 2 for {args}, got {res.returncode} (stderr={res.stderr!r})",
                    )
                    self.assertTrue(
                        (res.stderr + res.stdout).strip(),
                        f"Expected usage diagnostic for {args}",
                    )

    @e2e_case(
        case_id="T2-F26-02",
        tier=2,
        features=("F-26",),
        channel="api",
        title="Bearer token auth enforces 401 on missing/wrong token and allows valid token",
    )
    def test_bearer_token_protection_enforced(self) -> None:
        secret_token = "e2e-bearer-" + uuid.uuid4().hex
        with TempWorkspace() as ws, LiveServerManager(
            ws.workspace, ws.data_dir, bearer_token=secret_token
        ) as server:
            anon = APIClient(server.base_url)
            wrong = APIClient(server.base_url, bearer_token="invalid-" + uuid.uuid4().hex)
            malformed = APIClient(
                server.base_url,
                default_headers={"Authorization": "Basic dXNlcjpwYXNz"},
            )

            for bad_label, bad_client in (
                ("missing", anon),
                ("wrong", wrong),
                ("malformed_scheme", malformed),
            ):
                with self.subTest(client=bad_label):
                    for path in ("/api/v1/agents", "/api/v1/missions", "/api/v1/settings"):
                        resp = bad_client.get(path)
                        self.assertEqual(
                            resp.status,
                            401,
                            f"{bad_label} token on GET {path} returned {resp.status}: {resp.text[:200]}",
                        )
                        assert_no_secrets_leaked(resp.text, [secret_token])
                    post_resp = bad_client.post(
                        "/api/v1/missions",
                        json_body={"input": "Unauthorized attempt", "mode": "plan"},
                    )
                    self.assertEqual(post_resp.status, 401)
                    assert_no_secrets_leaked(post_resp.text, [secret_token])

            self.assertEqual(server.client.get("/api/v1/agents").status, 200)
            self.assertEqual(server.client.get("/api/v1/settings").status, 200)
            ok_mission = server.client.post(
                "/api/v1/missions",
                json_body={"input": "Authorized plan request", "mode": "plan"},
            )
            self.assertIn(ok_mission.status, (200, 201, 202), ok_mission.text[:300])

    @e2e_case(
        case_id="T2-F26-03",
        tier=2,
        features=("F-26",),
        channel="api",
        title="Cross-origin mutating requests are rejected with HTTP 403 and no side effects",
    )
    def test_cross_origin_mutations_rejected(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            evil_headers = {"Origin": "https://evil.example.com"}

            mission_resp = server.client.post(
                "/api/v1/missions",
                json_body={"input": "Cross-origin CSRF mission", "mode": "plan"},
                headers=evil_headers,
            )
            self.assertEqual(mission_resp.status, 403, mission_resp.text[:250])

            memory_resp = server.client.post(
                "/api/v1/memory",
                json_body={"title": "CSRF Note", "content": "Must never be persisted"},
                headers=evil_headers,
            )
            self.assertEqual(memory_resp.status, 403, memory_resp.text[:250])

            route_resp = server.client.post(
                "/api/v1/agents/route",
                json_body={"input": "Cross-origin route probe"},
                headers={"Origin": "http://attacker.local:9999"},
            )
            self.assertEqual(route_resp.status, 403, route_resp.text[:250])

            missions_list = server.client.get("/api/v1/missions")
            self.assertEqual(missions_list.status, 200)
            self.assertNotIn("Cross-origin CSRF mission", missions_list.text)

            memory_list = server.client.get("/api/v1/memory")
            self.assertEqual(memory_list.status, 200)
            self.assertNotIn("Must never be persisted", memory_list.text)

            same_origin = server.client.post(
                "/api/v1/agents/route",
                json_body={"input": "Same-origin route check"},
                headers={"Origin": server.base_url},
            )
            self.assertEqual(same_origin.status, 200, same_origin.text[:250])

    @e2e_case(
        case_id="T2-F26-04",
        tier=2,
        features=("F-26",),
        channel="cli",
        title="Non-loopback serve binding without AGENT_TEAM_API_TOKEN fails closed",
    )
    def test_non_loopback_serve_without_token_refused(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            for host in ("0.0.0.0", "::"):
                port = pick_free_port("127.0.0.1")
                with self.subTest(host=host):
                    res = cli.run(
                        "serve",
                        "--host",
                        host,
                        "--port",
                        str(port),
                        json_output=False,
                        non_interactive=False,
                        timeout=5.0,
                    )
                    self.assertNotEqual(res.returncode, 0, f"serve --host {host} must fail closed")
                    self.assertNotEqual(
                        res.returncode,
                        124,
                        f"serve --host {host} hung instead of refusing cleanly without token",
                    )
                    combined = (res.stdout + "\n" + res.stderr).lower()
                    self.assertTrue(
                        any(
                            kw in combined
                            for kw in ("token", "agent_team_api_token", "loopback", "auth", host)
                        ),
                        f"Expected clear auth refusal message, got: {combined[:300]!r}",
                    )
                    self.assertFalse(
                        _is_port_accepting("127.0.0.1", port),
                        f"Server unexpectedly bound port {port} despite refusing {host}",
                    )

    @e2e_case(
        case_id="T2-F26-05",
        tier=2,
        features=("F-26",),
        channel="sse",
        title="SSE endpoint returns HTTP 404 immediately for nonexistent run ID",
    )
    def test_sse_nonexistent_run_returns_404_fast(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            start = time.monotonic()
            status, headers, events = server.client.read_sse_response(
                "/api/v1/runs/nonexistent-id-000000/events",
                max_events=5,
                timeout=4.0,
            )
            elapsed = time.monotonic() - start
            self.assertEqual(status, 404, f"Expected 404, got {status} (body={server.client.last_sse_body[:200]!r})")
            self.assertEqual(events, [])
            self.assertLess(elapsed, 3.5, f"SSE 404 took too long ({elapsed:.2f}s), possible hang")
            self.assertNotIn("text/event-stream", headers.get("content-type", "").lower())

    @e2e_case(
        case_id="T2-F27-01",
        tier=2,
        features=("F-27",),
        channel="web",
        title="Path traversal requests on static mount are blocked without leaking source",
    )
    def test_static_path_traversal_blocked(self) -> None:
        traversal_targets = (
            "/../src/agent_team/config.py",
            "/views/../../pyproject.toml",
            "/%2e%2e/src/agent_team/config.py",
            "/views/%2e%2e/%2e%2e/pyproject.toml",
            "/..%2f..%2fetc%2fpasswd",
            "/views/..%2f..%2fsrc%2fagent_team%2fconfig.py",
        )
        leak_markers = ("class AppConfig", "def from_env", "[project]", "root:x:0:0:")
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            for target in traversal_targets:
                with self.subTest(target=target):
                    status, _, body = _raw_http_get(server.base_url, target)
                    self.assertIn(
                        status,
                        (400, 403, 404),
                        f"Traversal path {target} returned HTTP {status}: {body[:200]!r}",
                    )
                    for marker in leak_markers:
                        self.assertNotIn(marker, body, f"Source leak marker {marker!r} for {target}")

    @e2e_case(
        case_id="T2-F27-02",
        tier=2,
        features=("F-27",),
        channel="web",
        title="Missing static view modules return HTTP 404 rather than HTML fallback",
    )
    def test_nonexistent_view_module_returns_404(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            for path in ("/views/does_not_exist.js", "/views/does_not_exist.js?v=1", "/missing.css"):
                with self.subTest(path=path):
                    resp = server.client.get(path)
                    self.assertEqual(resp.status, 404, f"Expected 404 for {path}, got {resp.status}")
                    self.assertNotIn("<!doctype html", resp.text.lower())

    @e2e_case(
        case_id="T2-F27-03",
        tier=2,
        features=("F-27",),
        channel="web",
        title="Content-Security-Policy strictly forbids unsafe-eval and unsafe script sources",
    )
    def test_csp_forbids_unsafe_eval_and_wildcards(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            resp = server.client.get("/")
            self.assertEqual(resp.status, 200)
            csp = resp.headers.get("content-security-policy", "")
            self.assertTrue(csp.strip(), "Missing Content-Security-Policy header")
            self.assertNotIn("unsafe-eval", csp.lower(), f"CSP allows unsafe-eval: {csp!r}")

            directives = _parse_csp_directives(csp)
            script_tokens = directives.get("script-src") or directives.get("default-src")
            self.assertIsNotNone(script_tokens, f"CSP lacks script-src/default-src: {csp!r}")
            assert script_tokens is not None
            for forbidden in ("*", "'unsafe-eval'", "data:", "blob:", "http:", "https:"):
                self.assertNotIn(
                    forbidden,
                    script_tokens,
                    f"CSP script directive allows forbidden token {forbidden!r}: {script_tokens}",
                )
            if "object-src" in directives:
                self.assertNotIn("*", directives["object-src"])

    @e2e_case(
        case_id="T2-F27-04",
        tier=2,
        features=("F-27",),
        channel="web",
        title="XSS payloads submitted via mission/memory APIs stay raw/unexecuted and uninjected",
    )
    def test_xss_payload_via_api_not_injected_into_html(self) -> None:
        payload = "<img src=x onerror=alert(1)><script>window.__atlas_xss=1</script>"
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            m_resp = server.client.post(
                "/api/v1/missions",
                json_body={
                    "input": f"Document this untrusted snippet safely: {payload}",
                    "mode": "plan",
                    "engine": "local-deterministic",
                },
            )
            self.assertIn(m_resp.status, (200, 201, 202), m_resp.text[:300])
            self.assertIn("application/json", m_resp.headers.get("content-type", "").lower())

            mem_resp = server.client.post(
                "/api/v1/memory",
                json_body={"title": f"XSS {payload}", "content": f"Body {payload}"},
            )
            self.assertIn(mem_resp.status, (200, 201), mem_resp.text[:300])
            self.assertIn("application/json", mem_resp.headers.get("content-type", "").lower())

            art_resp = server.client.get("/api/v1/artifacts")
            self.assertEqual(art_resp.status, 200)
            self.assertIn("application/json", art_resp.headers.get("content-type", "").lower())
            artifacts_raw = art_resp.json_data
            items = (
                artifacts_raw
                if isinstance(artifacts_raw, list)
                else (artifacts_raw.get("artifacts") or artifacts_raw.get("items") or [])
                if isinstance(artifacts_raw, dict)
                else []
            )
            for item in items:
                if not isinstance(item, dict):
                    continue
                art_id = item.get("artifact_id") or item.get("id")
                if not art_id:
                    continue
                dl = server.client.get(f"/api/v1/artifacts/{art_id}/download")
                if dl.status == 200:
                    ct = dl.headers.get("content-type", "").lower()
                    if "text/html" in ct:
                        self.assertNotIn("<script>window.__atlas_xss=1</script>", dl.text)
                        self.assertNotIn("<img src=x onerror=alert(1)>", dl.text)

            home = server.client.get("/")
            self.assertEqual(home.status, 200)
            self.assertNotIn("<img src=x onerror=alert(1)>", home.text)
            self.assertNotIn("<script>window.__atlas_xss=1</script>", home.text)
            assert_no_xss_sinks(home.text)

    @e2e_case(
        case_id="T2-F27-05",
        tier=2,
        features=("F-27",),
        channel="web",
        title="Dashboard defines dark/light CSS themes and has zero data:text/html or CDN dependencies",
    )
    def test_dashboard_themes_and_offline_self_containment(self) -> None:
        with TempWorkspace() as ws, LiveServerManager(ws.workspace, ws.data_dir) as server:
            css_resp = server.client.get("/styles.css")
            self.assertEqual(css_resp.status, 200)
            css = css_resp.text
            self.assertGreaterEqual(
                len(_CSS_CUSTOM_PROP_RE.findall(css)),
                4,
                "Expected CSS custom properties for theming in styles.css",
            )
            css_lower = css.lower()
            self.assertIn("dark", css_lower, "styles.css missing dark theme definition")
            self.assertIn("light", css_lower, "styles.css missing light theme definition")

            for path in ("/", "/styles.css", "/app.js", *_VIEW_MODULES):
                resp = server.client.get(path)
                self.assertEqual(resp.status, 200, f"Failed fetching {path}")
                with self.subTest(asset=path):
                    self.assertIsNone(
                        _DATA_HTML_RE.search(resp.text),
                        f"Forbidden data:text/html URI found in {path}",
                    )
                    for match in _EXTERNAL_RESOURCE_RE.finditer(resp.text):
                        url = match.group(1) or match.group(2)
                        self.assertFalse(
                            _is_external_url(url),
                            f"External CDN/network dependency {url!r} found in {path}",
                        )

    @e2e_case(
        case_id="T2-F28-01",
        tier=2,
        features=("F-28",),
        channel="plugin",
        title="Plugin validator fails cleanly when plugin.json is missing or directory absent",
    )
    def test_plugin_validator_rejects_missing_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas_plugin_mut_") as td:
            td_path = Path(td)
            plugin_copy = copy_plugin_to_temp(td_path, PLUGIN_DIR)
            (plugin_copy / "plugin.json").unlink()
            res = validate_plugin(plugin_copy)
            self.assertNotEqual(res.returncode, 0, "Validator must fail when plugin.json is missing")
            combined = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                "plugin.json" in combined or "manifest" in combined,
                f"Expected plugin.json diagnostic, got: {combined[:300]!r}",
            )

            missing_dir = td_path / "does-not-exist"
            missing_res = validate_plugin(missing_dir)
            self.assertNotEqual(missing_res.returncode, 0)

    @e2e_case(
        case_id="T2-F28-02",
        tier=2,
        features=("F-28",),
        channel="plugin",
        title="Plugin validator rejects hooks/hooks.json misplacement and invalid root hooks.json",
    )
    def test_plugin_validator_rejects_misplaced_or_invalid_hooks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas_plugin_hooks_") as td:
            td_path = Path(td)
            relocated = copy_plugin_to_temp(td_path / "relocated", PLUGIN_DIR)
            hooks_dir = relocated / "hooks"
            hooks_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(relocated / "hooks.json"), str(hooks_dir / "hooks.json"))
            reloc_res = validate_plugin(relocated)
            self.assertNotEqual(
                reloc_res.returncode,
                0,
                "Validator must reject hooks.json relocated to hooks/hooks.json",
            )
            self.assertIn("hooks", (reloc_res.stdout + "\n" + reloc_res.stderr).lower())

            corrupt = copy_plugin_to_temp(td_path / "corrupt", PLUGIN_DIR)
            (corrupt / "hooks.json").write_text("{invalid json: [1, 2", encoding="utf-8")
            corrupt_res = validate_plugin(corrupt)
            self.assertNotEqual(
                corrupt_res.returncode,
                0,
                "Validator must reject malformed JSON in hooks.json",
            )
            corrupt_msg = (corrupt_res.stdout + "\n" + corrupt_res.stderr).lower()
            self.assertTrue("hooks" in corrupt_msg or "json" in corrupt_msg)

    @e2e_case(
        case_id="T2-F28-03",
        tier=2,
        features=("F-28",),
        channel="plugin",
        title="Plugin validator rejects oversized rules/AGENTS.md exceeding 24,000 bytes",
    )
    def test_plugin_validator_rejects_oversized_agents_md(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas_plugin_size_") as td:
            plugin_copy = copy_plugin_to_temp(Path(td), PLUGIN_DIR)
            rules_file = plugin_copy / "rules" / "AGENTS.md"
            oversized = "# Atlas Team Rules\n\n" + ("Keep every output concise and English-only.\n" * 620)
            self.assertGreater(len(oversized.encode("utf-8")), 24000)
            rules_file.write_text(oversized, encoding="utf-8")

            res = validate_plugin(plugin_copy)
            self.assertNotEqual(
                res.returncode,
                0,
                "Validator must reject rules/AGENTS.md larger than 24,000 bytes",
            )
            msg = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                any(kw in msg for kw in ("agents.md", "24", "size", "byte", "large", "limit")),
                f"Expected size-limit diagnostic, got: {msg[:300]!r}",
            )

    @e2e_case(
        case_id="T2-F28-04",
        tier=2,
        features=("F-28",),
        channel="mcp",
        title="MCP unknown method and unknown tool return JSON-RPC errors without crashing",
    )
    def test_mcp_unknown_method_and_tool_return_errors(self) -> None:
        with TempWorkspace() as ws, MCPStdioClient(ws.workspace, ws.data_dir) as mcp:
            self.assertIsNone(mcp.initialize().error)

            bad_method = mcp.send_request("atlas/unknown_method_xyz")
            self.assertIsNotNone(bad_method.payload)
            assert bad_method.payload is not None
            self.assertEqual(bad_method.payload.get("jsonrpc"), "2.0")
            self.assertIsInstance(bad_method.error, dict)
            self.assertIsInstance(bad_method.error.get("code"), int)
            self.assertLess(bad_method.error["code"], 0)
            self.assertTrue(str(bad_method.error.get("message", "")).strip())
            self.assertIsNone(bad_method.result)

            bad_tool = mcp.call_tool("nonexistent_tool_abc", {"input": "noop"})
            self.assertIsNotNone(bad_tool.payload)
            assert bad_tool.payload is not None
            self.assertEqual(bad_tool.payload.get("jsonrpc"), "2.0")
            self.assertIsInstance(bad_tool.error, dict)
            self.assertIsInstance(bad_tool.error.get("code"), int)
            self.assertLess(bad_tool.error["code"], 0)
            self.assertTrue(str(bad_tool.error.get("message", "")).strip())

            alive = mcp.ping()
            self.assertIsNone(alive.error, f"MCP server failed ping after errors: {alive.error}")
            self.assertEqual(mcp.non_json_stdout_lines, [])

    @e2e_case(
        case_id="T2-F28-05",
        tier=2,
        features=("F-28",),
        channel="mcp",
        title="MCP malformed non-JSON line returns -32700 parse error and process survives",
    )
    def test_mcp_malformed_stdin_returns_parse_error_and_survives(self) -> None:
        with TempWorkspace() as ws:
            env = scrubbed_env(
                {
                    "AGENT_TEAM_WORKSPACE": str(ws.workspace),
                    "AGENT_TEAM_DATA_DIR": str(ws.data_dir),
                }
            )
            cmd = [
                sys.executable,
                "-m",
                "agent_team.mcp_server",
                "--workspace",
                str(ws.workspace),
                "--data-dir",
                str(ws.data_dir),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(ws.workspace),
                env=env,
                shell=False,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            out_q: queue.Queue[str | None] = queue.Queue()
            stderr_lines: list[str] = []

            def _drain_stdout() -> None:
                assert proc.stdout is not None
                for line in iter(proc.stdout.readline, ""):
                    out_q.put(line)
                out_q.put(None)

            def _drain_stderr() -> None:
                assert proc.stderr is not None
                for line in iter(proc.stderr.readline, ""):
                    stderr_lines.append(line)

            t_out = threading.Thread(target=_drain_stdout, daemon=True)
            t_err = threading.Thread(target=_drain_stderr, daemon=True)
            t_out.start()
            t_err.start()

            def _recv_json(timeout: float = 8.0) -> dict[str, object]:
                raw = out_q.get(timeout=timeout)
                if raw is None:
                    err = "".join(stderr_lines)
                    raise AssertionError(f"MCP closed stdout unexpectedly; stderr={err[:300]!r}")
                parsed = json.loads(raw)
                self.assertIsInstance(parsed, dict, f"Non-object JSON line on stdout: {raw!r}")
                return parsed

            try:
                assert proc.stdin is not None
                init_msg = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "atlas-e2e-t2", "version": "1.0.0"},
                    },
                }
                proc.stdin.write(json.dumps(init_msg) + "\n")
                proc.stdin.flush()
                init_reply = _recv_json()
                self.assertEqual(init_reply.get("jsonrpc"), "2.0")
                self.assertEqual(init_reply.get("id"), 1)
                self.assertIsNone(init_reply.get("error"))

                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
                proc.stdin.write("{not valid json!!!\n")
                proc.stdin.flush()

                parse_err = _recv_json()
                self.assertEqual(parse_err.get("jsonrpc"), "2.0")
                self.assertIsNone(parse_err.get("id"))
                err_obj = parse_err.get("error")
                self.assertIsInstance(err_obj, dict)
                assert isinstance(err_obj, dict)
                self.assertEqual(err_obj.get("code"), -32700)
                self.assertTrue(str(err_obj.get("message", "")).strip())

                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}) + "\n")
                proc.stdin.flush()
                ping_reply = _recv_json()
                self.assertEqual(ping_reply.get("jsonrpc"), "2.0")
                self.assertEqual(ping_reply.get("id"), 99)
                self.assertIsNone(ping_reply.get("error"))
                self.assertIsInstance(ping_reply.get("result"), dict)
            finally:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=4.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
                t_out.join(timeout=1.0)
                t_err.join(timeout=1.0)
