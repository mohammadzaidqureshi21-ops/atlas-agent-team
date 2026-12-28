"""Genuine self-tests for all E2E harness utilities plus suite-wide AST integrity checks."""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from tests.e2e_suite.harness.api_client import APIClient, parse_sse_stream
from tests.e2e_suite.harness.assertions import (
    assert_english_only,
    assert_execution_envelope,
    assert_no_secrets_leaked,
    assert_no_xss_sinks,
    assert_valid_mermaid,
    assert_valid_svg,
    count_unquoted_devanagari,
    extract_envelope,
    find_keys_recursive,
    verify_sqlite_audit_chain,
)
from tests.e2e_suite.harness.cli_client import CLIClient, CLIResult, require_json
from tests.e2e_suite.harness.mcp_client import MCPStdioClient
from tests.e2e_suite.harness.mock_llm import MockOpenAICompatServer
from tests.e2e_suite.harness.plugin_client import (
    copy_plugin_to_temp,
    parse_frontmatter,
    read_plugin_manifest,
)
from tests.e2e_suite.harness.workspace import (
    SCRUBBED_ENV_KEYS,
    SRC_DIR,
    TempWorkspace,
    pick_free_port,
    scrubbed_env,
)
from tests.e2e_suite.registry import SUITE_ROOT, discover_suite, e2e_case


def _sample_envelope(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "execution_engine": "local-deterministic",
        "provider": "none",
        "model": "deterministic-v1",
        "is_simulated": False,
        "fallback_used": False,
        "fallback_reason": None,
        "input_language": "en",
        "output_language": "en",
        "translation_mode": "none",
        "tool_executions": [],
        "citations": [],
        "limitations": [],
    }
    base.update(overrides)
    return base


class TestWorkspaceAndEnv(unittest.TestCase):
    """Tests for scrubbed environments, port allocation, and TempWorkspace helpers."""

    def test_scrubbed_env_strips_secrets_and_sets_paths(self) -> None:
        injected = {k: f"secret-{i}" for i, k in enumerate(SCRUBBED_ENV_KEYS)}
        with patch.dict(os.environ, injected, clear=False):
            cleaned = scrubbed_env({"CUSTOM_E2E_FLAG": "yes"})
        for key in SCRUBBED_ENV_KEYS:
            self.assertNotIn(key, cleaned)
        self.assertEqual(cleaned["PYTHONPATH"], str(SRC_DIR))
        self.assertEqual(cleaned["PYTHONUNBUFFERED"], "1")
        self.assertEqual(cleaned["PLAYWRIGHT_BROWSERS_PATH"], "/opt/ms-playwright")
        self.assertEqual(cleaned["CUSTOM_E2E_FLAG"], "yes")

    def test_pick_free_port_returns_bindable_ephemeral_port(self) -> None:
        port = pick_free_port("127.0.0.1")
        self.assertIsInstance(port, int)
        self.assertGreater(port, 0)
        self.assertLessEqual(port, 65535)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))

    def test_temp_workspace_file_helpers_and_symlink_escape_snapshot(self) -> None:
        with TempWorkspace() as ws:
            txt = ws.write_text("docs/note.txt", "hello world\n")
            raw = ws.write_bytes("bin/data.bin", b"\x00\x01\x02")
            js = ws.write_json("cfg/settings.json", {"alpha": 1, "beta": [2, 3]})
            csv_p = ws.write_csv("tbl/items.csv", ["name", "val"], [["a", 1], ["b", 2]])
            db_p = ws.write_sqlite(
                "db/sample.db",
                "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT); INSERT INTO t VALUES (1, 'ok');",
            )
            secret_p = ws.write_external_secret("outside.txt", "top-secret-outside")
            link_p = ws.create_symlink("escape_link.txt", secret_p)

            self.assertTrue(txt.is_file())
            self.assertEqual(raw.read_bytes(), b"\x00\x01\x02")
            self.assertEqual(json.loads(js.read_text(encoding="utf-8"))["alpha"], 1)
            self.assertIn("name,val", csv_p.read_text(encoding="utf-8"))
            self.assertTrue(link_p.is_symlink())

            conn = sqlite3.connect(str(db_p))
            try:
                count = conn.execute("SELECT COUNT(*) FROM t").fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(count, 1)

            with self.assertRaises(ValueError):
                ws.write_text("../escape.txt", "blocked")

            snap = ws.snapshot_tree()
            self.assertIn("docs/note.txt", snap)
            self.assertEqual(snap["escape_link.txt"], f"symlink->{secret_p}")
            self.assertNotIn("outside.txt", snap)

            root_dir = ws.root
        self.assertFalse(root_dir.exists())

    def test_temp_workspace_git_init_and_snapshot_diff(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.init_git_repo()
            self.assertTrue((ws.workspace / ".git").is_dir())
            before = ws.snapshot_tree()
            self.assertFalse(any(k.startswith(".git") for k in before))
            ws.write_text("README.md", "modified content\n")
            after = ws.snapshot_tree()
            self.assertNotEqual(before["README.md"], after["README.md"])

    def test_temp_workspace_seed_fixtures_are_genuine_and_nonempty(self) -> None:
        with TempWorkspace() as ws:
            docs = ws.seed_sample_docs()
            py_proj = ws.seed_sample_python_project()
            data = ws.seed_sample_dataset()
            self.assertEqual(set(docs.keys()), {"readme", "architecture", "api_spec", "changelog"})
            for path in (*docs.values(), *py_proj.values(), *data.values()):
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)
            # Risky fixture must still be valid Python AST without being executed.
            ast.parse(py_proj["risky_service"].read_text(encoding="utf-8"))
            ast.parse(py_proj["math_utils"].read_text(encoding="utf-8"))
            csv_text = data["csv"].read_text(encoding="utf-8")
            self.assertIn(",,", csv_text)
            lines = data["jsonl"].read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 6)
            for line in lines:
                self.assertIn("event_id", json.loads(line))


class TestCLIClient(unittest.TestCase):
    """Tests for CLIClient error handling, timeout enforcement, and JSON parsing."""

    def test_cli_client_handles_missing_module_cleanly(self) -> None:
        with TempWorkspace() as ws:
            empty_py = ws.external / "empty_py"
            empty_py.mkdir()
            client = CLIClient(
                workspace=ws.workspace,
                data_dir=ws.data_dir,
                env_extra={"PYTHONPATH": str(empty_py)},
            )
            res = client.run("agent", "list", timeout=10.0)
            self.assertNotEqual(res.returncode, 0)
            self.assertIsNone(res.json_data)
            self.assertIn("No module named", res.stderr)

    def test_cli_client_require_json_raises_on_non_json(self) -> None:
        bad = CLIResult(
            args=["python3", "-m", "agent_team"],
            returncode=0,
            stdout="not json output",
            stderr="warn",
            duration_s=0.1,
            json_data=None,
        )
        with self.assertRaises(AssertionError) as ctx:
            require_json(bad)
        self.assertIn("not json output", str(ctx.exception))

    def test_cli_client_timeout_and_json_via_temp_stub_module(self) -> None:
        pkg_name = "agent_team"
        with TempWorkspace() as ws:
            stub_root = ws.external / "stub_py"
            pkg_dir = stub_root / pkg_name
            pkg_dir.mkdir(parents=True)
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "__main__.py").write_text(
                "import json, sys, time\n"
                "args = sys.argv[1:]\n"
                "if 'sleep' in args:\n"
                "    time.sleep(5)\n"
                "else:\n"
                "    print(json.dumps({'argv': args, 'stdin': sys.stdin.read()}))\n",
                encoding="utf-8",
            )
            client = CLIClient(
                workspace=ws.workspace,
                data_dir=ws.data_dir,
                env_extra={"PYTHONPATH": str(stub_root)},
            )
            ok = client.run("echo", "hi", stdin_text="payload", flags_before_subcommand=True)
            self.assertEqual(ok.returncode, 0)
            data = client.require_json(ok)
            self.assertEqual(data["stdin"], "payload")
            self.assertLess(data["argv"].index("--json"), data["argv"].index("echo"))

            timed = client.run("sleep", timeout=0.4)
            self.assertEqual(timed.returncode, 124)
            self.assertIn("timeout", timed.stderr.lower())


class TestSSEAndAPIClient(unittest.TestCase):
    """Tests for W3C SSE parsing, HTTP status handling, and keep-alive SSE reads."""

    def test_parse_sse_stream_multiline_comments_crlf_and_json(self) -> None:
        raw = (
            ": keep-alive comment\r\n"
            "\r\n"
            "id: 10\r\n"
            "event: step_started\r\n"
            'data: {"step": 1,\r\n'
            'data:  "name": "plan"}\r\n'
            "\r\n"
            "data: plain line 1\n"
            "data:plain line 2\n"
            "\n"
            "event: heartbeat\n"
            ": no data line so ignore\n"
            "\n"
        )
        events = parse_sse_stream(raw)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].id, "10")
        self.assertEqual(events[0].event, "step_started")
        self.assertEqual(events[0].json_data, {"step": 1, "name": "plan"})
        self.assertEqual(events[1].event, "message")
        self.assertIsNone(events[1].id)
        self.assertEqual(events[1].data, "plain line 1\nplain line 2")
        self.assertIsNone(events[1].json_data)

    def test_api_client_status_codes_headers_and_incremental_sse(self) -> None:
        release_sse = threading.Event()
        seen_headers: dict[str, str] = {}
        seen_sse_info: dict[str, str] = {}

        class _TestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: dict[str, object]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/sse"):
                    seen_sse_info["path"] = self.path
                    seen_sse_info["last_event_id"] = self.headers.get("Last-Event-ID", "")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        for idx in (1, 2):
                            chunk = (
                                f"id: {idx}\nevent: update\n"
                                f'data: {{"seq": {idx}}}\n\n'
                            ).encode("utf-8")
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        # Keep stream open until test releases it.
                        release_sse.wait(timeout=5.0)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return
                if self.path == "/unauth":
                    self._send_json(401, {"error": "unauthorized"})
                    return
                if self.path == "/boom":
                    self._send_json(500, {"error": "server_error"})
                    return
                self._send_json(200, {"ok": True, "auth": self.headers.get("Authorization")})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                seen_headers.clear()
                for k, v in self.headers.items():
                    seen_headers[k.lower()] = v
                self._send_json(201, {"echo": json.loads(raw.decode("utf-8"))})

        class _Server(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        srv = _Server(("127.0.0.1", 0), _TestHandler)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            client = APIClient(f"http://127.0.0.1:{port}", bearer_token="tok-123")
            r200 = client.get("/ok")
            self.assertEqual(r200.status, 200)
            self.assertEqual(r200.json_data["auth"], "Bearer tok-123")

            r401 = client.get("/unauth")
            self.assertEqual(r401.status, 401)
            self.assertEqual(r401.json_data["error"], "unauthorized")

            r500 = client.get("/boom")
            self.assertEqual(r500.status, 500)

            r201 = client.post(
                "/submit",
                json_body={"hello": "world"},
                headers={"Origin": "https://evil.example"},
            )
            self.assertEqual(r201.status, 201)
            self.assertEqual(r201.json_data["echo"], {"hello": "world"})
            self.assertEqual(seen_headers["origin"], "https://evil.example")
            self.assertEqual(seen_headers["authorization"], "Bearer tok-123")

            t0 = time.monotonic()
            evs = client.read_sse(
                "/sse", last_event_id="99", after_seq=5, max_events=2, timeout=3.0
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(len(evs), 2)
            self.assertLess(elapsed, 2.0)
            self.assertEqual(evs[0].json_data, {"seq": 1})
            self.assertEqual(evs[1].id, "2")
            self.assertEqual(seen_sse_info["last_event_id"], "99")
            self.assertIn("after_seq=5", seen_sse_info["path"])

            t1 = time.monotonic()
            evs_timeout = client.read_sse("/sse", max_events=10, timeout=0.5)
            elapsed_timeout = time.monotonic() - t1
            self.assertEqual(len(evs_timeout), 2)
            self.assertLess(elapsed_timeout, 2.0)
        finally:
            release_sse.set()
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)


class TestMockOpenAICompatServer(unittest.TestCase):
    """Tests for MockOpenAICompatServer queues, errors, delays, and thread safety."""

    def test_mock_llm_models_text_tool_calls_errors_and_delay(self) -> None:
        with MockOpenAICompatServer() as mock:
            client = APIClient(mock.root_url)
            env_vars = mock.env_vars("k-test-12345")
            self.assertEqual(env_vars["OPENAI_COMPAT_BASE_URL"], mock.base_url)
            self.assertEqual(env_vars["OPENAI_COMPAT_API_KEY"], "k-test-12345")

            models = client.get("/v1/models")
            self.assertEqual(models.status, 200)
            self.assertEqual(models.json_data["data"][0]["id"], "mock-model-1")

            mock.enqueue_text("First answer", model="gpt-mock")
            mock.enqueue_tool_call("fs.list", {"path": "."}, call_id="call_42")
            mock.enqueue_status(429, {"error": {"message": "rate limited"}})
            mock.enqueue_text("Recovered after 429")
            mock.enqueue_status(401)
            mock.enqueue_status(500)
            mock.enqueue_raw(200, "not-json-body", content_type="text/plain")
            mock.enqueue_delay(0.15, status=200)

            r_txt = client.post("/v1/chat/completions", json_body={"messages": []})
            self.assertEqual(r_txt.status, 200)
            self.assertEqual(r_txt.json_data["choices"][0]["message"]["content"], "First answer")

            r_tc = client.post("/v1/chat/completions", json_body={"messages": []})
            tc = r_tc.json_data["choices"][0]["message"]["tool_calls"][0]
            self.assertEqual(tc["id"], "call_42")
            self.assertEqual(tc["function"]["name"], "fs.list")
            self.assertEqual(json.loads(tc["function"]["arguments"]), {"path": "."})

            self.assertEqual(client.post("/v1/chat/completions", json_body={}).status, 429)
            r_rec = client.post("/v1/chat/completions", json_body={})
            self.assertEqual(
                r_rec.json_data["choices"][0]["message"]["content"], "Recovered after 429"
            )
            self.assertEqual(client.post("/v1/chat/completions", json_body={}).status, 401)
            self.assertEqual(client.post("/v1/chat/completions", json_body={}).status, 500)
            r_raw = client.post("/v1/chat/completions", json_body={})
            self.assertEqual(r_raw.text, "not-json-body")
            t0 = time.monotonic()
            r_del = client.post("/v1/chat/completions", json_body={})
            self.assertEqual(r_del.status, 200)
            self.assertGreaterEqual(time.monotonic() - t0, 0.12)

            mock.set_default_handler(
                lambda req: {"choices": [{"message": {"content": req["path"]}}]}
            )
            r_def = client.post("/chat/completions", json_body={})
            self.assertEqual(r_def.json_data["choices"][0]["message"]["content"], "/chat/completions")

            self.assertGreaterEqual(mock.request_count(), 10)
            mock.clear_requests()
            self.assertEqual(mock.request_count(), 0)

    def test_mock_llm_thread_safe_request_capture(self) -> None:
        with MockOpenAICompatServer() as mock:
            def _worker(idx: int) -> int:
                c = APIClient(mock.root_url)
                resp = c.post("/v1/chat/completions", json_body={"idx": idx})
                return resp.status

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                statuses = list(pool.map(_worker, range(12)))
            self.assertEqual(statuses, [200] * 12)
            self.assertEqual(mock.request_count(), 12)
            indices = {r["json"]["idx"] for r in mock.requests}
            self.assertEqual(indices, set(range(12)))


class TestMCPStdioClient(unittest.TestCase):
    """Tests for MCPStdioClient JSON-RPC framing, stdout purity, stderr, and timeouts."""

    def test_mcp_stdio_client_protocol_purity_and_timeout(self) -> None:
        server_script = (
            "import json, sys, time\n"
            "sys.stderr.write('mcp-server-boot\\n')\n"
            "sys.stderr.flush()\n"
            "for line in sys.stdin:\n"
            "    msg = json.loads(line)\n"
            "    method = msg.get('method')\n"
            "    req_id = msg.get('id')\n"
            "    if req_id is None:\n"
            "        continue\n"
            "    if method == 'initialize':\n"
            "        res = {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'echo'}}\n"
            "    elif method == 'ping':\n"
            "        res = {}\n"
            "    elif method == 'tools/list':\n"
            "        res = {'tools': [{'name': 'route_request'}]}\n"
            "    elif method == 'tools/call':\n"
            "        name = msg['params']['name']\n"
            "        if name == 'hang':\n"
            "            time.sleep(5)\n"
            "            continue\n"
            "        if name == 'dirty':\n"
            "            sys.stdout.write('NOT-JSON-NOISE\\n')\n"
            "            sys.stdout.flush()\n"
            "        res = {'content': [{'type': 'text', 'text': name}]}\n"
            "    else:\n"
            "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32601, 'message': 'nf'}}) + '\\n')\n"
            "        sys.stdout.flush()\n"
            "        continue\n"
            "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req_id, 'result': res}) + '\\n')\n"
            "    sys.stdout.flush()\n"
        )
        with MCPStdioClient(command_override=[sys.executable, "-u", "-c", server_script]) as mcp:
            init_resp = mcp.initialize()
            self.assertIsNone(init_resp.error)
            self.assertEqual(init_resp.result["serverInfo"]["name"], "echo")

            ping_resp = mcp.ping()
            self.assertEqual(ping_resp.result, {})

            list_resp = mcp.list_tools()
            self.assertEqual(list_resp.result["tools"][0]["name"], "route_request")

            call_resp = mcp.call_tool("route_request", {"text": "hello"})
            self.assertEqual(call_resp.result["content"][0]["text"], "route_request")
            self.assertEqual(mcp.non_json_stdout_lines, [])

            dirty_resp = mcp.call_tool("dirty")
            self.assertEqual(dirty_resp.result["content"][0]["text"], "dirty")
            self.assertEqual(mcp.non_json_stdout_lines, ["NOT-JSON-NOISE"])

            self.assertIn("mcp-server-boot", mcp.stderr_text())

            with self.assertRaises(TimeoutError):
                mcp.call_tool("hang", timeout=0.35)


class TestPluginClient(unittest.TestCase):
    """Tests for frontmatter parsing and isolated plugin copying."""

    def test_parse_frontmatter_scalars_quotes_bools_inline_and_block_lists(self) -> None:
        md = (
            "---\n"
            "# Sample metadata\n"
            "name: atlas-specialist\n"
            'description: "Handles tasks: plans, reviews #1"\n'
            "enabled: true\n"
            "disabled: FALSE\n"
            "retries: 3\n"
            "tags: [alpha, \"beta, gamma\", 'delta']\n"
            "tools:\n"
            "  - fs.read\n"
            "  - fs.search # comment\n"
            "---\n"
            "# Body Heading\n"
        )
        parsed = parse_frontmatter(md)
        self.assertEqual(parsed["name"], "atlas-specialist")
        self.assertEqual(parsed["description"], "Handles tasks: plans, reviews #1")
        self.assertIs(parsed["enabled"], True)
        self.assertIs(parsed["disabled"], False)
        self.assertEqual(parsed["retries"], 3)
        self.assertEqual(parsed["tags"], ["alpha", "beta, gamma", "delta"])
        self.assertEqual(parsed["tools"], ["fs.read", "fs.search"])
        self.assertEqual(parse_frontmatter("# Plain markdown without frontmatter\n"), {})

    def test_parse_frontmatter_unclosed_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_frontmatter("---\nname: broken\n")

    def test_copy_plugin_to_temp_isolates_mutations_and_reads_manifest(self) -> None:
        with TempWorkspace() as ws:
            src_plugin = ws.external / "sample-plugin"
            src_plugin.mkdir()
            (src_plugin / "plugin.json").write_text(
                json.dumps({"name": "sample-plugin", "version": "1.0.0"}),
                encoding="utf-8",
            )
            copied = copy_plugin_to_temp(ws.workspace / "clones", src_dir=src_plugin)
            manifest = read_plugin_manifest(copied)
            self.assertEqual(manifest["name"], "sample-plugin")
            (copied / "plugin.json").write_text('{"name": "mutated"}', encoding="utf-8")
            self.assertEqual(read_plugin_manifest(src_plugin)["name"], "sample-plugin")


class TestAssertions(unittest.TestCase):
    """Positive and negative tests for every opaque-box assertion helper."""

    def test_execution_envelope_valid_and_invalid(self) -> None:
        top = _sample_envelope()
        self.assertEqual(extract_envelope(top)["provider"], "none")
        assert_execution_envelope(
            top,
            expected_engine="local-deterministic",
            expected_provider="none",
            expected_input_lang="en",
            expected_fallback_used=False,
            expected_translation_mode="none",
        )
        nested = {"result": "ok", "envelope": _sample_envelope(fallback_used=True, fallback_reason="429")}
        assert_execution_envelope(nested, expected_fallback_used=True)

        with self.assertRaises(AssertionError):
            assert_execution_envelope({"result": "no-envelope"})
        with self.assertRaises(AssertionError):
            assert_execution_envelope(_sample_envelope(is_simulated=True))
        with self.assertRaises(AssertionError):
            assert_execution_envelope(_sample_envelope(is_simulated=0))
        with self.assertRaises(AssertionError):
            assert_execution_envelope(_sample_envelope(output_language="hi"))
        with self.assertRaises(AssertionError):
            assert_execution_envelope(_sample_envelope(fallback_used=True, fallback_reason=None))
        missing = _sample_envelope()
        del missing["citations"]
        with self.assertRaises(AssertionError):
            assert_execution_envelope(missing)

    def test_english_only_and_devanagari_quoting_rules(self) -> None:
        quoted = (
            'The user asked: "मेरा काम करो".\n'
            "> हिंदी उद्धरण\n"
            "Inline `नमस्ते` and fenced:\n"
            "```text\nपरीक्षण\n```\n"
            "Final answer is strictly in English.\n"
        )
        self.assertEqual(count_unquoted_devanagari(quoted, allow_quoted=True), [])
        assert_english_only(quoted, allow_quoted=True)
        self.assertGreater(len(count_unquoted_devanagari(quoted, allow_quoted=False)), 0)
        with self.assertRaises(AssertionError):
            assert_english_only("Here is leaked Hindi: नमस्ते", allow_quoted=True)

    def test_no_secrets_leaked_redacts_error_output(self) -> None:
        secret = "sk-live-SUPERSECRETVALUE123456"
        assert_no_secrets_leaked("Output contains [REDACTED]", [secret])
        with self.assertRaises(AssertionError) as ctx:
            assert_no_secrets_leaked(f"leaked {secret} here", [secret])
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIn("sk-l...", str(ctx.exception))

    def test_valid_svg_positive_and_xss_rejections(self) -> None:
        good = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50"><rect width="40" height="20"/></svg>'
        assert_valid_svg(good)
        for bad in (
            "<svg></svg>",
            "<svg><script>alert(1)</script><rect width='1' height='1'/></svg>",
            "<svg><foreignObject><div/></foreignObject><rect width='1' height='1'/></svg>",
            "<svg><rect width='1' height='1' onclick='evil()'/></svg>",
            "<svg><a href='java&#10;script:alert(1)'><rect width='1' height='1'/></a></svg>",
            "<html><rect/></html>",
        ):
            with self.assertRaises(AssertionError, msg=bad):
                assert_valid_svg(bad)

    def test_valid_mermaid_positive_and_negative(self) -> None:
        assert_valid_mermaid("```mermaid\nflowchart LR\n  A --> B\n```")
        assert_valid_mermaid("%% comment\nsequenceDiagram\n  Alice->>Bob: Hello\n")
        for bad in ("", "flowchart LR\n", "notADiagram\n  A --> B\n"):
            with self.assertRaises(AssertionError, msg=bad):
                assert_valid_mermaid(bad)

    def test_verify_sqlite_audit_chain_intact_and_tampered(self) -> None:
        with TempWorkspace() as ws:
            h1 = hashlib.sha256(b"row1").hexdigest()
            h2 = hashlib.sha256((h1 + "row2").encode()).hexdigest()
            h3 = hashlib.sha256((h2 + "row3").encode()).hexdigest()
            db_ok = ws.write_sqlite(
                "audit_ok.db",
                f"""
                CREATE TABLE audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prev_hash TEXT NOT NULL,
                    row_hash TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                INSERT INTO audit_logs (prev_hash, row_hash, payload) VALUES
                    ('{"0" * 64}', '{h1}', 'a'),
                    ('{h1}', '{h2}', 'b'),
                    ('{h2}', '{h3}', 'c');
                """,
            )
            ok, count, msg = verify_sqlite_audit_chain(db_ok)
            self.assertTrue(ok, msg)
            self.assertEqual(count, 3)

            db_bad_link = ws.write_sqlite(
                "audit_bad_link.db",
                f"""
                CREATE TABLE audit_logs (id INTEGER PRIMARY KEY, prev_hash TEXT, row_hash TEXT);
                INSERT INTO audit_logs (id, prev_hash, row_hash) VALUES
                    (1, '', '{h1}'),
                    (2, '{'f' * 64}', '{h2}');
                """,
            )
            ok_bad, count_bad, msg_bad = verify_sqlite_audit_chain(db_bad_link)
            self.assertFalse(ok_bad)
            self.assertEqual(count_bad, 2)
            self.assertIn("Broken hash chain", msg_bad)

            db_bad_hex = ws.write_sqlite(
                "audit_bad_hex.db",
                """
                CREATE TABLE audit_logs (id INTEGER PRIMARY KEY, prev_hash TEXT, row_hash TEXT);
                INSERT INTO audit_logs (id, prev_hash, row_hash) VALUES (1, '', 'not-a-sha256');
                """,
            )
            ok_hex, _, _ = verify_sqlite_audit_chain(db_bad_hex)
            self.assertFalse(ok_hex)

            ok_missing, _, _ = verify_sqlite_audit_chain(ws.workspace / "missing.db")
            self.assertFalse(ok_missing)

    def test_no_xss_sinks_and_find_keys_recursive(self) -> None:
        assert_no_xss_sinks("el.textContent = userInput; const ok = true;")
        for bad in (
            "el.innerHTML = x;",
            "el.outerHTML = x;",
            "document.write(x);",
            "el.insertAdjacentHTML('beforeend', x);",
            "eval(code);",
            "new Function('a', 'return a');",
            '<button onclick="run()">Go</button>',
            '<a href="javascript:alert(1)">x</a>',
        ):
            with self.assertRaises(AssertionError, msg=bad):
                assert_no_xss_sinks(bad)

        nested: dict[str, object] = {"a": [{"token": "t1"}, {"sub": {"token": "t2", "k": 5}}]}
        nested["self"] = nested
        found = find_keys_recursive(nested, ("token", "k"))
        self.assertEqual(found, [("token", "t1"), ("token", "t2"), ("k", 5)])


class TestRegistry(unittest.TestCase):
    """Tests for @e2e_case validation and discover_suite uniqueness/filtering."""

    def test_e2e_case_validation_rejects_bad_args(self) -> None:
        def _fn() -> None:
            return None

        with self.assertRaises(ValueError):
            e2e_case("T1-BAD", 5, ("F-01",), "cli", "Bad tier")(_fn)
        with self.assertRaises(ValueError):
            e2e_case("T1-BAD", 1, ("F-99",), "cli", "Bad feature")(_fn)
        with self.assertRaises(ValueError):
            e2e_case("T1-BAD", 1, "F-01", "cli", "String not tuple")(_fn)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            e2e_case("T1-BAD", 1, (), "cli", "Empty features")(_fn)
        with self.assertRaises(ValueError):
            e2e_case("T1-BAD", 1, ("F-01",), "ftp", "Bad channel")(_fn)
        with self.assertRaises(ValueError):
            e2e_case("T1-BAD", 1, ("F-01",), "cli", "   ")(_fn)

        decorated = e2e_case("T1-OK-01", 1, ["F-01", "F-02"], "cli", "Valid case")(_fn)
        self.assertEqual(getattr(decorated, "__e2e_meta__")["features"], ("F-01", "F-02"))
        with self.assertRaises(ValueError):
            e2e_case("T1-OK-02", 1, ("F-03",), "cli", "Double decorate")(decorated)

    def test_discover_suite_filters_and_rejects_invalid_suites(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas_reg_") as td:
            root = Path(td)
            t1 = root / "tier1_features"
            t2 = root / "tier2_boundaries"
            t1.mkdir()
            t2.mkdir()
            (t1 / "test_a.py").write_text(
                "import unittest\n"
                "from tests.e2e_suite.registry import e2e_case\n"
                "class SampleT1(unittest.TestCase):\n"
                "    @e2e_case('T1-F01-01', 1, ('F-01',), 'cli', 'One')\n"
                "    def test_one(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            (t2 / "test_b.py").write_text(
                "import unittest\n"
                "from tests.e2e_suite.registry import e2e_case\n"
                "class SampleT2(unittest.TestCase):\n"
                "    @e2e_case('T2-F02-01', 2, ('F-02',), 'api', 'Two')\n"
                "    def test_two(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            suite_all, metas_all = discover_suite(root=root)
            self.assertEqual(suite_all.countTestCases(), 2)
            self.assertEqual([m.case_id for m in metas_all], ["T1-F01-01", "T2-F02-01"])

            suite_f2, metas_f2 = discover_suite(root=root, feature="F-02")
            self.assertEqual(suite_f2.countTestCases(), 1)
            self.assertEqual(metas_f2[0].case_id, "T2-F02-01")

            # Duplicate ID across tiers must fail even when filtering to tier 1.
            (t2 / "test_dup.py").write_text(
                "import unittest\n"
                "from tests.e2e_suite.registry import e2e_case\n"
                "class DupT2(unittest.TestCase):\n"
                "    @e2e_case('T1-F01-01', 2, ('F-03',), 'cli', 'Dup')\n"
                "    def test_dup(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                discover_suite(root=root, tier=1)
            self.assertIn("Duplicate E2E case_id", str(ctx.exception))
            (t2 / "test_dup.py").unlink()

            # Undecorated test method must fail validation.
            (t1 / "test_undec.py").write_text(
                "import unittest\n"
                "class Undec(unittest.TestCase):\n"
                "    def test_missing(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                discover_suite(root=root)
            (t1 / "test_undec.py").unlink()

            # Directory/decorator tier mismatch must fail validation.
            (t1 / "test_mismatch.py").write_text(
                "import unittest\n"
                "from tests.e2e_suite.registry import e2e_case\n"
                "class Mis(unittest.TestCase):\n"
                "    @e2e_case('T2-MIS-01', 2, ('F-01',), 'cli', 'Mismatch')\n"
                "    def test_mis(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                discover_suite(root=root)


class TestSuiteASTIntegrity(unittest.TestCase):
    """AST invariants across every Python file under tests/e2e_suite/."""

    def _iter_suite_py_files(self) -> list[tuple[Path, ast.Module]]:
        parsed: list[tuple[Path, ast.Module]] = []
        for path in sorted(SUITE_ROOT.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            parsed.append((path, tree))
        return parsed

    def test_zero_internal_imports_across_suite(self) -> None:
        forbidden = "agent" + "_team"
        offenders: list[str] = []
        for path, tree in self._iter_suite_py_files():
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == forbidden or alias.name.startswith(f"{forbidden}."):
                            offenders.append(f"{path}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == forbidden or mod.startswith(f"{forbidden}."):
                        offenders.append(f"{path}:{node.lineno} from {mod}")
                elif isinstance(node, ast.Call):
                    func = node.func
                    fname = func.id if isinstance(func, ast.Name) else (
                        func.attr if isinstance(func, ast.Attribute) else ""
                    )
                    if fname in ("__import__", "import_module") and node.args:
                        arg0 = node.args[0]
                        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                            if arg0.value == forbidden or arg0.value.startswith(f"{forbidden}."):
                                offenders.append(f"{path}:{node.lineno} dynamic import {arg0.value}")
        self.assertEqual(offenders, [], f"Forbidden internal imports found: {offenders}")

    def test_zero_skip_decorators_or_skip_calls_across_suite(self) -> None:
        skip_prefixes = ("skip", "skipIf", "skipUnless")
        offenders: list[str] = []
        for path, tree in self._iter_suite_py_files():
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    for dec in node.decorator_list:
                        target = dec.func if isinstance(dec, ast.Call) else dec
                        name = target.attr if isinstance(target, ast.Attribute) else (
                            target.id if isinstance(target, ast.Name) else ""
                        )
                        if name in skip_prefixes:
                            offenders.append(f"{path}:{node.lineno} decorator @{name}")
                if isinstance(node, ast.Call):
                    func = node.func
                    if isinstance(func, ast.Attribute) and func.attr == "skipTest":
                        offenders.append(f"{path}:{node.lineno} call .skipTest()")
        self.assertEqual(offenders, [], f"Forbidden skip constructs found: {offenders}")

    def test_zero_empty_or_pass_only_test_methods_across_suite(self) -> None:
        offenders: list[str] = []
        for path, tree in self._iter_suite_py_files():
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if not node.name.startswith("test_"):
                    continue
                body = list(node.body)
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    body = body[1:]
                if not body:
                    offenders.append(f"{path}:{node.lineno} {node.name} has empty body")
                    continue
                meaningful = False
                for stmt in body:
                    if isinstance(stmt, ast.Pass):
                        continue
                    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                        if stmt.value.value is Ellipsis:
                            continue
                    meaningful = True
                    break
                if not meaningful:
                    offenders.append(f"{path}:{node.lineno} {node.name} is pass/ellipsis only")
        self.assertEqual(offenders, [], f"Trivial/empty test methods found: {offenders}")
