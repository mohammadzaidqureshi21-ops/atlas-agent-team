"""Comprehensive unit & integration tests covering M2 through M6 of Atlas Agent Team."""

from __future__ import annotations

import json
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn

from agent_team.api.app import create_app
from agent_team.config import AppConfig
from agent_team.engine import BudgetExceededError, BudgetTracker, DAGCycleError, MissionDAG, Runner, TaskNode, compute_critical_path, toposort_batches
from agent_team.language import check_english_compliance, enforce_english_output, normalize_intake
from agent_team.providers import (
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
    ProviderNotConfiguredError,
    ProviderRegistry,
    ProviderRequest,
    repair_json,
)
from agent_team.tools import RunContext


class TestLanguageAndProviders(unittest.TestCase):
    def test_bilingual_intake_and_devanagari_digits(self) -> None:
        hi = normalize_intake("मुझे १२३ सुरक्षा ऑडिट और कोड समीक्षा करनी है।")
        self.assertEqual(hi.input_language, "hi-deva")
        self.assertEqual(hi.output_language, "en")
        self.assertEqual(hi.translation_mode, "lexical-intent-extraction")
        self.assertIn("123", hi.normalized_text)
        self.assertIn("qa_security", hi.detected_intents)

        hinglish = normalize_intake("mujhe ek python api bug fix karke do")
        self.assertIn(hinglish.input_language, {"hi-roman", "mixed"})
        self.assertIn("coding", hinglish.detected_intents)

        en = normalize_intake("Profile data.csv and generate a bar chart")
        self.assertEqual(en.input_language, "en")
        self.assertEqual(en.translation_mode, "none")
        self.assertIn("data", en.detected_intents)

    def test_english_compliance_and_enforcement(self) -> None:
        ok = check_english_compliance('All good. Original quote: "नमस्ते दुनिया"')
        self.assertTrue(ok.compliant)
        bad = check_english_compliance("Here is the answer: नमस्ते दुनिया")
        self.assertFalse(bad.compliant)
        self.assertGreater(bad.devanagari_chars, 0)
        fixed, after = enforce_english_output("Result: नमस्ते")
        self.assertTrue(after.compliant)
        self.assertNotIn("नमस्ते", fixed)

    def test_strict_fail_and_labeled_fallback(self) -> None:
        cfg = AppConfig.from_env(env={})
        reg = ProviderRegistry.from_config(cfg)
        with self.assertRaises(ProviderNotConfiguredError):
            reg.select(engine="live-llm", provider="gemini", strict_provider=True)
        fb = reg.select(engine="live-llm", provider="gemini", strict_provider=False)
        self.assertTrue(fb.fallback_used)
        self.assertEqual(fb.execution_engine, "local-deterministic")
        self.assertTrue(fb.fallback_reason)
        auto = reg.select(engine="auto", provider="auto", strict_provider=True)
        self.assertFalse(auto.fallback_used)
        self.assertEqual(auto.execution_engine, "local-deterministic")

    def test_mock_http_live_providers_and_retries(self) -> None:
        attempts = {"gemini": 0}

        def gem_transport(method, url, headers, body, timeout):  # type: ignore[no-untyped-def]
            attempts["gemini"] += 1
            if attempts["gemini"] == 1:
                return 429, {}, b'{"error":"rate limited"}'
            assert "x-goog-api-key" in headers
            payload = {
                "candidates": [{"content": {"parts": [{"text": '```json\n{"ok": true,}\n```'}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8},
            }
            return 200, {}, json.dumps(payload).encode("utf-8")

        gp = GeminiProvider("fake-key-1234567890", transport=gem_transport, max_retries=2)
        resp = gp.complete(ProviderRequest(user_prompt="hi", json_mode=True))
        self.assertEqual(attempts["gemini"], 2)
        self.assertEqual(resp.parsed_json, {"ok": True})
        self.assertEqual(resp.input_tokens, 12)

        def oai_transport(method, url, headers, body, timeout):  # type: ignore[no-untyped-def]
            return 200, {}, json.dumps({"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}).encode()

        op = OpenAICompatibleProvider(provider_name="openai", api_key="sk-fake", transport=oai_transport)
        self.assertEqual(op.complete(ProviderRequest(user_prompt="hi")).text, "hello")

        def ant_transport(method, url, headers, body, timeout):  # type: ignore[no-untyped-def]
            return 200, {}, json.dumps({"content": [{"type": "text", "text": "claude ok"}], "stop_reason": "end_turn", "usage": {"input_tokens": 4, "output_tokens": 2}}).encode()

        ap = AnthropicProvider("ant-fake", transport=ant_transport)
        self.assertEqual(ap.complete(ProviderRequest(user_prompt="hi")).text, "claude ok")
        self.assertEqual(repair_json("prefix [1, 2, ] suffix"), [1, 2])


class TestToolsEngineAndSurfaces(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name) / "ws"
        self.data = Path(self.tmp.name) / "data"
        self.ws.mkdir()
        self.data.mkdir()
        (self.ws / "notes.md").write_text("# Security Guide\nAlways validate inputs and redact secrets.\n", encoding="utf-8")
        (self.ws / "sample.py").write_text("import os\ndef run_cmd(x):\n    return eval(x)\n", encoding="utf-8")
        (self.ws / "metrics.csv").write_text("label,value\na,10\nb,20\nb,20\nc,30\n", encoding="utf-8")
        db_file = self.ws / "analytics.db"
        conn = sqlite3.connect(db_file)
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, score INTEGER)")
        conn.executemany("INSERT INTO items (name, score) VALUES (?, ?)", [("alpha", 10), ("beta", 25)])
        conn.commit()
        conn.close()

        self.cfg = AppConfig.from_env(workspace_dir=self.ws, data_dir=self.data, env={})
        self.runner = Runner(self.cfg)

    def tearDown(self) -> None:
        self.runner.db.close()
        self.tmp.cleanup()

    def _ctx(self, *, autonomy: str = "standard", approval_id: str | None = None) -> RunContext:
        return RunContext(
            config=self.cfg,
            db=self.runner.db,
            sandbox=self.runner.sandbox,
            approvals=self.runner.approvals,
            scanner=self.runner.scanner,
            autonomy=autonomy,  # type: ignore[arg-type]
            approval_id=approval_id,
        )

    def test_tools_security_and_approval_gate(self) -> None:
        # Least-privilege denial.
        denied = self.runner.tools.invoke("comms_writer", "code.apply_patch", {"path": "x.txt", "new_content": "hi"}, self._ctx())
        self.assertEqual(denied.status, "denied")

        # Approval gate for mutating write.
        gated = self.runner.tools.invoke("software_engineer", "code.apply_patch", {"path": "new.txt", "new_content": "hello"}, self._ctx())
        self.assertEqual(gated.status, "awaiting_approval")
        self.assertIsNotNone(gated.approval_id)
        self.assertFalse((self.ws / "new.txt").exists())

        # Tampered args fail closed.
        assert gated.approval_id is not None
        self.runner.approvals.decide(gated.approval_id, "approve", note="ok")
        mismatch = self.runner.tools.invoke(
            "software_engineer",
            "code.apply_patch",
            {"path": "new.txt", "new_content": "TAMPERED"},
            self._ctx(approval_id=gated.approval_id),
        )
        self.assertEqual(mismatch.status, "denied")

        # Exact args succeed.
        gated2 = self.runner.tools.invoke("software_engineer", "code.apply_patch", {"path": "ok.txt", "new_content": "verified"}, self._ctx())
        assert gated2.approval_id is not None
        self.runner.approvals.decide(gated2.approval_id, "approve")
        applied = self.runner.tools.invoke(
            "software_engineer",
            "code.apply_patch",
            {"path": "ok.txt", "new_content": "verified"},
            self._ctx(approval_id=gated2.approval_id),
        )
        self.assertEqual(applied.status, "ok")
        self.assertEqual((self.ws / "ok.txt").read_text(encoding="utf-8"), "verified")

        # AST risk detection.
        ast_res = self.runner.tools.invoke("software_engineer", "code.ast_check", {"path": "sample.py"}, self._ctx())
        self.assertTrue(any(r["rule"] == "unsafe_call:eval" for r in ast_res.output["risk_flags"]))

        # Data profiling + read-only SQL + SVG escaping.
        prof = self.runner.tools.invoke("data_engineer", "data.profile", {"path": "metrics.csv"}, self._ctx())
        self.assertEqual(prof.output["profile"]["row_count"], 4)
        self.assertEqual(prof.output["profile"]["duplicate_rows"], 1)

        ro_ok = self.runner.tools.invoke("data_engineer", "data.query_sqlite_ro", {"path": "analytics.db", "sql": "SELECT name, score FROM items ORDER BY score DESC"}, self._ctx())
        self.assertEqual(ro_ok.status, "ok")
        self.assertEqual(ro_ok.output["rows"][0]["name"], "beta")

        for bad_sql in ("DELETE FROM items", "ATTACH 'evil.db' AS e", "SELECT 1; DROP TABLE items", "PRAGMA user_version=9"):
            bad_res = self.runner.tools.invoke("data_engineer", "data.query_sqlite_ro", {"path": "analytics.db", "sql": bad_sql}, self._ctx())
            self.assertEqual(bad_res.status, "error", f"Should reject SQL: {bad_sql}")

        svg = self.runner.tools.invoke("data_engineer", "data.chart_svg", {"title": "<script>alert(1)</script>", "labels": ["a"], "values": [5]}, self._ctx())
        self.assertNotIn("<script>", svg.output["svg"])
        self.assertIn("&lt;script&gt;", svg.output["svg"])

    def test_dag_cycle_budget_and_all_four_modes(self) -> None:
        cyc = MissionDAG(
            nodes=(
                TaskNode(task_id="a", title="A", agent_id="chief_of_staff", depends_on=("b",)),
                TaskNode(task_id="b", title="B", agent_id="deep_researcher", depends_on=("a",)),
            )
        )
        with self.assertRaises(DAGCycleError):
            toposort_batches(cyc)

        valid = MissionDAG(
            nodes=(
                TaskNode(task_id="t1", title="1", agent_id="chief_of_staff", estimated_cost=1),
                TaskNode(task_id="t2", title="2", agent_id="deep_researcher", depends_on=("t1",), estimated_cost=3),
                TaskNode(task_id="t3", title="3", agent_id="qa_security_auditor", depends_on=("t2",), estimated_cost=1),
            )
        )
        self.assertEqual(compute_critical_path(valid), ["t1", "t2", "t3"])

        bt = BudgetTracker(max_steps=1)
        bt.consume(steps=1)
        with self.assertRaises(BudgetExceededError):
            bt.consume(steps=1)

        # All 4 modes with Hindi Devanagari input must reply strictly in English.
        for mode in ("grill", "plan", "team", "goal"):
            run = self.runner.start_mission("मुझे सुरक्षा ऑडिट और कोड समीक्षा करनी है।", mode=mode, max_cycles=2)
            self.assertEqual(run.status, "completed")
            self.assertEqual(run.output_language, "en")
            self.assertEqual(run.input_language, "hi-deva")
            self.assertIs(run.is_simulated, False)
            self.assertEqual(run.execution_engine, "local-deterministic")
            arts = self.runner.db.list_artifacts(run_id=run.run_id)
            self.assertTrue(len(arts) >= 1)
            self.assertTrue(check_english_compliance(arts[0].content).compliant)

        # Budget exceeded status on max_steps=1.
        b_run = self.runner.start_mission("Build and audit code", mode="team", max_steps=1)
        self.assertEqual(b_run.status, "budget_exceeded")

        # Audit chain stays verified across everything.
        self.assertTrue(self.runner.db.verify_audit_chain().ok)

    def _start_server(self, cfg: AppConfig) -> tuple[str, uvicorn.Server, threading.Thread]:
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        server = uvicorn.Server(uvicorn.Config(create_app(cfg), host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{port}"
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"{url}/api/v1/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        return url, server, thread
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("Uvicorn test server failed to start.")

    def _http(
        self,
        url: str,
        *,
        method: str = "GET",
        body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], str]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req_headers = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read().decode("utf-8")

    def test_fastapi_rest_sse_spa_and_security(self) -> None:
        base, srv, th = self._start_server(self.cfg)
        try:
            st, _, txt = self._http(f"{base}/api/v1/health")
            self.assertEqual(st, 200)
            st, _, txt = self._http(f"{base}/api/v1/agents")
            self.assertEqual(st, 200)
            self.assertEqual(len(json.loads(txt)), 8)

            # Cross-origin mutating request rejected.
            st, _, _ = self._http(
                f"{base}/api/v1/goals",
                method="POST",
                body={"title": "x"},
                headers={"Origin": "https://evil.example"},
            )
            self.assertEqual(st, 403)

            # Mission + SSE replay.
            st, _, txt = self._http(
                f"{base}/api/v1/missions",
                method="POST",
                body={"input": "Summarize workspace notes", "mode": "team"},
            )
            self.assertEqual(st, 200)
            run_id = json.loads(txt)["run_id"]
            st, _, sse_txt = self._http(f"{base}/api/v1/runs/{run_id}/events")
            self.assertEqual(st, 200)
            self.assertIn("run.completed", sse_txt)

            # Audit verify endpoint.
            st, _, txt = self._http(f"{base}/api/v1/audit/verify")
            self.assertEqual(st, 200)
            self.assertTrue(json.loads(txt)["ok"])

            # SPA static assets load with CSP.
            st, hdrs, _ = self._http(f"{base}/")
            self.assertEqual(st, 200)
            self.assertIn("content-security-policy", hdrs)
            self.assertEqual(self._http(f"{base}/app.js")[0], 200)
            self.assertEqual(self._http(f"{base}/views/launcher.js")[0], 200)
        finally:
            srv.should_exit = True
            th.join(timeout=3.0)

        # Bearer token enforcement when configured.
        tok_cfg = AppConfig.from_env(
            workspace_dir=self.ws,
            data_dir=self.data,
            env={"AGENT_TEAM_API_TOKEN": "secret-tok-123456"},
        )
        tbase, tsrv, tth = self._start_server(tok_cfg)
        try:
            self.assertEqual(self._http(f"{tbase}/api/v1/health")[0], 200)
            self.assertEqual(self._http(f"{tbase}/api/v1/agents")[0], 401)
            self.assertEqual(
                self._http(f"{tbase}/api/v1/agents", headers={"Authorization": "Bearer secret-tok-123456"})[0],
                200,
            )
        finally:
            tsrv.should_exit = True
            tth.join(timeout=3.0)

    def test_cli_and_stdio_mcp_and_plugin_hooks(self) -> None:
        env = {"PYTHONPATH": "src", "PATH": "/opt/pyenv/shims:/usr/bin:/bin"}
        repo = Path(__file__).resolve().parents[2]

        # CLI JSON agents list & route.
        proc = subprocess.run(
            [sys.executable, "-m", "agent_team", "--workspace", str(self.ws), "--data-dir", str(self.data), "--json", "agent", "list"],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(json.loads(proc.stdout)), 8)

        # CLI tool invoke exit 5 on approval gate.
        p_gate = subprocess.run(
            [
                sys.executable, "-m", "agent_team", "--workspace", str(self.ws), "--data-dir", str(self.data),
                "--json", "tool", "invoke", "--agent", "software_engineer", "--tool", "code.apply_patch",
                "--args", json.dumps({"path": "gated.txt", "new_content": "x"}),
            ],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_gate.returncode, 5, p_gate.stderr)

        # CLI plugin validate.
        p_plug = subprocess.run(
            [sys.executable, "-m", "agent_team", "--json", "plugin", "validate"],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_plug.returncode, 0, p_plug.stderr)
        self.assertTrue(json.loads(p_plug.stdout)["ok"])

        # Stdio MCP server JSON-RPC 2.0 round-trip.
        mcp_requests = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "profile_data", "arguments": {"path": "metrics.csv"}}}),
        ]) + "\n"
        p_mcp = subprocess.run(
            [sys.executable, "-m", "agent_team", "--workspace", str(self.ws), "--data-dir", str(self.data), "mcp"],
            cwd=repo,
            env=env,
            input=mcp_requests,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_mcp.returncode, 0, p_mcp.stderr)
        lines = [json.loads(ln) for ln in p_mcp.stdout.strip().splitlines()]
        self.assertEqual(len(lines), 3)
        self.assertEqual(len(lines[1]["result"]["tools"]), 7)
        self.assertFalse(lines[2]["result"]["isError"])

        # Hook guard blocks destructive command and allows safe command.
        guard = repo / ".agents" / "plugins" / "atlas-agent-team" / "scripts" / "pre_tool_guard.py"
        deny = subprocess.run(
            [sys.executable, str(guard)],
            input=json.dumps({"toolInput": {"CommandLine": "rm -rf /"}}),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(json.loads(deny.stdout)["decision"], "deny")
        allow = subprocess.run(
            [sys.executable, str(guard)],
            input=json.dumps({"toolInput": {"CommandLine": "ls -la"}}),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(json.loads(allow.stdout)["decision"], "allow")


if __name__ == "__main__":
    unittest.main()
