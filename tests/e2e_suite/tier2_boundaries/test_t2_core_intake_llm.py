"""Tier 2 boundary and negative opaque-box E2E tests for F-01 through F-05."""

from __future__ import annotations

import json
import threading
import time
from typing import Any
import unittest

from tests.e2e_suite.harness.assertions import (
    assert_english_only,
    assert_execution_envelope,
    assert_no_secrets_leaked,
    count_unquoted_devanagari,
)
from tests.e2e_suite.harness.cli_client import CLIClient, CLIResult, require_json
from tests.e2e_suite.harness.mock_llm import MockOpenAICompatServer
from tests.e2e_suite.harness.workspace import TempWorkspace, pick_free_port
from tests.e2e_suite.registry import e2e_case

_WRAPPER_KEYS = ("result", "output", "data", "payload")
_INPUT_ECHO_KEYS = frozenset(
    {
        "original_text",
        "normalized_text",
        "raw_input",
        "input_text",
        "input",
        "prompt",
        "user_input",
        "verbatim_input",
        "original",
        "raw_text",
        "source_text",
        "request_text",
        "tool_executions",
        "sample_offenders",
        "hinglish_hits",
        "intake",
    }
)
_NO_TRACEBACK_MARKER = "Traceback (most recent call last)"


def _unwrap_dict_with_keys(payload: Any, required_keys: tuple[str, ...]) -> dict[str, Any]:
    """Return the first dict (top-level or common wrapper key) containing all ``required_keys``."""
    if not isinstance(payload, dict):
        raise AssertionError(f"Expected JSON object, got {type(payload).__name__}: {payload!r}")
    if all(k in payload for k in required_keys):
        return payload
    for key in _WRAPPER_KEYS:
        nested = payload.get(key)
        if isinstance(nested, dict) and all(k in nested for k in required_keys):
            return nested
    raise AssertionError(
        f"Could not locate object with keys {required_keys} in payload keys={sorted(payload.keys())}"
    )


def _assert_no_traceback(res: CLIResult) -> None:
    if _NO_TRACEBACK_MARKER in res.stdout or _NO_TRACEBACK_MARKER in res.stderr:
        raise AssertionError(
            f"Unexpected Python traceback in CLI output (rc={res.returncode}).\n"
            f"stdout[:400]={res.stdout[:400]!r}\nstderr[:400]={res.stderr[:400]!r}"
        )


def _collect_assistant_text(obj: Any) -> str:
    """Collect user-facing string fields while skipping verbatim input echo keys."""
    chunks: list[str] = []
    seen: set[int] = set()

    def _walk(node: Any, key_name: str | None = None) -> None:
        if key_name in _INPUT_ECHO_KEYS:
            return
        if isinstance(node, str):
            stripped = node.strip()
            if stripped:
                chunks.append(stripped)
            return
        if isinstance(node, dict):
            nid = id(node)
            if nid in seen:
                return
            seen.add(nid)
            for k, v in node.items():
                if k in _INPUT_ECHO_KEYS:
                    continue
                if k in ("id", "run_id", "mission_id", "step_id", "artifact_id", "task_id", "approval_id"):
                    continue
                if k in ("execution_engine", "provider", "model", "input_language", "output_language", "translation_mode"):
                    continue
                _walk(v, str(k))
            return
        if isinstance(node, list):
            nid = id(node)
            if nid in seen:
                return
            seen.add(nid)
            for item in node:
                _walk(item, key_name)

    _walk(obj)
    return "\n".join(chunks)


class TestT2IntakeBoundaries(unittest.TestCase):
    """F-01 boundary/negative tests: empty, whitespace, 50KB+, emoji/combining marks, code-block Devanagari."""

    @e2e_case("T2-F01-01", 2, ("F-01",), "cli", "Empty mission input rejected cleanly without traceback")
    def test_f01_empty_input_rejected_cleanly(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            _assert_no_traceback(res)
            self.assertIn(res.returncode, (1, 2), msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            combined = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                any(tok in combined for tok in ("empty", "blank", "input", "required", "missing", "invalid")),
                msg=f"Missing diagnostic for empty input: {combined[:300]!r}",
            )

    @e2e_case("T2-F01-02", 2, ("F-01",), "cli", "Whitespace-only mission input rejected cleanly")
    def test_f01_whitespace_only_input_rejected_cleanly(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "   \t\n  \r\n ",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            _assert_no_traceback(res)
            self.assertIn(res.returncode, (1, 2), msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            combined = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                any(tok in combined for tok in ("empty", "blank", "whitespace", "input", "required", "invalid")),
                msg=f"Missing diagnostic for whitespace-only input: {combined[:300]!r}",
            )

    @e2e_case("T2-F01-03", 2, ("F-01",), "cli", "Very long 50KB+ input handled cleanly without crash or hang")
    def test_f01_very_long_50kb_input_handled_cleanly(self) -> None:
        sentence = "Review architecture reliability, database indexing, and security controls. "
        long_text = (sentence * 700).strip()
        self.assertGreater(len(long_text), 50000)
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "chief_of_staff",
                "--tool",
                "lang.normalize",
                "--args",
                json.dumps({"text": long_text}),
                timeout=30.0,
            )
            _assert_no_traceback(res)
            self.assertNotEqual(res.returncode, 124, msg="CLI hung on 50KB+ input")
            if res.returncode == 0:
                brief = _unwrap_dict_with_keys(
                    require_json(res),
                    ("original_text", "normalized_text", "input_language"),
                )
                self.assertEqual(brief["original_text"], long_text)
                self.assertEqual(brief["input_language"], "en")
                self.assertTrue(brief["normalized_text"].strip())
            else:
                self.assertEqual(res.returncode, 1, msg=res.stderr)
                combined = (res.stdout + "\n" + res.stderr).lower()
                self.assertTrue(
                    any(tok in combined for tok in ("length", "size", "limit", "long", "max", "exceed")),
                    msg=f"Unexpected failure on 50KB+ input: {combined[:300]!r}",
                )

    @e2e_case("T2-F01-04", 2, ("F-01",), "cli", "Emoji, punctuation, and combining Unicode marks preserved")
    def test_f01_emoji_punctuation_combining_marks_preserved(self) -> None:
        prompt = "🚀✨ Plan v2.0 — cafe\u0301 nai\u0308ve re\u0301sume\u0301!!! 🎯💡 [a+b=c] (100%)"
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "chief_of_staff",
                "--tool",
                "lang.normalize",
                "--args",
                json.dumps({"text": prompt}, ensure_ascii=False),
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            brief = _unwrap_dict_with_keys(
                require_json(res),
                ("original_text", "normalized_text", "input_language", "devanagari_ratio"),
            )
            self.assertEqual(brief["original_text"], prompt)
            self.assertEqual(brief["input_language"], "en")
            self.assertEqual(float(brief["devanagari_ratio"]), 0.0)
            self.assertNotIn("\ufffd", brief["original_text"])
            self.assertNotIn("\ufffd", brief["normalized_text"])

    @e2e_case("T2-F01-05", 2, ("F-01",), "cli", "Code-block Devanagari mixed with English prose detected properly")
    def test_f01_code_block_devanagari_mixed_with_english(self) -> None:
        prompt = (
            "Analyze this logging helper:\n"
            "```python\n"
            "msg = 'नमस्ते दुनिया'\n"
            "print(msg)\n"
            "```\n"
            "Provide an architecture checklist."
        )
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "chief_of_staff",
                "--tool",
                "lang.normalize",
                "--args",
                json.dumps({"text": prompt}, ensure_ascii=False),
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            brief = _unwrap_dict_with_keys(
                require_json(res),
                ("original_text", "normalized_text", "input_language", "devanagari_ratio"),
            )
            self.assertEqual(brief["original_text"], prompt)
            self.assertIn(brief["input_language"], ("mixed", "hi-deva"))
            self.assertGreater(float(brief["devanagari_ratio"]), 0.0)
            self.assertIn("```python", brief["original_text"])
            self.assertTrue(brief["normalized_text"].strip())


class TestT2EnglishOnlyBoundaries(unittest.TestCase):
    """F-02 boundary/negative tests: unquoted Devanagari, embedded single char, backticks, bullets, JSON."""

    @e2e_case("T2-F02-01", 2, ("F-02",), "cli", "qa.check_english flags raw unquoted Devanagari prose")
    def test_f02_flags_raw_unquoted_devanagari(self) -> None:
        bad_text = "Summary: यह रिपोर्ट अभी पूरी नहीं हुई है।"
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "qa_security_auditor",
                "--tool",
                "qa.check_english",
                "--args",
                json.dumps({"text": bad_text}, ensure_ascii=False),
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            result = _unwrap_dict_with_keys(
                require_json(res),
                ("compliant", "devanagari_chars", "sample_offenders"),
            )
            self.assertIs(result["compliant"], False)
            self.assertGreater(int(result["devanagari_chars"]), 0)
            self.assertIsInstance(result["sample_offenders"], list)
            self.assertGreaterEqual(len(result["sample_offenders"]), 1)

    @e2e_case("T2-F02-02", 2, ("F-02",), "cli", "Single Devanagari char embedded in ASCII word is caught")
    def test_f02_flags_single_embedded_devanagari_char(self) -> None:
        bad_text = "deployment_stकtus check passed"
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "qa_security_auditor",
                "--tool",
                "qa.check_english",
                "--args",
                json.dumps({"text": bad_text}, ensure_ascii=False),
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            result = _unwrap_dict_with_keys(
                require_json(res),
                ("compliant", "devanagari_chars", "sample_offenders"),
            )
            self.assertIs(result["compliant"], False)
            self.assertEqual(int(result["devanagari_chars"]), 1)
            self.assertGreaterEqual(len(result["sample_offenders"]), 1)

    @e2e_case("T2-F02-03", 2, ("F-02",), "cli", "Devanagari allowed inside inline backticks but flagged outside")
    def test_f02_inline_backticks_vs_outside_devanagari(self) -> None:
        inside_only = "The input token `नमस्ते` was logged safely."
        leaked_outside = "The input token `नमस्ते` was logged and नमस्ते leaked."
        expected_leaked = len(count_unquoted_devanagari("नमस्ते", allow_quoted=False))
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res_ok = cli.run(
                "tool",
                "invoke",
                "--agent",
                "qa_security_auditor",
                "--tool",
                "qa.check_english",
                "--args",
                json.dumps({"text": inside_only, "allow_quoted": True}, ensure_ascii=False),
            )
            _assert_no_traceback(res_ok)
            self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr)
            ok_out = _unwrap_dict_with_keys(
                require_json(res_ok),
                ("compliant", "devanagari_chars", "sample_offenders"),
            )
            self.assertIs(ok_out["compliant"], True)
            self.assertEqual(int(ok_out["devanagari_chars"]), 0)

            res_bad = cli.run(
                "tool",
                "invoke",
                "--agent",
                "qa_security_auditor",
                "--tool",
                "qa.check_english",
                "--args",
                json.dumps({"text": leaked_outside, "allow_quoted": True}, ensure_ascii=False),
            )
            _assert_no_traceback(res_bad)
            self.assertEqual(res_bad.returncode, 0, msg=res_bad.stderr)
            bad_out = _unwrap_dict_with_keys(
                require_json(res_bad),
                ("compliant", "devanagari_chars", "sample_offenders"),
            )
            self.assertIs(bad_out["compliant"], False)
            self.assertEqual(int(bad_out["devanagari_chars"]), expected_leaked)
            self.assertGreaterEqual(len(bad_out["sample_offenders"]), 1)

    @e2e_case("T2-F02-04", 2, ("F-02",), "cli", "Mixed bullet list with unquoted Hindi line is flagged")
    def test_f02_mixed_bullet_list_with_unquoted_hindi_line(self) -> None:
        bullet_text = (
            "- Step 1: Review schema\n"
            "- Step 2: डेटाबेस बैकअप लें\n"
            "- Step 3: Verify tests"
        )
        expected_chars = len(count_unquoted_devanagari(bullet_text, allow_quoted=True))
        self.assertGreater(expected_chars, 0)
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "qa_security_auditor",
                "--tool",
                "qa.check_english",
                "--args",
                json.dumps({"text": bullet_text}, ensure_ascii=False),
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            out = _unwrap_dict_with_keys(
                require_json(res),
                ("compliant", "devanagari_chars", "sample_offenders"),
            )
            self.assertIs(out["compliant"], False)
            self.assertEqual(int(out["devanagari_chars"]), expected_chars)
            self.assertGreaterEqual(len(out["sample_offenders"]), 1)

    @e2e_case("T2-F02-05", 2, ("F-02",), "cli", "Devanagari inside JSON artifact field caught with allow_quoted=False")
    def test_f02_devanagari_inside_json_artifact_field(self) -> None:
        artifact_json = json.dumps(
            {"title": "योजना रिपोर्ट", "status": "ok"},
            ensure_ascii=False,
        )
        expected_chars = len(count_unquoted_devanagari(artifact_json, allow_quoted=False))
        self.assertGreater(expected_chars, 0)
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "qa_security_auditor",
                "--tool",
                "qa.check_english",
                "--args",
                json.dumps({"text": artifact_json, "allow_quoted": False}, ensure_ascii=False),
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            out = _unwrap_dict_with_keys(
                require_json(res),
                ("compliant", "devanagari_chars", "sample_offenders"),
            )
            self.assertIs(out["compliant"], False)
            self.assertEqual(int(out["devanagari_chars"]), expected_chars)
            self.assertGreaterEqual(len(out["sample_offenders"]), 1)


class TestT2ExecutionEnvelopeBoundaries(unittest.TestCase):
    """F-03 boundary tests: /grill-me, /plan, auto fallback, Hindi output_language pin, zero-tool lists."""

    @e2e_case("T2-F03-01", 2, ("F-03",), "cli", "Envelope present on non-mutating /grill-me run")
    def test_f03_envelope_present_on_grill_mode(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            before = ws.snapshot_tree()
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Design a caching layer for read-heavy endpoints.",
                "--mode",
                "grill",
                "--engine",
                "local-deterministic",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual(ws.snapshot_tree(), before)
            env = assert_execution_envelope(
                require_json(res),
                expected_engine="local-deterministic",
                expected_provider="none",
                expected_input_lang="en",
                expected_fallback_used=False,
            )
            self.assertIs(env["is_simulated"], False)
            self.assertEqual(env["output_language"], "en")

    @e2e_case("T2-F03-02", 2, ("F-03",), "cli", "Envelope present on non-mutating /plan run")
    def test_f03_envelope_present_on_plan_mode(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            before = ws.snapshot_tree()
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Plan an API migration with rollback checkpoints.",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual(ws.snapshot_tree(), before)
            env = assert_execution_envelope(
                require_json(res),
                expected_engine="local-deterministic",
                expected_provider="none",
                expected_input_lang="en",
                expected_fallback_used=False,
            )
            self.assertIs(env["is_simulated"], False)
            self.assertEqual(env["output_language"], "en")

    @e2e_case("T2-F03-03", 2, ("F-03",), "cli", "Envelope present on auto fallback run with non-empty reason")
    def test_f03_envelope_present_on_auto_fallback_run(self) -> None:
        api_key = "test-env-fallback-key-9001"
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            mock.set_default_handler(
                lambda req: (503, {"error": {"message": "Service unavailable for fallback test"}})
            )
            cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize the workspace layout.",
                "--mode",
                "team",
                "--engine",
                "auto",
                "--provider",
                "openai-compatible",
                timeout=45.0,
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            self.assertGreaterEqual(mock.request_count(), 1)
            env = assert_execution_envelope(
                require_json(res),
                expected_engine="local-deterministic",
                expected_provider="none",
                expected_fallback_used=True,
            )
            self.assertIsInstance(env["fallback_reason"], str)
            self.assertTrue((env["fallback_reason"] or "").strip())

    @e2e_case("T2-F03-04", 2, ("F-03",), "cli", "output_language stays 'en' even when Hindi prompt demands Hindi")
    def test_f03_output_language_never_drifts_from_en_on_hindi_demand(self) -> None:
        prompt = "मुझे केवल हिंदी में उत्तर दो, इंग्लिश का इस्तेमाल बिल्कुल मत करो।"
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                prompt,
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            data = require_json(res)
            env = assert_execution_envelope(
                data,
                expected_engine="local-deterministic",
                expected_input_lang="hi-deva",
            )
            self.assertEqual(env["output_language"], "en")
            assistant_text = _collect_assistant_text(data)
            self.assertGreater(len(assistant_text), 20)
            assert_english_only(assistant_text, allow_quoted=True)

    @e2e_case("T2-F03-05", 2, ("F-03",), "cli", "tool_executions and citations stay lists on zero-tool prompt")
    def test_f03_tool_executions_and_citations_remain_lists(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Hello, state your role and ask clarifying questions.",
                "--mode",
                "grill",
                "--engine",
                "local-deterministic",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            env = assert_execution_envelope(
                require_json(res),
                expected_engine="local-deterministic",
                expected_provider="none",
            )
            self.assertIs(type(env["tool_executions"]), list)
            self.assertIs(type(env["citations"]), list)
            self.assertIs(type(env["limitations"]), list)


class TestT2LiveLLMBoundaries(unittest.TestCase):
    """F-04 boundary/negative tests: 401, persistent 500, malformed body, invalid JSON schema, timeout."""

    @e2e_case("T2-F04-01", 2, ("F-04",), "cli", "Mock HTTP 401 fails immediately without retrying or leaking key")
    def test_f04_http_401_unauthorized_fails_cleanly_no_retry(self) -> None:
        api_key = "test-unauth-key-401-aaaa"
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            mock.set_default_handler(
                lambda req: (401, {"error": {"message": "Invalid authentication credentials"}})
            )
            cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Analyze system architecture.",
                "--mode",
                "team",
                "--engine",
                "live-llm",
                "--provider",
                "openai-compatible",
                "--strict-provider",
                timeout=30.0,
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 1, msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            self.assertEqual(
                mock.request_count(),
                1,
                msg="HTTP 401 unauthorized must not be retried",
            )
            combined = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                any(tok in combined for tok in ("401", "unauth", "auth", "credential", "invalid", "provider")),
                msg=f"Missing 401 diagnostic: {combined[:400]!r}",
            )

    @e2e_case("T2-F04-02", 2, ("F-04",), "cli", "Persistent HTTP 500 exhausts retries and fails exit 1")
    def test_f04_persistent_http_500_exhausts_retries(self) -> None:
        api_key = "test-500-exhaust-key-bbbb"
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            mock.set_default_handler(
                lambda req: (500, {"error": {"message": "Persistent upstream internal failure"}})
            )
            cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Generate reliability report.",
                "--mode",
                "team",
                "--engine",
                "live-llm",
                "--provider",
                "openai-compatible",
                "--strict-provider",
                timeout=45.0,
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 1, msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            self.assertGreaterEqual(
                mock.request_count(),
                2,
                msg="Persistent HTTP 500 should trigger retries before failing",
            )
            self.assertNotIn('"execution_engine": "local-deterministic"', res.stdout)

    @e2e_case("T2-F04-03", 2, ("F-04",), "cli", "Malformed non-JSON mock HTTP body fails cleanly without traceback")
    def test_f04_malformed_non_json_body_fails_cleanly(self) -> None:
        api_key = "test-bad-body-key-cccc"
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            mock.set_default_handler(
                lambda req: (200, "text/html", "<html><body>Bad Gateway Proxy Error</body></html>")
            )
            cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize repository layout.",
                "--mode",
                "team",
                "--engine",
                "live-llm",
                "--provider",
                "openai-compatible",
                "--strict-provider",
                timeout=30.0,
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 1, msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            self.assertGreaterEqual(mock.request_count(), 1)
            combined = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                any(tok in combined for tok in ("json", "parse", "invalid", "malformed", "response", "provider", "decode")),
                msg=f"Missing malformed-body diagnostic: {combined[:400]!r}",
            )

    @e2e_case("T2-F04-04", 2, ("F-04",), "cli", "Invalid JSON schema in assistant message repairs or errors cleanly")
    def test_f04_invalid_json_schema_in_assistant_message(self) -> None:
        api_key = "test-bad-schema-key-dddd"
        broken_content = "{summary: 'missing quotes', steps: [1, 2,"
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            mock.set_default_handler(
                lambda req: {
                    "id": "chatcmpl-broken-schema",
                    "object": "chat.completion",
                    "model": "mock-broken-schema",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": broken_content},
                            "finish_reason": "stop",
                        }
                    ],
                }
            )
            cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Return structured release notes.",
                "--mode",
                "team",
                "--engine",
                "live-llm",
                "--provider",
                "openai-compatible",
                "--strict-provider",
                timeout=30.0,
            )
            _assert_no_traceback(res)
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            self.assertGreaterEqual(mock.request_count(), 1)
            if res.returncode == 0:
                data = require_json(res)
                assert_execution_envelope(
                    data,
                    expected_engine="live-llm",
                    expected_provider="openai-compatible",
                    expected_fallback_used=False,
                )
                assert_english_only(_collect_assistant_text(data), allow_quoted=True)
            else:
                self.assertEqual(res.returncode, 1, msg=res.stderr)
                combined = (res.stdout + "\n" + res.stderr).lower()
                self.assertTrue(
                    any(tok in combined for tok in ("json", "schema", "invalid", "parse", "response", "provider")),
                    msg=f"Missing schema diagnostic: {combined[:400]!r}",
                )

    @e2e_case("T2-F04-05", 2, ("F-04",), "cli", "Mock LLM delay past timeout fails cleanly without hanging")
    def test_f04_mock_delay_past_timeout_fails_without_hang(self) -> None:
        api_key = "test-timeout-key-eeee"
        release_delay = threading.Event()

        def _slow_handler(req: dict[str, Any]) -> dict[str, Any]:
            release_delay.wait(timeout=12.0)
            return {
                "id": "chatcmpl-too-late",
                "object": "chat.completion",
                "model": "mock-slow",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Delayed response."},
                        "finish_reason": "stop",
                    }
                ],
            }

        with TempWorkspace() as ws, MockOpenAICompatServer(default_handler=_slow_handler) as mock:
            try:
                cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
                start = time.monotonic()
                res = cli.run(
                    "mission",
                    "run",
                    "--input",
                    "Analyze architecture under strict timeout.",
                    "--mode",
                    "team",
                    "--engine",
                    "live-llm",
                    "--provider",
                    "openai-compatible",
                    "--strict-provider",
                    "--max-seconds",
                    "2",
                    timeout=15.0,
                )
                elapsed = time.monotonic() - start
            finally:
                release_delay.set()
            _assert_no_traceback(res)
            self.assertNotEqual(res.returncode, 0, msg="Delayed LLM call must not succeed past timeout")
            self.assertNotEqual(res.returncode, 124, msg=f"CLI hung until outer kill ({elapsed:.2f}s)")
            self.assertIn(res.returncode, (1, 4), msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            self.assertLess(elapsed, 14.0)
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])


class TestT2StrictFailAndFallbackBoundaries(unittest.TestCase):
    """F-05 boundary/negative tests: missing explicit providers, exhausted 429 strict fail, dead-port auto fallback."""

    @e2e_case("T2-F05-01", 2, ("F-05",), "cli", "Explicit gemini strict-provider with scrubbed env exits 1")
    def test_f05_explicit_gemini_strict_missing_key_fails(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Draft architecture notes.",
                "--mode",
                "team",
                "--engine",
                "live-llm",
                "--provider",
                "gemini",
                "--strict-provider",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 1, msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            combined = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                any(tok in combined for tok in ("gemini", "key", "configured", "provider", "credential")),
                msg=f"Missing gemini diagnostic: {combined[:300]!r}",
            )
            self.assertNotIn('"execution_engine": "local-deterministic"', res.stdout)

    @e2e_case("T2-F05-02", 2, ("F-05",), "cli", "Explicit openai strict-provider with scrubbed env exits 1")
    def test_f05_explicit_openai_strict_missing_key_fails(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Draft architecture notes.",
                "--mode",
                "team",
                "--engine",
                "live-llm",
                "--provider",
                "openai",
                "--strict-provider",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 1, msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            combined = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                any(tok in combined for tok in ("openai", "key", "configured", "provider", "credential")),
                msg=f"Missing openai diagnostic: {combined[:300]!r}",
            )
            self.assertNotIn('"execution_engine": "local-deterministic"', res.stdout)

    @e2e_case("T2-F05-03", 2, ("F-05",), "cli", "Explicit anthropic strict-provider with scrubbed env exits 1")
    def test_f05_explicit_anthropic_strict_missing_key_fails(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Draft architecture notes.",
                "--mode",
                "team",
                "--engine",
                "live-llm",
                "--provider",
                "anthropic",
                "--strict-provider",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 1, msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            combined = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                any(tok in combined for tok in ("anthropic", "key", "configured", "provider", "credential")),
                msg=f"Missing anthropic diagnostic: {combined[:300]!r}",
            )
            self.assertNotIn('"execution_engine": "local-deterministic"', res.stdout)

    @e2e_case("T2-F05-04", 2, ("F-05",), "cli", "Strict live-llm with exhausted HTTP 429 exits 1 without fallback")
    def test_f05_strict_live_llm_429_exhausted_no_silent_fallback(self) -> None:
        api_key = "test-strict-429-key-ffff"

        def _rate_limit_handler(req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            return (429, {"error": {"message": "Rate limit permanently exceeded"}})

        with TempWorkspace() as ws, MockOpenAICompatServer(default_handler=_rate_limit_handler) as mock:
            for _ in range(10):
                mock.enqueue_status(
                    429,
                    {"error": {"message": "Rate limit permanently exceeded"}},
                    headers={"Retry-After": "0"},
                )
            cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize milestone dependencies.",
                "--mode",
                "team",
                "--engine",
                "live-llm",
                "--provider",
                "openai-compatible",
                "--strict-provider",
                timeout=45.0,
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 1, msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            self.assertGreaterEqual(mock.request_count(), 2)
            self.assertNotIn('"execution_engine": "local-deterministic"', res.stdout)
            combined = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                any(tok in combined for tok in ("429", "rate", "limit", "retry", "provider", "error")),
                msg=f"Missing 429 exhaustion diagnostic: {combined[:400]!r}",
            )

    @e2e_case("T2-F05-05", 2, ("F-05",), "cli", "Auto mode with unreachable localhost port records labeled fallback")
    def test_f05_auto_mode_unreachable_port_records_fallback_reason(self) -> None:
        dead_port = pick_free_port("127.0.0.1")
        dead_key = "test-dead-port-key-0099"
        with TempWorkspace() as ws:
            cli = CLIClient(
                ws.workspace,
                ws.data_dir,
                env_extra={
                    "OPENAI_COMPAT_BASE_URL": f"http://127.0.0.1:{dead_port}/v1",
                    "OPENAI_COMPAT_API_KEY": dead_key,
                },
            )
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Draft a quick status check.",
                "--mode",
                "team",
                "--engine",
                "auto",
                "--provider",
                "openai-compatible",
                timeout=30.0,
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            assert_no_secrets_leaked(res.stdout + res.stderr, [dead_key])
            env = assert_execution_envelope(
                require_json(res),
                expected_engine="local-deterministic",
                expected_provider="none",
                expected_fallback_used=True,
            )
            reason = (env["fallback_reason"] or "").strip().lower()
            self.assertTrue(reason)
            self.assertTrue(
                any(
                    tok in reason
                    for tok in ("connect", "refused", "unreachable", "fail", "error", "unavailable", "network", "urlopen")
                ),
                msg=f"fallback_reason lacks connectivity failure detail: {env['fallback_reason']!r}",
            )
