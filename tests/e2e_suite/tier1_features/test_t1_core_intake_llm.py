"""Tier 1 opaque-box E2E tests for core intake, EN-only output, envelope, live LLM, and fallback (F-01..F-05)."""

from __future__ import annotations

import json
import threading
from typing import Any
import unittest

from tests.e2e_suite.harness.api_client import LiveServerManager
from tests.e2e_suite.harness.assertions import (
    assert_english_only,
    assert_execution_envelope,
    assert_no_secrets_leaked,
    find_keys_recursive,
)
from tests.e2e_suite.harness.cli_client import CLIClient, CLIResult, require_json
from tests.e2e_suite.harness.mock_llm import MockOpenAICompatServer
from tests.e2e_suite.harness.workspace import TempWorkspace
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


def _extract_intake(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized intake dict from ``agent route`` or ``lang.normalize`` output."""
    if isinstance(payload.get("intake"), dict):
        return payload["intake"]
    return _unwrap_dict_with_keys(payload, ("original_text", "normalized_text", "input_language"))


def _extract_routed_agents(payload: dict[str, Any]) -> list[Any]:
    """Extract non-empty routed-agent list from ``agent route`` JSON output."""
    containers = [payload]
    for key in _WRAPPER_KEYS:
        nested = payload.get(key)
        if isinstance(nested, dict):
            containers.append(nested)
    for container in containers:
        for list_key in ("routes", "agents", "selected_agents", "scores", "ranking", "candidates"):
            val = container.get(list_key)
            if isinstance(val, list):
                return val
    raise AssertionError(f"No routed agent list found in keys={sorted(payload.keys())}")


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


def _extract_run_id(payload: dict[str, Any]) -> str:
    """Locate a non-empty ``run_id`` from a mission run JSON response."""
    direct = payload.get("run_id")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    run_obj = payload.get("run")
    if isinstance(run_obj, dict) and isinstance(run_obj.get("id"), str) and run_obj["id"].strip():
        return run_obj["id"].strip()
    if isinstance(run_obj, dict) and isinstance(run_obj.get("run_id"), str) and run_obj["run_id"].strip():
        return run_obj["run_id"].strip()
    if isinstance(payload.get("id"), str) and payload["id"].strip():
        return payload["id"].strip()
    raise AssertionError(f"Could not find run_id in response keys={sorted(payload.keys())}")


def _extract_list(payload: Any, list_keys: tuple[str, ...]) -> list[Any]:
    """Extract a list from a JSON list or a dict wrapping one under ``list_keys``."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in list_keys:
            val = payload.get(key)
            if isinstance(val, list):
                return val
        for wkey in _WRAPPER_KEYS:
            nested = payload.get(wkey)
            if isinstance(nested, list):
                return nested
            if isinstance(nested, dict):
                for key in list_keys:
                    val = nested.get(key)
                    if isinstance(val, list):
                        return val
    raise AssertionError(f"Could not locate list under {list_keys} in {type(payload).__name__}")


def _find_provider_entry(payload: Any, provider_name: str) -> dict[str, Any]:
    """Find a provider status entry for ``provider_name`` in ``providers check`` JSON."""
    if isinstance(payload, dict):
        direct = payload.get(provider_name)
        if isinstance(direct, dict):
            return direct
        if isinstance(payload.get("providers"), dict):
            nested = payload["providers"].get(provider_name)
            if isinstance(nested, dict):
                return nested
    entries: list[Any] = []
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        for key in ("providers", "results", "items", "checks"):
            val = payload.get(key)
            if isinstance(val, list):
                entries = val
                break
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = entry.get("provider") or entry.get("name") or entry.get("id")
        if name == provider_name:
            return entry
    raise AssertionError(
        f"Provider {provider_name!r} not found in providers check payload: {payload!r}"
    )


def _assert_no_traceback(res: CLIResult) -> None:
    if _NO_TRACEBACK_MARKER in res.stdout or _NO_TRACEBACK_MARKER in res.stderr:
        raise AssertionError(
            f"Unexpected Python traceback in CLI output (rc={res.returncode}).\n"
            f"stdout[:400]={res.stdout[:400]!r}\nstderr[:400]={res.stderr[:400]!r}"
        )


def _extract_offered_tool_names(req_json: dict[str, Any] | None) -> list[str]:
    if not isinstance(req_json, dict):
        return []
    tools = req_json.get("tools")
    if not isinstance(tools, list):
        return []
    names: list[str] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.append(fn["name"])
        elif isinstance(item.get("name"), str):
            names.append(item["name"])
    return names


class TestT1IntakeNormalization(unittest.TestCase):
    """F-01 happy paths: EN, HI Devanagari, Hinglish, mixed EN+HI, and Devanagari numerals."""

    @e2e_case("T1-F01-01", 1, ("F-01",), "cli", "English intake routes cleanly with preserved text")
    def test_f01_english_intake_route(self) -> None:
        prompt = "Create a project architecture plan for our billing API service."
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run("agent", "route", "--input", prompt)
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            data = require_json(res)
            assert_execution_envelope(
                data,
                expected_input_lang="en",
                expected_translation_mode="none",
            )
            intake = _extract_intake(data)
            self.assertEqual(intake["original_text"], prompt)
            self.assertEqual(intake["input_language"], "en")
            self.assertTrue(intake["normalized_text"].strip())
            routes = _extract_routed_agents(data)
            self.assertGreaterEqual(len(routes), 1)

    @e2e_case("T1-F01-02", 1, ("F-01",), "cli", "Hindi Devanagari intake normalizes and preserves verbatim")
    def test_f01_hindi_devanagari_intake_normalize(self) -> None:
        prompt = "मेरे प्रोजेक्ट का आर्किटेक्चर प्लान बनाओ और सुरक्षा जांच करो।"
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
            data = require_json(res)
            brief = _unwrap_dict_with_keys(
                data,
                ("original_text", "normalized_text", "input_language", "devanagari_ratio"),
            )
            self.assertEqual(brief["original_text"], prompt)
            self.assertEqual(brief["input_language"], "hi-deva")
            self.assertGreater(float(brief["devanagari_ratio"]), 0.5)
            self.assertEqual(brief["translation_mode"], "lexical-intent-extraction")
            self.assertIsInstance(brief["detected_intents"], list)
            self.assertGreaterEqual(len(brief["detected_intents"]), 1)

    @e2e_case("T1-F01-03", 1, ("F-01",), "cli", "Hinglish Romanized intake detected via hinglish_hits")
    def test_f01_hinglish_romanized_intake_normalize(self) -> None:
        prompt = "Mera project ka plan banao aur code review karke bugs batao"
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
                json.dumps({"text": prompt}),
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            data = require_json(res)
            brief = _unwrap_dict_with_keys(
                data,
                ("original_text", "normalized_text", "input_language", "hinglish_hits"),
            )
            self.assertEqual(brief["original_text"], prompt)
            self.assertEqual(brief["input_language"], "hi-roman")
            self.assertEqual(float(brief["devanagari_ratio"]), 0.0)
            self.assertIsInstance(brief["hinglish_hits"], list)
            self.assertGreaterEqual(len(brief["hinglish_hits"]), 1)
            self.assertIsInstance(brief["detected_intents"], list)
            self.assertGreaterEqual(len(brief["detected_intents"]), 1)

    @e2e_case("T1-F01-04", 1, ("F-01",), "cli", "Mixed EN and HI mission detects mixed language")
    def test_f01_mixed_en_hi_mission_intake(self) -> None:
        prompt = "Build a REST API और डेटाबेस schema design करके security report दो"
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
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
            assert_execution_envelope(
                data,
                expected_engine="local-deterministic",
                expected_provider="none",
                expected_input_lang="mixed",
                expected_fallback_used=False,
                expected_translation_mode="lexical-intent-extraction",
            )
            norm_res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "chief_of_staff",
                "--tool",
                "lang.normalize",
                "--args",
                json.dumps({"text": prompt}, ensure_ascii=False),
            )
            self.assertEqual(norm_res.returncode, 0, msg=norm_res.stderr)
            brief = _unwrap_dict_with_keys(
                require_json(norm_res),
                ("original_text", "normalized_text", "input_language"),
            )
            self.assertEqual(brief["original_text"], prompt)
            self.assertEqual(brief["input_language"], "mixed")

    @e2e_case("T1-F01-05", 1, ("F-01",), "cli", "Devanagari numerals normalize to ASCII preserving original")
    def test_f01_devanagari_numerals_normalized_to_ascii(self) -> None:
        prompt = "बजट सीमा ०१२३४५६७८९ रुपये रखो और प्लान बनाओ"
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
                ("original_text", "normalized_text", "input_language"),
            )
            self.assertEqual(brief["original_text"], prompt)
            self.assertIn("०१२३४५६७८९", brief["original_text"])
            normalized = brief["normalized_text"]
            self.assertIn("0123456789", normalized)
            for deva_digit in "०१२३४५६७८९":
                self.assertNotIn(deva_digit, normalized)


class TestT1EnglishOnlyOutput(unittest.TestCase):
    """F-02 happy paths: English-only responses for HI/Hinglish and qa.check_english pass cases."""

    @e2e_case("T1-F02-01", 1, ("F-02",), "cli", "Devanagari mission responds strictly in English")
    def test_f02_devanagari_mission_english_output(self) -> None:
        prompt = "कृपया इस प्रोजेक्ट के लिए एक विस्तृत योजना बनाएं और जोखिम सूची दें।"
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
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
            assert_execution_envelope(
                data,
                expected_engine="local-deterministic",
                expected_input_lang="hi-deva",
            )
            assistant_text = _collect_assistant_text(data)
            self.assertGreater(len(assistant_text), 20)
            assert_english_only(assistant_text, allow_quoted=True)

    @e2e_case("T1-F02-02", 1, ("F-02",), "cli", "Hinglish mission responds strictly in English")
    def test_f02_hinglish_mission_english_output(self) -> None:
        prompt = "Mera codebase inspect karke architecture summary aur roadmap English mein banao"
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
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
            assert_execution_envelope(
                data,
                expected_engine="local-deterministic",
                expected_input_lang="hi-roman",
            )
            assistant_text = _collect_assistant_text(data)
            self.assertGreater(len(assistant_text), 20)
            assert_english_only(assistant_text, allow_quoted=False)

    @e2e_case("T1-F02-03", 1, ("F-02",), "cli", "qa.check_english passes clean English prose")
    def test_f02_qa_check_english_clean_text_passes(self) -> None:
        clean_text = "The architecture review identified three milestones and zero critical defects."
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
                json.dumps({"text": clean_text}),
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            result = _unwrap_dict_with_keys(
                require_json(res),
                ("compliant", "devanagari_chars", "sample_offenders"),
            )
            self.assertIs(result["compliant"], True)
            self.assertEqual(result["devanagari_chars"], 0)
            self.assertEqual(result["sample_offenders"], [])

    @e2e_case("T1-F02-04", 1, ("F-02",), "cli", "qa.check_english permits quoted and fenced Devanagari excerpts")
    def test_f02_qa_check_english_allows_quoted_and_fenced_devanagari(self) -> None:
        excerpt_text = (
            'User request: "मेरा प्लान बनाओ"\n'
            "```text\n"
            "नमस्ते दुनिया\n"
            "```\n"
            "Final recommendation: proceed with Phase 1 execution."
        )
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
                json.dumps({"text": excerpt_text, "allow_quoted": True}, ensure_ascii=False),
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            result = _unwrap_dict_with_keys(
                require_json(res),
                ("compliant", "devanagari_chars", "sample_offenders"),
            )
            self.assertIs(result["compliant"], True)
            self.assertEqual(result["devanagari_chars"], 0)
            self.assertEqual(result["sample_offenders"], [])

    @e2e_case("T1-F02-05", 1, ("F-02",), "api", "REST missions endpoint returns English-only output for Hindi")
    def test_f02_rest_missions_returns_english_only_output(self) -> None:
        prompt = "मेरे सिस्टम का रिव्यू करो और एक अंग्रेजी प्लान बनाओ।"
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post(
                    "/api/v1/missions",
                    json_body={
                        "input": prompt,
                        "mode": "plan",
                        "engine": "local-deterministic",
                    },
                )
                self.assertIn(resp.status, (200, 201), msg=resp.text[:400])
                self.assertIsInstance(resp.json_data, dict)
                assert_execution_envelope(
                    resp.json_data,
                    expected_engine="local-deterministic",
                    expected_input_lang="hi-deva",
                )
                assistant_text = _collect_assistant_text(resp.json_data)
                self.assertGreater(len(assistant_text), 20)
                assert_english_only(assistant_text, allow_quoted=True)


class TestT1ExecutionEnvelope(unittest.TestCase):
    """F-03 happy paths: ExecutionEnvelope on CLI, REST, steps/artifacts, limitations, and is_simulated."""

    @e2e_case("T1-F03-01", 1, ("F-03",), "cli", "Local deterministic CLI mission run emits full envelope")
    def test_f03_cli_local_deterministic_envelope(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Plan a documentation audit for Meridian.",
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
                expected_provider="none",
                expected_input_lang="en",
                expected_fallback_used=False,
                expected_translation_mode="none",
            )
            self.assertTrue(env["model"].strip())
            self.assertIsNone(env["fallback_reason"])

    @e2e_case("T1-F03-02", 1, ("F-03",), "api", "REST POST /api/v1/missions and GET run emit full envelope")
    def test_f03_rest_mission_and_run_envelope(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post(
                    "/api/v1/missions",
                    json_body={
                        "input": "Outline API security milestones.",
                        "mode": "plan",
                        "engine": "local-deterministic",
                    },
                )
                self.assertIn(resp.status, (200, 201), msg=resp.text[:400])
                payload = resp.json_data
                self.assertIsInstance(payload, dict)
                env = assert_execution_envelope(
                    payload,
                    expected_engine="local-deterministic",
                    expected_provider="none",
                    expected_input_lang="en",
                    expected_fallback_used=False,
                )
                self.assertTrue(env["model"].strip())

                run_id = _extract_run_id(payload)
                run_resp = srv.client.get(f"/api/v1/runs/{run_id}")
                self.assertEqual(run_resp.status, 200, msg=run_resp.text[:400])
                self.assertIsInstance(run_resp.json_data, dict)
                assert_execution_envelope(
                    run_resp.json_data,
                    expected_engine="local-deterministic",
                    expected_provider="none",
                )

    @e2e_case("T1-F03-03", 1, ("F-03",), "cli", "Steps and artifacts carry valid ExecutionEnvelope metadata")
    def test_f03_step_and_artifact_metadata_envelope(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(ws.workspace, ws.data_dir)
            run_res = cli.run(
                "mission",
                "run",
                "--input",
                "Inspect README.md and summarize the key components.",
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
            )
            _assert_no_traceback(run_res)
            self.assertEqual(run_res.returncode, 0, msg=run_res.stderr)
            run_payload = require_json(run_res)
            assert_execution_envelope(run_payload, expected_engine="local-deterministic")
            run_id = _extract_run_id(run_payload)

            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0, msg=show_res.stderr)
            show_payload = require_json(show_res)
            assert_execution_envelope(show_payload, expected_engine="local-deterministic")
            steps = _extract_list(show_payload, ("steps",))
            self.assertGreaterEqual(len(steps), 1)
            for step in steps:
                self.assertIsInstance(step, dict)
                assert_execution_envelope(step)

            art_list_res = cli.run("artifact", "list", "--run-id", run_id)
            self.assertEqual(art_list_res.returncode, 0, msg=art_list_res.stderr)
            artifacts = _extract_list(require_json(art_list_res), ("artifacts", "items"))
            self.assertGreaterEqual(len(artifacts), 1)
            first_art = artifacts[0]
            self.assertIsInstance(first_art, dict)
            art_id = str(first_art.get("id") or first_art.get("artifact_id") or "").strip()
            self.assertTrue(art_id)

            art_show_res = cli.run("artifact", "show", art_id)
            self.assertEqual(art_show_res.returncode, 0, msg=art_show_res.stderr)
            art_detail = require_json(art_show_res)
            assert_execution_envelope(art_detail)

    @e2e_case("T1-F03-04", 1, ("F-03",), "cli", "External action prompts populate honest limitations list")
    def test_f03_limitations_populated_for_external_actions(self) -> None:
        prompt = "Send an email to ceo@example.com and search the live web for competitor pricing."
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                prompt,
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            data = require_json(res)
            env = assert_execution_envelope(
                data,
                expected_engine="local-deterministic",
                expected_provider="none",
            )
            self.assertGreaterEqual(len(env["limitations"]), 1)
            combined = " ".join(str(item) for item in env["limitations"]).lower()
            external_keywords = ("email", "web", "live", "external", "smtp", "network", "offline", "cannot", "not ")
            self.assertTrue(
                any(kw in combined for kw in external_keywords),
                msg=f"Limitations lack honest external-action disclosure: {env['limitations']!r}",
            )

    @e2e_case("T1-F03-05", 1, ("F-03",), "cli", "is_simulated is strictly bool False across route/run/show")
    def test_f03_is_simulated_strictly_false_across_commands(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(ws.workspace, ws.data_dir)

            route_res = cli.run("agent", "route", "--input", "Audit Python module complexity")
            self.assertEqual(route_res.returncode, 0, msg=route_res.stderr)
            route_data = require_json(route_res)

            run_res = cli.run(
                "mission",
                "run",
                "--input",
                "Audit workspace documentation structure",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(run_res.returncode, 0, msg=run_res.stderr)
            run_data = require_json(run_res)
            run_id = _extract_run_id(run_data)

            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0, msg=show_res.stderr)
            show_data = require_json(show_res)

            for label, payload in (
                ("agent route", route_data),
                ("mission run", run_data),
                ("run show", show_data),
            ):
                env = assert_execution_envelope(payload)
                self.assertIs(env["is_simulated"], False, msg=label)
                for key, val in find_keys_recursive(payload, ("is_simulated",)):
                    self.assertIs(type(val), bool, msg=f"{label}: {key} must be bool, got {val!r}")
                    self.assertIs(val, False, msg=f"{label}: nested {key} must be False")


class TestT1LiveLLMProviders(unittest.TestCase):
    """F-04 happy paths: provider discovery, live completion, tool loop, 429 retry, and 503 retry."""

    @e2e_case("T1-F04-01", 1, ("F-04",), "cli", "providers check detects configured openai-compatible server")
    def test_f04_providers_check_detects_openai_compatible(self) -> None:
        api_key = "test-compat-key-discover-1111"
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
            res = cli.run("providers", "check")
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            data = require_json(res)
            entry = _find_provider_entry(data, "openai-compatible")
            self.assertIs(entry.get("configured"), True, msg=f"Unexpected provider entry: {entry!r}")
            for flag_key in ("healthy", "ok", "reachable", "available"):
                if flag_key in entry:
                    self.assertIs(entry[flag_key], True, msg=f"{flag_key} was false: {entry!r}")

    @e2e_case("T1-F04-02", 1, ("F-04",), "cli", "live-llm mission invokes mock /chat/completions and returns reply")
    def test_f04_live_llm_mission_hits_mock_server(self) -> None:
        api_key = "test-compat-key-live-2222"
        sentinel = "Atlas live completion sentinel 7391."
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            mock.set_default_handler(
                lambda req: {
                    "id": "chatcmpl-live-7391",
                    "object": "chat.completion",
                    "created": 1766420000,
                    "model": "atlas-mock-v2",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": sentinel},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27},
                }
            )
            cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize the current platform status.",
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
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            self.assertGreaterEqual(mock.request_count(), 1)
            chat_reqs = [
                r for r in mock.requests
                if r["method"] == "POST" and r["path"] in ("/v1/chat/completions", "/chat/completions")
            ]
            self.assertGreaterEqual(len(chat_reqs), 1)
            self.assertEqual(chat_reqs[0]["headers"].get("authorization"), f"Bearer {api_key}")
            data = require_json(res)
            assert_execution_envelope(
                data,
                expected_engine="live-llm",
                expected_provider="openai-compatible",
                expected_fallback_used=False,
            )
            self.assertIn(sentinel, json.dumps(data))

    @e2e_case("T1-F04-03", 1, ("F-04",), "cli", "live-llm tool_calls triggers tool execution and follow-up")
    def test_f04_live_llm_tool_call_loop_executes_and_follows_up(self) -> None:
        api_key = "test-compat-key-tools-3333"
        marker = "TOKEN_MARKER_8842"
        final_reply = f"Tool loop confirmed marker {marker}."
        lock = threading.Lock()
        state = {"tool_call_sent": False, "followup_seen": False, "tool_content": ""}

        def _handler(req: dict[str, Any]) -> dict[str, Any]:
            body = req.get("json") or {}
            messages = body.get("messages") or []
            tool_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
            offered = _extract_offered_tool_names(body)
            if tool_msgs:
                with lock:
                    state["followup_seen"] = True
                    state["tool_content"] = str(tool_msgs[-1].get("content", ""))
                return {
                    "id": "chatcmpl-tool-final",
                    "object": "chat.completion",
                    "model": "mock-model-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": final_reply},
                            "finish_reason": "stop",
                        }
                    ],
                }
            with lock:
                should_call = not state["tool_call_sent"]
                chosen_tool = None
                chosen_args: dict[str, Any] = {}
                if should_call:
                    for candidate in ("fs.read", "fs_read"):
                        if candidate in offered:
                            chosen_tool = candidate
                            chosen_args = {"path": "notes/marker.txt"}
                            break
                    if chosen_tool is None:
                        for candidate in ("fs.list", "fs_list"):
                            if candidate in offered:
                                chosen_tool = candidate
                                chosen_args = {"path": "notes"}
                                break
                    if chosen_tool is not None:
                        state["tool_call_sent"] = True
            if chosen_tool is not None:
                return {
                    "id": "chatcmpl-tool-call",
                    "object": "chat.completion",
                    "model": "mock-model-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_marker_1",
                                        "type": "function",
                                        "function": {
                                            "name": chosen_tool,
                                            "arguments": json.dumps(chosen_args),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
            return {
                "id": "chatcmpl-plain",
                "object": "chat.completion",
                "model": "mock-model-1",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Intermediate step completed."},
                        "finish_reason": "stop",
                    }
                ],
            }

        with TempWorkspace() as ws, MockOpenAICompatServer(default_handler=_handler) as mock:
            ws.write_text("notes/marker.txt", f"Verification payload: {marker}\n")
            cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Research and read the workspace file notes/marker.txt and report its contents.",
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
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            self.assertTrue(state["tool_call_sent"], msg="Mock server never saw a request offering fs.read/fs.list")
            self.assertTrue(state["followup_seen"], msg="Mock server never received role='tool' follow-up request")
            self.assertGreaterEqual(mock.request_count(), 2)
            self.assertTrue(
                marker in state["tool_content"] or "marker.txt" in state["tool_content"],
                msg=f"Tool result did not contain marker or filename: {state['tool_content']!r}",
            )
            data = require_json(res)
            assert_execution_envelope(
                data,
                expected_engine="live-llm",
                expected_provider="openai-compatible",
                expected_fallback_used=False,
            )
            self.assertIn(final_reply, json.dumps(data))

    @e2e_case("T1-F04-04", 1, ("F-04",), "cli", "live-llm retries once on HTTP 429 and succeeds")
    def test_f04_live_llm_retries_429_then_succeeds(self) -> None:
        api_key = "test-compat-key-429-4444"
        reply = "Recovered cleanly after transient 429."
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            mock.enqueue_status(
                429,
                {"error": {"message": "Rate limit exceeded"}},
                headers={"Retry-After": "0"},
            )
            mock.enqueue_text(reply, model="mock-retry-429")
            mock.set_default_handler(
                lambda req: {
                    "id": "chatcmpl-after-429",
                    "object": "chat.completion",
                    "model": "mock-retry-429",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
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
                "Provide a concise readiness summary.",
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
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            self.assertGreaterEqual(mock.request_count(), 2)
            data = require_json(res)
            assert_execution_envelope(
                data,
                expected_engine="live-llm",
                expected_provider="openai-compatible",
                expected_fallback_used=False,
            )
            self.assertIn(reply, json.dumps(data))

    @e2e_case("T1-F04-05", 1, ("F-04",), "cli", "live-llm retries once on HTTP 503 and succeeds")
    def test_f04_live_llm_retries_503_then_succeeds(self) -> None:
        api_key = "test-compat-key-503-5555"
        reply = "Recovered cleanly after transient 503."
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            mock.enqueue_status(
                503,
                {"error": {"message": "Upstream service temporarily unavailable"}},
            )
            mock.enqueue_text(reply, model="mock-retry-503")
            mock.set_default_handler(
                lambda req: {
                    "id": "chatcmpl-after-503",
                    "object": "chat.completion",
                    "model": "mock-retry-503",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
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
                "Provide a concise reliability summary.",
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
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            assert_no_secrets_leaked(res.stdout + res.stderr, [api_key])
            self.assertGreaterEqual(mock.request_count(), 2)
            data = require_json(res)
            assert_execution_envelope(
                data,
                expected_engine="live-llm",
                expected_provider="openai-compatible",
                expected_fallback_used=False,
            )
            self.assertIn(reply, json.dumps(data))


class TestT1StrictFailAndFallback(unittest.TestCase):
    """F-05 happy paths: offline deterministic, strict live pass/fail, and labeled auto fallback."""

    @e2e_case("T1-F05-01", 1, ("F-05",), "cli", "local-deterministic runs offline with no fallback")
    def test_f05_local_deterministic_offline_no_fallback(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "List milestones for launching an internal handbook.",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            env = assert_execution_envelope(
                require_json(res),
                expected_engine="local-deterministic",
                expected_provider="none",
                expected_fallback_used=False,
            )
            self.assertIsNone(env["fallback_reason"])

    @e2e_case("T1-F05-02", 1, ("F-05",), "cli", "Strict live-llm succeeds when mock provider responds 200")
    def test_f05_strict_live_llm_succeeds_on_200(self) -> None:
        api_key = "test-strict-ok-key-6666"
        sentinel = "Strict mode live provider verified 6666."
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            mock.set_default_handler(
                lambda req: {
                    "id": "chatcmpl-strict-ok",
                    "object": "chat.completion",
                    "model": "mock-strict-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": sentinel},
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
                "Summarize launch readiness checks.",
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
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertGreaterEqual(mock.request_count(), 1)
            data = require_json(res)
            env = assert_execution_envelope(
                data,
                expected_engine="live-llm",
                expected_provider="openai-compatible",
                expected_fallback_used=False,
            )
            self.assertIsNone(env["fallback_reason"])
            self.assertIn(sentinel, json.dumps(data))

    @e2e_case("T1-F05-03", 1, ("F-05",), "cli", "Strict live-llm fails exit 1 when no provider configured")
    def test_f05_strict_live_llm_fails_without_provider_config(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize launch readiness checks.",
                "--mode",
                "team",
                "--engine",
                "live-llm",
                "--strict-provider",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 1, msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
            combined = (res.stdout + "\n" + res.stderr).lower()
            self.assertTrue(
                any(tok in combined for tok in ("provider", "configured", "api key", "key", "live-llm", "credential")),
                msg=f"Error output lacks configuration diagnostic: {combined[:400]!r}",
            )
            self.assertNotIn('"execution_engine": "local-deterministic"', res.stdout)

    @e2e_case("T1-F05-04", 1, ("F-05",), "cli", "Auto engine falls back with labeled reason on mock 500")
    def test_f05_auto_engine_labeled_fallback_on_failing_mock(self) -> None:
        api_key = "test-auto-fallback-key-7777"
        with TempWorkspace() as ws, MockOpenAICompatServer() as mock:
            mock.set_default_handler(
                lambda req: (500, {"error": {"message": "Upstream outage during auto mode"}})
            )
            cli = CLIClient(ws.workspace, ws.data_dir, env_extra=mock.env_vars(api_key))
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Prepare a quick engineering status overview.",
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
            data = require_json(res)
            env = assert_execution_envelope(
                data,
                expected_engine="local-deterministic",
                expected_provider="none",
                expected_fallback_used=True,
            )
            reason = (env["fallback_reason"] or "").strip().lower()
            self.assertTrue(reason)
            self.assertTrue(
                any(tok in reason for tok in ("500", "error", "fail", "outage", "upstream", "provider", "unavailable")),
                msg=f"fallback_reason lacks diagnostic cause: {env['fallback_reason']!r}",
            )

    @e2e_case("T1-F05-05", 1, ("F-05",), "cli", "Auto engine with no keys runs explicitly labeled deterministic")
    def test_f05_auto_engine_without_keys_runs_labeled_deterministic(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(ws.workspace, ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Outline onboarding steps for a new engineer.",
                "--mode",
                "plan",
                "--engine",
                "auto",
            )
            _assert_no_traceback(res)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            env = assert_execution_envelope(
                require_json(res),
                expected_engine="local-deterministic",
                expected_provider="none",
            )
            self.assertTrue(env["model"].strip())
            self.assertIs(env["is_simulated"], False)
            self.assertEqual(env["output_language"], "en")
