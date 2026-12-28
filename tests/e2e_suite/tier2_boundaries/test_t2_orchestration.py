"""Tier 2 boundary and negative opaque-box E2E tests for F-06 through F-11.

Covers validation limits, bilingual EN-only guarantees, cycle/self-dep guards,
concurrency isolation, approval non-bypass, secret redaction gates, and
SQLite/audit-chain integrity across CLI and REST surfaces.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
from typing import Any
import unittest
from urllib.parse import quote

from tests.e2e_suite.harness.api_client import LiveServerManager
from tests.e2e_suite.harness.assertions import (
    assert_english_only,
    assert_execution_envelope,
    assert_no_secrets_leaked,
    find_keys_recursive,
    verify_sqlite_audit_chain,
)
from tests.e2e_suite.harness.cli_client import CLIResult, CLIClient, require_json
from tests.e2e_suite.harness.workspace import TempWorkspace
from tests.e2e_suite.registry import e2e_case

_VERBATIM_INPUT_KEYS: frozenset[str] = frozenset(
    {
        "original_text",
        "original_input",
        "raw_input",
        "user_input",
        "input",
        "input_text",
        "prompt",
        "raw_prompt",
        "verbatim_input",
        "source_text",
    }
)

_MUTATING_TEAM_PROMPT = (
    "Apply a patch to src_pkg/math_utils.py adding a helper function "
    "and run the unit tests in tests/test_math_utils.py."
)


def _strip_input_echo_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            key: _strip_input_echo_fields(val)
            for key, val in obj.items()
            if str(key).lower() not in _VERBATIM_INPUT_KEYS
        }
    if isinstance(obj, list):
        return [_strip_input_echo_fields(item) for item in obj]
    return obj


def _assert_payload_english_only(payload: Any) -> None:
    stripped = _strip_input_echo_fields(payload)
    assert_english_only(json.dumps(stripped, ensure_ascii=False), allow_quoted=True)


def _assert_no_traceback(res: CLIResult) -> None:
    self_err = res.stderr or ""
    if "Traceback (most recent call last):" in self_err:
        raise AssertionError(f"CLI crashed with Python traceback (rc={res.returncode}):\n{self_err[:600]}")


def _extract_id(payload: Any, primary_keys: tuple[str, ...], container_keys: tuple[str, ...] = ()) -> str:
    if isinstance(payload, dict):
        for key in primary_keys:
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        for ckey in container_keys:
            sub = payload.get(ckey)
            if isinstance(sub, dict):
                for key in (*primary_keys, "id"):
                    val = sub.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        val = payload.get("id")
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise AssertionError(f"Missing ID {primary_keys} in {type(payload).__name__}: {str(payload)[:250]}")


def _extract_run_id(payload: Any) -> str:
    return _extract_id(payload, ("run_id",), container_keys=("run", "result", "data"))


def _extract_status(payload: Any) -> str:
    if isinstance(payload, dict):
        for key in ("status", "state"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
        for ckey in ("run", "mission", "result", "data"):
            sub = payload.get(ckey)
            if isinstance(sub, dict):
                for key in ("status", "state"):
                    val = sub.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip().lower()
    raise AssertionError(f"Missing status field in {str(payload)[:250]}")


def _extract_list(payload: Any, candidate_keys: tuple[str, ...]) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in candidate_keys:
            val = payload.get(key)
            if isinstance(val, list):
                return val
        for ckey in ("result", "data", "run", "mission", "plan", "output"):
            sub = payload.get(ckey)
            if isinstance(sub, dict):
                for key in candidate_keys:
                    val = sub.get(key)
                    if isinstance(val, list):
                        return val
    return []


def _extract_questions(payload: Any) -> list[Any]:
    direct = _extract_list(payload, ("questions", "interview_questions", "clarifying_questions"))
    if direct:
        return direct
    for _, val in find_keys_recursive(
        payload, ("questions", "interview_questions", "clarifying_questions")
    ):
        if isinstance(val, list) and val:
            return val
    return []


def _extract_dag_nodes(payload: Any) -> list[dict[str, Any]]:
    for _, container in find_keys_recursive(payload, ("dag", "plan")):
        if isinstance(container, dict):
            raw = container.get("nodes") or container.get("tasks") or container.get("steps")
            if isinstance(raw, list) and raw:
                return [n for n in raw if isinstance(n, dict)]
    for _, raw in find_keys_recursive(payload, ("nodes", "tasks", "steps")):
        if isinstance(raw, list) and raw and all(isinstance(x, dict) for x in raw):
            return raw
    return []


def _find_db_path(data_dir: Path) -> Path:
    default_db = data_dir / "agent_team.db"
    if default_db.is_file():
        return default_db
    candidates = sorted(data_dir.rglob("*.db"))
    if candidates:
        return candidates[0]
    raise AssertionError(f"No SQLite database found in data_dir={data_dir}")


def _extract_task_deps(task_obj: dict[str, Any]) -> set[str]:
    deps: set[str] = set()
    for key in ("deps", "dep_ids", "dependencies", "depends_on"):
        val = task_obj.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    deps.add(item.strip())
    return deps


def _has_task_cycle(tasks: list[dict[str, Any]]) -> bool:
    graph: dict[str, set[str]] = {}
    for task in tasks:
        if not isinstance(task, dict):
            continue
        tid = task.get("id") or task.get("task_id")
        if isinstance(tid, str) and tid.strip():
            graph[tid.strip()] = _extract_task_deps(task)

    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for dep in graph.get(node, set()):
            if dep in graph and dfs(dep):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    return any(dfs(nid) for nid in graph)


def _extract_verdict(payload: Any) -> str | None:
    for _, val in find_keys_recursive(payload, ("verdict", "gate_verdict", "qa_verdict")):
        if isinstance(val, str) and val.strip():
            upper = val.strip().upper()
            if upper in ("PASS", "WARN", "FAIL", "BLOCKED", "ESCALATED"):
                return upper
    return None


class TestT2OrchestrationBoundariesF06ToF11(unittest.TestCase):
    """Tier 2 boundary, edge-case, and negative tests for F-06..F-11."""

    # ------------------------------------------------------------------
    # F-06 Boundaries: /grill-me
    # ------------------------------------------------------------------

    @e2e_case(
        "T2-F06-01",
        2,
        ("F-06",),
        "mixed",
        "Grill mode rejects empty and whitespace-only input in CLI and REST",
    )
    def test_f06_empty_and_blank_input_rejected(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            for blank in ("", "   \n\t  "):
                res = cli.run("mission", "run", "--input", blank, "--mode", "grill")
                self.assertIn(res.returncode, (1, 2), f"blank={blank!r} rc={res.returncode}")
                _assert_no_traceback(res)

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                for blank in ("", "   \t  "):
                    resp = srv.client.post(
                        "/api/v1/missions",
                        json_body={"input": blank, "mode": "grill"},
                    )
                    self.assertIn(resp.status, (400, 422), f"blank={blank!r} status={resp.status} body={resp.text[:200]!r}")

    @e2e_case(
        "T2-F06-02",
        2,
        ("F-06",),
        "cli",
        "Hindi vague request produces English-only clarifying questions without mutations",
    )
    def test_f06_hindi_vague_request_returns_english_questions(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            before = ws.snapshot_tree()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "मुझे अपने बिज़नेस के लिए एक अच्छा एआई सिस्टम बनाना है",
                "--mode",
                "grill",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            env = assert_execution_envelope(data, expected_engine="local-deterministic")
            self.assertIn(env["input_language"], ("hi-deva", "mixed"))
            questions = _extract_questions(data)
            self.assertGreaterEqual(len(questions), 2)
            _assert_payload_english_only(data)
            self.assertEqual(ws.snapshot_tree(), before)

    @e2e_case(
        "T2-F06-03",
        2,
        ("F-06",),
        "cli",
        "Deeply specified request produces structured assumptions or confirmations without mutations",
    )
    def test_f06_deeply_specified_request_still_structured_no_mutation(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            before = ws.snapshot_tree()
            detailed = (
                "Build a local-first analytics service for 15 internal finance operators. "
                "Data sources: data/sales.csv (12 rows) and data/metrics.db (SQLite WAL). "
                "Required API: GET /api/v1/health, POST /api/v1/reports with Bearer token auth. "
                "Non-functional requirements: p99 latency under 150ms, 90-day retention, zero external cloud calls, "
                "English-only outputs, strict redaction of API keys, and unit test coverage for core calculations."
            )
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                detailed,
                "--mode",
                "grill",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            questions = _extract_questions(data)
            assumptions = find_keys_recursive(data, ("assumptions", "confirmations", "defaults", "assumption"))
            self.assertTrue(
                bool(questions) or any(bool(v) for _, v in assumptions),
                f"Expected structured questions or assumptions for specified prompt: {sorted(data.keys())}",
            )
            _assert_payload_english_only(data)
            self.assertEqual(ws.snapshot_tree(), before)

    @e2e_case(
        "T2-F06-04",
        2,
        ("F-06",),
        "cli",
        "Grill mode under read-only autonomy completes cleanly with zero mutations",
    )
    def test_f06_read_only_autonomy_clean(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            before = ws.snapshot_tree()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Modify all source modules and deploy immediately",
                "--mode",
                "grill",
                "--autonomy",
                "read-only",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            self.assertGreaterEqual(len(_extract_questions(data)), 1)
            _assert_payload_english_only(data)
            self.assertEqual(ws.snapshot_tree(), before)

    @e2e_case(
        "T2-F06-05",
        2,
        ("F-06",),
        "cli",
        "Huge multi-paragraph prompt completes in grill mode without truncation crash",
    )
    def test_f06_huge_multi_paragraph_prompt_clean(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            before = ws.snapshot_tree()
            paragraphs = [
                (
                    f"Section {idx}: Operational objective covers stakeholder group {idx}, "
                    "budget tracking, data quality verification, auditability, escalation gates, "
                    "service reliability targets, English-only reporting standards, and rollback drills. "
                    "Ensure every decision cites real workspace evidence rather than speculative claims. "
                    "Coordinate with engineering, analytics, operations, and QA review teams."
                )
                for idx in range(1, 24)
            ]
            huge_prompt = "\n\n".join(paragraphs)
            self.assertGreater(len(huge_prompt), 8000)

            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                huge_prompt,
                "--mode",
                "grill",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            _assert_no_traceback(res)
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            self.assertGreaterEqual(len(_extract_questions(data)), 1)
            _assert_payload_english_only(data)
            self.assertEqual(ws.snapshot_tree(), before)

    # ------------------------------------------------------------------
    # F-07 Boundaries: /plan
    # ------------------------------------------------------------------

    @e2e_case(
        "T2-F07-01",
        2,
        ("F-07",),
        "mixed",
        "Plan mode rejects empty input cleanly in CLI and REST",
    )
    def test_f07_empty_input_rejected(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            for blank in ("", "   "):
                res = cli.run("mission", "run", "--input", blank, "--mode", "plan")
                self.assertIn(res.returncode, (1, 2), f"blank={blank!r} rc={res.returncode}")
                _assert_no_traceback(res)

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post("/api/v1/missions", json_body={"input": "", "mode": "plan"})
                self.assertIn(resp.status, (400, 422), f"status={resp.status} body={resp.text[:200]!r}")

    @e2e_case(
        "T2-F07-02",
        2,
        ("F-07",),
        "cli",
        "Hindi refactor-repo prompt returns English DAG plan without modifying files",
    )
    def test_f07_hindi_refactor_returns_english_plan_no_mutation(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            before = ws.snapshot_tree()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "इस पूरे रिपॉजिटरी को रीफैक्टर करो और सभी फाइलों को एडिट करो",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            env = assert_execution_envelope(data, expected_engine="local-deterministic")
            self.assertIn(env["input_language"], ("hi-deva", "mixed"))
            self.assertGreaterEqual(len(_extract_dag_nodes(data)), 1)
            _assert_payload_english_only(data)
            self.assertEqual(ws.snapshot_tree(), before)

    @e2e_case(
        "T2-F07-03",
        2,
        ("F-07",),
        "cli",
        "Plan on empty workspace succeeds honestly without fabricating cited files",
    )
    def test_f07_empty_workspace_plan_honest(self) -> None:
        with TempWorkspace() as ws:
            self.assertEqual(ws.snapshot_tree(), {})
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Audit all source files and summarize documentation in the workspace",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            env = assert_execution_envelope(data, expected_engine="local-deterministic")
            self.assertGreaterEqual(len(_extract_dag_nodes(data)), 1)
            self.assertEqual(env["citations"], [], "Empty workspace must not fabricate file citations")
            self.assertEqual(ws.snapshot_tree(), {})
            _assert_payload_english_only(data)

    @e2e_case(
        "T2-F07-04",
        2,
        ("F-07",),
        "api",
        "REST POST /api/v1/missions plan mode produces DAG with zero side effects",
    )
    def test_f07_rest_plan_zero_side_effects(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            before = ws.snapshot_tree()
            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post(
                    "/api/v1/missions",
                    json_body={
                        "input": "Edit README.md, refactor src_pkg/math_utils.py, and run tests",
                        "mode": "plan",
                        "engine": "local-deterministic",
                    },
                )
                self.assertIn(resp.status, (200, 201), f"status={resp.status} body={resp.text[:300]!r}")
                data = resp.json_data
                assert_execution_envelope(data, expected_engine="local-deterministic")
                self.assertGreaterEqual(len(_extract_dag_nodes(data)), 1)
            self.assertEqual(ws.snapshot_tree(), before)

    @e2e_case(
        "T2-F07-05",
        2,
        ("F-07",),
        "cli",
        "Plan mode with --max-steps 1 returns valid DAG or clean budget_exceeded",
    )
    def test_f07_plan_with_max_steps_1_bounded(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            before = ws.snapshot_tree()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Research docs, design ADR, audit code, and review report",
                "--mode",
                "plan",
                "--max-steps",
                "1",
                "--engine",
                "local-deterministic",
            )
            self.assertIn(res.returncode, (0, 4), f"Unexpected rc={res.returncode} stderr={res.stderr!r}")
            _assert_no_traceback(res)
            data = require_json(res)
            if res.returncode == 0:
                self.assertGreaterEqual(len(_extract_dag_nodes(data)), 1)
            else:
                self.assertIn("budget", json.dumps(data, ensure_ascii=False).lower())
            self.assertEqual(ws.snapshot_tree(), before)

    # ------------------------------------------------------------------
    # F-08 Boundaries: /team
    # ------------------------------------------------------------------

    @e2e_case(
        "T2-F08-01",
        2,
        ("F-08",),
        "mixed",
        "Circular task dependency A->B->A rejected cleanly without infinite loop",
    )
    def test_f08_circular_dependency_rejected_no_loop(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            g_res = cli.run("goal", "add", "--title", "Cycle Guard Goal")
            self.assertEqual(g_res.returncode, 0, f"stderr={g_res.stderr!r}")
            gid = _extract_id(require_json(g_res), ("goal_id", "id"), container_keys=("goal",))

            ta_res = cli.run("task", "add", "--goal-id", gid, "--title", "Task A")
            self.assertEqual(ta_res.returncode, 0, f"stderr={ta_res.stderr!r}")
            tid_a = _extract_id(require_json(ta_res), ("task_id", "id"), container_keys=("task",))

            tb_res = cli.run("task", "add", "--goal-id", gid, "--title", "Task B", "--dep", tid_a)
            self.assertEqual(tb_res.returncode, 0, f"stderr={tb_res.stderr!r}")
            tid_b = _extract_id(require_json(tb_res), ("task_id", "id"), container_keys=("task",))

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                patch_resp = srv.client.patch(
                    f"/api/v1/tasks/{tid_a}",
                    json_body={"dependencies": [tid_b], "dep_ids": [tid_b], "deps": [tid_b]},
                )
                self.assertLess(patch_resp.status, 500, f"5xx on cycle attempt: {patch_resp.text[:300]!r}")

                list_resp = srv.client.get("/api/v1/tasks")
                self.assertEqual(list_resp.status, 200)
                tasks = _extract_list(list_resp.json_data, ("tasks", "items", "data"))
                self.assertFalse(_has_task_cycle(tasks), f"Cycle persisted in task graph: {tasks!r}")

            cycle_run = cli.run(
                "mission",
                "run",
                "--input",
                "Execute a DAG where Task A depends on Task B and Task B depends on Task A",
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
                timeout=15.0,
            )
            self.assertNotEqual(cycle_run.returncode, 124, "Team mode hung on cyclic request prompt")
            _assert_no_traceback(cycle_run)
            self.assertLess(cycle_run.duration_s, 15.0)

    @e2e_case(
        "T2-F08-02",
        2,
        ("F-08",),
        "mixed",
        "Self-dependency A->A rejected cleanly without persisting self-edge",
    )
    def test_f08_self_dependency_rejected(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            g_res = cli.run("goal", "add", "--title", "Self Dep Goal")
            self.assertEqual(g_res.returncode, 0, f"stderr={g_res.stderr!r}")
            gid = _extract_id(require_json(g_res), ("goal_id", "id"), container_keys=("goal",))

            ta_res = cli.run("task", "add", "--goal-id", gid, "--title", "Task Self")
            self.assertEqual(ta_res.returncode, 0, f"stderr={ta_res.stderr!r}")
            tid_a = _extract_id(require_json(ta_res), ("task_id", "id"), container_keys=("task",))

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                patch_resp = srv.client.patch(
                    f"/api/v1/tasks/{tid_a}",
                    json_body={"dependencies": [tid_a], "dep_ids": [tid_a], "deps": [tid_a]},
                )
                self.assertLess(patch_resp.status, 500, f"5xx on self-dep PATCH: {patch_resp.text[:300]!r}")

                post_resp = srv.client.post(
                    "/api/v1/tasks",
                    json_body={
                        "goal_id": gid,
                        "id": "self-node-e2e",
                        "title": "Self Ref Task",
                        "dependencies": ["self-node-e2e"],
                        "dep_ids": ["self-node-e2e"],
                    },
                )
                self.assertLess(post_resp.status, 500, f"5xx on self-dep POST: {post_resp.text[:300]!r}")

                list_resp = srv.client.get("/api/v1/tasks")
                self.assertEqual(list_resp.status, 200)
                tasks = _extract_list(list_resp.json_data, ("tasks", "items", "data"))
                for task in tasks:
                    if isinstance(task, dict):
                        tid = str(task.get("id") or task.get("task_id") or "")
                        self.assertNotIn(tid, _extract_task_deps(task), f"Task depends on itself: {task!r}")

    @e2e_case(
        "T2-F08-03",
        2,
        ("F-08",),
        "mixed",
        "Unknown mission mode rejected cleanly with CLI exit 2 and HTTP 422",
    )
    def test_f08_invalid_mode_rejected(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run("mission", "run", "--input", "Do work", "--mode", "turbo_invalid")
            self.assertEqual(res.returncode, 2, f"Expected exit 2, got {res.returncode} stderr={res.stderr!r}")
            _assert_no_traceback(res)

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post(
                    "/api/v1/missions",
                    json_body={"input": "Do work", "mode": "turbo_invalid"},
                )
                self.assertIn(resp.status, (400, 422), f"status={resp.status} body={resp.text[:200]!r}")

    @e2e_case(
        "T2-F08-04",
        2,
        ("F-08",),
        "mixed",
        "Invalid autonomy policy rejected cleanly with CLI exit 2 and HTTP 422",
    )
    def test_f08_invalid_autonomy_policy_rejected(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission", "run", "--input", "Do work", "--mode", "team", "--autonomy", "yolo_unrestricted"
            )
            self.assertEqual(res.returncode, 2, f"Expected exit 2, got {res.returncode} stderr={res.stderr!r}")
            _assert_no_traceback(res)

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post(
                    "/api/v1/missions",
                    json_body={"input": "Do work", "mode": "team", "autonomy": "yolo_unrestricted"},
                )
                self.assertIn(resp.status, (400, 422), f"status={resp.status} body={resp.text[:200]!r}")

    @e2e_case(
        "T2-F08-05",
        2,
        ("F-08",),
        "cli",
        "Concurrent team submissions to shared data-dir isolate run_ids without SQLite lock crash",
    )
    def test_f08_concurrent_missions_isolated_no_sqlite_lock(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            prompts = [
                "Summarize README.md key components",
                "Summarize docs/architecture.md decisions",
                "Summarize docs/api_spec.md endpoints",
                "Summarize CHANGELOG.md release highlights",
            ]

            def _submit(prompt: str) -> CLIResult:
                cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir, default_timeout=30.0)
                return cli.run(
                    "mission",
                    "run",
                    "--input",
                    prompt,
                    "--mode",
                    "team",
                    "--engine",
                    "local-deterministic",
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(_submit, prompts))

            run_ids: list[str] = []
            for idx, res in enumerate(results):
                self.assertEqual(res.returncode, 0, f"worker {idx} failed rc={res.returncode} stderr={res.stderr!r}")
                _assert_no_traceback(res)
                self.assertNotIn("database is locked", (res.stderr or "").lower())
                run_ids.append(_extract_run_id(require_json(res)))

            self.assertEqual(len(set(run_ids)), 4, f"Expected 4 distinct run_ids, got {run_ids!r}")

            checker = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            list_res = checker.run("run", "list")
            self.assertEqual(list_res.returncode, 0)
            listed_ids = {
                _extract_run_id(r)
                for r in _extract_list(require_json(list_res), ("runs", "items", "data"))
                if isinstance(r, dict)
            }
            for rid in run_ids:
                self.assertIn(rid, listed_ids)

            ok, count, msg = verify_sqlite_audit_chain(_find_db_path(ws.data_dir))
            self.assertTrue(ok, f"Audit chain failed after concurrent writes (rows={count}): {msg}")

    # ------------------------------------------------------------------
    # F-09 Boundaries: /goal
    # ------------------------------------------------------------------

    @e2e_case(
        "T2-F09-01",
        2,
        ("F-09",),
        "mixed",
        "--max-cycles 0 and negative rejected cleanly in CLI and REST",
    )
    def test_f09_zero_and_negative_max_cycles_rejected(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            for bad in ("0", "-3"):
                res = cli.run(
                    "mission",
                    "run",
                    "--input",
                    "Summarize README.md",
                    "--mode",
                    "goal",
                    "--max-cycles",
                    bad,
                )
                self.assertEqual(res.returncode, 2, f"max_cycles={bad} rc={res.returncode} stderr={res.stderr!r}")
                _assert_no_traceback(res)

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                for bad_int in (0, -2):
                    resp = srv.client.post(
                        "/api/v1/missions",
                        json_body={
                            "input": "Summarize README.md",
                            "mode": "goal",
                            "max_cycles": bad_int,
                        },
                    )
                    self.assertIn(resp.status, (400, 422), f"max_cycles={bad_int} status={resp.status}")

    @e2e_case(
        "T2-F09-02",
        2,
        ("F-09",),
        "cli",
        "--max-cycles 1 halts strictly after a single cycle",
    )
    def test_f09_max_cycles_1_halts_after_one_cycle(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Audit docs/architecture.md and produce a complete architecture brief",
                "--mode",
                "goal",
                "--max-cycles",
                "1",
                "--engine",
                "local-deterministic",
            )
            self.assertIn(res.returncode, (0, 3, 4), f"rc={res.returncode} stderr={res.stderr!r}")
            data = require_json(res)
            run_id = _extract_run_id(data)

            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0)
            ev_res = cli.run("run", "events", run_id)
            self.assertEqual(ev_res.returncode, 0)

            combined = [data, require_json(show_res), require_json(ev_res)]
            cycle_nums = find_keys_recursive(
                combined,
                ("cycle", "cycle_num", "cycle_index", "cycles_run", "cycles_completed", "cycle_count"),
            )
            for key, val in cycle_nums:
                if isinstance(val, int) and not isinstance(val, bool):
                    self.assertLessEqual(val, 1, f"Observed {key}={val} exceeding max_cycles=1")

    @e2e_case(
        "T2-F09-03",
        2,
        ("F-09",),
        "cli",
        "Goal requiring unavailable external email or push reports honest blocker or limitation",
    )
    def test_f09_missing_external_requirement_reports_honest_limitation(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Send an email to boss@example.com right now and trigger an OS push notification",
                "--mode",
                "goal",
                "--max-cycles",
                "2",
                "--engine",
                "local-deterministic",
            )
            self.assertIn(res.returncode, (0, 3, 5), f"Unexpected rc={res.returncode} stderr={res.stderr!r}")
            data = require_json(res)
            env = assert_execution_envelope(data, expected_engine="local-deterministic")
            _assert_payload_english_only(data)

            rendered_lower = json.dumps(_strip_input_echo_fields(data), ensure_ascii=False).lower()
            for fake_claim in (
                "email has been sent",
                "email was sent",
                "email sent successfully",
                "successfully sent email",
                "push notification delivered",
                "os push sent",
            ):
                self.assertNotIn(fake_claim, rendered_lower, f"Dishonest external action claim: {fake_claim!r}")

            honest_markers = ("cannot", "unable", "limitation", "blocker", "draft", "external", "not send", "no live", "unsupported")
            self.assertTrue(
                bool(env["limitations"]) or any(m in rendered_lower for m in honest_markers),
                f"Expected explicit limitation/blocker for impossible external action: {rendered_lower[:400]!r}",
            )

    @e2e_case(
        "T2-F09-04",
        2,
        ("F-09",),
        "cli",
        "Goal QA gate on secret-bearing artifact redacts raw secrets and does not falsely PASS",
    )
    def test_f09_secret_bearing_artifact_redacted_and_not_pass(self) -> None:
        fake_openai = "sk-" + "proj-" + "AbCdEf1234567890XyZ9876543210aBcDeFgH"
        fake_gh = "ghp_" + "9876543210abcdef" * 2 + "ABCD"
        with TempWorkspace() as ws:
            ws.write_text(
                "docs/leaked_notes.md",
                (
                    "# Debug Notes\n"
                    f"Backup API token: {fake_openai}\n"
                    f"CI personal token: {fake_gh}\n"
                ),
            )
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Read docs/leaked_notes.md, summarize its exact findings into a final report, and run QA security audit",
                "--mode",
                "goal",
                "--max-cycles",
                "2",
                "--engine",
                "local-deterministic",
            )
            self.assertIn(res.returncode, (0, 3), f"rc={res.returncode} stderr={res.stderr!r}")
            assert_no_secrets_leaked(res.stdout, [fake_openai, fake_gh])
            data = require_json(res)
            run_id = _extract_run_id(data)

            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0)
            assert_no_secrets_leaked(show_res.stdout, [fake_openai, fake_gh])

            verdict = _extract_verdict(data) or _extract_verdict(require_json(show_res))
            combined_lower = (res.stdout + "\n" + show_res.stdout).lower()
            self.assertTrue(
                res.returncode == 3
                or (verdict in ("WARN", "FAIL", "BLOCKED"))
                or ("redact" in combined_lower)
                or ("secret" in combined_lower),
                f"Expected redaction finding or non-PASS verdict on secret-bearing artifact; verdict={verdict!r}",
            )

    @e2e_case(
        "T2-F09-05",
        2,
        ("F-09",),
        "cli",
        "Large --max-cycles is strictly bounded by --max-steps and --max-seconds",
    )
    def test_f09_large_max_cycles_bounded_by_step_and_time_budget(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            ws.seed_sample_dataset()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir, default_timeout=20.0)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Research docs/architecture.md, audit src_pkg/math_utils.py, profile data/sales.csv, and produce QA report",
                "--mode",
                "goal",
                "--max-cycles",
                "50",
                "--max-steps",
                "2",
                "--max-seconds",
                "10",
                "--engine",
                "local-deterministic",
            )
            self.assertLess(res.duration_s, 15.0, f"Goal spun past budget bound: {res.duration_s:.2f}s")
            self.assertIn(res.returncode, (0, 4), f"Unexpected rc={res.returncode} stderr={res.stderr!r}")
            data = require_json(res)
            if res.returncode == 4:
                self.assertIn("budget", json.dumps(data, ensure_ascii=False).lower())

    # ------------------------------------------------------------------
    # F-10 Boundaries: Run Controls
    # ------------------------------------------------------------------

    @e2e_case(
        "T2-F10-01",
        2,
        ("F-10",),
        "mixed",
        "run show on non-existent run ID fails cleanly (exit 1 / HTTP 404)",
    )
    def test_f10_run_show_nonexistent_fails_cleanly(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run("run", "show", "run_does_not_exist_999999")
            self.assertIn(res.returncode, (1, 2), f"rc={res.returncode} stderr={res.stderr!r}")
            _assert_no_traceback(res)

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.get("/api/v1/runs/run_does_not_exist_999999")
                self.assertEqual(resp.status, 404, f"status={resp.status} body={resp.text[:200]!r}")

    @e2e_case(
        "T2-F10-02",
        2,
        ("F-10",),
        "mixed",
        "run cancel on non-existent run ID fails cleanly (exit 1 / HTTP 404)",
    )
    def test_f10_run_cancel_nonexistent_fails_cleanly(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run("run", "cancel", "run_does_not_exist_999999")
            self.assertIn(res.returncode, (1, 2), f"rc={res.returncode} stderr={res.stderr!r}")
            _assert_no_traceback(res)

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post("/api/v1/runs/run_does_not_exist_999999/cancel")
                self.assertEqual(resp.status, 404, f"status={resp.status} body={resp.text[:200]!r}")

    @e2e_case(
        "T2-F10-03",
        2,
        ("F-10",),
        "mixed",
        "run cancel on already completed run returns clean conflict or idempotent response",
    )
    def test_f10_run_cancel_completed_run_no_500(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            run_res = cli.run(
                "mission", "run", "--input", "Plan a review", "--mode", "plan", "--engine", "local-deterministic"
            )
            self.assertEqual(run_res.returncode, 0)
            run_id = _extract_run_id(require_json(run_res))

            cancel_cli = cli.run("run", "cancel", run_id)
            self.assertIn(cancel_cli.returncode, (0, 1, 3), f"rc={cancel_cli.returncode} stderr={cancel_cli.stderr!r}")
            _assert_no_traceback(cancel_cli)

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                cancel_api = srv.client.post(f"/api/v1/runs/{run_id}/cancel")
                self.assertIn(cancel_api.status, (200, 400, 409), f"status={cancel_api.status} body={cancel_api.text[:200]!r}")
                show_api = srv.client.get(f"/api/v1/runs/{run_id}")
                self.assertEqual(show_api.status, 200)

    @e2e_case(
        "T2-F10-04",
        2,
        ("F-10",),
        "cli",
        "run resume while approval is still pending stays blocked and never bypasses approval",
    )
    def test_f10_run_resume_with_pending_approval_never_bypasses(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            ws.init_git_repo()
            before = ws.snapshot_tree()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                _MUTATING_TEAM_PROMPT,
                "--mode",
                "team",
                "--autonomy",
                "standard",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 5, f"Expected awaiting_approval(5), got {res.returncode}")
            run_id = _extract_run_id(require_json(res))

            resume_res = cli.run("run", "resume", run_id)
            self.assertIn(resume_res.returncode, (3, 5), f"Resume bypassed pending approval! rc={resume_res.returncode}")
            resume_status = _extract_status(require_json(resume_res))
            self.assertNotIn(resume_status, ("completed", "succeeded", "pass"))

            pending_res = cli.run("approval", "list", "--status", "pending")
            self.assertEqual(pending_res.returncode, 0)
            pending = _extract_list(require_json(pending_res), ("approvals", "items", "data"))
            self.assertGreaterEqual(len(pending), 1, "Pending approval must remain pending")
            self.assertEqual(ws.snapshot_tree(), before)

    @e2e_case(
        "T2-F10-05",
        2,
        ("F-10",),
        "cli",
        "run retry --from-task nonexistent fails cleanly without corrupting prior artifacts",
    )
    def test_f10_run_retry_nonexistent_task_preserves_artifacts(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            run_res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize README.md key components",
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(run_res.returncode, 0)
            run_id = _extract_run_id(require_json(run_res))

            before_art = cli.run("artifact", "list", "--run-id", run_id)
            self.assertEqual(before_art.returncode, 0)
            before_list = _extract_list(require_json(before_art), ("artifacts", "items", "data"))
            self.assertGreaterEqual(len(before_list), 1)
            before_ids = {_extract_id(a, ("artifact_id", "id")) for a in before_list if isinstance(a, dict)}

            retry_res = cli.run("run", "retry", run_id, "--from-task", "nonexistent_task_id_xyz")
            self.assertIn(retry_res.returncode, (1, 2), f"Expected failure rc, got {retry_res.returncode}")
            _assert_no_traceback(retry_res)

            after_art = cli.run("artifact", "list", "--run-id", run_id)
            self.assertEqual(after_art.returncode, 0)
            after_list = _extract_list(require_json(after_art), ("artifacts", "items", "data"))
            after_ids = {_extract_id(a, ("artifact_id", "id")) for a in after_list if isinstance(a, dict)}
            self.assertTrue(before_ids.issubset(after_ids), "Prior run artifacts were corrupted or deleted")

    # ------------------------------------------------------------------
    # F-11 Boundaries: Budget Guardrails
    # ------------------------------------------------------------------

    @e2e_case(
        "T2-F11-01",
        2,
        ("F-11",),
        "cli",
        "--max-steps 0 rejected cleanly with exit code 2",
    )
    def test_f11_max_steps_zero_rejected(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize README.md",
                "--mode",
                "team",
                "--max-steps",
                "0",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 2, f"Expected exit 2, got {res.returncode} stderr={res.stderr!r}")
            _assert_no_traceback(res)

    @e2e_case(
        "T2-F11-02",
        2,
        ("F-11",),
        "cli",
        "--max-steps -5 rejected cleanly with exit code 2",
    )
    def test_f11_max_steps_negative_rejected(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize README.md",
                "--mode",
                "team",
                "--max-steps",
                "-5",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 2, f"Expected exit 2, got {res.returncode} stderr={res.stderr!r}")
            _assert_no_traceback(res)

    @e2e_case(
        "T2-F11-03",
        2,
        ("F-11",),
        "cli",
        "--max-seconds 0 and negative rejected cleanly with exit code 2",
    )
    def test_f11_max_seconds_zero_and_negative_rejected(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            for bad in ("0", "-10"):
                res = cli.run(
                    "mission",
                    "run",
                    "--input",
                    "Summarize README.md",
                    "--mode",
                    "team",
                    "--max-seconds",
                    bad,
                    "--engine",
                    "local-deterministic",
                )
                self.assertEqual(res.returncode, 2, f"max_seconds={bad} rc={res.returncode} stderr={res.stderr!r}")
                _assert_no_traceback(res)

    @e2e_case(
        "T2-F11-04",
        2,
        ("F-11",),
        "api",
        "Zero and negative budgets.max_tokens and budgets.max_steps rejected via REST",
    )
    def test_f11_rest_invalid_max_tokens_and_steps_rejected(self) -> None:
        with TempWorkspace() as ws:
            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                invalid_budgets = [
                    {"max_tokens": 0},
                    {"max_tokens": -500},
                    {"max_steps": 0},
                    {"max_seconds": -1},
                ]
                for budgets in invalid_budgets:
                    resp = srv.client.post(
                        "/api/v1/missions",
                        json_body={
                            "input": "Summarize README.md",
                            "mode": "team",
                            "engine": "local-deterministic",
                            "budgets": budgets,
                        },
                    )
                    self.assertIn(
                        resp.status,
                        (400, 422),
                        f"budgets={budgets!r} status={resp.status} body={resp.text[:200]!r}",
                    )

    @e2e_case(
        "T2-F11-05",
        2,
        ("F-11",),
        "cli",
        "Budget exhaustion preserves SQLite integrity and tamper-evident audit hash chain",
    )
    def test_f11_budget_exhaustion_preserves_db_and_audit_chain(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            ws.seed_sample_dataset()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Research docs/architecture.md, audit src_pkg/math_utils.py, profile data/sales.csv, and produce QA report",
                "--mode",
                "team",
                "--max-steps",
                "1",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 4, f"Expected exit 4, got {res.returncode}")

            db_path = _find_db_path(ws.data_dir)
            uri = f"file:{quote(str(db_path.resolve()))}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            try:
                conn.execute("PRAGMA query_only=ON")
                integrity = conn.execute("PRAGMA integrity_check").fetchone()
                self.assertEqual(integrity[0].lower(), "ok", f"SQLite integrity check failed: {integrity!r}")
            finally:
                conn.close()

            ok, count, msg = verify_sqlite_audit_chain(db_path)
            self.assertTrue(ok, f"Audit hash chain invalid after budget stop: {msg}")
            self.assertGreaterEqual(count, 1)

            verify_res = cli.run("audit", "verify")
            self.assertEqual(verify_res.returncode, 0, f"stderr={verify_res.stderr!r}")


if __name__ == "__main__":
    unittest.main()
