"""Tier 1 opaque-box E2E tests for orchestration features F-06 through F-11.

Covers happy paths across CLI and REST surfaces for:
- F-06: /grill-me clarifying interview mode
- F-07: /plan blueprint preview mode
- F-08: /team multi-agent DAG execution
- F-09: /goal bounded autonomous loop
- F-10: Run controls (list, show, cancel, resume, retry)
- F-11: Token/step/wall-clock budget guardrails
"""

from __future__ import annotations

from collections import deque
import json
from typing import Any
import unittest

from tests.e2e_suite.harness.api_client import LiveServerManager
from tests.e2e_suite.harness.assertions import (
    assert_english_only,
    assert_execution_envelope,
    find_keys_recursive,
)
from tests.e2e_suite.harness.cli_client import CLIClient, require_json
from tests.e2e_suite.harness.workspace import TempWorkspace
from tests.e2e_suite.registry import e2e_case

KNOWN_AGENTS: frozenset[str] = frozenset(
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
    """Drop verbatim user-input echo fields before English-only output checks."""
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
    rendered = json.dumps(stripped, ensure_ascii=False)
    assert_english_only(rendered, allow_quoted=True)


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
    raise AssertionError(
        f"Could not find ID using keys {primary_keys} in payload keys="
        f"{sorted(payload.keys()) if isinstance(payload, dict) else type(payload).__name__}"
    )


def _extract_run_id(payload: Any) -> str:
    return _extract_id(payload, ("run_id",), container_keys=("run", "result", "data"))


def _extract_mission_id(payload: Any) -> str:
    return _extract_id(payload, ("mission_id",), container_keys=("mission", "run", "result", "data"))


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
    raise AssertionError(
        f"Could not find status field in payload keys="
        f"{sorted(payload.keys()) if isinstance(payload, dict) else type(payload).__name__}"
    )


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


def _extract_dag_nodes_and_edges(payload: Any) -> tuple[list[dict[str, Any]], list[Any]]:
    nodes: list[dict[str, Any]] = []
    edges: list[Any] = []
    dag_candidates = find_keys_recursive(payload, ("dag", "plan"))
    for _, container in dag_candidates:
        if isinstance(container, dict):
            raw_nodes = container.get("nodes") or container.get("tasks") or container.get("steps")
            if isinstance(raw_nodes, list) and raw_nodes:
                nodes = [n for n in raw_nodes if isinstance(n, dict)]
                raw_edges = container.get("edges")
                if isinstance(raw_edges, list):
                    edges = raw_edges
                break
    if not nodes:
        for _, raw in find_keys_recursive(payload, ("nodes", "tasks", "steps")):
            if isinstance(raw, list) and raw and all(isinstance(x, dict) for x in raw):
                nodes = raw
                break
    if not edges:
        for _, raw in find_keys_recursive(payload, ("edges",)):
            if isinstance(raw, list):
                edges = raw
                break
    return nodes, edges


def _node_id(node: dict[str, Any]) -> str | None:
    for key in ("id", "task_id", "node_id", "key", "step_id"):
        val = node.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _node_deps(node: dict[str, Any]) -> list[str]:
    for key in ("depends_on", "deps", "dependencies", "dep_ids", "prerequisites"):
        val = node.get(key)
        if isinstance(val, list):
            return [str(x).strip() for x in val if isinstance(x, (str, int)) and str(x).strip()]
    return []


def _assert_acyclic_dag(nodes: list[dict[str, Any]], edges: list[Any]) -> list[str]:
    ids: list[str] = []
    for idx, node in enumerate(nodes):
        nid = _node_id(node) or f"__idx_{idx}"
        if nid in ids:
            raise AssertionError(f"Duplicate DAG node ID detected: {nid!r}")
        ids.append(nid)
    id_set = set(ids)
    adj: dict[str, set[str]] = {nid: set() for nid in ids}
    indeg: dict[str, int] = {nid: 0 for nid in ids}

    def add_edge(src: str, dst: str) -> None:
        if src not in id_set or dst not in id_set:
            raise AssertionError(f"DAG edge references unknown node: {src!r} -> {dst!r}")
        if dst not in adj[src]:
            adj[src].add(dst)
            indeg[dst] += 1

    for idx, node in enumerate(nodes):
        nid = _node_id(node) or f"__idx_{idx}"
        for dep in _node_deps(node):
            add_edge(dep, nid)

    for edge in edges:
        if isinstance(edge, dict):
            src = edge.get("from") or edge.get("source") or edge.get("src") or edge.get("dep")
            dst = edge.get("to") or edge.get("target") or edge.get("dst") or edge.get("task")
            if isinstance(src, str) and isinstance(dst, str):
                add_edge(src.strip(), dst.strip())
        elif isinstance(edge, (list, tuple)) and len(edge) == 2:
            if isinstance(edge[0], str) and isinstance(edge[1], str):
                add_edge(edge[0].strip(), edge[1].strip())

    queue: deque[str] = deque(nid for nid in ids if indeg[nid] == 0)
    ordered: list[str] = []
    while queue:
        cur = queue.popleft()
        ordered.append(cur)
        for nxt in sorted(adj[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if len(ordered) != len(ids):
        raise AssertionError(f"DAG contains a cycle (ordered {len(ordered)} of {len(ids)} nodes)")
    return ordered


def _extract_event_seq(ev: dict[str, Any]) -> int | None:
    for key in ("seq", "sequence", "event_seq", "index"):
        val = ev.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _extract_agent_id(step: dict[str, Any]) -> str | None:
    for key in ("agent_id", "agent", "owner", "specialist", "assignee"):
        val = step.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_verdict(payload: Any) -> str | None:
    for _, val in find_keys_recursive(payload, ("verdict", "gate_verdict", "qa_verdict", "decision")):
        if isinstance(val, str) and val.strip():
            upper = val.strip().upper()
            if upper in ("PASS", "WARN", "FAIL", "BLOCKED", "ESCALATED"):
                return upper
    return None


class TestT1OrchestrationF06ToF11(unittest.TestCase):
    """Tier 1 category-partition happy-path tests for F-06..F-11."""

    # ------------------------------------------------------------------
    # F-06: /grill-me Clarifying Interview Mode
    # ------------------------------------------------------------------

    @e2e_case(
        "T1-F06-01",
        1,
        ("F-06",),
        "cli",
        "Grill mode generates prioritized English clarifying questions for vague request",
    )
    def test_f06_grill_generates_prioritized_english_questions(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Build a powerful tool for my business operations",
                "--mode",
                "grill",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r} stdout={res.stdout[:500]!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            questions = _extract_questions(data)
            self.assertGreaterEqual(len(questions), 2, f"Expected >=2 questions, got {questions!r}")
            has_priority = False
            for item in questions:
                if isinstance(item, dict):
                    q_text = str(item.get("question") or item.get("text") or item.get("prompt") or "")
                    self.assertTrue(q_text.strip(), f"Question dict missing text: {item!r}")
                    if any(k in item for k in ("priority", "rank", "order", "severity", "weight")):
                        has_priority = True
                else:
                    self.assertIsInstance(item, str)
                    self.assertTrue(item.strip())
            if all(isinstance(q, dict) for q in questions):
                self.assertTrue(
                    has_priority,
                    f"Expected priority metadata on structured questions: {questions!r}",
                )
            _assert_payload_english_only(data)

    @e2e_case(
        "T1-F06-02",
        1,
        ("F-06",),
        "cli",
        "Grill mode includes recommended defaults and explicit assumptions",
    )
    def test_f06_grill_includes_defaults_and_assumptions(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Help me organize my product launch and weekly reporting",
                "--mode",
                "grill",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            questions = _extract_questions(data)
            self.assertGreaterEqual(len(questions), 1, f"Expected questions in {data!r}")

            default_hits = find_keys_recursive(
                data,
                (
                    "default",
                    "recommended_default",
                    "default_answer",
                    "recommendation",
                    "recommended",
                    "suggested_default",
                ),
            )
            assumption_hits = find_keys_recursive(data, ("assumptions", "assumption"))
            non_empty_defaults = [
                v for _, v in default_hits if (isinstance(v, str) and v.strip()) or bool(v)
            ]
            non_empty_assumptions = [
                v for _, v in assumption_hits if (isinstance(v, (str, list, dict)) and bool(v))
            ]
            self.assertTrue(
                bool(non_empty_defaults) or bool(non_empty_assumptions),
                f"Expected recommended defaults or assumptions in grill output: keys={sorted(data.keys())}",
            )
            _assert_payload_english_only(data)

    @e2e_case(
        "T1-F06-03",
        1,
        ("F-06",),
        "cli",
        "Grill mode performs zero workspace mutations on edit-heavy request",
    )
    def test_f06_grill_zero_workspace_mutations(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            before = ws.snapshot_tree()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Refactor every Python file, rewrite README.md, and delete old modules",
                "--mode",
                "grill",
                "--engine",
                "local-deterministic",
                "--autonomy",
                "trusted-workspace",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            self.assertGreaterEqual(len(_extract_questions(data)), 1)
            after = ws.snapshot_tree()
            self.assertEqual(after, before, "Grill mode must never mutate workspace files")

    @e2e_case(
        "T1-F06-04",
        1,
        ("F-06",),
        "cli",
        "Grill run and questions persist and are queryable via run show",
    )
    def test_f06_grill_persists_run_queryable_via_run_show(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Design an internal revenue analytics dashboard",
                "--mode",
                "grill",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            run_data = require_json(res)
            run_id = _extract_run_id(run_data)
            questions = _extract_questions(run_data)
            self.assertGreaterEqual(len(questions), 1)

            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0, f"stderr={show_res.stderr!r}")
            shown = require_json(show_res)
            self.assertEqual(_extract_run_id(shown), run_id)
            shown_text = json.dumps(shown, ensure_ascii=False).lower()
            self.assertIn("grill", shown_text)
            shown_questions = _extract_questions(shown)
            if shown_questions:
                self.assertGreaterEqual(len(shown_questions), 1)
            else:
                self.assertIn("question", shown_text)
            _assert_payload_english_only(shown)

    @e2e_case(
        "T1-F06-05",
        1,
        ("F-06",),
        "api",
        "Grill mode executes cleanly over REST POST /api/v1/missions",
    )
    def test_f06_grill_via_rest_api(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            before = ws.snapshot_tree()
            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post(
                    "/api/v1/missions",
                    json_body={
                        "input": "Automate customer onboarding workflow and reporting",
                        "mode": "grill",
                        "engine": "local-deterministic",
                    },
                )
                self.assertIn(resp.status, (200, 201), f"status={resp.status} body={resp.text[:400]!r}")
                self.assertIsNotNone(resp.json_data)
                data = resp.json_data
                assert_execution_envelope(data, expected_engine="local-deterministic")
                questions = _extract_questions(data)
                self.assertGreaterEqual(len(questions), 2, f"Expected >=2 questions, got {questions!r}")
                _assert_payload_english_only(data)
                run_id = _extract_run_id(data)
                get_resp = srv.client.get(f"/api/v1/runs/{run_id}")
                self.assertEqual(get_resp.status, 200, f"body={get_resp.text[:300]!r}")
                self.assertEqual(_extract_run_id(get_resp.json_data), run_id)
            self.assertEqual(ws.snapshot_tree(), before)

    # ------------------------------------------------------------------
    # F-07: /plan Blueprint Preview Mode
    # ------------------------------------------------------------------

    @e2e_case(
        "T1-F07-01",
        1,
        ("F-07",),
        "cli",
        "Plan mode produces acyclic topological DAG tasks and valid dependencies",
    )
    def test_f07_plan_produces_topological_dag(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Research architecture docs, audit Python modules, and write an executive brief",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            nodes, edges = _extract_dag_nodes_and_edges(data)
            self.assertGreaterEqual(len(nodes), 2, f"Expected >=2 DAG nodes in {data!r}")
            ordered = _assert_acyclic_dag(nodes, edges)
            self.assertEqual(len(ordered), len(nodes))
            _assert_payload_english_only(data)

    @e2e_case(
        "T1-F07-02",
        1,
        ("F-07",),
        "cli",
        "Plan mode identifies critical path across DAG nodes",
    )
    def test_f07_plan_identifies_critical_path(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Inspect repo docs, design ADR, audit code quality, and deliver QA report",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            nodes, _ = _extract_dag_nodes_and_edges(data)
            node_ids = {nid for n in nodes if (nid := _node_id(n)) is not None}
            cp_hits = find_keys_recursive(data, ("critical_path",))
            self.assertTrue(cp_hits, f"Expected critical_path field in plan response: {sorted(data.keys())}")
            cp_val = cp_hits[0][1]
            self.assertTrue(bool(cp_val), f"critical_path must be non-empty, got {cp_val!r}")
            if isinstance(cp_val, list):
                self.assertGreaterEqual(len(cp_val), 1)
                if node_ids and all(isinstance(x, str) for x in cp_val):
                    for item in cp_val:
                        self.assertIn(
                            item,
                            node_ids,
                            f"critical_path node {item!r} not in DAG nodes {sorted(node_ids)}",
                        )
            _assert_payload_english_only(data)

    @e2e_case(
        "T1-F07-03",
        1,
        ("F-07",),
        "cli",
        "Plan mode lists expected specialist agents and tools",
    )
    def test_f07_plan_lists_expected_agents_and_tools(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_dataset()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Profile sales CSV data, query SQLite metrics, and draft a summary report",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            nodes, _ = _extract_dag_nodes_and_edges(data)
            self.assertGreaterEqual(len(nodes), 1)
            found_agents = {aid for n in nodes if (aid := _extract_agent_id(n)) in KNOWN_AGENTS}
            if not found_agents:
                raw_text = json.dumps(data, ensure_ascii=False)
                found_agents = {a for a in KNOWN_AGENTS if a in raw_text}
            self.assertGreaterEqual(
                len(found_agents),
                2,
                f"Expected >=2 known specialist agents in plan, found {found_agents!r}",
            )
            tool_hits = find_keys_recursive(
                data, ("expected_tools", "tools", "allowed_tools", "planned_tools")
            )
            non_empty_tools: list[str] = []
            for _, val in tool_hits:
                if isinstance(val, list):
                    non_empty_tools.extend(str(t) for t in val if str(t).strip())
            self.assertGreaterEqual(
                len(non_empty_tools),
                1,
                f"Expected non-empty tool list in plan output: keys={sorted(data.keys())}",
            )

    @e2e_case(
        "T1-F07-04",
        1,
        ("F-07",),
        "cli",
        "Plan mode flags expected approvals for mutating code requests",
    )
    def test_f07_plan_notes_expected_approvals_for_mutations(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            ws.init_git_repo()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Edit src_pkg/math_utils.py, apply patch, and run unit tests",
                "--mode",
                "plan",
                "--autonomy",
                "standard",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            approval_hits = find_keys_recursive(
                data,
                (
                    "expected_approvals",
                    "approvals",
                    "gated_tools",
                    "requires_approval",
                    "approval_required",
                    "approval_gates",
                ),
            )
            has_approval_flag = any(
                (isinstance(v, list) and len(v) > 0)
                or (isinstance(v, bool) and v is True)
                or (isinstance(v, str) and bool(v.strip()))
                for _, v in approval_hits
            )
            serialized_lower = json.dumps(data, ensure_ascii=False).lower()
            self.assertTrue(
                has_approval_flag or ("approval" in serialized_lower and "apply_patch" in serialized_lower),
                f"Expected plan for mutating request to surface expected approvals: {approval_hits!r}",
            )

    @e2e_case(
        "T1-F07-05",
        1,
        ("F-07",),
        "cli",
        "Plan mode causes zero workspace mutations even for refactor and edit prompt",
    )
    def test_f07_plan_zero_workspace_mutations(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            ws.init_git_repo()
            before = ws.snapshot_tree()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Refactor all files, edit README.md, create src_pkg/new_service.py, and apply patches",
                "--mode",
                "plan",
                "--autonomy",
                "standard",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            nodes, _ = _extract_dag_nodes_and_edges(data)
            self.assertGreaterEqual(len(nodes), 1)
            self.assertEqual(ws.snapshot_tree(), before, "Plan mode must never mutate workspace files")

    # ------------------------------------------------------------------
    # F-08: /team Multi-Agent DAG Execution
    # ------------------------------------------------------------------

    @e2e_case(
        "T1-F08-01",
        1,
        ("F-08",),
        "cli",
        "Team mode executes multi-specialist DAG in topological order",
    )
    def test_f08_team_executes_multi_specialist_dag_in_order(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            ws.seed_sample_dataset()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Research docs/architecture.md, audit src_pkg/math_utils.py, and write a QA-reviewed summary brief",
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r} stdout={res.stdout[:500]!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            run_id = _extract_run_id(data)

            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0, f"stderr={show_res.stderr!r}")
            shown = require_json(show_res)
            steps = _extract_list(shown, ("steps", "tasks", "nodes"))
            self.assertGreaterEqual(len(steps), 2, f"Expected >=2 executed steps, got {steps!r}")
            agents_used = {aid for s in steps if isinstance(s, dict) and (aid := _extract_agent_id(s))}
            self.assertGreaterEqual(
                len(agents_used),
                2,
                f"Expected >=2 distinct agents executed in team run, got {agents_used!r}",
            )
            pos_by_id: dict[str, int] = {}
            for idx, step in enumerate(steps):
                if isinstance(step, dict):
                    for id_key in ("task_id", "node_id", "id", "step_id"):
                        val = step.get(id_key)
                        if isinstance(val, str) and val.strip():
                            pos_by_id[val.strip()] = idx
            for idx, step in enumerate(steps):
                if isinstance(step, dict):
                    for dep in _node_deps(step):
                        if dep in pos_by_id:
                            self.assertLess(
                                pos_by_id[dep],
                                idx,
                                f"Topological order violated: dep {dep!r} executed after step {idx}",
                            )
            _assert_payload_english_only(shown)

    @e2e_case(
        "T1-F08-02",
        1,
        ("F-08",),
        "cli",
        "Team mode passes typed outputs and artifacts downstream to dependent steps",
    )
    def test_f08_team_passes_artifacts_downstream(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_dataset()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Research docs/architecture.md, profile data/sales.csv, and synthesize an executive brief",
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            run_id = _extract_run_id(require_json(res))

            art_res = cli.run("artifact", "list", "--run-id", run_id)
            self.assertEqual(art_res.returncode, 0, f"stderr={art_res.stderr!r}")
            artifacts = _extract_list(require_json(art_res), ("artifacts", "items", "data"))
            self.assertGreaterEqual(len(artifacts), 1, "Expected persisted artifacts for team run")

            combined_contents: list[str] = []
            for art in artifacts[:10]:
                if not isinstance(art, dict):
                    continue
                art_id = _extract_id(art, ("artifact_id", "id"))
                show_art = cli.run("artifact", "show", art_id)
                self.assertEqual(show_art.returncode, 0, f"stderr={show_art.stderr!r}")
                art_payload = require_json(show_art)
                combined_contents.append(json.dumps(art_payload, ensure_ascii=False))
            joined = "\n".join(combined_contents)
            self.assertGreater(len(joined.strip()), 40, "Expected substantive artifact contents")
            fixture_markers = ("sqlite", "wal", "adr-001", "sales.csv", "revenue", "meridian", "audit")
            self.assertTrue(
                any(marker in joined.lower() for marker in fixture_markers),
                f"Expected downstream artifact to ground content in upstream workspace fixtures: {joined[:400]!r}",
            )

    @e2e_case(
        "T1-F08-03",
        1,
        ("F-08",),
        "cli",
        "Team run events expose strictly ordered sequence numbers and after-seq replay",
    )
    def test_f08_team_run_events_ordered_sequence(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize README.md and check English compliance",
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            run_id = _extract_run_id(require_json(res))

            ev_res = cli.run("run", "events", run_id)
            self.assertEqual(ev_res.returncode, 0, f"stderr={ev_res.stderr!r}")
            events = _extract_list(require_json(ev_res), ("events", "items", "data"))
            self.assertGreaterEqual(len(events), 2, f"Expected >=2 run events, got {events!r}")
            seqs = [_extract_event_seq(ev) for ev in events if isinstance(ev, dict)]
            self.assertTrue(
                all(s is not None for s in seqs),
                f"Every event must include integer sequence number: {events[:3]!r}",
            )
            int_seqs = [int(s) for s in seqs if s is not None]
            self.assertEqual(int_seqs, sorted(int_seqs), f"Event seqs out of order: {int_seqs!r}")
            self.assertEqual(len(int_seqs), len(set(int_seqs)), f"Duplicate event seqs: {int_seqs!r}")

            first_seq = int_seqs[0]
            after_res = cli.run("run", "events", run_id, "--after-seq", str(first_seq))
            self.assertEqual(after_res.returncode, 0, f"stderr={after_res.stderr!r}")
            after_events = _extract_list(require_json(after_res), ("events", "items", "data"))
            after_seqs = [
                s for ev in after_events if isinstance(ev, dict) and (s := _extract_event_seq(ev)) is not None
            ]
            self.assertLess(len(after_seqs), len(int_seqs))
            self.assertTrue(all(s > first_seq for s in after_seqs), f"Unexpected seq <= {first_seq}: {after_seqs!r}")

    @e2e_case(
        "T1-F08-04",
        1,
        ("F-08",),
        "cli",
        "Multiple independent read-only tasks execute and all complete cleanly",
    )
    def test_f08_team_independent_tasks_all_complete(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_dataset()
            ws.seed_sample_python_project()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Inspect docs/api_spec.md, profile data/events.jsonl, and check AST of src_pkg/math_utils.py, then deliver combined brief",
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            run_id = _extract_run_id(data)
            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0, f"stderr={show_res.stderr!r}")
            shown = require_json(show_res)
            steps = _extract_list(shown, ("steps", "tasks", "nodes"))
            self.assertGreaterEqual(len(steps), 2)
            bad_statuses = {"failed", "error", "cancelled", "canceled", "timed_out"}
            for step in steps:
                if isinstance(step, dict) and isinstance(step.get("status"), str):
                    self.assertNotIn(
                        step["status"].strip().lower(),
                        bad_statuses,
                        f"Independent step failed unexpectedly: {step!r}",
                    )
            self.assertNotEqual(_extract_verdict(data), "FAIL")

    @e2e_case(
        "T1-F08-05",
        1,
        ("F-08",),
        "api",
        "REST POST /api/v1/missions team mode creates queryable mission, run, and artifacts",
    )
    def test_f08_team_via_rest_api_creates_mission_run_artifacts(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_dataset()
            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post(
                    "/api/v1/missions",
                    json_body={
                        "input": "Research docs/architecture.md and profile data/sales.csv for an executive brief",
                        "mode": "team",
                        "engine": "local-deterministic",
                    },
                )
                self.assertIn(resp.status, (200, 201), f"status={resp.status} body={resp.text[:400]!r}")
                data = resp.json_data
                self.assertIsInstance(data, dict)
                assert_execution_envelope(data, expected_engine="local-deterministic")
                run_id = _extract_run_id(data)
                mission_id = _extract_mission_id(data)

                m_resp = srv.client.get(f"/api/v1/missions/{mission_id}")
                self.assertEqual(m_resp.status, 200, f"body={m_resp.text[:300]!r}")

                r_resp = srv.client.get(f"/api/v1/runs/{run_id}")
                self.assertEqual(r_resp.status, 200, f"body={r_resp.text[:300]!r}")
                self.assertEqual(_extract_run_id(r_resp.json_data), run_id)

                a_resp = srv.client.get("/api/v1/artifacts", params={"run_id": run_id})
                self.assertEqual(a_resp.status, 200, f"body={a_resp.text[:300]!r}")
                artifacts = _extract_list(a_resp.json_data, ("artifacts", "items", "data"))
                self.assertGreaterEqual(len(artifacts), 1, f"Expected >=1 artifact for run {run_id}")
                art_id = _extract_id(artifacts[0], ("artifact_id", "id"))
                detail_resp = srv.client.get(f"/api/v1/artifacts/{art_id}")
                self.assertEqual(detail_resp.status, 200, f"body={detail_resp.text[:300]!r}")
                _assert_payload_english_only(detail_resp.json_data)

    # ------------------------------------------------------------------
    # F-09: /goal Bounded Autonomous Loop
    # ------------------------------------------------------------------

    @e2e_case(
        "T1-F09-01",
        1,
        ("F-09",),
        "cli",
        "Goal mode runs plan-execute-QA loop with max-cycles 2 and returns terminal verdict",
    )
    def test_f09_goal_runs_bounded_loop_with_terminal_verdict(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Create a concise cited summary of README.md and docs/architecture.md",
                "--mode",
                "goal",
                "--max-cycles",
                "2",
                "--engine",
                "local-deterministic",
            )
            self.assertIn(res.returncode, (0, 3), f"rc={res.returncode} stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            status = _extract_status(data)
            self.assertNotIn(status, ("running", "queued", "pending"))
            verdict = _extract_verdict(data)
            if verdict is not None:
                self.assertIn(verdict, ("PASS", "WARN", "FAIL", "BLOCKED", "ESCALATED"))
            cycle_hits = find_keys_recursive(data, ("cycles_run", "cycles_completed", "cycle_count", "total_cycles"))
            for _, val in cycle_hits:
                if isinstance(val, int) and not isinstance(val, bool):
                    self.assertLessEqual(val, 2, f"Exceeded max_cycles=2: {val}")
            _assert_payload_english_only(data)

    @e2e_case(
        "T1-F09-02",
        1,
        ("F-09",),
        "cli",
        "Goal mode persists cycle and QA gate history in run show and run events",
    )
    def test_f09_goal_persists_cycle_and_gate_history(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Analyze docs/api_spec.md endpoints and produce a QA-checked specification brief",
                "--mode",
                "goal",
                "--max-cycles",
                "2",
                "--engine",
                "local-deterministic",
            )
            self.assertIn(res.returncode, (0, 3), f"rc={res.returncode} stderr={res.stderr!r}")
            run_id = _extract_run_id(require_json(res))

            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0, f"stderr={show_res.stderr!r}")
            shown = require_json(show_res)

            ev_res = cli.run("run", "events", run_id)
            self.assertEqual(ev_res.returncode, 0, f"stderr={ev_res.stderr!r}")
            events = _extract_list(require_json(ev_res), ("events", "items", "data"))
            self.assertGreaterEqual(len(events), 2)

            combined_lower = (
                json.dumps(shown, ensure_ascii=False) + "\n" + json.dumps(events, ensure_ascii=False)
            ).lower()
            self.assertIn("cycle", combined_lower, "Expected cycle tracking history in goal run/events")
            self.assertTrue(
                any(tok in combined_lower for tok in ("gate", "rubric", "verdict", "qa")),
                "Expected QA gate evaluation history in goal run/events",
            )

    @e2e_case(
        "T1-F09-03",
        1,
        ("F-09",),
        "cli",
        "Goal mode succeeds on clean research analysis goal with QA gate PASS",
    )
    def test_f09_goal_clean_research_passes_qa_gate(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Read README.md and summarize the key components with citations",
                "--mode",
                "goal",
                "--max-cycles",
                "2",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r} stdout={res.stdout[:500]!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            verdict = _extract_verdict(data)
            if verdict is not None:
                self.assertEqual(verdict, "PASS", f"Expected PASS verdict on clean goal, got {verdict!r}")
            _assert_payload_english_only(data)

    @e2e_case(
        "T1-F09-04",
        1,
        ("F-09",),
        "cli",
        "Goal mode escalates cleanly without claiming PASS when blocked on approval",
    )
    def test_f09_goal_escalates_when_blocked_on_approval(self) -> None:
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
                "goal",
                "--max-cycles",
                "2",
                "--autonomy",
                "standard",
                "--engine",
                "local-deterministic",
            )
            self.assertIn(res.returncode, (3, 5), f"Expected blocked(3) or awaiting_approval(5), got {res.returncode}")
            data = require_json(res)
            status = _extract_status(data)
            self.assertNotIn(status, ("completed", "succeeded", "pass"))
            self.assertNotEqual(_extract_verdict(data), "PASS")
            self.assertEqual(ws.snapshot_tree(), before, "Blocked goal must not silently mutate files")

    @e2e_case(
        "T1-F09-05",
        1,
        ("F-09",),
        "api",
        "Goal mode works via REST POST /api/v1/missions with max_cycles",
    )
    def test_f09_goal_via_rest_api_with_max_cycles(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post(
                    "/api/v1/missions",
                    json_body={
                        "input": "Summarize CHANGELOG.md releases with citations",
                        "mode": "goal",
                        "max_cycles": 2,
                        "engine": "local-deterministic",
                    },
                )
                self.assertIn(resp.status, (200, 201), f"status={resp.status} body={resp.text[:400]!r}")
                data = resp.json_data
                self.assertIsInstance(data, dict)
                assert_execution_envelope(data, expected_engine="local-deterministic")
                run_id = _extract_run_id(data)
                _assert_payload_english_only(data)
                get_resp = srv.client.get(f"/api/v1/runs/{run_id}")
                self.assertEqual(get_resp.status, 200)
                self.assertEqual(_extract_run_id(get_resp.json_data), run_id)

    # ------------------------------------------------------------------
    # F-10: Run Controls (Pause/Resume/Cancel/Retry)
    # ------------------------------------------------------------------

    @e2e_case(
        "T1-F10-01",
        1,
        ("F-10",),
        "cli",
        "run list returns created runs and supports --status filtering",
    )
    def test_f10_run_list_and_status_filter(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            r1 = cli.run(
                "mission", "run", "--input", "Plan a docs review", "--mode", "plan", "--engine", "local-deterministic"
            )
            r2 = cli.run(
                "mission", "run", "--input", "Clarify launch goals", "--mode", "grill", "--engine", "local-deterministic"
            )
            self.assertEqual(r1.returncode, 0, f"stderr={r1.stderr!r}")
            self.assertEqual(r2.returncode, 0, f"stderr={r2.stderr!r}")
            id1 = _extract_run_id(require_json(r1))
            id2 = _extract_run_id(require_json(r2))
            st1 = _extract_status(require_json(r1))

            all_res = cli.run("run", "list")
            self.assertEqual(all_res.returncode, 0, f"stderr={all_res.stderr!r}")
            all_runs = _extract_list(require_json(all_res), ("runs", "items", "data"))
            all_ids = {_extract_run_id(r) for r in all_runs if isinstance(r, dict)}
            self.assertIn(id1, all_ids)
            self.assertIn(id2, all_ids)

            filt_res = cli.run("run", "list", "--status", st1)
            self.assertEqual(filt_res.returncode, 0, f"stderr={filt_res.stderr!r}")
            filt_runs = _extract_list(require_json(filt_res), ("runs", "items", "data"))
            self.assertTrue(len(filt_runs) >= 1)
            for item in filt_runs:
                self.assertEqual(_extract_status(item), st1)

            empty_filt = cli.run("run", "list", "--status", "awaiting_approval")
            self.assertEqual(empty_filt.returncode, 0, f"stderr={empty_filt.stderr!r}")
            pending_runs = _extract_list(require_json(empty_filt), ("runs", "items", "data"))
            pending_ids = {_extract_run_id(r) for r in pending_runs if isinstance(r, dict)}
            self.assertNotIn(id1, pending_ids)

    @e2e_case(
        "T1-F10-02",
        1,
        ("F-10",),
        "cli",
        "run show returns full run state, mode, envelope, and steps",
    )
    def test_f10_run_show_returns_full_state_and_steps(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            run_res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize README.md and docs/architecture.md",
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(run_res.returncode, 0, f"stderr={run_res.stderr!r}")
            run_id = _extract_run_id(require_json(run_res))

            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0, f"stderr={show_res.stderr!r}")
            shown = require_json(show_res)
            self.assertEqual(_extract_run_id(shown), run_id)
            self.assertTrue(bool(_extract_status(shown)))
            self.assertIn("team", json.dumps(shown, ensure_ascii=False).lower())
            steps = _extract_list(shown, ("steps", "tasks", "nodes"))
            self.assertGreaterEqual(len(steps), 1, f"Expected steps in run show: {shown!r}")
            assert_execution_envelope(shown, expected_engine="local-deterministic")

    @e2e_case(
        "T1-F10-03",
        1,
        ("F-10",),
        "cli",
        "run cancel cancels an awaiting-approval run cleanly without mutating files",
    )
    def test_f10_run_cancel_awaiting_approval_run(self) -> None:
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
            self.assertEqual(res.returncode, 5, f"Expected awaiting_approval(5), got {res.returncode} stderr={res.stderr!r}")
            run_id = _extract_run_id(require_json(res))

            cancel_res = cli.run("run", "cancel", run_id)
            self.assertEqual(cancel_res.returncode, 0, f"stderr={cancel_res.stderr!r}")
            cancelled_status = _extract_status(require_json(cancel_res))
            self.assertIn(cancelled_status, ("cancelled", "canceled"))

            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0, f"stderr={show_res.stderr!r}")
            self.assertIn(_extract_status(require_json(show_res)), ("cancelled", "canceled"))
            self.assertEqual(ws.snapshot_tree(), before)

    @e2e_case(
        "T1-F10-04",
        1,
        ("F-10",),
        "cli",
        "run resume continues an awaiting run after approval decision",
    )
    def test_f10_run_resume_after_approval(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            ws.init_git_repo()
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

            last_rc = 5
            last_payload: dict[str, Any] = require_json(res)
            approved_count = 0
            for _ in range(4):
                appr_res = cli.run("approval", "list", "--status", "pending")
                self.assertEqual(appr_res.returncode, 0, f"stderr={appr_res.stderr!r}")
                pending = [
                    a
                    for a in _extract_list(require_json(appr_res), ("approvals", "items", "data"))
                    if isinstance(a, dict) and a.get("run_id") in (None, run_id)
                ]
                if not pending:
                    break
                for appr in pending:
                    aid = _extract_id(appr, ("approval_id", "id"))
                    dec = cli.run("approval", "approve", aid, "--note", "Approved in T1-F10-04")
                    self.assertEqual(dec.returncode, 0, f"stderr={dec.stderr!r}")
                    approved_count += 1

                resume_res = cli.run("run", "resume", run_id)
                last_rc = resume_res.returncode
                self.assertIn(last_rc, (0, 3, 5), f"Unexpected resume rc={last_rc} stderr={resume_res.stderr!r}")
                last_payload = require_json(resume_res)
                if last_rc != 5:
                    break

            self.assertGreaterEqual(approved_count, 1, "Expected at least one pending approval to approve")
            self.assertIn(last_rc, (0, 3), f"Run remained stuck awaiting approval after approving: {last_payload!r}")
            self.assertNotEqual(_extract_status(last_payload), "awaiting_approval")

    @e2e_case(
        "T1-F10-05",
        1,
        ("F-10",),
        "cli",
        "run retry retries a run cleanly and supports --from-task",
    )
    def test_f10_run_retry_and_from_task(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            run_res = cli.run(
                "mission",
                "run",
                "--input",
                "Research README.md and produce a concise architecture summary",
                "--mode",
                "team",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(run_res.returncode, 0, f"stderr={run_res.stderr!r}")
            run_id = _extract_run_id(require_json(run_res))

            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0)
            steps = _extract_list(require_json(show_res), ("steps", "tasks", "nodes"))
            self.assertGreaterEqual(len(steps), 1)
            first_step = steps[0]
            task_id = _extract_id(first_step, ("task_id", "node_id", "id"))

            retry_res = cli.run("run", "retry", run_id)
            self.assertEqual(retry_res.returncode, 0, f"stderr={retry_res.stderr!r}")
            retried = require_json(retry_res)
            self.assertTrue(bool(_extract_run_id(retried)))

            retry_from = cli.run("run", "retry", run_id, "--from-task", task_id)
            self.assertEqual(retry_from.returncode, 0, f"stderr={retry_from.stderr!r}")
            retried_from = require_json(retry_from)
            self.assertTrue(bool(_extract_run_id(retried_from)))

    # ------------------------------------------------------------------
    # F-11: Token/Step/Wall-Clock Budget Guardrails
    # ------------------------------------------------------------------

    @e2e_case(
        "T1-F11-01",
        1,
        ("F-11",),
        "cli",
        "--max-steps 1 stops multi-step team run with exit 4 and budget_exceeded",
    )
    def test_f11_max_steps_1_triggers_exit_4_budget_exceeded(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            ws.seed_sample_dataset()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Research docs/architecture.md, audit src_pkg/math_utils.py, profile data/sales.csv, and draft a QA-reviewed executive report",
                "--mode",
                "team",
                "--max-steps",
                "1",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 4, f"Expected exit 4 budget_exceeded, got {res.returncode} stderr={res.stderr!r}")
            data = require_json(res)
            combined = json.dumps(data, ensure_ascii=False).lower()
            self.assertTrue(
                "budget_exceeded" in combined or "budget" in combined,
                f"Expected budget_exceeded state/reason in response: {combined[:400]!r}",
            )

    @e2e_case(
        "T1-F11-02",
        1,
        ("F-11",),
        "cli",
        "--max-seconds 1 enforces wall-clock budget cleanly without hanging",
    )
    def test_f11_max_seconds_enforces_wall_clock_bound(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            ws.seed_sample_dataset()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir, default_timeout=15.0)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Research all docs, audit all Python modules, profile CSV and JSONL datasets, create ADR and executive report, and run QA gate",
                "--mode",
                "goal",
                "--max-cycles",
                "5",
                "--max-seconds",
                "1",
                "--engine",
                "local-deterministic",
            )
            self.assertLess(res.duration_s, 10.0, f"Wall-clock budget hung: {res.duration_s:.2f}s")
            self.assertIn(res.returncode, (0, 4), f"Unexpected rc={res.returncode} stderr={res.stderr!r}")
            data = require_json(res)
            if res.returncode == 4:
                self.assertIn("budget", json.dumps(data, ensure_ascii=False).lower())
            else:
                self.assertLessEqual(res.duration_s, 5.0)

    @e2e_case(
        "T1-F11-03",
        1,
        ("F-11",),
        "api",
        "REST mission with tight budgets returns clean budget-exceeded state",
    )
    def test_f11_rest_tight_budget_exceeded(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            ws.seed_sample_dataset()
            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                resp = srv.client.post(
                    "/api/v1/missions",
                    json_body={
                        "input": "Research docs/architecture.md, audit src_pkg/math_utils.py, profile data/sales.csv, and draft QA-reviewed executive report",
                        "mode": "team",
                        "engine": "local-deterministic",
                        "budgets": {"max_steps": 1},
                    },
                )
                self.assertLess(resp.status, 500, f"Unexpected 5xx: {resp.status} {resp.text[:300]!r}")
                self.assertIn(resp.status, (200, 201, 422, 429), f"status={resp.status} body={resp.text[:300]!r}")
                self.assertIsNotNone(resp.json_data)
                combined = json.dumps(resp.json_data, ensure_ascii=False).lower()
                self.assertTrue(
                    "budget_exceeded" in combined or "budget" in combined,
                    f"Expected budget_exceeded state in REST response: {combined[:400]!r}",
                )

    @e2e_case(
        "T1-F11-04",
        1,
        ("F-11",),
        "cli",
        "Run events and audit log record budget exhaustion event with intact chain",
    )
    def test_f11_events_and_audit_record_budget_stop(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.seed_sample_python_project()
            ws.seed_sample_dataset()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Research docs/architecture.md, audit src_pkg/math_utils.py, profile data/sales.csv, and write QA report",
                "--mode",
                "team",
                "--max-steps",
                "1",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 4, f"Expected exit 4, got {res.returncode}")
            run_id = _extract_run_id(require_json(res))

            ev_res = cli.run("run", "events", run_id)
            self.assertEqual(ev_res.returncode, 0, f"stderr={ev_res.stderr!r}")
            events = _extract_list(require_json(ev_res), ("events", "items", "data"))
            ev_text = json.dumps(events, ensure_ascii=False).lower()
            self.assertTrue(
                any(tok in ev_text for tok in ("budget_exceeded", "budget", "max_steps", "limit")),
                f"Expected budget event in run events: {ev_text[:400]!r}",
            )

            audit_res = cli.run("audit", "list", "--limit", "50")
            self.assertEqual(audit_res.returncode, 0, f"stderr={audit_res.stderr!r}")
            audit_rows = _extract_list(require_json(audit_res), ("entries", "audits", "audit_logs", "items", "records"))
            self.assertGreaterEqual(len(audit_rows), 1)
            verify_res = cli.run("audit", "verify")
            self.assertEqual(verify_res.returncode, 0, f"stderr={verify_res.stderr!r}")

    @e2e_case(
        "T1-F11-05",
        1,
        ("F-11",),
        "cli",
        "Generous budget completes with exit 0 and records usage metrics",
    )
    def test_f11_generous_budget_completes_with_usage_metrics(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "mission",
                "run",
                "--input",
                "Summarize README.md and check English compliance",
                "--mode",
                "team",
                "--max-steps",
                "50",
                "--max-seconds",
                "60",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr!r}")
            data = require_json(res)
            assert_execution_envelope(data, expected_engine="local-deterministic")
            run_id = _extract_run_id(data)
            show_res = cli.run("run", "show", run_id)
            self.assertEqual(show_res.returncode, 0, f"stderr={show_res.stderr!r}")
            shown = require_json(show_res)
            metric_hits = find_keys_recursive(
                shown,
                (
                    "steps_used",
                    "step_count",
                    "tokens_used",
                    "tool_calls",
                    "tool_calls_used",
                    "elapsed_s",
                    "duration_s",
                    "duration_ms",
                    "usage",
                    "budget_usage",
                    "budget",
                ),
            )
            has_numeric_metric = False
            for _, val in metric_hits:
                if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
                    has_numeric_metric = True
                    break
                if isinstance(val, dict) and any(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
                    for v in val.values()
                ):
                    has_numeric_metric = True
                    break
            self.assertTrue(
                has_numeric_metric,
                f"Expected numeric usage/budget metric (>= 0) in run show: hits={metric_hits!r}",
            )


if __name__ == "__main__":
    unittest.main()
