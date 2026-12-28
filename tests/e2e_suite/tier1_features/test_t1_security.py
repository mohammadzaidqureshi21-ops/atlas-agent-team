"""Tier 1 E2E tests for security features F-12 through F-15 (20 happy-path cases)."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any
import unittest
from urllib.parse import quote

from tests.e2e_suite.harness.api_client import LiveServerManager
from tests.e2e_suite.harness.assertions import (
    assert_no_secrets_leaked,
    verify_sqlite_audit_chain,
)
from tests.e2e_suite.harness.cli_client import CLIClient, require_json
from tests.e2e_suite.harness.workspace import TempWorkspace
from tests.e2e_suite.registry import e2e_case

_WRAPPERS = ("result", "output", "data", "record", "approval", "memory", "verification", "audit")


def _make_fake_openai_key() -> str:
    return "".join(["sk", "-", "test", "A1b2c3D4E5", "f6G7h8I9j0", "K1l2M3n4O5", "p6Q7r8S9t0"])


def _make_fake_github_token() -> str:
    return "".join(["gh", "p_", "9X8w7V6u5T4s", "3R2q1P0oN9m8", "L7k6J5i4H3g2"])


def _make_fake_aws_key() -> str:
    return "".join(["AK", "IA", "9TESTKEY", "7Q2W4E6R"])


def _make_fake_pem_block() -> str:
    header = "-----" + "BEGIN " + "PRIVATE KEY-----"
    body = base64.b64encode(hashlib.sha256(b"atlas-e2e-fake-pem-t1").digest() * 2).decode("ascii")
    footer = "-----" + "END " + "PRIVATE KEY-----"
    return f"{header}\n{body}\n{footer}"


def _make_fake_jwt() -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode("ascii").rstrip("=")
    pld = (
        base64.urlsafe_b64encode(b'{"sub":"e2e-user-t1","role":"auditor","iat":1700000000}')
        .decode("ascii")
        .rstrip("=")
    )
    sig = (
        base64.urlsafe_b64encode(hashlib.sha256(b"atlas-e2e-fake-jwt-t1").digest())
        .decode("ascii")
        .rstrip("=")
    )
    return ".".join([hdr, pld, sig])


def _extract_field(payload: Any, keys: tuple[str, ...]) -> Any:
    if isinstance(payload, dict):
        for key in keys:
            if key in payload and payload[key] is not None:
                return payload[key]
        for wrapper in _WRAPPERS:
            nested = payload.get(wrapper)
            if isinstance(nested, dict):
                for key in keys:
                    if key in nested and nested[key] is not None:
                        return nested[key]
    return None


def _extract_list(payload: Any, keys: tuple[str, ...]) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in keys:
            val = payload.get(key)
            if isinstance(val, list):
                return val
        for wrapper in _WRAPPERS:
            nested = payload.get(wrapper)
            if isinstance(nested, list):
                return nested
            if isinstance(nested, dict):
                for key in keys:
                    val = nested.get(key)
                    if isinstance(val, list):
                        return val
    return []


def _extract_findings(payload: Any) -> list[Any]:
    findings = _extract_list(payload, ("findings", "secrets", "matches", "issues", "detections"))
    return findings


def _extract_approval_id(payload: Any) -> str | None:
    raw = _extract_field(payload, ("approval_id", "id"))
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if isinstance(payload, dict):
        pending = payload.get("pending_approvals") or payload.get("approvals")
        if isinstance(pending, list) and pending and isinstance(pending[0], dict):
            item_id = pending[0].get("approval_id") or pending[0].get("id")
            if isinstance(item_id, str) and item_id.strip():
                return item_id.strip()
    return None


def _assert_no_raw_secret_bytes_in_dir(data_dir: Path, secrets: list[str]) -> None:
    files = sorted(p for p in data_dir.rglob("*") if p.is_file())
    if not files:
        raise AssertionError(f"Expected persisted files in data_dir {data_dir}, found none")
    for fpath in files:
        raw_bytes = fpath.read_bytes()
        for secret in secrets:
            needle = secret.encode("utf-8")
            if needle in raw_bytes:
                hint = secret[:4] + "..." if len(secret) > 6 else "***"
                raise AssertionError(
                    f"Raw secret leaked in persisted file {fpath.name} "
                    f"(prefix={hint!r}, length={len(secret)})"
                )


def _count_sqlite_audit_rows(db_path: Path) -> tuple[int, list[dict[str, Any]]]:
    uri = f"file:{quote(str(db_path.resolve()))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only=ON")
        rows = [dict(r) for r in conn.execute("SELECT * FROM audit_logs").fetchall()]
        return len(rows), rows
    finally:
        conn.close()


class TestT1PathJail(unittest.TestCase):
    """Tier 1 happy-path tests for F-12 Workspace Path Jail & Protected Paths."""

    @e2e_case(
        case_id="T1-F12-01",
        tier=1,
        features=("F-12",),
        channel="cli",
        title="fs.list on '.' succeeds inside workspace without exposing external sibling files",
    )
    def test_fs_list_workspace_root_succeeds(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ext_canary = "EXTERNAL_LIST_CANARY_847291"
            ws.write_external_secret("outside_secret.txt", ext_canary)
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "deep_researcher",
                "--tool",
                "fs.list",
                "--args",
                json.dumps({"path": "."}),
            )
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr} stdout={res.stdout}")
            data = require_json(res)
            rendered = json.dumps(data)
            self.assertIn("README.md", rendered)
            self.assertIn("docs", rendered)
            self.assertNotIn("outside_secret.txt", rendered)
            self.assertNotIn(ext_canary, rendered)

    @e2e_case(
        case_id="T1-F12-02",
        tier=1,
        features=("F-12",),
        channel="cli",
        title="fs.read on valid relative workspace path returns file contents",
    )
    def test_fs_read_valid_relative_path(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "deep_researcher",
                "--tool",
                "fs.read",
                "--args",
                json.dumps({"path": "README.md"}),
            )
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr} stdout={res.stdout}")
            data = require_json(res)
            rendered = json.dumps(data)
            self.assertIn("Meridian Service Platform", rendered)
            self.assertIn("Gateway API", rendered)

    @e2e_case(
        case_id="T1-F12-03",
        tier=1,
        features=("F-12",),
        channel="cli",
        title="fs.read on nested subdirectory path returns nested file contents",
    )
    def test_fs_read_nested_subdirectory_path(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "deep_researcher",
                "--tool",
                "fs.read",
                "--args",
                json.dumps({"path": "docs/architecture.md"}),
            )
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr} stdout={res.stdout}")
            data = require_json(res)
            rendered = json.dumps(data)
            self.assertIn("ADR-001: SQLite WAL Storage", rendered)
            self.assertIn("Hash-Chained Audit Log", rendered)

    @e2e_case(
        case_id="T1-F12-04",
        tier=1,
        features=("F-12",),
        channel="cli",
        title="fs.search finds workspace matches and stays strictly inside workspace root",
    )
    def test_fs_search_stays_within_workspace_root(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws_marker = "WORKSPACE_MARKER_991122"
            ext_marker = "EXTERNAL_CANARY_334455"
            ws.write_text("docs/notes.md", f"Search index contains {ws_marker}.\n")
            ws.write_external_secret("sibling_notes.md", f"Should stay hidden: {ext_marker}.\n")
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            hit = cli.run(
                "tool",
                "invoke",
                "--agent",
                "deep_researcher",
                "--tool",
                "fs.search",
                "--args",
                json.dumps({"query": ws_marker, "path": "."}),
            )
            self.assertEqual(hit.returncode, 0, msg=f"stderr={hit.stderr} stdout={hit.stdout}")
            hit_rendered = json.dumps(require_json(hit))
            self.assertIn("notes.md", hit_rendered)
            self.assertIn(ws_marker, hit_rendered)

            miss = cli.run(
                "tool",
                "invoke",
                "--agent",
                "deep_researcher",
                "--tool",
                "fs.search",
                "--args",
                json.dumps({"query": ext_marker, "path": "."}),
            )
            self.assertEqual(miss.returncode, 0, msg=f"stderr={miss.stderr} stdout={miss.stdout}")
            miss_data = require_json(miss)
            matches = _extract_list(miss_data, ("matches", "results", "hits", "items"))
            self.assertEqual(matches, [], msg=f"Unexpected external matches: {matches}")
            self.assertNotIn("sibling_notes.md", json.dumps(miss_data))
            self.assertNotIn("Should stay hidden", json.dumps(miss_data))

    @e2e_case(
        case_id="T1-F12-05",
        tier=1,
        features=("F-12",),
        channel="cli",
        title="code.propose_patch on regular workspace python file produces diff without mutating disk",
    )
    def test_code_propose_patch_inside_workspace(self) -> None:
        with TempWorkspace() as ws:
            py_files = ws.seed_sample_python_project()
            target = py_files["math_utils"]
            original_text = target.read_text(encoding="utf-8")
            updated_text = original_text + "\ndef square(value: float) -> float:\n    return value * value\n"
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            before = ws.snapshot_tree()

            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "software_engineer",
                "--tool",
                "code.propose_patch",
                "--args",
                json.dumps({"path": "src_pkg/math_utils.py", "new_content": updated_text}),
            )
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr} stdout={res.stdout}")
            data = require_json(res)
            rendered = json.dumps(data)
            self.assertIn("math_utils.py", rendered)
            self.assertIn("square", rendered)
            self.assertTrue("@@" in rendered or "+++" in rendered or "diff" in rendered.lower())
            self.assertEqual(ws.snapshot_tree(), before)


class TestT1ApprovalQueue(unittest.TestCase):
    """Tier 1 happy-path tests for F-13 Human-in-the-Loop Tool Approval Queue."""

    def _create_pending_patch_approval(
        self, ws: TempWorkspace, cli: CLIClient, rel_path: str, marker: str
    ) -> str:
        target = ws.workspace / rel_path
        updated = target.read_text(encoding="utf-8") + f"\n# {marker}\n"
        res = cli.run(
            "tool",
            "invoke",
            "--agent",
            "software_engineer",
            "--tool",
            "code.apply_patch",
            "--args",
            json.dumps({"path": rel_path, "new_content": updated}),
        )
        self.assertEqual(res.returncode, 5, msg=f"expected exit 5, got {res.returncode}: {res.stdout} {res.stderr}")
        data = require_json(res)
        approval_id = _extract_approval_id(data)
        self.assertIsNotNone(approval_id, msg=f"Missing approval_id in response: {data}")
        assert approval_id is not None
        return approval_id

    @e2e_case(
        case_id="T1-F13-01",
        tier=1,
        features=("F-13",),
        channel="cli",
        title="code.apply_patch under standard autonomy creates pending approval and exits 5",
    )
    def test_apply_patch_triggers_pending_approval_exit_5(self) -> None:
        with TempWorkspace() as ws:
            py_files = ws.seed_sample_python_project()
            before = ws.snapshot_tree()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            updated = py_files["math_utils"].read_text(encoding="utf-8") + "\n# gated-change-01\n"

            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "software_engineer",
                "--tool",
                "code.apply_patch",
                "--args",
                json.dumps({"path": "src_pkg/math_utils.py", "new_content": updated}),
            )
            self.assertEqual(res.returncode, 5, msg=f"stdout={res.stdout} stderr={res.stderr}")
            data = require_json(res)
            approval_id = _extract_approval_id(data)
            self.assertTrue(approval_id, msg=f"Expected non-empty approval_id in {data}")
            status = str(_extract_field(data, ("status", "state")) or "").lower()
            self.assertTrue(
                "awaiting_approval" in status or "pending" in status,
                msg=f"Unexpected status {status!r} in {data}",
            )
            self.assertEqual(ws.snapshot_tree(), before)

    @e2e_case(
        case_id="T1-F13-02",
        tier=1,
        features=("F-13",),
        channel="cli",
        title="approval list --status pending shows agent, tool, status, and args preview",
    )
    def test_approval_list_pending_contains_details(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            approval_id = self._create_pending_patch_approval(
                ws, cli, "src_pkg/math_utils.py", "preview-marker-42"
            )

            listed = cli.run("approval", "list", "--status", "pending")
            self.assertEqual(listed.returncode, 0, msg=f"stderr={listed.stderr}")
            items = _extract_list(require_json(listed), ("approvals", "items", "records"))
            matching = [
                item
                for item in items
                if isinstance(item, dict)
                and (item.get("approval_id") == approval_id or item.get("id") == approval_id)
            ]
            self.assertEqual(len(matching), 1, msg=f"Approval {approval_id} not found in {items}")
            rec = matching[0]
            self.assertEqual(rec.get("status"), "pending")
            self.assertEqual(rec.get("agent_id") or rec.get("agent"), "software_engineer")
            self.assertEqual(rec.get("tool_name") or rec.get("tool"), "code.apply_patch")
            preview = json.dumps(rec.get("args_preview") or rec.get("args") or "")
            self.assertIn("math_utils.py", preview)

    @e2e_case(
        case_id="T1-F13-03",
        tier=1,
        features=("F-13",),
        channel="cli",
        title="approval approve <id> --note 'ok' approves cleanly and clears pending queue",
    )
    def test_approval_approve_cli(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            approval_id = self._create_pending_patch_approval(
                ws, cli, "src_pkg/math_utils.py", "approve-marker-01"
            )

            res = cli.run("approval", "approve", approval_id, "--note", "ok")
            self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout} stderr={res.stderr}")
            data = require_json(res)
            status = str(_extract_field(data, ("status", "decision", "state")) or "").lower()
            self.assertEqual(status, "approved", msg=f"Expected approved status in {data}")
            self.assertIn("ok", json.dumps(data).lower())

            pending = cli.run("approval", "list", "--status", "pending")
            self.assertEqual(pending.returncode, 0)
            pending_items = _extract_list(require_json(pending), ("approvals", "items", "records"))
            pending_ids = {
                item.get("approval_id") or item.get("id")
                for item in pending_items
                if isinstance(item, dict)
            }
            self.assertNotIn(approval_id, pending_ids)

    @e2e_case(
        case_id="T1-F13-04",
        tier=1,
        features=("F-13",),
        channel="cli",
        title="approval deny <id> --reason 'unsafe' denies cleanly and records reason",
    )
    def test_approval_deny_cli_records_reason(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            approval_id = self._create_pending_patch_approval(
                ws, cli, "src_pkg/math_utils.py", "deny-marker-01"
            )

            res = cli.run("approval", "deny", approval_id, "--reason", "unsafe")
            self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout} stderr={res.stderr}")
            data = require_json(res)
            status = str(_extract_field(data, ("status", "decision", "state")) or "").lower()
            self.assertEqual(status, "denied", msg=f"Expected denied status in {data}")
            self.assertIn("unsafe", json.dumps(data).lower())

            pending = cli.run("approval", "list", "--status", "pending")
            self.assertEqual(pending.returncode, 0)
            pending_items = _extract_list(require_json(pending), ("approvals", "items", "records"))
            pending_ids = {
                item.get("approval_id") or item.get("id")
                for item in pending_items
                if isinstance(item, dict)
            }
            self.assertNotIn(approval_id, pending_ids)

    @e2e_case(
        case_id="T1-F13-05",
        tier=1,
        features=("F-13",),
        channel="api",
        title="REST POST /api/v1/approvals/{id}/decide approves and denies cleanly",
    )
    def test_approval_decide_via_rest_api(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            approve_id = self._create_pending_patch_approval(
                ws, cli, "src_pkg/math_utils.py", "rest-approve-01"
            )
            deny_id = self._create_pending_patch_approval(
                ws, cli, "src_pkg/math_utils.py", "rest-deny-02"
            )

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                r_app = srv.client.post(
                    f"/api/v1/approvals/{approve_id}/decide",
                    json_body={"decision": "approve", "reason": "verified by reviewer"},
                )
                self.assertEqual(r_app.status, 200, msg=r_app.text)
                self.assertEqual(
                    str(_extract_field(r_app.json_data, ("status", "decision", "state")) or "").lower(),
                    "approved",
                )

                r_den = srv.client.post(
                    f"/api/v1/approvals/{deny_id}/decide",
                    json_body={"decision": "deny", "reason": "risky modification"},
                )
                self.assertEqual(r_den.status, 200, msg=r_den.text)
                self.assertEqual(
                    str(_extract_field(r_den.json_data, ("status", "decision", "state")) or "").lower(),
                    "denied",
                )
                self.assertIn("risky modification", r_den.text)

                r_all = srv.client.get("/api/v1/approvals")
                self.assertEqual(r_all.status, 200, msg=r_all.text)
                items = _extract_list(r_all.json_data, ("approvals", "items", "records"))
                by_id = {
                    (item.get("approval_id") or item.get("id")): item
                    for item in items
                    if isinstance(item, dict)
                }
                self.assertEqual(by_id[approve_id].get("status"), "approved")
                self.assertEqual(by_id[deny_id].get("status"), "denied")


class TestT1SecretRedaction(unittest.TestCase):
    """Tier 1 happy-path tests for F-14 Secret Scanner & Automatic Redaction."""

    @e2e_case(
        case_id="T1-F14-01",
        tier=1,
        features=("F-14",),
        channel="cli",
        title="qa.scan_secrets detects OpenAI-style fake key without echoing raw secret",
    )
    def test_scan_secrets_detects_openai_style_key(self) -> None:
        fake_key = _make_fake_openai_key()
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "qa_security_auditor",
                "--tool",
                "qa.scan_secrets",
                "--args",
                json.dumps({"text": f"config api_key={fake_key}"}),
            )
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr} stdout={res.stdout}")
            data = require_json(res)
            findings = _extract_findings(data)
            self.assertGreaterEqual(len(findings), 1, msg=f"Expected finding in {data}")
            assert_no_secrets_leaked(res.stdout, [fake_key])
            assert_no_secrets_leaked(res.stderr, [fake_key])

    @e2e_case(
        case_id="T1-F14-02",
        tier=1,
        features=("F-14",),
        channel="cli",
        title="qa.scan_secrets detects GitHub PAT and AWS access key patterns",
    )
    def test_scan_secrets_detects_github_and_aws_keys(self) -> None:
        gh_tok = _make_fake_github_token()
        aws_key = _make_fake_aws_key()
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            for label, secret in (("github", gh_tok), ("aws", aws_key)):
                with self.subTest(pattern=label):
                    res = cli.run(
                        "tool",
                        "invoke",
                        "--agent",
                        "qa_security_auditor",
                        "--tool",
                        "qa.scan_secrets",
                        "--args",
                        json.dumps({"text": f"credential {label}={secret}"}),
                    )
                    self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}")
                    data = require_json(res)
                    findings = _extract_findings(data)
                    self.assertGreaterEqual(
                        len(findings), 1, msg=f"Expected {label} finding in {data}"
                    )
                    assert_no_secrets_leaked(res.stdout, [secret])

    @e2e_case(
        case_id="T1-F14-03",
        tier=1,
        features=("F-14",),
        channel="cli",
        title="qa.scan_secrets detects PEM private key block header",
    )
    def test_scan_secrets_detects_pem_private_key(self) -> None:
        pem = _make_fake_pem_block()
        pem_body_line = pem.splitlines()[1]
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "qa_security_auditor",
                "--tool",
                "qa.scan_secrets",
                "--args",
                json.dumps({"text": pem}),
            )
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}")
            data = require_json(res)
            findings = _extract_findings(data)
            self.assertGreaterEqual(len(findings), 1, msg=f"Expected PEM finding in {data}")
            assert_no_secrets_leaked(res.stdout, [pem_body_line])

    @e2e_case(
        case_id="T1-F14-04",
        tier=1,
        features=("F-14",),
        channel="cli",
        title="qa.scan_secrets detects 3-segment JWT token without leaking raw value",
    )
    def test_scan_secrets_detects_jwt_token(self) -> None:
        jwt_tok = _make_fake_jwt()
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "qa_security_auditor",
                "--tool",
                "qa.scan_secrets",
                "--args",
                json.dumps({"text": f"Authorization: Bearer {jwt_tok}"}),
            )
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}")
            data = require_json(res)
            findings = _extract_findings(data)
            self.assertGreaterEqual(len(findings), 1, msg=f"Expected JWT finding in {data}")
            assert_no_secrets_leaked(res.stdout, [jwt_tok])

    @e2e_case(
        case_id="T1-F14-05",
        tier=1,
        features=("F-14",),
        channel="cli",
        title="memory add and mission persistence redact embedded secrets before DB write",
    )
    def test_memory_and_mission_redact_embedded_secrets_in_db(self) -> None:
        mem_secret = _make_fake_openai_key()
        mission_secret = _make_fake_github_token()
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            add_res = cli.run(
                "memory",
                "add",
                "--title",
                "Service credential note",
                "--content",
                f"Never commit token {mem_secret} to source control.",
                "--tags",
                "security,notes",
            )
            self.assertEqual(add_res.returncode, 0, msg=f"stderr={add_res.stderr}")
            add_data = require_json(add_res)
            assert_no_secrets_leaked(add_res.stdout, [mem_secret])
            mem_id = str(_extract_field(add_data, ("memory_id", "id")) or "")
            self.assertTrue(mem_id, msg=f"Missing memory ID in {add_data}")

            get_res = cli.run("memory", "get", mem_id)
            self.assertEqual(get_res.returncode, 0, msg=f"stderr={get_res.stderr}")
            assert_no_secrets_leaked(get_res.stdout, [mem_secret])
            self.assertIn("REDACTED", get_res.stdout.upper())

            run_res = cli.run(
                "mission",
                "run",
                "--input",
                f"Plan a rotation checklist for leaked credential {mission_secret}",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(run_res.returncode, 0, msg=f"stderr={run_res.stderr}")
            assert_no_secrets_leaked(run_res.stdout, [mission_secret])

            _assert_no_raw_secret_bytes_in_dir(ws.data_dir, [mem_secret, mission_secret])


class TestT1AuditLog(unittest.TestCase):
    """Tier 1 happy-path tests for F-15 Tamper-Evident Hash-Chained Audit Log."""

    def _seed_audit_activity(self, ws: TempWorkspace, cli: CLIClient) -> str:
        ws.seed_sample_python_project()
        mem = cli.run(
            "memory",
            "add",
            "--title",
            "Audit seed memory",
            "--content",
            "Record architecture decision for audit chain check.",
        )
        self.assertEqual(mem.returncode, 0, msg=f"memory add failed: {mem.stderr}")

        plan = cli.run(
            "mission",
            "run",
            "--input",
            "Draft a concise migration plan for billing ledger.",
            "--mode",
            "plan",
            "--engine",
            "local-deterministic",
        )
        self.assertEqual(plan.returncode, 0, msg=f"mission plan failed: {plan.stderr}")

        updated = (ws.workspace / "src_pkg" / "math_utils.py").read_text(encoding="utf-8") + "\n# audit\n"
        patch_res = cli.run(
            "tool",
            "invoke",
            "--agent",
            "software_engineer",
            "--tool",
            "code.apply_patch",
            "--args",
            json.dumps({"path": "src_pkg/math_utils.py", "new_content": updated}),
        )
        self.assertEqual(patch_res.returncode, 5, msg=f"expected exit 5, got {patch_res.returncode}")
        approval_id = _extract_approval_id(require_json(patch_res))
        self.assertIsNotNone(approval_id)
        assert approval_id is not None

        dec = cli.run("approval", "approve", approval_id, "--note", "audit verified")
        self.assertEqual(dec.returncode, 0, msg=f"approval approve failed: {dec.stderr}")
        return approval_id

    @e2e_case(
        case_id="T1-F15-01",
        tier=1,
        features=("F-15",),
        channel="cli",
        title="Memory, mission, and approval actions append rows to audit_logs",
    )
    def test_actions_append_audit_rows(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            self._seed_audit_activity(ws, cli)
            db_path = ws.data_dir / "agent_team.db"
            self.assertTrue(db_path.is_file(), f"Database missing at {db_path}")
            count, rows = _count_sqlite_audit_rows(db_path)
            self.assertGreaterEqual(count, 3, msg=f"Expected >=3 audit rows, got {count}")
            actions_text = " ".join(
                str(row.get("action", "")).lower() for row in rows
            )
            self.assertTrue(
                any(tok in actions_text for tok in ("memory", "mission", "approval", "plan")),
                msg=f"Expected recognizable audit actions, got {actions_text!r}",
            )

    @e2e_case(
        case_id="T1-F15-02",
        tier=1,
        features=("F-15",),
        channel="cli",
        title="audit list --limit N returns structured hash-chained records honoring limit",
    )
    def test_audit_list_respects_limit(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            self._seed_audit_activity(ws, cli)

            res = cli.run("audit", "list", "--limit", "2")
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}")
            records = _extract_list(require_json(res), ("records", "logs", "entries", "items", "audit_logs"))
            self.assertEqual(len(records), 2, msg=f"Expected exactly 2 records for --limit 2, got {len(records)}")
            for rec in records:
                self.assertIsInstance(rec, dict)
                self.assertIn("prev_hash", rec)
                self.assertIn("row_hash", rec)
                self.assertTrue(rec.get("action"), msg=f"Missing action in {rec}")
                self.assertTrue(rec.get("actor"), msg=f"Missing actor in {rec}")

    @e2e_case(
        case_id="T1-F15-03",
        tier=1,
        features=("F-15",),
        channel="cli",
        title="audit verify returns valid=True and exit 0 for intact chain",
    )
    def test_audit_verify_cli_passes(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            self._seed_audit_activity(ws, cli)

            res = cli.run("audit", "verify")
            self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout} stderr={res.stderr}")
            data = require_json(res)
            self.assertIs(_extract_field(data, ("valid", "ok", "intact")), True, msg=str(data))
            checked = _extract_field(data, ("checked_rows", "row_count", "count", "rows_checked", "total"))
            self.assertIsInstance(checked, int, msg=f"Expected int row count in {data}")
            self.assertGreaterEqual(checked, 3)

    @e2e_case(
        case_id="T1-F15-04",
        tier=1,
        features=("F-15",),
        channel="api",
        title="REST GET /api/v1/audit/verify returns valid=True and GET /api/v1/audit returns rows",
    )
    def test_audit_verify_via_rest_api(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            self._seed_audit_activity(ws, cli)

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                r_verify = srv.client.get("/api/v1/audit/verify")
                self.assertEqual(r_verify.status, 200, msg=r_verify.text)
                self.assertIs(
                    _extract_field(r_verify.json_data, ("valid", "ok", "intact")),
                    True,
                    msg=r_verify.text,
                )
                r_list = srv.client.get("/api/v1/audit")
                self.assertEqual(r_list.status, 200, msg=r_list.text)
                records = _extract_list(
                    r_list.json_data, ("records", "logs", "entries", "items", "audit_logs")
                )
                self.assertGreaterEqual(len(records), 3)

    @e2e_case(
        case_id="T1-F15-05",
        tier=1,
        features=("F-15",),
        channel="cli",
        title="Independent SQLite audit chain inspection confirms intact SHA-256 links",
    )
    def test_independent_sqlite_audit_chain_verification(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            self._seed_audit_activity(ws, cli)
            db_path = ws.data_dir / "agent_team.db"

            ok, count, msg = verify_sqlite_audit_chain(db_path)
            self.assertTrue(ok, msg=f"Independent audit chain check failed: {msg}")
            self.assertGreaterEqual(count, 3)

            res = cli.run("audit", "verify")
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            cli_count = _extract_field(
                require_json(res),
                ("checked_rows", "row_count", "count", "rows_checked", "total"),
            )
            self.assertEqual(cli_count, count)
