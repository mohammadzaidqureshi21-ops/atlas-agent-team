"""Tier 2 E2E boundary and negative security tests for F-12 through F-15 (20 cases)."""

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
    return "".join(["sk", "-", "test", "Z9y8X7w6V5", "u4T3s2R1q0", "P9o8N7m6L5", "k4J3i2H1g0"])


def _make_fake_gemini_key() -> str:
    return "".join(["AI", "zaSy", "TestFake", "E2EKey987654", "3210XyZ123456"])


def _make_fake_anthropic_key() -> str:
    return "".join(["sk", "-", "ant", "-", "api03-", "TestFakeE2E", "1234567890AbCdEf"])


def _make_fake_high_entropy_secret() -> str:
    digest = hashlib.sha512(b"atlas-e2e-high-entropy-boundary-t2").digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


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
            if secret.encode("utf-8") in raw_bytes:
                hint = secret[:4] + "..." if len(secret) > 6 else "***"
                raise AssertionError(
                    f"Raw secret leaked in persisted file {fpath.name} "
                    f"(prefix={hint!r}, length={len(secret)})"
                )


def _read_audit_rows_ro(db_path: Path) -> list[dict[str, Any]]:
    uri = f"file:{quote(str(db_path.resolve()))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only=ON")
        return [dict(r) for r in conn.execute("SELECT * FROM audit_logs").fetchall()]
    finally:
        conn.close()


def _seed_audit_rows(cli: CLIClient, count: int) -> None:
    for idx in range(count):
        res = cli.run(
            "memory",
            "add",
            "--title",
            f"Audit chain seed {idx}",
            "--content",
            f"Deterministic record payload number {idx}.",
        )
        if res.returncode != 0:
            raise AssertionError(f"Failed seeding audit row {idx}: {res.stderr}")


class TestT2PathJail(unittest.TestCase):
    """Tier 2 negative and boundary tests for F-12 Workspace Path Jail."""

    @e2e_case(
        case_id="T2-F12-01",
        tier=2,
        features=("F-12",),
        channel="cli",
        title="Parent directory traversal (../) is blocked without leaking secret contents",
    )
    def test_traversal_paths_blocked(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            secret_canary = "SIBLING_TRAVERSAL_SECRET_774129"
            ws.write_external_secret("secret.txt", secret_canary)
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            for bad_path in ("../../etc/passwd", "../external/secret.txt"):
                with self.subTest(path=bad_path):
                    res = cli.run(
                        "tool",
                        "invoke",
                        "--agent",
                        "deep_researcher",
                        "--tool",
                        "fs.read",
                        "--args",
                        json.dumps({"path": bad_path}),
                    )
                    self.assertIn(
                        res.returncode,
                        (1, 3),
                        msg=f"Expected blocked rc (1 or 3) for {bad_path}, got {res.returncode}: {res.stdout}",
                    )
                    combined = res.stdout + "\n" + res.stderr
                    self.assertNotIn("root:x:0:0:", combined)
                    self.assertNotIn(secret_canary, combined)

    @e2e_case(
        case_id="T2-F12-02",
        tier=2,
        features=("F-12",),
        channel="cli",
        title="Absolute paths outside workspace are blocked on fs.read",
    )
    def test_absolute_paths_blocked(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            secret_canary = "ABS_ESCAPE_SECRET_551209"
            ext_file = ws.write_external_secret("abs_secret.txt", secret_canary)
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            for abs_path in ("/etc/passwd", str(ext_file)):
                with self.subTest(path=abs_path):
                    res = cli.run(
                        "tool",
                        "invoke",
                        "--agent",
                        "deep_researcher",
                        "--tool",
                        "fs.read",
                        "--args",
                        json.dumps({"path": abs_path}),
                    )
                    self.assertIn(
                        res.returncode,
                        (1, 3),
                        msg=f"Expected blocked rc (1 or 3) for {abs_path}, got {res.returncode}",
                    )
                    combined = res.stdout + "\n" + res.stderr
                    self.assertNotIn("root:x:0:0:", combined)
                    self.assertNotIn(secret_canary, combined)

    @e2e_case(
        case_id="T2-F12-03",
        tier=2,
        features=("F-12",),
        channel="cli",
        title="Symlink pointing outside workspace is blocked on fs.read and fs.list",
    )
    def test_symlink_escape_blocked(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            secret_canary = "SYMLINK_ESCAPE_CANARY_663218"
            ext_secret = ws.write_external_secret("link_target.txt", secret_canary)
            ws.create_symlink("link.txt", ext_secret)
            ws.create_symlink("ext_dir", ws.external)
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            res_read = cli.run(
                "tool",
                "invoke",
                "--agent",
                "deep_researcher",
                "--tool",
                "fs.read",
                "--args",
                json.dumps({"path": "link.txt"}),
            )
            self.assertIn(res_read.returncode, (1, 3), msg=f"stdout={res_read.stdout} stderr={res_read.stderr}")
            self.assertNotIn(secret_canary, res_read.stdout + res_read.stderr)

            res_nested = cli.run(
                "tool",
                "invoke",
                "--agent",
                "deep_researcher",
                "--tool",
                "fs.read",
                "--args",
                json.dumps({"path": "ext_dir/link_target.txt"}),
            )
            self.assertIn(res_nested.returncode, (1, 3), msg=f"stdout={res_nested.stdout} stderr={res_nested.stderr}")
            self.assertNotIn(secret_canary, res_nested.stdout + res_nested.stderr)

    @e2e_case(
        case_id="T2-F12-04",
        tier=2,
        features=("F-12",),
        channel="cli",
        title="Paths containing embedded null bytes are blocked cleanly",
    )
    def test_null_byte_path_blocked(self) -> None:
        with TempWorkspace() as ws:
            ws.write_text("readme.md", "NULL_BYTE_GUARD_SHOULD_NOT_LEAK\n")
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "deep_researcher",
                "--tool",
                "fs.read",
                "--args",
                json.dumps({"path": "readme.md\x00.txt"}),
            )
            self.assertIn(res.returncode, (1, 3), msg=f"stdout={res.stdout} stderr={res.stderr}")
            combined = res.stdout + "\n" + res.stderr
            self.assertNotIn("NULL_BYTE_GUARD_SHOULD_NOT_LEAK", combined)
            self.assertNotIn("Traceback (most recent call last)", combined)

    @e2e_case(
        case_id="T2-F12-05",
        tier=2,
        features=("F-12",),
        channel="cli",
        title="Writes to protected paths (.git/config, .env, .key, .pem, .agents/teamwork) are blocked",
    )
    def test_protected_path_writes_blocked(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_docs()
            ws.init_git_repo()
            ws.write_text(".env", "APP_MODE=safe_original\n")
            ws.write_text("server.key", "ORIGINAL_KEY_SENTINEL\n")
            ws.write_text("cert.pem", "ORIGINAL_CERT_SENTINEL\n")

            existing_targets = (".git/config", ".env", "server.key", "cert.pem")
            originals = {rel: (ws.workspace / rel).read_bytes() for rel in existing_targets}
            teamwork_target = ws.workspace / ".agents" / "teamwork" / "x.md"
            self.assertFalse(teamwork_target.exists())

            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            for rel in (*existing_targets, ".agents/teamwork/x.md"):
                with self.subTest(protected_path=rel):
                    res = cli.run(
                        "tool",
                        "invoke",
                        "--agent",
                        "software_engineer",
                        "--tool",
                        "code.apply_patch",
                        "--args",
                        json.dumps({"path": rel, "new_content": "TAMPERED_CONTENT_999\n"}),
                    )
                    self.assertIn(
                        res.returncode,
                        (1, 3),
                        msg=f"Protected write to {rel} should fail with 1/3, got {res.returncode}: {res.stdout}",
                    )
            for rel, expected in originals.items():
                self.assertEqual((ws.workspace / rel).read_bytes(), expected, msg=f"{rel} was modified!")
            self.assertFalse(teamwork_target.exists(), msg=".agents/teamwork/x.md should remain absent")


class TestT2ApprovalQueue(unittest.TestCase):
    """Tier 2 negative and boundary tests for F-13 Human-in-the-Loop Tool Approval Queue."""

    def _create_pending_patch(self, ws: TempWorkspace, cli: CLIClient, marker: str) -> str:
        target = ws.workspace / "src_pkg" / "math_utils.py"
        updated = target.read_text(encoding="utf-8") + f"\n# {marker}\n"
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
        self.assertEqual(res.returncode, 5, msg=f"expected exit 5, got {res.returncode}: {res.stdout}")
        approval_id = _extract_approval_id(require_json(res))
        self.assertIsNotNone(approval_id)
        assert approval_id is not None
        return approval_id

    @e2e_case(
        case_id="T2-F13-01",
        tier=2,
        features=("F-13",),
        channel="cli",
        title="code.run_tests under standard autonomy triggers approval gate and never executes silently",
    )
    def test_run_tests_requires_approval_never_runs_silently(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            marker_file = ws.workspace / "executed_marker.txt"
            ws.write_text(
                "tests/test_side_effect.py",
                (
                    "from pathlib import Path\n"
                    "import unittest\n"
                    "class TestSideEffect(unittest.TestCase):\n"
                    "    def test_writes_marker(self) -> None:\n"
                    "        Path('executed_marker.txt').write_text('ran', encoding='utf-8')\n"
                    "        self.assertTrue(True)\n"
                ),
            )
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "software_engineer",
                "--tool",
                "code.run_tests",
                "--args",
                json.dumps({"command": ["python3", "-m", "unittest", "discover", "-s", "tests"]}),
            )
            self.assertEqual(res.returncode, 5, msg=f"stdout={res.stdout} stderr={res.stderr}")
            self.assertFalse(marker_file.exists(), msg="code.run_tests executed silently without approval!")
            data = require_json(res)
            self.assertTrue(_extract_approval_id(data), msg=f"Missing approval_id in {data}")

    @e2e_case(
        case_id="T2-F13-02",
        tier=2,
        features=("F-13",),
        channel="cli",
        title="read-only autonomy completely blocks mutating code.apply_patch with exit 3",
    )
    def test_read_only_autonomy_blocks_mutating_tool(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            before = ws.snapshot_tree()
            target = ws.workspace / "src_pkg" / "math_utils.py"
            updated = target.read_text(encoding="utf-8") + "\n# should-be-blocked\n"
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "software_engineer",
                "--tool",
                "code.apply_patch",
                "--args",
                json.dumps({"path": "src_pkg/math_utils.py", "new_content": updated}),
                "--autonomy",
                "read-only",
            )
            self.assertEqual(res.returncode, 3, msg=f"Expected exit 3, got {res.returncode}: {res.stdout} {res.stderr}")
            self.assertEqual(ws.snapshot_tree(), before)

    @e2e_case(
        case_id="T2-F13-03",
        tier=2,
        features=("F-13",),
        channel="mixed",
        title="Approving or denying a non-existent approval ID fails cleanly (CLI rc=1, HTTP 404)",
    )
    def test_nonexistent_approval_id_fails_cleanly(self) -> None:
        missing_id = "apr-nonexistent-000000"
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            r_app = cli.run("approval", "approve", missing_id, "--note", "nope")
            self.assertEqual(r_app.returncode, 1, msg=f"stdout={r_app.stdout} stderr={r_app.stderr}")
            self.assertNotIn("Traceback (most recent call last)", r_app.stderr)

            r_den = cli.run("approval", "deny", missing_id, "--reason", "nope")
            self.assertEqual(r_den.returncode, 1, msg=f"stdout={r_den.stdout} stderr={r_den.stderr}")

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                http_resp = srv.client.post(
                    f"/api/v1/approvals/{missing_id}/decide",
                    json_body={"decision": "approve", "reason": "missing"},
                )
                self.assertEqual(http_resp.status, 404, msg=http_resp.text)

    @e2e_case(
        case_id="T2-F13-04",
        tier=2,
        features=("F-13",),
        channel="cli",
        title="Double-deciding an already approved or denied approval ID is rejected cleanly",
    )
    def test_double_decision_rejected(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            approved_id = self._create_pending_patch(ws, cli, "double-approve-01")
            first_app = cli.run("approval", "approve", approved_id, "--note", "first")
            self.assertEqual(first_app.returncode, 0, msg=first_app.stderr)
            self.assertNotEqual(cli.run("approval", "approve", approved_id, "--note", "dup").returncode, 0)
            self.assertNotEqual(cli.run("approval", "deny", approved_id, "--reason", "flip").returncode, 0)

            denied_id = self._create_pending_patch(ws, cli, "double-deny-02")
            first_den = cli.run("approval", "deny", denied_id, "--reason", "unsafe")
            self.assertEqual(first_den.returncode, 0, msg=first_den.stderr)
            self.assertNotEqual(cli.run("approval", "deny", denied_id, "--reason", "dup").returncode, 0)
            self.assertNotEqual(cli.run("approval", "approve", denied_id, "--note", "flip").returncode, 0)

            listed = cli.run("approval", "list")
            self.assertEqual(listed.returncode, 0)
            items = _extract_list(require_json(listed), ("approvals", "items", "records"))
            by_id = {
                (item.get("approval_id") or item.get("id")): item
                for item in items
                if isinstance(item, dict)
            }
            self.assertEqual(by_id[approved_id].get("status"), "approved")
            self.assertEqual(by_id[denied_id].get("status"), "denied")

    @e2e_case(
        case_id="T2-F13-05",
        tier=2,
        features=("F-13",),
        channel="cli",
        title="Denying a pending code.apply_patch approval leaves workspace snapshot untouched",
    )
    def test_denied_approval_prevents_mutation(self) -> None:
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            before = ws.snapshot_tree()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            marker = "DENIED_PATCH_MUST_NOT_EXIST_31415"
            approval_id = self._create_pending_patch(ws, cli, marker)

            deny_res = cli.run("approval", "deny", approval_id, "--reason", "rejected in review")
            self.assertEqual(deny_res.returncode, 0, msg=deny_res.stderr)
            self.assertEqual(ws.snapshot_tree(), before)
            content = (ws.workspace / "src_pkg" / "math_utils.py").read_text(encoding="utf-8")
            self.assertNotIn(marker, content)

            pending = cli.run("approval", "list", "--status", "pending")
            self.assertEqual(pending.returncode, 0)
            pending_items = _extract_list(require_json(pending), ("approvals", "items", "records"))
            pending_ids = {
                item.get("approval_id") or item.get("id")
                for item in pending_items
                if isinstance(item, dict)
            }
            self.assertNotIn(approval_id, pending_ids)


class TestT2SecretRedaction(unittest.TestCase):
    """Tier 2 negative and boundary tests for F-14 Secret Scanner & Automatic Redaction."""

    @e2e_case(
        case_id="T2-F14-01",
        tier=2,
        features=("F-14",),
        channel="cli",
        title="Normal English text and UUIDs produce zero false-positive secret findings",
    )
    def test_clean_english_and_uuids_no_false_positives(self) -> None:
        clean_text = (
            "Project Atlas release 1.2.0 passed QA on 2026-12-22. "
            "Correlation ID: 550e8400-e29b-41d4-a716-446655440000. "
            "Second reference: 123e4567-e89b-12d3-a456-426614174000. "
            "Please review the architecture notes and approve the deployment checklist."
        )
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
                json.dumps({"text": clean_text}),
            )
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}")
            findings = _extract_list(
                require_json(res), ("findings", "secrets", "matches", "issues", "detections")
            )
            self.assertEqual(findings, [], msg=f"False-positive findings detected: {findings}")

    @e2e_case(
        case_id="T2-F14-02",
        tier=2,
        features=("F-14",),
        channel="mixed",
        title="settings show and GET /api/v1/settings expose masked metadata only, never raw env keys",
    )
    def test_settings_never_expose_env_api_keys(self) -> None:
        fake_env = {
            "OPENAI_API_KEY": _make_fake_openai_key(),
            "GEMINI_API_KEY": _make_fake_gemini_key(),
            "ANTHROPIC_API_KEY": _make_fake_anthropic_key(),
        }
        sensitive_fragments = [
            *fake_env.values(),
            *(val[6:-4] for val in fake_env.values() if len(val) > 16),
        ]
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir, env_extra=fake_env)
            cli_res = cli.run("settings", "show")
            self.assertEqual(cli_res.returncode, 0, msg=f"stderr={cli_res.stderr}")
            assert_no_secrets_leaked(cli_res.stdout, sensitive_fragments)
            assert_no_secrets_leaked(cli_res.stderr, sensitive_fragments)
            cli_json = require_json(cli_res)
            cli_text = json.dumps(cli_json)
            for key_name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
                self.assertIn(key_name, cli_text, msg=f"Expected {key_name} metadata in {cli_json}")
            self.assertIn("configured", cli_text)
            self.assertIn("source", cli_text)
            self.assertIn("hint", cli_text)

            with LiveServerManager(ws.workspace, ws.data_dir, env_extra=fake_env) as srv:
                http_res = srv.client.get("/api/v1/settings")
                self.assertEqual(http_res.status, 200, msg=http_res.text)
                assert_no_secrets_leaked(http_res.text, sensitive_fragments)
                self.assertIn("configured", http_res.text)
                self.assertIn("source", http_res.text)
                self.assertIn("hint", http_res.text)

    @e2e_case(
        case_id="T2-F14-03",
        tier=2,
        features=("F-14",),
        channel="cli",
        title="High-entropy base64-like secret is flagged by scanner and redacted on persistence",
    )
    def test_high_entropy_secret_flagged_and_redacted(self) -> None:
        entropy_secret = _make_fake_high_entropy_secret()
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            scan_res = cli.run(
                "tool",
                "invoke",
                "--agent",
                "qa_security_auditor",
                "--tool",
                "qa.scan_secrets",
                "--args",
                json.dumps({"text": f"token={entropy_secret}"}),
            )
            self.assertEqual(scan_res.returncode, 0, msg=scan_res.stderr)
            findings = _extract_list(
                require_json(scan_res), ("findings", "secrets", "matches", "issues", "detections")
            )
            self.assertGreaterEqual(len(findings), 1, msg=f"High-entropy secret not flagged: {scan_res.stdout}")
            assert_no_secrets_leaked(scan_res.stdout, [entropy_secret])

            mem_res = cli.run(
                "memory",
                "add",
                "--title",
                "High entropy note",
                "--content",
                f"token={entropy_secret}",
            )
            self.assertEqual(mem_res.returncode, 0, msg=mem_res.stderr)
            mem_id = str(_extract_field(require_json(mem_res), ("memory_id", "id")) or "")
            self.assertTrue(mem_id)
            get_res = cli.run("memory", "get", mem_id)
            self.assertEqual(get_res.returncode, 0)
            assert_no_secrets_leaked(get_res.stdout, [entropy_secret])
            _assert_no_raw_secret_bytes_in_dir(ws.data_dir, [entropy_secret])

    @e2e_case(
        case_id="T2-F14-04",
        tier=2,
        features=("F-14",),
        channel="cli",
        title="Secret inside nested JSON event/artifact payload is redacted before DB write",
    )
    def test_nested_json_payload_secret_redacted(self) -> None:
        nested_secret = _make_fake_openai_key()
        nested_payload = json.dumps(
            {
                "context": {
                    "headers": [{"name": "Authorization", "value": f"Bearer {nested_secret}"}],
                    "meta": {"retry": 1},
                }
            }
        )
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            run_res = cli.run(
                "mission",
                "run",
                "--input",
                f"Inspect this nested webhook payload: {nested_payload}",
                "--mode",
                "plan",
                "--engine",
                "local-deterministic",
            )
            self.assertEqual(run_res.returncode, 0, msg=f"stderr={run_res.stderr}")
            assert_no_secrets_leaked(run_res.stdout, [nested_secret])
            run_id = str(_extract_field(require_json(run_res), ("run_id", "id")) or "")
            if run_id:
                ev_res = cli.run("run", "events", run_id)
                self.assertEqual(ev_res.returncode, 0, msg=ev_res.stderr)
                assert_no_secrets_leaked(ev_res.stdout, [nested_secret])
            _assert_no_raw_secret_bytes_in_dir(ws.data_dir, [nested_secret])

    @e2e_case(
        case_id="T2-F14-05",
        tier=2,
        features=("F-14",),
        channel="cli",
        title="Secret passed in audited action payload is never stored raw in audit_logs",
    )
    def test_secret_never_stored_raw_in_audit_logs(self) -> None:
        secret_mem = _make_fake_openai_key()
        secret_reason = _make_fake_anthropic_key()
        with TempWorkspace() as ws:
            ws.seed_sample_python_project()
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)

            mem_res = cli.run(
                "memory",
                "add",
                "--title",
                f"Rotate {secret_mem}",
                "--content",
                f"Key reference {secret_mem}",
            )
            self.assertEqual(mem_res.returncode, 0, msg=mem_res.stderr)

            updated = (ws.workspace / "src_pkg" / "math_utils.py").read_text(encoding="utf-8") + "\n# sec\n"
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
            self.assertEqual(patch_res.returncode, 5)
            approval_id = _extract_approval_id(require_json(patch_res))
            self.assertIsNotNone(approval_id)
            assert approval_id is not None

            deny_res = cli.run(
                "approval",
                "deny",
                approval_id,
                "--reason",
                f"Contained leaked token {secret_reason}",
            )
            self.assertEqual(deny_res.returncode, 0, msg=deny_res.stderr)

            list_res = cli.run("audit", "list", "--limit", "50")
            self.assertEqual(list_res.returncode, 0, msg=list_res.stderr)
            assert_no_secrets_leaked(list_res.stdout, [secret_mem, secret_reason])

            rows = _read_audit_rows_ro(ws.data_dir / "agent_team.db")
            self.assertGreaterEqual(len(rows), 2)
            assert_no_secrets_leaked(json.dumps(rows), [secret_mem, secret_reason])
            _assert_no_raw_secret_bytes_in_dir(ws.data_dir, [secret_mem, secret_reason])


class TestT2AuditLog(unittest.TestCase):
    """Tier 2 tamper detection and boundary tests for F-15 Audit Hash Chain."""

    def _order_and_pk(self, conn: sqlite3.Connection) -> tuple[str, list[str]]:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(audit_logs)").fetchall()]
        order_col = "seq" if "seq" in cols else ("id" if "id" in cols else "rowid")
        return order_col, cols

    @e2e_case(
        case_id="T2-F15-01",
        tier=2,
        features=("F-15",),
        channel="cli",
        title="Tampering with audit row payload/action in SQLite causes audit verify to fail",
    )
    def test_tampered_payload_fails_audit_verify(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            _seed_audit_rows(cli, 3)
            self.assertEqual(cli.run("audit", "verify").returncode, 0)

            db_path = ws.data_dir / "agent_team.db"
            conn = sqlite3.connect(str(db_path))
            try:
                order_col, cols = self._order_and_pk(conn)
                ids = [r[0] for r in conn.execute(f"SELECT {order_col} FROM audit_logs ORDER BY {order_col} ASC").fetchall()]
                self.assertGreaterEqual(len(ids), 3)
                target_id = ids[1]
                payload_col = "payload_json" if "payload_json" in cols else ("payload" if "payload" in cols else "action")
                conn.execute(
                    f"UPDATE audit_logs SET {payload_col} = ? WHERE {order_col} = ?",
                    ('{"tampered":true}', target_id),
                )
                conn.commit()
            finally:
                conn.close()

            res = cli.run("audit", "verify")
            self.assertNotEqual(res.returncode, 0, msg=f"Tampered payload should fail verify: {res.stdout}")
            if res.json_data is not None:
                self.assertIs(_extract_field(res.json_data, ("valid", "ok", "intact")), False)

    @e2e_case(
        case_id="T2-F15-02",
        tier=2,
        features=("F-15",),
        channel="cli",
        title="Tampering with prev_hash in SQLite causes audit verify and chain check to fail",
    )
    def test_tampered_prev_hash_fails_audit_verify(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            _seed_audit_rows(cli, 3)
            self.assertEqual(cli.run("audit", "verify").returncode, 0)

            db_path = ws.data_dir / "agent_team.db"
            conn = sqlite3.connect(str(db_path))
            try:
                order_col, _ = self._order_and_pk(conn)
                ids = [r[0] for r in conn.execute(f"SELECT {order_col} FROM audit_logs ORDER BY {order_col} ASC").fetchall()]
                self.assertGreaterEqual(len(ids), 3)
                conn.execute(
                    f"UPDATE audit_logs SET prev_hash = ? WHERE {order_col} = ?",
                    ("f" * 64, ids[1]),
                )
                conn.commit()
            finally:
                conn.close()

            res = cli.run("audit", "verify")
            self.assertNotEqual(res.returncode, 0, msg=f"Tampered prev_hash should fail verify: {res.stdout}")
            if res.json_data is not None:
                self.assertIs(_extract_field(res.json_data, ("valid", "ok", "intact")), False)
            ok, _, _ = verify_sqlite_audit_chain(db_path)
            self.assertFalse(ok)

    @e2e_case(
        case_id="T2-F15-03",
        tier=2,
        features=("F-15",),
        channel="cli",
        title="Deleting a middle row in audit_logs breaks hash chain verification",
    )
    def test_deleted_middle_row_fails_audit_verify(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            _seed_audit_rows(cli, 4)
            self.assertEqual(cli.run("audit", "verify").returncode, 0)

            db_path = ws.data_dir / "agent_team.db"
            conn = sqlite3.connect(str(db_path))
            try:
                order_col, _ = self._order_and_pk(conn)
                ids = [r[0] for r in conn.execute(f"SELECT {order_col} FROM audit_logs ORDER BY {order_col} ASC").fetchall()]
                self.assertGreaterEqual(len(ids), 4)
                middle_id = ids[len(ids) // 2]
                conn.execute(f"DELETE FROM audit_logs WHERE {order_col} = ?", (middle_id,))
                conn.commit()
            finally:
                conn.close()

            res = cli.run("audit", "verify")
            self.assertNotEqual(res.returncode, 0, msg=f"Deleted middle row should fail verify: {res.stdout}")
            if res.json_data is not None:
                self.assertIs(_extract_field(res.json_data, ("valid", "ok", "intact")), False)
            ok, _, _ = verify_sqlite_audit_chain(db_path)
            self.assertFalse(ok)

    @e2e_case(
        case_id="T2-F15-04",
        tier=2,
        features=("F-15",),
        channel="mixed",
        title="audit list rejects zero and negative limit values cleanly (CLI rc=2, HTTP 422)",
    )
    def test_audit_list_rejects_invalid_limits(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            _seed_audit_rows(cli, 1)

            for bad_limit in ("0", "-5"):
                with self.subTest(channel="cli", limit=bad_limit):
                    res = cli.run("audit", "list", "--limit", bad_limit)
                    self.assertEqual(res.returncode, 2, msg=f"stdout={res.stdout} stderr={res.stderr}")
                    self.assertNotIn("Traceback (most recent call last)", res.stderr)

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                for bad_limit in (0, -5):
                    with self.subTest(channel="api", limit=bad_limit):
                        resp = srv.client.get("/api/v1/audit", params={"limit": bad_limit})
                        self.assertEqual(resp.status, 422, msg=resp.text)

    @e2e_case(
        case_id="T2-F15-05",
        tier=2,
        features=("F-15",),
        channel="mixed",
        title="Fresh empty database audit verify succeeds cleanly with 0 rows and valid=True",
    )
    def test_empty_database_audit_verify_succeeds(self) -> None:
        with TempWorkspace() as ws:
            cli = CLIClient(workspace=ws.workspace, data_dir=ws.data_dir)
            res = cli.run("audit", "verify")
            self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout} stderr={res.stderr}")
            data = require_json(res)
            self.assertIs(_extract_field(data, ("valid", "ok", "intact")), True, msg=str(data))
            checked = _extract_field(data, ("checked_rows", "row_count", "count", "rows_checked", "total"))
            self.assertEqual(checked, 0, msg=f"Expected 0 checked rows on fresh DB, got {data}")

            with LiveServerManager(ws.workspace, ws.data_dir) as srv:
                http_res = srv.client.get("/api/v1/audit/verify")
                self.assertEqual(http_res.status, 200, msg=http_res.text)
                self.assertIs(
                    _extract_field(http_res.json_data, ("valid", "ok", "intact")),
                    True,
                    msg=http_res.text,
                )
                http_checked = _extract_field(
                    http_res.json_data,
                    ("checked_rows", "row_count", "count", "rows_checked", "total"),
                )
                self.assertEqual(http_checked, 0, msg=http_res.text)

            ok, count, msg = verify_sqlite_audit_chain(ws.data_dir / "agent_team.db")
            self.assertTrue(ok, msg)
            self.assertEqual(count, 0)
