"""Security and concurrency tests for M1 ApprovalService."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agent_team.db import Database
from agent_team.security.approvals import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ApprovalService,
    ApprovalStateError,
    ApprovalValidationError,
)


class TestApprovalService(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "approvals.db"
        self.db = Database(self.db_path)
        self.db.migrate()
        self.svc = ApprovalService(self.db, default_ttl_seconds=3600)

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_approve_deny_variants_and_double_decision_rejected(self) -> None:
        for raw_decision, expected_status in (
            ("approve", "approved"),
            ("APPROVED", "approved"),
            ("deny", "denied"),
            ("Denied", "denied"),
        ):
            with self.subTest(decision=raw_decision):
                rec = self.svc.request(
                    run_id=None,
                    step_id=None,
                    agent_id="software_engineer",
                    tool_name="code.apply_patch",
                    risk_tier="write_local",
                    args_preview={"path": "app.py"},
                    reason="Patch file",
                )
                decided = self.svc.decide(rec.approval_id, raw_decision, note="checked")
                self.assertEqual(decided.status, expected_status)
                self.assertIsNotNone(decided.decided_at)

                # Same and opposite double decisions fail cleanly.
                with self.assertRaises(ApprovalStateError):
                    self.svc.decide(rec.approval_id, raw_decision)
                opposite = "deny" if expected_status == "approved" else "approve"
                with self.assertRaises(ApprovalStateError):
                    self.svc.decide(rec.approval_id, opposite)

        rec2 = self.svc.request(
            None, None, "software_engineer", "code.run_tests", "exec_local", {}, "Run suite"
        )
        with self.assertRaises(ApprovalValidationError):
            self.svc.decide(rec2.approval_id, "maybe")
        with self.assertRaises(ApprovalNotFoundError):
            self.svc.get("apr_nonexistent")

    def test_lazy_expiry_persists_and_expire_stale(self) -> None:
        t0 = datetime(2026, 12, 22, 12, 0, 0, tzinfo=UTC)
        exp = t0 + timedelta(minutes=5)
        after = t0 + timedelta(minutes=10)

        # Lazy expiry inside decide() commits status='expired' + audit row BEFORE raising.
        r1 = self.svc.request(
            None,
            None,
            "software_engineer",
            "code.apply_patch",
            "write_local",
            {"path": "a.py"},
            "Patch",
            expires_at=exp,
        )
        with self.assertRaises(ApprovalExpiredError):
            self.svc.decide(r1.approval_id, "approve", now=after)
        self.assertEqual(self.svc.get(r1.approval_id, now=after).status, "expired")
        audit_actions = [a.action for a in self.db.list_audit_logs()]
        self.assertIn("approval.expired", audit_actions)

        # Lazy expiry on get(), list_pending(), and verify_payload().
        r2 = self.svc.request(
            None, None, "software_engineer", "code.run_tests", "exec_local", {"x": 1}, "Test", expires_at=exp
        )
        self.assertEqual(self.svc.get(r2.approval_id, now=after).status, "expired")

        r3 = self.svc.request(
            None, None, "software_engineer", "code.run_tests", "exec_local", {"x": 2}, "Test", expires_at=exp
        )
        self.assertEqual([r.approval_id for r in self.svc.list_pending(now=after)], [])
        self.assertEqual(self.svc.get(r3.approval_id, now=after).status, "expired")

        r4 = self.svc.request(
            None, None, "software_engineer", "code.run_tests", "exec_local", {"x": 3}, "Test", expires_at=exp
        )
        self.assertFalse(self.svc.verify_payload(r4.approval_id, {"x": 3}, require_approved=False, now=after))
        self.assertEqual(self.svc.get(r4.approval_id, now=after).status, "expired")

        # Explicit expire_stale().
        r5 = self.svc.request(
            None, None, "software_engineer", "code.run_tests", "exec_local", {"x": 4}, "Test", expires_at=exp
        )
        self.assertEqual(self.svc.expire_stale(now=after), 1)
        self.assertEqual(self.svc.get(r5.approval_id, now=after).status, "expired")

    def test_naive_datetime_rejected(self) -> None:
        naive = datetime(2026, 12, 22, 12, 0, 0)
        with self.assertRaises(ApprovalValidationError):
            self.svc.request(
                None, None, "software_engineer", "code.run_tests", "exec_local", {}, "Test", expires_at=naive
            )
        rec = self.svc.request(
            None, None, "software_engineer", "code.run_tests", "exec_local", {}, "Test"
        )
        with self.assertRaises(ApprovalValidationError):
            self.svc.decide(rec.approval_id, "approve", now=naive)
        with self.assertRaises(ApprovalValidationError):
            self.svc.get(rec.approval_id, now="2026-12-22T12:00:00")

    def test_canonical_payload_binding_and_fail_closed(self) -> None:
        rec = self.svc.request(
            None,
            None,
            "software_engineer",
            "code.apply_patch",
            "write_local",
            args_preview="Patch main.py",
            reason="Fix bug",
            args={"b": 2, "a": {"z": True, "y": [1, 2]}},
        )
        self.assertEqual(rec.args_preview, {"text": "Patch main.py"})
        # Pending approval fails closed when require_approved=True.
        self.assertFalse(
            self.svc.verify_payload(rec.approval_id, {"a": {"y": [1, 2], "z": True}, "b": 2})
        )
        self.svc.decide(rec.approval_id, "approve")
        # Key-order invariance passes!
        self.assertTrue(
            self.svc.verify_payload(rec.approval_id, {"a": {"y": [1, 2], "z": True}, "b": 2})
        )
        # Tampered argument fails closed.
        self.assertFalse(
            self.svc.verify_payload(rec.approval_id, {"a": {"y": [1, 3], "z": True}, "b": 2})
        )
        # Unserializable argument fails closed.
        self.assertFalse(self.svc.verify_payload(rec.approval_id, {"bad": {1, 2}}))

        # Unbound approval (args=None and args_preview=None) always fails closed.
        unbound = self.svc.request(
            None, None, "software_engineer", "code.run_tests", "exec_local", None, "Unbound"
        )
        self.assertIsNone(unbound.args_sha256)
        self.svc.decide(unbound.approval_id, "approve")
        self.assertFalse(self.svc.verify_payload(unbound.approval_id, None))
        self.assertFalse(self.svc.verify_payload(unbound.approval_id, {}))

        # Denied approval fails closed.
        denied = self.svc.request(
            None, None, "software_engineer", "code.run_tests", "exec_local", {"ok": True}, "Deny me"
        )
        self.svc.decide(denied.approval_id, "deny")
        self.assertFalse(self.svc.verify_payload(denied.approval_id, {"ok": True}))

        # mark_executed transitions approved -> executed once.
        executed = self.svc.mark_executed(rec.approval_id)
        self.assertEqual(executed.status, "executed")
        with self.assertRaises(ApprovalStateError):
            self.svc.mark_executed(rec.approval_id)

    def test_secret_redaction_in_approvals_and_audit_logs(self) -> None:
        synth_key = "sk-" + "proj-" + "1234567890abcdefghijklmnopQRST"
        rec = self.svc.request(
            None,
            None,
            "software_engineer",
            "code.apply_patch",
            "write_local",
            args_preview={"api_key": synth_key, "path": "cfg.py"},
            reason=f"Need key {synth_key}",
            args={"api_key": synth_key, "path": "cfg.py"},
        )
        self.svc.decide(rec.approval_id, "approve", note=f"Approved with {synth_key}")
        fetched = self.svc.get(rec.approval_id)
        serialized_approval = fetched.model_dump_json()
        self.assertNotIn(synth_key, serialized_approval)

        audit_dump = json.dumps([a.model_dump() for a in self.db.list_audit_logs()])
        self.assertNotIn(synth_key, audit_dump)
        self.assertTrue(self.db.verify_audit_chain().ok)

    def test_concurrent_decide_race_ten_threads(self) -> None:
        rec = self.svc.request(
            None,
            None,
            "software_engineer",
            "code.apply_patch",
            "write_local",
            {"path": "race.py"},
            "Concurrency test",
        )
        barrier = threading.Barrier(10)
        wins: list[str] = []
        losses: list[ApprovalStateError] = []
        unexpected: list[BaseException] = []
        lock = threading.Lock()

        def racer(idx: int) -> None:
            decision = "approve" if idx % 2 == 0 else "deny"
            try:
                barrier.wait()
                res = self.svc.decide(rec.approval_id, decision, actor=f"op-{idx}")
                with lock:
                    wins.append(res.status)
            except ApprovalStateError as exc:
                with lock:
                    losses.append(exc)
            except BaseException as exc:
                with lock:
                    unexpected.append(exc)

        threads = [threading.Thread(target=racer, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(unexpected, [])
        self.assertEqual(len(wins), 1)
        self.assertEqual(len(losses), 9)

        audits = [
            a
            for a in self.db.list_audit_logs()
            if a.target == rec.approval_id and a.action in ("approval.approved", "approval.denied")
        ]
        self.assertEqual(len(audits), 1)
        chain = self.db.verify_audit_chain()
        self.assertTrue(chain.ok, msg=chain.reason)


if __name__ == "__main__":
    unittest.main()
