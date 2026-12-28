"""Unit tests for M1 Database schema, FTS5 Devanagari search, CRUD, and audit hash chain."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from agent_team.db import (
    GENESIS_HASH,
    Database,
    canonical_json,
    escape_fts_query,
)

EXPECTED_RELATIONAL_TABLES = {
    "schema_migrations",
    "projects",
    "goals",
    "missions",
    "tasks",
    "task_deps",
    "runs",
    "steps",
    "messages",
    "artifacts",
    "approvals",
    "memories",
    "sops",
    "schedules",
    "audit_logs",
    "events",
    "settings_meta",
}
EXPECTED_FTS_TABLES = {"memories_fts", "workspace_chunks_fts"}


class TestDatabaseAndFTS(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "atlas.db"
        self.db = Database(self.db_path)
        self.db.migrate()

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_tables_pragmas_and_migration_idempotency(self) -> None:
        names = self.db.table_names()
        self.assertTrue(EXPECTED_RELATIONAL_TABLES.issubset(names))
        self.assertTrue(EXPECTED_FTS_TABLES.issubset(names))
        self.assertTrue(self.db.ping())

        # Re-running migrate() is idempotent.
        m1 = self.db.migrate()
        m2 = self.db.migrate()
        self.assertEqual(len(m1), 1)
        self.assertEqual(m1, m2)

        with sqlite3.connect(self.db_path) as raw:
            jm = raw.execute("PRAGMA journal_mode").fetchone()[0]
            self.assertEqual(jm.lower(), "wal")

        with self.db.transaction() as conn:
            self.assertEqual(conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            self.assertEqual(conn.execute("PRAGMA busy_timeout").fetchone()[0], 5000)
            self.assertEqual(conn.execute("PRAGMA synchronous").fetchone()[0], 1)

    def test_migration_checksum_tamper_detection(self) -> None:
        with sqlite3.connect(self.db_path) as raw:
            raw.execute(
                "UPDATE schema_migrations SET checksum = ? WHERE version = 1",
                ("f" * 64,),
            )
            raw.commit()
        with self.assertRaises(RuntimeError):
            self.db.migrate()

    def test_nested_savepoint_rollback(self) -> None:
        with self.db.transaction():
            self.db.create_project("Outer", "/tmp/ws", project_id="prj_outer")
            try:
                with self.db.transaction():
                    self.db.create_project("Inner", "/tmp/ws2", project_id="prj_inner")
                    raise RuntimeError("abort inner only")
            except RuntimeError:
                pass
        self.assertIsNotNone(self.db.get_project("prj_outer"))
        self.assertIsNone(self.db.get_project("prj_inner"))

    def test_crud_across_core_tables_and_db_constraints(self) -> None:
        proj = self.db.create_project("Atlas", "/tmp/ws", description="Main workspace")
        goal = self.db.create_goal("Ship M1", project_id=proj.project_id, priority=1)
        self.assertEqual(self.db.update_goal_status(goal.goal_id, "completed").status, "completed")  # type: ignore[union-attr]

        mission = self.db.create_mission(
            "मेरा प्रोजेक्ट प्लान बनाओ",
            "Create my project plan",
            "team",
            input_language="hi-deva",
            project_id=proj.project_id,
            goal_id=goal.goal_id,
        )
        t1 = self.db.create_task("Research", mission_id=mission.mission_id, agent_id="deep_researcher")
        t2 = self.db.create_task(
            "Implement",
            mission_id=mission.mission_id,
            agent_id="software_engineer",
            depends_on=[t1.task_id],
        )
        self.assertEqual(self.db.get_task(t2.task_id).depends_on, [t1.task_id])  # type: ignore[union-attr]

        run = self.db.create_run("team", mission_id=mission.mission_id)
        step = self.db.create_step(run.run_id, "chief_of_staff", task_id=t1.task_id)
        self.assertIsNotNone(self.db.update_step(step.step_id, status="completed", tokens_used=42))

        synth_key = "sk-" + "proj-" + "aB12cD34eF56gH78iJ90kL"
        msg = self.db.create_message(
            "agent", "chief_of_staff", f"Leaked {synth_key}", run_id=run.run_id, step_id=step.step_id
        )
        self.assertNotIn(synth_key, msg.content)
        self.assertIn("[REDACTED:openai_key]", msg.content)

        art = self.db.create_artifact(
            "report.md",
            f"Summary with {synth_key}",
            run_id=run.run_id,
            step_id=step.step_id,
            agent_id="chief_of_staff",
        )
        self.assertNotIn(synth_key, art.content)
        self.assertEqual(len(art.sha256), 64)

        evt = self.db.append_event(run.run_id, "step.done", {"api_key": synth_key})
        self.assertNotIn(synth_key, json.dumps(evt.payload))
        self.assertEqual(len(self.db.list_events(run.run_id)), 1)

        sop = self.db.create_sop("Release SOP", "Step 1", tags=["release"])
        sop_v2 = self.db.update_sop(sop.sop_id, content="Step 1 and 2")
        self.assertEqual(sop_v2.version, 2)  # type: ignore[union-attr]

        sched = self.db.create_schedule("Weekly review", "2026-12-29T10:00:00Z")
        self.assertEqual(sched.delivery_mode, "record-only")

        # Database CHECK constraints enforce honesty invariants even on raw SQL.
        with sqlite3.connect(self.db_path) as raw:
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute(
                    """
                    INSERT INTO runs (
                        run_id, mode, is_simulated, created_at, updated_at
                    ) VALUES ('bad_sim', 'team', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                    """
                )
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute(
                    """
                    INSERT INTO runs (
                        run_id, mode, output_language, created_at, updated_at
                    ) VALUES ('bad_lang', 'team', 'hi', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                    """
                )
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute(
                    """
                    INSERT INTO runs (
                        run_id, mode, execution_engine, provider, created_at, updated_at
                    ) VALUES (
                        'bad_prov', 'team', 'local-deterministic', 'openai',
                        '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
                    )
                    """
                )
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute(
                    """
                    INSERT INTO schedules (
                        schedule_id, title, due_at, delivery_mode, created_at, updated_at
                    ) VALUES (
                        'bad_sch', 'Push', '2026-01-01T00:00:00Z', 'push',
                        '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
                    )
                    """
                )

    def test_memories_and_workspace_chunks_fts5_english_and_devanagari(self) -> None:
        m_en = self.db.create_memory(
            "Deployment checklist",
            "Always run automated verification before releasing updates.",
            tags=["ops", "release"],
        )
        m_hi = self.db.create_memory(
            "योजना दस्तावेज़",
            "यह परियोजना समीक्षा और सुरक्षा परीक्षण की जानकारी है।",
            tags=["hindi"],
        )

        # English Porter stemming: "released" matches "releasing".
        hits_en = self.db.search_memories("released")
        self.assertEqual([h.memory_id for h in hits_en], [m_en.memory_id])

        # Devanagari exact word with matras stays intact!
        hits_hi = self.db.search_memories("परियोजना")
        self.assertEqual([h.memory_id for h in hits_hi], [m_hi.memory_id])

        # Devanagari prefix search.
        hits_hi_prefix = self.db.search_memories("सुरक्ष", prefix=True)
        self.assertEqual([h.memory_id for h in hits_hi_prefix], [m_hi.memory_id])

        # Update trigger syncs FTS index without stale tokens.
        self.db.update_memory(m_en.memory_id, content="Completely rewritten architecture note.")
        self.assertEqual(self.db.search_memories("verification"), [])
        self.assertEqual(len(self.db.search_memories("architecture")), 1)

        # Delete trigger removes row from FTS index.
        self.assertTrue(self.db.delete_memory(m_en.memory_id))
        self.assertEqual(self.db.search_memories("architecture"), [])

        # Workspace chunks FTS5 with English + Devanagari.
        self.db.replace_workspace_chunks(
            "docs/guide.md",
            [
                {"start_line": 1, "end_line": 5, "content": "FastAPI router with C++ note foo:bar"},
                {"start_line": 6, "end_line": 10, "content": "सुरक्षा और निगरानी नियम a-b"},
            ],
        )
        self.assertEqual(len(self.db.search_workspace_chunks("C++")), 1)
        self.assertEqual(len(self.db.search_workspace_chunks("foo:bar")), 1)
        self.assertEqual(len(self.db.search_workspace_chunks("a-b")), 1)
        self.assertEqual(len(self.db.search_workspace_chunks("निगरानी")), 1)

        # Special FTS5 edge-case inputs must never raise syntax errors.
        for tricky in ('NOT', 'a OR', '"unclosed', '""', '---', '   ', '***'):
            with self.subTest(query=tricky):
                _ = escape_fts_query(tricky)
                res = self.db.search_memories(tricky)
                self.assertIsInstance(res, list)

        self.assertTrue(self.db.check_fts_integrity())

    def test_settings_meta_blocks_secret_keys(self) -> None:
        self.db.set_setting_meta("ui_theme", "dark")
        self.db.set_setting_meta("api_key_configured", "false")
        self.assertEqual(self.db.get_setting_meta("ui_theme").value, "dark")  # type: ignore[union-attr]
        for forbidden in (
            "openai_api_key",
            "GEMINI_API_KEY",
            "api_token",
            "client_secret",
            "db_password",
            "private_key",
            "token",
            "password",
        ):
            with self.subTest(key=forbidden), self.assertRaises(ValueError):
                self.db.set_setting_meta(forbidden, "value")


class TestAuditHashChain(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "audit.db"
        self.db = Database(self.db_path)
        self.db.migrate()

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_empty_and_sequential_chain_plus_redaction(self) -> None:
        empty = self.db.verify_audit_chain()
        self.assertTrue(empty.ok)
        self.assertEqual(empty.checked_count, 0)
        self.assertEqual(empty.last_hash, GENESIS_HASH)

        synth_secret = "sk-" + "ant-" + "api03-1234567890abcdefghijklmnop"
        a1 = self.db.append_audit("user", "login", f"target:{synth_secret}", {"token": synth_secret})
        a2 = self.db.append_audit("agent", "tool.run", "fs.read", {"path": "README.md"})
        self.assertEqual(a1.seq, 1)
        self.assertEqual(a1.prev_hash, GENESIS_HASH)
        self.assertEqual(a2.seq, 2)
        self.assertEqual(a2.prev_hash, a1.row_hash)
        self.assertNotIn(synth_secret, a1.target)
        self.assertNotIn(synth_secret, json.dumps(a1.payload))

        verified = self.db.verify_audit_chain()
        self.assertTrue(verified.ok)
        self.assertEqual(verified.checked_count, 2)
        self.assertEqual(verified.last_hash, a2.row_hash)

    def test_multithreaded_and_two_connection_stress(self) -> None:
        db2 = Database(self.db_path)
        try:
            errors: list[BaseException] = []
            barrier = threading.Barrier(6)

            def writer(target_db: Database, idx: int) -> None:
                try:
                    barrier.wait()
                    for j in range(10):
                        target_db.append_audit(f"worker-{idx}", "stress.write", f"item-{j}", {"i": idx, "j": j})
                except BaseException as exc:
                    errors.append(exc)

            threads = [
                threading.Thread(target=writer, args=(self.db if i < 3 else db2, i))
                for i in range(6)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            result = self.db.verify_audit_chain()
            self.assertTrue(result.ok, msg=result.reason)
            self.assertEqual(result.checked_count, 60)
        finally:
            db2.close()

    def _seed_three_rows(self) -> None:
        self.db.append_audit("sys", "ev1", "t1", {"b": 2, "a": 1})
        self.db.append_audit("sys", "ev2", "t2", {"x": "ok"})
        self.db.append_audit("sys", "ev3", "t3", {"y": 3})

    def test_tamper_head_deletion(self) -> None:
        self._seed_three_rows()
        with sqlite3.connect(self.db_path) as raw:
            raw.execute("DELETE FROM audit_logs WHERE seq = 1")
            raw.commit()
        res = self.db.verify_audit_chain()
        self.assertFalse(res.ok)
        self.assertEqual(res.error_seq, 2)

    def test_tamper_middle_deletion(self) -> None:
        self._seed_three_rows()
        with sqlite3.connect(self.db_path) as raw:
            raw.execute("DELETE FROM audit_logs WHERE seq = 2")
            raw.commit()
        res = self.db.verify_audit_chain()
        self.assertFalse(res.ok)
        self.assertEqual(res.error_seq, 3)

    def test_tamper_tail_deletion(self) -> None:
        self._seed_three_rows()
        with sqlite3.connect(self.db_path) as raw:
            raw.execute("DELETE FROM audit_logs WHERE seq = 3")
            raw.commit()
        res = self.db.verify_audit_chain()
        self.assertFalse(res.ok)
        self.assertEqual(res.error_seq, 3)

    def test_tamper_full_wipe(self) -> None:
        self._seed_three_rows()
        with sqlite3.connect(self.db_path) as raw:
            raw.execute("DELETE FROM audit_logs")
            raw.commit()
        res = self.db.verify_audit_chain()
        self.assertFalse(res.ok)
        self.assertEqual(res.checked_count, 0)
        self.assertEqual(res.expected_head_seq, 3)

    def test_tamper_column_edit(self) -> None:
        self._seed_three_rows()
        with sqlite3.connect(self.db_path) as raw:
            raw.execute("UPDATE audit_logs SET actor = 'evil' WHERE seq = 2")
            raw.commit()
        res = self.db.verify_audit_chain()
        self.assertFalse(res.ok)
        self.assertEqual(res.error_seq, 2)

    def test_tamper_json_key_reorder(self) -> None:
        self._seed_three_rows()
        non_canonical = json.dumps({"b": 2, "a": 1}, separators=(",", ":"))
        self.assertNotEqual(non_canonical, canonical_json({"b": 2, "a": 1}))
        with sqlite3.connect(self.db_path) as raw:
            raw.execute("UPDATE audit_logs SET payload_json = ? WHERE seq = 1", (non_canonical,))
            raw.commit()
        res = self.db.verify_audit_chain()
        self.assertFalse(res.ok)
        self.assertEqual(res.error_seq, 1)

    def test_tamper_invalid_json_with_ignore_check_constraints(self) -> None:
        self._seed_three_rows()
        with sqlite3.connect(self.db_path) as raw:
            raw.execute("PRAGMA ignore_check_constraints = ON")
            raw.execute("UPDATE audit_logs SET payload_json = '{bad json' WHERE seq = 2")
            raw.commit()
        res = self.db.verify_audit_chain()
        self.assertFalse(res.ok)
        self.assertEqual(res.error_seq, 2)


if __name__ == "__main__":
    unittest.main()
