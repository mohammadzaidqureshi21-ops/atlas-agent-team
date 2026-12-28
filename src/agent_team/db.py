"""SQLite persistence layer (17 tables, 2 Devanagari-safe FTS5 tables, hash-chained audit)."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import sqlite3
import threading
import unicodedata
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_team.schemas import (
    ArtifactRecord,
    AuditRecord,
    AuditVerifyResult,
    EventRecord,
    GoalRecord,
    MemoryRecord,
    MemorySearchHit,
    MessageRecord,
    MissionRecord,
    ProjectRecord,
    RunRecord,
    ScheduleRecord,
    SchemaMigrationRecord,
    SettingMetaRecord,
    SOPRecord,
    StepRecord,
    TaskRecord,
    WorkspaceChunkHit,
)
from agent_team.security.secrets import SecretScanner

GENESIS_HASH = "0" * 64
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FTS_TOKENIZER = "porter unicode61 categories 'L* N* Co Mn Mc'"

_SECRET_SETTING_EXACT: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "private_key",
        "credential",
        "credentials",
        "authorization",
        "cookie",
        "access_key",
        "signing_key",
        "encryption_key",
    }
)
_SECRET_SETTING_SUFFIXES: tuple[str, ...] = (
    "_api_key",
    "_apikey",
    "_token",
    "_secret",
    "_password",
    "_passwd",
    "_pwd",
    "_private_key",
    "_access_key",
    "_signing_key",
    "_encryption_key",
    "_credential",
    "_credentials",
)
_SAFE_SETTING_SUFFIXES: tuple[str, ...] = (
    "_configured",
    "_source",
    "_hint",
    "_status",
    "_mode",
    "_enabled",
    "_required",
    "_count",
    "_budget",
    "_limit",
    "_tokens",
)

type ObjRedactor = Callable[[Any], tuple[Any, int]]
type TextRedactor = Callable[[str], tuple[str, list[Any]]]


def utc_now_iso() -> str:
    """Return fixed-width UTC ISO-8601 timestamp ending with ``Z``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def canonical_json(obj: Any) -> str:
    """Serialize ``obj`` into deterministic canonical JSON rejecting NaN/Infinity."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def compute_audit_row_hash(
    prev_hash: str,
    *,
    seq: int,
    audit_id: str,
    timestamp: str,
    run_id: str | None,
    actor: str,
    action: str,
    target: str,
    payload_json: str,
) -> str:
    """Compute SHA-256 hash chaining ``prev_hash`` with every field of an audit row."""
    body = canonical_json(
        {
            "seq": seq,
            "audit_id": audit_id,
            "timestamp": timestamp,
            "run_id": run_id,
            "actor": actor,
            "action": action,
            "target": target,
            "payload_json": payload_json,
        }
    )
    digest = hashlib.sha256()
    digest.update(prev_hash.encode("utf-8"))
    digest.update(body.encode("utf-8"))
    return digest.hexdigest()


def escape_fts_query(raw: str, *, prefix: bool = False) -> str:
    """Safely quote user input for SQLite FTS5 MATCH queries (English + Devanagari safe)."""
    if not raw:
        return ""
    cleaned = "".join(ch for ch in raw if ord(ch) >= 0x20 and ord(ch) != 0x7F)
    quoted_terms: list[str] = []
    for token in cleaned.split():
        has_word_char = any(
            ch.isalnum() or unicodedata.category(ch).startswith(("L", "N", "M")) for ch in token
        )
        if not has_word_char:
            continue
        escaped = token.replace('"', '""')
        term = f'"{escaped}"*' if prefix else f'"{escaped}"'
        quoted_terms.append(term)
    return " ".join(quoted_terms)


def _is_forbidden_setting_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    if not normalized:
        return True
    if normalized.endswith(_SAFE_SETTING_SUFFIXES):
        return False
    return normalized in _SECRET_SETTING_EXACT or normalized.endswith(_SECRET_SETTING_SUFFIXES)


def _gen_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


_MIGRATION_V1_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS projects (
        project_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        workspace_path TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS goals (
        goal_id TEXT PRIMARY KEY,
        project_id TEXT REFERENCES projects(project_id) ON DELETE SET NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL CHECK(status IN ('active','paused','completed','archived'))
            DEFAULT 'active',
        priority INTEGER NOT NULL CHECK(priority BETWEEN 1 AND 5) DEFAULT 3,
        target_date TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS missions (
        mission_id TEXT PRIMARY KEY,
        project_id TEXT REFERENCES projects(project_id) ON DELETE SET NULL,
        goal_id TEXT REFERENCES goals(goal_id) ON DELETE SET NULL,
        original_input TEXT NOT NULL,
        normalized_input TEXT NOT NULL,
        input_language TEXT NOT NULL
            CHECK(input_language IN ('en','hi-deva','hi-roman','mixed')) DEFAULT 'en',
        output_language TEXT NOT NULL CHECK(output_language = 'en') DEFAULT 'en',
        mode TEXT NOT NULL CHECK(mode IN ('grill','plan','team','goal')),
        autonomy TEXT NOT NULL
            CHECK(autonomy IN ('read-only','standard','trusted-workspace')) DEFAULT 'standard',
        status TEXT NOT NULL
            CHECK(status IN (
                'queued','running','awaiting_approval','paused',
                'completed','failed','cancelled','budget_exceeded'
            )) DEFAULT 'queued',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tasks (
        task_id TEXT PRIMARY KEY,
        mission_id TEXT REFERENCES missions(mission_id) ON DELETE CASCADE,
        goal_id TEXT REFERENCES goals(goal_id) ON DELETE SET NULL,
        agent_id TEXT,
        title TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL
            CHECK(status IN (
                'pending','ready','running','awaiting_approval',
                'completed','failed','blocked','skipped','cancelled'
            )) DEFAULT 'pending',
        priority INTEGER NOT NULL CHECK(priority BETWEEN 1 AND 5) DEFAULT 3,
        risk_tier TEXT NOT NULL
            CHECK(risk_tier IN ('read','analyze','write_local','exec_local','external'))
            DEFAULT 'analyze',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS task_deps (
        task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
        depends_on_task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
        PRIMARY KEY (task_id, depends_on_task_id),
        CHECK(task_id <> depends_on_task_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        mission_id TEXT REFERENCES missions(mission_id) ON DELETE SET NULL,
        mode TEXT NOT NULL CHECK(mode IN ('grill','plan','team','goal')),
        status TEXT NOT NULL
            CHECK(status IN (
                'queued','running','awaiting_approval','paused',
                'completed','failed','cancelled','budget_exceeded'
            )) DEFAULT 'queued',
        execution_engine TEXT NOT NULL
            CHECK(execution_engine IN ('local-deterministic','live-llm'))
            DEFAULT 'local-deterministic',
        provider TEXT NOT NULL
            CHECK(provider IN ('none','gemini','openai','anthropic','openai-compatible'))
            DEFAULT 'none',
        model TEXT NOT NULL DEFAULT 'deterministic-v1',
        is_simulated INTEGER NOT NULL CHECK(is_simulated = 0) DEFAULT 0,
        fallback_used INTEGER NOT NULL CHECK(fallback_used IN (0,1)) DEFAULT 0,
        fallback_reason TEXT,
        input_language TEXT NOT NULL
            CHECK(input_language IN ('en','hi-deva','hi-roman','mixed')) DEFAULT 'en',
        output_language TEXT NOT NULL CHECK(output_language = 'en') DEFAULT 'en',
        translation_mode TEXT NOT NULL
            CHECK(translation_mode IN ('none','lexical-intent-extraction','live-llm-idiomatic'))
            DEFAULT 'none',
        autonomy TEXT NOT NULL
            CHECK(autonomy IN ('read-only','standard','trusted-workspace')) DEFAULT 'standard',
        current_cycle INTEGER NOT NULL CHECK(current_cycle >= 0) DEFAULT 0,
        max_cycles INTEGER NOT NULL CHECK(max_cycles >= 1) DEFAULT 1,
        summary TEXT NOT NULL DEFAULT '',
        error TEXT,
        budget_json TEXT NOT NULL DEFAULT '{}',
        limitations_json TEXT NOT NULL DEFAULT '[]',
        started_at TEXT,
        finished_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        CHECK(
            (execution_engine = 'local-deterministic' AND provider = 'none')
            OR (execution_engine = 'live-llm' AND provider <> 'none')
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS steps (
        step_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        task_id TEXT REFERENCES tasks(task_id) ON DELETE SET NULL,
        agent_id TEXT NOT NULL,
        status TEXT NOT NULL
            CHECK(status IN (
                'queued','running','awaiting_approval','completed','failed','skipped','cancelled'
            )) DEFAULT 'queued',
        execution_engine TEXT NOT NULL
            CHECK(execution_engine IN ('local-deterministic','live-llm'))
            DEFAULT 'local-deterministic',
        provider TEXT NOT NULL
            CHECK(provider IN ('none','gemini','openai','anthropic','openai-compatible'))
            DEFAULT 'none',
        model TEXT NOT NULL DEFAULT 'deterministic-v1',
        is_simulated INTEGER NOT NULL CHECK(is_simulated = 0) DEFAULT 0,
        input_json TEXT NOT NULL DEFAULT '{}',
        output_json TEXT NOT NULL DEFAULT '{}',
        tool_executions_json TEXT NOT NULL DEFAULT '[]',
        citations_json TEXT NOT NULL DEFAULT '[]',
        limitations_json TEXT NOT NULL DEFAULT '[]',
        tokens_used INTEGER NOT NULL CHECK(tokens_used >= 0) DEFAULT 0,
        duration_ms INTEGER NOT NULL CHECK(duration_ms >= 0) DEFAULT 0,
        error TEXT,
        started_at TEXT,
        finished_at TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        message_id TEXT PRIMARY KEY,
        run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
        step_id TEXT REFERENCES steps(step_id) ON DELETE SET NULL,
        role TEXT NOT NULL CHECK(role IN ('user','assistant','agent','system','tool')),
        message_type TEXT NOT NULL
            CHECK(message_type IN (
                'request','question','plan','handoff','result','review','gate','error','status'
            )) DEFAULT 'status',
        sender TEXT NOT NULL,
        recipient TEXT,
        content TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS artifacts (
        artifact_id TEXT PRIMARY KEY,
        run_id TEXT REFERENCES runs(run_id) ON DELETE SET NULL,
        step_id TEXT REFERENCES steps(step_id) ON DELETE SET NULL,
        agent_id TEXT,
        name TEXT NOT NULL,
        kind TEXT NOT NULL
            CHECK(kind IN ('markdown','json','svg','diff','text','csv','mermaid','html_report'))
            DEFAULT 'markdown',
        mime_type TEXT NOT NULL DEFAULT 'text/markdown',
        content TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
        envelope_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS approvals (
        approval_id TEXT PRIMARY KEY,
        run_id TEXT REFERENCES runs(run_id) ON DELETE SET NULL,
        step_id TEXT REFERENCES steps(step_id) ON DELETE SET NULL,
        agent_id TEXT NOT NULL,
        tool_name TEXT NOT NULL,
        risk_tier TEXT NOT NULL
            CHECK(risk_tier IN ('read','analyze','write_local','exec_local','external')),
        args_preview_json TEXT NOT NULL DEFAULT '{}',
        args_sha256 TEXT,
        reason TEXT NOT NULL,
        status TEXT NOT NULL
            CHECK(status IN ('pending','approved','denied','expired','executed'))
            DEFAULT 'pending',
        decision_note TEXT NOT NULL DEFAULT '',
        decided_by TEXT,
        created_at TEXT NOT NULL,
        decided_at TEXT,
        expires_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memories (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        memory_id TEXT NOT NULL UNIQUE,
        title TEXT NOT NULL,
        content TEXT NOT NULL,
        tags_json TEXT NOT NULL DEFAULT '[]',
        source TEXT NOT NULL DEFAULT 'user',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sops (
        sop_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        content TEXT NOT NULL,
        tags_json TEXT NOT NULL DEFAULT '[]',
        version INTEGER NOT NULL CHECK(version >= 1) DEFAULT 1,
        status TEXT NOT NULL CHECK(status IN ('active','draft','archived')) DEFAULT 'active',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS schedules (
        schedule_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        due_at TEXT NOT NULL,
        recurrence TEXT,
        status TEXT NOT NULL CHECK(status IN ('scheduled','completed','cancelled'))
            DEFAULT 'scheduled',
        delivery_mode TEXT NOT NULL CHECK(delivery_mode = 'record-only') DEFAULT 'record-only',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_logs (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        audit_id TEXT NOT NULL UNIQUE,
        timestamp TEXT NOT NULL,
        run_id TEXT,
        actor TEXT NOT NULL,
        action TEXT NOT NULL,
        target TEXT NOT NULL,
        payload_json TEXT NOT NULL CHECK(json_valid(payload_json)),
        prev_hash TEXT NOT NULL CHECK(length(prev_hash) = 64),
        row_hash TEXT NOT NULL CHECK(length(row_hash) = 64)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL UNIQUE,
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        event_type TEXT NOT NULL,
        payload_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS settings_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    f"""
    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
        title,
        content,
        tags_json,
        content='memories',
        content_rowid='id',
        tokenize="{_FTS_TOKENIZER}"
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
        INSERT INTO memories_fts(rowid, title, content, tags_json)
        VALUES (new.id, new.title, new.content, new.tags_json);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, title, content, tags_json)
        VALUES ('delete', old.id, old.title, old.content, old.tags_json);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF title, content, tags_json ON memories
    BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, title, content, tags_json)
        VALUES ('delete', old.id, old.title, old.content, old.tags_json);
        INSERT INTO memories_fts(rowid, title, content, tags_json)
        VALUES (new.id, new.title, new.content, new.tags_json);
    END
    """,
    f"""
    CREATE VIRTUAL TABLE IF NOT EXISTS workspace_chunks_fts USING fts5(
        doc_path UNINDEXED,
        chunk_index UNINDEXED,
        start_line UNINDEXED,
        end_line UNINDEXED,
        sha256 UNINDEXED,
        content,
        tokenize="{_FTS_TOKENIZER}"
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status)",
    "CREATE INDEX IF NOT EXISTS idx_runs_mission_id ON runs(mission_id)",
    "CREATE INDEX IF NOT EXISTS idx_steps_run_id ON steps(run_id)",
    "CREATE INDEX IF NOT EXISTS idx_tasks_mission_id ON tasks(mission_id)",
    "CREATE INDEX IF NOT EXISTS idx_tasks_goal_id ON tasks(goal_id)",
    "CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status)",
    "CREATE INDEX IF NOT EXISTS idx_messages_run_id ON messages(run_id)",
    "CREATE INDEX IF NOT EXISTS idx_artifacts_run_id ON artifacts(run_id)",
    "CREATE INDEX IF NOT EXISTS idx_approvals_status_exp ON approvals(status, expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_approvals_run_id ON approvals(run_id)",
    "CREATE INDEX IF NOT EXISTS idx_events_run_seq ON events(run_id, seq)",
    "CREATE INDEX IF NOT EXISTS idx_audit_logs_run_id ON audit_logs(run_id)",
)

_MIGRATIONS: tuple[tuple[int, str, tuple[str, ...]], ...] = (
    (1, "initial_atlas_schema", _MIGRATION_V1_STATEMENTS),
)


def _migration_checksum(statements: Sequence[str]) -> str:
    joined = "\n;\n".join(stmt.strip() for stmt in statements)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


class Database:
    """Thread-safe SQLite database wrapper with WAL, nested savepoints, FTS5, and audit chain."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        busy_timeout_ms: int = 5000,
        redactor: ObjRedactor | None = None,
        text_redactor: TextRedactor | None = None,
    ) -> None:
        raw_path = str(db_path)
        self._is_memory = raw_path == ":memory:"
        self._db_path = Path(":memory:") if self._is_memory else Path(raw_path).resolve(strict=False)
        if not self._is_memory:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)

        if redactor is None or text_redactor is None:
            default_scanner = SecretScanner()
            self._redactor: ObjRedactor = (
                redactor if redactor is not None else default_scanner.redact_obj
            )
            self._text_redactor: TextRedactor = (
                text_redactor if text_redactor is not None else default_scanner.redact
            )
        else:
            self._redactor = redactor
            self._text_redactor = text_redactor

        self._lock = threading.RLock()
        self._tx_depth = 0
        self._busy_timeout_ms = int(busy_timeout_ms)

        self._conn = sqlite3.connect(
            raw_path if self._is_memory else str(self._db_path),
            autocommit=True,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()

    def _configure_pragmas(self) -> None:
        import time

        with self._lock:
            self._conn.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
            if not self._is_memory:
                deadline = time.monotonic() + max(1.0, self._busy_timeout_ms / 1000.0)
                while True:
                    try:
                        self._conn.execute("PRAGMA journal_mode=WAL")
                        break
                    except sqlite3.OperationalError as exc:
                        msg = str(exc).lower()
                        if ("locked" in msg or "busy" in msg) and time.monotonic() < deadline:
                            time.sleep(0.05)
                            continue
                        raise
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA synchronous=NORMAL")

    @property
    def db_path(self) -> Path:
        """Return the resolved path to the SQLite database file."""
        return self._db_path

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _redact_text(self, text: str) -> str:
        redacted, _findings = self._text_redactor(text)
        return redacted

    def _redact_obj(self, obj: Any) -> Any:
        redacted, _count = self._redactor(obj)
        return redacted

    def _redact_json(self, obj: Any) -> str:
        return canonical_json(self._redact_obj(obj))

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute a block inside ``BEGIN IMMEDIATE`` or a nested ``SAVEPOINT``."""
        with self._lock:
            if self._tx_depth == 0:
                self._conn.execute("BEGIN IMMEDIATE")
                self._tx_depth = 1
                try:
                    yield self._conn
                except BaseException:
                    self._tx_depth = 0
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
                else:
                    self._tx_depth = 0
                    if self._conn.in_transaction:
                        self._conn.execute("COMMIT")
            else:
                sp_name = f"sp_{self._tx_depth}"
                self._conn.execute(f"SAVEPOINT {sp_name}")
                self._tx_depth += 1
                try:
                    yield self._conn
                except BaseException:
                    self._tx_depth -= 1
                    self._conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                    self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                    raise
                else:
                    self._tx_depth -= 1
                    self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")

    def migrate(self) -> list[SchemaMigrationRecord]:
        """Apply pending schema migrations statement-by-statement and verify checksums."""
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL,
                    checksum TEXT NOT NULL
                )
                """
            )
            existing_rows = conn.execute(
                "SELECT version, name, applied_at, checksum FROM schema_migrations ORDER BY version"
            ).fetchall()
            existing = {int(row["version"]): row for row in existing_rows}

            for version, name, statements in _MIGRATIONS:
                expected_checksum = _migration_checksum(statements)
                if version in existing:
                    stored_checksum = str(existing[version]["checksum"])
                    if not hmac.compare_digest(stored_checksum, expected_checksum):
                        raise RuntimeError(
                            f"Migration checksum mismatch for version {version} ({name}): "
                            f"expected {expected_checksum}, found {stored_checksum}."
                        )
                    continue

                for stmt in statements:
                    conn.execute(stmt)
                conn.execute(
                    """
                    INSERT INTO schema_migrations (version, name, applied_at, checksum)
                    VALUES (?, ?, ?, ?)
                    """,
                    (version, name, utc_now_iso(), expected_checksum),
                )

            final_rows = conn.execute(
                "SELECT version, name, applied_at, checksum FROM schema_migrations ORDER BY version"
            ).fetchall()
        return [
            SchemaMigrationRecord(
                version=int(row["version"]),
                name=str(row["name"]),
                applied_at=str(row["applied_at"]),
                checksum=str(row["checksum"]),
            )
            for row in final_rows
        ]

    def ping(self) -> bool:
        """Return True if a trivial query succeeds against SQLite."""
        with self._lock:
            row = self._conn.execute("SELECT 1").fetchone()
            return bool(row is not None and row[0] == 1)

    def table_names(self) -> set[str]:
        """Return all user table and virtual table names in the database."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'
                """
            ).fetchall()
            return {str(row["name"]) for row in rows}

    def check_fts_integrity(self) -> bool:
        """Run SQLite FTS5 integrity checks on both virtual tables."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO memories_fts(memories_fts) VALUES('integrity-check')"
            )
            self._conn.execute(
                "INSERT INTO workspace_chunks_fts(workspace_chunks_fts) VALUES('integrity-check')"
            )
            return True

    def _get_sqlite_sequence(self, conn: sqlite3.Connection, table_name: str) -> int:
        has_seq = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'"
        ).fetchone()
        if has_seq is None:
            return 0
        row = conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = ?",
            (table_name,),
        ).fetchone()
        return int(row["seq"]) if row is not None and row["seq"] is not None else 0

    def append_audit(
        self,
        actor: str,
        action: str,
        target: str,
        payload: Mapping[str, Any] | dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> AuditRecord:
        """Redact fields and append a tamper-evident hash-chained row to ``audit_logs``."""
        safe_actor = self._redact_text(str(actor))
        safe_action = self._redact_text(str(action))
        safe_target = self._redact_text(str(target))
        raw_payload: dict[str, Any] = dict(payload) if payload is not None else {}
        redacted_payload = self._redact_obj(raw_payload)
        if not isinstance(redacted_payload, dict):
            redacted_payload = {"value": redacted_payload}
        payload_json = canonical_json(redacted_payload)

        audit_id = _gen_id("aud")
        timestamp = utc_now_iso()

        with self.transaction() as conn:
            last_row = conn.execute(
                "SELECT seq, row_hash FROM audit_logs ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            last_seq = int(last_row["seq"]) if last_row is not None else 0
            sqlite_seq = self._get_sqlite_sequence(conn, "audit_logs")
            next_seq = max(last_seq, sqlite_seq) + 1
            prev_hash = str(last_row["row_hash"]) if last_row is not None else GENESIS_HASH

            row_hash = compute_audit_row_hash(
                prev_hash,
                seq=next_seq,
                audit_id=audit_id,
                timestamp=timestamp,
                run_id=run_id,
                actor=safe_actor,
                action=safe_action,
                target=safe_target,
                payload_json=payload_json,
            )
            conn.execute(
                """
                INSERT INTO audit_logs (
                    seq, audit_id, timestamp, run_id, actor, action, target,
                    payload_json, prev_hash, row_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_seq,
                    audit_id,
                    timestamp,
                    run_id,
                    safe_actor,
                    safe_action,
                    safe_target,
                    payload_json,
                    prev_hash,
                    row_hash,
                ),
            )

        return AuditRecord(
            seq=next_seq,
            audit_id=audit_id,
            timestamp=timestamp,
            run_id=run_id,
            actor=safe_actor,
            action=safe_action,
            target=safe_target,
            payload=redacted_payload,
            prev_hash=prev_hash,
            row_hash=row_hash,
        )

    def list_audit_logs(
        self,
        *,
        limit: int = 100,
        run_id: str | None = None,
    ) -> list[AuditRecord]:
        """Return recent audit log rows ordered ascending by sequence."""
        safe_limit = max(1, min(int(limit), 1000))
        with self._lock:
            if run_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM audit_logs WHERE run_id = ? ORDER BY seq DESC LIMIT ?
                    ) ORDER BY seq ASC
                    """,
                    (run_id, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM audit_logs ORDER BY seq DESC LIMIT ?
                    ) ORDER BY seq ASC
                    """,
                    (safe_limit,),
                ).fetchall()
        return [self._row_to_audit(row) for row in rows]

    def verify_audit_chain(self) -> AuditVerifyResult:
        """Verify continuity, canonical JSON, hashes, and absence of deletions in ``audit_logs``."""
        with self._lock:
            started_snapshot = False
            if self._tx_depth == 0 and not self._conn.in_transaction:
                self._conn.execute("BEGIN")
                started_snapshot = True
            try:
                expected_head_seq = self._get_sqlite_sequence(self._conn, "audit_logs")
                rows = self._conn.execute(
                    """
                    SELECT seq, audit_id, timestamp, run_id, actor, action, target,
                           payload_json, prev_hash, row_hash
                    FROM audit_logs ORDER BY seq ASC
                    """
                ).fetchall()
            finally:
                if started_snapshot and self._conn.in_transaction:
                    self._conn.execute("COMMIT")

        if not rows:
            if expected_head_seq > 0:
                return AuditVerifyResult(
                    ok=False,
                    checked_count=0,
                    expected_head_seq=expected_head_seq,
                    last_hash=GENESIS_HASH,
                    error_seq=1,
                    reason=(
                        f"Audit log appears wiped: table is empty but sqlite_sequence is "
                        f"{expected_head_seq}."
                    ),
                )
            return AuditVerifyResult(
                ok=True,
                checked_count=0,
                expected_head_seq=0,
                last_hash=GENESIS_HASH,
            )

        expected_seq = 1
        expected_prev = GENESIS_HASH
        for row in rows:
            seq = int(row["seq"])
            if seq != expected_seq:
                return AuditVerifyResult(
                    ok=False,
                    checked_count=expected_seq - 1,
                    expected_head_seq=max(expected_head_seq, int(rows[-1]["seq"])),
                    last_hash=expected_prev,
                    error_seq=seq,
                    reason=f"Sequence gap or head deletion: expected seq {expected_seq}, got {seq}.",
                )

            prev_hash = str(row["prev_hash"])
            stored_row_hash = str(row["row_hash"])
            if not _HEX64_RE.fullmatch(prev_hash) or not _HEX64_RE.fullmatch(stored_row_hash):
                return AuditVerifyResult(
                    ok=False,
                    checked_count=expected_seq - 1,
                    expected_head_seq=max(expected_head_seq, int(rows[-1]["seq"])),
                    last_hash=expected_prev,
                    error_seq=seq,
                    reason=f"Malformed hash at seq {seq}: hashes must be 64 lowercase hex chars.",
                )

            if not hmac.compare_digest(prev_hash, expected_prev):
                return AuditVerifyResult(
                    ok=False,
                    checked_count=expected_seq - 1,
                    expected_head_seq=max(expected_head_seq, int(rows[-1]["seq"])),
                    last_hash=expected_prev,
                    error_seq=seq,
                    reason=f"Broken hash chain linkage at seq {seq}.",
                )

            payload_json = str(row["payload_json"])
            try:
                parsed_payload = json.loads(payload_json)
            except (TypeError, ValueError):
                return AuditVerifyResult(
                    ok=False,
                    checked_count=expected_seq - 1,
                    expected_head_seq=max(expected_head_seq, int(rows[-1]["seq"])),
                    last_hash=expected_prev,
                    error_seq=seq,
                    reason=f"Invalid JSON in payload_json at seq {seq}.",
                )

            if not isinstance(parsed_payload, dict):
                return AuditVerifyResult(
                    ok=False,
                    checked_count=expected_seq - 1,
                    expected_head_seq=max(expected_head_seq, int(rows[-1]["seq"])),
                    last_hash=expected_prev,
                    error_seq=seq,
                    reason=f"Non-object payload_json at seq {seq}.",
                )

            try:
                recanonical = canonical_json(parsed_payload)
            except ValueError:
                return AuditVerifyResult(
                    ok=False,
                    checked_count=expected_seq - 1,
                    expected_head_seq=max(expected_head_seq, int(rows[-1]["seq"])),
                    last_hash=expected_prev,
                    error_seq=seq,
                    reason=f"Non-canonical numeric value in payload_json at seq {seq}.",
                )

            if recanonical != payload_json:
                return AuditVerifyResult(
                    ok=False,
                    checked_count=expected_seq - 1,
                    expected_head_seq=max(expected_head_seq, int(rows[-1]["seq"])),
                    last_hash=expected_prev,
                    error_seq=seq,
                    reason=f"Non-canonical payload_json formatting or key order at seq {seq}.",
                )

            computed_hash = compute_audit_row_hash(
                prev_hash,
                seq=seq,
                audit_id=str(row["audit_id"]),
                timestamp=str(row["timestamp"]),
                run_id=None if row["run_id"] is None else str(row["run_id"]),
                actor=str(row["actor"]),
                action=str(row["action"]),
                target=str(row["target"]),
                payload_json=payload_json,
            )
            if not hmac.compare_digest(stored_row_hash, computed_hash):
                return AuditVerifyResult(
                    ok=False,
                    checked_count=expected_seq - 1,
                    expected_head_seq=max(expected_head_seq, int(rows[-1]["seq"])),
                    last_hash=expected_prev,
                    error_seq=seq,
                    reason=f"Row hash mismatch (data tampered) at seq {seq}.",
                )

            expected_prev = stored_row_hash
            expected_seq += 1

        checked_count = len(rows)
        if expected_head_seq > checked_count:
            return AuditVerifyResult(
                ok=False,
                checked_count=checked_count,
                expected_head_seq=expected_head_seq,
                last_hash=expected_prev,
                error_seq=checked_count + 1,
                reason=(
                    f"Tail deletion detected: sqlite_sequence is {expected_head_seq}, "
                    f"only {checked_count} row(s) present."
                ),
            )

        return AuditVerifyResult(
            ok=True,
            checked_count=checked_count,
            expected_head_seq=max(expected_head_seq, checked_count),
            last_hash=expected_prev,
        )

    def _row_to_audit(self, row: sqlite3.Row) -> AuditRecord:
        return AuditRecord(
            seq=int(row["seq"]),
            audit_id=str(row["audit_id"]),
            timestamp=str(row["timestamp"]),
            run_id=None if row["run_id"] is None else str(row["run_id"]),
            actor=str(row["actor"]),
            action=str(row["action"]),
            target=str(row["target"]),
            payload=json.loads(str(row["payload_json"])),
            prev_hash=str(row["prev_hash"]),
            row_hash=str(row["row_hash"]),
        )

    # --- Projects ---
    def create_project(
        self,
        name: str,
        workspace_path: str,
        *,
        description: str = "",
        project_id: str | None = None,
    ) -> ProjectRecord:
        now = utc_now_iso()
        pid = project_id or _gen_id("prj")
        safe_desc = self._redact_text(description)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    project_id, name, workspace_path, description, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (pid, name, workspace_path, safe_desc, now, now),
            )
        return ProjectRecord(
            project_id=pid,
            name=name,
            workspace_path=workspace_path,
            description=safe_desc,
            created_at=now,
            updated_at=now,
        )

    def get_project(self, project_id: str) -> ProjectRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM projects WHERE project_id = ?", (project_id,)
            ).fetchone()
        return None if row is None else ProjectRecord(**dict(row))

    def list_projects(self) -> list[ProjectRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
        return [ProjectRecord(**dict(row)) for row in rows]

    # --- Goals ---
    def create_goal(
        self,
        title: str,
        *,
        description: str = "",
        project_id: str | None = None,
        status: str = "active",
        priority: int = 3,
        target_date: str | None = None,
        goal_id: str | None = None,
    ) -> GoalRecord:
        now = utc_now_iso()
        gid = goal_id or _gen_id("gol")
        record = GoalRecord(
            goal_id=gid,
            project_id=project_id,
            title=self._redact_text(title),
            description=self._redact_text(description),
            status=status,  # type: ignore[arg-type]
            priority=priority,
            target_date=target_date,
            created_at=now,
            updated_at=now,
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO goals (
                    goal_id, project_id, title, description, status, priority,
                    target_date, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.goal_id,
                    record.project_id,
                    record.title,
                    record.description,
                    record.status,
                    record.priority,
                    record.target_date,
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    def get_goal(self, goal_id: str) -> GoalRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM goals WHERE goal_id = ?", (goal_id,)).fetchone()
        return None if row is None else GoalRecord(**dict(row))

    def list_goals(self, *, status: str | None = None) -> list[GoalRecord]:
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    "SELECT * FROM goals WHERE status = ? ORDER BY priority ASC, created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM goals ORDER BY priority ASC, created_at DESC"
                ).fetchall()
        return [GoalRecord(**dict(row)) for row in rows]

    def update_goal_status(self, goal_id: str, status: str) -> GoalRecord | None:
        now = utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE goals SET status = ?, updated_at = ? WHERE goal_id = ?",
                (status, now, goal_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM goals WHERE goal_id = ?", (goal_id,)).fetchone()
        return None if row is None else GoalRecord(**dict(row))

    # --- Missions ---
    def create_mission(
        self,
        original_input: str,
        normalized_input: str,
        mode: str,
        *,
        input_language: str = "en",
        autonomy: str = "standard",
        status: str = "queued",
        project_id: str | None = None,
        goal_id: str | None = None,
        mission_id: str | None = None,
    ) -> MissionRecord:
        now = utc_now_iso()
        mid = mission_id or _gen_id("msn")
        record = MissionRecord(
            mission_id=mid,
            project_id=project_id,
            goal_id=goal_id,
            original_input=self._redact_text(original_input),
            normalized_input=self._redact_text(normalized_input),
            input_language=input_language,  # type: ignore[arg-type]
            output_language="en",
            mode=mode,  # type: ignore[arg-type]
            autonomy=autonomy,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            created_at=now,
            updated_at=now,
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO missions (
                    mission_id, project_id, goal_id, original_input, normalized_input,
                    input_language, output_language, mode, autonomy, status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'en', ?, ?, ?, ?, ?)
                """,
                (
                    record.mission_id,
                    record.project_id,
                    record.goal_id,
                    record.original_input,
                    record.normalized_input,
                    record.input_language,
                    record.mode,
                    record.autonomy,
                    record.status,
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    def get_mission(self, mission_id: str) -> MissionRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM missions WHERE mission_id = ?", (mission_id,)
            ).fetchone()
        return None if row is None else MissionRecord(**dict(row))

    def list_missions(self, *, limit: int = 100) -> list[MissionRecord]:
        safe_limit = max(1, min(int(limit), 1000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM missions ORDER BY created_at DESC LIMIT ?", (safe_limit,)
            ).fetchall()
        return [MissionRecord(**dict(row)) for row in rows]

    def update_mission_status(self, mission_id: str, status: str) -> MissionRecord | None:
        now = utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE missions SET status = ?, updated_at = ? WHERE mission_id = ?",
                (status, now, mission_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM missions WHERE mission_id = ?", (mission_id,)
            ).fetchone()
        return None if row is None else MissionRecord(**dict(row))

    # --- Tasks & task_deps ---
    def create_task(
        self,
        title: str,
        *,
        mission_id: str | None = None,
        goal_id: str | None = None,
        agent_id: str | None = None,
        description: str = "",
        status: str = "pending",
        priority: int = 3,
        risk_tier: str = "analyze",
        depends_on: Sequence[str] = (),
        task_id: str | None = None,
    ) -> TaskRecord:
        now = utc_now_iso()
        tid = task_id or _gen_id("tsk")
        deps = list(dict.fromkeys(depends_on))
        record = TaskRecord(
            task_id=tid,
            mission_id=mission_id,
            goal_id=goal_id,
            agent_id=agent_id,
            title=self._redact_text(title),
            description=self._redact_text(description),
            status=status,  # type: ignore[arg-type]
            priority=priority,
            risk_tier=risk_tier,  # type: ignore[arg-type]
            depends_on=deps,
            created_at=now,
            updated_at=now,
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, mission_id, goal_id, agent_id, title, description,
                    status, priority, risk_tier, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.task_id,
                    record.mission_id,
                    record.goal_id,
                    record.agent_id,
                    record.title,
                    record.description,
                    record.status,
                    record.priority,
                    record.risk_tier,
                    record.created_at,
                    record.updated_at,
                ),
            )
            for dep_id in deps:
                conn.execute(
                    "INSERT INTO task_deps (task_id, depends_on_task_id) VALUES (?, ?)",
                    (record.task_id, dep_id),
                )
        return record

    def _task_deps(self, conn: sqlite3.Connection, task_id: str) -> list[str]:
        rows = conn.execute(
            "SELECT depends_on_task_id FROM task_deps WHERE task_id = ? ORDER BY depends_on_task_id",
            (task_id,),
        ).fetchall()
        return [str(row["depends_on_task_id"]) for row in rows]

    def get_task(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["depends_on"] = self._task_deps(self._conn, task_id)
        return TaskRecord(**data)

    def list_tasks(
        self,
        *,
        mission_id: str | None = None,
        goal_id: str | None = None,
        status: str | None = None,
    ) -> list[TaskRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if mission_id is not None:
            clauses.append("mission_id = ?")
            params.append(mission_id)
        if goal_id is not None:
            clauses.append("goal_id = ?")
            params.append(goal_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM tasks {where_sql} ORDER BY priority ASC, created_at ASC",
                tuple(params),
            ).fetchall()
            records: list[TaskRecord] = []
            for row in rows:
                data = dict(row)
                data["depends_on"] = self._task_deps(self._conn, str(data["task_id"]))
                records.append(TaskRecord(**data))
        return records

    def add_task_dependency(self, task_id: str, depends_on_task_id: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO task_deps (task_id, depends_on_task_id) VALUES (?, ?)",
                (task_id, depends_on_task_id),
            )

    def update_task_status(self, task_id: str, status: str) -> TaskRecord | None:
        now = utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE tasks SET status = ?, updated_at = ? WHERE task_id = ?",
                (status, now, task_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["depends_on"] = self._task_deps(conn, task_id)
        return TaskRecord(**data)

    # --- Runs ---
    def create_run(
        self,
        mode: str,
        *,
        mission_id: str | None = None,
        status: str = "queued",
        execution_engine: str = "local-deterministic",
        provider: str = "none",
        model: str = "deterministic-v1",
        fallback_used: bool = False,
        fallback_reason: str | None = None,
        input_language: str = "en",
        translation_mode: str = "none",
        autonomy: str = "standard",
        max_cycles: int = 1,
        budget: Mapping[str, Any] | None = None,
        limitations: Sequence[str] = (),
        run_id: str | None = None,
    ) -> RunRecord:
        now = utc_now_iso()
        rid = run_id or _gen_id("run")
        safe_reason = None if fallback_reason is None else self._redact_text(fallback_reason)
        safe_budget = self._redact_obj(dict(budget or {}))
        safe_limitations = [self._redact_text(item) for item in limitations]
        record = RunRecord(
            run_id=rid,
            mission_id=mission_id,
            mode=mode,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            execution_engine=execution_engine,  # type: ignore[arg-type]
            provider=provider,  # type: ignore[arg-type]
            model=model,
            is_simulated=False,
            fallback_used=fallback_used,
            fallback_reason=safe_reason,
            input_language=input_language,  # type: ignore[arg-type]
            output_language="en",
            translation_mode=translation_mode,  # type: ignore[arg-type]
            autonomy=autonomy,  # type: ignore[arg-type]
            current_cycle=0,
            max_cycles=max_cycles,
            budget=safe_budget,
            limitations=safe_limitations,
            created_at=now,
            updated_at=now,
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, mission_id, mode, status, execution_engine, provider, model,
                    is_simulated, fallback_used, fallback_reason, input_language, output_language,
                    translation_mode, autonomy, current_cycle, max_cycles, summary, error,
                    budget_json, limitations_json, started_at, finished_at, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, 'en', ?, ?, 0, ?, '', NULL,
                    ?, ?, NULL, NULL, ?, ?
                )
                """,
                (
                    record.run_id,
                    record.mission_id,
                    record.mode,
                    record.status,
                    record.execution_engine,
                    record.provider,
                    record.model,
                    1 if record.fallback_used else 0,
                    record.fallback_reason,
                    record.input_language,
                    record.translation_mode,
                    record.autonomy,
                    record.max_cycles,
                    canonical_json(record.budget),
                    canonical_json(record.limitations),
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    def _row_to_run(self, row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            run_id=str(row["run_id"]),
            mission_id=None if row["mission_id"] is None else str(row["mission_id"]),
            mode=row["mode"],
            status=row["status"],
            execution_engine=row["execution_engine"],
            provider=row["provider"],
            model=str(row["model"]),
            is_simulated=False if int(row["is_simulated"]) == 0 else True,  # type: ignore[arg-type]
            fallback_used=bool(row["fallback_used"]),
            fallback_reason=None if row["fallback_reason"] is None else str(row["fallback_reason"]),
            input_language=row["input_language"],
            output_language=row["output_language"],
            translation_mode=row["translation_mode"],
            autonomy=row["autonomy"],
            current_cycle=int(row["current_cycle"]),
            max_cycles=int(row["max_cycles"]),
            summary=str(row["summary"]),
            error=None if row["error"] is None else str(row["error"]),
            budget=json.loads(str(row["budget_json"])),
            limitations=json.loads(str(row["limitations_json"])),
            started_at=None if row["started_at"] is None else str(row["started_at"]),
            finished_at=None if row["finished_at"] is None else str(row["finished_at"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return None if row is None else self._row_to_run(row)

    def list_runs(self, *, status: str | None = None, limit: int = 100) -> list[RunRecord]:
        safe_limit = max(1, min(int(limit), 1000))
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    "SELECT * FROM runs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (safe_limit,)
                ).fetchall()
        return [self._row_to_run(row) for row in rows]

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        current_cycle: int | None = None,
        execution_engine: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        fallback_used: bool | None = None,
        fallback_reason: str | None = None,
        summary: str | None = None,
        error: str | None = None,
        budget: Mapping[str, Any] | None = None,
        limitations: Sequence[str] | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> RunRecord | None:
        updates: list[str] = ["updated_at = ?"]
        params: list[Any] = [utc_now_iso()]
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if current_cycle is not None:
            updates.append("current_cycle = ?")
            params.append(current_cycle)
        if execution_engine is not None:
            updates.append("execution_engine = ?")
            params.append(execution_engine)
        if provider is not None:
            updates.append("provider = ?")
            params.append(provider)
        if model is not None:
            updates.append("model = ?")
            params.append(model)
        if fallback_used is not None:
            updates.append("fallback_used = ?")
            params.append(1 if fallback_used else 0)
        if fallback_reason is not None:
            updates.append("fallback_reason = ?")
            params.append(self._redact_text(fallback_reason))
        if summary is not None:
            updates.append("summary = ?")
            params.append(self._redact_text(summary))
        if error is not None:
            updates.append("error = ?")
            params.append(self._redact_text(error))
        if budget is not None:
            updates.append("budget_json = ?")
            params.append(self._redact_json(dict(budget)))
        if limitations is not None:
            updates.append("limitations_json = ?")
            params.append(canonical_json([self._redact_text(item) for item in limitations]))
        if started_at is not None:
            updates.append("started_at = ?")
            params.append(started_at)
        if finished_at is not None:
            updates.append("finished_at = ?")
            params.append(finished_at)
        params.append(run_id)
        with self.transaction() as conn:
            cur = conn.execute(
                f"UPDATE runs SET {', '.join(updates)} WHERE run_id = ?",
                tuple(params),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return None if row is None else self._row_to_run(row)

    # --- Steps ---
    def create_step(
        self,
        run_id: str,
        agent_id: str,
        *,
        task_id: str | None = None,
        status: str = "queued",
        execution_engine: str = "local-deterministic",
        provider: str = "none",
        model: str = "deterministic-v1",
        input_payload: Mapping[str, Any] | None = None,
        output_payload: Mapping[str, Any] | None = None,
        tool_executions: Sequence[Mapping[str, Any]] = (),
        citations: Sequence[Mapping[str, Any]] = (),
        limitations: Sequence[str] = (),
        tokens_used: int = 0,
        duration_ms: int = 0,
        error: str | None = None,
        started_at: str | None = None,
        step_id: str | None = None,
    ) -> StepRecord:
        now = utc_now_iso()
        sid = step_id or _gen_id("stp")
        safe_input = self._redact_obj(dict(input_payload or {}))
        safe_output = self._redact_obj(dict(output_payload or {}))
        safe_tools = [self._redact_obj(dict(t)) for t in tool_executions]
        safe_citations = [self._redact_obj(dict(c)) for c in citations]
        safe_limitations = [self._redact_text(item) for item in limitations]
        safe_error = None if error is None else self._redact_text(error)
        record = StepRecord(
            step_id=sid,
            run_id=run_id,
            task_id=task_id,
            agent_id=agent_id,
            status=status,  # type: ignore[arg-type]
            execution_engine=execution_engine,  # type: ignore[arg-type]
            provider=provider,  # type: ignore[arg-type]
            model=model,
            is_simulated=False,
            input_payload=safe_input,
            output_payload=safe_output,
            tool_executions=safe_tools,
            citations=safe_citations,
            limitations=safe_limitations,
            tokens_used=tokens_used,
            duration_ms=duration_ms,
            error=safe_error,
            started_at=started_at,
            created_at=now,
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO steps (
                    step_id, run_id, task_id, agent_id, status, execution_engine, provider, model,
                    is_simulated, input_json, output_json, tool_executions_json, citations_json,
                    limitations_json, tokens_used, duration_ms, error,
                    started_at, finished_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    record.step_id,
                    record.run_id,
                    record.task_id,
                    record.agent_id,
                    record.status,
                    record.execution_engine,
                    record.provider,
                    record.model,
                    canonical_json(record.input_payload),
                    canonical_json(record.output_payload),
                    canonical_json(record.tool_executions),
                    canonical_json(record.citations),
                    canonical_json(record.limitations),
                    record.tokens_used,
                    record.duration_ms,
                    record.error,
                    record.started_at,
                    record.created_at,
                ),
            )
        return record

    def _row_to_step(self, row: sqlite3.Row) -> StepRecord:
        return StepRecord(
            step_id=str(row["step_id"]),
            run_id=str(row["run_id"]),
            task_id=None if row["task_id"] is None else str(row["task_id"]),
            agent_id=str(row["agent_id"]),
            status=row["status"],
            execution_engine=row["execution_engine"],
            provider=row["provider"],
            model=str(row["model"]),
            is_simulated=False if int(row["is_simulated"]) == 0 else True,  # type: ignore[arg-type]
            input_payload=json.loads(str(row["input_json"])),
            output_payload=json.loads(str(row["output_json"])),
            tool_executions=json.loads(str(row["tool_executions_json"])),
            citations=json.loads(str(row["citations_json"])),
            limitations=json.loads(str(row["limitations_json"])),
            tokens_used=int(row["tokens_used"]),
            duration_ms=int(row["duration_ms"]),
            error=None if row["error"] is None else str(row["error"]),
            started_at=None if row["started_at"] is None else str(row["started_at"]),
            finished_at=None if row["finished_at"] is None else str(row["finished_at"]),
            created_at=str(row["created_at"]),
        )

    def get_step(self, step_id: str) -> StepRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM steps WHERE step_id = ?", (step_id,)).fetchone()
        return None if row is None else self._row_to_step(row)

    def list_steps(self, run_id: str) -> list[StepRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY created_at ASC", (run_id,)
            ).fetchall()
        return [self._row_to_step(row) for row in rows]

    def update_step(
        self,
        step_id: str,
        *,
        status: str | None = None,
        output_payload: Mapping[str, Any] | None = None,
        tool_executions: Sequence[Mapping[str, Any]] | None = None,
        citations: Sequence[Mapping[str, Any]] | None = None,
        limitations: Sequence[str] | None = None,
        tokens_used: int | None = None,
        duration_ms: int | None = None,
        error: str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> StepRecord | None:
        updates: list[str] = []
        params: list[Any] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if output_payload is not None:
            updates.append("output_json = ?")
            params.append(self._redact_json(dict(output_payload)))
        if tool_executions is not None:
            updates.append("tool_executions_json = ?")
            params.append(self._redact_json([dict(t) for t in tool_executions]))
        if citations is not None:
            updates.append("citations_json = ?")
            params.append(self._redact_json([dict(c) for c in citations]))
        if limitations is not None:
            updates.append("limitations_json = ?")
            params.append(canonical_json([self._redact_text(item) for item in limitations]))
        if tokens_used is not None:
            updates.append("tokens_used = ?")
            params.append(tokens_used)
        if duration_ms is not None:
            updates.append("duration_ms = ?")
            params.append(duration_ms)
        if error is not None:
            updates.append("error = ?")
            params.append(self._redact_text(error))
        if started_at is not None:
            updates.append("started_at = ?")
            params.append(started_at)
        if finished_at is not None:
            updates.append("finished_at = ?")
            params.append(finished_at)
        if not updates:
            return self.get_step(step_id)
        params.append(step_id)
        with self.transaction() as conn:
            cur = conn.execute(
                f"UPDATE steps SET {', '.join(updates)} WHERE step_id = ?",
                tuple(params),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM steps WHERE step_id = ?", (step_id,)).fetchone()
        return None if row is None else self._row_to_step(row)

    # --- Messages ---
    def create_message(
        self,
        role: str,
        sender: str,
        content: str,
        *,
        run_id: str | None = None,
        step_id: str | None = None,
        message_type: str = "status",
        recipient: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        message_id: str | None = None,
    ) -> MessageRecord:
        now = utc_now_iso()
        mid = message_id or _gen_id("msg")
        safe_content = self._redact_text(content)
        safe_meta = self._redact_obj(dict(metadata or {}))
        record = MessageRecord(
            message_id=mid,
            run_id=run_id,
            step_id=step_id,
            role=role,  # type: ignore[arg-type]
            message_type=message_type,  # type: ignore[arg-type]
            sender=self._redact_text(sender),
            recipient=None if recipient is None else self._redact_text(recipient),
            content=safe_content,
            metadata=safe_meta,
            created_at=now,
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    message_id, run_id, step_id, role, message_type, sender, recipient,
                    content, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.message_id,
                    record.run_id,
                    record.step_id,
                    record.role,
                    record.message_type,
                    record.sender,
                    record.recipient,
                    record.content,
                    canonical_json(record.metadata),
                    record.created_at,
                ),
            )
        return record

    def list_messages(self, *, run_id: str | None = None, limit: int = 200) -> list[MessageRecord]:
        safe_limit = max(1, min(int(limit), 1000))
        with self._lock:
            if run_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM messages WHERE run_id = ? ORDER BY created_at ASC LIMIT ?",
                    (run_id, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM messages ORDER BY created_at DESC LIMIT ?", (safe_limit,)
                ).fetchall()
        return [
            MessageRecord(
                message_id=str(row["message_id"]),
                run_id=None if row["run_id"] is None else str(row["run_id"]),
                step_id=None if row["step_id"] is None else str(row["step_id"]),
                role=row["role"],
                message_type=row["message_type"],
                sender=str(row["sender"]),
                recipient=None if row["recipient"] is None else str(row["recipient"]),
                content=str(row["content"]),
                metadata=json.loads(str(row["metadata_json"])),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    # --- Artifacts ---
    def create_artifact(
        self,
        name: str,
        content: str,
        *,
        run_id: str | None = None,
        step_id: str | None = None,
        agent_id: str | None = None,
        kind: str = "markdown",
        mime_type: str = "text/markdown",
        envelope: Mapping[str, Any] | None = None,
        artifact_id: str | None = None,
    ) -> ArtifactRecord:
        now = utc_now_iso()
        aid = artifact_id or _gen_id("art")
        safe_name = self._redact_text(name)
        safe_content = self._redact_text(content)
        encoded = safe_content.encode("utf-8")
        sha256 = hashlib.sha256(encoded).hexdigest()
        size_bytes = len(encoded)
        safe_envelope = self._redact_obj(dict(envelope or {}))
        record = ArtifactRecord(
            artifact_id=aid,
            run_id=run_id,
            step_id=step_id,
            agent_id=agent_id,
            name=safe_name,
            kind=kind,  # type: ignore[arg-type]
            mime_type=mime_type,
            content=safe_content,
            sha256=sha256,
            size_bytes=size_bytes,
            envelope=safe_envelope,
            created_at=now,
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO artifacts (
                    artifact_id, run_id, step_id, agent_id, name, kind, mime_type,
                    content, sha256, size_bytes, envelope_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.artifact_id,
                    record.run_id,
                    record.step_id,
                    record.agent_id,
                    record.name,
                    record.kind,
                    record.mime_type,
                    record.content,
                    record.sha256,
                    record.size_bytes,
                    canonical_json(record.envelope),
                    record.created_at,
                ),
            )
        return record

    def _row_to_artifact(self, row: sqlite3.Row) -> ArtifactRecord:
        return ArtifactRecord(
            artifact_id=str(row["artifact_id"]),
            run_id=None if row["run_id"] is None else str(row["run_id"]),
            step_id=None if row["step_id"] is None else str(row["step_id"]),
            agent_id=None if row["agent_id"] is None else str(row["agent_id"]),
            name=str(row["name"]),
            kind=row["kind"],
            mime_type=str(row["mime_type"]),
            content=str(row["content"]),
            sha256=str(row["sha256"]),
            size_bytes=int(row["size_bytes"]),
            envelope=json.loads(str(row["envelope_json"])),
            created_at=str(row["created_at"]),
        )

    def get_artifact(self, artifact_id: str) -> ArtifactRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
        return None if row is None else self._row_to_artifact(row)

    def list_artifacts(self, *, run_id: str | None = None, limit: int = 100) -> list[ArtifactRecord]:
        safe_limit = max(1, min(int(limit), 1000))
        with self._lock:
            if run_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM artifacts WHERE run_id = ? ORDER BY created_at DESC LIMIT ?",
                    (run_id, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM artifacts ORDER BY created_at DESC LIMIT ?", (safe_limit,)
                ).fetchall()
        return [self._row_to_artifact(row) for row in rows]

    # --- Events ---
    def append_event(
        self,
        run_id: str,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
    ) -> EventRecord:
        now = utc_now_iso()
        eid = _gen_id("evt")
        safe_type = self._redact_text(event_type)
        safe_payload = self._redact_obj(dict(payload or {}))
        if not isinstance(safe_payload, dict):
            safe_payload = {"value": safe_payload}
        payload_json = canonical_json(safe_payload)
        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO events (event_id, run_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (eid, run_id, safe_type, payload_json, now),
            )
            seq = int(cur.lastrowid or 0)
        return EventRecord(
            seq=seq,
            event_id=eid,
            run_id=run_id,
            event_type=safe_type,
            payload=safe_payload,
            created_at=now,
        )

    def list_events(self, run_id: str, *, after_seq: int = 0, limit: int = 500) -> list[EventRecord]:
        safe_limit = max(1, min(int(limit), 2000))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT seq, event_id, run_id, event_type, payload_json, created_at
                FROM events WHERE run_id = ? AND seq > ? ORDER BY seq ASC LIMIT ?
                """,
                (run_id, int(after_seq), safe_limit),
            ).fetchall()
        return [
            EventRecord(
                seq=int(row["seq"]),
                event_id=str(row["event_id"]),
                run_id=str(row["run_id"]),
                event_type=str(row["event_type"]),
                payload=json.loads(str(row["payload_json"])),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    # --- Memories + FTS5 (never use INSERT OR REPLACE!) ---
    def create_memory(
        self,
        title: str,
        content: str,
        *,
        tags: Sequence[str] = (),
        source: str = "user",
        memory_id: str | None = None,
    ) -> MemoryRecord:
        now = utc_now_iso()
        mid = memory_id or _gen_id("mem")
        clean_tags = [self._redact_text(t.strip()) for t in tags if t.strip()]
        safe_title = self._redact_text(title)
        safe_content = self._redact_text(content)
        safe_source = self._redact_text(source)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO memories (memory_id, title, content, tags_json, source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, safe_title, safe_content, canonical_json(clean_tags), safe_source, now, now),
            )
        return MemoryRecord(
            memory_id=mid,
            title=safe_title,
            content=safe_content,
            tags=clean_tags,
            source=safe_source,
            created_at=now,
            updated_at=now,
        )

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            memory_id=str(row["memory_id"]),
            title=str(row["title"]),
            content=str(row["content"]),
            tags=json.loads(str(row["tags_json"])),
            source=str(row["source"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        return None if row is None else self._row_to_memory(row)

    def list_memories(self, *, limit: int = 100) -> list[MemoryRecord]:
        safe_limit = max(1, min(int(limit), 1000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories ORDER BY updated_at DESC LIMIT ?", (safe_limit,)
            ).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def update_memory(
        self,
        memory_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        tags: Sequence[str] | None = None,
    ) -> MemoryRecord | None:
        now = utc_now_iso()
        with self.transaction() as conn:
            current = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            if current is None:
                return None
            new_title = str(current["title"]) if title is None else self._redact_text(title)
            new_content = str(current["content"]) if content is None else self._redact_text(content)
            new_tags_json = (
                str(current["tags_json"])
                if tags is None
                else canonical_json([self._redact_text(t.strip()) for t in tags if t.strip()])
            )
            conn.execute(
                """
                UPDATE memories
                SET title = ?, content = ?, tags_json = ?, updated_at = ?
                WHERE memory_id = ?
                """,
                (new_title, new_content, new_tags_json, now, memory_id),
            )
            row = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        return None if row is None else self._row_to_memory(row)

    def delete_memory(self, memory_id: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
            return cur.rowcount > 0

    def search_memories(
        self,
        query: str,
        *,
        limit: int = 20,
        prefix: bool = False,
    ) -> list[MemorySearchHit]:
        escaped = escape_fts_query(query, prefix=prefix)
        if not escaped:
            return []
        safe_limit = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.memory_id, m.title, m.content, m.tags_json, m.updated_at,
                       snippet(memories_fts, 1, '[', ']', '...', 16) AS snippet,
                       bm25(memories_fts) AS rank
                FROM memories_fts
                JOIN memories m ON m.id = memories_fts.rowid
                WHERE memories_fts MATCH ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (escaped, safe_limit),
            ).fetchall()
        return [
            MemorySearchHit(
                memory_id=str(row["memory_id"]),
                title=str(row["title"]),
                content=str(row["content"]),
                tags=json.loads(str(row["tags_json"])),
                snippet=str(row["snippet"] or ""),
                rank=float(row["rank"]),
                updated_at=str(row["updated_at"]),
            )
            for row in rows
        ]

    # --- Workspace Chunks FTS5 ---
    def replace_workspace_chunks(
        self,
        doc_path: str,
        chunks: Sequence[Mapping[str, Any]],
    ) -> int:
        """Replace all indexed FTS5 chunks for ``doc_path`` atomically."""
        with self.transaction() as conn:
            conn.execute("DELETE FROM workspace_chunks_fts WHERE doc_path = ?", (doc_path,))
            for idx, chunk in enumerate(chunks):
                safe_content = self._redact_text(str(chunk["content"]))
                chunk_sha = str(
                    chunk.get("sha256") or hashlib.sha256(safe_content.encode("utf-8")).hexdigest()
                )
                conn.execute(
                    """
                    INSERT INTO workspace_chunks_fts (
                        doc_path, chunk_index, start_line, end_line, sha256, content
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_path,
                        int(chunk.get("chunk_index", idx)),
                        int(chunk.get("start_line", 1)),
                        int(chunk.get("end_line", 1)),
                        chunk_sha,
                        safe_content,
                    ),
                )
        return len(chunks)

    def delete_workspace_chunks(self, doc_path: str) -> int:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM workspace_chunks_fts WHERE doc_path = ?", (doc_path,))
            return cur.rowcount

    def search_workspace_chunks(
        self,
        query: str,
        *,
        limit: int = 20,
        prefix: bool = False,
    ) -> list[WorkspaceChunkHit]:
        escaped = escape_fts_query(query, prefix=prefix)
        if not escaped:
            return []
        safe_limit = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT doc_path, chunk_index, start_line, end_line, sha256, content,
                       snippet(workspace_chunks_fts, 5, '[', ']', '...', 16) AS snippet,
                       bm25(workspace_chunks_fts) AS rank
                FROM workspace_chunks_fts
                WHERE workspace_chunks_fts MATCH ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (escaped, safe_limit),
            ).fetchall()
        return [
            WorkspaceChunkHit(
                doc_path=str(row["doc_path"]),
                chunk_index=int(row["chunk_index"]),
                start_line=int(row["start_line"]),
                end_line=int(row["end_line"]),
                sha256=str(row["sha256"]),
                content=str(row["content"]),
                snippet=str(row["snippet"] or ""),
                rank=float(row["rank"]),
            )
            for row in rows
        ]

    # --- SOPs ---
    def create_sop(
        self,
        title: str,
        content: str,
        *,
        tags: Sequence[str] = (),
        status: str = "active",
        sop_id: str | None = None,
    ) -> SOPRecord:
        now = utc_now_iso()
        sid = sop_id or _gen_id("sop")
        clean_tags = [self._redact_text(t.strip()) for t in tags if t.strip()]
        record = SOPRecord(
            sop_id=sid,
            title=self._redact_text(title),
            content=self._redact_text(content),
            tags=clean_tags,
            version=1,
            status=status,  # type: ignore[arg-type]
            created_at=now,
            updated_at=now,
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO sops (sop_id, title, content, tags_json, version, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (
                    record.sop_id,
                    record.title,
                    record.content,
                    canonical_json(record.tags),
                    record.status,
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    def _row_to_sop(self, row: sqlite3.Row) -> SOPRecord:
        return SOPRecord(
            sop_id=str(row["sop_id"]),
            title=str(row["title"]),
            content=str(row["content"]),
            tags=json.loads(str(row["tags_json"])),
            version=int(row["version"]),
            status=row["status"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def get_sop(self, sop_id: str) -> SOPRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sops WHERE sop_id = ?", (sop_id,)).fetchone()
        return None if row is None else self._row_to_sop(row)

    def list_sops(self, *, status: str | None = None) -> list[SOPRecord]:
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    "SELECT * FROM sops WHERE status = ? ORDER BY updated_at DESC", (status,)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM sops ORDER BY updated_at DESC").fetchall()
        return [self._row_to_sop(row) for row in rows]

    def update_sop(
        self,
        sop_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        tags: Sequence[str] | None = None,
        status: str | None = None,
    ) -> SOPRecord | None:
        now = utc_now_iso()
        with self.transaction() as conn:
            current = conn.execute("SELECT * FROM sops WHERE sop_id = ?", (sop_id,)).fetchone()
            if current is None:
                return None
            new_title = str(current["title"]) if title is None else self._redact_text(title)
            new_content = str(current["content"]) if content is None else self._redact_text(content)
            new_tags_json = (
                str(current["tags_json"])
                if tags is None
                else canonical_json([self._redact_text(t.strip()) for t in tags if t.strip()])
            )
            new_status = str(current["status"]) if status is None else status
            new_version = int(current["version"]) + 1
            conn.execute(
                """
                UPDATE sops
                SET title = ?, content = ?, tags_json = ?, version = ?, status = ?, updated_at = ?
                WHERE sop_id = ?
                """,
                (new_title, new_content, new_tags_json, new_version, new_status, now, sop_id),
            )
            row = conn.execute("SELECT * FROM sops WHERE sop_id = ?", (sop_id,)).fetchone()
        return None if row is None else self._row_to_sop(row)

    def delete_sop(self, sop_id: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM sops WHERE sop_id = ?", (sop_id,))
            return cur.rowcount > 0

    # --- Schedules (strictly record-only) ---
    def create_schedule(
        self,
        title: str,
        due_at: str,
        *,
        description: str = "",
        recurrence: str | None = None,
        status: str = "scheduled",
        schedule_id: str | None = None,
    ) -> ScheduleRecord:
        now = utc_now_iso()
        sid = schedule_id or _gen_id("sch")
        record = ScheduleRecord(
            schedule_id=sid,
            title=self._redact_text(title),
            description=self._redact_text(description),
            due_at=due_at,
            recurrence=recurrence,
            status=status,  # type: ignore[arg-type]
            delivery_mode="record-only",
            created_at=now,
            updated_at=now,
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO schedules (
                    schedule_id, title, description, due_at, recurrence,
                    status, delivery_mode, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'record-only', ?, ?)
                """,
                (
                    record.schedule_id,
                    record.title,
                    record.description,
                    record.due_at,
                    record.recurrence,
                    record.status,
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    def list_schedules(self, *, status: str | None = None) -> list[ScheduleRecord]:
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    "SELECT * FROM schedules WHERE status = ? ORDER BY due_at ASC", (status,)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM schedules ORDER BY due_at ASC").fetchall()
        return [ScheduleRecord(**dict(row)) for row in rows]

    # --- Settings metadata (blocks secret keys) ---
    def set_setting_meta(self, key: str, value: str) -> SettingMetaRecord:
        if _is_forbidden_setting_key(key):
            raise ValueError(
                f"Refusing to persist secret-like key {key!r} in settings_meta. "
                "Store secrets strictly in environment variables."
            )
        now = utc_now_iso()
        safe_val = self._redact_text(value)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO settings_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, safe_val, now),
            )
        return SettingMetaRecord(key=key, value=safe_val, updated_at=now)

    def get_setting_meta(self, key: str) -> SettingMetaRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT key, value, updated_at FROM settings_meta WHERE key = ?", (key,)
            ).fetchone()
        return None if row is None else SettingMetaRecord(**dict(row))

    def list_settings_meta(self) -> list[SettingMetaRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value, updated_at FROM settings_meta ORDER BY key ASC"
            ).fetchall()
        return [SettingMetaRecord(**dict(row)) for row in rows]


__all__ = [
    "Database",
    "GENESIS_HASH",
    "canonical_json",
    "compute_audit_row_hash",
    "escape_fts_query",
    "utc_now_iso",
]
