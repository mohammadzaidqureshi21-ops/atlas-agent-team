"""Concurrency-safe human-in-the-loop approval state machine with payload binding."""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from agent_team.db import Database, canonical_json, utc_now_iso
from agent_team.schemas import ApprovalRecord, RiskTier
from agent_team.security.secrets import SecretScanner

_VALID_RISK_TIERS: frozenset[str] = frozenset(
    {"read", "analyze", "write_local", "exec_local", "external"}
)
_DECISION_MAP: dict[str, str] = {
    "approve": "approved",
    "approved": "approved",
    "deny": "denied",
    "denied": "denied",
}
_ISO_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


class ApprovalError(Exception):
    """Base error for approval workflow failures."""


class ApprovalNotFoundError(ApprovalError):
    """Raised when an approval ID does not exist."""


class ApprovalValidationError(ApprovalError):
    """Raised when approval arguments, timestamps, or decisions are invalid."""


class ApprovalStateError(ApprovalError):
    """Raised when an approval transition is invalid for the current state."""


class ApprovalExpiredError(ApprovalStateError):
    """Raised when attempting to decide an approval whose TTL has elapsed."""


def _normalize_timestamp(value: str | datetime | None, *, default_now: bool = False) -> str | None:
    if value is None:
        return utc_now_iso() if default_now else None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ApprovalValidationError("Timestamps must be timezone-aware (naive datetimes rejected).")
        return value.astimezone(UTC).strftime(_ISO_FORMAT)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ApprovalValidationError("Timestamp string must not be empty.")
        normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ApprovalValidationError(f"Invalid ISO-8601 timestamp: {value!r}.") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ApprovalValidationError(
                f"Timestamp {value!r} must include a timezone offset or trailing 'Z'."
            )
        return parsed.astimezone(UTC).strftime(_ISO_FORMAT)
    raise ApprovalValidationError(f"Unsupported timestamp type: {type(value).__name__}.")


def _compute_args_sha256(args: Any) -> str:
    try:
        serialized = canonical_json(args)
    except (TypeError, ValueError) as exc:
        raise ApprovalValidationError(f"Approval payload is not canonically JSON-serializable: {exc}") from exc
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _row_to_approval(row: Any) -> ApprovalRecord:
    preview_raw = json.loads(str(row["args_preview_json"]))
    preview_dict = preview_raw if isinstance(preview_raw, dict) else {"value": preview_raw}
    return ApprovalRecord(
        approval_id=str(row["approval_id"]),
        run_id=None if row["run_id"] is None else str(row["run_id"]),
        step_id=None if row["step_id"] is None else str(row["step_id"]),
        agent_id=str(row["agent_id"]),
        tool_name=str(row["tool_name"]),
        risk_tier=row["risk_tier"],
        args_preview=preview_dict,
        args_sha256=None if row["args_sha256"] is None else str(row["args_sha256"]),
        reason=str(row["reason"]),
        status=row["status"],
        decision_note=str(row["decision_note"]),
        decided_by=None if row["decided_by"] is None else str(row["decided_by"]),
        created_at=str(row["created_at"]),
        decided_at=None if row["decided_at"] is None else str(row["decided_at"]),
        expires_at=None if row["expires_at"] is None else str(row["expires_at"]),
    )


class ApprovalService:
    """Persists, expires, decides, and payload-verifies gated tool approvals atomically."""

    def __init__(
        self,
        db: Database,
        *,
        scanner: SecretScanner | None = None,
        default_ttl_seconds: int = 3600,
    ) -> None:
        if default_ttl_seconds <= 0:
            raise ApprovalValidationError("default_ttl_seconds must be a positive integer.")
        self._db = db
        self._scanner = scanner if scanner is not None else SecretScanner()
        self._default_ttl_seconds = int(default_ttl_seconds)

    def _redact_preview(self, args_preview: Any) -> dict[str, Any]:
        if args_preview is None:
            return {}
        if isinstance(args_preview, str):
            redacted_str, _findings = self._scanner.redact(args_preview)
            return {"text": redacted_str}
        if isinstance(args_preview, Mapping):
            redacted_obj, _count = self._scanner.redact_obj(dict(args_preview))
            if isinstance(redacted_obj, dict):
                return redacted_obj
            return {"value": redacted_obj}
        redacted_val, _count = self._scanner.redact_obj(args_preview)
        return {"value": redacted_val}

    def request(
        self,
        run_id: str | None,
        step_id: str | None,
        agent_id: str,
        tool_name: str,
        risk_tier: str,
        args_preview: Any,
        reason: str,
        *,
        args: Any = None,
        expires_at: str | datetime | None = None,
    ) -> ApprovalRecord:
        """Create a pending approval bound to canonical payload SHA-256 with audit logging."""
        if not agent_id or not agent_id.strip():
            raise ApprovalValidationError("agent_id must not be blank.")
        if not tool_name or not tool_name.strip():
            raise ApprovalValidationError("tool_name must not be blank.")
        if not reason or not reason.strip():
            raise ApprovalValidationError("reason must not be blank.")
        if risk_tier not in _VALID_RISK_TIERS:
            raise ApprovalValidationError(
                f"risk_tier must be one of {sorted(_VALID_RISK_TIERS)}, got {risk_tier!r}."
            )

        if args is not None:
            args_sha256: str | None = _compute_args_sha256(args)
        elif args_preview is not None:
            args_sha256 = _compute_args_sha256(args_preview)
        else:
            args_sha256 = None

        safe_agent = self._scanner.redact(agent_id.strip())[0]
        safe_tool = self._scanner.redact(tool_name.strip())[0]
        safe_preview = self._redact_preview(args_preview)
        safe_reason = self._scanner.redact(reason)[0]
        created_at = utc_now_iso()

        if expires_at is None:
            expiry_dt = datetime.now(UTC) + timedelta(seconds=self._default_ttl_seconds)
            expires_at_iso: str | None = expiry_dt.strftime(_ISO_FORMAT)
        else:
            expires_at_iso = _normalize_timestamp(expires_at, default_now=False)

        approval_id = f"apr_{uuid.uuid4().hex[:16]}"
        preview_json = canonical_json(safe_preview)
        validated_tier: RiskTier = risk_tier  # type: ignore[assignment]

        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO approvals (
                    approval_id, run_id, step_id, agent_id, tool_name, risk_tier,
                    args_preview_json, args_sha256, reason, status, decision_note,
                    decided_by, created_at, decided_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', '', NULL, ?, NULL, ?)
                """,
                (
                    approval_id,
                    run_id,
                    step_id,
                    safe_agent,
                    safe_tool,
                    validated_tier,
                    preview_json,
                    args_sha256,
                    safe_reason,
                    created_at,
                    expires_at_iso,
                ),
            )
            self._db.append_audit(
                safe_agent,
                "approval.requested",
                approval_id,
                {
                    "tool_name": safe_tool,
                    "risk_tier": validated_tier,
                    "args_preview": safe_preview,
                    "args_sha256": args_sha256,
                    "reason": safe_reason,
                    "expires_at": expires_at_iso,
                },
                run_id=run_id,
            )

        return ApprovalRecord(
            approval_id=approval_id,
            run_id=run_id,
            step_id=step_id,
            agent_id=safe_agent,
            tool_name=safe_tool,
            risk_tier=validated_tier,
            args_preview=safe_preview,
            args_sha256=args_sha256,
            reason=safe_reason,
            status="pending",
            decision_note="",
            decided_by=None,
            created_at=created_at,
            decided_at=None,
            expires_at=expires_at_iso,
        )

    def _expire_row_if_due(self, conn: Any, row: Any, now_iso: str) -> bool:
        status = str(row["status"])
        expires_at = None if row["expires_at"] is None else str(row["expires_at"])
        if status != "pending" or expires_at is None or expires_at > now_iso:
            return False
        approval_id = str(row["approval_id"])
        cur = conn.execute(
            """
            UPDATE approvals
            SET status = 'expired', decided_at = ?
            WHERE approval_id = ?
              AND status = 'pending'
              AND expires_at IS NOT NULL
              AND expires_at <= ?
            """,
            (now_iso, approval_id, now_iso),
        )
        if cur.rowcount == 1:
            self._db.append_audit(
                "system",
                "approval.expired",
                approval_id,
                {
                    "tool_name": str(row["tool_name"]),
                    "expired_at": expires_at,
                    "observed_at": now_iso,
                },
                run_id=None if row["run_id"] is None else str(row["run_id"]),
            )
            return True
        return False

    def decide(
        self,
        approval_id: str,
        decision: str,
        note: str = "",
        *,
        actor: str = "operator",
        now: str | datetime | None = None,
    ) -> ApprovalRecord:
        """Atomically approve or deny a pending approval, committing lazy expiry before raising."""
        normalized_decision = decision.strip().lower() if isinstance(decision, str) else ""
        target_status = _DECISION_MAP.get(normalized_decision)
        if target_status is None:
            raise ApprovalValidationError(
                f"decision must be one of {sorted(_DECISION_MAP)}, got {decision!r}."
            )

        now_iso = _normalize_timestamp(now, default_now=True)
        assert now_iso is not None
        safe_note = self._scanner.redact(note)[0]
        safe_actor = self._scanner.redact(actor.strip() or "operator")[0]

        expired_at: str | None = None
        updated_record: ApprovalRecord | None = None

        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(f"Approval {approval_id!r} not found.")

            status = str(row["status"])
            if status == "expired":
                raise ApprovalExpiredError(f"Approval {approval_id!r} has already expired.")
            if status != "pending":
                raise ApprovalStateError(
                    f"Approval {approval_id!r} is in state {status!r} and cannot be decided."
                )

            if self._expire_row_if_due(conn, row, now_iso):
                expired_at = str(row["expires_at"])
            else:
                cur = conn.execute(
                    """
                    UPDATE approvals
                    SET status = ?, decision_note = ?, decided_by = ?, decided_at = ?
                    WHERE approval_id = ?
                      AND status = 'pending'
                      AND (expires_at IS NULL OR expires_at > ?)
                    """,
                    (target_status, safe_note, safe_actor, now_iso, approval_id, now_iso),
                )
                if cur.rowcount != 1:
                    raise ApprovalStateError(
                        f"Approval {approval_id!r} could not be transitioned due to concurrent update."
                    )
                self._db.append_audit(
                    safe_actor,
                    f"approval.{target_status}",
                    approval_id,
                    {
                        "tool_name": str(row["tool_name"]),
                        "decision": target_status,
                        "note": safe_note,
                    },
                    run_id=None if row["run_id"] is None else str(row["run_id"]),
                )
                updated_row = conn.execute(
                    "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
                ).fetchone()
                updated_record = _row_to_approval(updated_row)

        if expired_at is not None:
            raise ApprovalExpiredError(
                f"Approval {approval_id!r} expired at {expired_at} and cannot be decided."
            )
        assert updated_record is not None
        return updated_record

    def expire_stale(self, now: str | datetime | None = None) -> int:
        """Transition all pending approvals past their ``expires_at`` timestamp to ``expired``."""
        now_iso = _normalize_timestamp(now, default_now=True)
        assert now_iso is not None
        expired_count = 0
        with self._db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM approvals
                WHERE status = 'pending' AND expires_at IS NOT NULL AND expires_at <= ?
                ORDER BY created_at ASC
                """,
                (now_iso,),
            ).fetchall()
            for row in rows:
                if self._expire_row_if_due(conn, row, now_iso):
                    expired_count += 1
        return expired_count

    def get(self, approval_id: str, *, now: str | datetime | None = None) -> ApprovalRecord:
        """Fetch an approval by ID, lazily expiring and persisting it if past TTL."""
        now_iso = _normalize_timestamp(now, default_now=True)
        assert now_iso is not None
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(f"Approval {approval_id!r} not found.")
            if self._expire_row_if_due(conn, row, now_iso):
                row = conn.execute(
                    "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
                ).fetchone()
        return _row_to_approval(row)

    def list_pending(self, *, now: str | datetime | None = None) -> list[ApprovalRecord]:
        """Expire any overdue pending approvals and return remaining pending rows."""
        now_iso = _normalize_timestamp(now, default_now=True)
        assert now_iso is not None
        with self._db.transaction() as conn:
            stale_rows = conn.execute(
                """
                SELECT * FROM approvals
                WHERE status = 'pending' AND expires_at IS NOT NULL AND expires_at <= ?
                ORDER BY created_at ASC
                """,
                (now_iso,),
            ).fetchall()
            for row in stale_rows:
                self._expire_row_if_due(conn, row, now_iso)
            rows = conn.execute(
                "SELECT * FROM approvals WHERE status = 'pending' ORDER BY created_at ASC"
            ).fetchall()
        return [_row_to_approval(row) for row in rows]

    def list_all(
        self,
        *,
        status: str | None = None,
        now: str | datetime | None = None,
    ) -> list[ApprovalRecord]:
        """Expire overdue pending approvals and return all rows (optionally filtered by status)."""
        now_iso = _normalize_timestamp(now, default_now=True)
        assert now_iso is not None
        with self._db.transaction() as conn:
            stale_rows = conn.execute(
                """
                SELECT * FROM approvals
                WHERE status = 'pending' AND expires_at IS NOT NULL AND expires_at <= ?
                ORDER BY created_at ASC
                """,
                (now_iso,),
            ).fetchall()
            for row in stale_rows:
                self._expire_row_if_due(conn, row, now_iso)
            if status:
                rows = conn.execute(
                    "SELECT * FROM approvals WHERE status = ? ORDER BY created_at ASC",
                    (status.strip().lower(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM approvals ORDER BY created_at ASC"
                ).fetchall()
        return [_row_to_approval(row) for row in rows]

    def verify_payload(
        self,
        approval_id: str,
        args: Any,
        *,
        require_approved: bool = True,
        now: str | datetime | None = None,
    ) -> bool:
        """Verify canonical SHA-256 of ``args`` against stored binding; fail closed."""
        record = self.get(approval_id, now=now)
        if record.args_sha256 is None:
            return False
        if record.status in ("expired", "denied"):
            return False
        if require_approved and record.status != "approved":
            return False
        try:
            candidate_hash = _compute_args_sha256(args)
        except ApprovalValidationError:
            return False
        return hmac.compare_digest(record.args_sha256, candidate_hash)

    def mark_executed(self, approval_id: str, *, actor: str = "system") -> ApprovalRecord:
        """Atomically mark an approved record as ``executed`` with audit logging."""
        safe_actor = self._scanner.redact(actor.strip() or "system")[0]
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(f"Approval {approval_id!r} not found.")
            status = str(row["status"])
            if status != "approved":
                raise ApprovalStateError(
                    f"Approval {approval_id!r} must be 'approved' before execution, got {status!r}."
                )
            cur = conn.execute(
                "UPDATE approvals SET status = 'executed' WHERE approval_id = ? AND status = 'approved'",
                (approval_id,),
            )
            if cur.rowcount != 1:
                raise ApprovalStateError(
                    f"Approval {approval_id!r} could not be marked executed due to concurrent update."
                )
            self._db.append_audit(
                safe_actor,
                "approval.executed",
                approval_id,
                {"tool_name": str(row["tool_name"])},
                run_id=None if row["run_id"] is None else str(row["run_id"]),
            )
            updated_row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        return _row_to_approval(updated_row)


__all__ = [
    "ApprovalError",
    "ApprovalExpiredError",
    "ApprovalNotFoundError",
    "ApprovalService",
    "ApprovalStateError",
    "ApprovalValidationError",
]
