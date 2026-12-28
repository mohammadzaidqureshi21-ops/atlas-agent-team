"""SQLite-persisted run event bus supporting SSE replay via seq numbers."""

from __future__ import annotations

from typing import Any

from agent_team.db import Database
from agent_team.schemas import EventRecord


class EventBus:
    """Appends and replays ordered run events persisted in SQLite."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def publish(
        self,
        run_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> EventRecord:
        return self._db.append_event(run_id, event_type, payload or {})

    def replay(
        self,
        run_id: str,
        *,
        after_seq: int = 0,
        limit: int = 500,
    ) -> list[EventRecord]:
        return self._db.list_events(run_id, after_seq=max(0, int(after_seq)), limit=limit)


__all__ = ["EventBus"]
