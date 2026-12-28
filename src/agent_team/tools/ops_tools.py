"""Operations, persistent SQLite memory, SOP library, and honest record-only schedule tools."""

from __future__ import annotations

from typing import Any

from agent_team.schemas import Citation
from agent_team.tools.registry import RunContext, ToolResult, ToolSpec, ToolValidationError


def _memory_write(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    title = str(args.get("title") or "").strip()
    content = str(args.get("content") or "").strip()
    tags_raw = args.get("tags") or []
    tags = [str(t).strip() for t in tags_raw if str(t).strip()] if isinstance(tags_raw, list) else []
    source = str(args.get("source") or "agent").strip()
    if not title or not content:
        raise ToolValidationError("Arguments 'title' and 'content' are required for memory.write.")
    rec = ctx.db.create_memory(title, content, tags=tags, source=source)
    return ToolResult(
        tool_name="memory.write",
        agent_id="system",
        status="ok",
        output={"summary": f"Saved memory '{rec.title}' ({rec.memory_id}).", "memory": rec.model_dump()},
        citations=[Citation(source_type="memory", source=f"memory:{rec.memory_id}")],
    )


def _memory_read(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    memory_id = str(args.get("memory_id") or "").strip()
    if not memory_id:
        items = ctx.db.list_memories(limit=max(1, min(int(args.get("limit") or 50), 200)))
        return ToolResult(
            tool_name="memory.read",
            agent_id="system",
            status="ok",
            output={"summary": f"Listed {len(items)} memory entries.", "memories": [m.model_dump() for m in items]},
        )
    rec = ctx.db.get_memory(memory_id)
    if rec is None:
        raise ToolValidationError(f"Memory {memory_id!r} not found.")
    return ToolResult(
        tool_name="memory.read",
        agent_id="system",
        status="ok",
        output={"summary": f"Loaded memory '{rec.title}'.", "memory": rec.model_dump()},
        citations=[Citation(source_type="memory", source=f"memory:{rec.memory_id}")],
    )


def _memory_search(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    query = str(args.get("query") or "").strip()
    if not query:
        raise ToolValidationError("Argument 'query' is required for memory.search.")
    limit = max(1, min(int(args.get("limit") or 10), 50))
    prefix = bool(args.get("prefix", False))
    hits = ctx.db.search_memories(query, limit=limit, prefix=prefix)
    citations = [
        Citation(source_type="memory", source=f"memory:{h.memory_id}", excerpt=h.snippet[:200])
        for h in hits
    ]
    return ToolResult(
        tool_name="memory.search",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Found {len(hits)} memory match(es) for {query!r}.",
            "query": query,
            "hits": [h.model_dump() for h in hits],
        },
        citations=citations,
    )


def _sop_list(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    status = args.get("status")
    items = ctx.db.list_sops(status=str(status) if status else None)
    return ToolResult(
        tool_name="sop.list",
        agent_id="system",
        status="ok",
        output={"summary": f"Listed {len(items)} SOP record(s).", "sops": [s.model_dump() for s in items]},
    )


def _sop_crud(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    action = str(args.get("action") or "list").strip().lower()
    if action == "list":
        return _sop_list(args, ctx)
    if action == "create":
        title = str(args.get("title") or "").strip()
        content = str(args.get("content") or "").strip()
        tags = [str(t).strip() for t in (args.get("tags") or []) if str(t).strip()]
        if not title or not content:
            raise ToolValidationError("title and content are required to create an SOP.")
        rec = ctx.db.create_sop(title, content, tags=tags)
        return ToolResult(
            tool_name="sop.crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Created SOP '{rec.title}' v{rec.version}.", "sop": rec.model_dump()},
            citations=[Citation(source_type="sop", source=f"sop:{rec.sop_id}")],
        )
    if action == "get":
        sop_id = str(args.get("sop_id") or "").strip()
        rec = ctx.db.get_sop(sop_id)
        if rec is None:
            raise ToolValidationError(f"SOP {sop_id!r} not found.")
        return ToolResult(
            tool_name="sop.crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Loaded SOP '{rec.title}' v{rec.version}.", "sop": rec.model_dump()},
        )
    if action == "update":
        sop_id = str(args.get("sop_id") or "").strip()
        rec = ctx.db.update_sop(
            sop_id,
            title=args.get("title"),
            content=args.get("content"),
            tags=args.get("tags"),
            status=args.get("status"),
        )
        if rec is None:
            raise ToolValidationError(f"SOP {sop_id!r} not found.")
        return ToolResult(
            tool_name="sop.crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Updated SOP '{rec.title}' to v{rec.version}.", "sop": rec.model_dump()},
        )
    if action == "delete":
        sop_id = str(args.get("sop_id") or "").strip()
        deleted = ctx.db.delete_sop(sop_id)
        return ToolResult(
            tool_name="sop.crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Deleted SOP {sop_id}: {deleted}.", "deleted": deleted},
        )
    raise ToolValidationError(f"Unsupported sop.crud action {action!r}.")


def _ops_goal_crud(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    action = str(args.get("action") or "list").strip().lower()
    if action == "list":
        status = args.get("status")
        goals = ctx.db.list_goals(status=str(status) if status else None)
        return ToolResult(
            tool_name="ops.goal_crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Listed {len(goals)} goal(s).", "goals": [g.model_dump() for g in goals]},
        )
    if action == "create":
        title = str(args.get("title") or "").strip()
        if not title:
            raise ToolValidationError("title is required to create a goal.")
        rec = ctx.db.create_goal(
            title,
            description=str(args.get("description") or ""),
            priority=int(args.get("priority") or 3),
            target_date=args.get("target_date"),
        )
        return ToolResult(
            tool_name="ops.goal_crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Created goal '{rec.title}' ({rec.goal_id}).", "goal": rec.model_dump()},
        )
    if action == "update_status":
        goal_id = str(args.get("goal_id") or "").strip()
        status = str(args.get("status") or "").strip()
        rec = ctx.db.update_goal_status(goal_id, status)
        if rec is None:
            raise ToolValidationError(f"Goal {goal_id!r} not found.")
        return ToolResult(
            tool_name="ops.goal_crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Updated goal {goal_id} to '{rec.status}'.", "goal": rec.model_dump()},
        )
    raise ToolValidationError(f"Unsupported ops.goal_crud action {action!r}.")


def _ops_task_crud(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    action = str(args.get("action") or "list").strip().lower()
    if action == "list":
        tasks = ctx.db.list_tasks(
            mission_id=args.get("mission_id"),
            goal_id=args.get("goal_id"),
            status=args.get("status"),
        )
        return ToolResult(
            tool_name="ops.task_crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Listed {len(tasks)} task(s).", "tasks": [t.model_dump() for t in tasks]},
        )
    if action == "create":
        title = str(args.get("title") or "").strip()
        if not title:
            raise ToolValidationError("title is required to create a task.")
        rec = ctx.db.create_task(
            title,
            goal_id=args.get("goal_id"),
            mission_id=args.get("mission_id"),
            agent_id=args.get("agent_id"),
            description=str(args.get("description") or ""),
            priority=int(args.get("priority") or 3),
            depends_on=list(args.get("depends_on") or []),
        )
        return ToolResult(
            tool_name="ops.task_crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Created task '{rec.title}' ({rec.task_id}).", "task": rec.model_dump()},
        )
    if action == "update_status":
        task_id = str(args.get("task_id") or "").strip()
        status = str(args.get("status") or "").strip()
        rec = ctx.db.update_task_status(task_id, status)
        if rec is None:
            raise ToolValidationError(f"Task {task_id!r} not found.")
        return ToolResult(
            tool_name="ops.task_crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Updated task {task_id} to '{rec.status}'.", "task": rec.model_dump()},
        )
    raise ToolValidationError(f"Unsupported ops.task_crud action {action!r}.")


def _schedule_crud(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    action = str(args.get("action") or "list").strip().lower()
    if action == "list":
        schedules = ctx.db.list_schedules(status=args.get("status"))
        return ToolResult(
            tool_name="schedule.crud",
            agent_id="system",
            status="ok",
            output={
                "summary": f"Listed {len(schedules)} schedule record(s).",
                "schedules": [s.model_dump() for s in schedules],
            },
            limitations=["Schedules are stored in SQLite (record-only); no OS push notifications are sent."],
        )
    if action == "create":
        title = str(args.get("title") or "").strip()
        due_at = str(args.get("due_at") or "").strip()
        if not title or not due_at:
            raise ToolValidationError("title and due_at are required to create a schedule record.")
        rec = ctx.db.create_schedule(
            title,
            due_at,
            description=str(args.get("description") or ""),
            recurrence=args.get("recurrence"),
        )
        return ToolResult(
            tool_name="schedule.crud",
            agent_id="system",
            status="ok",
            output={"summary": f"Recorded schedule '{rec.title}' due {rec.due_at}.", "schedule": rec.model_dump()},
            limitations=["Stored as record-only in SQLite; connect a calendar/cron runner for live alerts."],
        )
    raise ToolValidationError(f"Unsupported schedule.crud action {action!r}.")


def _ops_digest(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    goals = ctx.db.list_goals()
    tasks = ctx.db.list_tasks()
    memories = ctx.db.list_memories(limit=500)
    sops = ctx.db.list_sops()
    schedules = ctx.db.list_schedules()
    pending_approvals = ctx.approvals.list_pending()
    runs = ctx.db.list_runs(limit=10)
    task_counts: dict[str, int] = {}
    for t in tasks:
        task_counts[t.status] = task_counts.get(t.status, 0) + 1

    goal_lines = [f"  - [{g.status}] {g.title}" for g in goals[:10]]
    task_lines = [f"  - [{t.status}] {t.title}" for t in tasks[:15]]
    sched_lines = [f"  - [{s.due_at}] {s.title} (record-only)" for s in schedules[:10]]

    markdown_parts = [
        "# Operations Status Digest",
        "",
        f"- **Active/Total Goals:** {sum(1 for g in goals if g.status == 'active')} / {len(goals)}",
        *goal_lines,
        f"- **Tasks:** {len(tasks)} total ({task_counts or {'none': 0}})",
        *task_lines,
        f"- **Pending Approvals:** {len(pending_approvals)}",
        f"- **Memories Stored:** {len(memories)}",
        f"- **SOPs:** {len(sops)}",
        f"- **Schedule Records (record-only):** {len(schedules)}",
        *sched_lines,
        f"- **Recent Runs:** {len(runs)}",
    ]
    markdown = "\n".join(markdown_parts)
    return ToolResult(
        tool_name="ops.digest",
        agent_id="system",
        status="ok",
        output={
            "summary": (
                f"Digest: {len(goals)} goal(s), {len(tasks)} task(s), "
                f"{len(pending_approvals)} pending approval(s), {len(memories)} memory entry/entries."
            ),
            "markdown": markdown,
            "goals": [{"goal_id": g.goal_id, "title": g.title, "status": g.status} for g in goals[:20]],
            "tasks": [{"task_id": t.task_id, "title": t.title, "status": t.status} for t in tasks[:30]],
            "schedules": [{"schedule_id": s.schedule_id, "title": s.title, "due_at": s.due_at} for s in schedules[:20]],
            "counts": {
                "goals": len(goals),
                "tasks": len(tasks),
                "task_statuses": task_counts,
                "pending_approvals": len(pending_approvals),
                "memories": len(memories),
                "sops": len(sops),
                "schedules": len(schedules),
            },
        },
        limitations=["Schedule entries are record-only in SQLite (no OS push notifications)."],
    )


def get_ops_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="memory.write",
            description="Persist a tagged memory entry into SQLite with FTS5 indexing.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "required": ["title", "content"],
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                    "tags": {"type": "array"},
                    "source": {"type": "string"},
                },
            },
            handler=_memory_write,
        ),
        ToolSpec(
            name="memory.read",
            description="Read a specific memory entry by ID or list recent entries.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "properties": {"memory_id": {"type": "string"}, "limit": {"type": "integer"}},
            },
            handler=_memory_read,
        ),
        ToolSpec(
            name="memory.search",
            description="Search persistent memories via BM25 FTS5.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "prefix": {"type": "boolean"},
                },
            },
            handler=_memory_search,
        ),
        ToolSpec(
            name="sop.list",
            description="List stored Standard Operating Procedures.",
            risk_tier="read",
            args_schema={"type": "object", "properties": {"status": {"type": "string"}}},
            handler=_sop_list,
        ),
        ToolSpec(
            name="sop.crud",
            description="Create, read, update, list, or delete versioned SOPs in SQLite.",
            risk_tier="analyze",
            args_schema={"type": "object", "required": ["action"], "properties": {"action": {"type": "string"}}},
            handler=_sop_crud,
        ),
        ToolSpec(
            name="ops.goal_crud",
            description="Create, list, or update goals in SQLite.",
            risk_tier="analyze",
            args_schema={"type": "object", "required": ["action"], "properties": {"action": {"type": "string"}}},
            handler=_ops_goal_crud,
        ),
        ToolSpec(
            name="ops.task_crud",
            description="Create, list, or update tasks and dependencies in SQLite.",
            risk_tier="analyze",
            args_schema={"type": "object", "required": ["action"], "properties": {"action": {"type": "string"}}},
            handler=_ops_task_crud,
        ),
        ToolSpec(
            name="schedule.crud",
            description="Create or list record-only schedule entries in SQLite.",
            risk_tier="analyze",
            args_schema={"type": "object", "required": ["action"], "properties": {"action": {"type": "string"}}},
            handler=_schedule_crud,
        ),
        ToolSpec(
            name="ops.digest",
            description="Compute an operational status digest across goals, tasks, approvals, and memory.",
            risk_tier="read",
            args_schema={"type": "object", "properties": {}},
            handler=_ops_digest,
        ),
    ]


__all__ = ["get_ops_tools"]
