"""FastAPI application factory with REST API, SSE streaming, security headers, and SPA mount."""

from __future__ import annotations

import asyncio
import hmac
import json
import sqlite3
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError, field_validator

from agent_team.config import AppConfig
from agent_team.engine.runner import Runner
from agent_team.language import normalize_intake
from agent_team.providers.base import ProviderError
from agent_team.schemas import AutonomyMode, MissionMode
from agent_team.security.approvals import ApprovalError, ApprovalNotFoundError

_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)


def _require_non_blank(val: str, field_name: str) -> str:
    if not str(val).strip():
        raise ValueError(f"{field_name} must not be blank.")
    return val


def _require_iso_timestamp(val: str) -> str:
    raw = str(val).strip()
    if not raw:
        raise ValueError("due_at must not be blank.")
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp: {val!r}.") from exc
    return raw


class MissionCreateRequest(BaseModel):
    input: str = Field(min_length=1)
    mode: MissionMode = "team"
    engine: str | None = None
    provider: str | None = None
    strict_provider: bool | None = None
    autonomy: AutonomyMode | None = None
    max_cycles: int = Field(default=3, ge=1, le=10)
    budgets: dict[str, Any] = Field(default_factory=dict)

    @field_validator("input")
    @classmethod
    def _val_input(cls, v: str) -> str:
        return _require_non_blank(v, "input")


class RouteRequest(BaseModel):
    input: str = Field(min_length=1)

    @field_validator("input")
    @classmethod
    def _val_input(cls, v: str) -> str:
        return _require_non_blank(v, "input")


class ApprovalDecisionRequest(BaseModel):
    decision: str
    reason: str = ""
    note: str = ""


class MemoryWriteRequest(BaseModel):
    title: str = Field(min_length=1)
    content: str
    tags: list[str] = Field(default_factory=list)
    source: str = "user"

    @field_validator("title")
    @classmethod
    def _val_title(cls, v: str) -> str:
        return _require_non_blank(v, "title")


class SOPWriteRequest(BaseModel):
    title: str = Field(min_length=1)
    content: str
    tags: list[str] = Field(default_factory=list)
    status: str = "active"

    @field_validator("title")
    @classmethod
    def _val_title(cls, v: str) -> str:
        return _require_non_blank(v, "title")


class GoalCreateRequest(BaseModel):
    title: str = Field(min_length=1)
    description: str = ""
    priority: int = Field(default=3, ge=1, le=5)
    target_date: str | None = None

    @field_validator("title")
    @classmethod
    def _val_title(cls, v: str) -> str:
        return _require_non_blank(v, "title")


class TaskCreateRequest(BaseModel):
    title: str = Field(min_length=1)
    goal_id: str | None = None
    mission_id: str | None = None
    agent_id: str | None = None
    description: str = ""
    priority: int = Field(default=3, ge=1, le=5)
    depends_on: list[str] = Field(default_factory=list)

    @field_validator("title")
    @classmethod
    def _val_title(cls, v: str) -> str:
        return _require_non_blank(v, "title")


class TaskPatchRequest(BaseModel):
    status: str


class ScheduleCreateRequest(BaseModel):
    title: str = Field(min_length=1)
    due_at: str = Field(min_length=1)
    description: str = ""
    recurrence: str | None = None

    @field_validator("title")
    @classmethod
    def _val_title(cls, v: str) -> str:
        return _require_non_blank(v, "title")

    @field_validator("due_at")
    @classmethod
    def _val_due_at(cls, v: str) -> str:
        return _require_iso_timestamp(v)


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Create a FastAPI app wired to ``Runner`` and serving the zero-build Web Command Center."""
    cfg = config or AppConfig.from_env()
    runner = Runner(cfg)
    repo_root = Path(__file__).resolve().parents[3]
    web_dir = repo_root / "web"

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        description="Local-first multi-agent orchestration API with honest execution envelopes.",
    )
    app.state.runner = runner
    app.state.config = cfg

    @app.middleware("http")
    async def security_middleware(request: Request, call_next: Any) -> Any:
        # Reject cross-origin mutating browser calls.
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin:
                origin_host = (urlsplit(origin).netloc or "").lower()
                req_host = (request.headers.get("host") or "").lower()
                if origin_host and req_host and origin_host != req_host:
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Cross-origin mutating request rejected."},
                    )
        # Optional bearer token protection for /api/v1/* (excluding health check).
        api_token = cfg.get_api_token()
        path = request.url.path
        if api_token and path.startswith("/api/v1/") and path != "/api/v1/health":
            auth = request.headers.get("authorization") or ""
            expected = f"Bearer {api_token}"
            if not hmac.compare_digest(auth, expected):
                return JSONResponse(status_code=401, content={"detail": "Unauthorized."})

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if "text/html" in (response.headers.get("content-type") or ""):
            response.headers["Content-Security-Policy"] = _CSP
        return response

    def get_runner() -> Runner:
        return runner

    @app.get("/api/v1/health")
    def health(r: Runner = Depends(get_runner)) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.1.0",
            "app_name": cfg.app_name,
            "engine_default": cfg.default_engine,
            "db_ok": r.db.ping(),
        }

    @app.get("/api/v1/agents")
    def list_agents(r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [a.model_dump(mode="json") for a in r.agents.list_agents()]

    @app.get("/api/v1/agents/{agent_id}")
    def get_agent(agent_id: str, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        try:
            return r.agents.get(agent_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/agents/route")
    def route_agents(body: RouteRequest, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        intake = normalize_intake(body.input)
        scores = r.agents.route(intake)
        return {
            "intake": intake.model_dump(mode="json"),
            "scores": [s.model_dump(mode="json") for s in scores],
            "envelope": {
                "execution_engine": "local-deterministic",
                "provider": "none",
                "model": "deterministic-v1",
                "is_simulated": False,
                "fallback_used": False,
                "fallback_reason": None,
                "input_language": intake.input_language,
                "output_language": "en",
                "translation_mode": intake.translation_mode,
                "tool_executions": [],
                "citations": [],
                "limitations": list(intake.notes),
            },
        }

    @app.post("/api/v1/missions")
    def create_mission(body: MissionCreateRequest, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        try:
            max_steps = 20 if "max_steps" not in body.budgets else int(body.budgets["max_steps"])
            max_tokens = 50_000 if "max_tokens" not in body.budgets else int(body.budgets["max_tokens"])
            max_tool_calls = 50 if "max_tool_calls" not in body.budgets else int(body.budgets["max_tool_calls"])
            max_seconds = 120.0 if "max_seconds" not in body.budgets else float(body.budgets["max_seconds"])
            run = r.start_mission(
                body.input,
                mode=body.mode,
                engine=body.engine,
                provider=body.provider,
                strict_provider=body.strict_provider,
                autonomy=body.autonomy,
                max_cycles=body.max_cycles,
                max_steps=max_steps,
                max_tokens=max_tokens,
                max_tool_calls=max_tool_calls,
                max_seconds=max_seconds,
            )
        except ProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        payload = run.model_dump(mode="json")
        steps = r.db.list_steps(run.run_id)
        payload["steps"] = [s.model_dump(mode="json") for s in steps]
        payload["artifacts"] = [a.model_dump(mode="json") for a in r.db.list_artifacts(run_id=run.run_id)]
        payload["tool_executions"] = [t for s in steps for t in s.tool_executions]
        payload["citations"] = [c for s in steps for c in s.citations]
        for ev in r.events.replay(run.run_id):
            if ev.event_type == "plan.created":
                payload["plan"] = ev.payload
                for pk in ("questions", "assumptions", "dag", "critical_path", "expected_approvals", "recommended_agents"):
                    if pk in ev.payload:
                        payload[pk] = ev.payload[pk]
                break
        return payload

    @app.get("/api/v1/missions")
    def list_missions(r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [m.model_dump(mode="json") for m in r.db.list_missions()]

    @app.get("/api/v1/missions/{mission_id}")
    def get_mission(mission_id: str, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        m = r.db.get_mission(mission_id)
        if m is None:
            raise HTTPException(status_code=404, detail="Mission not found.")
        return m.model_dump(mode="json")

    @app.get("/api/v1/runs")
    def list_runs(status: str | None = None, r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [x.model_dump(mode="json") for x in r.db.list_runs(status=status)]

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        rec = r.db.get_run(run_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        data = rec.model_dump(mode="json")
        steps = r.db.list_steps(run_id)
        data["steps"] = [s.model_dump(mode="json") for s in steps]
        data["artifacts"] = [a.model_dump(mode="json") for a in r.db.list_artifacts(run_id=run_id)]
        data["messages"] = [m.model_dump(mode="json") for m in r.db.list_messages(run_id=run_id)]
        data["tool_executions"] = [t for s in steps for t in s.tool_executions]
        data["citations"] = [c for s in steps for c in s.citations]
        for ev in r.events.replay(run_id):
            if ev.event_type == "plan.created":
                data["plan"] = ev.payload
                for pk in ("questions", "assumptions", "dag", "critical_path", "expected_approvals", "recommended_agents"):
                    if pk in ev.payload:
                        data[pk] = ev.payload[pk]
                break
        return data

    @app.post("/api/v1/runs/{run_id}/cancel")
    def cancel_run(run_id: str, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        try:
            return r.cancel_run(run_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/runs/{run_id}/resume")
    def resume_run(run_id: str, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        try:
            return r.resume_run(run_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/runs/{run_id}/retry")
    def retry_run(run_id: str, from_task_id: str | None = None, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        try:
            return r.retry_run(run_id, from_task_id=from_task_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/runs/{run_id}/events")
    async def stream_run_events(
        run_id: str,
        request: Request,
        after_seq: int = Query(default=0, ge=0),
        r: Runner = Depends(get_runner),
    ) -> StreamingResponse:
        if r.db.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        last_header = request.headers.get("last-event-id")
        start_seq = after_seq
        if last_header and last_header.isdigit():
            start_seq = max(start_seq, int(last_header))

        async def gen() -> AsyncIterator[str]:
            events = r.events.replay(run_id, after_seq=start_seq)
            for ev in events:
                payload = json.dumps(ev.model_dump(mode="json"))
                yield f"id: {ev.seq}\nevent: {ev.event_type}\ndata: {payload}\n\n"
                await asyncio.sleep(0)

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/api/v1/approvals")
    def list_approvals(status: str | None = None, r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [a.model_dump(mode="json") for a in r.approvals.list_all(status=status)]

    @app.post("/api/v1/approvals/{approval_id}/decide")
    def decide_approval(
        approval_id: str,
        body: ApprovalDecisionRequest,
        r: Runner = Depends(get_runner),
    ) -> dict[str, Any]:
        try:
            note = body.note or body.reason
            return r.approvals.decide(approval_id, body.decision, note=note).model_dump(mode="json")
        except ApprovalNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ApprovalError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/v1/artifacts")
    def list_artifacts(run_id: str | None = None, r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [a.model_dump(mode="json") for a in r.db.list_artifacts(run_id=run_id)]

    @app.get("/api/v1/artifacts/{artifact_id}")
    def get_artifact(artifact_id: str, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        art = r.db.get_artifact(artifact_id)
        if art is None:
            raise HTTPException(status_code=404, detail="Artifact not found.")
        return art.model_dump(mode="json")

    @app.get("/api/v1/artifacts/{artifact_id}/download")
    def download_artifact(artifact_id: str, r: Runner = Depends(get_runner)) -> PlainTextResponse:
        art = r.db.get_artifact(artifact_id)
        if art is None:
            raise HTTPException(status_code=404, detail="Artifact not found.")
        safe_name = art.name.replace('"', "").replace("/", "_").replace("\\", "_")
        return PlainTextResponse(
            content=art.content,
            media_type=art.mime_type or "text/plain",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
        )

    @app.get("/api/v1/memory")
    def list_memory(r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [m.model_dump(mode="json") for m in r.db.list_memories()]

    @app.get("/api/v1/memory/search")
    def search_memory(q: str = Query(min_length=1), r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [h.model_dump(mode="json") for h in r.db.search_memories(q)]

    @app.post("/api/v1/memory")
    def create_memory(body: MemoryWriteRequest, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        rec = r.db.create_memory(body.title, body.content, tags=body.tags, source=body.source)
        r.db.append_audit("api", "memory.created", rec.memory_id, {"title": rec.title})
        return rec.model_dump(mode="json")

    @app.get("/api/v1/memory/{memory_id}")
    def get_memory(memory_id: str, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        rec = r.db.get_memory(memory_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Memory not found.")
        return rec.model_dump(mode="json")

    @app.put("/api/v1/memory/{memory_id}")
    def update_memory(memory_id: str, body: MemoryWriteRequest, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        rec = r.db.update_memory(memory_id, title=body.title, content=body.content, tags=body.tags)
        if rec is None:
            raise HTTPException(status_code=404, detail="Memory not found.")
        r.db.append_audit("api", "memory.updated", rec.memory_id, {"title": rec.title})
        return rec.model_dump(mode="json")

    @app.delete("/api/v1/memory/{memory_id}")
    def delete_memory(memory_id: str, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        deleted = r.db.delete_memory(memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found.")
        r.db.append_audit("api", "memory.deleted", memory_id, {"deleted": deleted})
        return {"deleted": deleted}

    @app.get("/api/v1/sops")
    def list_sops(r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [s.model_dump(mode="json") for s in r.db.list_sops()]

    @app.post("/api/v1/sops")
    def create_sop(body: SOPWriteRequest, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        rec = r.db.create_sop(body.title, body.content, tags=body.tags)
        r.db.append_audit("api", "sop.created", rec.sop_id, {"title": rec.title})
        return rec.model_dump(mode="json")

    @app.get("/api/v1/sops/{sop_id}")
    def get_sop(sop_id: str, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        rec = r.db.get_sop(sop_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="SOP not found.")
        return rec.model_dump(mode="json")

    @app.put("/api/v1/sops/{sop_id}")
    def update_sop(sop_id: str, body: SOPWriteRequest, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        rec = r.db.update_sop(sop_id, title=body.title, content=body.content, tags=body.tags, status=body.status)
        if rec is None:
            raise HTTPException(status_code=404, detail="SOP not found.")
        r.db.append_audit("api", "sop.updated", rec.sop_id, {"version": rec.version})
        return rec.model_dump(mode="json")

    @app.delete("/api/v1/sops/{sop_id}")
    def delete_sop(sop_id: str, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        deleted = r.db.delete_sop(sop_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="SOP not found.")
        r.db.append_audit("api", "sop.deleted", sop_id, {"deleted": deleted})
        return {"deleted": deleted}

    @app.get("/api/v1/goals")
    def list_goals(r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [g.model_dump(mode="json") for g in r.db.list_goals()]

    @app.post("/api/v1/goals")
    def create_goal(body: GoalCreateRequest, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        rec = r.db.create_goal(
            body.title, description=body.description, priority=body.priority, target_date=body.target_date
        )
        r.db.append_audit("api", "goal.created", rec.goal_id, {"title": rec.title})
        return rec.model_dump(mode="json")

    @app.get("/api/v1/tasks")
    def list_tasks(
        mission_id: str | None = None,
        goal_id: str | None = None,
        r: Runner = Depends(get_runner),
    ) -> list[dict[str, Any]]:
        return [t.model_dump(mode="json") for t in r.db.list_tasks(mission_id=mission_id, goal_id=goal_id)]

    @app.post("/api/v1/tasks")
    def create_task(body: TaskCreateRequest, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        try:
            rec = r.db.create_task(
                body.title,
                goal_id=body.goal_id,
                mission_id=body.mission_id,
                agent_id=body.agent_id,
                description=body.description,
                priority=body.priority,
                depends_on=body.depends_on,
            )
        except (ValidationError, sqlite3.IntegrityError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        r.db.append_audit("api", "task.created", rec.task_id, {"title": rec.title})
        return rec.model_dump(mode="json")

    @app.patch("/api/v1/tasks/{task_id}")
    def patch_task(task_id: str, body: TaskPatchRequest, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        norm_status = "completed" if body.status.strip().lower() == "done" else body.status.strip().lower()
        if norm_status not in {"pending", "ready", "running", "awaiting_approval", "completed", "failed", "blocked", "canceled"}:
            raise HTTPException(status_code=422, detail=f"Invalid task status: {body.status!r}.")
        try:
            rec = r.db.update_task_status(task_id, norm_status)
        except (ValidationError, sqlite3.IntegrityError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if rec is None:
            raise HTTPException(status_code=404, detail="Task not found.")
        r.db.append_audit("api", "task.updated", rec.task_id, {"status": rec.status})
        return rec.model_dump(mode="json")

    @app.get("/api/v1/schedules")
    def list_schedules(r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [s.model_dump(mode="json") for s in r.db.list_schedules()]

    @app.post("/api/v1/schedules")
    def create_schedule(body: ScheduleCreateRequest, r: Runner = Depends(get_runner)) -> dict[str, Any]:
        rec = r.db.create_schedule(
            body.title, body.due_at, description=body.description, recurrence=body.recurrence
        )
        r.db.append_audit("api", "schedule.created", rec.schedule_id, {"title": rec.title})
        return rec.model_dump(mode="json")

    @app.get("/api/v1/audit")
    def list_audit(limit: int = Query(default=100, ge=1, le=500), r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return [a.model_dump(mode="json") for a in r.db.list_audit_logs(limit=limit)]

    @app.get("/api/v1/audit/verify")
    def verify_audit(r: Runner = Depends(get_runner)) -> dict[str, Any]:
        return r.db.verify_audit_chain().model_dump(mode="json")

    @app.get("/api/v1/settings")
    def get_settings() -> dict[str, Any]:
        return cfg.to_public_dict()

    @app.get("/api/v1/providers")
    def get_providers(r: Runner = Depends(get_runner)) -> list[dict[str, Any]]:
        return r.providers.list_status()

    # Static SPA files (strictly resolved within web_dir).
    @app.get("/")
    def spa_index() -> FileResponse:
        index_path = web_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Web dashboard not built.")
        return FileResponse(index_path)

    @app.get("/{asset_path:path}")
    def spa_asset(asset_path: str) -> FileResponse:
        if asset_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        raw = asset_path.replace("\\", "/")
        if ".." in raw.split("/") or "\x00" in raw or "%2e" in raw.lower():
            raise HTTPException(status_code=403, detail="Forbidden path.")
        web_root = web_dir.resolve(strict=False)
        candidate = (web_root / raw).resolve(strict=False)
        if not candidate.is_relative_to(web_root):
            raise HTTPException(status_code=403, detail="Forbidden path.")
        if candidate.is_file():
            return FileResponse(candidate)
        if raw.startswith("views/") or candidate.suffix.lower() in {
            ".js", ".mjs", ".css", ".png", ".jpg", ".jpeg", ".svg", ".ico", ".json", ".map", ".woff2"
        }:
            raise HTTPException(status_code=404, detail="Static asset not found.")
        index_path = web_root / "index.html"
        if index_path.is_file():
            return FileResponse(index_path)
        raise HTTPException(status_code=404, detail="Not found.")

    return app


__all__ = ["create_app"]
