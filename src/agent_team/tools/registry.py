"""Least-privilege, approval-gated, audited tool registry."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent_team.config import AppConfig
from agent_team.db import Database
from agent_team.schemas import AutonomyMode, Citation, RiskTier, ToolExecutionRecord, ToolExecutionStatus
from agent_team.security.approvals import ApprovalError, ApprovalService
from agent_team.security.sandbox import PathSandbox, SandboxViolationError
from agent_team.security.secrets import SecretScanner

_MUTATING_TIERS: frozenset[str] = frozenset({"write_local", "exec_local", "external"})


class ToolError(Exception):
    """Base error for tool registration and execution failures."""


class ToolNotFoundError(ToolError):
    """Raised when an invoked tool name is not registered."""


class ToolAccessDeniedError(ToolError):
    """Raised when an agent lacks least-privilege permission for a tool."""


class ToolValidationError(ToolError):
    """Raised when tool arguments fail validation."""


class ToolResult(BaseModel):
    """Structured result emitted by every tool execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: str
    agent_id: str
    status: ToolExecutionStatus
    output: dict[str, Any] = Field(default_factory=dict)
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    error: str | None = None
    approval_id: str | None = None
    exit_code: int | None = None
    duration_ms: int = Field(default=0, ge=0)

    def to_execution_record(self, args_preview: dict[str, Any] | None = None) -> ToolExecutionRecord:
        summary = self.error or str(self.output.get("summary") or f"{self.tool_name}: {self.status}")
        valid_agent = self.agent_id if self.agent_id != "system" else None
        return ToolExecutionRecord(
            tool_name=self.tool_name,
            agent_id=valid_agent,  # type: ignore[arg-type]
            status=self.status,
            duration_ms=self.duration_ms,
            exit_code=self.exit_code,
            approval_id=self.approval_id,
            summary=summary[:300],
            args_preview=args_preview or {},
        )


@dataclass(slots=True)
class RunContext:
    """Shared runtime dependencies and policy for a tool invocation."""

    config: AppConfig
    db: Database
    sandbox: PathSandbox
    approvals: ApprovalService
    scanner: SecretScanner = field(default_factory=SecretScanner)
    autonomy: AutonomyMode = "standard"
    run_id: str | None = None
    step_id: str | None = None
    approval_id: str | None = None
    approved_tool_calls: set[str] = field(default_factory=set)


ToolHandler = Callable[[dict[str, Any], RunContext], ToolResult]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Immutable registration descriptor for a single executable tool."""

    name: str
    description: str
    risk_tier: RiskTier
    args_schema: dict[str, Any]
    handler: ToolHandler
    requires_approval_in_trusted: bool = False


def requires_approval(
    risk_tier: RiskTier,
    autonomy: AutonomyMode,
    *,
    force_in_trusted: bool = False,
) -> bool:
    """Return True if invoking a tool at ``risk_tier`` under ``autonomy`` requires approval."""
    if risk_tier not in _MUTATING_TIERS:
        return False
    if autonomy == "read-only":
        return True
    if autonomy == "standard":
        return True
    # trusted-workspace: auto-allow local workspace writes except forced/exec/external.
    if risk_tier == "write_local" and not force_in_trusted:
        return False
    return True


class ToolRegistry:
    """Central registry enforcing allowlists, sandboxing, approval gates, redaction, and audit."""

    def __init__(self, agent_allowlists: dict[str, frozenset[str]] | None = None) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._agent_allowlists: dict[str, frozenset[str]] = dict(agent_allowlists or {})

    def set_agent_allowlists(self, allowlists: dict[str, frozenset[str]]) -> None:
        self._agent_allowlists = dict(allowlists)

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        spec = self._tools.get(name)
        if spec is None:
            raise ToolNotFoundError(f"Tool {name!r} is not registered.")
        return spec

    def list_specs(self) -> list[ToolSpec]:
        return [self._tools[name] for name in sorted(self._tools)]

    def is_allowed(self, agent_id: str, tool_name: str) -> bool:
        if agent_id == "system":
            return True
        allowed = self._agent_allowlists.get(agent_id)
        if allowed is None:
            return False
        return tool_name in allowed

    def invoke(
        self,
        agent_id: str,
        tool_name: str,
        args: dict[str, Any] | None,
        run_ctx: RunContext,
    ) -> ToolResult:
        """Invoke a tool with full security policy enforcement and audit trail."""
        started = time.monotonic()
        safe_args_input = dict(args or {})
        spec = self._tools.get(tool_name)
        if spec is None:
            raise ToolNotFoundError(f"Tool {tool_name!r} is not registered.")

        if not self.is_allowed(agent_id, tool_name):
            run_ctx.db.append_audit(
                agent_id,
                "tool.access_denied",
                tool_name,
                {"reason": "least_privilege_allowlist"},
                run_id=run_ctx.run_id,
            )
            return ToolResult(
                tool_name=tool_name,
                agent_id=agent_id,
                status="denied",
                error=f"Agent '{agent_id}' is not permitted to invoke '{tool_name}'.",
                duration_ms=max(0, int((time.monotonic() - started) * 1000)),
            )

        safe_preview, _ = run_ctx.scanner.redact_obj(safe_args_input)
        preview_dict = safe_preview if isinstance(safe_preview, dict) else {"value": safe_preview}

        # Fail closed on protected or out-of-sandbox write paths before queuing approvals.
        if spec.risk_tier == "write_local":
            raw_path = safe_args_input.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                try:
                    run_ctx.sandbox.resolve(raw_path.strip(), write=True)
                except SandboxViolationError as exc:
                    run_ctx.db.append_audit(
                        agent_id,
                        "tool.sandbox_blocked",
                        tool_name,
                        {"reason_code": exc.reason_code, "path": raw_path[:120]},
                        run_id=run_ctx.run_id,
                    )
                    return ToolResult(
                        tool_name=tool_name,
                        agent_id=agent_id,
                        status="denied",
                        error=str(exc),
                        duration_ms=max(0, int((time.monotonic() - started) * 1000)),
                    )

        # Check approval gate.
        need_gate = requires_approval(
            spec.risk_tier,
            run_ctx.autonomy,
            force_in_trusted=spec.requires_approval_in_trusted,
        )
        used_approval_id: str | None = None
        if need_gate:
            if run_ctx.approval_id:
                try:
                    ok = run_ctx.approvals.verify_payload(
                        run_ctx.approval_id, safe_args_input, require_approved=True
                    )
                except ApprovalError as exc:
                    return ToolResult(
                        tool_name=tool_name,
                        agent_id=agent_id,
                        status="denied",
                        error=f"Approval verification failed: {exc}",
                        approval_id=run_ctx.approval_id,
                        duration_ms=max(0, int((time.monotonic() - started) * 1000)),
                    )
                if not ok:
                    run_ctx.db.append_audit(
                        agent_id,
                        "tool.approval_mismatch",
                        tool_name,
                        {"approval_id": run_ctx.approval_id},
                        run_id=run_ctx.run_id,
                    )
                    return ToolResult(
                        tool_name=tool_name,
                        agent_id=agent_id,
                        status="denied",
                        error=(
                            f"Approval '{run_ctx.approval_id}' is missing approval, expired, "
                            "denied, or does not match exact arguments."
                        ),
                        approval_id=run_ctx.approval_id,
                        duration_ms=max(0, int((time.monotonic() - started) * 1000)),
                    )
                used_approval_id = run_ctx.approval_id
            else:
                reason = (
                    f"Tool '{tool_name}' ({spec.risk_tier}) requires approval under "
                    f"'{run_ctx.autonomy}' autonomy policy."
                )
                rec = run_ctx.approvals.request(
                    run_id=run_ctx.run_id,
                    step_id=run_ctx.step_id,
                    agent_id=agent_id,
                    tool_name=tool_name,
                    risk_tier=spec.risk_tier,
                    args_preview=preview_dict,
                    reason=reason,
                    args=safe_args_input,
                )
                return ToolResult(
                    tool_name=tool_name,
                    agent_id=agent_id,
                    status="awaiting_approval",
                    output={"summary": reason, "approval_id": rec.approval_id},
                    approval_id=rec.approval_id,
                    limitations=[
                        f"Awaiting human approval ({rec.approval_id}) before executing {tool_name}."
                    ],
                    duration_ms=max(0, int((time.monotonic() - started) * 1000)),
                )

        # Execute tool handler with strict error containment.
        try:
            raw_result = spec.handler(safe_args_input, run_ctx)
        except SandboxViolationError as exc:
            raw_result = ToolResult(
                tool_name=tool_name,
                agent_id=agent_id,
                status="denied",
                error=f"Sandbox violation ({exc.reason_code}): {exc}",
            )
        except ToolValidationError as exc:
            raw_result = ToolResult(
                tool_name=tool_name,
                agent_id=agent_id,
                status="error",
                error=str(exc),
            )
        except Exception as exc:  # noqa: BLE001
            redacted_err, _ = run_ctx.scanner.redact(f"{type(exc).__name__}: {exc}")
            raw_result = ToolResult(
                tool_name=tool_name,
                agent_id=agent_id,
                status="error",
                error=redacted_err,
            )

        if used_approval_id and raw_result.status in {"ok", "error", "timeout"}:
            try:
                run_ctx.approvals.mark_executed(used_approval_id, actor=agent_id)
            except ApprovalError:
                pass

        redacted_output, _ = run_ctx.scanner.redact_obj(raw_result.output)
        safe_out = redacted_output if isinstance(redacted_output, dict) else {"value": redacted_output}
        safe_err = run_ctx.scanner.redact(raw_result.error)[0] if raw_result.error else None
        elapsed_ms = max(0, int((time.monotonic() - started) * 1000))

        final_result = ToolResult(
            tool_name=tool_name,
            agent_id=agent_id,
            status=raw_result.status,
            output=safe_out,
            citations=raw_result.citations,
            limitations=raw_result.limitations,
            error=safe_err,
            approval_id=used_approval_id or raw_result.approval_id,
            exit_code=raw_result.exit_code,
            duration_ms=elapsed_ms,
        )
        run_ctx.db.append_audit(
            agent_id,
            f"tool.{final_result.status}",
            tool_name,
            {
                "risk_tier": spec.risk_tier,
                "args_preview": preview_dict,
                "approval_id": final_result.approval_id,
                "exit_code": final_result.exit_code,
                "duration_ms": final_result.duration_ms,
            },
            run_id=run_ctx.run_id,
        )
        return final_result


__all__ = [
    "RunContext",
    "ToolAccessDeniedError",
    "ToolError",
    "ToolHandler",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "ToolValidationError",
    "requires_approval",
]
