"""Validated Pydantic v2 domain and execution-envelope schemas for Atlas Agent Team."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    model_validator,
)


def _require_exact_false(value: object) -> object:
    if value is not False:
        raise ValueError(
            "is_simulated must be strictly boolean False "
            "(True, ints 0/1, strings, and None are rejected)"
        )
    return value


StrictFalse = Annotated[Literal[False], BeforeValidator(_require_exact_false)]

ExecutionEngine = Literal["local-deterministic", "live-llm"]
ProviderName = Literal["none", "gemini", "openai", "anthropic", "openai-compatible"]
LanguageCode = Literal["en", "hi-deva", "hi-roman", "mixed"]
OutputLanguage = Literal["en"]
TranslationMode = Literal["none", "lexical-intent-extraction", "live-llm-idiomatic"]
MissionMode = Literal["grill", "plan", "team", "goal"]
AutonomyMode = Literal["read-only", "standard", "trusted-workspace"]
RiskTier = Literal["read", "analyze", "write_local", "exec_local", "external"]
AgentId = Literal[
    "chief_of_staff",
    "deep_researcher",
    "solutions_architect",
    "software_engineer",
    "data_engineer",
    "comms_writer",
    "ops_manager",
    "qa_security_auditor",
]
RunStatus = Literal[
    "queued",
    "running",
    "awaiting_approval",
    "paused",
    "completed",
    "failed",
    "cancelled",
    "budget_exceeded",
]
TaskStatus = Literal[
    "pending",
    "ready",
    "running",
    "awaiting_approval",
    "completed",
    "failed",
    "blocked",
    "skipped",
    "cancelled",
]
StepStatus = Literal[
    "queued",
    "running",
    "awaiting_approval",
    "completed",
    "failed",
    "skipped",
    "cancelled",
]
GoalStatus = Literal["active", "paused", "completed", "archived"]
ApprovalStatus = Literal["pending", "approved", "denied", "expired", "executed"]
ApprovalDecision = Literal["approve", "deny", "approved", "denied"]
SOPStatus = Literal["active", "draft", "archived"]
ScheduleStatus = Literal["scheduled", "completed", "cancelled"]
ArtifactKind = Literal[
    "markdown",
    "json",
    "svg",
    "diff",
    "text",
    "csv",
    "mermaid",
    "html_report",
]
MessageRole = Literal["user", "assistant", "agent", "system", "tool"]
MessageType = Literal[
    "request",
    "question",
    "plan",
    "handoff",
    "result",
    "review",
    "gate",
    "error",
    "status",
]
GateVerdictValue = Literal["PASS", "WARN", "FAIL"]
ToolExecutionStatus = Literal[
    "ok",
    "error",
    "denied",
    "awaiting_approval",
    "timeout",
    "skipped",
]
CitationSourceType = Literal[
    "workspace_file",
    "memory",
    "sop",
    "artifact",
    "tool_output",
    "database",
]
FindingSeverity = Literal["low", "medium", "high", "critical"]
SecretDetector = Literal["regex", "entropy", "key"]

_FROZEN_CONFIG = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=False)
_MUTABLE_CONFIG = ConfigDict(extra="forbid", validate_assignment=True, str_strip_whitespace=False)


class ToolExecutionRecord(BaseModel):
    """Immutable summary of a single tool invocation."""

    model_config = _FROZEN_CONFIG

    tool_name: str = Field(min_length=1)
    agent_id: AgentId | None = None
    status: ToolExecutionStatus
    duration_ms: int = Field(default=0, ge=0)
    exit_code: int | None = None
    approval_id: str | None = None
    summary: str = ""
    args_preview: dict[str, Any] = Field(default_factory=dict)
    timestamp: str | None = None


class Citation(BaseModel):
    """Immutable source citation pointing to a workspace file, record, or tool output."""

    model_config = _FROZEN_CONFIG

    source_type: CitationSourceType
    source: str = Field(min_length=1)
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    excerpt: str = ""
    sha256: str | None = None

    @model_validator(mode="after")
    def _validate_line_range(self) -> Citation:
        if (
            self.line_start is not None
            and self.line_end is not None
            and self.line_end < self.line_start
        ):
            raise ValueError("line_end must be greater than or equal to line_start.")
        return self


class ExecutionEnvelope(BaseModel):
    """Honesty metadata envelope attached to every assistant/run/step/artifact output."""

    model_config = _FROZEN_CONFIG

    execution_engine: ExecutionEngine
    provider: ProviderName
    model: str = Field(min_length=1)
    is_simulated: StrictFalse = False
    fallback_used: StrictBool = False
    fallback_reason: str | None = None
    input_language: LanguageCode = "en"
    output_language: OutputLanguage = "en"
    translation_mode: TranslationMode = "none"
    tool_executions: list[ToolExecutionRecord] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_engine_and_fallback(self) -> ExecutionEnvelope:
        if self.fallback_used and (self.fallback_reason is None or not self.fallback_reason.strip()):
            raise ValueError("fallback_reason must be non-blank when fallback_used is True.")
        if self.execution_engine == "local-deterministic" and self.provider != "none":
            raise ValueError("local-deterministic engine requires provider='none'.")
        if self.execution_engine == "live-llm" and self.provider == "none":
            raise ValueError("live-llm engine requires a non-'none' provider.")
        return self


class SecretFinding(BaseModel):
    """Location and metadata for a detected secret without storing raw secret content."""

    model_config = _FROZEN_CONFIG

    kind: str = Field(min_length=1)
    severity: FindingSeverity
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    length: int = Field(ge=0)
    line: int | None = Field(default=None, ge=1)
    detector: SecretDetector
    marker: str = Field(min_length=1)
    entropy: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _validate_span(self) -> SecretFinding:
        if self.end < self.start:
            raise ValueError("end must be greater than or equal to start.")
        if self.length != self.end - self.start:
            raise ValueError("length must equal end - start.")
        return self


class AuditRecord(BaseModel):
    """Immutable hash-chained audit log record."""

    model_config = _FROZEN_CONFIG

    seq: int = Field(ge=1)
    audit_id: str = Field(min_length=1)
    timestamp: str = Field(min_length=1)
    run_id: str | None = None
    actor: str = Field(min_length=1)
    action: str = Field(min_length=1)
    target: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str = Field(min_length=64, max_length=64)
    row_hash: str = Field(min_length=64, max_length=64)


class AuditVerifyResult(BaseModel):
    """Result of verifying the integrity of the hash-chained audit log."""

    model_config = _FROZEN_CONFIG

    ok: StrictBool
    checked_count: int = Field(ge=0)
    expected_head_seq: int = Field(ge=0)
    last_hash: str
    error_seq: int | None = None
    reason: str | None = None


class EventRecord(BaseModel):
    """Immutable persisted run event record for replay and SSE streaming."""

    model_config = _FROZEN_CONFIG

    seq: int = Field(ge=1)
    event_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    event_type: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(min_length=1)


class MemorySearchHit(BaseModel):
    """Immutable BM25-ranked memory search hit."""

    model_config = _FROZEN_CONFIG

    memory_id: str = Field(min_length=1)
    title: str
    content: str
    tags: list[str] = Field(default_factory=list)
    snippet: str = ""
    rank: float
    updated_at: str


class WorkspaceChunkHit(BaseModel):
    """Immutable BM25-ranked workspace document chunk hit."""

    model_config = _FROZEN_CONFIG

    doc_path: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    sha256: str = Field(min_length=1)
    content: str
    snippet: str = ""
    rank: float


class SettingMetaRecord(BaseModel):
    """Immutable non-secret setting metadata row."""

    model_config = _FROZEN_CONFIG

    key: str = Field(min_length=1)
    value: str
    updated_at: str = Field(min_length=1)


class SchemaMigrationRecord(BaseModel):
    """Immutable applied schema migration metadata row."""

    model_config = _FROZEN_CONFIG

    version: int = Field(ge=1)
    name: str = Field(min_length=1)
    applied_at: str = Field(min_length=1)
    checksum: str = Field(min_length=64, max_length=64)


class ApprovalRecord(BaseModel):
    """Validated approval queue entry governing gated tool execution."""

    model_config = _MUTABLE_CONFIG

    approval_id: str = Field(min_length=1)
    run_id: str | None = None
    step_id: str | None = None
    agent_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    risk_tier: RiskTier
    args_preview: dict[str, Any] = Field(default_factory=dict)
    args_sha256: str | None = None
    reason: str
    status: ApprovalStatus = "pending"
    decision_note: str = ""
    decided_by: str | None = None
    created_at: str = Field(min_length=1)
    decided_at: str | None = None
    expires_at: str | None = None


class ProjectRecord(BaseModel):
    """Validated project metadata record."""

    model_config = _MUTABLE_CONFIG

    project_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    workspace_path: str = Field(min_length=1)
    description: str = ""
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)


class GoalRecord(BaseModel):
    """Validated goal tracking record."""

    model_config = _MUTABLE_CONFIG

    goal_id: str = Field(min_length=1)
    project_id: str | None = None
    title: str = Field(min_length=1)
    description: str = ""
    status: GoalStatus = "active"
    priority: int = Field(default=3, ge=1, le=5)
    target_date: str | None = None
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)


class MissionRecord(BaseModel):
    """Validated mission intake record."""

    model_config = _MUTABLE_CONFIG

    mission_id: str = Field(min_length=1)
    project_id: str | None = None
    goal_id: str | None = None
    original_input: str
    normalized_input: str
    input_language: LanguageCode = "en"
    output_language: OutputLanguage = "en"
    mode: MissionMode
    autonomy: AutonomyMode = "standard"
    status: RunStatus = "queued"
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)


class TaskRecord(BaseModel):
    """Validated task or DAG node record."""

    model_config = _MUTABLE_CONFIG

    task_id: str = Field(min_length=1)
    mission_id: str | None = None
    goal_id: str | None = None
    agent_id: str | None = None
    title: str = Field(min_length=1)
    description: str = ""
    status: TaskStatus = "pending"
    priority: int = Field(default=3, ge=1, le=5)
    risk_tier: RiskTier = "analyze"
    depends_on: list[str] = Field(default_factory=list)
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)


class RunRecord(BaseModel):
    """Validated execution run record carrying honest envelope fields."""

    model_config = _MUTABLE_CONFIG

    run_id: str = Field(min_length=1)
    mission_id: str | None = None
    mode: MissionMode
    status: RunStatus = "queued"
    execution_engine: ExecutionEngine = "local-deterministic"
    provider: ProviderName = "none"
    model: str = "deterministic-v1"
    is_simulated: StrictFalse = False
    fallback_used: StrictBool = False
    fallback_reason: str | None = None
    input_language: LanguageCode = "en"
    output_language: OutputLanguage = "en"
    translation_mode: TranslationMode = "none"
    autonomy: AutonomyMode = "standard"
    current_cycle: int = Field(default=0, ge=0)
    max_cycles: int = Field(default=1, ge=1)
    summary: str = ""
    error: str | None = None
    budget: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    started_at: str | None = None
    finished_at: str | None = None
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)


class StepRecord(BaseModel):
    """Validated agent execution step record."""

    model_config = _MUTABLE_CONFIG

    step_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    task_id: str | None = None
    agent_id: str = Field(min_length=1)
    status: StepStatus = "queued"
    execution_engine: ExecutionEngine = "local-deterministic"
    provider: ProviderName = "none"
    model: str = "deterministic-v1"
    is_simulated: StrictFalse = False
    input_payload: dict[str, Any] = Field(default_factory=dict)
    output_payload: dict[str, Any] = Field(default_factory=dict)
    tool_executions: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    tokens_used: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    created_at: str = Field(min_length=1)


class MessageRecord(BaseModel):
    """Validated inter-agent or user/assistant message record."""

    model_config = _MUTABLE_CONFIG

    message_id: str = Field(min_length=1)
    run_id: str | None = None
    step_id: str | None = None
    role: MessageRole
    message_type: MessageType = "status"
    sender: str = Field(min_length=1)
    recipient: str | None = None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(min_length=1)


class ArtifactRecord(BaseModel):
    """Validated output artifact record."""

    model_config = _MUTABLE_CONFIG

    artifact_id: str = Field(min_length=1)
    run_id: str | None = None
    step_id: str | None = None
    agent_id: str | None = None
    name: str = Field(min_length=1)
    kind: ArtifactKind = "markdown"
    mime_type: str = "text/markdown"
    content: str
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=0)
    envelope: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(min_length=1)


class MemoryRecord(BaseModel):
    """Validated persistent memory entry."""

    model_config = _MUTABLE_CONFIG

    memory_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    content: str
    tags: list[str] = Field(default_factory=list)
    source: str = "user"
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)


class SOPRecord(BaseModel):
    """Validated versioned Standard Operating Procedure record."""

    model_config = _MUTABLE_CONFIG

    sop_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    content: str
    tags: list[str] = Field(default_factory=list)
    version: int = Field(default=1, ge=1)
    status: SOPStatus = "active"
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)


class ScheduleRecord(BaseModel):
    """Validated schedule record (strictly record-only; no fake OS push notifications)."""

    model_config = _MUTABLE_CONFIG

    schedule_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    due_at: str = Field(min_length=1)
    recurrence: str | None = None
    status: ScheduleStatus = "scheduled"
    delivery_mode: Literal["record-only"] = "record-only"
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)


__all__ = [
    "AgentId",
    "ApprovalDecision",
    "ApprovalRecord",
    "ApprovalStatus",
    "ArtifactKind",
    "ArtifactRecord",
    "AuditRecord",
    "AuditVerifyResult",
    "AutonomyMode",
    "Citation",
    "CitationSourceType",
    "EventRecord",
    "ExecutionEngine",
    "ExecutionEnvelope",
    "FindingSeverity",
    "GateVerdictValue",
    "GoalRecord",
    "GoalStatus",
    "LanguageCode",
    "MemoryRecord",
    "MemorySearchHit",
    "MessageRecord",
    "MessageRole",
    "MessageType",
    "MissionMode",
    "MissionRecord",
    "OutputLanguage",
    "ProjectRecord",
    "ProviderName",
    "RiskTier",
    "RunRecord",
    "RunStatus",
    "SOPRecord",
    "SOPStatus",
    "ScheduleRecord",
    "ScheduleStatus",
    "SchemaMigrationRecord",
    "SecretDetector",
    "SecretFinding",
    "SettingMetaRecord",
    "StepRecord",
    "StepStatus",
    "StrictFalse",
    "TaskRecord",
    "TaskStatus",
    "ToolExecutionRecord",
    "ToolExecutionStatus",
    "TranslationMode",
    "WorkspaceChunkHit",
]
