"""Chief-of-Staff planner producing /grill-me questions or topological MissionDAGs."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from agent_team.agents.registry import AgentRegistry
from agent_team.engine.dag import MissionDAG, TaskNode, compute_critical_path
from agent_team.language import IntakeBrief
from agent_team.schemas import MissionMode


class GrillQuestion(BaseModel):
    """Prioritized English clarifying question with a recommended default."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    priority: int = Field(ge=1, le=5)
    question: str
    recommended_default: str
    options: list[str] = Field(default_factory=list)


class PlanResult(BaseModel):
    """Planner output supporting grill, plan, team, and goal modes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: MissionMode
    summary: str
    questions: list[GrillQuestion] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    dag: MissionDAG | None = None
    critical_path: list[str] = Field(default_factory=list)
    expected_approvals: list[str] = Field(default_factory=list)
    recommended_agents: list[str] = Field(default_factory=list)


class Planner:
    """Builds clarifying interviews or topological multi-agent DAG plans."""

    def __init__(self, agent_registry: AgentRegistry | None = None) -> None:
        self._agents = agent_registry or AgentRegistry()

    def build(
        self,
        intake: IntakeBrief,
        mode: MissionMode,
        *,
        workspace_summary: str | None = None,
    ) -> PlanResult:
        scores = self._agents.route(intake)
        topic = (intake.normalized_text or intake.original_text).strip()[:160] or "General request"

        selected_specialists: list[str] = []
        for s in scores:
            if s.agent_id in {"chief_of_staff", "qa_security_auditor"}:
                continue
            if s.score > 0 and len(selected_specialists) < 3:
                selected_specialists.append(s.agent_id)
        if not selected_specialists:
            selected_specialists = ["deep_researcher", "solutions_architect"]

        if mode == "grill":
            questions = [
                GrillQuestion(
                    id="q_outcome",
                    priority=1,
                    question=f"What concrete deliverable defines success for '{topic[:80]}'?",
                    recommended_default="A verified local report/code artifact in English with clear next actions.",
                    options=[
                        "Working code + automated tests",
                        "Research brief with citations",
                        "PRD / ADR / Email draft",
                        "Data profile + SVG chart",
                    ],
                ),
                GrillQuestion(
                    id="q_autonomy",
                    priority=1,
                    question="Which autonomy level should apply when agents need to edit files or run tests?",
                    recommended_default="Standard (approval gate before writes, execution, or external actions).",
                    options=["read-only", "standard", "trusted-workspace"],
                ),
                GrillQuestion(
                    id="q_provider",
                    priority=2,
                    question="Should this run use the local deterministic engine or a configured live LLM provider?",
                    recommended_default="Auto (uses configured env-var LLM if present; otherwise honest local-deterministic mode).",
                    options=["auto", "local-deterministic", "gemini", "openai", "anthropic", "openai-compatible"],
                ),
                GrillQuestion(
                    id="q_constraints",
                    priority=3,
                    question="Are there specific target files, deadlines, or tone constraints to respect?",
                    recommended_default="Workspace-scoped only, concise executive English tone, no external side effects.",
                    options=["Executive concise tone", "Deep technical tone", "Specific workspace directory"],
                ),
            ]
            assumptions = [
                "All responses and deliverables remain strictly in English even when input uses Hindi/Hinglish.",
                "No workspace files are mutated during grill mode.",
            ]
            if workspace_summary:
                assumptions.append(f"Workspace context noted: {workspace_summary}")
            return PlanResult(
                mode="grill",
                summary=f"Prepared {len(questions)} prioritized clarifying questions for '{topic[:80]}'.",
                questions=questions,
                assumptions=assumptions,
                recommended_agents=["chief_of_staff", *selected_specialists, "qa_security_auditor"],
            )

        nodes: list[TaskNode] = [
            TaskNode(
                task_id="t1_intake",
                title="Intake & Scope Summary",
                description=f"Normalize request and review operational context for: {topic}",
                agent_id="chief_of_staff",
                depends_on=(),
                risk_tier="read",
                expected_tools=("ops.digest", "fs.list"),
                estimated_cost=1,
            )
        ]

        specialist_ids: list[str] = []
        for idx, agent_id in enumerate(selected_specialists, start=2):
            spec = self._agents.get(agent_id)
            tid = f"t{idx}_{agent_id}"
            specialist_ids.append(tid)
            nodes.append(
                TaskNode(
                    task_id=tid,
                    title=f"{spec.role}",
                    description=f"Execute {spec.display_name} playbook for: {topic}",
                    agent_id=spec.agent_id,
                    depends_on=("t1_intake",),
                    risk_tier=spec.risk_ceiling,
                    expected_tools=tuple(sorted(spec.allowed_tools)[:4]),
                    estimated_cost=2,
                )
            )

        qa_id = f"t{len(nodes) + 1}_qa_gate"
        nodes.append(
            TaskNode(
                task_id=qa_id,
                title="Independent QA & Security Gate",
                description="Score outputs against 1-5 rubric, check English-only compliance, scan secrets/injections.",
                agent_id="qa_security_auditor",
                depends_on=tuple(specialist_ids),
                risk_tier="analyze",
                expected_tools=("qa.rubric_score", "qa.scan_secrets", "qa.scan_injection"),
                estimated_cost=1,
            )
        )

        dag = MissionDAG(nodes=tuple(nodes))
        critical_path = compute_critical_path(dag)
        expected_approvals = [
            f"{node.task_id} ({node.agent_id}: {node.risk_tier})"
            for node in nodes
            if node.risk_tier in {"write_local", "exec_local", "external"}
        ]
        assumptions = [
            "Read and analysis tools execute automatically inside the workspace sandbox.",
            "Any mutating write, test execution, or external call requires explicit human approval under standard autonomy.",
        ]
        if mode == "plan":
            assumptions.append("Blueprint preview only: zero files were mutated.")

        return PlanResult(
            mode=mode,
            summary=(
                f"Planned {len(nodes)}-node {mode} DAG across "
                f"{len(selected_specialists)} specialist(s) plus Chief of Staff and QA Gate."
            ),
            assumptions=assumptions,
            dag=dag,
            critical_path=critical_path,
            expected_approvals=expected_approvals,
            recommended_agents=["chief_of_staff", *selected_specialists, "qa_security_auditor"],
        )


__all__ = ["GrillQuestion", "PlanResult", "Planner"]
