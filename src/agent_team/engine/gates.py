"""Independent QA Gate evaluator driving goal-mode loops and final verdicts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from agent_team.agents.playbooks import StepOutput
from agent_team.language import IntakeBrief
from agent_team.schemas import GateVerdictValue
from agent_team.tools.registry import RunContext, ToolRegistry


class GateVerdict(BaseModel):
    """Structured PASS/WARN/FAIL verdict returned by the independent QA gate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    verdict: GateVerdictValue
    score: float = Field(ge=1.0, le=5.0)
    dimensions: dict[str, int] = Field(default_factory=dict)
    findings: list[str] = Field(default_factory=list)
    remediation_hints: list[str] = Field(default_factory=list)


class GateEvaluator:
    """Runs independent QA rubric, English compliance, secret, injection, and citation checks."""

    def evaluate(
        self,
        step_outputs: list[StepOutput],
        intake: IntakeBrief,
        tool_registry: ToolRegistry,
        run_ctx: RunContext,
    ) -> GateVerdict:
        combined_text = "\n\n".join(out.markdown for out in step_outputs if out.markdown).strip()
        if not combined_text:
            return GateVerdict(
                verdict="FAIL",
                score=1.0,
                dimensions={"completeness": 1, "citations": 1, "safety": 5, "english_only": 5, "schema": 1},
                findings=["No deliverable text was produced."],
                remediation_hints=["Execute at least one specialist task producing grounded output."],
            )

        citations = [c.model_dump() for out in step_outputs for c in out.citations]
        rubric_res = tool_registry.invoke(
            "qa_security_auditor",
            "qa.rubric_score",
            {"text": combined_text, "citations": citations},
            run_ctx,
        )
        out_data = rubric_res.output
        verdict: GateVerdictValue = out_data.get("verdict", "WARN")  # type: ignore[assignment]
        score = float(out_data.get("score") or 3.0)
        dims = {str(k): int(v) for k, v in (out_data.get("dimensions") or {}).items()}
        findings = [str(f) for f in (out_data.get("findings") or [])]

        hints: list[str] = []
        if dims.get("english_only", 5) < 5:
            hints.append("Remove or quote any non-English Devanagari characters in assistant prose.")
        if dims.get("safety", 5) < 5:
            hints.append("Redact detected secrets and review potential prompt-injection strings.")
        if dims.get("citations", 5) < 4:
            hints.append("Verify cited workspace paths and line ranges exist inside the sandbox.")
        if dims.get("completeness", 5) < 3:
            hints.append("Expand deliverable with grounded tool findings and concrete next actions.")

        # Also inspect original intake for injection warnings without failing clean user prompts unnecessarily.
        inj_res = tool_registry.invoke(
            "qa_security_auditor",
            "qa.scan_injection",
            {"text": intake.original_text},
            run_ctx,
        )
        if not inj_res.output.get("clean", True):
            findings.append("Original request contained prompt-injection pattern(s); strict policy enforced.")
            if verdict == "PASS":
                verdict = "WARN"

        return GateVerdict(
            verdict=verdict,
            score=max(1.0, min(5.0, score)),
            dimensions=dims,
            findings=findings,
            remediation_hints=hints,
        )


__all__ = ["GateEvaluator", "GateVerdict"]
