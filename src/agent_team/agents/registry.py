"""Specialist agent registry and deterministic intent-based routing."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from agent_team.agents.specs import AGENT_ALLOWLISTS, AGENT_SPEC_BY_ID, AGENT_SPECS, AgentSpec
from agent_team.language import IntakeBrief


class AgentScore(BaseModel):
    """Ranked routing score explaining why an agent fits an intake request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str
    display_name: str
    score: float = Field(ge=0.0)
    matched_intents: list[str] = Field(default_factory=list)
    matched_keywords: list[str] = Field(default_factory=list)
    rationale: str


class AgentRegistry:
    """Provides lookup, allowlists, and deterministic routing across the 8 specialists."""

    def __init__(self, specs: tuple[AgentSpec, ...] = AGENT_SPECS) -> None:
        self._specs = list(specs)
        self._by_id = {s.agent_id: s for s in specs}

    def list_agents(self) -> list[AgentSpec]:
        return list(self._specs)

    def get(self, agent_id: str) -> AgentSpec:
        spec = self._by_id.get(agent_id)
        if spec is None:
            raise KeyError(f"Unknown agent_id: {agent_id!r}")
        return spec

    def allowlists(self) -> dict[str, frozenset[str]]:
        return {s.agent_id: s.allowed_tools for s in self._specs}

    def route(self, intake: IntakeBrief) -> list[AgentScore]:
        """Rank specialist agents for a normalized intake request."""
        combined = f"{intake.normalized_text}\n{intake.original_text}".lower()
        scores: list[AgentScore] = []

        for spec in self._specs:
            intent_hits = [it for it in intake.detected_intents if it in spec.domains]
            kw_hits: list[str] = []
            for kw in spec.routing_keywords:
                if kw.isascii():
                    if re.search(rf"\b{re.escape(kw)}\b", combined):
                        kw_hits.append(kw)
                elif kw in combined:
                    kw_hits.append(kw)

            score = len(intent_hits) * 3.0 + len(kw_hits) * 1.25
            # Keep chief_of_staff as a modest fallback coordinator for general requests.
            if spec.agent_id == "chief_of_staff" and score == 0.0:
                score = 1.0
            if score > 0 or spec.agent_id == "qa_security_auditor":
                if spec.agent_id == "qa_security_auditor" and score == 0.0:
                    score = 0.25
                reasons = []
                if intent_hits:
                    reasons.append(f"intent match: {', '.join(intent_hits)}")
                if kw_hits:
                    reasons.append(f"keywords: {', '.join(kw_hits[:5])}")
                if not reasons:
                    reasons.append("default coordination / review role")
                scores.append(
                    AgentScore(
                        agent_id=spec.agent_id,
                        display_name=spec.display_name,
                        score=round(score, 2),
                        matched_intents=intent_hits,
                        matched_keywords=kw_hits[:8],
                        rationale="; ".join(reasons),
                    )
                )

        scores.sort(key=lambda s: (-s.score, s.agent_id))
        return scores


__all__ = ["AGENT_ALLOWLISTS", "AGENT_SPEC_BY_ID", "AgentRegistry", "AgentScore"]
