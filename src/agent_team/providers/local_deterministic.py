"""Honest local-deterministic provider requiring zero API keys."""

from __future__ import annotations

import time
from typing import Literal

from agent_team.language import enforce_english_output, normalize_intake
from agent_team.providers.base import ProviderHealth, ProviderRequest, ProviderResponse


class LocalDeterministicProvider:
    """Structured local engine that reports transparently without pretending to be an LLM."""

    name: Literal["none"] = "none"
    execution_engine: Literal["local-deterministic"] = "local-deterministic"
    default_model: str = "deterministic-v1"

    def is_configured(self) -> bool:
        return True

    def healthcheck(self) -> ProviderHealth:
        return ProviderHealth(
            provider="none",
            configured=True,
            ok=True,
            model=self.default_model,
            source="local",
            hint=None,
            detail="Local deterministic engine ready (no API key required).",
        )

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        started = time.monotonic()
        intake = normalize_intake(request.user_prompt)
        summary = (
            f"Processed deterministically in English for intent(s): "
            f"{', '.join(intake.detected_intents)}. "
            f"No live LLM call was made; configure GEMINI_API_KEY, OPENAI_API_KEY, "
            f"ANTHROPIC_API_KEY, or OPENAI_COMPAT_BASE_URL for generative reasoning."
        )
        cleaned, _check = enforce_english_output(
            request.metadata.get("deterministic_output") or summary,
            fallback_summary=summary,
        )
        elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
        return ProviderResponse(
            execution_engine="local-deterministic",
            provider="none",
            model=self.default_model,
            text=cleaned,
            parsed_json=None,
            tool_calls=[],
            input_tokens=0,
            output_tokens=0,
            raw_finish_reason="deterministic",
            latency_ms=elapsed_ms,
        )


__all__ = ["LocalDeterministicProvider"]
