"""Provider registry enforcing explicit strict-fail vs labeled fallback policies."""

from __future__ import annotations

from typing import Any

from agent_team.config import AppConfig
from agent_team.providers.anthropic import AnthropicProvider
from agent_team.providers.base import (
    HttpTransport,
    LLMProvider,
    ProviderHealth,
    ProviderNotConfiguredError,
    ProviderSelection,
)
from agent_team.providers.gemini import GeminiProvider
from agent_team.providers.local_deterministic import LocalDeterministicProvider
from agent_team.providers.openai_compat import OpenAICompatibleProvider

_LIVE_ORDER: tuple[str, ...] = ("gemini", "openai", "anthropic", "openai-compatible")


class ProviderRegistry:
    """Manages deterministic and live LLM adapters with zero silent fallbacks."""

    def __init__(self, providers: dict[str, LLMProvider] | None = None) -> None:
        self._providers: dict[str, LLMProvider] = dict(providers or {})
        if "none" not in self._providers:
            self._providers["none"] = LocalDeterministicProvider()

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        *,
        transport: HttpTransport | None = None,
    ) -> ProviderRegistry:
        """Build a registry from ``AppConfig`` without leaking raw secret keys."""
        statuses = config.provider_status()
        providers: dict[str, LLMProvider] = {
            "none": LocalDeterministicProvider(),
            "gemini": GeminiProvider(
                config.get_provider_key("gemini"),
                source=statuses["gemini"]["source"],
                hint=statuses["gemini"]["hint"],
                transport=transport,
            ),
            "openai": OpenAICompatibleProvider(
                provider_name="openai",
                api_key=config.get_provider_key("openai"),
                source=statuses["openai"]["source"],
                hint=statuses["openai"]["hint"],
                transport=transport,
            ),
            "anthropic": AnthropicProvider(
                config.get_provider_key("anthropic"),
                source=statuses["anthropic"]["source"],
                hint=statuses["anthropic"]["hint"],
                transport=transport,
            ),
            "openai-compatible": OpenAICompatibleProvider(
                provider_name="openai-compatible",
                api_key=config.get_provider_key("openai-compatible"),
                base_url=config.get_provider_endpoint("openai-compatible"),
                source=statuses["openai-compatible"]["source"],
                hint=statuses["openai-compatible"]["hint"],
                transport=transport,
            ),
        }
        return cls(providers)

    def get(self, name: str) -> LLMProvider:
        normalized = name.strip().lower()
        if normalized not in self._providers:
            raise ValueError(f"Unknown provider {name!r}.")
        return self._providers[normalized]

    def list_health(self) -> list[ProviderHealth]:
        order = ("none", *_LIVE_ORDER)
        return [self._providers[name].healthcheck() for name in order if name in self._providers]

    def list_status(self) -> list[dict[str, Any]]:
        return [item.model_dump() for item in self.list_health()]

    def select(
        self,
        engine: str = "auto",
        provider: str = "auto",
        strict_provider: bool = True,
    ) -> ProviderSelection:
        """Resolve requested engine/provider obeying strict-fail vs labeled fallback."""
        eng = (engine or "auto").strip().lower()
        prov = (provider or "auto").strip().lower()

        if eng not in {"auto", "local-deterministic", "live-llm"}:
            raise ValueError(f"Invalid engine {engine!r}.")
        if prov not in {"auto", "none", *_LIVE_ORDER}:
            raise ValueError(f"Invalid provider {provider!r}.")

        local = self._providers["none"]

        if eng == "local-deterministic" or prov == "none":
            if eng == "live-llm" and prov == "none":
                reason = "Cannot satisfy engine='live-llm' with provider='none'."
                if strict_provider:
                    raise ProviderNotConfiguredError(reason, provider="none")
                return ProviderSelection(
                    provider=local,
                    execution_engine="local-deterministic",
                    provider_name="none",
                    model=local.default_model,
                    fallback_used=True,
                    fallback_reason=reason,
                )
            return ProviderSelection(
                provider=local,
                execution_engine="local-deterministic",
                provider_name="none",
                model=local.default_model,
                fallback_used=False,
                fallback_reason=None,
            )

        if prov != "auto":
            candidate = self._providers.get(prov)
            if candidate is not None and candidate.is_configured():
                return ProviderSelection(
                    provider=candidate,
                    execution_engine="live-llm",
                    provider_name=candidate.name,
                    model=candidate.default_model,
                    fallback_used=False,
                    fallback_reason=None,
                )
            reason = f"Requested provider '{prov}' is not configured in environment variables."
            if strict_provider:
                raise ProviderNotConfiguredError(reason, provider=prov)
            return ProviderSelection(
                provider=local,
                execution_engine="local-deterministic",
                provider_name="none",
                model=local.default_model,
                fallback_used=True,
                fallback_reason=reason,
            )

        # prov == "auto": pick first configured live provider.
        for live_name in _LIVE_ORDER:
            candidate = self._providers.get(live_name)
            if candidate is not None and candidate.is_configured():
                return ProviderSelection(
                    provider=candidate,
                    execution_engine="live-llm",
                    provider_name=candidate.name,
                    model=candidate.default_model,
                    fallback_used=False,
                    fallback_reason=None,
                )

        if eng == "live-llm":
            reason = (
                "No live LLM provider is configured. Set GEMINI_API_KEY, OPENAI_API_KEY, "
                "ANTHROPIC_API_KEY, OPENAI_COMPAT_BASE_URL, or OLLAMA_HOST."
            )
            if strict_provider:
                raise ProviderNotConfiguredError(reason, provider="auto")
            return ProviderSelection(
                provider=local,
                execution_engine="local-deterministic",
                provider_name="none",
                model=local.default_model,
                fallback_used=True,
                fallback_reason=reason,
            )

        # eng == "auto", prov == "auto", no API keys set -> clean deterministic default.
        return ProviderSelection(
            provider=local,
            execution_engine="local-deterministic",
            provider_name="none",
            model=local.default_model,
            fallback_used=False,
            fallback_reason=None,
        )


__all__ = ["ProviderRegistry"]
