"""OpenAI and OpenAI-compatible (Ollama/vLLM/etc.) REST adapter."""

from __future__ import annotations

import json
from typing import Any, Literal

from agent_team.providers.base import (
    HttpTransport,
    ProviderHealth,
    ProviderNotConfiguredError,
    ProviderRequest,
    ProviderResponse,
    ToolCallRequest,
    post_json_with_retries,
    repair_json,
    validate_endpoint_url,
)


def _normalize_chat_url(base_url: str) -> str:
    cleaned = validate_endpoint_url(base_url, allow_http_loopback=True)
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


class OpenAICompatibleProvider:
    """Adapter supporting both OpenAI cloud API and OpenAI-compatible local endpoints."""

    execution_engine: Literal["live-llm"] = "live-llm"

    def __init__(
        self,
        *,
        provider_name: Literal["openai", "openai-compatible"] = "openai",
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        source: str | None = None,
        hint: str | None = None,
        transport: HttpTransport | None = None,
        max_retries: int = 2,
    ) -> None:
        self.name: Literal["openai", "openai-compatible"] = provider_name
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        if provider_name == "openai":
            self._base_url = (base_url or "https://api.openai.com/v1").strip().rstrip("/")
            self.default_model = (model or "gpt-4o-mini").strip()
        else:
            self._base_url = base_url.strip().rstrip("/") if base_url and base_url.strip() else ""
            self.default_model = (model or "llama3.2").strip()
        self._source = source
        self._hint = hint
        self._transport = transport
        self._max_retries = max_retries

    def is_configured(self) -> bool:
        if self.name == "openai":
            return self._api_key is not None
        return bool(self._base_url)

    def healthcheck(self) -> ProviderHealth:
        configured = self.is_configured()
        detail = (
            f"{self.name} endpoint configured in environment."
            if configured
            else (
                "Set OPENAI_API_KEY in the environment."
                if self.name == "openai"
                else "Set OPENAI_COMPAT_BASE_URL or OLLAMA_HOST in the environment."
            )
        )
        return ProviderHealth(
            provider=self.name,
            configured=configured,
            ok=configured,
            model=self.default_model,
            source=self._source if configured else None,
            hint=self._hint if configured else None,
            detail=detail,
        )

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        if not self.is_configured():
            raise ProviderNotConfiguredError(
                f"{self.name} provider is not configured.",
                provider=self.name,
            )
        url = _normalize_chat_url(self._base_url)
        model = (request.model or self.default_model).strip()

        messages: list[dict[str, Any]] = []
        if request.system_prompt.strip():
            messages.append({"role": "system", "content": request.system_prompt})
        if request.messages:
            messages.extend(request.messages)
        else:
            messages.append({"role": "user", "content": request.user_prompt})

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            body["response_format"] = {"type": "json_object"}
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters or {"type": "object", "properties": {}},
                    },
                }
                for t in request.tools
            ]

        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        data, elapsed_ms = post_json_with_retries(
            provider=self.name,
            url=url,
            headers=headers,
            payload=body,
            timeout_seconds=request.timeout_seconds,
            transport=self._transport,
            max_retries=self._max_retries,
        )

        choices = data.get("choices") or []
        first = choices[0] if choices else {}
        message = first.get("message") or {}
        text = str(message.get("content") or "").strip()

        tool_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            parsed_args: dict[str, Any] = {}
            if isinstance(raw_args, dict):
                parsed_args = raw_args
            elif isinstance(raw_args, str):
                repaired = repair_json(raw_args)
                if isinstance(repaired, dict):
                    parsed_args = repaired
                else:
                    try:
                        loaded = json.loads(raw_args)
                        if isinstance(loaded, dict):
                            parsed_args = loaded
                    except json.JSONDecodeError:
                        parsed_args = {}
            tool_calls.append(
                ToolCallRequest(
                    call_id=str(tc.get("id") or f"oai_call_{idx}"),
                    name=str(fn.get("name", "")),
                    arguments=parsed_args,
                )
            )

        usage = data.get("usage") or {}
        returned_model = str(data.get("model") or model).strip() or model
        return ProviderResponse(
            execution_engine="live-llm",
            provider=self.name,
            model=returned_model,
            text=text,
            parsed_json=repair_json(text) if request.json_mode else None,
            tool_calls=tool_calls,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            raw_finish_reason=first.get("finish_reason"),
            latency_ms=elapsed_ms,
        )


__all__ = ["OpenAICompatibleProvider"]
