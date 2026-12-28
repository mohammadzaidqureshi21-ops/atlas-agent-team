"""Anthropic Messages REST API adapter using stdlib urllib."""

from __future__ import annotations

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
)


class AnthropicProvider:
    """Calls Anthropic /v1/messages endpoint with header-based API key auth."""

    name: Literal["anthropic"] = "anthropic"
    execution_engine: Literal["live-llm"] = "live-llm"
    default_model: str = "claude-3-5-sonnet-20241022"

    def __init__(
        self,
        api_key: str | None,
        *,
        model: str | None = None,
        source: str | None = None,
        hint: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        transport: HttpTransport | None = None,
        max_retries: int = 2,
    ) -> None:
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        self.default_model = (model or self.default_model).strip()
        self._source = source
        self._hint = hint
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._max_retries = max_retries

    def is_configured(self) -> bool:
        return self._api_key is not None

    def healthcheck(self) -> ProviderHealth:
        configured = self.is_configured()
        return ProviderHealth(
            provider="anthropic",
            configured=configured,
            ok=configured,
            model=self.default_model,
            source=self._source if configured else None,
            hint=self._hint if configured else None,
            detail=(
                "Anthropic API key configured in environment."
                if configured
                else "Set ANTHROPIC_API_KEY in the environment."
            ),
        )

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        if not self._api_key:
            raise ProviderNotConfiguredError(
                "Anthropic provider is not configured. Set ANTHROPIC_API_KEY.",
                provider="anthropic",
            )
        model = (request.model or self.default_model).strip()
        url = f"{self._base_url}/messages"

        messages: list[dict[str, Any]] = (
            list(request.messages)
            if request.messages
            else [{"role": "user", "content": request.user_prompt}]
        )
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": messages,
        }
        if request.system_prompt.strip():
            body["system"] = request.system_prompt
        if request.tools:
            body["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters or {"type": "object", "properties": {}},
                }
                for t in request.tools
            ]

        data, elapsed_ms = post_json_with_retries(
            provider="anthropic",
            url=url,
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
            },
            payload=body,
            timeout_seconds=request.timeout_seconds,
            transport=self._transport,
            max_retries=self._max_retries,
        )

        text_chunks: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        for idx, block in enumerate(data.get("content") or []):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_chunks.append(str(block.get("text") or ""))
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCallRequest(
                        call_id=str(block.get("id") or f"ant_call_{idx}"),
                        name=str(block.get("name", "")),
                        arguments=block.get("input") if isinstance(block.get("input"), dict) else {},
                    )
                )

        text = "\n".join(text_chunks).strip()
        usage = data.get("usage") or {}
        returned_model = str(data.get("model") or model).strip() or model
        return ProviderResponse(
            execution_engine="live-llm",
            provider="anthropic",
            model=returned_model,
            text=text,
            parsed_json=repair_json(text) if request.json_mode else None,
            tool_calls=tool_calls,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            raw_finish_reason=data.get("stop_reason"),
            latency_ms=elapsed_ms,
        )


__all__ = ["AnthropicProvider"]
