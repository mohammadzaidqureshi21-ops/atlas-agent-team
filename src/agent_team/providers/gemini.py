"""Google Gemini REST API adapter using stdlib urllib (zero SDK dependency required)."""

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


class GeminiProvider:
    """Calls Gemini Developer API generateContent endpoint with header-based API key auth."""

    name: Literal["gemini"] = "gemini"
    execution_engine: Literal["live-llm"] = "live-llm"
    default_model: str = "gemini-2.5-flash"

    def __init__(
        self,
        api_key: str | None,
        *,
        model: str | None = None,
        source: str | None = None,
        hint: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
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
            provider="gemini",
            configured=configured,
            ok=configured,
            model=self.default_model,
            source=self._source if configured else None,
            hint=self._hint if configured else None,
            detail=(
                "Gemini API key configured in environment."
                if configured
                else "Set GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment."
            ),
        )

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        if not self._api_key:
            raise ProviderNotConfiguredError(
                "Gemini provider is not configured. Set GEMINI_API_KEY or GOOGLE_API_KEY.",
                provider="gemini",
            )
        model = (request.model or self.default_model).strip()
        url = f"{self._base_url}/models/{model}:generateContent"

        contents: list[dict[str, Any]] = []
        if request.messages:
            for msg in request.messages:
                role = "model" if msg.get("role") == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": str(msg.get("content", ""))}]})
        else:
            contents.append({"role": "user", "parts": [{"text": request.user_prompt}]})

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_tokens,
            },
        }
        if request.json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if request.system_prompt.strip():
            body["systemInstruction"] = {"parts": [{"text": request.system_prompt}]}
        if request.tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters or {"type": "object", "properties": {}},
                        }
                        for t in request.tools
                    ]
                }
            ]

        data, elapsed_ms = post_json_with_retries(
            provider="gemini",
            url=url,
            headers={"x-goog-api-key": self._api_key},
            payload=body,
            timeout_seconds=request.timeout_seconds,
            transport=self._transport,
            max_retries=self._max_retries,
        )

        candidates = data.get("candidates") or []
        first = candidates[0] if candidates else {}
        parts = (first.get("content") or {}).get("parts") or []
        text_chunks: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        for idx, part in enumerate(parts):
            if "text" in part and part["text"] is not None:
                text_chunks.append(str(part["text"]))
            elif "functionCall" in part and isinstance(part["functionCall"], dict):
                fc = part["functionCall"]
                tool_calls.append(
                    ToolCallRequest(
                        call_id=f"gem_call_{idx}",
                        name=str(fc.get("name", "")),
                        arguments=fc.get("args") if isinstance(fc.get("args"), dict) else {},
                    )
                )

        text = "\n".join(text_chunks).strip()
        usage = data.get("usageMetadata") or {}
        returned_model = str(data.get("modelVersion") or model).strip() or model
        return ProviderResponse(
            execution_engine="live-llm",
            provider="gemini",
            model=returned_model,
            text=text,
            parsed_json=repair_json(text) if request.json_mode else None,
            tool_calls=tool_calls,
            input_tokens=int(usage.get("promptTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or 0),
            raw_finish_reason=first.get("finishReason"),
            latency_ms=elapsed_ms,
        )


__all__ = ["GeminiProvider"]
