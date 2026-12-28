"""Provider protocol, request/response models, error hierarchy, and safe HTTP transport."""

from __future__ import annotations

import ipaddress
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any, Protocol
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from agent_team.schemas import ExecutionEngine, ProviderName
from agent_team.security.secrets import SecretScanner

_FROZEN = ConfigDict(extra="forbid", frozen=True)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_SCANNER = SecretScanner()


class ProviderError(Exception):
    """Base error for LLM provider selection and invocation failures."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        safe_msg, _ = _SCANNER.redact(message)
        super().__init__(safe_msg)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


class ProviderNotConfiguredError(ProviderError):
    """Raised when an explicit live LLM provider lacks required credentials/endpoint."""


class ProviderHTTPError(ProviderError):
    """Raised when a live LLM endpoint returns a non-2xx HTTP status."""


class ProviderTimeoutError(ProviderError):
    """Raised when a live LLM request exceeds its configured timeout."""


class ProviderResponseError(ProviderError):
    """Raised when a live LLM response cannot be parsed or violates expected structure."""


class ToolDefinition(BaseModel):
    """Minimal JSON-Schema tool declaration passed to live LLM adapters."""

    model_config = _FROZEN

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolCallRequest(BaseModel):
    """Structured tool call returned by a provider."""

    model_config = _FROZEN

    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ProviderRequest(BaseModel):
    """Normalized completion request across all providers."""

    model_config = _FROZEN

    system_prompt: str = ""
    user_prompt: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tools: list[ToolDefinition] = Field(default_factory=list)
    model: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=65536)
    json_mode: bool = False
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProviderResponse(BaseModel):
    """Normalized completion response across all providers."""

    model_config = _FROZEN

    execution_engine: ExecutionEngine
    provider: ProviderName
    model: str = Field(min_length=1)
    text: str
    parsed_json: dict[str, Any] | list[Any] | None = None
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    raw_finish_reason: str | None = None
    latency_ms: int = Field(default=0, ge=0)


class ProviderHealth(BaseModel):
    """Health/configuration summary for a single provider."""

    model_config = _FROZEN

    provider: ProviderName
    configured: bool
    ok: bool
    model: str
    source: str | None = None
    hint: str | None = None
    detail: str = ""


class LLMProvider(Protocol):
    """Protocol implemented by deterministic and live LLM adapters."""

    name: ProviderName
    execution_engine: ExecutionEngine
    default_model: str

    def is_configured(self) -> bool: ...

    def healthcheck(self) -> ProviderHealth: ...

    def complete(self, request: ProviderRequest) -> ProviderResponse: ...


class ProviderSelection(BaseModel):
    """Result of resolving engine/provider selection with explicit fallback tracking."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    provider: Any  # LLMProvider instance
    execution_engine: ExecutionEngine
    provider_name: ProviderName
    model: str
    fallback_used: bool = False
    fallback_reason: str | None = None


HttpTransport = Callable[
    [str, str, Mapping[str, str], bytes | None, float],
    tuple[int, dict[str, str], bytes],
]


def default_http_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, dict[str, str], bytes]:
    """Perform a stdlib HTTP request returning (status_code, headers, body_bytes)."""
    req = urllib.request.Request(url=url, data=body, method=method, headers=dict(headers))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return int(exc.code), resp_headers, exc.read()


def validate_endpoint_url(url: str, *, allow_http_loopback: bool = True) -> str:
    """Validate an LLM endpoint URL allowing https:// (or loopback http:// for local Ollama)."""
    cleaned = url.strip().rstrip("/")
    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    if scheme not in {"https", "http"}:
        raise ProviderNotConfiguredError(
            f"Unsupported endpoint URL scheme {scheme!r}; use https:// or loopback http://.",
            provider="openai-compatible",
        )
    if not parts.hostname:
        raise ProviderNotConfiguredError(
            "Endpoint URL is missing a hostname.",
            provider="openai-compatible",
        )
    if scheme == "http":
        if not allow_http_loopback:
            raise ProviderNotConfiguredError(
                "Insecure http:// endpoint is not permitted.",
                provider="openai-compatible",
            )
        host = parts.hostname.lower()
        is_local = host == "localhost"
        if not is_local:
            try:
                is_local = ipaddress.ip_address(host).is_loopback
            except ValueError:
                is_local = False
        if not is_local:
            raise ProviderNotConfiguredError(
                f"Plain http:// endpoint is only allowed for loopback hosts, got {host!r}.",
                provider="openai-compatible",
            )
    return cleaned


def repair_json(text: str) -> dict[str, Any] | list[Any] | None:
    """Extract and parse JSON from raw text or fenced markdown blocks."""
    stripped = text.strip()
    if not stripped:
        return None
    for candidate in _json_candidates(stripped):
        try:
            loaded = json.loads(candidate)
            if isinstance(loaded, (dict, list)):
                return loaded
        except json.JSONDecodeError:
            # Fix trivial trailing commas before closing brackets.
            cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                loaded = json.loads(cleaned)
                if isinstance(loaded, (dict, list)):
                    return loaded
            except json.JSONDecodeError:
                continue
    return None


def _json_candidates(text: str) -> list[str]:
    candidates = [text]
    for match in _JSON_BLOCK_RE.finditer(text):
        inner = match.group(1).strip()
        if inner:
            candidates.append(inner)
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if 0 <= first_brace < last_brace:
        candidates.append(text[first_brace : last_brace + 1])
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if 0 <= first_bracket < last_bracket:
        candidates.append(text[first_bracket : last_bracket + 1])
    return candidates


def post_json_with_retries(
    *,
    provider: str,
    url: str,
    headers: Mapping[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    transport: HttpTransport | None = None,
    max_retries: int = 2,
    backoff_base: float = 0.25,
) -> tuple[dict[str, Any], int]:
    """POST JSON payload with bounded retries on 429/5xx and secret-redacted errors."""
    send = transport if transport is not None else default_http_transport
    body_bytes = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **dict(headers)}

    last_exc: ProviderError | None = None
    for attempt in range(max_retries + 1):
        started = time.monotonic()
        try:
            status, _resp_headers, resp_body = send(
                "POST", url, req_headers, body_bytes, timeout_seconds
            )
        except TimeoutError as exc:
            last_exc = ProviderTimeoutError(
                f"{provider} request timed out after {timeout_seconds:.1f}s.",
                provider=provider,
                retryable=True,
            )
            if attempt < max_retries:
                time.sleep(backoff_base * (2**attempt))
                continue
            raise last_exc from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                last_exc = ProviderTimeoutError(
                    f"{provider} request timed out after {timeout_seconds:.1f}s.",
                    provider=provider,
                    retryable=True,
                )
            else:
                last_exc = ProviderHTTPError(
                    f"{provider} network error: {exc.reason}",
                    provider=provider,
                    retryable=True,
                )
            if attempt < max_retries:
                time.sleep(backoff_base * (2**attempt))
                continue
            raise last_exc from exc

        elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
        if 200 <= status < 300:
            try:
                parsed = json.loads(resp_body.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                raise ProviderResponseError(
                    f"{provider} returned invalid JSON body.",
                    provider=provider,
                    status_code=status,
                ) from exc
            if not isinstance(parsed, dict):
                raise ProviderResponseError(
                    f"{provider} returned unexpected JSON root type {type(parsed).__name__}.",
                    provider=provider,
                    status_code=status,
                )
            return parsed, elapsed_ms

        excerpt = resp_body.decode("utf-8", errors="replace")[:400]
        retryable = status == 429 or 500 <= status <= 599
        err = ProviderHTTPError(
            f"{provider} returned HTTP {status}: {excerpt}",
            provider=provider,
            status_code=status,
            retryable=retryable,
        )
        last_exc = err
        if retryable and attempt < max_retries:
            time.sleep(backoff_base * (2**attempt))
            continue
        raise err

    assert last_exc is not None
    raise last_exc


__all__ = [
    "HttpTransport",
    "LLMProvider",
    "ProviderError",
    "ProviderHTTPError",
    "ProviderHealth",
    "ProviderNotConfiguredError",
    "ProviderRequest",
    "ProviderResponse",
    "ProviderResponseError",
    "ProviderSelection",
    "ProviderTimeoutError",
    "ToolCallRequest",
    "ToolDefinition",
    "default_http_transport",
    "post_json_with_retries",
    "repair_json",
    "validate_endpoint_url",
]
