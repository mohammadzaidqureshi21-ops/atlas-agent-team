"""Local OpenAI-compatible mock HTTP server for deterministic live-LLM E2E tests."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit


@dataclass
class _QueuedResponse:
    status: int
    body: bytes
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict)
    delay_s: float = 0.0


def _encode_body(body: dict[str, Any] | str | bytes | None, default_dict: dict[str, Any]) -> bytes:
    if body is None:
        return json.dumps(default_dict).encode("utf-8")
    if isinstance(body, bytes):
        return body
    if isinstance(body, str):
        return body.encode("utf-8")
    return json.dumps(body).encode("utf-8")


def _chat_completion_payload(
    *,
    model: str,
    message: dict[str, Any],
    finish_reason: str = "stop",
    usage: dict[str, int] | None = None,
    req_num: int = 1,
) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-mock-{req_num}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage or {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }


class MockOpenAICompatServer:
    """Thread-safe local ``ThreadingHTTPServer`` emulating OpenAI-compatible endpoints."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        default_handler: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.host = host
        self._lock = threading.Lock()
        self._queue: deque[_QueuedResponse] = deque()
        self.requests: list[dict[str, Any]] = []
        self._default_handler = default_handler
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = 0

    @property
    def root_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def env_vars(self, api_key: str = "test-mock-key-00000000") -> dict[str, str]:
        """Return environment variables pointing Atlas Agent Team at this mock server."""
        return {
            "OPENAI_COMPAT_BASE_URL": self.base_url,
            "OPENAI_COMPAT_API_KEY": api_key,
        }

    def set_default_handler(self, handler: Callable[[dict[str, Any]], Any] | None) -> None:
        with self._lock:
            self._default_handler = handler

    def enqueue_text(
        self,
        text: str,
        *,
        model: str = "mock-model-1",
        status: int = 200,
        finish_reason: str = "stop",
        usage: dict[str, int] | None = None,
    ) -> None:
        payload = _chat_completion_payload(
            model=model,
            message={"role": "assistant", "content": text},
            finish_reason=finish_reason,
            usage=usage,
            req_num=self.request_count() + len(self._queue) + 1,
        )
        self.enqueue_raw(status, json.dumps(payload), content_type="application/json")

    def enqueue_tool_call(
        self,
        name: str,
        arguments: dict[str, Any] | str,
        *,
        call_id: str = "call_1",
        model: str = "mock-model-1",
        content: str | None = None,
    ) -> None:
        args_str = arguments if isinstance(arguments, str) else json.dumps(arguments)
        payload = _chat_completion_payload(
            model=model,
            message={
                "role": "assistant",
                "content": content,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }
                ],
            },
            finish_reason="tool_calls",
            req_num=self.request_count() + len(self._queue) + 1,
        )
        self.enqueue_raw(200, json.dumps(payload), content_type="application/json")

    def enqueue_status(
        self,
        code: int,
        body: dict[str, Any] | str | None = None,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        default_err = {"error": {"message": f"Mock HTTP {code}", "type": "mock_error", "code": code}}
        encoded = _encode_body(body, default_err)
        with self._lock:
            self._queue.append(
                _QueuedResponse(
                    status=int(code),
                    body=encoded,
                    content_type="application/json",
                    headers=dict(headers) if headers else {},
                )
            )

    def enqueue_raw(
        self,
        status: int,
        body: str | bytes,
        content_type: str = "application/json",
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        encoded = body.encode("utf-8") if isinstance(body, str) else body
        with self._lock:
            self._queue.append(
                _QueuedResponse(
                    status=int(status),
                    body=encoded,
                    content_type=content_type,
                    headers=dict(headers) if headers else {},
                )
            )

    def enqueue_delay(
        self,
        seconds: float,
        status: int = 200,
        body: dict[str, Any] | str | None = None,
        *,
        content_type: str = "application/json",
    ) -> None:
        default_ok = _chat_completion_payload(
            model="mock-model-1",
            message={"role": "assistant", "content": "Delayed mock response"},
        )
        encoded = _encode_body(body, default_ok)
        with self._lock:
            self._queue.append(
                _QueuedResponse(
                    status=int(status),
                    body=encoded,
                    content_type=content_type,
                    delay_s=max(float(seconds), 0.0),
                )
            )

    def clear_requests(self) -> None:
        with self._lock:
            self.requests.clear()

    def clear_queue(self) -> None:
        with self._lock:
            self._queue.clear()

    def request_count(self) -> int:
        with self._lock:
            return len(self.requests)

    def _record_request(
        self,
        method: str,
        path: str,
        headers: dict[str, str],
        raw_body: bytes,
    ) -> dict[str, Any]:
        parsed_json: Any | None = None
        if raw_body:
            try:
                parsed_json = json.loads(raw_body.decode("utf-8", errors="replace"))
            except ValueError:
                parsed_json = None
        record = {
            "method": method,
            "path": path,
            "headers": {k.lower(): v for k, v in headers.items()},
            "json": parsed_json,
            "raw_body": raw_body.decode("utf-8", errors="replace"),
            "timestamp": time.time(),
        }
        with self._lock:
            self.requests.append(record)
        return record

    def _next_chat_response(self, req_record: dict[str, Any]) -> _QueuedResponse:
        with self._lock:
            if self._queue:
                return self._queue.popleft()
            handler = self._default_handler
        if handler is not None:
            result = handler(req_record)
            if isinstance(result, tuple) and len(result) == 3:
                status, content_type, body = result
                encoded = body.encode("utf-8") if isinstance(body, str) else body
                return _QueuedResponse(status=int(status), content_type=content_type, body=encoded)
            if isinstance(result, tuple) and len(result) == 2:
                status, body = result
                encoded = _encode_body(body, {})
                return _QueuedResponse(status=int(status), content_type="application/json", body=encoded)
            if isinstance(result, dict):
                return _QueuedResponse(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(result).encode("utf-8"),
                )
        fallback = _chat_completion_payload(
            model="mock-model-1",
            message={"role": "assistant", "content": "Default mock completion response."},
            req_num=self.request_count(),
        )
        return _QueuedResponse(
            status=200,
            content_type="application/json",
            body=json.dumps(fallback).encode("utf-8"),
        )

    def start(self) -> MockOpenAICompatServer:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, resp: _QueuedResponse) -> None:
                if resp.delay_s > 0:
                    time.sleep(resp.delay_s)
                try:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.content_type)
                    self.send_header("Content-Length", str(len(resp.body)))
                    for hk, hv in resp.headers.items():
                        self.send_header(hk, hv)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if resp.body:
                        self.wfile.write(resp.body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            def do_GET(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path
                req_record = parent._record_request("GET", path, dict(self.headers.items()), b"")
                if path in ("/v1/models", "/models"):
                    body = json.dumps(
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": "mock-model-1",
                                    "object": "model",
                                    "created": int(time.time()),
                                    "owned_by": "mock",
                                }
                            ],
                        }
                    ).encode("utf-8")
                    self._send(_QueuedResponse(status=200, body=body, content_type="application/json"))
                    return
                _ = req_record
                err = json.dumps({"error": {"message": f"Unknown path {path}"}}).encode("utf-8")
                self._send(_QueuedResponse(status=404, body=err, content_type="application/json"))

            def do_POST(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path
                content_length = int(self.headers.get("Content-Length", "0") or "0")
                raw_body = self.rfile.read(content_length) if content_length > 0 else b""
                req_record = parent._record_request(
                    "POST", path, dict(self.headers.items()), raw_body
                )
                if path in ("/v1/chat/completions", "/chat/completions"):
                    self._send(parent._next_chat_response(req_record))
                    return
                err = json.dumps({"error": {"message": f"Unknown path {path}"}}).encode("utf-8")
                self._send(_QueuedResponse(status=404, body=err, content_type="application/json"))

        class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._server = _ReusableThreadingHTTPServer((self.host, 0), _Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        server = self._server
        self._server = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> MockOpenAICompatServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
