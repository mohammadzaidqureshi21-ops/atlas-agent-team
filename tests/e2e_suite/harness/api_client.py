"""Stdlib HTTP/SSE client and LiveServerManager for opaque-box API E2E tests."""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit

from tests.e2e_suite.harness.workspace import pick_free_port, scrubbed_env


@dataclass
class HTTPResponse:
    """HTTP response container that preserves 4xx/5xx responses without raising."""

    status: int
    headers: dict[str, str]
    body: bytes
    text: str
    json_data: Any | None


@dataclass
class SSEEvent:
    """Single parsed Server-Sent Event according to the W3C EventSource format."""

    event: str
    data: str
    id: str | None
    raw: str
    json_data: Any | None


def _try_json(raw_text: str) -> Any | None:
    stripped = raw_text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        return None


def _build_sse_event(lines: list[str]) -> SSEEvent | None:
    event_name = "message"
    data_lines: list[str] = []
    event_id: str | None = None
    has_data = False

    for line in lines:
        if not line or line.startswith(":"):
            continue
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""
        if field == "event":
            event_name = value
        elif field == "data":
            has_data = True
            data_lines.append(value)
        elif field == "id":
            if "\x00" not in value:
                event_id = value

    if not has_data:
        return None
    data = "\n".join(data_lines)
    raw = "\n".join(lines)
    return SSEEvent(
        event=event_name,
        data=data,
        id=event_id,
        raw=raw,
        json_data=_try_json(data),
    )


def parse_sse_stream(raw_text: str) -> list[SSEEvent]:
    """Parse a complete SSE text payload handling CRLF/LF, comments, multi-line data, and IDs."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    events: list[SSEEvent] = []
    block: list[str] = []
    for line in normalized.split("\n"):
        if line == "":
            if block:
                parsed = _build_sse_event(block)
                if parsed is not None:
                    events.append(parsed)
                block = []
        else:
            block.append(line)
    if block:
        parsed = _build_sse_event(block)
        if parsed is not None:
            events.append(parsed)
    return events


def _close_connection_quietly(conn: http.client.HTTPConnection) -> None:
    sock = getattr(conn, "sock", None)
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    try:
        conn.close()
    except OSError:
        pass


class APIClient:
    """Stdlib ``http.client`` wrapper supporting REST JSON requests and incremental SSE reads."""

    def __init__(
        self,
        base_url: str,
        bearer_token: str | None = None,
        default_headers: dict[str, str] | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._parts = urlsplit(self.base_url)
        if self._parts.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported base_url scheme in {base_url!r}")
        if not self._parts.hostname:
            raise ValueError(f"Missing hostname in base_url {base_url!r}")
        self.bearer_token = bearer_token
        self.default_headers = dict(default_headers) if default_headers else {}
        self.timeout = float(timeout)
        self.last_sse_status: int | None = None
        self.last_sse_headers: dict[str, str] = {}
        self.last_sse_body: str = ""

    def _make_connection(self, timeout: float) -> http.client.HTTPConnection:
        host = self._parts.hostname or "127.0.0.1"
        port = self._parts.port
        if self._parts.scheme == "https":
            return http.client.HTTPSConnection(host, port=port, timeout=timeout)
        return http.client.HTTPConnection(host, port=port, timeout=timeout)

    def _format_target(self, path: str, params: dict[str, Any] | None = None) -> str:
        req_parts = urlsplit(path)
        base_path = self._parts.path.rstrip("/")
        rel_path = req_parts.path if req_parts.path.startswith("/") else f"/{req_parts.path}"
        full_path = f"{base_path}{rel_path}" if base_path else rel_path

        query_items: list[str] = []
        if req_parts.query:
            query_items.append(req_parts.query)
        if params:
            filtered = {k: v for k, v in params.items() if v is not None}
            if filtered:
                query_items.append(urlencode(filtered, doseq=True))
        full_query = "&".join(query_items)
        return urlunsplit(("", "", full_path, full_query, ""))

    def _build_headers(
        self,
        headers: dict[str, str] | None,
        *,
        has_json_body: bool = False,
    ) -> dict[str, str]:
        merged: dict[str, str] = {}
        lower_keys: dict[str, str] = {}

        def set_header(name: str, value: str) -> None:
            lk = name.lower()
            if lk in lower_keys:
                del merged[lower_keys[lk]]
            merged[name] = value
            lower_keys[lk] = name

        for k, v in self.default_headers.items():
            set_header(k, v)
        if self.bearer_token is not None:
            set_header("Authorization", f"Bearer {self.bearer_token}")
        if has_json_body:
            set_header("Content-Type", "application/json")
        if headers:
            for k, v in headers.items():
                set_header(k, v)
        return merged

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any | None = None,
        body: bytes | str | None = None,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> HTTPResponse:
        """Issue an HTTP request and return ``HTTPResponse`` even on 4xx/5xx status codes."""
        if json_body is not None and body is not None:
            raise ValueError("Specify at most one of json_body or body")
        payload_bytes: bytes | None = None
        if json_body is not None:
            payload_bytes = json.dumps(json_body).encode("utf-8")
        elif body is not None:
            payload_bytes = body.encode("utf-8") if isinstance(body, str) else body

        target = self._format_target(path, params=params)
        req_headers = self._build_headers(headers, has_json_body=(json_body is not None))
        eff_timeout = self.timeout if timeout is None else float(timeout)

        conn = self._make_connection(eff_timeout)
        try:
            conn.request(method.upper(), target, body=payload_bytes, headers=req_headers)
            resp = conn.getresponse()
            raw_body = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            text = raw_body.decode("utf-8", errors="replace")
            return HTTPResponse(
                status=resp.status,
                headers=resp_headers,
                body=raw_body,
                text=text,
                json_data=_try_json(text),
            )
        finally:
            conn.close()

    def get(self, path: str, **kwargs: Any) -> HTTPResponse:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> HTTPResponse:
        return self.request("POST", path, **kwargs)

    def put(self, path: str, **kwargs: Any) -> HTTPResponse:
        return self.request("PUT", path, **kwargs)

    def patch(self, path: str, **kwargs: Any) -> HTTPResponse:
        return self.request("PATCH", path, **kwargs)

    def delete(self, path: str, **kwargs: Any) -> HTTPResponse:
        return self.request("DELETE", path, **kwargs)

    def read_sse_response(
        self,
        path: str,
        *,
        last_event_id: str | None = None,
        after_seq: int | None = None,
        max_events: int = 50,
        timeout: float = 10.0,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], list[SSEEvent]]:
        """Read SSE events incrementally without hanging on keep-alive connections."""
        if max_events <= 0:
            raise ValueError("max_events must be positive")
        params = {"after_seq": after_seq} if after_seq is not None else None
        extra_headers = {"Accept": "text/event-stream"}
        if headers:
            extra_headers.update(headers)
        if last_event_id is not None:
            extra_headers["Last-Event-ID"] = str(last_event_id)

        target = self._format_target(path, params=params)
        req_headers = self._build_headers(extra_headers, has_json_body=False)
        deadline = time.monotonic() + float(timeout)

        conn = self._make_connection(float(timeout) + 2.0)
        stop_event = threading.Event()
        line_queue: queue.Queue[bytes | None] = queue.Queue()
        events: list[SSEEvent] = []
        status = 0
        resp_headers: dict[str, str] = {}
        reader_thread: threading.Thread | None = None

        try:
            conn.request("GET", target, headers=req_headers)
            resp = conn.getresponse()
            status = resp.status
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            self.last_sse_status = status
            self.last_sse_headers = dict(resp_headers)

            if status >= 400:
                err_body = resp.read().decode("utf-8", errors="replace")
                self.last_sse_body = err_body
                return status, resp_headers, []

            self.last_sse_body = ""

            def _reader() -> None:
                try:
                    while not stop_event.is_set():
                        raw_line = resp.readline()
                        if not raw_line:
                            break
                        line_queue.put(raw_line)
                except OSError:
                    pass
                finally:
                    line_queue.put(None)

            reader_thread = threading.Thread(target=_reader, daemon=True)
            reader_thread.start()

            block: list[str] = []
            while len(events) < max_events:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    raw_line = line_queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if raw_line is None:
                    if block:
                        parsed = _build_sse_event(block)
                        if parsed is not None:
                            events.append(parsed)
                        block = []
                    break
                decoded = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if decoded == "":
                    if block:
                        parsed = _build_sse_event(block)
                        if parsed is not None:
                            events.append(parsed)
                        block = []
                else:
                    block.append(decoded)
            if block and len(events) < max_events:
                # Only emit unterminated trailing data if EOF was already reached cleanly.
                if line_queue.empty() and reader_thread is not None and not reader_thread.is_alive():
                    parsed = _build_sse_event(block)
                    if parsed is not None:
                        events.append(parsed)
            return status, resp_headers, events
        finally:
            stop_event.set()
            _close_connection_quietly(conn)
            if reader_thread is not None:
                reader_thread.join(timeout=1.0)

    def read_sse(
        self,
        path: str,
        *,
        last_event_id: str | None = None,
        after_seq: int | None = None,
        max_events: int = 50,
        timeout: float = 10.0,
    ) -> list[SSEEvent]:
        """Read up to ``max_events`` SSE events within ``timeout`` seconds."""
        _, _, events = self.read_sse_response(
            path,
            last_event_id=last_event_id,
            after_seq=after_seq,
            max_events=max_events,
            timeout=timeout,
        )
        return events


class LiveServerManager:
    """Context manager launching ``python3 -m agent_team serve`` on an ephemeral port."""

    def __init__(
        self,
        workspace: Path,
        data_dir: Path,
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        env_extra: dict[str, str] | None = None,
        bearer_token: str | None = None,
        startup_timeout: float = 15.0,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.data_dir = Path(data_dir).resolve()
        self.host = host
        self.port = int(port) if port is not None else pick_free_port(host)
        self.env_extra = dict(env_extra) if env_extra else {}
        self.bearer_token = bearer_token
        self.startup_timeout = float(startup_timeout)
        self.base_url = f"http://{self.host}:{self.port}"
        self.client = APIClient(self.base_url, bearer_token=self.bearer_token)
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_lines: list[str] = []
        self._stderr_lines: list[str] = []
        self._log_lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    def _drain_stream(self, stream: Any, bucket: list[str]) -> None:
        try:
            for line in iter(stream.readline, ""):
                with self._log_lock:
                    bucket.append(line)
        except OSError:
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def stdout_text(self) -> str:
        with self._log_lock:
            return "".join(self._stdout_lines)

    def stderr_text(self) -> str:
        with self._log_lock:
            return "".join(self._stderr_lines)

    def logs(self) -> str:
        """Return captured stdout and stderr from the managed server process."""
        return f"=== STDOUT ===\n{self.stdout_text()}\n=== STDERR ===\n{self.stderr_text()}"

    def start(self) -> LiveServerManager:
        """Spawn the server subprocess and poll ``GET /api/v1/health`` until ready."""
        merged_env = dict(self.env_extra)
        if self.bearer_token is not None:
            merged_env["AGENT_TEAM_API_TOKEN"] = self.bearer_token
        env = scrubbed_env(merged_env)

        cmd = [
            sys.executable,
            "-m",
            "agent_team",
            "serve",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--workspace",
            str(self.workspace),
            "--data-dir",
            str(self.data_dir),
        ]
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.workspace),
            env=env,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        t_out = threading.Thread(
            target=self._drain_stream, args=(self._proc.stdout, self._stdout_lines), daemon=True
        )
        t_err = threading.Thread(
            target=self._drain_stream, args=(self._proc.stderr, self._stderr_lines), daemon=True
        )
        t_out.start()
        t_err.start()
        self._threads = [t_out, t_err]

        deadline = time.monotonic() + self.startup_timeout
        health_client = APIClient(
            self.base_url, bearer_token=self.bearer_token, timeout=1.0
        )
        last_error = ""
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                self.stop()
                raise RuntimeError(
                    f"Server exited prematurely with code {rc} before becoming healthy.\n"
                    f"{self.logs()}"
                )
            try:
                resp = health_client.get("/api/v1/health", timeout=1.0)
                if resp.status == 200:
                    return self
                last_error = f"HTTP {resp.status}: {resp.text[:200]}"
            except OSError as exc:
                last_error = str(exc)
            except http.client.HTTPException as exc:
                last_error = str(exc)
            time.sleep(0.1)

        self.stop()
        raise RuntimeError(
            f"Server failed health check within {self.startup_timeout:.1f}s "
            f"(last_error={last_error!r}).\n{self.logs()}"
        )

    def stop(self) -> None:
        """Gracefully terminate the server subprocess (SIGTERM then SIGKILL fallback)."""
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
        for thread in self._threads:
            thread.join(timeout=1.5)
        self._threads = []

    def __enter__(self) -> LiveServerManager:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
