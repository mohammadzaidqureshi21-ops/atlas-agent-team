"""Newline-delimited JSON-RPC 2.0 Stdio MCP client with stdout purity tracking."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any

from tests.e2e_suite.harness.workspace import REPO_ROOT, scrubbed_env


@dataclass
class MCPResponse:
    """Parsed JSON-RPC 2.0 response received from the Stdio MCP server."""

    raw_line: str
    payload: dict[str, Any] | None
    error: dict[str, Any] | None
    result: Any


class MCPStdioClient:
    """Context-managed JSON-RPC 2.0 client over subprocess stdin/stdout."""

    def __init__(
        self,
        workspace: Path | None = None,
        data_dir: Path | None = None,
        *,
        use_cli_entry: bool = False,
        env_extra: dict[str, str] | None = None,
        command_override: list[str] | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve() if workspace is not None else None
        self.data_dir = Path(data_dir).resolve() if data_dir is not None else None
        self.use_cli_entry = bool(use_cli_entry)
        self.env_extra = dict(env_extra) if env_extra else {}
        self.command_override = list(command_override) if command_override is not None else None

        self.non_json_stdout_lines: list[str] = []
        self.notifications: list[dict[str, Any]] = []
        self._stderr_lines: list[str] = []
        self._lock = threading.Lock()
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._pending_responses: dict[int, tuple[str, dict[str, Any]]] = {}
        self._next_id = 0
        self._proc: subprocess.Popen[str] | None = None
        self._threads: list[threading.Thread] = []

    def _build_command(self) -> list[str]:
        if self.command_override is not None:
            return list(self.command_override)
        if self.use_cli_entry:
            cmd = [sys.executable, "-m", "agent_team", "mcp"]
        else:
            cmd = [sys.executable, "-m", "agent_team.mcp_server"]
        if self.workspace is not None:
            cmd.extend(["--workspace", str(self.workspace)])
        if self.data_dir is not None:
            cmd.extend(["--data-dir", str(self.data_dir)])
        return cmd

    def _read_stdout(self, stream: Any) -> None:
        try:
            for line in iter(stream.readline, ""):
                self._stdout_queue.put(line)
        except OSError:
            pass
        finally:
            self._stdout_queue.put(None)
            try:
                stream.close()
            except OSError:
                pass

    def _read_stderr(self, stream: Any) -> None:
        try:
            for line in iter(stream.readline, ""):
                with self._lock:
                    self._stderr_lines.append(line)
        except OSError:
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def start(self) -> MCPStdioClient:
        """Launch the MCP server subprocess and background stdout/stderr readers."""
        merged_env = dict(self.env_extra)
        if self.workspace is not None:
            merged_env.setdefault("AGENT_TEAM_WORKSPACE", str(self.workspace))
        if self.data_dir is not None:
            merged_env.setdefault("AGENT_TEAM_DATA_DIR", str(self.data_dir))
        env = scrubbed_env(merged_env)
        cwd = str(self.workspace if self.workspace is not None else REPO_ROOT)
        if not Path(cwd).exists():
            cwd = str(Path.cwd())

        self._proc = subprocess.Popen(
            self._build_command(),
            cwd=cwd,
            env=env,
            shell=False,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        t_out = threading.Thread(target=self._read_stdout, args=(self._proc.stdout,), daemon=True)
        t_err = threading.Thread(target=self._read_stderr, args=(self._proc.stderr,), daemon=True)
        t_out.start()
        t_err.start()
        self._threads = [t_out, t_err]
        return self

    def _ensure_running(self) -> subprocess.Popen[str]:
        if self._proc is None:
            raise RuntimeError("MCPStdioClient is not started; use it as a context manager")
        return self._proc

    def stderr_text(self) -> str:
        """Return all stderr text captured from the MCP subprocess."""
        with self._lock:
            return "".join(self._stderr_lines)

    def _write_message(self, payload: dict[str, Any]) -> None:
        proc = self._ensure_running()
        assert proc.stdin is not None
        encoded = json.dumps(payload, separators=(",", ":")) + "\n"
        proc.stdin.write(encoded)
        proc.stdin.flush()

    def send_notification(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Write a JSON-RPC 2.0 notification (no ``id``) without waiting for a response."""
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._write_message(msg)

    def send_request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = 10.0,
    ) -> MCPResponse:
        """Send a JSON-RPC 2.0 request and wait up to ``timeout`` seconds for its matching ID."""
        self._ensure_running()
        self._next_id += 1
        req_id = self._next_id
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self._write_message(msg)

        if req_id in self._pending_responses:
            raw_line, payload = self._pending_responses.pop(req_id)
            return MCPResponse(
                raw_line=raw_line,
                payload=payload,
                error=payload.get("error"),
                result=payload.get("result"),
            )

        deadline = time.monotonic() + float(timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"MCP request {method!r} (id={req_id}) timed out after {timeout:.2f}s. "
                    f"stderr={self.stderr_text()[:400]!r}"
                )
            try:
                raw = self._stdout_queue.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"MCP request {method!r} (id={req_id}) timed out after {timeout:.2f}s. "
                    f"stderr={self.stderr_text()[:400]!r}"
                ) from exc

            if raw is None:
                raise RuntimeError(
                    f"MCP server closed stdout before answering {method!r} (id={req_id}). "
                    f"stderr={self.stderr_text()[:400]!r}"
                )

            cleaned = raw.rstrip("\r\n")
            if not cleaned:
                continue

            try:
                parsed = json.loads(cleaned)
            except ValueError:
                with self._lock:
                    self.non_json_stdout_lines.append(cleaned)
                continue

            if not isinstance(parsed, dict):
                with self._lock:
                    self.non_json_stdout_lines.append(cleaned)
                continue

            if "id" not in parsed or parsed["id"] is None:
                with self._lock:
                    self.notifications.append(parsed)
                continue

            resp_id = parsed["id"]
            if resp_id == req_id:
                return MCPResponse(
                    raw_line=cleaned,
                    payload=parsed,
                    error=parsed.get("error"),
                    result=parsed.get("result"),
                )
            if isinstance(resp_id, int):
                self._pending_responses[resp_id] = (cleaned, parsed)

    def initialize(
        self,
        protocol_version: str = "2024-11-05",
        timeout: float = 10.0,
    ) -> MCPResponse:
        """Perform the MCP ``initialize`` handshake and send ``notifications/initialized``."""
        resp = self.send_request(
            "initialize",
            params={
                "protocolVersion": protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "atlas-e2e-harness", "version": "1.0.0"},
            },
            timeout=timeout,
        )
        if resp.error is None:
            self.send_notification("notifications/initialized")
        return resp

    def ping(self, timeout: float = 10.0) -> MCPResponse:
        return self.send_request("ping", timeout=timeout)

    def list_tools(self, timeout: float = 10.0) -> MCPResponse:
        return self.send_request("tools/list", timeout=timeout)

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> MCPResponse:
        return self.send_request(
            "tools/call",
            params={"name": name, "arguments": arguments or {}},
            timeout=timeout,
        )

    def close(self) -> None:
        """Close stdin and terminate the MCP server cleanly with SIGKILL fallback."""
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        pass
        for thread in self._threads:
            thread.join(timeout=1.5)
        self._threads = []

    def __enter__(self) -> MCPStdioClient:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
