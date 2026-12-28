"""JSON-RPC 2.0 Stdio MCP server exposing Atlas Agent Team tools (logs to stderr only)."""

from __future__ import annotations

import json
import sys
from typing import Any

from agent_team.config import AppConfig
from agent_team.engine.runner import Runner
from agent_team.language import normalize_intake
from agent_team.tools import RunContext

_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "submit_mission",
        "description": "Run an Atlas Agent Team mission (accepts English/Hindi/Hinglish, replies strictly in English).",
        "inputSchema": {
            "type": "object",
            "required": ["input"],
            "properties": {
                "input": {"type": "string"},
                "mode": {"type": "string", "enum": ["grill", "plan", "team", "goal"], "default": "team"},
            },
        },
    },
    {
        "name": "get_run_status",
        "description": "Retrieve run status, steps, and summary for a mission run_id.",
        "inputSchema": {
            "type": "object",
            "required": ["run_id"],
            "properties": {"run_id": {"type": "string"}},
        },
    },
    {
        "name": "route_request",
        "description": "Rank the best specialist agents for a user request without executing mutating actions.",
        "inputSchema": {
            "type": "object",
            "required": ["input"],
            "properties": {"input": {"type": "string"}},
        },
    },
    {
        "name": "search_memory",
        "description": "Search Atlas Agent Team persistent SQLite memory via BM25 FTS5.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 10}},
        },
    },
    {
        "name": "profile_data",
        "description": "Profile a workspace CSV, TSV, JSON, JSONL, or SQLite file read-only.",
        "inputSchema": {
            "type": "object",
            "required": ["path"],
            "properties": {"path": {"type": "string"}},
        },
    },
    {
        "name": "scan_secrets",
        "description": "Scan text for API keys, JWTs, passwords, and high-entropy secrets (redacted metadata only).",
        "inputSchema": {
            "type": "object",
            "required": ["text"],
            "properties": {"text": {"type": "string"}},
        },
    },
    {
        "name": "list_approvals",
        "description": "List pending human-in-the-loop tool approvals.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _handle_tool_call(runner: Runner, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "submit_mission":
        run = runner.start_mission(
            str(arguments.get("input") or ""),
            mode=str(arguments.get("mode") or "team"),  # type: ignore[arg-type]
        )
        return run.model_dump(mode="json")
    if name == "get_run_status":
        run_id = str(arguments.get("run_id") or "")
        rec = runner.db.get_run(run_id)
        if rec is None:
            raise ValueError(f"Run {run_id!r} not found.")
        return {
            "run": rec.model_dump(mode="json"),
            "steps": [s.model_dump(mode="json") for s in runner.db.list_steps(run_id)],
        }
    if name == "route_request":
        intake = normalize_intake(str(arguments.get("input") or ""))
        scores = runner.agents.route(intake)
        return {"intake": intake.model_dump(mode="json"), "scores": [s.model_dump(mode="json") for s in scores]}
    if name == "search_memory":
        hits = runner.db.search_memories(str(arguments.get("query") or ""), limit=int(arguments.get("limit") or 10))
        return {"hits": [h.model_dump(mode="json") for h in hits]}
    if name == "profile_data":
        ctx = RunContext(
            config=runner.config,
            db=runner.db,
            sandbox=runner.sandbox,
            approvals=runner.approvals,
            scanner=runner.scanner,
        )
        res = runner.tools.invoke("data_engineer", "data.profile", {"path": str(arguments.get("path") or "")}, ctx)
        return res.model_dump(mode="json")
    if name == "scan_secrets":
        findings = runner.scanner.scan(str(arguments.get("text") or ""))
        return {"clean": len(findings) == 0, "findings": [f.model_dump(mode="json") for f in findings]}
    if name == "list_approvals":
        return {"approvals": [a.model_dump(mode="json") for a in runner.approvals.list_pending()]}
    raise ValueError(f"Unknown MCP tool: {name!r}")


def _write_json(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def run_stdio_server(config: AppConfig | None = None) -> int:
    """Run the newline-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    cfg = config or AppConfig.from_env()
    runner = Runner(cfg)
    print("Atlas Agent Team MCP stdio server ready.", file=sys.stderr)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                continue
            req_id = msg.get("id")
            method = msg.get("method")
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

            if method == "notifications/initialized":
                continue
            if method == "initialize":
                _write_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "atlas-agent-team", "version": "0.1.0"},
                        },
                    }
                )
            elif method == "ping":
                _write_json({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                _write_json({"jsonrpc": "2.0", "id": req_id, "result": {"tools": _MCP_TOOLS}})
            elif method == "tools/call":
                tool_name = str(params.get("name") or "")
                tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
                known_tools = {t["name"] for t in _MCP_TOOLS}
                if tool_name not in known_tools:
                    _write_json(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32602, "message": f"Unknown tool: {tool_name!r}"},
                        }
                    )
                    continue
                try:
                    data = _handle_tool_call(runner, tool_name, tool_args)
                    _write_json(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": json.dumps(data, indent=2, default=str)}],
                                "isError": False,
                            },
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    safe_err, _ = runner.scanner.redact(str(exc))
                    _write_json(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": safe_err}],
                                "isError": True,
                            },
                        }
                    )
            else:
                if req_id is not None:
                    _write_json(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32601, "message": f"Method not found: {method}"},
                        }
                    )
        except json.JSONDecodeError as exc:
            _write_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stdio_server())
