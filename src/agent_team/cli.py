"""Non-interactive CLI entry point for Atlas Agent Team."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_team.config import AppConfig
from agent_team.engine.runner import Runner
from agent_team.language import normalize_intake
from agent_team.providers.base import ProviderError
from agent_team.security.approvals import ApprovalError, ApprovalNotFoundError
from agent_team.security.sandbox import SandboxViolationError
from agent_team.tools import RunContext


def _validate_iso_timestamp(value: str) -> str:
    raw = str(value).strip()
    if not raw:
        raise ValueError("Timestamp must not be empty.")
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp: {value!r}.") from exc
    return raw


def _emit(data: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str, ensure_ascii=False))
        return
    if isinstance(data, dict):
        for key, val in data.items():
            if isinstance(val, (dict, list)):
                print(f"{key}: {json.dumps(val, default=str, ensure_ascii=False)}")
            else:
                print(f"{key}: {val}")
    elif isinstance(data, list):
        for item in data:
            print(json.dumps(item, default=str, ensure_ascii=False))
    else:
        print(str(data))


def _build_runner(args: argparse.Namespace) -> Runner:
    cfg = AppConfig.from_env(
        workspace_dir=getattr(args, "workspace", None),
        data_dir=getattr(args, "data_dir", None),
    )
    return Runner(cfg)


def _add_common_flags(parser: argparse.ArgumentParser, *, top_level: bool = False) -> None:
    d_str = None if top_level else argparse.SUPPRESS
    d_bool = False if top_level else argparse.SUPPRESS
    parser.add_argument("--workspace", default=d_str, help="Workspace root directory for path sandbox.")
    parser.add_argument("--data-dir", dest="data_dir", default=d_str, help="Data directory for SQLite DB.")
    parser.add_argument("--json", dest="as_json", action="store_true", default=d_bool, help="Emit structured JSON output.")
    parser.add_argument(
        "--non-interactive",
        dest="non_interactive",
        action="store_true",
        default=d_bool,
        help="Run strictly non-interactively (default behavior).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atlas-team",
        description="Atlas Agent Team — local-first multi-agent orchestrator (English outputs).",
    )
    _add_common_flags(parser, top_level=True)
    sub = parser.add_subparsers(dest="command", required=True)

    # mission
    p_mission = sub.add_parser("mission", help="Launch multi-agent missions.")
    sub_m = p_mission.add_subparsers(dest="subcommand", required=True)
    p_m_run = sub_m.add_parser("run", help="Run a mission in grill, plan, team, or goal mode.")
    _add_common_flags(p_m_run)
    p_m_run.add_argument("--input", required=True, help="Request text (English, Hindi, or Hinglish).")
    p_m_run.add_argument("--mode", choices=["grill", "plan", "team", "goal"], default="team")
    p_m_run.add_argument("--engine", choices=["auto", "local-deterministic", "live-llm"], default=None)
    p_m_run.add_argument(
        "--provider",
        choices=["auto", "none", "gemini", "openai", "anthropic", "openai-compatible"],
        default=None,
    )
    p_m_run.add_argument("--strict-provider", dest="strict_provider", action="store_true", default=None)
    p_m_run.add_argument("--allow-fallback", dest="allow_fallback", action="store_true", default=False)
    p_m_run.add_argument("--max-cycles", type=int, default=3)
    p_m_run.add_argument("--max-steps", type=int, default=20)
    p_m_run.add_argument("--max-seconds", type=float, default=120.0)
    p_m_run.add_argument("--autonomy", choices=["read-only", "standard", "trusted-workspace"], default=None)

    # run
    p_run = sub.add_parser("run", help="Inspect and control runs.")
    sub_r = p_run.add_subparsers(dest="subcommand", required=True)
    p_r_list = sub_r.add_parser("list")
    _add_common_flags(p_r_list)
    p_r_list.add_argument("--status", default=None)
    for name in ("show", "cancel", "resume"):
        p_rn = sub_r.add_parser(name)
        _add_common_flags(p_rn)
        p_rn.add_argument("run_id")
    p_r_ev = sub_r.add_parser("events")
    _add_common_flags(p_r_ev)
    p_r_ev.add_argument("run_id")
    p_r_ev.add_argument("--after-seq", type=int, default=0)
    p_r_ret = sub_r.add_parser("retry")
    _add_common_flags(p_r_ret)
    p_r_ret.add_argument("run_id")
    p_r_ret.add_argument("--from-task", default=None)

    # agent
    p_agent = sub.add_parser("agent", help="Inspect and route specialist agents.")
    sub_a = p_agent.add_subparsers(dest="subcommand", required=True)
    p_a_list = sub_a.add_parser("list")
    _add_common_flags(p_a_list)
    p_a_show = sub_a.add_parser("show")
    _add_common_flags(p_a_show)
    p_a_show.add_argument("agent_id")
    p_a_route = sub_a.add_parser("route")
    _add_common_flags(p_a_route)
    p_a_route.add_argument("--input", required=True)

    # approval
    p_appr = sub.add_parser("approval", help="Manage tool approval queue.")
    sub_ap = p_appr.add_subparsers(dest="subcommand", required=True)
    p_ap_list = sub_ap.add_parser("list")
    _add_common_flags(p_ap_list)
    p_ap_list.add_argument("--status", default=None)
    p_ap_ok = sub_ap.add_parser("approve")
    _add_common_flags(p_ap_ok)
    p_ap_ok.add_argument("approval_id")
    p_ap_ok.add_argument("--note", default="")
    p_ap_no = sub_ap.add_parser("deny")
    _add_common_flags(p_ap_no)
    p_ap_no.add_argument("approval_id")
    p_ap_no.add_argument("--reason", default="")

    # artifact
    p_art = sub.add_parser("artifact", help="Inspect and export artifacts.")
    sub_ar = p_art.add_subparsers(dest="subcommand", required=True)
    p_ar_list = sub_ar.add_parser("list")
    _add_common_flags(p_ar_list)
    p_ar_list.add_argument("--run-id", default=None)
    p_ar_show = sub_ar.add_parser("show")
    _add_common_flags(p_ar_show)
    p_ar_show.add_argument("artifact_id")
    p_ar_exp = sub_ar.add_parser("export")
    _add_common_flags(p_ar_exp)
    p_ar_exp.add_argument("artifact_id")
    p_ar_exp.add_argument("--out", required=True)

    # memory
    p_mem = sub.add_parser("memory", help="Manage persistent SQLite memory.")
    sub_mem = p_mem.add_subparsers(dest="subcommand", required=True)
    p_mem_add = sub_mem.add_parser("add")
    _add_common_flags(p_mem_add)
    p_mem_add.add_argument("--title", required=True)
    p_mem_add.add_argument("--content", required=True)
    p_mem_add.add_argument("--tags", default="")
    p_mem_s = sub_mem.add_parser("search")
    _add_common_flags(p_mem_s)
    p_mem_s.add_argument("--query", required=True)
    for name in ("get", "delete"):
        p_mn = sub_mem.add_parser(name)
        _add_common_flags(p_mn)
        p_mn.add_argument("memory_id")

    # sop
    p_sop = sub.add_parser("sop", help="Manage versioned SOP library.")
    sub_sop = p_sop.add_subparsers(dest="subcommand", required=True)
    p_sop_add = sub_sop.add_parser("add")
    _add_common_flags(p_sop_add)
    p_sop_add.add_argument("--title", required=True)
    p_sop_add.add_argument("--content", required=True)
    p_sop_add.add_argument("--tags", default="")
    p_sop_list = sub_sop.add_parser("list")
    _add_common_flags(p_sop_list)
    p_sop_get = sub_sop.add_parser("get")
    _add_common_flags(p_sop_get)
    p_sop_get.add_argument("sop_id")
    p_sop_upd = sub_sop.add_parser("update")
    _add_common_flags(p_sop_upd)
    p_sop_upd.add_argument("sop_id")
    p_sop_upd.add_argument("--content", required=True)

    # goal
    p_goal = sub.add_parser("goal", help="Manage goals.")
    sub_g = p_goal.add_subparsers(dest="subcommand", required=True)
    p_g_add = sub_g.add_parser("add")
    _add_common_flags(p_g_add)
    p_g_add.add_argument("--title", required=True)
    p_g_add.add_argument("--description", default="")
    p_g_list = sub_g.add_parser("list")
    _add_common_flags(p_g_list)

    # task
    p_task = sub.add_parser("task", help="Manage tasks.")
    sub_t = p_task.add_subparsers(dest="subcommand", required=True)
    p_t_add = sub_t.add_parser("add")
    _add_common_flags(p_t_add)
    p_t_add.add_argument("--goal-id", required=True)
    p_t_add.add_argument("--title", required=True)
    p_t_add.add_argument("--dep", action="append", default=[])
    p_t_upd = sub_t.add_parser("update")
    _add_common_flags(p_t_upd)
    p_t_upd.add_argument("task_id")
    p_t_upd.add_argument("--status", required=True)

    # schedule
    p_sch = sub.add_parser("schedule", help="Record-only schedules.")
    sub_sc = p_sch.add_subparsers(dest="subcommand", required=True)
    p_sc_add = sub_sc.add_parser("add")
    _add_common_flags(p_sc_add)
    p_sc_add.add_argument("--title", required=True)
    p_sc_add.add_argument("--due", required=True)
    p_sc_list = sub_sc.add_parser("list")
    _add_common_flags(p_sc_list)

    # tool
    p_tool = sub.add_parser("tool", help="Invoke a tool under agent allowlist & approval gate.")
    sub_tl = p_tool.add_subparsers(dest="subcommand", required=True)
    p_tl_inv = sub_tl.add_parser("invoke")
    _add_common_flags(p_tl_inv)
    p_tl_inv.add_argument("--agent", required=True)
    p_tl_inv.add_argument("--tool", required=True)
    p_tl_inv.add_argument("--args", default="{}")
    p_tl_inv.add_argument("--approval-id", default=None)
    p_tl_inv.add_argument("--autonomy", choices=["read-only", "standard", "trusted-workspace"], default=None)

    # audit
    p_aud = sub.add_parser("audit", help="Inspect and verify hash-chained audit logs.")
    sub_au = p_aud.add_subparsers(dest="subcommand", required=True)
    p_au_list = sub_au.add_parser("list")
    _add_common_flags(p_au_list)
    p_au_list.add_argument("--limit", type=int, default=50)
    p_au_ver = sub_au.add_parser("verify")
    _add_common_flags(p_au_ver)

    # settings
    p_set = sub.add_parser("settings", help="View masked configuration status.")
    sub_se = p_set.add_subparsers(dest="subcommand", required=True)
    p_se_show = sub_se.add_parser("show")
    _add_common_flags(p_se_show)

    # providers
    p_prov = sub.add_parser("providers", help="Inspect provider status.")
    sub_pr = p_prov.add_subparsers(dest="subcommand", required=True)
    p_pr_chk = sub_pr.add_parser("check")
    _add_common_flags(p_pr_chk)

    # plugin
    p_plug = sub.add_parser("plugin", help="Validate native Antigravity plugin.")
    sub_pl = p_plug.add_subparsers(dest="subcommand", required=True)
    p_pl_val = sub_pl.add_parser("validate")
    _add_common_flags(p_pl_val)
    p_pl_val.add_argument("--dir", default=None)

    # serve
    p_srv = sub.add_parser("serve", help="Start FastAPI server and Web Command Center.")
    _add_common_flags(p_srv)
    p_srv.add_argument("--host", default=None)
    p_srv.add_argument("--port", type=int, default=None)

    # mcp
    p_mcp = sub.add_parser("mcp", help="Run JSON-RPC 2.0 Stdio MCP server.")
    _add_common_flags(p_mcp)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    as_json = bool(getattr(args, "as_json", False))
    cmd = args.command
    subcmd = getattr(args, "subcommand", None)

    try:
        if cmd == "serve":
            import uvicorn

            from agent_team.api.app import create_app

            cfg = AppConfig.from_env(workspace_dir=args.workspace, data_dir=args.data_dir)
            host = args.host or cfg.host
            port = args.port or cfg.port
            if host != cfg.host or port != cfg.port:
                env_copy = {"AGENT_TEAM_HOST": host, "PORT": str(port)}
                import os

                merged = dict(os.environ)
                merged.update(env_copy)
                cfg = AppConfig.from_env(workspace_dir=args.workspace, data_dir=args.data_dir, env=merged)
            cfg.validate_server_binding()
            app = create_app(cfg)
            print(f"Atlas Agent Team listening on {cfg.log_url}", file=sys.stderr)
            uvicorn.run(app, host=host, port=port, log_level="info")
            return 0

        if cmd == "mcp":
            from agent_team.mcp_server import run_stdio_server

            cfg = AppConfig.from_env(workspace_dir=args.workspace, data_dir=args.data_dir)
            return run_stdio_server(cfg)

        if cmd == "plugin" and subcmd == "validate":
            import importlib.util

            repo_root = Path(__file__).resolve().parents[2]
            validator_path = repo_root / "scripts" / "validate_antigravity_plugin.py"
            plugin_dir = Path(args.dir) if args.dir else (repo_root / ".agents" / "plugins" / "atlas-agent-team")
            spec = importlib.util.spec_from_file_location("validate_antigravity_plugin", validator_path)
            if spec is None or spec.loader is None:
                _emit({"ok": False, "errors": [f"Validator script not found at {validator_path}"]}, as_json=as_json)
                return 1
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            result = mod.validate_plugin(plugin_dir)
            _emit(result, as_json=as_json)
            return 0 if result.get("ok") else 1

        runner = _build_runner(args)

        if cmd == "mission" and subcmd == "run":
            if not args.input.strip() or args.max_cycles < 1 or args.max_steps < 1 or args.max_seconds <= 0:
                _emit(
                    {"error": "Mission input must be non-empty and max_cycles/max_steps/max_seconds must be positive."},
                    as_json=as_json,
                )
                return 2
            strict = False if args.allow_fallback else args.strict_provider
            run = runner.start_mission(
                args.input,
                mode=args.mode,
                engine=args.engine,
                provider=args.provider,
                strict_provider=strict,
                autonomy=args.autonomy,
                max_cycles=args.max_cycles,
                max_steps=args.max_steps,
                max_seconds=args.max_seconds,
            )
            payload = run.model_dump(mode="json")
            steps = runner.db.list_steps(run.run_id)
            payload["steps"] = [s.model_dump(mode="json") for s in steps]
            payload["artifacts"] = [a.model_dump(mode="json") for a in runner.db.list_artifacts(run_id=run.run_id)]
            payload["tool_executions"] = [t for s in steps for t in s.tool_executions]
            payload["citations"] = [c for s in steps for c in s.citations]
            for ev in runner.events.replay(run.run_id):
                if ev.event_type == "plan.created":
                    payload["plan"] = ev.payload
                    for pk in ("questions", "assumptions", "dag", "critical_path", "expected_approvals", "recommended_agents"):
                        if pk in ev.payload:
                            payload[pk] = ev.payload[pk]
                    break
            _emit(payload, as_json=as_json)
            if run.status == "budget_exceeded":
                return 4
            if run.status == "awaiting_approval":
                return 5
            if run.status == "failed":
                return 1
            return 0

        if cmd == "run":
            if subcmd == "list":
                runs = runner.db.list_runs(status=args.status)
                _emit([r.model_dump(mode="json") for r in runs], as_json=as_json)
                return 0
            if subcmd == "show":
                rec = runner.db.get_run(args.run_id)
                if rec is None:
                    _emit({"error": f"Run {args.run_id!r} not found."}, as_json=as_json)
                    return 1
                data = rec.model_dump(mode="json")
                steps = runner.db.list_steps(args.run_id)
                data["steps"] = [s.model_dump(mode="json") for s in steps]
                data["artifacts"] = [a.model_dump(mode="json") for a in runner.db.list_artifacts(run_id=args.run_id)]
                data["tool_executions"] = [t for s in steps for t in s.tool_executions]
                data["citations"] = [c for s in steps for c in s.citations]
                for ev in runner.events.replay(args.run_id):
                    if ev.event_type == "plan.created":
                        data["plan"] = ev.payload
                        for pk in ("questions", "assumptions", "dag", "critical_path", "expected_approvals", "recommended_agents"):
                            if pk in ev.payload:
                                data[pk] = ev.payload[pk]
                        break
                _emit(data, as_json=as_json)
                return 0
            if subcmd == "events":
                evs = runner.events.replay(args.run_id, after_seq=args.after_seq)
                _emit([e.model_dump(mode="json") for e in evs], as_json=as_json)
                return 0
            if subcmd == "cancel":
                _emit(runner.cancel_run(args.run_id).model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "resume":
                _emit(runner.resume_run(args.run_id).model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "retry":
                _emit(runner.retry_run(args.run_id, from_task_id=args.from_task).model_dump(mode="json"), as_json=as_json)
                return 0

        if cmd == "agent":
            if subcmd == "list":
                _emit([a.model_dump(mode="json") for a in runner.agents.list_agents()], as_json=as_json)
                return 0
            if subcmd == "show":
                _emit(runner.agents.get(args.agent_id).model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "route":
                intake = normalize_intake(args.input)
                scores = runner.agents.route(intake)
                env_dict = {
                    "execution_engine": "local-deterministic",
                    "provider": "none",
                    "model": "deterministic-v1",
                    "is_simulated": False,
                    "fallback_used": False,
                    "fallback_reason": None,
                    "input_language": intake.input_language,
                    "output_language": "en",
                    "translation_mode": intake.translation_mode,
                    "tool_executions": [],
                    "citations": [],
                    "limitations": list(intake.notes),
                }
                _emit(
                    {
                        "intake": intake.model_dump(mode="json"),
                        "scores": [s.model_dump(mode="json") for s in scores],
                        "envelope": env_dict,
                    },
                    as_json=as_json,
                )
                return 0

        if cmd == "approval":
            if subcmd == "list":
                recs = runner.approvals.list_all(status=args.status)
                _emit([r.model_dump(mode="json") for r in recs], as_json=as_json)
                return 0
            if subcmd == "approve":
                rec = runner.approvals.decide(args.approval_id, "approve", note=args.note)
                out_payload = rec.model_dump(mode="json")
                if runner.approvals.verify_payload(rec.approval_id, rec.args_preview, require_approved=True):
                    exec_ctx = RunContext(
                        config=runner.config,
                        db=runner.db,
                        sandbox=runner.sandbox,
                        approvals=runner.approvals,
                        scanner=runner.scanner,
                        autonomy=runner.config.default_autonomy,  # type: ignore[arg-type]
                        run_id=rec.run_id,
                        step_id=rec.step_id,
                        approval_id=rec.approval_id,
                    )
                    exec_res = runner.tools.invoke(rec.agent_id, rec.tool_name, rec.args_preview, exec_ctx)
                    out_payload["execution"] = exec_res.model_dump(mode="json")
                _emit(out_payload, as_json=as_json)
                return 0
            if subcmd == "deny":
                rec = runner.approvals.decide(args.approval_id, "deny", note=args.reason)
                _emit(rec.model_dump(mode="json"), as_json=as_json)
                return 0

        if cmd == "artifact":
            if subcmd == "list":
                arts = runner.db.list_artifacts(run_id=args.run_id)
                _emit([a.model_dump(mode="json") for a in arts], as_json=as_json)
                return 0
            if subcmd == "show":
                art = runner.db.get_artifact(args.artifact_id)
                if art is None:
                    _emit({"error": f"Artifact {args.artifact_id!r} not found."}, as_json=as_json)
                    return 1
                _emit(art.model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "export":
                art = runner.db.get_artifact(args.artifact_id)
                if art is None:
                    _emit({"error": f"Artifact {args.artifact_id!r} not found."}, as_json=as_json)
                    return 1
                raw_out = str(args.out)
                if "\x00" in raw_out:
                    raise SandboxViolationError("Null byte rejected in export path.", reason_code="null_byte")
                cand = Path(raw_out)
                if cand.is_absolute():
                    resolved_out = cand.resolve(strict=False)
                    parts = set(resolved_out.parts)
                    if ".git" in parts or resolved_out.name.startswith(".env") or resolved_out.suffix in {".pem", ".key"}:
                        raise SandboxViolationError("Refusing to export artifact over a protected path.", reason_code="protected_path")
                    out_path = resolved_out
                else:
                    out_path = runner.sandbox.resolve(raw_out, write=True)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(art.content, encoding="utf-8")
                runner.db.append_audit("cli", "artifact.exported", art.artifact_id, {"out": str(out_path)})
                _emit({"exported": str(out_path), "artifact_id": art.artifact_id}, as_json=as_json)
                return 0

        if cmd == "memory":
            if subcmd == "add":
                tags = [t.strip() for t in args.tags.split(",") if t.strip()]
                rec = runner.db.create_memory(args.title, args.content, tags=tags)
                runner.db.append_audit("cli", "memory.created", rec.memory_id, {"title": rec.title})
                _emit(rec.model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "search":
                hits = runner.db.search_memories(args.query)
                _emit([h.model_dump(mode="json") for h in hits], as_json=as_json)
                return 0
            if subcmd == "get":
                rec = runner.db.get_memory(args.memory_id)
                if rec is None:
                    _emit({"error": "Memory not found."}, as_json=as_json)
                    return 1
                _emit(rec.model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "delete":
                deleted = runner.db.delete_memory(args.memory_id)
                if not deleted:
                    _emit({"error": "Memory not found."}, as_json=as_json)
                    return 1
                runner.db.append_audit("cli", "memory.deleted", args.memory_id, {"deleted": deleted})
                _emit({"deleted": deleted}, as_json=as_json)
                return 0

        if cmd == "sop":
            if subcmd == "add":
                tags = [t.strip() for t in args.tags.split(",") if t.strip()]
                rec = runner.db.create_sop(args.title, args.content, tags=tags)
                runner.db.append_audit("cli", "sop.created", rec.sop_id, {"title": rec.title})
                _emit(rec.model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "list":
                _emit([s.model_dump(mode="json") for s in runner.db.list_sops()], as_json=as_json)
                return 0
            if subcmd == "get":
                rec = runner.db.get_sop(args.sop_id)
                if rec is None:
                    _emit({"error": "SOP not found."}, as_json=as_json)
                    return 1
                _emit(rec.model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "update":
                rec = runner.db.update_sop(args.sop_id, content=args.content)
                if rec is None:
                    _emit({"error": "SOP not found."}, as_json=as_json)
                    return 1
                runner.db.append_audit("cli", "sop.updated", rec.sop_id, {"version": rec.version})
                _emit(rec.model_dump(mode="json"), as_json=as_json)
                return 0

        if cmd == "goal":
            if subcmd == "add":
                if not str(args.title).strip():
                    _emit({"error": "Goal title must not be blank."}, as_json=as_json)
                    return 2
                rec = runner.db.create_goal(args.title, description=args.description)
                runner.db.append_audit("cli", "goal.created", rec.goal_id, {"title": rec.title})
                _emit(rec.model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "list":
                _emit([g.model_dump(mode="json") for g in runner.db.list_goals()], as_json=as_json)
                return 0

        if cmd == "task":
            if subcmd == "add":
                if not str(args.title).strip():
                    _emit({"error": "Task title must not be blank."}, as_json=as_json)
                    return 2
                rec = runner.db.create_task(args.title, goal_id=args.goal_id, depends_on=args.dep)
                runner.db.append_audit("cli", "task.created", rec.task_id, {"title": rec.title})
                _emit(rec.model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "update":
                norm_status = "completed" if args.status.strip().lower() == "done" else args.status.strip().lower()
                if norm_status not in {"pending", "ready", "running", "awaiting_approval", "completed", "failed", "blocked", "canceled"}:
                    _emit({"error": f"Invalid task status: {args.status!r}."}, as_json=as_json)
                    return 2
                rec = runner.db.update_task_status(args.task_id, norm_status)
                if rec is None:
                    _emit({"error": "Task not found."}, as_json=as_json)
                    return 1
                runner.db.append_audit("cli", "task.updated", rec.task_id, {"status": rec.status})
                _emit(rec.model_dump(mode="json"), as_json=as_json)
                return 0

        if cmd == "schedule":
            if subcmd == "add":
                if not str(args.title).strip():
                    _emit({"error": "Schedule title must not be blank."}, as_json=as_json)
                    return 2
                due_iso = _validate_iso_timestamp(args.due)
                rec = runner.db.create_schedule(args.title, due_iso)
                runner.db.append_audit("cli", "schedule.created", rec.schedule_id, {"title": rec.title})
                _emit(rec.model_dump(mode="json"), as_json=as_json)
                return 0
            if subcmd == "list":
                _emit([s.model_dump(mode="json") for s in runner.db.list_schedules()], as_json=as_json)
                return 0

        if cmd == "tool" and subcmd == "invoke":
            parsed_args = json.loads(args.args)
            if not isinstance(parsed_args, dict):
                raise ValueError("--args must decode to a JSON object.")
            ctx = RunContext(
                config=runner.config,
                db=runner.db,
                sandbox=runner.sandbox,
                approvals=runner.approvals,
                scanner=runner.scanner,
                autonomy=args.autonomy or runner.config.default_autonomy,  # type: ignore[arg-type]
                approval_id=args.approval_id,
            )
            res = runner.tools.invoke(args.agent, args.tool, parsed_args, ctx)
            _emit(res.model_dump(mode="json"), as_json=as_json)
            if res.status == "awaiting_approval":
                return 5
            if res.status == "denied":
                return 3
            if res.status in {"error", "timeout"}:
                return 1
            return 0

        if cmd == "audit":
            if subcmd == "list":
                if args.limit < 1 or args.limit > 500:
                    _emit({"error": "Audit limit must be between 1 and 500."}, as_json=as_json)
                    return 2
                _emit([a.model_dump(mode="json") for a in runner.db.list_audit_logs(limit=args.limit)], as_json=as_json)
                return 0
            if subcmd == "verify":
                res = runner.db.verify_audit_chain()
                _emit(res.model_dump(mode="json"), as_json=as_json)
                return 0 if res.ok else 3

        if cmd == "settings" and subcmd == "show":
            _emit(runner.config.to_public_dict(), as_json=as_json)
            return 0

        if cmd == "providers" and subcmd == "check":
            _emit(runner.providers.list_status(), as_json=as_json)
            return 0

        _emit({"error": f"Unhandled command: {cmd} {subcmd}"}, as_json=as_json)
        return 2
    except ApprovalNotFoundError as exc:
        _emit({"error": str(exc)}, as_json=as_json)
        return 1
    except (SandboxViolationError, ApprovalError) as exc:
        _emit({"error": str(exc)}, as_json=as_json)
        return 3
    except (ValidationError, sqlite3.IntegrityError) as exc:
        _emit({"error": str(exc)}, as_json=as_json)
        return 2
    except (ProviderError, KeyError, ValueError, json.JSONDecodeError) as exc:
        _emit({"error": str(exc)}, as_json=as_json)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
