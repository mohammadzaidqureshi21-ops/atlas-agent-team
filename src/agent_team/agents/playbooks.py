"""Specialist execution playbooks connecting real tools, dual-mode providers, and EN checks."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent_team.agents.specs import AgentSpec
from agent_team.language import IntakeBrief, enforce_english_output
from agent_team.providers.base import ProviderRequest, ProviderSelection
from agent_team.schemas import Citation, ToolExecutionRecord
from agent_team.tools.registry import RunContext, ToolRegistry, ToolResult


class StepOutput(BaseModel):
    """Structured output returned by executing one specialist task node."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str
    task_id: str
    title: str
    summary: str
    markdown: str
    status: str = "completed"  # completed | awaiting_approval | failed
    approval_id: str | None = None
    tool_executions: list[ToolExecutionRecord] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    tokens_used: int = 0
    duration_ms: int = 0
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


def _run_tool(
    reg: ToolRegistry,
    agent_id: str,
    tool_name: str,
    args: dict[str, Any],
    ctx: RunContext,
    records: list[ToolExecutionRecord],
    citations: list[Citation],
    limitations: list[str],
) -> ToolResult:
    res = reg.invoke(agent_id, tool_name, args, ctx)
    preview = args
    if tool_name in {"qa.scan_injection", "qa.scan_secrets", "qa.rubric_score"} and "text" in args:
        text_val = str(args.get("text") or "")
        preview = {k: v for k, v in args.items() if k != "text"}
        preview["text_length"] = len(text_val)
    records.append(res.to_execution_record(args_preview=preview))
    citations.extend(res.citations)
    limitations.extend(res.limitations)
    return res


class PlaybookEngine:
    """Executes specialist task playbooks authentically using tools and active provider."""

    def execute_task(
        self,
        agent_spec: AgentSpec,
        *,
        task_id: str,
        title: str,
        description: str,
        intake: IntakeBrief,
        upstream_outputs: list[StepOutput],
        provider_selection: ProviderSelection,
        tool_registry: ToolRegistry,
        run_ctx: RunContext,
    ) -> StepOutput:
        started = time.monotonic()
        tool_records: list[ToolExecutionRecord] = []
        citations: list[Citation] = []
        limitations: list[str] = []
        artifacts: list[dict[str, Any]] = []
        topic = (intake.normalized_text or intake.original_text).strip() or title
        sections: list[str] = [f"## {agent_spec.display_name}: {title}", ""]
        tokens_used = 0

        if agent_spec.agent_id == "chief_of_staff":
            digest = _run_tool(tool_registry, agent_spec.agent_id, "ops.digest", {}, run_ctx, tool_records, citations, limitations)
            listing = _run_tool(tool_registry, agent_spec.agent_id, "fs.list", {"path": ".", "max_entries": 25}, run_ctx, tool_records, citations, limitations)
            entries = listing.output.get("entries") or []
            sections.append(f"**Request Summary (English):** {topic}")
            sections.append(f"**Detected Language:** `{intake.input_language}` | **Intents:** {', '.join(intake.detected_intents)}")
            sections.append(f"**Workspace Entries Seen:** {len(entries)}")
            if upstream_outputs:
                sections.append("\n### Team Synthesis")
                for up in upstream_outputs:
                    sections.append(f"- **{up.agent_id}** ({up.title}): {up.summary}")
            else:
                sections.append(f"\n### Operational Snapshot\n{digest.output.get('markdown', '')}")

        elif agent_spec.agent_id == "deep_researcher":
            brief = _run_tool(
                tool_registry,
                agent_spec.agent_id,
                "research.brief",
                {"topic": topic[:160], "path": ".", "auto_index": True, "limit": 6},
                run_ctx,
                tool_records,
                citations,
                limitations,
            )
            md = str(brief.output.get("markdown") or "")
            sections.append(md)
            artifacts.append(
                {
                    "name": f"research-brief-{task_id}.md",
                    "kind": "markdown",
                    "mime_type": "text/markdown",
                    "content": md,
                }
            )

        elif agent_spec.agent_id == "solutions_architect":
            listing = _run_tool(tool_registry, agent_spec.agent_id, "fs.list", {"path": ".", "max_entries": 30}, run_ctx, tool_records, citations, limitations)
            adr = _run_tool(
                tool_registry,
                agent_spec.agent_id,
                "arch.adr",
                {
                    "title": title,
                    "context": f"User goal: {topic[:240]}. Workspace currently has {len(listing.output.get('entries') or [])} top-level items.",
                    "decision": "Adopt modular components with strict contracts, safety sandbox, and automated verification.",
                },
                run_ctx,
                tool_records,
                citations,
                limitations,
            )
            diag = _run_tool(
                tool_registry,
                agent_spec.agent_id,
                "arch.diagram",
                {"type": "flowchart", "nodes": ["Intake (EN/HI)", "Chief of Staff", "Specialists", "QA Gate", "English Deliverable"]},
                run_ctx,
                tool_records,
                citations,
                limitations,
            )
            md = f"{adr.output.get('markdown', '')}\n\n## Architecture Flow\n\n```mermaid\n{diag.output.get('mermaid', '')}\n```"
            sections.append(md)
            artifacts.append(
                {"name": f"architecture-{task_id}.md", "kind": "markdown", "mime_type": "text/markdown", "content": md}
            )
            artifacts.append(
                {"name": f"diagram-{task_id}.mmd", "kind": "mermaid", "mime_type": "text/plain", "content": str(diag.output.get("mermaid") or "")}
            )

        elif agent_spec.agent_id == "software_engineer":
            listing = _run_tool(tool_registry, agent_spec.agent_id, "fs.list", {"path": ".", "recursive": True, "max_entries": 40}, run_ctx, tool_records, citations, limitations)
            git_res = _run_tool(tool_registry, agent_spec.agent_id, "code.git_inspect", {"include_diff": True}, run_ctx, tool_records, citations, limitations)
            py_files = [e["path"] for e in (listing.output.get("entries") or []) if str(e.get("path", "")).endswith(".py")]
            sections.append(f"**Workspace Snapshot:** {len(listing.output.get('entries') or [])} files scanned ({len(py_files)} Python file(s)).")
            sections.append(f"**Git Status:** {git_res.output.get('summary')}")
            if py_files:
                ast_res = _run_tool(tool_registry, agent_spec.agent_id, "code.ast_check", {"path": py_files[0]}, run_ctx, tool_records, citations, limitations)
                sections.append(f"**AST Check (`{py_files[0]}`):** {ast_res.output.get('summary')}")
            else:
                limitations.append("No Python source files found in workspace to AST-check.")

        elif agent_spec.agent_id == "data_engineer":
            listing = _run_tool(tool_registry, agent_spec.agent_id, "fs.list", {"path": ".", "recursive": True, "max_entries": 50}, run_ctx, tool_records, citations, limitations)
            data_files = [
                e["path"]
                for e in (listing.output.get("entries") or [])
                if str(e.get("path", "")).lower().endswith((".csv", ".tsv", ".json", ".jsonl", ".sqlite", ".db"))
            ]
            if data_files:
                prof = _run_tool(tool_registry, agent_spec.agent_id, "data.profile", {"path": data_files[0]}, run_ctx, tool_records, citations, limitations)
                sections.append(f"**Profiled Dataset (`{data_files[0]}`):** {prof.output.get('summary')}")
                plan = _run_tool(tool_registry, agent_spec.agent_id, "data.transform_plan", {"source": data_files[0], "goal": topic[:140]}, run_ctx, tool_records, citations, limitations)
                sections.append("\n### ETL Plan")
                for st in plan.output.get("steps") or []:
                    sections.append(f"- **{st['stage']}**: {st['action']}")
                prof_data = prof.output.get("profile") or {}
                if "row_count" in prof_data:
                    chart = _run_tool(
                        tool_registry,
                        agent_spec.agent_id,
                        "data.chart_svg",
                        {
                            "title": f"Overview: {data_files[0]}",
                            "labels": ["Rows", "Columns", "Duplicates"],
                            "values": [prof_data.get("row_count", 0), prof_data.get("column_count", 0), prof_data.get("duplicate_rows", 0)],
                        },
                        run_ctx,
                        tool_records,
                        citations,
                        limitations,
                    )
                    svg_str = str(chart.output.get("svg") or "")
                    if svg_str:
                        artifacts.append({"name": f"profile-chart-{task_id}.svg", "kind": "svg", "mime_type": "image/svg+xml", "content": svg_str})
            else:
                plan = _run_tool(tool_registry, agent_spec.agent_id, "data.transform_plan", {"source": "workspace_data.csv", "goal": topic[:140]}, run_ctx, tool_records, citations, limitations)
                sections.append("No CSV/TSV/JSON/SQLite dataset found in workspace; prepared a reusable ETL plan.")
                for st in plan.output.get("steps") or []:
                    sections.append(f"- **{st['stage']}**: {st['action']}")
                limitations.append("No workspace data file found to profile directly.")

        elif agent_spec.agent_id == "comms_writer":
            is_email = any(w in topic.lower() for w in ("email", "mail", "letter", "message"))
            if is_email:
                draft = _run_tool(
                    tool_registry,
                    agent_spec.agent_id,
                    "doc.draft_email",
                    {"subject": title[:80], "body": topic[:400], "tone": "executive"},
                    run_ctx,
                    tool_records,
                    citations,
                    limitations,
                )
            else:
                draft = _run_tool(
                    tool_registry,
                    agent_spec.agent_id,
                    "doc.draft_prd",
                    {"title": title[:80], "problem": topic[:400]},
                    run_ctx,
                    tool_records,
                    citations,
                    limitations,
                )
            md = str(draft.output.get("markdown") or "")
            sections.append(md)
            artifacts.append(
                {"name": f"draft-{task_id}.md", "kind": "markdown", "mime_type": "text/markdown", "content": md}
            )

        elif agent_spec.agent_id == "ops_manager":
            digest = _run_tool(tool_registry, agent_spec.agent_id, "ops.digest", {}, run_ctx, tool_records, citations, limitations)
            mems = _run_tool(tool_registry, agent_spec.agent_id, "memory.search", {"query": topic[:80] or "project", "limit": 5}, run_ctx, tool_records, citations, limitations)
            sections.append(str(digest.output.get("markdown") or ""))
            sections.append(f"\n**Related Memories Found:** {len(mems.output.get('hits') or [])}")

        elif agent_spec.agent_id == "qa_security_auditor":
            combined_text = "\n\n".join(up.markdown for up in upstream_outputs) or topic
            combined_citations = [c.model_dump() for up in upstream_outputs for c in up.citations]
            rubric = _run_tool(
                tool_registry,
                agent_spec.agent_id,
                "qa.rubric_score",
                {"text": combined_text, "citations": combined_citations},
                run_ctx,
                tool_records,
                citations,
                limitations,
            )
            inj = _run_tool(tool_registry, agent_spec.agent_id, "qa.scan_injection", {"text": intake.original_text}, run_ctx, tool_records, citations, limitations)
            sec = _run_tool(tool_registry, agent_spec.agent_id, "qa.scan_secrets", {"text": combined_text}, run_ctx, tool_records, citations, limitations)
            sections.append(f"**QA Verdict:** `{rubric.output.get('verdict')}` (Score: `{rubric.output.get('score')}/5.0`)")
            sections.append(f"**Secret Scan:** {sec.output.get('summary')}")
            sections.append(f"**Prompt-Injection Scan:** {inj.output.get('summary')}")
            for finding in rubric.output.get("findings") or []:
                sections.append(f"- Finding: {finding}")

        # Live LLM tool-calling loop + synthesis (only when a live provider is selected).
        if provider_selection.execution_engine == "live-llm":
            from agent_team.providers.base import ToolDefinition

            safe_tool_defs = [
                ToolDefinition(name=spec.name, description=spec.description, parameters=spec.args_schema)
                for spec in tool_registry.list_specs()
                if spec.risk_tier == "read" and tool_registry.is_allowed(agent_spec.agent_id, spec.name)
            ]
            prompt_body = (
                f"Task: {title}\nDescription: {description}\n"
                f"Normalized Request: {topic}\n\n"
                f"Grounded tool findings:\n" + "\n".join(sections)
            )
            messages: list[dict[str, Any]] = [{"role": "user", "content": prompt_body}]
            final_text = ""
            for _round in range(3):
                resp = provider_selection.provider.complete(
                    ProviderRequest(
                        system_prompt=agent_spec.system_prompt,
                        user_prompt=prompt_body,
                        messages=messages,
                        tools=safe_tool_defs,
                        max_tokens=1024,
                    )
                )
                tokens_used += resp.input_tokens + resp.output_tokens
                if resp.text.strip():
                    final_text = resp.text.strip()
                if not resp.tool_calls:
                    break
                import json as _json

                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.text or "",
                        "tool_calls": [
                            {
                                "id": tc.call_id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": _json.dumps(tc.arguments)},
                            }
                            for tc in resp.tool_calls[:4]
                        ],
                    }
                )
                for tc in resp.tool_calls[:4]:
                    t_res = _run_tool(
                        tool_registry,
                        agent_spec.agent_id,
                        tc.name,
                        tc.arguments,
                        run_ctx,
                        tool_records,
                        citations,
                        limitations,
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.call_id,
                            "name": tc.name,
                            "content": _json.dumps(t_res.output, default=str),
                        }
                    )
            if final_text:
                sections = [f"## {agent_spec.display_name}: {title}", "", final_text]
        else:
            limitations.append(
                "Executed with local-deterministic engine (zero live LLM API call)."
            )

        raw_markdown = "\n".join(sections).strip()
        clean_markdown, en_check = enforce_english_output(
            raw_markdown,
            fallback_summary=f"{agent_spec.display_name} completed '{title}' in English.",
        )
        if not en_check.compliant:
            limitations.append("Non-English characters were omitted to satisfy English-only policy.")

        clean_artifacts: list[dict[str, Any]] = []
        for art in artifacts:
            art_copy = dict(art)
            if str(art_copy.get("kind", "markdown")) in {"markdown", "text", "mermaid"}:
                art_clean, art_chk = enforce_english_output(
                    str(art_copy.get("content") or ""),
                    fallback_summary=f"Artifact '{art_copy.get('name', 'output')}' prepared in English.",
                )
                art_copy["content"] = art_clean
                if not art_chk.compliant:
                    limitations.append("Non-English characters were omitted from an artifact to satisfy English-only policy.")
            clean_artifacts.append(art_copy)

        dedup_limits: list[str] = []
        for lim in limitations:
            if lim not in dedup_limits:
                dedup_limits.append(lim)

        summary_line = clean_markdown.splitlines()[0] if clean_markdown else title
        elapsed_ms = max(0, int((time.monotonic() - started) * 1000))
        return StepOutput(
            agent_id=agent_spec.agent_id,
            task_id=task_id,
            title=title,
            summary=summary_line.lstrip("# ").strip()[:240],
            markdown=clean_markdown,
            status="completed",
            tool_executions=tool_records,
            citations=citations,
            limitations=dedup_limits,
            tokens_used=tokens_used,
            duration_ms=elapsed_ms,
            artifacts=clean_artifacts,
        )


__all__ = ["PlaybookEngine", "StepOutput"]
