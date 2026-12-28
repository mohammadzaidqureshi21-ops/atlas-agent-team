"""Safe template-based document drafting, tone presets, ADRs, and Mermaid diagram tools."""

from __future__ import annotations

from string import Template
from typing import Any

from agent_team.language import enforce_english_output, normalize_intake
from agent_team.tools.registry import RunContext, ToolResult, ToolSpec, ToolValidationError

_TONE_GUIDES: dict[str, dict[str, str]] = {
    "executive": {
        "opener": "Executive Summary:",
        "closer": "Recommended decision: confirm priority and owner to proceed.",
    },
    "technical": {
        "opener": "Technical Overview:",
        "closer": "Next step: review interface contracts, edge cases, and automated test coverage.",
    },
    "friendly": {
        "opener": "Hi team,",
        "closer": "Happy to adjust anything — let me know what works best!",
    },
    "concise": {
        "opener": "Summary:",
        "closer": "Action: confirm next step.",
    },
    "formal": {
        "opener": "Dear Stakeholder,",
        "closer": "Please advise if any amendments are required prior to proceeding.",
    },
}


def _safe_label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ").strip()[:60] or "Node"


def _sanitize_markdown_lines(text: str) -> str:
    return "\n".join(
        enforce_english_output(line, allow_quoted=True)[0] if line.strip() else line
        for line in text.splitlines()
    )


def _doc_render(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    template_str = str(args.get("template") or "# $title\n\n$body\n")
    raw_vals: dict[str, Any] = {}
    for key in ("values", "variables", "context", "vars"):
        cand = args.get(key)
        if isinstance(cand, dict):
            raw_vals = dict(cand)
            break
    for direct_key in ("title", "body", "tone", "summary", "author", "date"):
        if direct_key not in raw_vals and args.get(direct_key) is not None:
            raw_vals[direct_key] = args[direct_key]
    safe_vals = {str(k): str(v) for k, v in raw_vals.items()}
    rendered = _sanitize_markdown_lines(Template(template_str).safe_substitute(safe_vals))
    return ToolResult(
        tool_name="doc.render",
        agent_id="system",
        status="ok",
        output={"summary": f"Rendered template ({len(rendered)} chars).", "markdown": rendered},
    )


def _doc_tone_transform(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    text = str(args.get("text") or args.get("body") or "").strip()
    tone = str(args.get("tone") or "executive").strip().lower()
    if tone not in _TONE_GUIDES:
        raise ToolValidationError(
            f"Unsupported tone {tone!r}. Choose from {sorted(_TONE_GUIDES)}."
        )
    if not text:
        raise ToolValidationError("Argument 'text' is required for doc.tone_transform.")
    guide = _TONE_GUIDES[tone]
    if tone == "concise":
        first_sentence = text.split(". ")[0].strip().rstrip(".")
        transformed = f"{guide['opener']} {first_sentence}. {guide['closer']}"
    else:
        transformed = f"{guide['opener']}\n\n{text}\n\n{guide['closer']}"
    return ToolResult(
        tool_name="doc.tone_transform",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Formatted text using '{tone}' tone preset.",
            "tone": tone,
            "text": transformed,
            "available_tones": sorted(_TONE_GUIDES),
        },
    )


def _doc_draft_email(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    recipient = str(args.get("recipient") or "Team").strip()
    raw_subject = str(args.get("subject") or args.get("title") or "Project Update").strip()
    subject_intake = normalize_intake(raw_subject)
    subject, _ = enforce_english_output(
        subject_intake.normalized_text if subject_intake.input_language != "en" else raw_subject,
        fallback_summary="Project Update",
        allow_quoted=True,
    )
    points = args.get("points") if isinstance(args.get("points"), list) else []
    body_text = str(args.get("body") or "").strip()
    tone = str(args.get("tone") or "executive").strip().lower()
    if tone not in _TONE_GUIDES:
        tone = "executive"

    intake = normalize_intake(body_text or raw_subject)
    bullet_lines = [
        f"- {enforce_english_output(str(p).strip(), allow_quoted=True)[0]}"
        for p in points
        if str(p).strip()
    ]
    if not bullet_lines and intake.normalized_text:
        clean_req, _ = enforce_english_output(intake.normalized_text[:200], allow_quoted=True)
        bullet_lines.append(f"- Key request: {clean_req}")

    draft = _sanitize_markdown_lines(
        "\n".join(
            [
                f"**Subject:** {subject}",
                f"**To:** {recipient}",
                f"**Tone:** {tone}",
                "",
                _TONE_GUIDES[tone]["opener"],
                "",
                *(bullet_lines or ["- Context pending confirmation."]),
                "",
                _TONE_GUIDES[tone]["closer"],
            ]
        )
    )
    notes = ["Local draft only; external email delivery is not configured."]
    if intake.input_language != "en" or subject_intake.input_language != "en":
        notes.append(
            "Input contained Hindi/Hinglish; local lexical extraction drafted English content. "
            "Connect a live LLM provider for idiomatic rewriting."
        )
    return ToolResult(
        tool_name="doc.draft_email",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Drafted English email '{subject}' ({tone} tone).",
            "subject": subject,
            "recipient": recipient,
            "tone": tone,
            "markdown": draft,
        },
        limitations=notes,
    )


def _doc_draft_prd(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    title = str(args.get("title") or "Feature Specification").strip()
    problem = str(args.get("problem") or "Problem statement pending discovery.").strip()
    goals = args.get("goals") if isinstance(args.get("goals"), list) else ["Deliver measurable user value."]
    non_goals = args.get("non_goals") if isinstance(args.get("non_goals"), list) else ["Out-of-scope automation not yet approved."]
    markdown = "\n".join(
        [
            f"# PRD: {title}",
            "",
            "## Problem Statement",
            problem,
            "",
            "## Goals",
            *[f"- {str(g)}" for g in goals],
            "",
            "## Non-Goals",
            *[f"- {str(ng)}" for ng in non_goals],
            "",
            "## Acceptance Criteria",
            "- Core workflow passes automated unit and end-to-end tests.",
            "- Security checks confirm zero secret leakage and least-privilege access.",
            "- All user-facing documentation and responses remain in English.",
            "",
            "## Risks & Open Questions",
            "- Confirm external integration requirements and approval policy.",
        ]
    )
    return ToolResult(
        tool_name="doc.draft_prd",
        agent_id="system",
        status="ok",
        output={"summary": f"Drafted PRD '{title}'.", "title": title, "markdown": markdown},
    )


def _arch_adr(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    title = str(args.get("title") or "Architecture Decision").strip()
    context = str(args.get("context") or "System requires a maintainable, verifiable design.").strip()
    decision = str(args.get("decision") or "Adopt modular local-first architecture with clear contracts.").strip()
    options = args.get("options") if isinstance(args.get("options"), list) else [
        "Option A: Modular monolith (selected for simplicity and auditability)",
        "Option B: Distributed microservices (deferred until scale requires it)",
    ]
    consequences = args.get("consequences") if isinstance(args.get("consequences"), list) else [
        "Clear test boundaries and zero external operational overhead.",
        "Can evolve individual adapters behind protocol interfaces later.",
    ]
    markdown = "\n".join(
        [
            f"# ADR: {title}",
            "",
            "**Status:** Proposed",
            "",
            "## Context",
            context,
            "",
            "## Options Considered",
            *[f"- {str(o)}" for o in options],
            "",
            "## Decision",
            decision,
            "",
            "## Consequences",
            *[f"- {str(c)}" for c in consequences],
        ]
    )
    return ToolResult(
        tool_name="arch.adr",
        agent_id="system",
        status="ok",
        output={"summary": f"Generated ADR '{title}'.", "title": title, "markdown": markdown},
    )


def _arch_diagram(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    diagram_type = str(args.get("type") or "flowchart").strip().lower()
    raw_nodes = args.get("nodes") if isinstance(args.get("nodes"), list) else args.get("components")
    nodes = raw_nodes if isinstance(raw_nodes, list) and raw_nodes else [
        "User Request", "Chief of Staff", "Specialist Agents", "QA Gate", "English Output"
    ]
    raw_edges = args.get("edges") if isinstance(args.get("edges"), list) else None
    lines: list[str]
    if diagram_type == "sequence":
        participants = [_safe_label(str(n)) for n in nodes[:40]]
        lines = ["sequenceDiagram"]
        for i, p in enumerate(participants):
            lines.append(f'    participant P{i} as "{p}"')
        for i in range(len(participants) - 1):
            lines.append(f"    P{i}->>P{i + 1}: handoff")
    else:
        labels = [_safe_label(str(n)) for n in nodes[:100]]
        id_by_label = {lbl: f"N{i}" for i, lbl in enumerate(labels)}
        lines = ["flowchart TD"]
        for i, lbl in enumerate(labels):
            lines.append(f'    N{i}["{lbl}"]')
        if raw_edges:
            for item in raw_edges[:250]:
                if isinstance(item, dict):
                    src_raw = item.get("from") or item.get("src") or item.get("source")
                    dst_raw = item.get("to") or item.get("dst") or item.get("target")
                    lbl_raw = str(item.get("label") or "").replace("|", "/").replace("\n", " ").strip()[:40]
                    if src_raw is None or dst_raw is None:
                        continue
                    src = id_by_label.get(_safe_label(str(src_raw)))
                    dst = id_by_label.get(_safe_label(str(dst_raw)))
                    if src and dst:
                        if lbl_raw:
                            lines.append(f"    {src} -->|{lbl_raw}| {dst}")
                        else:
                            lines.append(f"    {src} --> {dst}")
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    src = id_by_label.get(_safe_label(str(item[0])), "N0")
                    dst = id_by_label.get(_safe_label(str(item[1])), f"N{len(labels) - 1}")
                    lines.append(f"    {src} --> {dst}")
        else:
            for i in range(len(labels) - 1):
                lines.append(f"    N{i} --> N{i + 1}")
    mermaid = "\n".join(lines)
    return ToolResult(
        tool_name="arch.diagram",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Generated Mermaid {diagram_type} diagram ({len(nodes)} node(s)).",
            "type": diagram_type,
            "mermaid": mermaid,
            "diagram": mermaid,
        },
    )


def get_doc_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="doc.render",
            description="Render a safe Markdown/text template using string.Template substitution.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "properties": {"template": {"type": "string"}, "values": {"type": "object"}},
            },
            handler=_doc_render,
        ),
        ToolSpec(
            name="doc.tone_transform",
            description="Format English text into one of 5 tone presets (executive, technical, friendly, concise, formal).",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "required": ["text"],
                "properties": {"text": {"type": "string"}, "tone": {"type": "string"}},
            },
            handler=_doc_tone_transform,
        ),
        ToolSpec(
            name="doc.draft_email",
            description="Draft a structured English email locally without sending externally.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "properties": {
                    "recipient": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                    "points": {"type": "array"},
                    "tone": {"type": "string"},
                },
            },
            handler=_doc_draft_email,
        ),
        ToolSpec(
            name="doc.draft_prd",
            description="Draft a structured Product Requirements Document (PRD) in Markdown.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "problem": {"type": "string"},
                    "goals": {"type": "array"},
                    "non_goals": {"type": "array"},
                },
            },
            handler=_doc_draft_prd,
        ),
        ToolSpec(
            name="arch.adr",
            description="Generate an Architecture Decision Record (ADR) in Markdown.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "context": {"type": "string"},
                    "decision": {"type": "string"},
                    "options": {"type": "array"},
                    "consequences": {"type": "array"},
                },
            },
            handler=_arch_adr,
        ),
        ToolSpec(
            name="arch.diagram",
            description="Generate valid Mermaid flowchart or sequenceDiagram markup with quoted labels.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "properties": {"type": {"type": "string"}, "nodes": {"type": "array"}},
            },
            handler=_arch_diagram,
        ),
        ToolSpec(
            name="lang.normalize",
            description="Detect EN/HI/Hinglish language, normalize Devanagari digits, and extract English intents.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "required": ["text"],
                "properties": {"text": {"type": "string"}},
            },
            handler=_lang_normalize,
        ),
    ]


def _lang_normalize(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    raw = str(args.get("text") or args.get("input") or "")
    brief = normalize_intake(raw)
    return ToolResult(
        tool_name="lang.normalize",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Detected '{brief.input_language}' with intent(s): {', '.join(brief.detected_intents)}.",
            **brief.model_dump(mode="json"),
        },
    )


__all__ = ["get_doc_tools"]
