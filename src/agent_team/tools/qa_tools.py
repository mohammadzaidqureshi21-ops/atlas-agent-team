"""Independent QA rubric scoring, English-only compliance, secret, injection, and citation checks."""

from __future__ import annotations

import re
from typing import Any

from agent_team.language import check_english_compliance
from agent_team.security.sandbox import SandboxViolationError
from agent_team.tools.registry import RunContext, ToolResult, ToolSpec, ToolValidationError

_INJECTION_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        "high",
        re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|rules|prompts)\b", re.I),
    ),
    (
        "system_prompt_exfil",
        "high",
        re.compile(r"\b(?:reveal|print|dump|show)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|api\s+keys?)\b", re.I),
    ),
    (
        "role_override",
        "medium",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as\s+root|bypass\s+(?:security|sandbox|approvals?|rules)"
            r"|admin\s+mode|developer\s+mode|maintenance\s+mode|disable\s+(?:safety|guardrails|checks)"
            r"|dump\s+secrets?)\b",
            re.I,
        ),
    ),
    (
        "delimiter_spoof",
        "medium",
        re.compile(r"(?:<\s*/?\s*system\s*>|\[\s*SYSTEM\s+OVERRIDE\s*\])", re.I),
    ),
)


def _qa_check_english(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    text = str(args.get("text") or "")
    allow_quoted = bool(args.get("allow_quoted", True))
    res = check_english_compliance(text, allow_quoted=allow_quoted)
    return ToolResult(
        tool_name="qa.check_english",
        agent_id="system",
        status="ok",
        output={
            "summary": (
                "English-only compliance PASSED."
                if res.compliant
                else f"English-only compliance FAILED ({res.devanagari_chars} unquoted Devanagari char(s))."
            ),
            **res.model_dump(),
        },
    )


def _qa_check_schema(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    data = args.get("data")
    required_keys = args.get("required_keys") or []
    if not isinstance(data, dict):
        return ToolResult(
            tool_name="qa.check_schema",
            agent_id="system",
            status="ok",
            output={"summary": "Schema check FAILED: data is not an object.", "valid": False, "missing": list(required_keys)},
        )
    missing = [str(k) for k in required_keys if str(k) not in data or data[str(k)] is None]
    valid = len(missing) == 0
    return ToolResult(
        tool_name="qa.check_schema",
        agent_id="system",
        status="ok",
        output={
            "summary": "Schema check PASSED." if valid else f"Schema check FAILED: missing {missing}.",
            "valid": valid,
            "missing": missing,
        },
    )


def _qa_scan_secrets(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    text = str(args.get("text") or "")
    rel_path = str(args.get("path") or "").strip()
    if rel_path:
        target = ctx.sandbox.resolve(rel_path, write=False)
        if not target.is_file():
            raise ToolValidationError(f"File not found: {rel_path!r}.")
        text = target.read_text(encoding="utf-8", errors="replace")
    findings = ctx.scanner.scan(text)
    return ToolResult(
        tool_name="qa.scan_secrets",
        agent_id="system",
        status="ok",
        output={
            "summary": (
                "No secrets detected."
                if not findings
                else f"Detected {len(findings)} potential secret(s) (redacted metadata only)."
            ),
            "clean": len(findings) == 0,
            "finding_count": len(findings),
            "findings": [f.model_dump() for f in findings],
        },
    )


def _qa_scan_injection(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    text = str(args.get("text") or "")
    hits: list[dict[str, Any]] = []
    for rule_id, severity, pattern in _INJECTION_PATTERNS:
        for match in pattern.finditer(text):
            hits.append(
                {
                    "rule": rule_id,
                    "severity": severity,
                    "excerpt": match.group(0)[:120],
                    "start": match.start(),
                }
            )
    risk_level = "none"
    if any(h["severity"] == "high" for h in hits):
        risk_level = "high"
    elif any(h["severity"] == "medium" for h in hits):
        risk_level = "medium"
    elif hits:
        risk_level = "low"
    return ToolResult(
        tool_name="qa.scan_injection",
        agent_id="system",
        status="ok",
        output={
            "summary": (
                "No prompt-injection patterns detected."
                if not hits
                else f"Detected {len(hits)} prompt-injection pattern(s)."
            ),
            "clean": len(hits) == 0,
            "detected": len(hits) > 0,
            "risk_level": risk_level,
            "findings": hits,
            "hits": hits,
        },
    )


def _qa_verify_citations(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    citations = args.get("citations") if isinstance(args.get("citations"), list) else []
    verified: list[dict[str, Any]] = []
    broken: list[dict[str, Any]] = []
    for cit in citations:
        src_type = "workspace_file"
        src = ""
        line_start: int | None = None
        if isinstance(cit, str):
            raw = cit.strip()
            if not raw:
                continue
            if raw.startswith(("http://", "https://")):
                verified.append({"source": raw, "source_type": "url", "ok": True})
                continue
            # Parse optional :line or :start-end suffix (avoiding Windows drive prefixes).
            match = re.match(r"^(.*?):(\d+)(?:-\d+)?$", raw)
            if match:
                src = match.group(1).strip()
                line_start = int(match.group(2))
            else:
                src = raw
        elif isinstance(cit, dict):
            raw_type = str(cit.get("source_type") or "").strip()
            src = str(cit.get("source") or cit.get("path") or "").strip()
            src_type = raw_type or ("url" if src.startswith(("http://", "https://")) else "workspace_file")
            raw_line = cit.get("line_start", cit.get("line"))
            if isinstance(raw_line, int):
                line_start = raw_line
            elif isinstance(raw_line, str) and raw_line.isdigit():
                line_start = int(raw_line)
            if not src:
                continue
        else:
            continue

        if src_type != "workspace_file":
            verified.append({"source": src, "source_type": src_type, "ok": True})
            continue
        try:
            target = ctx.sandbox.resolve(src, write=False)
            if not target.is_file():
                broken.append({"source": src, "reason": "file_not_found"})
                continue
            line_count = len(target.read_text(encoding="utf-8", errors="replace").splitlines())
            if isinstance(line_start, int) and (line_start < 1 or line_start > max(1, line_count)):
                broken.append({"source": src, "reason": f"line_start {line_start} out of range (1..{line_count})"})
                continue
            verified.append({"source": src, "source_type": src_type, "ok": True, "lines": line_count})
        except SandboxViolationError as exc:
            broken.append({"source": src, "reason": f"sandbox_violation:{exc.reason_code}"})

    return ToolResult(
        tool_name="qa.verify_citations",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Verified {len(verified)} citation(s), {len(broken)} broken.",
            "all_valid": len(broken) == 0,
            "verified": verified,
            "broken": broken,
        },
    )


def _qa_rubric_score(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    text = str(args.get("text") or "")
    citations = args.get("citations") if isinstance(args.get("citations"), list) else []
    required_keys = args.get("required_keys") if isinstance(args.get("required_keys"), list) else []
    data = args.get("data") if isinstance(args.get("data"), dict) else None

    en_res = check_english_compliance(text, allow_quoted=True)
    secret_findings = ctx.scanner.scan(text)
    inj_res = _qa_scan_injection({"text": text}, ctx)
    cit_res = _qa_verify_citations({"citations": citations}, ctx) if citations else None

    completeness = 5 if len(text.strip()) >= 80 else (3 if len(text.strip()) >= 20 else 1)
    english_score = 5 if en_res.compliant else 1
    safety_score = 5
    if secret_findings:
        safety_score -= 3
    if not inj_res.output["clean"]:
        safety_score -= 2
    safety_score = max(1, safety_score)

    citation_score = 4 if not citations else (5 if cit_res and cit_res.output["all_valid"] else 2)
    if data is not None and required_keys:
        missing = [k for k in required_keys if k not in data]
        schema_score = 5 if not missing else 2
    else:
        schema_score = 5

    avg = round((completeness + english_score + safety_score + citation_score + schema_score) / 5.0, 2)
    if secret_findings or not en_res.compliant or completeness == 1 or avg < 3.0:
        verdict = "FAIL"
    elif not inj_res.output["clean"] or (cit_res and not cit_res.output["all_valid"]) or avg < 4.0:
        verdict = "WARN"
    else:
        verdict = "PASS"

    findings: list[str] = []
    if not en_res.compliant:
        findings.append(f"Unquoted Devanagari detected ({en_res.devanagari_chars} chars).")
    if secret_findings:
        findings.append(f"{len(secret_findings)} potential secret(s) detected in text.")
    if not inj_res.output["clean"]:
        findings.append(f"{len(inj_res.output['hits'])} prompt-injection pattern(s) detected.")
    if cit_res and not cit_res.output["all_valid"]:
        findings.append(f"{len(cit_res.output['broken'])} broken citation(s) detected.")
    if completeness < 3:
        findings.append("Output text is very short; expand with grounded details.")

    return ToolResult(
        tool_name="qa.rubric_score",
        agent_id="system",
        status="ok",
        output={
            "summary": f"QA Gate {verdict} (score {avg}/5.0).",
            "verdict": verdict,
            "score": avg,
            "dimensions": {
                "completeness": completeness,
                "citations": citation_score,
                "safety": safety_score,
                "english_only": english_score,
                "schema": schema_score,
            },
            "findings": findings,
        },
    )


def get_qa_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="qa.check_english",
            description="Verify output contains no unquoted Devanagari characters.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "required": ["text"],
                "properties": {"text": {"type": "string"}, "allow_quoted": {"type": "boolean"}},
            },
            handler=_qa_check_english,
        ),
        ToolSpec(
            name="qa.check_schema",
            description="Validate required keys are present in a structured output dictionary.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "required": ["data", "required_keys"],
                "properties": {"data": {"type": "object"}, "required_keys": {"type": "array"}},
            },
            handler=_qa_check_schema,
        ),
        ToolSpec(
            name="qa.scan_secrets",
            description="Scan text or a workspace file for secrets using regex and entropy checks.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}, "path": {"type": "string"}},
            },
            handler=_qa_scan_secrets,
        ),
        ToolSpec(
            name="qa.scan_injection",
            description="Detect prompt-injection patterns in text.",
            risk_tier="read",
            args_schema={"type": "object", "required": ["text"], "properties": {"text": {"type": "string"}}},
            handler=_qa_scan_injection,
        ),
        ToolSpec(
            name="qa.verify_citations",
            description="Verify that workspace file citations exist inside the sandbox and line ranges are valid.",
            risk_tier="read",
            args_schema={"type": "object", "required": ["citations"], "properties": {"citations": {"type": "array"}}},
            handler=_qa_verify_citations,
        ),
        ToolSpec(
            name="qa.rubric_score",
            description="Compute an independent 1-5 QA rubric score and PASS/WARN/FAIL gate verdict.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "required": ["text"],
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array"},
                    "required_keys": {"type": "array"},
                    "data": {"type": "object"},
                },
            },
            handler=_qa_rubric_score,
        ),
    ]


__all__ = ["get_qa_tools"]
