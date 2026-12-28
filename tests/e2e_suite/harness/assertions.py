"""Domain-level opaque-box assertions for envelopes, language, security, SVG, Mermaid, and audit chains."""

from __future__ import annotations

from pathlib import Path
import re
import sqlite3
from typing import Any
from urllib.parse import quote
import xml.etree.ElementTree as ET

VALID_ENGINES: tuple[str, ...] = ("local-deterministic", "live-llm")
VALID_PROVIDERS: tuple[str, ...] = (
    "none",
    "gemini",
    "openai",
    "anthropic",
    "openai-compatible",
)
VALID_INPUT_LANGS: tuple[str, ...] = ("en", "hi-deva", "hi-roman", "mixed")
VALID_TRANSLATION_MODES: tuple[str, ...] = (
    "none",
    "lexical-intent-extraction",
    "live-llm-idiomatic",
)

REQUIRED_ENVELOPE_FIELDS: tuple[str, ...] = (
    "execution_engine",
    "provider",
    "model",
    "is_simulated",
    "fallback_used",
    "fallback_reason",
    "input_language",
    "output_language",
    "translation_mode",
    "tool_executions",
    "citations",
    "limitations",
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F\uA8E0-\uA8FF]")
_FENCED_BLOCK_RE = re.compile(r"(```|~~~).*?\1", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"(`+)(?!`)(?:(?!\1).)+?\1", re.DOTALL)
_BLOCKQUOTE_LINE_RE = re.compile(r"^[ \t]*>.*$", re.MULTILINE)
_DOUBLE_QUOTED_RE = re.compile(r'"(?:\\.|[^"\\])*"|\u201c[^\u201d]*\u201d')

_SVG_PRIMITIVES = {
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "path",
    "text",
}
_SVG_FORBIDDEN_TAGS = {"script", "foreignobject", "iframe", "object", "embed"}
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_GENESIS_PREV_HASHES = {"", "0" * 64, "GENESIS"}

_MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MERMAID_HEADERS = (
    "flowchart",
    "graph",
    "sequenceDiagram",
    "stateDiagram-v2",
    "stateDiagram",
    "classDiagram",
    "erDiagram",
    "xychart-beta",
    "gantt",
    "pie",
    "mindmap",
    "timeline",
    "gitGraph",
    "journey",
    "quadrantChart",
    "requirementDiagram",
    "C4Context",
    "C4Container",
    "C4Component",
    "C4Dynamic",
    "C4Deployment",
)

_XSS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (".innerHTML", re.compile(r"\.\s*innerHTML\b")),
    (".outerHTML", re.compile(r"\.\s*outerHTML\b")),
    ("document.write", re.compile(r"\bdocument\s*\.\s*write(?:ln)?\s*\(")),
    ("insertAdjacentHTML", re.compile(r"\binsertAdjacentHTML\s*\(")),
    ("eval()", re.compile(r"(?<![.\w$])eval\s*\(")),
    ("new Function", re.compile(r"\bnew\s+Function\s*\(")),
    (
        "inline event handler",
        re.compile(r"<[a-zA-Z][^>]*?(?<![a-zA-Z0-9_-])on[a-zA-Z]{2,}\s*=", re.DOTALL),
    ),
    (
        "javascript: URL attribute",
        re.compile(r"""(?:href|src|action)\s*=\s*['"]?\s*javascript:""", re.IGNORECASE),
    ),
)


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def extract_envelope(payload: dict[str, Any]) -> dict[str, Any]:
    """Locate ``ExecutionEnvelope`` inside ``payload['envelope']`` or at top-level."""
    if not isinstance(payload, dict):
        raise AssertionError(
            f"Expected dict payload containing ExecutionEnvelope, got {type(payload).__name__}"
        )
    nested = payload.get("envelope")
    if isinstance(nested, dict) and any(k in nested for k in REQUIRED_ENVELOPE_FIELDS):
        return nested
    if any(k in payload for k in REQUIRED_ENVELOPE_FIELDS):
        return payload
    raise AssertionError(
        f"ExecutionEnvelope missing from both top-level and 'envelope' key; keys={sorted(payload.keys())}"
    )


def assert_execution_envelope(
    payload: dict[str, Any],
    *,
    expected_engine: str | None = None,
    expected_provider: str | None = None,
    expected_input_lang: str | None = None,
    expected_fallback_used: bool | None = None,
    expected_translation_mode: str | None = None,
) -> dict[str, Any]:
    """Strictly validate all 12 ``ExecutionEnvelope`` fields defined in PROJECT.md."""
    env = extract_envelope(payload)
    missing = [k for k in REQUIRED_ENVELOPE_FIELDS if k not in env]
    if missing:
        raise AssertionError(f"ExecutionEnvelope missing required fields: {missing}")

    if env["execution_engine"] not in VALID_ENGINES:
        raise AssertionError(f"Invalid execution_engine: {env['execution_engine']!r}")
    if env["provider"] not in VALID_PROVIDERS:
        raise AssertionError(f"Invalid provider: {env['provider']!r}")
    if not isinstance(env["model"], str):
        raise AssertionError(f"model must be str, got {type(env['model']).__name__}")
    if type(env["is_simulated"]) is not bool or env["is_simulated"] is not False:
        raise AssertionError(f"is_simulated must be literal bool False, got {env['is_simulated']!r}")
    if type(env["fallback_used"]) is not bool:
        raise AssertionError(f"fallback_used must be bool, got {env['fallback_used']!r}")
    if env["fallback_reason"] is not None and not isinstance(env["fallback_reason"], str):
        raise AssertionError(
            f"fallback_reason must be str or None, got {type(env['fallback_reason']).__name__}"
        )
    if env["fallback_used"] is True and not (env["fallback_reason"] or "").strip():
        raise AssertionError("fallback_used is True but fallback_reason is empty/None")
    if env["input_language"] not in VALID_INPUT_LANGS:
        raise AssertionError(f"Invalid input_language: {env['input_language']!r}")
    if env["output_language"] != "en":
        raise AssertionError(f"output_language must be strictly 'en', got {env['output_language']!r}")
    if env["translation_mode"] not in VALID_TRANSLATION_MODES:
        raise AssertionError(f"Invalid translation_mode: {env['translation_mode']!r}")
    for list_field in ("tool_executions", "citations", "limitations"):
        if not isinstance(env[list_field], list):
            raise AssertionError(
                f"{list_field} must be list, got {type(env[list_field]).__name__}"
            )

    if expected_engine is not None and env["execution_engine"] != expected_engine:
        raise AssertionError(
            f"Expected execution_engine={expected_engine!r}, got {env['execution_engine']!r}"
        )
    if expected_provider is not None and env["provider"] != expected_provider:
        raise AssertionError(
            f"Expected provider={expected_provider!r}, got {env['provider']!r}"
        )
    if expected_input_lang is not None and env["input_language"] != expected_input_lang:
        raise AssertionError(
            f"Expected input_language={expected_input_lang!r}, got {env['input_language']!r}"
        )
    if expected_fallback_used is not None and env["fallback_used"] is not expected_fallback_used:
        raise AssertionError(
            f"Expected fallback_used={expected_fallback_used!r}, got {env['fallback_used']!r}"
        )
    if expected_translation_mode is not None and env["translation_mode"] != expected_translation_mode:
        raise AssertionError(
            f"Expected translation_mode={expected_translation_mode!r}, "
            f"got {env['translation_mode']!r}"
        )
    return env


def count_unquoted_devanagari(text: str, allow_quoted: bool = True) -> list[str]:
    """Return Devanagari characters remaining after optionally stripping quoted spans."""
    cleaned = text
    if allow_quoted:
        cleaned = _FENCED_BLOCK_RE.sub(" ", cleaned)
        cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
        cleaned = _BLOCKQUOTE_LINE_RE.sub(" ", cleaned)
        cleaned = _DOUBLE_QUOTED_RE.sub(" ", cleaned)
    return _DEVANAGARI_RE.findall(cleaned)


def assert_english_only(text: str, allow_quoted: bool = True) -> None:
    """Fail if unquoted Devanagari characters leak into user-facing output."""
    offenders = count_unquoted_devanagari(text, allow_quoted=allow_quoted)
    if offenders:
        sample = "".join(offenders[:20])
        raise AssertionError(
            f"Found {len(offenders)} unquoted Devanagari character(s); sample={sample!r}"
        )


def assert_no_secrets_leaked(text: str, raw_secrets: list[str]) -> None:
    """Fail without printing the full secret if any raw secret appears in ``text``."""
    for secret in raw_secrets:
        if not secret:
            continue
        if secret in text:
            hint = secret[:4] + "..." if len(secret) > 6 else "***"
            raise AssertionError(
                f"Raw secret leaked in output (prefix={hint!r}, length={len(secret)})"
            )


def assert_valid_svg(svg_text: str) -> None:
    """Validate well-formed SVG with real graphic primitives and zero active XSS vectors."""
    stripped = svg_text.strip()
    if not stripped:
        raise AssertionError("SVG content is empty")
    lower_head = stripped.lower()
    if "<!doctype" in lower_head or "<!entity" in lower_head:
        raise AssertionError("SVG must not contain DOCTYPE or ENTITY declarations")
    try:
        root = ET.fromstring(stripped)
    except ET.ParseError as exc:
        raise AssertionError(f"Malformed SVG XML: {exc}") from exc

    if _local_tag(root.tag) != "svg":
        raise AssertionError(f"Root XML element must be <svg>, got <{root.tag}>")

    primitive_count = 0
    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag in _SVG_FORBIDDEN_TAGS:
            raise AssertionError(f"Forbidden active element <{tag}> found in SVG")
        if tag in _SVG_PRIMITIVES:
            primitive_count += 1
        for attr_name, attr_val in elem.attrib.items():
            local_attr = _local_tag(attr_name)
            if local_attr.startswith("on"):
                raise AssertionError(f"Forbidden inline handler attribute {attr_name!r} in SVG")
            compact = re.sub(r"[\s\x00-\x1f]+", "", attr_val).lower()
            if "javascript:" in compact or "vbscript:" in compact or "data:text/html" in compact:
                raise AssertionError(
                    f"Forbidden active URI in SVG attribute {attr_name!r}"
                )

    if primitive_count == 0:
        raise AssertionError("SVG contains zero graphical primitive elements")


def assert_valid_mermaid(text: str) -> None:
    """Validate that ``text`` contains a supported Mermaid diagram header and body lines."""
    match = _MERMAID_BLOCK_RE.search(text)
    diagram = match.group(1) if match else text
    meaningful = [
        line.strip()
        for line in diagram.replace("\r\n", "\n").split("\n")
        if line.strip() and not line.strip().startswith("%%")
    ]
    if not meaningful:
        raise AssertionError("Mermaid diagram is empty")

    header = meaningful[0]
    first_token = header.split()[0]
    if first_token not in _MERMAID_HEADERS:
        raise AssertionError(
            f"Unsupported Mermaid diagram header {header!r}; expected one of {_MERMAID_HEADERS}"
        )
    if len(meaningful) < 2:
        raise AssertionError(f"Mermaid diagram header {header!r} has no body statements")


def verify_sqlite_audit_chain(db_path: Path) -> tuple[bool, int, str]:
    """Open SQLite read-only and verify ``audit_logs`` SHA-256 ``prev_hash``/``row_hash`` chain."""
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        return False, 0, f"SQLite database not found: {resolved}"

    uri = f"file:{quote(str(resolved))}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True)
        conn.execute("PRAGMA query_only=ON")
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='audit_logs'"
        ).fetchone()
        if tbl is None:
            return False, 0, "Table 'audit_logs' not found in database"

        cols = {row[1] for row in conn.execute("PRAGMA table_info(audit_logs)").fetchall()}
        if "prev_hash" not in cols or "row_hash" not in cols:
            return False, 0, f"audit_logs missing prev_hash/row_hash columns (found {sorted(cols)})"

        order_col = "seq" if "seq" in cols else ("id" if "id" in cols else "rowid")
        rows = conn.execute(
            f"SELECT prev_hash, row_hash FROM audit_logs ORDER BY {order_col} ASC"
        ).fetchall()
        expected_prev: str | None = None
        seen_hashes: set[str] = set()
        for idx, (prev_hash, row_hash) in enumerate(rows):
            if not isinstance(row_hash, str) or not _HEX64_RE.match(row_hash):
                return (
                    False,
                    len(rows),
                    f"Row {idx} has invalid SHA-256 row_hash: {row_hash!r}",
                )
            if row_hash in seen_hashes:
                return False, len(rows), f"Row {idx} reuses duplicate row_hash: {row_hash!r}"
            if idx == 0:
                norm_prev = "" if prev_hash is None else str(prev_hash)
                if norm_prev not in _VALID_GENESIS_PREV_HASHES:
                    return (
                        False,
                        len(rows),
                        f"Genesis row 0 has unexpected prev_hash: {prev_hash!r}",
                    )
            else:
                if prev_hash != expected_prev:
                    return (
                        False,
                        len(rows),
                        f"Broken hash chain at row {idx}: prev_hash={prev_hash!r} != {expected_prev!r}",
                    )
            seen_hashes.add(row_hash)
            expected_prev = row_hash
        return True, len(rows), "OK"
    except sqlite3.Error as exc:
        return False, 0, f"SQLite verification error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def assert_no_xss_sinks(html_or_js: str) -> None:
    """Reject dangerous DOM injection, dynamic code execution, and inline handler sinks."""
    findings: list[str] = []
    for label, pattern in _XSS_PATTERNS:
        match = pattern.search(html_or_js)
        if match:
            snippet = match.group(0).replace("\n", " ")[:60]
            findings.append(f"{label} ({snippet!r})")
    if findings:
        raise AssertionError(f"Detected forbidden XSS sink(s): {', '.join(findings)}")


def find_keys_recursive(obj: Any, target_keys: tuple[str, ...]) -> list[tuple[str, Any]]:
    """Collect ``(key, value)`` pairs matching ``target_keys`` across nested dicts/lists."""
    target_set = set(target_keys)
    results: list[tuple[str, Any]] = []
    seen_containers: set[int] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            obj_id = id(node)
            if obj_id in seen_containers:
                return
            seen_containers.add(obj_id)
            for key, value in node.items():
                if key in target_set:
                    results.append((key, value))
                _walk(value)
        elif isinstance(node, list):
            obj_id = id(node)
            if obj_id in seen_containers:
                return
            seen_containers.add(obj_id)
            for item in node:
                _walk(item)

    _walk(obj)
    return results
