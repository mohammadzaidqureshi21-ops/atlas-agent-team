"""Data profiling, strict read-only SQLite querying, ETL planning, and SVG chart tools."""

from __future__ import annotations

import csv
import html
import io
import json
import math
import re
import sqlite3
import statistics
from collections import Counter
from typing import Any
from urllib.parse import quote

from agent_team.schemas import Citation
from agent_team.tools.registry import RunContext, ToolResult, ToolSpec, ToolValidationError

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|REPLACE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|VACUUM|"
    r"REINDEX|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|LOAD_EXTENSION)\b",
    re.IGNORECASE,
)
_ALLOWED_START_RE = re.compile(r"^\s*(SELECT|WITH|EXPLAIN)\b", re.IGNORECASE)
_SQL_COMMENT_LINE_RE = re.compile(r"--[^\n]*")
_SQL_COMMENT_BLOCK_RE = re.compile(r"/\*[\s\S]*?\*/")
_SQL_STRING_RE = re.compile(r"'(?:''|[^'])*'")


def _strip_sql_literals_and_comments(sql: str) -> str:
    cleaned = _SQL_COMMENT_BLOCK_RE.sub(" ", sql)
    cleaned = _SQL_COMMENT_LINE_RE.sub(" ", cleaned)
    cleaned = _SQL_STRING_RE.sub("''", cleaned)
    return cleaned.strip()


def _validate_ro_sql(sql: str) -> str:
    raw = sql.strip()
    if not raw:
        raise ToolValidationError("SQL query must not be empty.")
    stripped = _strip_sql_literals_and_comments(raw)
    if not stripped:
        raise ToolValidationError("SQL query contains no executable statement.")
    # Reject multiple statements (allow at most one trailing semicolon).
    without_trailing = stripped[:-1].strip() if stripped.endswith(";") else stripped
    if ";" in without_trailing:
        raise ToolValidationError("Only a single read-only SQL statement is allowed.")
    if not _ALLOWED_START_RE.match(without_trailing):
        raise ToolValidationError("Only SELECT, WITH, or EXPLAIN statements are permitted.")
    bad = _FORBIDDEN_SQL_RE.search(without_trailing)
    if bad:
        raise ToolValidationError(
            f"Forbidden SQL keyword {bad.group(1).upper()!r} rejected in read-only mode."
        )
    return raw[:-1].strip() if raw.endswith(";") else raw


def _profile_rows(rows: list[dict[str, Any]], columns: list[str]) -> dict[str, Any]:
    row_count = len(rows)
    seen_rows: set[str] = set()
    duplicates = 0
    for row in rows:
        key = json.dumps(row, sort_keys=True, default=str)
        if key in seen_rows:
            duplicates += 1
        else:
            seen_rows.add(key)

    col_profiles: dict[str, Any] = {}
    for col in columns:
        values = [row.get(col) for row in rows]
        non_null = [v for v in values if v is not None and str(v).strip() != ""]
        null_count = row_count - len(non_null)
        nums: list[float] = []
        for v in non_null:
            try:
                num = float(v)
                if math.isfinite(num):
                    nums.append(num)
            except (TypeError, ValueError):
                pass
        is_numeric = bool(non_null) and len(nums) == len(non_null)
        top_counts = Counter(str(v) for v in non_null).most_common(5)
        info: dict[str, Any] = {
            "inferred_type": "numeric" if is_numeric else "string",
            "null_count": null_count,
            "non_null_count": len(non_null),
            "unique_count": len({str(v) for v in non_null}),
            "top_values": [{"value": val, "count": cnt} for val, cnt in top_counts],
        }
        if is_numeric and nums:
            sorted_nums = sorted(nums)
            q_idx = lambda p: sorted_nums[min(len(sorted_nums) - 1, max(0, int(round(p * (len(sorted_nums) - 1)))))]
            stats_dict = {
                "min": min(sorted_nums),
                "max": max(sorted_nums),
                "mean": round(statistics.fmean(sorted_nums), 4),
                "median": round(statistics.median(sorted_nums), 4),
                "stdev": round(statistics.stdev(sorted_nums), 4) if len(sorted_nums) > 1 else 0.0,
                "q25": q_idx(0.25),
                "q75": q_idx(0.75),
            }
            info["stats"] = stats_dict
            info.update(stats_dict)
        col_profiles[col] = info

    return {
        "row_count": row_count,
        "column_count": len(columns),
        "duplicate_rows": duplicates,
        "columns": col_profiles,
    }


def _data_profile(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    rel_path = str(args.get("path") or "").strip()
    if not rel_path:
        raise ToolValidationError("Argument 'path' is required for data.profile.")
    target = ctx.sandbox.resolve(rel_path, write=False)
    if not target.is_file():
        raise ToolValidationError(f"Data file not found: {rel_path!r}.")

    ext = target.suffix.lower()
    rel = target.relative_to(ctx.sandbox.workspace_root).as_posix()
    citations = [Citation(source_type="workspace_file", source=rel)]

    if ext in {".csv", ".tsv"}:
        delim = "\t" if ext == ".tsv" else ","
        text = target.read_text(encoding="utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(text), delimiter=delim)
        rows = [dict(r) for _, r in zip(range(50_000), reader, strict=False)]
        cols = list(reader.fieldnames or [])
        profile = _profile_rows(rows, cols)
    elif ext == ".json":
        try:
            loaded = json.loads(target.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise ToolValidationError(
                f"Malformed JSON in '{rel}': {exc.msg} (line {exc.lineno}, column {exc.colno})."
            ) from exc
        if isinstance(loaded, list):
            rows = [r if isinstance(r, dict) else {"value": r} for r in loaded[:50_000]]
        elif isinstance(loaded, dict):
            rows = [loaded]
        else:
            rows = [{"value": loaded}]
        cols = sorted({k for r in rows for k in r})
        profile = _profile_rows(rows, cols)
    elif ext == ".jsonl":
        rows = []
        for idx, line in enumerate(target.read_text(encoding="utf-8", errors="replace").splitlines()):
            if idx >= 50_000:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ToolValidationError(
                    f"Malformed JSONL in '{rel}' on line {idx + 1}: {exc.msg} (column {exc.colno})."
                ) from exc
            rows.append(item if isinstance(item, dict) else {"value": item})
        cols = sorted({k for r in rows for k in r})
        profile = _profile_rows(rows, cols)
    elif ext in {".db", ".sqlite", ".sqlite3"}:
        uri = f"file:{quote(str(target))}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        try:
            conn.execute("PRAGMA query_only = ON")
            tables = [
                str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            table_stats: dict[str, Any] = {}
            for tbl in tables[:30]:
                quoted_tbl = '"' + tbl.replace('"', '""') + '"'
                cnt = int(conn.execute(f"SELECT COUNT(*) FROM {quoted_tbl}").fetchone()[0])
                cols_info = [
                    {"name": str(c[1]), "type": str(c[2]), "notnull": bool(c[3]), "pk": bool(c[5])}
                    for c in conn.execute(f"PRAGMA table_info({quoted_tbl})").fetchall()
                ]
                table_stats[tbl] = {"row_count": cnt, "columns": cols_info}
            profile = {"format": "sqlite", "table_count": len(tables), "tables": table_stats}
        finally:
            conn.close()
    else:
        raise ToolValidationError(f"Unsupported data format {ext!r}. Use csv, tsv, json, jsonl, or sqlite.")

    return ToolResult(
        tool_name="data.profile",
        agent_id="system",
        status="ok",
        output={"summary": f"Profiled '{rel}' ({ext.lstrip('.')}).", "path": rel, "profile": profile},
        citations=citations,
    )


def _data_query_sqlite_ro(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    rel_path = str(args.get("path") or "").strip()
    sql = str(args.get("sql") or "")
    max_rows = max(1, min(int(args.get("max_rows") or 100), 1000))
    if not rel_path:
        raise ToolValidationError("Argument 'path' is required for data.query_sqlite_ro.")
    safe_sql = _validate_ro_sql(sql)
    target = ctx.sandbox.resolve(rel_path, write=False)
    if not target.is_file():
        raise ToolValidationError(f"SQLite file not found: {rel_path!r}.")

    uri = f"file:{quote(str(target))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only = ON")
        cur = conn.execute(safe_sql)
        columns = [d[0] for d in (cur.description or [])]
        raw_rows = cur.fetchmany(max_rows + 1)
        truncated = len(raw_rows) > max_rows
        rows = [dict(zip(columns, r, strict=False)) for r in raw_rows[:max_rows]]
    except sqlite3.Error as exc:
        raise ToolValidationError(f"SQLite read-only query error: {exc}") from exc
    finally:
        conn.close()

    rel = target.relative_to(ctx.sandbox.workspace_root).as_posix()
    return ToolResult(
        tool_name="data.query_sqlite_ro",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Read-only query returned {len(rows)} row(s) from '{rel}'.",
            "path": rel,
            "columns": columns,
            "rows": rows,
            "truncated": truncated,
        },
        citations=[Citation(source_type="database", source=rel)],
    )


def _data_transform_plan(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    source = str(args.get("source") or args.get("path") or "dataset.csv").strip()
    goal = str(args.get("goal") or "Clean, validate, and aggregate dataset").strip()
    steps = [
        {"stage": "extract", "action": f"Read '{source}' in read-only mode and record SHA-256 checksum."},
        {"stage": "validate", "action": "Check schema types, null counts, duplicate rows, and range outliers."},
        {"stage": "transform", "action": f"Apply deterministic cleaning and aggregation for: {goal}"},
        {"stage": "load", "action": "Write transformed output via approval-gated patch and verify row counts."},
        {"stage": "audit", "action": "Log transformation summary and re-profile output to confirm quality."},
    ]
    return ToolResult(
        tool_name="data.transform_plan",
        agent_id="system",
        status="ok",
        output={"summary": f"Created 5-stage ETL plan for '{source}'.", "source": source, "steps": steps},
    )


def _data_chart_svg(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    title = str(args.get("title") or "Chart")[:80]
    labels_raw = args.get("labels") or []
    values_raw = args.get("values") or []
    if (not labels_raw or not values_raw) and args.get("path"):
        rel_path = str(args["path"]).strip()
        col = str(args.get("column") or "").strip()
        target = ctx.sandbox.resolve(rel_path, write=False)
        if not target.is_file():
            raise ToolValidationError(f"Data file not found: {rel_path!r}.")
        ext = target.suffix.lower()
        rows: list[dict[str, Any]] = []
        if ext in {".csv", ".tsv"}:
            delim = "\t" if ext == ".tsv" else ","
            reader = csv.DictReader(io.StringIO(target.read_text(encoding="utf-8", errors="replace")), delimiter=delim)
            rows = [dict(r) for _, r in zip(range(10_000), reader, strict=False)]
        elif ext == ".json":
            loaded = json.loads(target.read_text(encoding="utf-8", errors="replace"))
            rows = [r for r in loaded if isinstance(r, dict)] if isinstance(loaded, list) else []
        elif ext == ".jsonl":
            for line in target.read_text(encoding="utf-8", errors="replace").splitlines()[:10_000]:
                if line.strip():
                    item = json.loads(line)
                    if isinstance(item, dict):
                        rows.append(item)
        if not col and rows:
            col = next(iter(rows[0].keys()))
        raw_vals = [r.get(col) for r in rows if r.get(col) is not None and str(r.get(col)).strip() != ""]
        nums: list[float] = []
        for rv in raw_vals:
            try:
                fv = float(rv)
                if math.isfinite(fv):
                    nums.append(fv)
            except (TypeError, ValueError):
                pass
        if nums and len(nums) == len(raw_vals):
            lo, hi = min(nums), max(nums)
            bins = min(6, max(1, len(set(nums))))
            if lo == hi:
                labels_raw, values_raw = [f"{lo:g}"], [float(len(nums))]
            else:
                step = (hi - lo) / bins
                counts = [0] * bins
                for nv in nums:
                    idx = min(bins - 1, int((nv - lo) / step))
                    counts[idx] += 1
                labels_raw = [f"{lo + i * step:.0f}-{lo + (i + 1) * step:.0f}" for i in range(bins)]
                values_raw = [float(c) for c in counts]
        else:
            top = Counter(str(v) for v in raw_vals).most_common(10)
            labels_raw = [k for k, _ in top]
            values_raw = [float(c) for _, c in top]
        if not args.get("title"):
            title = f"{col or 'Values'} ({rel_path})"[:80]
    if not isinstance(labels_raw, list) or not isinstance(values_raw, list) or not labels_raw:
        raise ToolValidationError("Arguments 'labels' and 'values' (or 'path' and 'column') must be provided.")
    count = min(len(labels_raw), len(values_raw), 24)
    pairs = []
    for i in range(count):
        try:
            val = float(values_raw[i])
            if not math.isfinite(val):
                val = 0.0
        except (TypeError, ValueError):
            val = 0.0
        pairs.append((str(labels_raw[i])[:24], max(0.0, val)))

    max_val = max((v for _, v in pairs), default=1.0) or 1.0
    width = 640
    height = 300
    pad_left = 48
    pad_bottom = 52
    pad_top = 44
    chart_w = width - pad_left - 24
    chart_h = height - pad_top - pad_bottom
    bar_slot = chart_w / max(1, len(pairs))
    bar_w = max(8.0, bar_slot * 0.65)

    bars: list[str] = []
    for i, (lbl, val) in enumerate(pairs):
        bh = (val / max_val) * chart_h
        x = pad_left + i * bar_slot + (bar_slot - bar_w) / 2
        y = pad_top + (chart_h - bh)
        esc_lbl = html.escape(lbl)
        esc_val = html.escape(f"{val:g}")
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="#2563eb">'
            f"<title>{esc_lbl}: {esc_val}</title></rect>"
        )
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle" '
            f'font-size="11" fill="currentColor">{esc_val}</text>'
        )
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{height - 28}" text-anchor="middle" '
            f'font-size="11" fill="currentColor">{esc_lbl}</text>'
        )

    safe_title = re.sub(r"\bon([a-z]{3,16})\s*=", r"on-\1=", title, flags=re.IGNORECASE)
    esc_title = html.escape(safe_title)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{esc_title}">'
        f"<title>{esc_title}</title>"
        f'<text x="{width / 2}" y="24" text-anchor="middle" font-size="14" font-weight="600" '
        f'fill="currentColor">{esc_title}</text>'
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + chart_h}" '
        f'stroke="currentColor" stroke-opacity="0.3"/>'
        f'<line x1="{pad_left}" y1="{pad_top + chart_h}" x2="{width - 24}" y2="{pad_top + chart_h}" '
        f'stroke="currentColor" stroke-opacity="0.3"/>'
        + "".join(bars)
        + "</svg>"
    )
    return ToolResult(
        tool_name="data.chart_svg",
        agent_id="system",
        status="ok",
        output={"summary": f"Generated SVG bar chart '{title}' with {len(pairs)} bars.", "svg": svg},
    )


def get_data_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="data.profile",
            description="Profile CSV, TSV, JSON, JSONL, or SQLite files for schema, nulls, dupes, and stats.",
            risk_tier="analyze",
            args_schema={"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}},
            handler=_data_profile,
        ),
        ToolSpec(
            name="data.query_sqlite_ro",
            description="Run a single read-only SELECT/WITH/EXPLAIN SQL query against a SQLite database.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "required": ["path", "sql"],
                "properties": {
                    "path": {"type": "string"},
                    "sql": {"type": "string"},
                    "max_rows": {"type": "integer"},
                },
            },
            handler=_data_query_sqlite_ro,
        ),
        ToolSpec(
            name="data.transform_plan",
            description="Generate a structured 5-stage ETL transformation plan.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "properties": {"source": {"type": "string"}, "goal": {"type": "string"}},
            },
            handler=_data_transform_plan,
        ),
        ToolSpec(
            name="data.chart_svg",
            description="Generate a safe escaped inline SVG bar chart from labels and numeric values.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "required": ["labels", "values"],
                "properties": {
                    "title": {"type": "string"},
                    "labels": {"type": "array"},
                    "values": {"type": "array"},
                },
            },
            handler=_data_chart_svg,
        ),
    ]


__all__ = ["get_data_tools"]
