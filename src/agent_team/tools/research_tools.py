"""Local document FTS5 indexing, BM25 search, and cited research brief tools."""

from __future__ import annotations

import hashlib
import os
from typing import Any

from agent_team.schemas import Citation
from agent_team.tools.registry import RunContext, ToolResult, ToolSpec, ToolValidationError

_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md", ".txt", ".py", ".js", ".ts", ".jsx", ".tsx", ".json", ".jsonl",
        ".yaml", ".yml", ".toml", ".ini", ".cfg", ".csv", ".tsv", ".sql",
        ".html", ".css", ".sh", ".rst", ".xml",
    }
)
_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", ".mypy_cache", ".ruff_cache", "node_modules", ".atlas", ".venv"}
)
_MAX_INDEX_FILE_BYTES = 524_288


def _chunk_lines(lines: list[str], chunk_size: int = 30, overlap: int = 5) -> list[dict[str, Any]]:
    if not lines:
        return []
    chunks: list[dict[str, Any]] = []
    step = max(1, chunk_size - overlap)
    idx = 0
    while idx < len(lines):
        end = min(len(lines), idx + chunk_size)
        body = "\n".join(lines[idx:end]).strip()
        if body:
            chunks.append({"start_line": idx + 1, "end_line": end, "content": body})
        if end >= len(lines):
            break
        idx += step
    return chunks


def _research_index(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    rel_dir = str(args.get("path") or ".")
    max_files = max(1, min(int(args.get("max_files") or 200), 1000))
    target = ctx.sandbox.resolve(rel_dir, write=False)
    if not target.exists():
        raise ToolValidationError(f"Index path does not exist: {rel_dir!r}.")

    candidates: list[str] = []
    if target.is_file():
        candidates.append(str(target))
    else:
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for fname in sorted(filenames):
                ext = os.path.splitext(fname)[1].lower()
                if ext not in _TEXT_EXTENSIONS:
                    continue
                full = os.path.join(dirpath, fname)
                if not os.path.islink(full):
                    candidates.append(full)
                if len(candidates) >= max_files:
                    break
            if len(candidates) >= max_files:
                break

    indexed_files = 0
    total_chunks = 0
    for full in candidates:
        try:
            if os.path.getsize(full) > _MAX_INDEX_FILE_BYTES:
                continue
            with open(full, "rb") as fh:
                raw = fh.read(_MAX_INDEX_FILE_BYTES)
            if b"\x00" in raw[:4096]:
                continue
            text = raw.decode("utf-8", errors="replace")
        except OSError:
            continue
        rel = os.path.relpath(full, ctx.sandbox.workspace_root).replace(os.sep, "/")
        chunks = _chunk_lines(text.splitlines())
        doc_sha = hashlib.sha256(raw).hexdigest()
        for chunk in chunks:
            chunk["sha256"] = doc_sha
        ctx.db.replace_workspace_chunks(rel, chunks)
        indexed_files += 1
        total_chunks += len(chunks)

    return ToolResult(
        tool_name="research.index",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Indexed {indexed_files} file(s) into {total_chunks} FTS5 chunk(s).",
            "indexed_files": indexed_files,
            "total_chunks": total_chunks,
            "path": rel_dir,
        },
    )


def _research_query(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    query = str(args.get("query") or "").strip()
    if not query:
        raise ToolValidationError("Argument 'query' is required for research.query.")
    limit = max(1, min(int(args.get("limit") or 10), 50))
    prefix = bool(args.get("prefix", False))
    hits = ctx.db.search_workspace_chunks(query, limit=limit, prefix=prefix)
    citations = [
        Citation(
            source_type="workspace_file",
            source=hit.doc_path,
            line_start=hit.start_line,
            line_end=hit.end_line,
            excerpt=hit.snippet[:240],
            sha256=hit.sha256,
        )
        for hit in hits
    ]
    return ToolResult(
        tool_name="research.query",
        agent_id="system",
        status="ok",
        output={
            "summary": f"Found {len(hits)} cited chunk(s) matching {query!r}.",
            "query": query,
            "hits": [h.model_dump() for h in hits],
        },
        citations=citations,
        limitations=(
            ["Local workspace FTS5 index only; no live web search was performed."]
            if hits
            else [
                "No local indexed chunks matched. Run research.index first or broaden query terms. "
                "No live web search was performed."
            ]
        ),
    )


_BRIEF_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "about", "your",
        "our", "are", "was", "were", "have", "has", "will", "would", "could", "should",
        "local", "docs", "document", "documents", "file", "files", "research", "produce",
        "create", "build", "make", "write", "give", "brief", "cited", "citation", "citations",
        "path", "line", "validate", "against", "rubric", "using", "based", "summary",
        "summarize", "review", "check", "analyze", "analysis", "please", "need", "want",
        "all", "any", "not", "but", "you", "can", "how", "what", "which", "when", "where",
    }
)


def _extract_search_terms(topic: str) -> list[str]:
    import re as _re

    tokens = _re.findall(r"[A-Za-z0-9_.\u0900-\u097F-]+", topic)
    terms: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower().strip(".-_")
        if len(low) < 2 or low in _BRIEF_STOPWORDS or low in seen:
            continue
        seen.add(low)
        terms.append(low)
        if len(terms) >= 8:
            break
    return terms


def _research_brief(args: dict[str, Any], ctx: RunContext) -> ToolResult:
    topic = str(args.get("topic") or args.get("query") or "").strip()
    if not topic:
        raise ToolValidationError("Argument 'topic' is required for research.brief.")
    limit = max(1, min(int(args.get("limit") or 8), 25))
    auto_index = bool(args.get("auto_index", True))
    if auto_index:
        _research_index({"path": str(args.get("path") or "."), "max_files": 150}, ctx)

    chunk_hits = ctx.db.search_workspace_chunks(topic, limit=limit)
    if not chunk_hits:
        # Retry with salient terms individually (OR-union ranked by frequency/BM25).
        seen_keys: set[tuple[str, int]] = set()
        collected = []
        for term in _extract_search_terms(topic):
            for hit in ctx.db.search_workspace_chunks(term, limit=4):
                key = (hit.doc_path, hit.chunk_index)
                if key not in seen_keys:
                    seen_keys.add(key)
                    collected.append(hit)
        collected.sort(key=lambda h: h.rank)
        chunk_hits = collected[:limit]

    mem_hits = ctx.db.search_memories(topic, limit=5)
    if not mem_hits:
        seen_mems: set[str] = set()
        collected_m = []
        for term in _extract_search_terms(topic):
            for hit in ctx.db.search_memories(term, limit=3):
                if hit.memory_id not in seen_mems:
                    seen_mems.add(hit.memory_id)
                    collected_m.append(hit)
        collected_m.sort(key=lambda h: h.rank)
        mem_hits = collected_m[:5]

    citations: list[Citation] = []
    evidence_rows: list[str] = []
    for hit in chunk_hits:
        citations.append(
            Citation(
                source_type="workspace_file",
                source=hit.doc_path,
                line_start=hit.start_line,
                line_end=hit.end_line,
                excerpt=hit.snippet[:240],
                sha256=hit.sha256,
            )
        )
        evidence_rows.append(
            f"- `{hit.doc_path}:{hit.start_line}-{hit.end_line}` — {hit.snippet}"
        )
    for mem in mem_hits:
        citations.append(
            Citation(
                source_type="memory",
                source=f"memory:{mem.memory_id}",
                excerpt=mem.snippet[:240],
            )
        )
        evidence_rows.append(f"- Memory `{mem.title}` (`{mem.memory_id}`) — {mem.snippet}")

    markdown_lines = [
        f"# Research Brief: {topic}",
        "",
        "## Verified Local Evidence",
    ]
    if evidence_rows:
        markdown_lines.extend(evidence_rows)
    else:
        markdown_lines.append("- No direct local workspace or memory matches were found.")

    markdown_lines.extend(
        [
            "",
            "## Facts vs. Assumptions",
            f"- **Verified facts:** {len(chunk_hits)} workspace chunk(s) and {len(mem_hits)} memory entry/entries retrieved.",
            "- **Open gaps:** External web sources, vendor pricing, and live API documentation were not fetched offline.",
            "",
            "## Recommended Next Actions",
            "- Connect an approved web search connector or add source documents to the workspace for deeper synthesis.",
        ]
    )

    return ToolResult(
        tool_name="research.brief",
        agent_id="system",
        status="ok",
        output={
            "summary": (
                f"Prepared cited brief for '{topic}' using {len(chunk_hits)} workspace chunk(s) "
                f"and {len(mem_hits)} memory hit(s)."
            ),
            "topic": topic,
            "markdown": "\n".join(markdown_lines),
            "workspace_hits": len(chunk_hits),
            "memory_hits": len(mem_hits),
        },
        citations=citations,
        limitations=[
            "Grounded strictly in local workspace files and SQLite memory; live web search is not enabled."
        ],
    )


def get_research_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="research.index",
            description="Index workspace text documents into SQLite FTS5 chunks for citation search.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}, "max_files": {"type": "integer"}},
            },
            handler=_research_index,
        ),
        ToolSpec(
            name="research.query",
            description="Query indexed workspace chunks using BM25 FTS5 search with path:line citations.",
            risk_tier="read",
            args_schema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "prefix": {"type": "boolean"},
                },
            },
            handler=_research_query,
        ),
        ToolSpec(
            name="research.brief",
            description="Compile a cited research brief separating verified local facts from gaps.",
            risk_tier="analyze",
            args_schema={
                "type": "object",
                "required": ["topic"],
                "properties": {
                    "topic": {"type": "string"},
                    "path": {"type": "string"},
                    "limit": {"type": "integer"},
                    "auto_index": {"type": "boolean"},
                },
            },
            handler=_research_brief,
        ),
    ]


__all__ = ["get_research_tools"]
