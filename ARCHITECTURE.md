# Architecture Overview — Atlas Agent Team

```mermaid
flowchart TD
    UI["Web Command Center / CLI / Stdio MCP"] --> API["FastAPI REST + SSE (/api/v1/*)"]
    API --> Runner["Mission Runner (grill / plan / team / goal)"]
    Runner --> Lang["Intake Normalizer & EN-Only Guard"]
    Runner --> Planner["DAG Planner & Critical Path"]
    Runner --> Agents["8 Specialist Agents + PlaybookEngine"]
    Agents --> Tools["ToolRegistry (Allowlist + Approval Gate + Redaction)"]
    Agents --> Prov["Dual-Mode Providers (local-deterministic / live-llm)"]
    Tools --> Sandbox["PathSandbox & Safe Subprocess Runner"]
    Tools --> DB["SQLite (WAL + FTS5 + Hash-Chained audit_logs)"]
    Runner --> Gate["Independent QA & Security Gate"]
```

## Security & Honesty Guarantees
- **`ExecutionEnvelope`** attached to run/artifact outputs with `is_simulated: false`, exact engine/provider/model, fallback flags, languages, tool records, citations, and limitations.
- **Zero secret storage:** `SecretScanner` redacts API keys, JWTs, PEM keys, URL credentials, and high-entropy tokens before DB persistence.
- **Path Sandbox:** Canonical path resolution prevents traversal, symlink escapes, null bytes, and protected writes (`.git/`, `.env*`, `*.pem`, `*.key`, `.agents/teamwork/`).
- **Tamper-evident audit log:** SHA-256 hash-chained `audit_logs` verifiable via `audit verify` and `GET /api/v1/audit/verify`.
- **Read-only SQL:** `file:<path>?mode=ro` + `PRAGMA query_only=ON` + single-statement SELECT/WITH/EXPLAIN validation.
