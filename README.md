# Atlas Agent Team

A local-first multi-agent AI team orchestrator that handles coding, research, architecture, data analysis, writing, operations, and QA/security auditing. Accepts **English, Hindi (Devanagari), or Hinglish** requests and **always responds in English**.

## Quick Start (No API Keys Required)

Out of the box, Atlas Agent Team runs in **`local-deterministic`** mode using real local tools, SQLite persistence (WAL + FTS5), and strict honesty envelopes (`is_simulated: false`). Zero external packages or API keys are required.

```bash
cd /home/antigravity/agent-team

# List all 8 specialist agents
PYTHONPATH=src python3 -m agent_team --json agent list

# Route a Hindi or English request
PYTHONPATH=src python3 -m agent_team --json agent route --input "मुझे सुरक्षा ऑडिट और कोड समीक्षा करनी है"

# Run a multi-agent team mission
PYTHONPATH=src python3 -m agent_team --json mission run --input "Audit workspace security and summarize" --mode team

# Launch the Web Command Center on http://localhost:8080
PYTHONPATH=src python3 -m agent_team serve --port 8080

# Validate the native Antigravity plugin
python3 scripts/validate_antigravity_plugin.py .agents/plugins/atlas-agent-team

# Run the Stdio MCP server
PYTHONPATH=src python3 -m agent_team mcp
```

## Optional Live LLM Providers (Env Vars Only)

Never paste API keys into chat or UI forms. Set any of these environment variables to enable live generative reasoning:

- `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) — Google Gemini API
- `OPENAI_API_KEY` — OpenAI API
- `ANTHROPIC_API_KEY` — Anthropic Messages API
- `OPENAI_COMPAT_BASE_URL` or `OLLAMA_HOST` (plus optional `OPENAI_COMPAT_API_KEY`) — OpenAI-compatible or local Ollama endpoint

Explicit `--engine live-llm` defaults to strict fail (no silent downgrade). Pass `--allow-fallback` if you want labeled fallback to `local-deterministic`.

## 8 Specialist Agents

1. `chief_of_staff` — Intake, `/grill-me` questions, DAG planning, synthesis
2. `deep_researcher` — Local FTS5 indexing, BM25 retrieval, cited briefs
3. `solutions_architect` — ADRs, interface contracts, Mermaid diagrams
4. `software_engineer` — AST check, git review, diffs, approval-gated apply & tests
5. `data_engineer` — CSV/TSV/JSON/JSONL/SQLite profiling, read-only SQL, SVG charts
6. `comms_writer` — Emails, PRDs, tone presets (local drafting only)
7. `ops_manager` — Goals, tasks, memory, versioned SOPs, record-only schedules
8. `qa_security_auditor` — 1–5 rubric scoring, EN-only check, secret & injection scan

## Verification

```bash
bash scripts/verify_all.sh
```
