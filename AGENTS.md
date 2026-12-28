# Atlas Agent Team Repository Guide

- **Mandatory language rule:** Always reply in clear, concise **English** even when requests arrive in Hindi (Devanagari) or Hinglish.
- **No API key required locally:** Default `local-deterministic` mode runs real local tools and SQLite workflows with zero external API keys. Optional live LLM keys (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_COMPAT_BASE_URL`, `OLLAMA_HOST`) are read exclusively from environment variables.
- **Verification commands:**
  - Unit & security: `PYTHONPATH=src python3 -m unittest discover -s tests/unit -v && PYTHONPATH=src python3 -m unittest discover -s tests/security -v`
  - Plugin validation: `python3 scripts/validate_antigravity_plugin.py .agents/plugins/atlas-agent-team`
  - CLI smoke: `PYTHONPATH=src python3 -m agent_team --json agent list`
- **Safety invariants:** Workspace path jail, secret redaction before DB writes, read-only SQLite URIs, `shell=False` subprocesses, hash-chained `audit_logs`, and strict `ExecutionEnvelope` (`is_simulated=False`).
