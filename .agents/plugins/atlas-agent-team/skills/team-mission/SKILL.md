---
name: team-mission
description: Orchestrates multi-agent Atlas Agent Team missions across grill, plan, team, and goal modes. Use when a user requests broad planning, research, coding, data analysis, drafting, or QA work in English, Hindi, or Hinglish.
---

# Atlas Team Mission Playbook

1. Normalize intake (`en`, `hi-deva`, `hi-roman`, `mixed`) while preserving the original prompt.
2. Always respond strictly in **English**.
3. Choose workflow mode:
   - `grill`: Ask prioritized clarifying questions (no writes).
   - `plan`: Build topological DAG blueprint (no writes).
   - `team`: Execute specialists in topological batches + QA gate.
   - `goal`: Loop execute -> QA gate up to `max_cycles` until `PASS`.
4. Invoke via CLI: `PYTHONPATH=src python3 -m agent_team --json mission run --input "<request>" --mode team`.
