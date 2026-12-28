"""Spec validator for the Atlas Agent Team native Antigravity plugin."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _parse_frontmatter(text: str) -> dict[str, str]:
    if not text.startswith("---\n"):
        return {}
    end = text.find("\n---", 4)
    if end == -1:
        return {}
    meta: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip()] = val.strip().strip('"').strip("'")
    return meta


def validate_plugin(plugin_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    if not plugin_dir.is_dir():
        return {"ok": False, "errors": [f"Plugin directory not found: {plugin_dir}"]}

    manifest_path = plugin_dir / "plugin.json"
    if not manifest_path.is_file():
        errors.append("Missing plugin.json")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for key in ("name", "displayName", "version", "description"):
                if not manifest.get(key):
                    errors.append(f"plugin.json missing required field '{key}'")
            if manifest.get("hooks") and manifest["hooks"] != "hooks.json":
                errors.append("hooks.json must sit directly at plugin root ('hooks.json')")
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid plugin.json: {exc}")

    # Rules check.
    rules_file = plugin_dir / "rules" / "AGENTS.md"
    if not rules_file.is_file():
        errors.append("Missing rules/AGENTS.md")
    elif rules_file.stat().st_size >= 24_000:
        errors.append("rules/AGENTS.md exceeds 24,000 byte limit")

    # Root hooks.json check.
    hooks_file = plugin_dir / "hooks.json"
    if not hooks_file.is_file():
        errors.append("Missing root hooks.json")
    else:
        try:
            hooks = json.loads(hooks_file.read_text(encoding="utf-8"))
            if "hooks" not in hooks:
                errors.append("hooks.json missing 'hooks' object")
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid hooks.json: {exc}")
    if (plugin_dir / "hooks" / "hooks.json").exists():
        errors.append("Forbidden nested hooks/hooks.json detected; place at plugin root only")

    # MCP config check (stdio only).
    mcp_file = plugin_dir / "mcp_config.json"
    if not mcp_file.is_file():
        errors.append("Missing mcp_config.json")
    else:
        try:
            mcp = json.loads(mcp_file.read_text(encoding="utf-8"))
            servers = mcp.get("mcpServers") or {}
            if not servers:
                errors.append("mcp_config.json defines no mcpServers")
            for sname, scfg in servers.items():
                if not scfg.get("command"):
                    errors.append(f"MCP server '{sname}' must use stdio command transport")
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid mcp_config.json: {exc}")

    # Skills check (9 expected).
    skills_dir = plugin_dir / "skills"
    skill_files = sorted(skills_dir.glob("*/SKILL.md")) if skills_dir.is_dir() else []
    if len(skill_files) < 9:
        errors.append(f"Expected 9 SKILL.md files, found {len(skill_files)}")
    for sf in skill_files:
        fm = _parse_frontmatter(sf.read_text(encoding="utf-8"))
        name = fm.get("name", "")
        if not _NAME_RE.match(name):
            errors.append(f"Skill {sf.parent.name} has invalid name {name!r}")
        if not fm.get("description"):
            errors.append(f"Skill {sf.parent.name} missing description frontmatter")

    # Agents check (8 expected).
    agents_dir = plugin_dir / "agents"
    agent_files = sorted(agents_dir.glob("*.md")) if agents_dir.is_dir() else []
    if len(agent_files) < 8:
        errors.append(f"Expected 8 agent persona markdown files, found {len(agent_files)}")
    for af in agent_files:
        fm = _parse_frontmatter(af.read_text(encoding="utf-8"))
        for key in ("name", "description"):
            if not fm.get(key):
                errors.append(f"Agent {af.name} missing frontmatter field '{key}'")

    return {
        "ok": len(errors) == 0,
        "plugin_dir": str(plugin_dir),
        "skill_count": len(skill_files),
        "agent_count": len(agent_files),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    target = Path(args[0]) if args else Path(".agents/plugins/atlas-agent-team")
    res = validate_plugin(target)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
