"""Reference example for invoking Atlas Agent Team inside an Antigravity workflow script."""

from __future__ import annotations

from agent_team.config import AppConfig
from agent_team.engine.runner import Runner


def run_example(workspace_dir: str = ".") -> dict[str, object]:
    cfg = AppConfig.from_env(workspace_dir=workspace_dir)
    runner = Runner(cfg)
    run = runner.start_mission(
        "Review this workspace, check security hygiene, and prepare an English summary.",
        mode="team",
        engine="auto",
    )
    return {"run_id": run.run_id, "status": run.status, "summary": run.summary}


if __name__ == "__main__":
    print(run_example())
