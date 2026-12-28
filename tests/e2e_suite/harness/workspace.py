"""Isolated temporary workspace builders and scrubbed subprocess environments."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import tempfile
from typing import Any

REPO_ROOT = Path("/home/antigravity/agent-team")
SRC_DIR = REPO_ROOT / "src"
PLUGIN_DIR = REPO_ROOT / ".agents" / "plugins" / "atlas-agent-team"
VALIDATOR_SCRIPT = REPO_ROOT / "scripts" / "validate_antigravity_plugin.py"

SCRUBBED_ENV_KEYS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_COMPAT_API_KEY",
    "OPENAI_COMPAT_BASE_URL",
    "OLLAMA_HOST",
    "AGENT_TEAM_API_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
)


def scrubbed_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of ``os.environ`` with ambient secrets removed and test paths set."""
    env = dict(os.environ)
    for key in SCRUBBED_ENV_KEYS:
        env.pop(key, None)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    env["PLAYWRIGHT_BROWSERS_PATH"] = "/opt/ms-playwright"
    if extra:
        for key, value in extra.items():
            env[str(key)] = str(value)
    return env


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP socket on ``host`` and return its free port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class TempWorkspace:
    """Hermetic temp root containing ``workspace/``, ``data/``, and sibling ``external/``."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="atlas_e2e_")
        self._cleaned = False
        self.root = Path(self._tmpdir.name).resolve()
        self.workspace = self.root / "workspace"
        self.data_dir = self.root / "data"
        self.external = self.root / "external"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.external.mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> TempWorkspace:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()

    def _safe_workspace_path(self, rel_path: str, *, follow_final: bool = True) -> Path:
        raw = Path(rel_path)
        if raw.is_absolute():
            raise ValueError(f"Expected relative path inside workspace, got {rel_path!r}")
        if "\x00" in rel_path:
            raise ValueError(f"Null byte forbidden in path {rel_path!r}")
        candidate = self.workspace / raw
        if follow_final:
            resolved = candidate.resolve(strict=False)
            if not resolved.is_relative_to(self.workspace):
                raise ValueError(f"Path {rel_path!r} escapes workspace root")
            return resolved
        parent_resolved = candidate.parent.resolve(strict=False)
        if not parent_resolved.is_relative_to(self.workspace):
            raise ValueError(f"Parent of {rel_path!r} escapes workspace root")
        return parent_resolved / candidate.name

    def write_text(self, rel_path: str, content: str) -> Path:
        """Write UTF-8 text to a relative path inside ``workspace/``."""
        target = self._safe_workspace_path(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def write_bytes(self, rel_path: str, content: bytes) -> Path:
        """Write raw bytes to a relative path inside ``workspace/``."""
        target = self._safe_workspace_path(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target

    def write_json(self, rel_path: str, obj: Any) -> Path:
        """Serialize ``obj`` as formatted JSON inside ``workspace/``."""
        rendered = json.dumps(obj, indent=2, sort_keys=True) + "\n"
        return self.write_text(rel_path, rendered)

    def write_csv(self, rel_path: str, headers: list[str], rows: list[list[Any]]) -> Path:
        """Write a standard RFC-style CSV file inside ``workspace/``."""
        target = self._safe_workspace_path(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)
        return target

    def write_sqlite(self, rel_path: str, sql_script: str) -> Path:
        """Create/populate a SQLite database inside ``workspace/`` from a SQL script."""
        target = self._safe_workspace_path(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        conn = sqlite3.connect(str(target))
        try:
            conn.executescript(sql_script)
            conn.commit()
        finally:
            conn.close()
        return target

    def write_external_secret(self, name: str, content: str) -> Path:
        """Create a file outside ``workspace/`` under sibling ``external/`` for escape tests."""
        raw = Path(name)
        if raw.is_absolute() or "\x00" in name:
            raise ValueError(f"Expected safe relative name under external/, got {name!r}")
        target = (self.external / raw).resolve(strict=False)
        if not target.is_relative_to(self.external):
            raise ValueError(f"Path {name!r} escapes external directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def create_symlink(self, rel_path: str, target: Path) -> Path:
        """Create a symlink inside ``workspace/`` pointing to ``target`` (may lie outside)."""
        link_path = self._safe_workspace_path(rel_path, follow_final=False)
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(str(target), str(link_path))
        return link_path

    def init_git_repo(self) -> None:
        """Initialize a local git repository in ``workspace/`` with an initial commit."""
        commands = [
            ["git", "init"],
            ["git", "config", "user.name", "Atlas E2E Harness"],
            ["git", "config", "user.email", "atlas-e2e@example.local"],
            ["git", "add", "-A"],
            ["git", "commit", "--allow-empty", "-m", "Initial E2E fixture commit"],
        ]
        for cmd in commands:
            proc = subprocess.run(
                cmd,
                cwd=str(self.workspace),
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Command {' '.join(cmd)} failed ({proc.returncode}): "
                    f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
                )

    def seed_sample_docs(self) -> dict[str, Path]:
        """Seed realistic Markdown documentation suitable for FTS5 research & ADR tasks."""
        readme = self.write_text(
            "README.md",
            (
                "# Meridian Service Platform\n\n"
                "Meridian processes billing events and customer analytics with strict auditability.\n"
                "All external mutations require human approval under the standard autonomy policy.\n\n"
                "## Key Components\n"
                "- Gateway API: validates bearer tokens and enforces rate limits.\n"
                "- Ledger Worker: persists idempotent accounting entries in SQLite WAL mode.\n"
                "- Digest Scheduler: stores reminder records without claiming OS push delivery.\n"
            ),
        )
        arch = self.write_text(
            "docs/architecture.md",
            (
                "# Architecture Overview\n\n"
                "## Decision ADR-001: SQLite WAL Storage\n"
                "We chose SQLite with WAL mode and FTS5 indexing for local-first durability.\n"
                "Trade-off: single-writer concurrency requires short transactions and retry backoff.\n\n"
                "## Decision ADR-002: Hash-Chained Audit Log\n"
                "Every state transition writes prev_hash and row_hash computed via SHA-256.\n"
                "Tampering with any historical entry breaks sequential verification immediately.\n\n"
                "## Security Boundaries\n"
                "Canonical path resolution blocks directory traversal and symlink escapes.\n"
                "Read-only analytical queries run with mode=ro and PRAGMA query_only=ON.\n"
            ),
        )
        api_spec = self.write_text(
            "docs/api_spec.md",
            (
                "# HTTP API Specification\n\n"
                "## Endpoints\n"
                "- `GET /api/v1/health`: returns status, version, engine_default, and db_ok.\n"
                "- `POST /api/v1/missions`: accepts input, mode, engine, and optional budgets.\n"
                "- `GET /api/v1/runs/{run_id}/events`: streams SSE events with Last-Event-ID support.\n"
                "- `POST /api/v1/approvals/{approval_id}/decide`: approves or denies gated tool calls.\n\n"
                "## Error Handling\n"
                "Authentication failures return HTTP 401. Cross-origin mutations return HTTP 403.\n"
            ),
        )
        changelog = self.write_text(
            "CHANGELOG.md",
            (
                "# Changelog\n\n"
                "## 1.2.0 - 2026-12-01\n"
                "- Added FTS5 BM25 ranking for research briefs with path:line citations.\n"
                "- Added strict provider failure mode preventing silent fallback.\n\n"
                "## 1.1.0 - 2026-11-15\n"
                "- Introduced SVG chart generation for CSV numeric columns.\n"
                "- Added English-only compliance checks for bilingual Hindi intake.\n"
            ),
        )
        return {
            "readme": readme,
            "architecture": arch,
            "api_spec": api_spec,
            "changelog": changelog,
        }

    def seed_sample_python_project(self) -> dict[str, Path]:
        """Seed a tiny Python package with one clean module, one risky module, and passing tests."""
        init_file = self.write_text("src_pkg/__init__.py", '"""Sample fixture package."""\n')
        math_utils = self.write_text(
            "src_pkg/math_utils.py",
            (
                '"""Pure arithmetic helpers for E2E code audit and test runner checks."""\n\n'
                "def clamp(value: float, low: float, high: float) -> float:\n"
                '    """Clamp value to the inclusive range [low, high]."""\n'
                "    if low > high:\n"
                '        raise ValueError("low must not exceed high")\n'
                "    if value < low:\n"
                "        return low\n"
                "    if value > high:\n"
                "        return high\n"
                "    return value\n\n"
                "def moving_average(values: list[float], window: int) -> list[float]:\n"
                '    """Compute simple moving averages across a sliding window."""\n'
                "    if window <= 0:\n"
                '        raise ValueError("window must be positive")\n'
                "    if window > len(values):\n"
                "        return []\n"
                "    out: list[float] = []\n"
                "    for idx in range(len(values) - window + 1):\n"
                "        chunk = values[idx : idx + window]\n"
                "        out.append(sum(chunk) / window)\n"
                "    return out\n"
            ),
        )
        risky_service = self.write_text(
            "src_pkg/risky_service.py",
            (
                '"""Intentionally complex and risky fixture module for AST audit tests."""\n\n'
                "import os\n"
                "import pickle\n"
                "import subprocess\n\n"
                "def classify_and_dispatch(mode: str, level: int, payload: str, flag: bool) -> str:\n"
                '    """High-branch-complexity routine referencing risky sinks (never executed)."""\n'
                '    if mode == "expr":\n'
                "        if level > 5:\n"
                "            if flag:\n"
                "                return str(eval(payload))\n"
                "            return payload.strip()\n"
                "        elif level > 2:\n"
                "            return payload.lower()\n"
                "        else:\n"
                "            return payload.upper()\n"
                '    elif mode == "shell":\n'
                "        if flag and level >= 3:\n"
                "            subprocess.Popen(payload, shell=True)\n"
                '            return "spawned"\n'
                "        elif level == 1:\n"
                "            os.system(payload)\n"
                '            return "system"\n'
                '    elif mode == "blob":\n'
                "        if flag:\n"
                "            return repr(pickle.loads(payload.encode('utf-8')))\n"
                "        for ch in payload:\n"
                '            if ch == "x":\n'
                '                return "marker"\n'
                '    elif mode == "batch":\n'
                "        total = 0\n"
                "        for item in range(max(level, 0)):\n"
                "            if item % 2 == 0:\n"
                "                total += item\n"
                "            else:\n"
                "                total -= 1\n"
                "        return str(total)\n"
                '    return "noop"\n'
            ),
        )
        test_file = self.write_text(
            "tests/test_math_utils.py",
            (
                '"""Passing unittest fixture for sandboxed test runner verification."""\n\n'
                "import unittest\n"
                "from src_pkg.math_utils import clamp, moving_average\n\n"
                "class TestMathUtils(unittest.TestCase):\n"
                "    def test_clamp_bounds(self) -> None:\n"
                "        self.assertEqual(clamp(5, 0, 10), 5)\n"
                "        self.assertEqual(clamp(-3, 0, 10), 0)\n"
                "        self.assertEqual(clamp(19, 0, 10), 10)\n\n"
                "    def test_moving_average(self) -> None:\n"
                "        self.assertEqual(moving_average([2.0, 4.0, 6.0, 8.0], 2), [3.0, 5.0, 7.0])\n"
                "        self.assertEqual(moving_average([1.0], 3), [])\n\n"
                'if __name__ == "__main__":\n'
                "    unittest.main()\n"
            ),
        )
        return {
            "init": init_file,
            "math_utils": math_utils,
            "risky_service": risky_service,
            "test_math_utils": test_file,
        }

    def seed_sample_dataset(self) -> dict[str, Path]:
        """Seed CSV (with nulls and duplicates), JSONL, and SQLite fixtures."""
        csv_path = self.write_csv(
            "data/sales.csv",
            ["id", "region", "category", "revenue", "units", "quarter"],
            [
                [1, "north", "software", 1200.50, 10, "Q1"],
                [2, "south", "hardware", 850.00, 5, "Q1"],
                [3, "north", "software", 1500.00, 12, "Q2"],
                [4, "east", "services", "", 3, "Q2"],
                [5, "west", "hardware", 640.25, 4, "Q2"],
                [6, "north", "software", 1200.50, 10, "Q1"],
                [7, "south", "services", 910.00, "", "Q3"],
                [8, "east", "software", 2100.75, 16, "Q3"],
                [9, "west", "software", 1750.00, 14, "Q3"],
                [10, "north", "hardware", 420.00, 2, "Q4"],
                [11, "south", "software", 1980.00, 15, "Q4"],
                [6, "north", "software", 1200.50, 10, "Q1"],
            ],
        )
        events = [
            {"event_id": "evt-001", "service": "gateway", "latency_ms": 24, "status": 200},
            {"event_id": "evt-002", "service": "gateway", "latency_ms": 31, "status": 200},
            {"event_id": "evt-003", "service": "ledger", "latency_ms": 88, "status": 201},
            {"event_id": "evt-004", "service": "research", "latency_ms": 142, "status": 200},
            {"event_id": "evt-005", "service": "gateway", "latency_ms": 405, "status": 429},
            {"event_id": "evt-006", "service": "ledger", "latency_ms": 62, "status": 200},
        ]
        jsonl_path = self.write_text(
            "data/events.jsonl",
            "\n".join(json.dumps(item, sort_keys=True) for item in events) + "\n",
        )
        db_path = self.write_sqlite(
            "data/metrics.db",
            """
            CREATE TABLE services (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                owner TEXT NOT NULL,
                tier INTEGER NOT NULL
            );
            CREATE TABLE deployments (
                id INTEGER PRIMARY KEY,
                service_id INTEGER NOT NULL,
                version TEXT NOT NULL,
                duration_s REAL NOT NULL,
                succeeded INTEGER NOT NULL,
                FOREIGN KEY (service_id) REFERENCES services(id)
            );
            INSERT INTO services (id, name, owner, tier) VALUES
                (1, 'gateway', 'platform', 1),
                (2, 'ledger', 'finance', 1),
                (3, 'digest', 'ops', 2);
            INSERT INTO deployments (id, service_id, version, duration_s, succeeded) VALUES
                (1, 1, '1.4.0', 42.5, 1),
                (2, 1, '1.4.1', 38.0, 1),
                (3, 2, '2.0.0', 95.2, 0),
                (4, 2, '2.0.1', 61.8, 1),
                (5, 3, '0.9.0', 22.1, 1);
            """,
        )
        return {"csv": csv_path, "jsonl": jsonl_path, "sqlite": db_path}

    def snapshot_tree(self) -> dict[str, str]:
        """Return deterministic SHA-256 map of ``workspace/`` excluding ``.git/``.

        Symlinks are recorded as ``symlink-><target>`` without following them so
        escaping or broken symlinks are captured safely.
        """
        snapshot: dict[str, str] = {}
        for dirpath, dirnames, filenames in os.walk(self.workspace, followlinks=False):
            current = Path(dirpath)
            # Exclude .git directory and record symlinked directories without descending.
            keep_dirs: list[str] = []
            for dname in sorted(dirnames):
                if dname == ".git":
                    continue
                full_dir = current / dname
                rel_dir = full_dir.relative_to(self.workspace).as_posix()
                if full_dir.is_symlink():
                    snapshot[rel_dir] = f"symlink->{os.readlink(full_dir)}"
                else:
                    keep_dirs.append(dname)
            dirnames[:] = keep_dirs

            for fname in sorted(filenames):
                full_file = current / fname
                rel_file = full_file.relative_to(self.workspace).as_posix()
                if full_file.is_symlink():
                    snapshot[rel_file] = f"symlink->{os.readlink(full_file)}"
                elif full_file.is_file():
                    digest = hashlib.sha256()
                    with full_file.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(65536), b""):
                            digest.update(chunk)
                    snapshot[rel_file] = digest.hexdigest()
        return dict(sorted(snapshot.items()))

    def cleanup(self) -> None:
        """Idempotently remove the temporary workspace directory tree."""
        if not self._cleaned:
            self._cleaned = True
            self._tmpdir.cleanup()
