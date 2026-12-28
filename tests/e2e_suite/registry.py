"""Decorator-based metadata registry and deterministic suite discovery."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import importlib.util
import inspect
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Any, Callable, TypeVar
import unittest

REPO_ROOT = Path("/home/antigravity/agent-team")
SUITE_ROOT = Path(__file__).resolve().parent

VALID_FEATURES: tuple[str, ...] = tuple(f"F-{i:02d}" for i in range(1, 29))
VALID_TIERS: tuple[int, ...] = (1, 2, 3, 4)
VALID_CHANNELS: tuple[str, ...] = ("cli", "api", "sse", "mcp", "plugin", "web", "mixed")

TIER_DIRS: dict[int, str] = {
    1: "tier1_features",
    2: "tier2_boundaries",
    3: "tier3_combinations",
    4: "tier4_scenarios",
}

_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,63}$")
_F = TypeVar("_F", bound=Callable[..., Any])


def ensure_repo_on_sys_path(repo_root: Path | None = None) -> Path:
    """Ensure the repo root (never ``src/``) is present on ``sys.path``."""
    target = (repo_root or REPO_ROOT).resolve()
    target_str = str(target)
    if target_str not in sys.path:
        sys.path.insert(0, target_str)
    return target


@dataclass(frozen=True)
class CaseMeta:
    """Immutable metadata attached to a discovered E2E test case."""

    case_id: str
    tier: int
    features: tuple[str, ...]
    channel: str
    title: str
    test_id: str
    module: str
    qualname: str


def e2e_case(
    case_id: str,
    tier: int,
    features: tuple[str, ...] | list[str],
    channel: str,
    title: str,
) -> Callable[[_F], _F]:
    """Attach validated E2E metadata to a ``unittest.TestCase`` test method."""
    if not isinstance(case_id, str) or not _CASE_ID_RE.match(case_id):
        raise ValueError(
            f"Invalid case_id {case_id!r}: must match {_CASE_ID_RE.pattern}"
        )
    if isinstance(tier, bool) or not isinstance(tier, int) or tier not in VALID_TIERS:
        raise ValueError(f"Invalid tier {tier!r}: expected one of {VALID_TIERS}")
    if not isinstance(features, (tuple, list)) or not features:
        raise ValueError(
            f"Invalid features {features!r}: expected non-empty tuple or list of F-01..F-28"
        )
    normalized_features: list[str] = []
    seen_features: set[str] = set()
    for feat in features:
        if not isinstance(feat, str) or feat not in VALID_FEATURES:
            raise ValueError(
                f"Invalid feature {feat!r}: expected one of {VALID_FEATURES[0]}..{VALID_FEATURES[-1]}"
            )
        if feat in seen_features:
            raise ValueError(f"Duplicate feature {feat!r} in case {case_id!r}")
        seen_features.add(feat)
        normalized_features.append(feat)
    if not isinstance(channel, str) or channel not in VALID_CHANNELS:
        raise ValueError(f"Invalid channel {channel!r}: expected one of {VALID_CHANNELS}")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"Invalid title {title!r}: must be a non-empty string")

    meta_payload = {
        "case_id": case_id,
        "tier": tier,
        "features": tuple(normalized_features),
        "channel": channel,
        "title": title.strip(),
    }

    def decorator(func: _F) -> _F:
        if hasattr(func, "__e2e_meta__"):
            raise ValueError(
                f"Test method {getattr(func, '__qualname__', func)} is already decorated with @e2e_case"
            )
        setattr(func, "__e2e_meta__", dict(meta_payload))
        return func

    return decorator


def _load_tier_module(py_file: Path, suite_root: Path, tier_dir: str) -> ModuleType:
    """Import a tier test module cleanly without colliding across custom roots."""
    if suite_root.resolve() == SUITE_ROOT:
        ensure_repo_on_sys_path(REPO_ROOT)
        module_name = f"tests.e2e_suite.{tier_dir}.{py_file.stem}"
        return importlib.import_module(module_name)

    ensure_repo_on_sys_path(REPO_ROOT)
    digest = hashlib.sha256(str(py_file.resolve()).encode("utf-8")).hexdigest()[:12]
    module_name = f"_atlas_e2e_custom_{digest}_{tier_dir}_{py_file.stem}"
    spec = importlib.util.spec_from_file_location(module_name, py_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to build module spec for {py_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def discover_suite(
    root: Path | None = None,
    tier: int | None = None,
    feature: str | None = None,
) -> tuple[unittest.TestSuite, list[CaseMeta]]:
    """Discover all ``@e2e_case`` tests across tiers 1..4 with strict validation.

    Duplicate ``case_id`` values, tier/directory mismatches, and undecorated
    ``test_*`` methods defined on ``TestCase`` subclasses inside tier modules
    always raise ``ValueError`` before applying ``tier``/``feature`` filters.
    """
    if tier is not None:
        if isinstance(tier, bool) or not isinstance(tier, int) or tier not in VALID_TIERS:
            raise ValueError(f"Invalid tier filter {tier!r}: expected one of {VALID_TIERS}")
    if feature is not None:
        if not isinstance(feature, str) or feature not in VALID_FEATURES:
            raise ValueError(
                f"Invalid feature filter {feature!r}: expected one of {VALID_FEATURES[0]}..{VALID_FEATURES[-1]}"
            )

    suite_root = (root or SUITE_ROOT).resolve()
    discovered: list[tuple[CaseMeta, unittest.TestCase]] = []
    seen_ids: dict[str, str] = {}

    for dir_tier, tier_dir in TIER_DIRS.items():
        tier_path = suite_root / tier_dir
        if not tier_path.is_dir():
            continue
        for py_file in sorted(tier_path.glob("test_*.py")):
            if not py_file.is_file():
                continue
            module = _load_tier_module(py_file, suite_root, tier_dir)
            classes = [
                obj
                for _, obj in inspect.getmembers(module, inspect.isclass)
                if issubclass(obj, unittest.TestCase)
                and obj is not unittest.TestCase
                and obj.__module__ == module.__name__
            ]
            classes.sort(key=lambda c: c.__qualname__)

            for cls in classes:
                for attr_name in sorted(cls.__dict__.keys()):
                    if not attr_name.startswith("test_"):
                        continue
                    method = getattr(cls, attr_name, None)
                    if not callable(method):
                        continue
                    raw_meta = getattr(method, "__e2e_meta__", None)
                    if not isinstance(raw_meta, dict):
                        raise ValueError(
                            f"Undecorated test method {cls.__qualname__}.{attr_name} in {py_file}"
                        )
                    case_id = raw_meta["case_id"]
                    case_tier = raw_meta["tier"]
                    if case_tier != dir_tier:
                        raise ValueError(
                            f"Case {case_id!r} in {tier_dir}/{py_file.name} declares tier={case_tier}, "
                            f"expected tier={dir_tier}"
                        )
                    test_case = cls(attr_name)
                    test_id = test_case.id()
                    if case_id in seen_ids:
                        raise ValueError(
                            f"Duplicate E2E case_id {case_id!r}: {seen_ids[case_id]} and {test_id}"
                        )
                    seen_ids[case_id] = test_id
                    meta = CaseMeta(
                        case_id=case_id,
                        tier=case_tier,
                        features=tuple(raw_meta["features"]),
                        channel=raw_meta["channel"],
                        title=raw_meta["title"],
                        test_id=test_id,
                        module=module.__name__,
                        qualname=f"{cls.__qualname__}.{attr_name}",
                    )
                    discovered.append((meta, test_case))

    discovered.sort(key=lambda item: (item[0].tier, item[0].case_id))

    filtered_metas: list[CaseMeta] = []
    suite = unittest.TestSuite()
    for meta, test_case in discovered:
        if tier is not None and meta.tier != tier:
            continue
        if feature is not None and feature not in meta.features:
            continue
        filtered_metas.append(meta)
        suite.addTest(test_case)

    return suite, filtered_metas
