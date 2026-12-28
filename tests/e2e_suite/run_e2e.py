#!/usr/bin/env python3
"""Canonical CLI runner for the Atlas Agent Team opaque-box E2E test suite."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any
import unittest

REPO_ROOT = Path("/home/antigravity/agent-team")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.e2e_suite.registry import (  # noqa: E402
    CaseMeta,
    VALID_FEATURES,
    VALID_TIERS,
    discover_suite,
)


def _write_json_report(report_path: str | None, payload: dict[str, Any]) -> None:
    if not report_path:
        return
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _build_counts(metas: list[CaseMeta]) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    tier_counts = {f"T{t}": 0 for t in VALID_TIERS}
    feature_counts: dict[str, dict[str, int]] = {
        feat: {**{f"T{t}": 0 for t in VALID_TIERS}, "total": 0}
        for feat in VALID_FEATURES
    }
    for meta in metas:
        t_key = f"T{meta.tier}"
        tier_counts[t_key] += 1
        for feat in meta.features:
            feature_counts[feat][t_key] += 1
            feature_counts[feat]["total"] += 1
    return tier_counts, feature_counts


class _StructuredResult(unittest.TextTestResult):
    """TestResult recording per-test status, timing, and concise failure text."""

    def __init__(self, stream: Any, descriptions: bool, verbosity: int) -> None:
        super().__init__(stream, descriptions, verbosity)
        self.records: dict[str, dict[str, Any]] = {}
        self._start_times: dict[str, float] = {}

    def startTest(self, test: unittest.TestCase) -> None:  # noqa: N802
        self._start_times[test.id()] = time.monotonic()
        super().startTest(test)

    def _elapsed(self, test: unittest.TestCase) -> float:
        started = self._start_times.pop(test.id(), None)
        return round(time.monotonic() - started, 4) if started is not None else 0.0

    def addSuccess(self, test: unittest.TestCase) -> None:  # noqa: N802
        self.records[test.id()] = {
            "status": "passed",
            "duration_s": self._elapsed(test),
            "message": "",
        }
        super().addSuccess(test)

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:  # noqa: N802
        msg = self._exc_info_to_string(err, test)
        self.records[test.id()] = {
            "status": "failed",
            "duration_s": self._elapsed(test),
            "message": msg,
        }
        super().addFailure(test, err)

    def addError(self, test: unittest.TestCase, err: Any) -> None:  # noqa: N802
        msg = self._exc_info_to_string(err, test)
        self.records[test.id()] = {
            "status": "error",
            "duration_s": self._elapsed(test),
            "message": msg,
        }
        super().addError(test, err)

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:  # noqa: N802
        self.records[test.id()] = {
            "status": "skipped",
            "duration_s": self._elapsed(test),
            "message": reason,
        }
        super().addSkip(test, reason)


def _run_unittest_suite(
    suite: unittest.TestSuite,
    *,
    verbosity: int,
    failfast: bool,
) -> tuple[_StructuredResult, float]:
    def _result_factory(stream: Any, descriptions: bool, verb: int) -> _StructuredResult:
        return _StructuredResult(stream, descriptions, verb)

    runner = unittest.TextTestRunner(
        stream=sys.stdout,
        verbosity=verbosity,
        failfast=failfast,
        resultclass=_result_factory,
    )
    started = time.monotonic()
    result = runner.run(suite)
    duration_s = round(time.monotonic() - started, 4)
    assert isinstance(result, _StructuredResult)
    return result, duration_s


def _print_list_view(
    metas: list[CaseMeta],
    tier_counts: dict[str, int],
    feature_counts: dict[str, dict[str, int]],
) -> None:
    print(f"Discovered E2E cases: {len(metas)}")
    if metas:
        print("-" * 100)
        for meta in metas:
            feats = ",".join(meta.features)
            print(
                f"  {meta.case_id:<22} T{meta.tier} [{meta.channel:<6}] ({feats})  {meta.title}"
            )
    print("-" * 100)
    tier_line = "  ".join(f"{k}={v}" for k, v in tier_counts.items())
    print(f"Tier Summary: {tier_line}  TOTAL={len(metas)}")
    print("\nFeature Coverage Matrix (F-01..F-28):")
    print(f"  {'Feature':<8} {'T1':>4} {'T2':>4} {'T3':>4} {'T4':>4} {'Total':>6}")
    for feat in VALID_FEATURES:
        fc = feature_counts[feat]
        print(
            f"  {feat:<8} {fc['T1']:>4} {fc['T2']:>4} {fc['T3']:>4} {fc['T4']:>4} {fc['total']:>6}"
        )


def _run_self_test(args: argparse.Namespace) -> int:
    self_test_mod = importlib.import_module("tests.e2e_suite.harness.self_test")
    suite = unittest.defaultTestLoader.loadTestsFromModule(self_test_mod)
    verbosity = 2 if args.verbose else 1
    result, duration_s = _run_unittest_suite(suite, verbosity=verbosity, failfast=args.failfast)

    results_list = [
        {"test_id": test_id, **record}
        for test_id, record in sorted(result.records.items())
    ]
    passed = sum(1 for r in results_list if r["status"] == "passed")
    failed = len(result.failures)
    errors = len(result.errors)
    skipped = len(result.skipped)
    ok = result.testsRun > 0 and failed == 0 and errors == 0 and skipped == 0

    payload = {
        "mode": "self-test",
        "summary": {
            "total": result.testsRun,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "skipped": skipped,
            "duration_s": duration_s,
            "ok": ok,
        },
        "results": results_list,
    }
    _write_json_report(args.json_report, payload)
    print(
        f"\nSelf-test summary: total={result.testsRun} passed={passed} "
        f"failed={failed} errors={errors} skipped={skipped} duration={duration_s:.2f}s"
    )
    return 0 if ok else 1


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Atlas Agent Team opaque-box E2E test runner."
    )
    parser.add_argument(
        "--tier",
        choices=("1", "2", "3", "4", "all"),
        default="all",
        help="Run or list a specific tier (default: all).",
    )
    parser.add_argument(
        "--feature",
        default=None,
        help="Filter by feature ID (F-01..F-28).",
    )
    parser.add_argument(
        "--json-report",
        default=None,
        help="Write machine-readable JSON output to this file path.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered E2E cases and coverage matrix without executing them.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run harness self-tests and AST integrity checks.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose unittest output.",
    )
    parser.add_argument(
        "--failfast",
        action="store_true",
        help="Stop on first failure or error.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.self_test:
        return _run_self_test(args)

    tier_int: int | None = None if args.tier == "all" else int(args.tier)
    feature_filter: str | None = args.feature.upper() if args.feature is not None else None
    if feature_filter is not None and feature_filter not in VALID_FEATURES:
        print(
            f"ERROR: Invalid --feature value {args.feature!r}; expected F-01..F-28.",
            file=sys.stderr,
        )
        return 2

    explicit_filter = tier_int is not None or feature_filter is not None
    try:
        suite, metas = discover_suite(tier=tier_int, feature=feature_filter)
    except ValueError as exc:
        print(f"ERROR: Suite discovery failed: {exc}", file=sys.stderr)
        return 1

    tier_counts, feature_counts = _build_counts(metas)

    if args.list:
        _print_list_view(metas, tier_counts, feature_counts)
        payload = {
            "mode": "list",
            "filters": {"tier": args.tier, "feature": feature_filter},
            "summary": {
                "total": len(metas),
                "ok": not (explicit_filter and len(metas) == 0),
            },
            "tier_counts": tier_counts,
            "feature_counts": feature_counts,
            "cases": [asdict(m) for m in metas],
        }
        _write_json_report(args.json_report, payload)
        if explicit_filter and len(metas) == 0:
            print("ERROR: Explicit filter matched 0 E2E cases.", file=sys.stderr)
            return 2
        return 0

    if len(metas) == 0:
        print(
            f"ERROR: No E2E cases matched filters (tier={args.tier}, feature={feature_filter}).",
            file=sys.stderr,
        )
        payload = {
            "mode": "run",
            "filters": {"tier": args.tier, "feature": feature_filter},
            "summary": {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "errors": 0,
                "skipped": 0,
                "duration_s": 0.0,
                "ok": False,
            },
            "tier_counts": tier_counts,
            "feature_counts": feature_counts,
            "results": [],
        }
        _write_json_report(args.json_report, payload)
        return 2

    verbosity = 2 if args.verbose else 1
    result, duration_s = _run_unittest_suite(suite, verbosity=verbosity, failfast=args.failfast)

    detailed_results: list[dict[str, Any]] = []
    tier_breakdown: dict[str, dict[str, int]] = {
        f"T{t}": {"total": 0, "passed": 0, "failed": 0, "error": 0, "skipped": 0}
        for t in VALID_TIERS
    }
    feature_breakdown: dict[str, dict[str, int]] = {
        feat: {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "error": 0,
            "skipped": 0,
            **{f"T{t}": 0 for t in VALID_TIERS},
        }
        for feat in VALID_FEATURES
    }

    for meta in metas:
        rec = result.records.get(
            meta.test_id, {"status": "error", "duration_s": 0.0, "message": "Missing result"}
        )
        status = rec["status"]
        t_key = f"T{meta.tier}"
        tier_breakdown[t_key]["total"] += 1
        tier_breakdown[t_key][status] += 1
        for feat in meta.features:
            feature_breakdown[feat]["total"] += 1
            feature_breakdown[feat][status] += 1
            feature_breakdown[feat][t_key] += 1
        detailed_results.append(
            {
                **asdict(meta),
                "status": status,
                "duration_s": rec["duration_s"],
                "message": rec["message"],
            }
        )

    passed = sum(1 for r in detailed_results if r["status"] == "passed")
    failed = sum(1 for r in detailed_results if r["status"] == "failed")
    errors = sum(1 for r in detailed_results if r["status"] == "error")
    skipped = sum(1 for r in detailed_results if r["status"] == "skipped")
    ok = len(metas) > 0 and failed == 0 and errors == 0 and skipped == 0

    payload = {
        "mode": "run",
        "filters": {"tier": args.tier, "feature": feature_filter},
        "summary": {
            "total": len(metas),
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "skipped": skipped,
            "duration_s": duration_s,
            "ok": ok,
        },
        "tier_counts": tier_breakdown,
        "feature_counts": feature_breakdown,
        "results": detailed_results,
    }
    _write_json_report(args.json_report, payload)
    print(
        f"\nE2E summary: total={len(metas)} passed={passed} failed={failed} "
        f"errors={errors} skipped={skipped} duration={duration_s:.2f}s"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
