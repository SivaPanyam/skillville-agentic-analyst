#!/usr/bin/env python3
"""CLI runner for AuraRetail fault-injection evaluation benchmarks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from auraretail_agent.evals import run_all_evals
from auraretail_agent.schemas import _atomic_write_text


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_evals",
        description="Run AuraRetail fault-injection evaluation suites.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to persist EvalBenchmarkReport JSON.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full EvalBenchmarkReport JSON to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute all evaluation suites and exit 0 iff all_passed."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = run_all_evals(seed=args.seed)
    payload = report.model_dump_json(indent=2) + "\n"

    if args.output is not None:
        _atomic_write_text(args.output, payload)

    if args.json:
        print(payload, end="")
    else:
        status = "PASS" if report.all_passed else "FAIL"
        print(f"AuraRetail Eval Benchmark [{status}] | suites={sum(s.passed for s in report.suites)}/{len(report.suites)}")
        for suite in report.suites:
            s_flag = "PASS" if suite.passed else "FAIL"
            print(f"  [{s_flag}] {suite.suite_name} ({suite.cases_passed}/{suite.cases_total}): {suite.metrics}")

    return 0 if report.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
