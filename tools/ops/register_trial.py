"""Register one experiment trial, or print the multiple-comparison report.

Examples:
  PYTHONPATH=src python tools/ops/register_trial.py \
      --name exp-007 --config-json '{"margin":0.25}' \
      --metrics-json '{"wf_sum":-20.18}' --notes "reverted" \
      --artifact scratch/exp007_results.csv
  PYTHONPATH=src python tools/ops/register_trial.py --report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qaggle.registry import multiple_comparison_report, record_trial  # noqa: E402


def _json_object(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return value


def report_markdown(report: dict) -> str:
    ok = "yes" if report["deflated_ok"] else "no"
    return "\n".join(
        [
            "| n_trials | best_metric | expected_max_under_null | deflated_ok |",
            "|---:|---:|---:|:---:|",
            f"| {report['n_trials']} | {report['best_metric']:.2f} "
            f"| {report['expected_max_under_null']:.2f} | {ok} |",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", help="trial name, e.g. exp-007")
    parser.add_argument("--config-json", type=_json_object, help="config JSON object")
    parser.add_argument("--metrics-json", type=_json_object, help="metrics JSON object")
    parser.add_argument("--notes", default="", help="free-text note")
    parser.add_argument(
        "--artifact", action="append", default=[], help="artifact path (repeatable)"
    )
    parser.add_argument(
        "--report", action="store_true", help="print the multiple-comparison report"
    )
    args = parser.parse_args(argv)

    if args.report:
        print(report_markdown(multiple_comparison_report()))
        return 0

    if args.name is None or args.config_json is None or args.metrics_json is None:
        parser.error("--name, --config-json and --metrics-json are required")

    path = record_trial(
        args.name,
        args.config_json,
        args.metrics_json,
        notes=args.notes,
        artifacts=args.artifact,
    )
    print(f"recorded {args.name} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
