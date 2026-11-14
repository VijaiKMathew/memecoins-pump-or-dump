"""Validate a submission CSV file and warn on stale rotating competition CSVs."""


from __future__ import annotations

import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


import argparse

from qaggle.package import check_data_freshness, validate_submission_file
from qaggle.repo import data_root, repo_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None, help="optional override for competition data dir")
    parser.add_argument("--strict-freshness", action="store_true", help="fail if rotating CSVs are older than newest day tape")
    args = parser.parse_args(argv)
    target = args.file if args.file.is_absolute() else repo_root() / args.file
    comp_dir = args.data_dir if args.data_dir is not None else data_root()
    sample_path = (comp_dir / "sample_submission.csv") if args.data_dir is not None else None

    warnings = check_data_freshness(comp_dir)
    for w in warnings:
        print(w)

    problems = validate_submission_file(target, sample_path=sample_path)
    if args.strict_freshness and warnings:
        problems.extend(warnings)
    if problems:
        print(f"Validation FAILED for {target}:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"Validation OK: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
