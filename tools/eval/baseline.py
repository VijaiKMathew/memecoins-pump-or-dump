"""Baseline: all-zero + fixed-tp sanity submissions. Trains nothing (legal: hyperparams fixed)."""

from __future__ import annotations

import csv
from pathlib import Path

from qaggle.metric import pnl_sum
from qaggle.repo import (
    repo_root,
    sample_submission_path,
    test_path,
    train_archive_path,
    train_path,
)

TP_FIXED = 5.0


def load_labels(path: Path):
    import csv as _csv
    _, mxs, fxs = [], [], []
    with path.open() as f:
        r = _csv.DictReader(f)
        for row in r:
            mxs.append(float(row["max_x"]))
            fxs.append(float(row["final_x"]))
    return mxs, fxs


def main() -> int:
    root = repo_root()
    scratch = root / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    # test mints from sample_submission (or test.csv fallback)
    try:
        with sample_submission_path().open() as f:
            mints = [r["mint"] for r in csv.DictReader(f)]
    except FileNotFoundError:
        with test_path().open() as f:
            mints = [r["mint"] for r in csv.DictReader(f)]

    # all-zero baseline
    base_path = scratch / "submission_baseline.csv"
    with base_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mint", "tp"])
        for m in mints:
            w.writerow([m, 0])
    print(f"wrote {base_path} ({len(mints)} rows, all zero)")

    # report fixed-tp PnL on train + archive for context (not a champion claim)
    for label_path in [train_path(), train_archive_path()]:
        if not label_path.exists():
            continue
        mxs, fxs = load_labels(label_path)
        for tp in (0, 3, 5, 10):
            tps = [tp] * len(mxs)
            print(f"{label_path.name} tp={tp}: sumPnL={pnl_sum(tps, mxs, fxs):.2f} n={len(mxs)}")

    # fixed-tp=5 submission for sandbox sanity (not champion)
    fixed_path = scratch / f"submission_fixed_tp{int(TP_FIXED)}.csv"
    with fixed_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mint", "tp"])
        for m in mints:
            w.writerow([m, TP_FIXED])
    print(f"wrote {fixed_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
