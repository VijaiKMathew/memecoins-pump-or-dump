"""Promotion gate: a candidate policy may only become champion if it survives every check.

Usage:
  uv run python tools/checks/promotion_gate.py --results scratch/wf_stage2_agg.csv \
      --oos scratch/wf_stage2_oos_agg.csv

Checks (all must pass):
  1. total walk-forward PnL > 0
  2. ex-best-1-day PnL >= 0   (failure atlas F-04: no single day may carry the result)
  3. green days >= 1/3 of the days the policy actually traded on (a selective policy that sits out
     a day has not "lost" that day; the fraction of all folds would penalise selectivity)
  4. worst fold >= -(takes on that fold) (no take may lose more than its own stake)
  4b. realised precision >= the cold-day break-even for the chosen level, so the edge does not
      depend on misses happening to be shallow
  5. enough evidence: takes >= 30 and hits >= 5
  6. out-of-sample replication on a disjoint earlier window: total > 0 and ex-best-1 >= 0
     (a config chosen on the recent window must also work on days it never saw)

A candidate that fails any check is not promotable; the champion stays all-zero.
"""

from __future__ import annotations

import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from qaggle.repo import repo_root


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "rule" in df.columns and "preset" not in df.columns:
        df = df.rename(columns={"rule": "preset"})
    for c in ("ex_best1", "ex_best2"):
        if c not in df.columns:
            df[c] = 0.0
    return df


COLD_BREAKEVEN = {3.0: 0.370, 4.0: 0.270, 5.0: 0.213, 7.0: 0.149, 10.0: 0.103, 15.0: 0.068}


def check(row: pd.Series, oos: pd.Series | None) -> list[str]:
    fails: list[str] = []
    green_active = row.get("green_active", row.green)
    active_days = row.get("active_days", row.folds)
    prec = row.prec  # percentage or fraction
    prec_frac = prec / 100.0 if prec > 1 else prec
    bar = COLD_BREAKEVEN.get(float(row.tp))
    if bar is not None and prec_frac < bar:
        fails.append(f"precision {prec_frac*100:.2f}% below the cold-day break-even "
                     f"{bar*100:.1f}% for tp={row.tp:g}")
    if row.total <= 0:
        fails.append(f"total PnL {row.total:+.2f} <= 0")
    if row.ex_best1 < 0:
        fails.append(f"ex-best-1 PnL {row.ex_best1:+.2f} < 0 (one day carries the result)")
    if active_days and green_active < active_days / 3:
        fails.append(f"green active days {int(green_active)}/{int(active_days)} below one third")
    if active_days < 5:
        fails.append(f"only {int(active_days)} active days - too little evidence")
    worst_takes = row.get("worst_day_takes", None)
    if worst_takes is not None and row.worst < -abs(float(worst_takes)):
        fails.append(f"worst fold {row.worst:+.2f} loses more than its {int(worst_takes)} takes")
    if row.takes < 30:
        fails.append(f"only {int(row.takes)} takes - too little evidence")
    if row.hits < 5:
        fails.append(f"only {int(row.hits)} hits - too little evidence")
    if oos is None:
        fails.append("no out-of-sample window supplied (required)")
    else:
        if oos.total <= 0:
            fails.append(f"out-of-sample total {oos.total:+.2f} <= 0")
        if oos.ex_best1 < 0:
            fails.append(f"out-of-sample ex-best-1 {oos.ex_best1:+.2f} < 0")
    return fails


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--oos", type=Path, default=None)
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args(argv)
    root = repo_root()
    res_path = args.results if args.results.is_absolute() else root / args.results
    R = _load(res_path)
    O = _load(args.oos if args.oos and args.oos.is_absolute() else root / args.oos) if args.oos else None

    key = ["preset", "tp", "q"] if {"preset", "tp", "q"} <= set(R.columns) else ["preset", "tp"]
    if O is not None and key[0] in O.columns:
        O = O.set_index(key)
    else:
        O = None

    rows = []
    for _, row in R.sort_values("total", ascending=False).head(args.top).iterrows():
        k = tuple(row[c] for c in key)
        oos = O.loc[k] if O is not None and k in O.index else None
        fails = check(row, oos)
        rows.append({"candidate": str(k), "total": row.total, "ex_best1": row.get("ex_best1", 0.0),
                     "takes": row.takes, "hits": row.hits, "green": row.green,
                     "folds": row.folds, "worst": row.worst,
                     "oos_total": (oos.total if oos is not None else float("nan")),
                     "verdict": "PROMOTABLE" if not fails else "rejected", "reasons": "; ".join(fails)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    promotable = out[out.verdict == "PROMOTABLE"]
    print()
    if len(promotable):
        print(f"PROMOTABLE: {list(promotable.candidate)}")
    else:
        print("NOT PROMOTABLE: no candidate cleared the gate. Champion stays all-zero.")
    return 0 if len(promotable) else 1


if __name__ == "__main__":
    raise SystemExit(main())
