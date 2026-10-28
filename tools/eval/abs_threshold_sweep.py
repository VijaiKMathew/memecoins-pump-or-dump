"""Absolute score-cut sweep on out-of-fold cascade predictions.

The buy rule is a fixed probability cut (not a quantile), so choosing it from pooled OOF is
legitimate: every token is still decided on its own, and the constant does not depend on the
test day's score distribution. Reports per (cut, tp): takes/day, precision, total, worst day.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from qaggle.metric import pnl_sum
from qaggle.repo import repo_root

CUTS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
TPS = (3.0, 5.0, 7.0, 10.0, 15.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oof", type=Path, default=Path("scratch/oof_cascade.parquet"))
    ap.add_argument("--out", type=Path, default=Path("scratch/abs_threshold_sweep.csv"))
    args = ap.parse_args(argv)
    root = repo_root()
    oof_path = args.oof if args.oof.is_absolute() else root / args.oof
    O = pd.read_parquet(oof_path)
    ndays = O.day.nunique()
    print(f"pooled OOF: {len(O)} tokens over {ndays} days")

    rows = []
    for cut in CUTS:
        sel = O[O.p >= cut]
        if sel.empty:
            continue
        for tp in TPS:
            per_day = sel.groupby("day").apply(
                lambda g: pnl_sum([tp] * len(g), g.max_x.tolist(), g.final_x.tolist()),
                include_groups=False,
            )
            rows.append({
                "cut": cut, "tp": tp, "takes": len(sel), "takes_day": round(len(sel) / ndays, 2),
                "hits": int((sel.max_x >= tp).sum()),
                "prec": round(float((sel.max_x >= tp).mean()), 4),
                "total": round(float(per_day.sum()), 2),
                "worst_day": round(float(per_day.min()), 2),
                "best_day": round(float(per_day.max()), 2),
                "green": int((per_day > 0).sum()), "active_days": int(len(per_day)),
            })
    R = pd.DataFrame(rows).sort_values("total", ascending=False)
    print(R.to_string(index=False))
    out = args.out if args.out.is_absolute() else root / args.out
    R.to_csv(out, index=False)
    print(f"\nwrote {out}")

    # risk-adjusted pick: positive total, best worst-day among the top half by total
    top = R[R.total > 0]
    if not top.empty:
        best = top.sort_values(["worst_day", "total"], ascending=[False, False]).head(1).iloc[0]
        print(f"\nbest risk-adjusted: cut={best.cut} tp={best.tp:g} total={best.total} "
              f"worst_day={best.worst_day} takes_day={best.takes_day} prec={best.prec}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
