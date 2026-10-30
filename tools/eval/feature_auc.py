"""Feature diagnostics: base rates + per-feature AUC vs TP levels.

Cheap gate before any walk-forward: a feature set whose best AUC is ~0.6
cannot reach the tp=5 break-even precision (~19.6%) at top-1% selection.

  uv run python tools/eval/feature_auc.py --level 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "competition"
PROC = REPO / "data" / "processed"
SKIP = {"mint", "mt", "max_x", "final_x", "day", "is_test", "_maxx", "_fx", "src"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level", type=float, default=5.0)
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args(argv)

    files = sorted(PROC.glob("exp004_base_*.parquet"))
    if not files:
        raise SystemExit("no exp004_base_*.parquet caches; run tools/eval/experiments/exp004_rep.py first")
    ds = pl.concat([pl.read_parquet(f) for f in files])
    ds = ds.filter((pl.col("is_test") == 0) & pl.col("max_x").is_not_null())
    print(f"rows={ds.height} days={ds['day'].n_unique()}")
    for L in (3, 5, 8):
        print(f"base rate max_x>={L}: {(ds['max_x'] >= L).mean():.3f}")
    y = (ds["max_x"] >= args.level).to_numpy()
    print(f"positives at level {args.level}: {int(y.sum())}")

    rows = []
    for c in ds.columns:
        if c in SKIP:
            continue
        try:
            x = ds[c].cast(pl.Float64).to_numpy()
        except (pl.exceptions.PolarsError, ValueError, TypeError):
            continue
        m = np.isfinite(x)
        if m.sum() < 1000 or np.nanstd(x[m]) == 0:
            continue
        auc = float(roc_auc_score(y[m], x[m]))
        rows.append((abs(auc - 0.5), c, auc, float(np.isnan(x).mean())))
    rows.sort(reverse=True)
    for _, c, auc, nan in rows[: args.top]:
        print(f"{c:30s} auc={auc:.3f} nan={nan:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
