"""READ-ONLY evaluator: embargoed walk-forward sum-PnL. DO NOT EDIT DURING LOOP.

Protocol (frozen):
- labels: train_archive.csv + train.csv (mt unix, UTC days)
- folds: last 7 distinct days in train.csv
- per fold D: test = mt in [D00, D00+86400); pool = mt < D00 - 7200
- model fits on pool-minus-last-3d, threshold calibrated on pool-last-3d (past only)
- metric: sum of daily PnL over 7 folds (higher better). Reports takes, precision.
- one token one decision: threshold applied per-token, no ranking/top-N.
"""

from __future__ import annotations

import polars as pl

from qaggle.metric import pnl_sum
from qaggle.repo import repo_root

DAY = 86400
GAP = 7200
N_FOLDS = 7


def day_start(ts: int) -> int:
    return (int(ts) // DAY) * DAY


def load_labeled() -> pl.DataFrame:
    root = repo_root()
    arch = pl.read_csv(root / "data/competition/train_archive.csv")
    tr = pl.read_csv(root / "data/competition/train.csv")
    return pl.concat([arch, tr], how="vertical").sort("mt")


def fold_days() -> list[int]:
    root = repo_root()
    tr = pl.read_csv(root / "data/competition/train.csv", columns=["mt"])
    days = sorted({day_start(t) for t in tr["mt"].to_list()})
    return days[-N_FOLDS:]


def evaluate(predict_fn) -> dict:
    """predict_fn(pool_fit, pool_cal, test_features) -> (tps_test, info).

    predict_fn is provided by the mutable model; this function owns splits/scoring.
    """
    full = load_labeled()
    days = fold_days()
    total_pnl = 0.0
    total_takes = 0
    total_hits = 0
    per_day = []
    for d in days:
        test = full.filter((pl.col("mt") >= d) & (pl.col("mt") < d + DAY))
        pool = full.filter(pl.col("mt") < d - GAP)
        # internal split: fit on older, calibrate threshold on most recent 3d of pool
        cal_cut = d - GAP - 3 * DAY
        pool_fit = pool.filter(pl.col("mt") < cal_cut)
        pool_cal = pool.filter(pl.col("mt") >= cal_cut)
        if len(pool_fit) < 1000 or len(pool_cal) < 100 or len(test) == 0:
            continue
        tps, info = predict_fn(pool_fit, pool_cal, test)
        mx = test["max_x"].to_list()
        fx = test["final_x"].to_list()
        pnl = pnl_sum([float(x) for x in tps], [float(x) for x in mx], [float(x) for x in fx])
        takes = sum(1 for x in tps if float(x) > 0)
        hits = sum(1 for tp, m in zip(tps, mx) if float(tp) > 0 and float(m) >= float(tp))
        total_pnl += pnl
        total_takes += takes
        total_hits += hits
        per_day.append({"day": d, "n": len(test), "takes": takes, "hits": hits, "pnl": round(pnl, 2)})
    return {
        "sum_pnl": round(total_pnl, 2),
        "takes": total_takes,
        "hits": total_hits,
        "precision": round(total_hits / total_takes, 3) if total_takes else 0.0,
        "per_day": per_day,
    }
