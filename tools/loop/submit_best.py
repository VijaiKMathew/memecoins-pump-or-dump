"""Submit the loop winner: W07 config refit with the frozen wf protocol.

Protocol (mirrors tools/eval/wf_evaluator.py, applied once to test):
- fit on labels with mt < max_mt - 3d - 2h gap
- threshold swept on last-3d calibration slice (past only)
- refit on ALL labels with fixed 100 rounds, apply frozen thr to test
- one token one decision, tp=5 fixed, no test ranking.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightgbm as lgb
import numpy as np
import polars as pl

from qaggle.metric import pnl_sum
from qaggle.repo import repo_root
from tools.loop.mutable_model import with_features

DAY = 86400
GAP = 7200
THR_GRID = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.28, 0.35]


def main() -> int:
    root = repo_root()
    train = pl.read_csv(root / "data/competition/train.csv")
    arch = pl.read_csv(root / "data/competition/train_archive.csv")
    test_mints = pl.read_csv(root / "data/competition/test.csv")
    full = pl.concat([arch, train], how="vertical").sort("mt")

    max_mt = full["mt"].max()
    cal_cut = max_mt - 3 * DAY  # 2h gap already inside train; keep same margin as evaluator
    pool_fit = full.filter(pl.col("mt") < cal_cut - GAP)
    pool_cal = full.filter((pl.col("mt") >= cal_cut - GAP) & (pl.col("mt") <= max_mt))

    f_fit, cols = with_features(pool_fit, "base")
    f_cal, _ = with_features(pool_cal, "base")
    Xfit = f_fit.select(cols).to_numpy()
    yfit = (f_fit["max_x"] >= 5.0).cast(pl.Int8).to_numpy()
    Xcal = f_cal.select(cols).to_numpy()
    mx_cal, fx_cal = f_cal["max_x"].to_numpy(), f_cal["final_x"].to_numpy()

    params = {"objective": "binary", "metric": "auc", "verbosity": -1, "num_leaves": 31,
              "min_data_in_leaf": 200, "feature_fraction": 0.8, "bagging_fraction": 0.8,
              "bagging_freq": 1, "seed": 42}
    m = lgb.train(params, lgb.Dataset(Xfit, label=yfit), num_boost_round=100)
    pcal = m.predict(Xcal)
    best_thr, best_pnl = THR_GRID[0], -1e18
    for thr in THR_GRID:
        pnl = pnl_sum(np.where(pcal >= thr, 5.0, 0.0).tolist(), mx_cal.tolist(), fx_cal.tolist())
        if pnl > best_pnl:
            best_thr, best_pnl = thr, pnl
    print(f"cal n={len(pool_cal)} thr={best_thr} cal_pnl={best_pnl:.2f}", flush=True)

    f_all, _ = with_features(full, "base")
    Xall = f_all.select(cols).to_numpy()
    yall = (f_all["max_x"] >= 5.0).cast(pl.Int8).to_numpy()
    final = lgb.train(params, lgb.Dataset(Xall, label=yall), num_boost_round=100)
    f_te, _ = with_features(test_mints, "base")
    pte = final.predict(f_te.select(cols).to_numpy())
    tps = [5.0 if p >= best_thr else 0.0 for p in pte]
    print(f"test takes={sum(1 for t in tps if t > 0)}/{len(tps)}", flush=True)
    out = root / "scratch" / "submission_best.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mint", "tp"])
        for mint, tp in zip(test_mints["mint"].to_list(), tps):
            w.writerow([mint, int(tp) if tp == 0 else float(tp)])
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
