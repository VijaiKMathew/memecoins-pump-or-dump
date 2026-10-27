"""Final refit of loop winner W07 (base feats, P5, tp5, leaves31/min200/ff0.8, 100 rounds).

Threshold fixed on 80/20 time-split (past only), model refit on all labels, predict test.
One token one decision, no test ranking.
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


def main() -> int:
    root = repo_root()
    train = pl.read_csv(root / "data/competition/train.csv")
    arch = pl.read_csv(root / "data/competition/train_archive.csv")
    test_mints = pl.read_csv(root / "data/competition/test.csv")
    full = pl.concat([arch, train], how="vertical").sort("mt")
    cutoff = full["mt"].quantile(0.8)
    tr = full.filter(pl.col("mt") <= cutoff)
    va = full.filter(pl.col("mt") > cutoff)

    f_tr, cols = with_features(tr, "base")
    f_va, _ = with_features(va, "base")
    Xtr, ytr = f_tr.select(cols).to_numpy(), (f_tr["max_x"] >= 5.0).cast(pl.Int8).to_numpy()
    Xva = f_va.select(cols).to_numpy()
    mx_va, fx_va = f_va["max_x"].to_numpy(), f_va["final_x"].to_numpy()
    params = {"objective": "binary", "metric": "auc", "verbosity": -1, "num_leaves": 31,
              "min_data_in_leaf": 200, "feature_fraction": 0.8, "bagging_fraction": 0.8,
              "bagging_freq": 1, "seed": 42}
    m = lgb.train(params, lgb.Dataset(Xtr, label=ytr), num_boost_round=100)
    pva = m.predict(Xva)
    best_thr, best_pnl = 0.05, -1e18
    for thr in [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.28, 0.35]:
        pnl = pnl_sum(np.where(pva >= thr, 5.0, 0.0).tolist(), mx_va.tolist(), fx_va.tolist())
        if pnl > best_pnl:
            best_thr, best_pnl = thr, pnl
    print(f"valid thr={best_thr} pnl={best_pnl:.2f}", flush=True)

    f_all, _ = with_features(full, "base")
    Xall = f_all.select(cols).to_numpy()
    yall = (f_all["max_x"] >= 5.0).cast(pl.Int8).to_numpy()
    final = lgb.train(params, lgb.Dataset(Xall, label=yall), num_boost_round=100)
    f_te, _ = with_features(test_mints, "base")
    pte = final.predict(f_te.select(cols).to_numpy())
    tps = [5.0 if p >= best_thr else 0.0 for p in pte]
    print(f"test takes={sum(1 for t in tps if t > 0)}/{len(tps)}", flush=True)
    out = root / "scratch" / "submission_wave2.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mint", "tp"])
        for mint, tp in zip(test_mints["mint"].to_list(), tps):
            w.writerow([mint, int(tp) if tp == 0 else float(tp)])
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
