"""Honest (per-fold, no pooled look-ahead) sweep of score cut x tp level.

For each fold: thresholds come from the last HOLD training days scored by a model fitted before
them (cal); the fold's day is then decided token-by-token against that frozen threshold.
Reports total, per-day mean/worst, green days, takes/day, precision per (cut, tp).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightgbm as lgb
import numpy as np
import pandas as pd

from qaggle.metric import pnl_sum
from tools.eval.starter2_features import EMBARGO, WIN, build_frames, day_list
from tools.eval.starter2_model import LGB, HOLD

CUTS = (0.95, 0.97, 0.98, 0.99)
TPS = (5.0, 7.0, 10.0)
SEEDS = (0, 1, 2)


def fit_predict(cols, trn, val):
    X, Xv = trn[cols].astype(float), val[cols].astype(float)
    alive = trn.max_x.values >= 1.5
    p_alive = np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(X, alive.astype(int))
                       .predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
    if alive.sum() < 500:
        return p_alive
    y2 = (trn.max_x.values[alive] >= 5.0).astype(int)
    p2 = np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(X[alive], y2)
                  .predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
    return p_alive * p2


def main() -> int:
    TR, TE, FE, ALL = build_frames(day_list())
    days = sorted(TR.day.unique())
    START = max(10, len(days) - 16)
    rows = []
    for day in days[START:]:
        val = TR[TR.day == day]
        trn = TR[(TR.day < day) & (TR.mt <= val.mt.min() - WIN - EMBARGO)]
        if len(trn) < 1500 or len(val) < 50 or trn.day.nunique() <= HOLD + 5:
            continue
        v = val.reset_index(drop=True)
        d = sorted(trn.day.unique())
        cal = trn[trn.day >= d[-HOLD]].reset_index(drop=True)
        old = trn[(trn.day < d[-HOLD]) & (trn.mt <= cal.mt.min() - WIN - EMBARGO)]
        p_cal = fit_predict(ALL, old, cal)
        p_val = fit_predict(ALL, trn, v)
        for cut in CUTS:
            thr = float(np.quantile(p_cal, cut))
            buy = p_val >= thr
            for tp in TPS:
                tps = np.where(buy, tp, 0.0)
                s = pnl_sum(tps.tolist(), v.max_x.tolist(), v.final_x.tolist())
                rows.append({"day": day, "cut": cut, "tp": tp, "takes": int(buy.sum()),
                             "hits": int((v.max_x.values[buy] >= tp).sum()), "pnl": float(s)})
        print(f"  fold {day}", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv("scratch/honest_tp_sweep.csv", index=False)
    agg = R.groupby(["cut", "tp"]).agg(days=("day", "nunique"), takes=("takes", "sum"),
                                      hits=("hits", "sum"), total=("pnl", "sum"),
                                      worst=("pnl", "min"), best=("pnl", "max"),
                                      green=("pnl", lambda s: int((s > 0).sum()))).reset_index()
    agg["takes_day"] = (agg.takes / agg.days).round(2)
    agg["prec"] = (100 * agg.hits / agg.takes.clip(lower=1)).round(1)
    agg["mean_day"] = (agg.total / agg.days).round(2)
    print("\n=== honest per-fold sweep (thresholds from cal only) ===")
    print(agg.sort_values("total", ascending=False).to_string(index=False))
    agg.to_csv("scratch/honest_tp_sweep_agg.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
