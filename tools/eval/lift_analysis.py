"""Calibration research: out-of-fold lift of the cascade score by level, and the EV-optimal point.

Produces, per score decile on pooled walk-forward OOF predictions:
  n, P(reach 3/5/7/10), and the expected PnL per take for each tp level.
Also answers: is there any (score cut, tp) that clears the cold-day breakeven?
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightgbm as lgb
import numpy as np
import pandas as pd

from qaggle.metric import pnl_sum
from tools.eval.starter2_features import COST, EMBARGO, WIN, build_frames, day_list
from tools.eval.starter2_model import LGB, HOLD, SEEDS

LEVELS = (3.0, 4.0, 5.0, 7.0, 10.0)


def cascade_fit_predict(cols, trn, val, seeds=(0, 1, 2)):
    X, Xv = trn[cols].astype(float), val[cols].astype(float)
    alive = trn.max_x.values >= 1.5
    p_alive = np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(X, alive.astype(int))
                       .predict_proba(Xv)[:, 1] for s in seeds], axis=0)
    if alive.sum() < 500:
        return p_alive
    y2 = (trn.max_x.values[alive] >= 5.0).astype(int)
    p2 = np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(X[alive], y2)
                  .predict_proba(Xv)[:, 1] for s in seeds], axis=0)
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
        p = cascade_fit_predict(ALL, trn, v)
        rows.append(pd.DataFrame({"day": day, "p": p, "max_x": v.max_x.values, "final_x": v.final_x.values}))
        print(f"  fold {day}", flush=True)
    O = pd.concat(rows, ignore_index=True)
    O.to_parquet("scratch/oof_cascade.parquet", index=False)
    print(f"\npooled OOF: {len(O)} tokens over {O.day.nunique()} folds", flush=True)

    # decile lift
    O["dec"] = pd.qcut(O.p, 10, labels=False, duplicates="drop")
    print("\n=== lift by score decile (pooled OOF) ===")
    out = []
    for d, g in O.groupby("dec"):
        rec = {"dec": int(d), "n": len(g), "p_min": round(float(g.p.min()), 4),
               "p_max": round(float(g.p.max()), 4)}
        for L in LEVELS:
            rec[f"P>={L:g}"] = round(float((g.max_x >= L).mean()), 4)
        for L in (5.0, 7.0, 10.0):
            tps = np.where(np.ones(len(g)), L, 0.0)
            rec[f"pnl@{L:g}"] = round(float(pnl_sum(tps.tolist(), g.max_x.tolist(), g.final_x.tolist()) / len(g)), 3)
        out.append(rec)
    D = pd.DataFrame(out)
    print(D.to_string(index=False))
    D.to_csv("scratch/lift_by_decile.csv", index=False)

    # cold-day breakeven per level
    print("\n=== breakeven precision if every miss floors at -1.0 ===")
    for L in LEVELS:
        print(f"  tp={L:<4g} payoff={L-1.3:5.2f}  breakeven p={1.0/(1.0+(L-1.3)):.3f}")

    # best single threshold sweep at each level, using the top-k share of scores
    print("\n=== threshold sweep: pooled OOF sum-PnL by (level, score cut quantile) ===")
    rows2 = []
    for cut in (0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995):
        thr = float(O.p.quantile(cut))
        sel = O[O.p >= thr]
        for L in LEVELS:
            tps = np.where(np.ones(len(sel)), L, 0.0)
            rows2.append({"cut": cut, "thr": round(thr, 4), "tp": L, "takes": len(sel),
                          "hits": int((sel.max_x >= L).sum()),
                          "prec": round(float((sel.max_x >= L).mean()), 4),
                          "pnl": round(float(pnl_sum(tps.tolist(), sel.max_x.tolist(), sel.final_x.tolist())), 2)})
    S = pd.DataFrame(rows2)
    S.to_csv("scratch/threshold_sweep.csv", index=False)
    piv = S.pivot(index="cut", columns="tp", values="pnl")
    print(piv.to_string())
    print("\nbest combos by total pnl:")
    print(S.sort_values("pnl", ascending=False).head(8).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
