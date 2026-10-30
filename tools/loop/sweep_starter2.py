"""Focused sweep on cached starter-2 features: (tp level x selection depth) over 16 daily folds.

Reuses the frozen fold protocol from starter2_model (train = mt <= day-2h, threshold from last
5 training days scored by a model fitted before them, per-token decision).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightgbm as lgb
import numpy as np
import pandas as pd

from tools.eval.starter2_features import EMBARGO, WIN, build_frames, day_list, pnl
from tools.eval.starter2_model import HOLD, LGB, SEEDS

QS = (0.75, 1.0, 1.5, 2.0)
TPS = (4.0, 5.0, 6.0, 8.0)


def cascade(cols_, k, kill=1.5):
    def f(trn, val):
        X, Xv = trn[cols_].astype(float), val[cols_].astype(float)
        alive = trn.max_x.values >= kill
        p_alive = np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(X, alive.astype(int))
                           .predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
        if alive.sum() < 500:
            return p_alive
        y2 = (trn.max_x.values[alive] >= k).astype(int)
        p2 = np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(X[alive], y2)
                      .predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
        return p_alive * p2
    return f


def main() -> int:
    days_avail = day_list()
    TR, _, _, ALL = build_frames(days_avail)
    days = sorted(TR.day.unique())
    START = max(10, len(days) - 16)
    rows = []
    for k in TPS:
        pred = cascade(ALL, k)
        for day in days[START:]:
            val = TR[TR.day == day]
            trn = TR[(TR.day < day) & (TR.mt <= val.mt.min() - WIN - EMBARGO)]
            if len(trn) < 1500 or len(val) < 50 or trn.day.nunique() <= HOLD + 5:
                continue
            v = val.reset_index(drop=True)
            d = sorted(trn.day.unique())
            cal = trn[trn.day >= d[-HOLD]].reset_index(drop=True)
            old = trn[(trn.day < d[-HOLD]) & (trn.mt <= cal.mt.min() - WIN - EMBARGO)]
            p_cal = np.asarray(cascade(ALL, k)(old, cal))
            thr = {q: float(np.quantile(p_cal, 1 - q / 100)) for q in QS}
            p = np.asarray(pred(trn, v))
            for q in QS:
                buy = p >= thr[q]
                tp = np.where(buy, k, 0.0)
                s = pnl(tp, v.max_x.values, v.final_x.values)
                rows.append({"tp": k, "q": q, "day": day, "n": int(buy.sum()),
                                 "hits": int((v.max_x.values[buy] >= k).sum()), "pnl": float(s.sum())})
        print(f"tp={k} done ({len([r for r in rows if r['tp']==k])} rows)", flush=True)

    R = pd.DataFrame(rows)
    out = Path("scratch/sweep_starter2.csv")
    R.to_csv(out, index=False)
    print(f"\nwrote {out}")
    agg = R.groupby(["tp", "q"]).agg(days=("day", "nunique"), takes=("n", "sum"),
                                    hits=("hits", "sum"), total=("pnl", "sum"),
                                    worst=("pnl", "min"), green=("pnl", lambda s: int((s > 0).sum())))
    agg["prec"] = (100 * agg.hits / agg.takes.clip(lower=1)).round(2)
    agg["takes_day"] = (agg.takes / agg.days).round(1)
    print(agg.sort_values("total", ascending=False).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
