"""Starter-2 model: 5-seed binary + two-stage cascade, embargoed daily walk-forward, tp=5.

Ported from parrotexplorator/pump-or-dump-2-full-feature-model (cells 9 and 13).
Decision rule is per-token against a threshold set from training days only.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightgbm as lgb
import numpy as np
import pandas as pd

from qaggle.repo import repo_root
from tools.eval.starter2_features import (
    EMBARGO,
    WIN,
    K,
    build_frames,
    day_list,
    pnl,
)

LGB = {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 40,
           "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7, "verbose": -1, "n_jobs": 4}
SEEDS = [0, 1, 2, 3, 4]
HOLD = 5


def thresholds(predict, trn, qs):
    d = sorted(trn.day.unique())
    cal = trn[trn.day >= d[-HOLD]].reset_index(drop=True)
    old = trn[(trn.day < d[-HOLD]) & (trn.mt <= cal.mt.min() - WIN - EMBARGO)]
    p = np.asarray(predict(old, cal))
    return {q: float(np.quantile(p, 1 - q / 100)) for q in qs}


def binary(cols_):
    def f(trn, val):
        y = (trn.max_x.values >= K).astype(int)
        return np.mean([lgb.LGBMClassifier(random_state=s, **LGB)
                        .fit(trn[cols_].astype(float), y)
                        .predict_proba(val[cols_].astype(float))[:, 1] for s in SEEDS], axis=0)
    return f


def cascade(cols_, kill=1.5):
    def f(trn, val):
        X, Xv = trn[cols_].astype(float), val[cols_].astype(float)
        alive = trn.max_x.values >= kill
        p_alive = np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(X, alive.astype(int))
                           .predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
        if alive.sum() < 500:
            return p_alive
        y2 = (trn.max_x.values[alive] >= K).astype(int)
        p2 = np.mean([lgb.LGBMClassifier(random_state=s, **LGB).fit(X[alive], y2)
                      .predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
        return p_alive * p2
    return f


def walk(predict, TR, days, START, qs=(0.5, 1, 2, 5)):
    rows = []
    for day in days[START:]:
        val = TR[TR.day == day]
        trn = TR[(TR.day < day) & (TR.mt <= val.mt.min() - WIN - EMBARGO)]
        if len(trn) < 1500 or len(val) < 50 or trn.day.nunique() <= HOLD + 5:
            continue
        v = val.reset_index(drop=True)
        thr = thresholds(predict, trn, qs)
        p = np.asarray(predict(trn, v))
        for q in qs:
            buy = p >= thr[q]
            tp = np.where(buy, K, 0.0)
            rows.append({"day": day, "q": q, "n": int(buy.sum()),
                             "hits": int((v.max_x.values[buy] >= K).sum()),
                             "score": float(pnl(tp, v.max_x.values, v.final_x.values).sum())})
        print(f"  wf {day} done", flush=True)
    return pd.DataFrame(rows)


def report(R, label):
    print(f"\n=== {label} ===")
    for q, g in R.groupby("q"):
        print(f"  depth {q:>4}% | {g.n.mean():5.1f}/day | precision {100*g.hits.sum()/max(g.n.sum(),1):5.2f}% "
              f"| total {g.score.sum():+7.1f} | green {int((g.score>0).sum())}/{len(g)}")
    return R


def main(argv: list[str] | None = None) -> int:
    do_wf = "--wf" in (argv or sys.argv[1:])
    root = repo_root()
    days_avail = day_list()
    print(f"{len(days_avail)} tape days available", flush=True)
    TR, TE, FE, ALL = build_frames(days_avail)
    print(f"train {TR.shape} test {TE.shape} | {len(FE)} base + 6 rep", flush=True)
    print(f"test coverage amm_n={TE['amm_n'].notna().mean():.3f} w_known={TE['w_known'].notna().mean():.3f}", flush=True)

    if do_wf:
        days = sorted(TR.day.unique())
        START = max(10, len(days) - 16)
        report(walk(binary(FE), TR, days, START), "tape + launch, binary")
        report(walk(binary(ALL), TR, days, START), "+ reputation")
        report(walk(cascade(ALL), TR, days, START), "+ reputation, cascade")

    q_arg = next((a.split("=")[1] for a in (argv or sys.argv[1:]) if a.startswith("--q=")), None)
    Q = float(q_arg) if q_arg else 1.0
    model = cascade(ALL)
    thr = thresholds(model, TR, (Q,))[Q]
    p_te = np.asarray(model(TR, TE))
    tp = np.where(p_te >= thr, K, 0.0)
    suffix = "" if Q == 1.0 else f"_q{Q:g}"
    out = root / "scratch" / f"submission_starter2{suffix}.csv"
    pd.DataFrame({"mint": TE.mint, "tp": tp}).to_csv(out, index=False)
    print(f"\n{out.name}: {len(tp)} rows, buying {int((tp > 0).sum())} at tp={K} (thr={thr:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
