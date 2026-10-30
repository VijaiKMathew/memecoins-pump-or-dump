"""Starter-1 port (parrotexplorator/pump-or-dump-1-minimal-submission).

Faithful to the kernel, adapted to repo paths:
- 6 features: n_curve, n_failed, n_pool (tape counts) + age_s + dev_balance + bundled_buys
- LGBMClassifier(300, lr=0.05, leaves=15, min_child=50), target max_x>=5, tp=5
- walk-forward last 7 train days, embargo mt<=val_min-7200, threshold=top-1% on last-5d cal
- final: fit all train, thr from train, per-token decide, write submission.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightgbm as lgb
import numpy as np
import pandas as pd

from qaggle.repo import repo_root

COST, K = 0.3, 5.0
WIN, EMBARGO, HOLD = 3600, 3600, 5
DATA = str(repo_root() / "data" / "competition")


def pnl(tp, max_x, final_x):
    tp = np.asarray(tp, float)
    hit = (np.asarray(max_x) >= tp) & (tp > 0)
    held = np.maximum(np.asarray(final_x) - 1 - COST, -1.0)
    return np.where(tp <= 0, 0.0, np.where(hit, tp - 1 - COST, held))


def tape(day, table):
    for path in (f"{DATA}/trades/day={day}/{table}.parquet", f"{DATA}/day_{day}_{table}.parquet"):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"tape missing for {day}/{table}")


def load_counts(train_days: set[str], test_days: set[str]) -> pd.DataFrame:
    parts = []
    for day in sorted(train_days | test_days):
        c = pd.read_parquet(tape(day, "pumpfun_all_swaps"), columns=["mint", "failed"])
        a = pd.read_parquet(tape(day, "pumpswap_all_swaps"), columns=["mint"])
        parts.append(pd.DataFrame({
            "n_curve": c[c.failed == 0].groupby("mint").size(),
            "n_failed": c[c.failed != 0].groupby("mint").size(),
            "n_pool": a.groupby("mint").size(),
        }))
        print(f"  counts {day}", flush=True)
    return pd.concat(parts).fillna(0).rename_axis("mint").reset_index()


FE = ["n_curve", "n_failed", "n_pool", "age_s", "dev_balance", "bundled_buys"]
LGB = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 50,
           "verbose": -1, "n_jobs": 4}


def fit_predict(trn, val):
    y = (trn.max_x.values >= K).astype(int)
    return lgb.LGBMClassifier(**LGB).fit(trn[FE].astype(float), y).predict_proba(val[FE].astype(float))[:, 1]


def buy_threshold(trn, q=1.0):
    d = sorted(trn.day.unique())
    cal = trn[trn.day >= d[-HOLD]]
    old = trn[(trn.day < d[-HOLD]) & (trn.mt <= cal.mt.min() - WIN - EMBARGO)]
    return float(np.quantile(fit_predict(old, cal), 1 - q / 100))


def decide(p, thr):
    return np.where(np.asarray(p) >= thr, K, 0.0)


def prep(df, cre, cnt):
    d = df.merge(cre, on="mint", how="left").merge(cnt, on="mint", how="left")
    d["age_s"] = d.mt - d.created_ts
    return d.sort_values("mt", kind="stable").reset_index(drop=True)


def main() -> int:
    train = pd.read_csv(f"{DATA}/train.csv")
    test = pd.read_csv(f"{DATA}/test.csv")
    cre = pd.read_csv(f"{DATA}/pumpfun_token_creation.csv",
                      usecols=["mint", "created_ts", "dev_balance", "bundled_buys", "bundle_size"]
                      ).drop_duplicates("mint")
    if "finalx" in train.columns:
        train = train.rename(columns={"finalx": "final_x"})
    for _d in (train, test):
        _d["day"] = pd.to_datetime(_d.mt, unit="s").dt.strftime("%Y-%m-%d")
    print(f"train {len(train)} over {train.day.nunique()} days, test {len(test)} on {test.day.iloc[0]}", flush=True)

    cnt = load_counts(set(train.day), set(test.day))
    TR, TE = prep(train, cre, cnt), prep(test, cre, cnt)

    days = sorted(TR.day.unique())
    rows = []
    for day in days[-7:]:
        val = TR[TR.day == day].reset_index(drop=True)
        trn = TR[(TR.day < day) & (TR.mt <= val.mt.min() - WIN - EMBARGO)]
        tp = decide(fit_predict(trn, val), buy_threshold(trn))
        s = pnl(tp, val.max_x.values, val.final_x.values)
        rows.append({"day": day, "tokens": len(val), "taken": int((tp > 0).sum()),
                         "hits": int((val.max_x.values[tp > 0] >= K).sum()), "pnl": round(float(s.sum()), 2)})
    WF = pd.DataFrame(rows)
    print(WF.to_string(index=False))
    print(f"\ntotal {WF.pnl.sum():+.2f} over {len(WF)} days, green {int((WF.pnl > 0).sum())}, "
          f"hit rate {100 * WF.hits.sum() / max(WF.taken.sum(), 1):.1f}%")

    tp = decide(fit_predict(TR, TE), buy_threshold(TR))
    out = repo_root() / "scratch" / "submission_starter1.csv"
    pd.DataFrame({"mint": TE.mint, "tp": tp}).to_csv(out, index=False)
    print(f"{out.name}: {len(tp)} rows, {int((tp > 0).sum())} bought at tp={K:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
