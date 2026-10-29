"""Honest walk-forward for a reputation-driven, per-token take-profit policy.

Protocol (no look-ahead anywhere):
  fold day d -> training window = 30 days ending 2h before d
  fit slice  = training days except the last 5
  cal slice  = last 5 training days (scored by the model fitted on fit slice)
  thresholds = quantiles of the cal-slice scores (never the fold day's own scores)
  models     = refitted on the whole training window for the fold-day prediction,
               with the Platt coefficients estimated on the cal slice
Per fold it evaluates a grid of (depth q, tp) so one pass yields the full picture.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from qaggle.dataset import feature_columns, load_dataset
from qaggle.ev_engine import fit_platt
from qaggle.metric import pnl_vectorized
from qaggle.repo import repo_root

DAY = 86400
NON_FEATURES = {"mint", "mt", "max_x", "final_x", "day", "is_test", "_maxx", "_fx"}
LEVELS = (5.0, 7.0, 10.0)
DEPTHS = (0.002, 0.005, 0.01, 0.02, 0.05)
ABS_CUTS = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def load() -> pl.DataFrame:
    return load_dataset()


def run_fold(df: pl.DataFrame, feat_cols: list[str], day: str, cfg: dict) -> list[dict]:
    mt = df["mt"].cast(pl.Int64).to_numpy()
    mx_all = df["max_x"].cast(pl.Float64).to_numpy()
    fx_all = df["final_x"].cast(pl.Float64).to_numpy()
    labeled = (df["is_test"].cast(pl.Int8).to_numpy() == 0) & np.isfinite(mx_all)
    day_col = df["day"].to_numpy()
    day_ts = int(pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])
    day_start = (day_ts // DAY) * DAY
    cutoff = day_start - float(cfg.get("embargo_sec", 7200))
    win = day_start - float(cfg.get("window_days", 30)) * DAY

    train = labeled & (day_col < day) & (mt <= cutoff) & (mt >= win)
    ev = labeled & (day_col == day)
    if train.sum() < 1000 or ev.sum() < 30:
        return []
    tr_days = sorted(set(day_col[train].tolist()))
    if len(tr_days) < 8:
        return []
    cal_days = set(tr_days[-5:])
    fit = train & np.isin(day_col, list(tr_days[:-5]))
    cal = train & np.isin(day_col, list(cal_days))

    X = df.select(feat_cols).to_numpy().astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    models, platt, cal_score = {}, {}, {}
    for L in LEVELS:
        y = (mx_all[fit] >= L).astype(int)
        if len(np.unique(y)) < 2:
            continue
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                               min_child_samples=60, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.7, reg_lambda=6.0, n_jobs=4, verbose=-1,
                               random_state=int(cfg.get("seed", 42)))
        m.fit(X[fit], y)
        p_cal_raw = m.predict_proba(X[cal])[:, 1]
        a, b = fit_platt(p_cal_raw, (mx_all[cal] >= L).astype(float))
        platt[L] = (a, b)
        models[L] = m
        cal_score[L] = _sigmoid(a * np.log(np.clip(p_cal_raw, 1e-6, 1 - 1e-6)
                                            / (1 - np.clip(p_cal_raw, 1e-6, 1 - 1e-6))) + b)

    if not models:
        return []
    # refit on the whole training window for the fold-day prediction
    final, ev_score = {}, {}
    for L, m in models.items():
        y = (mx_all[train] >= L).astype(int)
        if len(np.unique(y)) < 2:
            continue
        mf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                                min_child_samples=60, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.7, reg_lambda=6.0, n_jobs=4, verbose=-1,
                                random_state=int(cfg.get("seed", 42)))
        mf.fit(X[train], y)
        raw = mf.predict_proba(X[ev])[:, 1]
        a, b = platt[L]
        ev_score[L] = _sigmoid(a * np.log(np.clip(raw, 1e-6, 1 - 1e-6)
                                           / (1 - np.clip(raw, 1e-6, 1 - 1e-6))) + b)
        final[L] = mf

    # market state measured on the calibration slice (past-only, day level)
    mkt_col = "mkt_hit5_24h" if "mkt_hit5_24h" in df.columns else None
    mkt_state = float(np.median(df.filter(pl.Series(cal))[mkt_col].cast(pl.Float64).to_numpy())) \
        if mkt_col else float("nan")

    out = []
    for L in LEVELS:
        if L not in ev_score or L not in cal_score:
            continue
        rules = [(f"q{q}", float(np.quantile(cal_score[L], 1 - q))) for q in DEPTHS]
        rules += [(f"a{c}", c) for c in ABS_CUTS]
        for rule, thr in rules:
            sel = ev_score[L] >= thr
            csel = cal_score[L] >= thr
            miss = (float(np.mean(np.maximum(fx_all[cal][csel] - 1.3, -1.0)))
                    if csel.sum() >= 5 else -0.80)
            tp = np.where(sel, L, 0.0)
            pnl = pnl_vectorized(tp, mx_all[ev], fx_all[ev])
            hits = int((mx_all[ev][sel] >= L).sum())
            out.append({"day": day, "rule": rule, "q": rule, "tp": L,
                        "takes": int(sel.sum()), "hits": hits,
                        "prec": round(hits / max(int(sel.sum()), 1), 4),
                        "pnl": round(float(pnl.sum()), 2), "miss": round(miss, 4),
                        "mkt": round(mkt_state, 5)})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds", type=int, default=16)
    ap.add_argument("--window-days", type=int, default=30)
    ap.add_argument("--embargo-sec", type=int, default=7200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop-features", default="")
    args = ap.parse_args(argv)
    cfg = {"window_days": args.window_days, "embargo_sec": args.embargo_sec, "seed": args.seed}
    df = load()
    drop = {x for x in args.drop_features.split(",") if x}
    feat_cols = feature_columns(df, drop)
    labeled_days = sorted({d for d, n in zip(df["day"].to_list(),
                                             (df["is_test"].cast(pl.Int8).to_numpy() == 0).tolist())
                           if n and d is not None})
    days = labeled_days[-args.folds:]
    print(f"features={len(feat_cols)} folds={days[0]}..{days[-1]}", flush=True)
    rows = []
    t0 = time.time()
    for d in days:
        r = run_fold(df, feat_cols, d, cfg)
        rows.extend(r)
        if r:
            best = max(r, key=lambda x: x["pnl"])
            print(f"  {d} best(q={best['q']},tp={best['tp']:g}) pnl={best['pnl']:+7.2f} "
                  f"takes={best['takes']}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv("scratch/wf_rep_rows.csv", index=False)
    agg = R.groupby(["rule", "tp"]).agg(folds=("day", "nunique"), takes=("takes", "sum"),
                                        hits=("hits", "sum"), total=("pnl", "sum"),
                                        worst=("pnl", "min"),
                                        green=("pnl", lambda s: int((s > 0).sum()))
                                        ).reset_index()
    agg["takes_day"] = (agg.takes / agg.folds).round(2)
    agg["prec"] = (100 * agg.hits / agg.takes.clip(lower=1)).round(2)
    # ex-best-day robustness (failure atlas F-04)
    eb = []
    for (rule, tp), g in R.groupby(["rule", "tp"]):
        s = g["pnl"].sort_values(ascending=False)
        eb.append({"rule": rule, "tp": tp,
                   "ex_best1": g.pnl.sum() - s.iloc[0], "ex_best2": g.pnl.sum() - s.iloc[:2].sum()})
    EB = pd.DataFrame(eb)
    agg = agg.merge(EB, on=["rule", "tp"])
    print("\n=== (rule, tp) over walk-forward ===")
    print(agg.sort_values("total", ascending=False).to_string(index=False))
    print("\n=== ranked by ex-best-1 (robustness) ===")
    print(agg.sort_values("ex_best1", ascending=False).head(12).to_string(index=False))
    agg.to_csv("scratch/wf_rep_agg.csv", index=False)
    print(f"\nwall={time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
