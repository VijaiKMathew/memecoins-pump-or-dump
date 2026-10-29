"""Two-stage policy: exclude the dead population first, then score the survivors.

Stage 1 (exclusion): research-backed filters computed from the training fold only —
  early-buyer reputation (`rep_buyer_rate5`), curve age (`age_s`, instant fills die),
  bundle overhang (`bundled_buys_count`), failed-share, and the curve/AMM flow features.
Stage 2 (scoring): a gradient-boosted classifier per take-profit level on the survivors,
  Platt-calibrated on the trailing calibration slice; the depth threshold comes from that
  slice's score distribution, never from the evaluation day's own scores.

Every rule is one token at a time against a fixed threshold (no ranking, no cap, no
test-set quantile), so removing any other token from the day cannot change a decision.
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
LEVELS = (5.0, 7.0, 10.0)
DEPTHS = (0.002, 0.005, 0.01, 0.02, 0.05)

# stage-1 filter presets: (feature, keep "high"|"low", quantile of the training distribution)
PRESETS: dict[str, list[tuple[str, str, float]]] = {
    "none": [],
    "rep50": [("rep_buyer_rate5", "high", 0.50)],
    "rep75": [("rep_buyer_rate5", "high", 0.75)],
    "rep90": [("rep_buyer_rate5", "high", 0.90)],
    "rep95": [("rep_buyer_rate5", "high", 0.95)],
    "rep97": [("rep_buyer_rate5", "high", 0.97)],
    "rep99": [("rep_buyer_rate5", "high", 0.99)],
    "rep97_failed": [("rep_buyer_rate5", "high", 0.97), ("c_failed_share", "high", 0.75)],
    "rep97_best": [("rep_best_buyer_rate5", "high", 0.97)],
    "rep75_age": [("rep_buyer_rate5", "high", 0.75), ("age_s", "high", 0.20)],
    "rep50_failed": [("rep_buyer_rate5", "high", 0.50), ("c_failed_share", "high", 0.75)],
    "rep75_bundle": [("rep_buyer_rate5", "high", 0.75), ("bundled_buys_count", "low", 0.80)],
}


def _platt(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic log-loss Platt scaling (fixes F-23 probability-space lstsq bug)."""
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    return fit_platt(raw, y)


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _calibrate(raw: np.ndarray, platt: tuple[float, float]) -> np.ndarray:
    eps = 1e-6
    p = np.clip(raw, eps, 1 - eps)
    a, b = platt
    return _sig(a * np.log(p / (1 - p)) + b)


def filter_mask(train: pl.DataFrame, ev: pl.DataFrame, preset: str) -> tuple[np.ndarray, np.ndarray]:
    specs = PRESETS.get(preset, [])
    if not specs:
        return np.ones(train.height, dtype=bool), np.ones(ev.height, dtype=bool)
    tr_keep = np.ones(train.height, dtype=bool)
    ev_keep = np.ones(ev.height, dtype=bool)
    for col, side, q in specs:
        if col not in train.columns:
            continue
        vals = train[col].cast(pl.Float64).to_numpy()
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        cut = float(np.quantile(vals, 1 - q)) if side == "high" else float(np.quantile(vals, q))
        tv = train[col].cast(pl.Float64).to_numpy()
        evv = ev[col].cast(pl.Float64).to_numpy()
        tr_keep &= (tv >= cut) if side == "high" else (tv <= cut)
        ev_keep &= (evv >= cut) if side == "high" else (evv <= cut)
    return tr_keep, ev_keep


def run_fold(df: pl.DataFrame, feat_cols: list[str], day: str, preset: str, cfg: dict) -> list[dict]:
    mt = df["mt"].cast(pl.Int64).to_numpy()
    mx = df["max_x"].cast(pl.Float64).to_numpy()
    fx = df["final_x"].cast(pl.Float64).to_numpy()
    labeled = (df["is_test"].cast(pl.Int8).to_numpy() == 0) & np.isfinite(mx)
    day_col = df["day"].to_numpy()
    day_ts = int(pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])
    day_start = (day_ts // DAY) * DAY
    cutoff = day_start - float(cfg["embargo_sec"])
    win = day_start - float(cfg["window_days"]) * DAY

    train_m = labeled & (day_col < day) & (mt <= cutoff) & (mt >= win)
    ev_m = labeled & (day_col == day)
    if train_m.sum() < 500 or ev_m.sum() < 30:
        return []
    tr_days = sorted(set(day_col[train_m].tolist()))
    if len(tr_days) < 8:
        return []
    cal_days = set(tr_days[-5:])

    X = df.select(feat_cols).to_numpy().astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    out = []
    for L in LEVELS:
        fit_m = train_m & np.isin(day_col, list(tr_days[:-5]))
        cal_m = train_m & np.isin(day_col, list(cal_days))
        tr_keep, ev_keep = filter_mask(df.filter(pl.Series(fit_m)), df.filter(pl.Series(ev_m)), preset)
        fit_m = fit_m.copy()
        fit_m[np.where(fit_m)[0][~tr_keep]] = False
        ev_m2 = ev_m.copy()
        ev_m2[np.where(ev_m)[0][~ev_keep]] = False
        cal_m = cal_m.copy()
        if fit_m.sum() < 300 or cal_m.sum() < 50 or ev_m2.sum() < 10:
            continue
        y = (mx[fit_m] >= L).astype(int)
        if len(np.unique(y)) < 2:
            continue
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                               min_child_samples=40, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.7, reg_lambda=6.0, n_jobs=4, verbose=-1,
                               random_state=42)
        m.fit(X[fit_m], y)
        platt = _platt(m.predict_proba(X[cal_m])[:, 1], (mx[cal_m] >= L).astype(float))
        cal_s = _calibrate(m.predict_proba(X[cal_m])[:, 1], platt)
        mf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                                min_child_samples=40, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.7, reg_lambda=6.0, n_jobs=4, verbose=-1,
                                random_state=42)
        mf.fit(X[train_m & np.isin(day_col, list(tr_days))], (mx[train_m & np.isin(day_col, list(tr_days))] >= L).astype(int))
        ev_s = _calibrate(mf.predict_proba(X[ev_m2])[:, 1], platt)
        for q in DEPTHS:
            thr = float(np.quantile(cal_s, 1 - q))
            sel = ev_s >= thr
            if sel.sum() == 0:
                out.append({"day": day, "preset": preset, "tp": L, "q": q, "takes": 0,
                            "hits": 0, "prec": 0.0, "pnl": 0.0})
                continue
            tp = np.where(sel, L, 0.0)
            pnl = pnl_vectorized(tp, mx[ev_m2], fx[ev_m2])
            hits = int((mx[ev_m2][sel] >= L).sum())
            out.append({"day": day, "preset": preset, "tp": L, "q": q,
                        "takes": int(sel.sum()), "hits": hits,
                        "prec": round(hits / max(int(sel.sum()), 1), 4),
                        "pnl": round(float(pnl.sum()), 2)})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds", type=int, default=16)
    ap.add_argument("--presets", default="none,rep50,rep75,rep90,rep75_age,rep50_failed,rep75_bundle")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fold-range", default="", help="start:end indices into the labelled days (end-exclusive, negative allowed)")
    ap.add_argument("--out-prefix", default="wf_stage2", help="output file prefix in scratch/")
    args = ap.parse_args(argv)
    cfg = {"window_days": 30, "embargo_sec": 7200, "seed": args.seed}
    df = load_dataset()
    feat_cols = feature_columns(df)
    labeled_days = sorted({d for d, n in zip(df["day"].to_list(),
                                             (df["is_test"].cast(pl.Int8).to_numpy() == 0).tolist())
                           if n and d is not None})
    if args.fold_range:
        a, b = args.fold_range.split(":")
        days = labeled_days[int(a) if a else None:int(b) if b else None]
    else:
        days = labeled_days[-args.folds:]
    print(f"features={len(feat_cols)} rows={df.height} folds={days[0]}..{days[-1]}", flush=True)
    rows = []
    t0 = time.time()
    for preset in args.presets.split(","):
        for d in days:
            rows.extend(run_fold(df, feat_cols, d, preset, cfg))
        sub = [r for r in rows if r["preset"] == preset]
        if sub:
            print(f"  {preset}: {len(sub)} rows ({time.time()-t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(f"scratch/{args.out_prefix}_rows.csv", index=False)
    agg = R.groupby(["preset", "tp", "q"]).agg(folds=("day", "nunique"), takes=("takes", "sum"),
                                               hits=("hits", "sum"), total=("pnl", "sum"),
                                               worst=("pnl", "min"),
                                               green=("pnl", lambda s: int((s > 0).sum()))
                                               ).reset_index()
    eb = []
    for (p, t, q), g in R.groupby(["preset", "tp", "q"]):
        s = g["pnl"].sort_values(ascending=False)
        eb.append(dict(preset=p, tp=t, q=q, ex_best1=g.pnl.sum() - s.iloc[0],
                       ex_best2=g.pnl.sum() - s.iloc[:2].sum()))
    agg = agg.merge(pd.DataFrame(eb), on=["preset", "tp", "q"])
    agg["takes_day"] = (agg.takes / agg.folds).round(2)
    agg["prec"] = (100 * agg.hits / agg.takes.clip(lower=1)).round(2)
    agg["pnl_per_take"] = (agg.total / agg.takes.clip(lower=1)).round(4)
    agg = agg[agg.takes > 0]
    print("\n=== ranked by total ===")
    print(agg.sort_values("total", ascending=False).head(15).to_string(index=False))
    print("\n=== ranked by ex_best1 ===")
    print(agg.sort_values("ex_best1", ascending=False).head(12).to_string(index=False))
    print("\n=== ranked by pnl per take ===")
    print(agg.sort_values("pnl_per_take", ascending=False).head(12).to_string(index=False))
    agg.to_csv(f"scratch/{args.out_prefix}_agg.csv", index=False)
    print(f"\nwall={time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
