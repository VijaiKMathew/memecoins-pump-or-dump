"""Per-token EV policy with a calibrated miss-recovery model and continuation-consistent levels.

Why this shape (from the metric, not from a hunch):
    pnl(tp) = p_L * (L - 1.3) + (1 - p_L) * max(final_x - 1.3, -1)
The hit side is capped by the base rate (4.98% at 5x, 1.37% at 10x); the *loss* side is what
kills a trade, because a token that misses usually ends the hour near zero and takes the full
-1.0 floor. So the policy models both sides and picks the level with the best expected value.

Components, all fitted inside the fold:
  p_L        reach probability per level, Platt-calibrated on the trailing calibration slice
  continuation: P(reach L | reach 5) fitted on the resolved subpopulation, so the level
             probabilities are nested instead of independently drifting
  m_L        miss payoff (max(final_x - 1.3, -1)) regressed per level and shrunk toward the
             empirical miss mean with a weight chosen on the calibration slice, because an
             unshrunk miss model is systematically too optimistic
  decision   tp = argmax_L EV, taken only when EV > an absolute threshold (legal: no ranking,
             no per-day cap, no quantile of the evaluation day's own scores)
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
TAUS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _platt(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic Platt scaling (see qaggle.ev_engine.fit_platt)."""
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    return fit_platt(raw, y)


def _calibrate(raw: np.ndarray, platt: tuple[float, float]) -> np.ndarray:
    eps = 1e-6
    p = np.clip(raw, eps, 1 - eps)
    a, b = platt
    return _sigmoid(a * np.log(p / (1 - p)) + b)


def _clf(seed: int = 42) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                              min_child_samples=60, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, reg_lambda=6.0, n_jobs=4, verbose=-1,
                              random_state=seed)


def _reg(seed: int = 42) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15,
                             min_child_samples=120, reg_lambda=10.0, n_jobs=4, verbose=-1,
                             random_state=seed)


def run_fold(df: pl.DataFrame, feat_cols: list[str], day: str, cfg: dict) -> list[dict]:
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
    if train_m.sum() < 1000 or ev_m.sum() < 30:
        return []
    tr_days = sorted(set(day_col[train_m].tolist()))
    if len(tr_days) < 8:
        return []
    cal_days = set(tr_days[-5:])
    fit_m = train_m & np.isin(day_col, list(tr_days[:-5]))
    cal_m = train_m & np.isin(day_col, list(cal_days))
    all_tr = train_m & np.isin(day_col, list(tr_days))
    if fit_m.sum() < 800 or cal_m.sum() < 100:
        return []

    X = df.select(feat_cols).to_numpy().astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    levels = tuple(cfg["levels"])

    # ---- reach probabilities -------------------------------------------------
    p_cal: dict[float, np.ndarray] = {}
    p_ev: dict[float, np.ndarray] = {}
    base = 5.0
    if base in levels:
        m = _clf()
        m.fit(X[fit_m], (mx[fit_m] >= base).astype(int))
        raw_cal, raw_ev = m.predict_proba(X[cal_m])[:, 1], m.predict_proba(X[ev_m])[:, 1]
        platt_coef = _platt(raw_cal, (mx[cal_m] >= base).astype(float))
        p_cal[base], p_ev[base] = _calibrate(raw_cal, platt_coef), _calibrate(raw_ev, platt_coef)
    for L in levels:
        if L == base:
            continue
        if cfg.get("continuation", True):
            # P(reach L | reach base) on the resolved subpopulation
            sub_fit = fit_m & (mx >= base)
            sub_cal = cal_m & (mx >= base)
            if sub_fit.sum() < 80 or sub_cal.sum() < 20:
                continue
            mc = _clf()
            mc.fit(X[sub_fit], (mx[sub_fit] >= L).astype(int))
            raw_cal_c = mc.predict_proba(X[cal_m])[:, 1]
            raw_ev_c = mc.predict_proba(X[ev_m])[:, 1]
            plc = _platt(raw_cal_c, (mx[cal_m] >= L).astype(float))
            c_cal, c_ev = _calibrate(raw_cal_c, plc), _calibrate(raw_ev_c, plc)
        else:
            ml = _clf()
            ml.fit(X[fit_m], (mx[fit_m] >= L).astype(int))
            raw_cal, raw_ev = ml.predict_proba(X[cal_m])[:, 1], ml.predict_proba(X[ev_m])[:, 1]
            platt_l = _platt(raw_cal, (mx[cal_m] >= L).astype(float))
            c_cal, c_ev = _calibrate(raw_cal, platt_l), _calibrate(raw_ev, platt_l)
        if base in p_cal:
            p_cal[L] = p_cal[base] * c_cal
            p_ev[L] = p_ev[base] * c_ev
        else:
            p_cal[L], p_ev[L] = c_cal, c_ev

    # ---- miss payoff models, shrunk on the calibration slice ------------------
    miss_pay = np.maximum(fx - 1.3, -1.0)
    m_cal: dict[float, np.ndarray] = {}
    m_ev: dict[float, np.ndarray] = {}
    for L in levels:
        sub_fit = fit_m & (mx < L)
        sub_cal = cal_m & (mx < L)
        if sub_fit.sum() < 80:
            m_cal[L] = np.full(cal_m.sum(), -0.85)
            m_ev[L] = np.full(ev_m.sum(), -0.85)
            continue
        r = _reg()
        r.fit(X[sub_fit], miss_pay[sub_fit])
        pred_cal = np.clip(r.predict(X[cal_m]), -1.0, L - 1.3)
        pred_ev = np.clip(r.predict(X[ev_m]), -1.0, L - 1.3)
        base_mean = float(miss_pay[sub_cal].mean()) if sub_cal.sum() >= 30 else float(miss_pay[sub_fit].mean())
        # shrinkage weight chosen on the calibration slice (an unshrunk miss model is too optimistic)
        cal_idx = np.where(cal_m)[0]
        sub_cal_local = sub_cal[cal_idx]
        if sub_cal.sum() >= 30:
            pc = pred_cal[sub_cal_local]    # predictions for the calibration misses only
            target = miss_pay[cal_idx][sub_cal_local]
            grid = np.linspace(0.0, 1.0, 11)
            errs = [float(np.mean((base_mean + g * (pc - base_mean) - target) ** 2)) for g in grid]
            alpha = float(grid[int(np.argmin(errs))])
        else:
            alpha = 0.0
        m_cal[L] = base_mean + alpha * (pred_cal - base_mean)
        m_ev[L] = base_mean + alpha * (pred_ev - base_mean)

    # ---- expected value per level -------------------------------------------
    ev_cal = np.stack([p_cal[L] * (L - 1.3) + (1 - p_cal[L]) * m_cal[L] for L in levels], axis=1)
    ev_ev = np.stack([p_ev[L] * (L - 1.3) + (1 - p_ev[L]) * m_ev[L] for L in levels], axis=1)
    lv = np.array(levels)
    j_cal, j_ev = ev_cal.argmax(axis=1), ev_ev.argmax(axis=1)
    best_cal, best_ev = ev_cal.max(axis=1), ev_ev.max(axis=1)

    out = []
    for tau in TAUS:
        take_cal = best_cal > tau
        take_ev = best_ev > tau
        if take_cal.sum() >= 5:
            # calibration-slice precision for this threshold (diagnostic only)
            prec_cal = float(np.mean(mx[cal_m][take_cal] >= lv[j_cal][take_cal]))
        else:
            prec_cal = float("nan")
        tp = np.where(take_ev, lv[j_ev], 0.0)
        pnl = pnl_vectorized(tp, mx[ev_m], fx[ev_m])
        hits = int((mx[ev_m][take_ev] >= tp[take_ev]).sum()) if take_ev.any() else 0
        out.append({"day": day, "tau": tau, "takes": int(take_ev.sum()), "hits": hits,
                    "prec": round(hits / max(int(take_ev.sum()), 1), 4),
                    "prec_cal": round(prec_cal, 4) if prec_cal == prec_cal else None,
                    "pnl": round(float(pnl.sum()), 2)})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds", type=int, default=16)
    ap.add_argument("--fold-range", default="")
    ap.add_argument("--levels", default="5,7,10")
    ap.add_argument("--continuation", type=int, default=1)
    ap.add_argument("--window-days", type=int, default=30)
    ap.add_argument("--embargo-sec", type=int, default=7200)
    ap.add_argument("--out-prefix", default="wf_ev2")
    args = ap.parse_args(argv)
    cfg = {"levels": tuple(float(x) for x in args.levels.split(",") if x),
           "continuation": bool(args.continuation),
           "window_days": args.window_days, "embargo_sec": args.embargo_sec}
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
    print(f"levels={cfg['levels']} continuation={cfg['continuation']} "
          f"folds={days[0]}..{days[-1]} ({len(days)})", flush=True)
    rows = []
    t0 = time.time()
    for d in days:
        r = run_fold(df, feat_cols, d, cfg)
        rows.extend(r)
        if r:
            best = max(r, key=lambda x: x["pnl"])
            print(f"  {d} best(tau={best['tau']}) pnl={best['pnl']:+7.2f} takes={best['takes']}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(f"scratch/{args.out_prefix}_rows.csv", index=False)
    agg = R.groupby("tau").agg(folds=("day", "nunique"), takes=("takes", "sum"), hits=("hits", "sum"),
                               total=("pnl", "sum"), worst=("pnl", "min"),
                               green=("pnl", lambda s: int((s > 0).sum()))).reset_index()
    agg["takes_day"] = (agg.takes / agg.folds).round(2)
    agg["prec"] = (100 * agg.hits / agg.takes.clip(lower=1)).round(2)
    agg["pnl_per_take"] = (agg.total / agg.takes.clip(lower=1)).round(4)
    eb = []
    for tau, g in R.groupby("tau"):
        s = g["pnl"].sort_values(ascending=False)
        eb.append(dict(tau=tau, ex_best1=g.pnl.sum() - s.iloc[0]))
    agg = agg.merge(pd.DataFrame(eb), on="tau")
    print("\n=== EV thresholds ===")
    print(agg.sort_values("total", ascending=False).to_string(index=False))
    agg.to_csv(f"scratch/{args.out_prefix}_agg.csv", index=False)
    print(f"\nwall={time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
