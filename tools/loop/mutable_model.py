"""MUTABLE TARGET: creation/migration LGBM with per-token EV tp selection. Edit me during loop."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl

from qaggle.metric import pnl_sum
from qaggle.repo import repo_root

BASE_FEATURES = [
    "curve_age", "log_curve_age",
    "bundled_buys", "bundled_buys_count", "bundle_size",
    "dev_balance", "log_dev",
    "gas_used", "amount_of_instructions",
    "direct_pf_invocation", "is_cashback_enabled",
    "sol_amount",
]

EXTRA_FEATURES = {
    "ratios": ["bundled_per_count", "dev_per_bundled", "sol_per_bundled"],
    "buckets": ["is_instant", "is_fast", "log_curve_age_sq"],
}

DEFAULT_CONFIG: dict = {
    "target_level": 5.0,
    "tp_levels": [5.0],
    "features": "base",
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "scale_pos_weight": 1.0,
    "e_loss": -0.8,
    "thr_grid": [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.28, 0.35],
    "seed": 42,
    "num_boost_round": 200,
    "drop_features": [],
}

_TAPE_CACHE: dict = {}


def enrich(df: pl.DataFrame, feature_set: str) -> pl.DataFrame:
    cols = [c for c in BASE_FEATURES if c in df.columns]
    out = df
    if feature_set in ("ratios", "full"):
        out = out.with_columns(
            (pl.col("bundled_buys") / (pl.col("bundled_buys_count") + 1)).alias("bundled_per_count"),
            (pl.col("dev_balance") / (pl.col("bundled_buys") + 1)).alias("dev_per_bundled"),
            (pl.col("sol_amount") / (pl.col("bundled_buys") + 1)).alias("sol_per_bundled"),
        )
        cols += EXTRA_FEATURES["ratios"]
    if feature_set == "full":
        out = out.with_columns(
            (pl.col("curve_age") <= 2).cast(pl.Int8).alias("is_instant"),
            ((pl.col("curve_age") > 2) & (pl.col("curve_age") <= 60)).cast(pl.Int8).alias("is_fast"),
            (pl.col("log_curve_age") ** 2).alias("log_curve_age_sq"),
        )
        cols += EXTRA_FEATURES["buckets"]
    return out, cols


def with_features(frame: pl.DataFrame, feature_set: str) -> tuple:
    root = repo_root()
    key = "static"
    if key not in _TAPE_CACHE:
        cre = pl.read_csv(
            root / "data/competition/pumpfun_token_creation.csv",
            columns=["mint", "created_ts", "bundled_buys", "bundled_buys_count",
                     "bundle_size", "dev_balance", "gas_used", "amount_of_instructions",
                     "direct_pf_invocation", "is_cashback_enabled"],
        )
        mig = pl.read_csv(
            root / "data/competition/pfamm_migrations.csv", columns=["mint", "sol_amount"]
        ).unique(subset=["mint"], keep="first")
        _TAPE_CACHE[key] = (cre, mig)
    cre, mig = _TAPE_CACHE[key]
    df = frame.join(cre, on="mint", how="left").join(mig, on="mint", how="left")
    df = df.with_columns(
        (pl.col("mt") - pl.col("created_ts")).clip(0, 10_000_000).alias("curve_age"),
    ).with_columns(
        (pl.col("curve_age") + 1).log1p().alias("log_curve_age"),
        (pl.col("dev_balance") + 1).log1p().alias("log_dev"),
    )
    return enrich(df, feature_set)


def fit_predict(pool_fit: pl.DataFrame, pool_cal: pl.DataFrame, test: pl.DataFrame, cfg: dict):
    tl = float(cfg["target_level"])
    tp_levels = [float(x) for x in cfg["tp_levels"]]
    f_fit, cols = with_features(pool_fit, cfg["features"])
    f_cal, _ = with_features(pool_cal, cfg["features"])
    f_te, _ = with_features(test, cfg["features"])
    for dropped in cfg.get("drop_features", []):
        if dropped in cols:
            cols = [c for c in cols if c != dropped]
    y_fit = (f_fit["max_x"] >= tl).cast(pl.Int8).to_numpy()
    X_fit = f_fit.select(cols).to_numpy()
    X_cal = f_cal.select(cols).to_numpy()
    X_te = f_te.select(cols).to_numpy()
    mx_cal = f_cal["max_x"].to_numpy()
    fx_cal = f_cal["final_x"].to_numpy()

    pos = max(1, int(y_fit.sum()))
    neg = max(1, len(y_fit) - pos)
    spw = cfg.get("scale_pos_weight", 1.0)
    if spw == "auto":
        spw = neg / pos
    params = {"objective": "binary", "metric": "auc", "verbosity": -1,
              "num_leaves": cfg["num_leaves"], "min_data_in_leaf": cfg["min_data_in_leaf"],
              "feature_fraction": cfg["feature_fraction"], "bagging_fraction": 0.8,
              "bagging_freq": 1, "seed": cfg.get("seed", 42), "scale_pos_weight": spw}
    model = lgb.train(params, lgb.Dataset(X_fit, label=y_fit),
                      num_boost_round=int(cfg.get("num_boost_round", 200)))
    p_cal = model.predict(X_cal)
    p_te = model.predict(X_te)

    # threshold + tp selection fixed on pool_cal only
    e_loss = float(cfg.get("e_loss", -0.8))
    best_thr, best_cfg_pnl = cfg["thr_grid"][0], -1e18
    best_tp_choice = tp_levels[0]
    for thr in cfg["thr_grid"]:
        if len(tp_levels) == 1:
            tps = np.where(p_cal >= thr, tp_levels[0], 0.0)
            pnl = pnl_sum(tps.tolist(), mx_cal.tolist(), fx_cal.tolist())
            if pnl > best_cfg_pnl:
                best_cfg_pnl, best_thr = pnl, thr
        else:
            # per-token EV: pick tp maximizing P(reach)* (tp-1.3) with P from calibrated p scaled per level
            # approximate P(reach L) = p_cal ** (log(L)/log(tl)) clipped (higher levels harder)
            cands = []
            for L in tp_levels:
                scale = np.log(L) / np.log(max(tl, 1.01))
                pL = np.clip(p_cal ** scale, 1e-6, 1 - 1e-6)
                ev = pL * (L - 1.3) + (1 - pL) * e_loss
                cands.append(ev)
            cands = np.stack(cands)
            best_idx = cands.argmax(axis=0)
            tps = np.array([tp_levels[i] if p_cal[j] >= thr else 0.0 for j, i in enumerate(best_idx)])
            pnl = pnl_sum(tps.tolist(), mx_cal.tolist(), fx_cal.tolist())
            if pnl > best_cfg_pnl:
                best_cfg_pnl, best_thr = pnl, thr
    # apply to test with frozen thr
    if len(tp_levels) == 1:
        tps_te = [tp_levels[0] if p >= best_thr else 0.0 for p in p_te]
    else:
        cands = []
        for L in tp_levels:
            scale = np.log(L) / np.log(max(tl, 1.01))
            pL = np.clip(p_te ** scale, 1e-6, 1 - 1e-6)
            cands.append(pL * (L - 1.3) + (1 - pL) * e_loss)
        cands = np.stack(cands)
        best_idx = cands.argmax(axis=0)
        tps_te = [tp_levels[i] if p_te[j] >= best_thr else 0.0 for j, i in enumerate(best_idx)]
    return tps_te, {"thr": best_thr, "cal_pnl": round(float(best_cfg_pnl), 2)}
