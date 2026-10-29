"""EXP-004: EXP-003 snapshots + creator/wallet resolved-reputation features.

Reputation is computed per calendar day D from labels of tokens with
`label_day < D` only (strict full-day embargo, stronger than 2h), so every
training row carries its own as-of history and eval rows never see the
current day.

Usage:
  uv run python tools/eval/experiments/exp004_rep.py --margin 0.25
  uv run python tools/eval/experiments/exp004_rep.py --margin 0.25 --submit
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import polars as pl

def _find_repo() -> Path:
    for cand in Path(__file__).resolve().parents:
        if (cand / "pyproject.toml").is_file():
            return cand
    return Path(__file__).resolve().parents[2]


REPO = _find_repo()
sys.path.insert(0, str(REPO))

from qaggle.features import WSOL, build_day  # noqa: E402
from qaggle.metric import pnl_single  # noqa: E402

LEVELS = (3.0, 5.0, 8.0)
TOP_AMM_BUYERS = 8
TOP_CURVE_WALLETS = 3
PRIOR_N = 10.0
EVAL_DAYS = 14


def data_root() -> Path:
    import os

    override = os.environ.get("QAGGLE_DATA_ROOT")
    if override:
        return Path(override).expanduser().resolve() / "competition"
    return REPO / "data" / "competition"


def _valid_parquet(path: Path) -> bool:
    try:
        pl.read_parquet(path, n_rows=1)
        return True
    except Exception:
        return False


def tape_days() -> list[str]:
    """Complete, parseable days covered by train/test labels."""
    p = data_root()
    pf = {x.name.split("_")[1] for x in p.glob("day_*_pumpfun_all_swaps.parquet")}
    ps = {x.name.split("_")[1] for x in p.glob("day_*_pumpswap_all_swaps.parquet")}
    days = []
    for d in sorted(pf & ps):
        if d > "2026-10-26":
            continue
        if _valid_parquet(p / f"day_{d}_pumpfun_all_swaps.parquet") and _valid_parquet(p / f"day_{d}_pumpswap_all_swaps.parquet"):
            days.append(d)
    return days


def day_of_mt(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.date().dt.to_string("%Y-%m-%d").alias("day")
    )


def load_labels() -> pl.DataFrame:
    parts = []
    for name in ("train_archive.csv", "train.csv"):
        p = data_root() / name
        df = pl.read_csv(p).select(["mint", "mt", "max_x", "final_x"]).with_columns(pl.lit(name).alias("src"))
        parts.append(df)
    df = pl.concat(parts).unique(subset=["mint"], keep="last")
    return day_of_mt(df)


def build_roster(days: list[str]) -> pl.DataFrame:
    """(day, mint, wallet, role, weight) for participants of every token."""
    cache = REPO / "data" / "processed" / "exp004_roster_v2.parquet"
    if cache.is_file():
        return pl.read_parquet(cache)
    creation = pl.read_csv(data_root() / "pumpfun_token_creation.csv").select(["mint", "creator"])
    frames = []
    for d in days:
        amm_raw = pl.read_parquet(
            data_root() / f"day_{d}_pumpswap_all_swaps.parquet",
            columns=["mint", "ts_rel", "direction", "base_token", "sol", "signing_wallet"],
        ).filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
        raw_b = pl.col("direction").cast(pl.String).fill_null("").str.to_uppercase().str.starts_with("B")
        sol_base = pl.col("base_token").cast(pl.String).fill_null("").str.strip_chars("\x00").eq(WSOL)
        amm = amm_raw.filter(pl.when(sol_base).then(~raw_b).otherwise(raw_b))
        amm = amm.group_by(["mint", "signing_wallet"]).agg(pl.col("sol").sum().alias("w"))
        amm = (
            amm.with_columns(pl.col("w").rank("ordinal", descending=True).over("mint").alias("rk"))
            .filter(pl.col("rk") <= TOP_AMM_BUYERS)
            .select(pl.col("mint"), pl.col("signing_wallet").alias("wallet"), pl.lit("amm").alias("role"), pl.col("w"))
        )
        cur = pl.read_parquet(
            data_root() / f"day_{d}_pumpfun_all_swaps.parquet",
            columns=["mint", "ts_rel", "failed", "direction", "sol", "wallet"],
        ).filter(
            (pl.col("ts_rel") < 0)
            & (pl.col("failed") == 0)
            & pl.col("direction").cast(pl.String).fill_null("").str.to_lowercase().str.starts_with("b")
        )
        cur = cur.group_by(["mint", "wallet"]).agg(pl.col("sol").sum().alias("w"))
        cur = (
            cur.with_columns(pl.col("w").rank("ordinal", descending=True).over("mint").alias("rk"))
            .filter(pl.col("rk") <= TOP_CURVE_WALLETS)
            .select(pl.col("mint"), pl.col("wallet"), pl.lit("curve").alias("role"), pl.col("w"))
        )
        creat = creation.join(amm.select("mint").unique(), on="mint", how="semi").select(
            pl.col("mint"), pl.col("creator").alias("wallet"), pl.lit("creator").alias("role"), pl.lit(1e9).alias("w")
        )
        part = pl.concat([amm, cur, creat]).with_columns(pl.lit(d).alias("day"))
        frames.append(part)
        print(f"roster {d}: {part.height} rows", flush=True)
    roster = pl.concat(frames)
    cache.parent.mkdir(parents=True, exist_ok=True)
    roster.write_parquet(cache)
    return roster


def reputation_for_day(roster: pl.DataFrame, labels: pl.DataFrame, d: str) -> pl.DataFrame:
    """Per-mint reputation features as of day d (labels strictly before d with 2h embargo)."""
    day_ts = int(pl.Series([d]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])
    day_start = (day_ts // 86400) * 86400
    cutoff = day_start - 7200
    hist = labels.filter((pl.col("day") < d) & (pl.col("mt") <= cutoff))
    prior = {
        L: float((hist["max_x"] >= L).mean()) if hist.height else 0.0 for L in LEVELS
    }
    r = roster.filter(pl.col("day") == d)
    j = (
        hist.join(roster.filter(pl.col("day") < d), on="mint", how="inner")
        .with_columns(
            *[(pl.col("max_x") >= L).alias(f"hit{int(L)}") for L in LEVELS],
            pl.max_horizontal(pl.col("final_x") - 1.3, pl.lit(-1.0)).alias("pay_miss"),
            (pl.col("max_x") - 1.3).alias("pay_win"),
        )
    )
    agg = j.group_by("wallet").agg(
        pl.len().alias("hist_n"),
        pl.col("hit3").sum().alias("h3"),
        pl.col("hit5").sum().alias("h5"),
        pl.col("hit8").sum().alias("h8"),
        (pl.col("max_x").log() + 1e-9).mean().alias("mean_logmax"),
        pl.col("pay_win").mean().alias("mean_pay"),
    )
    for L in LEVELS:
        agg = agg.with_columns(
            ((pl.col(f"h{int(L)}") + prior[L] * PRIOR_N) / (pl.col("hist_n") + PRIOR_N)).alias(f"rate{int(L)}")
        )
    wall = r.join(agg, on="wallet", how="left")
    buyer_w = pl.when(pl.col("role") != "creator").then(pl.col("w")).otherwise(0.0)
    wall = wall.with_columns(
        pl.col("rate5").fill_null(prior[5]).alias("rate5f"),
        pl.col("rate3").fill_null(prior[3]).alias("rate3f"),
        pl.col("rate8").fill_null(prior[8]).alias("rate8f"),
        pl.col("mean_pay").fill_null(-0.5).alias("mean_payf"),
        (pl.col("hist_n").fill_null(0) >= 3).alias("known"),
        (buyer_w / (buyer_w.sum().over("mint") + 1e-9)).alias("share"),
    )
    feats = wall.group_by("mint").agg(
        pl.col("hist_n").max().alias("rep_wallet_n_max"),
        pl.col("known").mean().alias("rep_known_share"),
        (pl.col("known") & (pl.col("role") == "amm")).mean().alias("rep_amm_known_share"),
        (pl.col("rate5f") * pl.col("known")).filter(pl.col("role") != "creator").mean().alias("rep_buyer_rate5"),
        (pl.col("rate5f") * pl.col("known")).filter(pl.col("role") == "amm").mean().alias("rep_amm_rate5"),
        (pl.col("rate5f") * pl.col("known")).filter(pl.col("role") == "creator").mean().alias("rep_creator_rate5"),
        (pl.col("rate3f") * pl.col("known")).filter(pl.col("role") == "creator").mean().alias("rep_creator_rate3"),
        (pl.col("rate8f") * pl.col("known")).filter(pl.col("role") == "creator").mean().alias("rep_creator_rate8"),
        (pl.col("rate5f").filter(pl.col("role") != "creator")).max().alias("rep_best_buyer_rate5"),
        (pl.col("share") * pl.col("rate5f")).filter(pl.col("role") != "creator").sum().alias("rep_wshare_rate5"),
        (pl.col("mean_payf") * pl.col("known")).filter(pl.col("role") == "creator").mean().alias("rep_creator_pay"),
        pl.col("hist_n").filter(pl.col("role") == "creator").max().alias("rep_creator_n"),
    ).with_columns(pl.lit(d).alias("day"))
    mkt = (
        hist.with_columns(pl.from_epoch(pl.col("mt"), time_unit="s").dt.epoch("s").alias("ts"))
        .sort("ts")
    )
    mx = mkt["ts"].to_numpy() if mkt.height else np.array([])
    h5 = (mkt["max_x"] >= 5).to_numpy() if mkt.height else np.array([])
    reg = {}
    for label, secs in (("6h", 6 * 3600), ("24h", 86400), ("3d", 3 * 86400)):
        mask = mx >= (cutoff - secs)
        reg[f"mkt_n_{label}"] = float(mask.sum())
        reg[f"mkt_hit5_{label}"] = float(h5[mask].mean()) if mask.sum() else prior[5]
    feats = feats.with_columns([pl.lit(v).alias(k) for k, v in reg.items()])
    for L in LEVELS:
        feats = feats.with_columns(pl.lit(prior[L]).alias(f"prior{L}"))
    return feats


def build_base(days: list[str]) -> pl.DataFrame:
    labels = load_labels()
    test = day_of_mt(pl.read_csv(data_root() / "test.csv"))
    frames = []
    cache_dir = REPO / "data" / "processed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for d in days:
        cached = cache_dir / f"exp004_base_v2_{d}.parquet"
        if cached.is_file():
            frames.append(pl.read_parquet(cached))
            continue
        tr = labels.filter(pl.col("day") == d).select(["mint", "mt", "max_x", "final_x"])
        te = test.filter(pl.col("day") == d).select(["mint", "mt"])
        mt_rows = pl.concat([
            tr.select(["mint", "mt"]).with_columns(pl.lit(0).alias("is_test")),
            te.select(["mint", "mt"]).with_columns(pl.lit(1).alias("is_test")),
        ])
        if mt_rows.height == 0:
            continue
        snap = build_day(mt_rows.select(["mint", "mt"]), data_root() / f"day_{d}_pumpfun_all_swaps.parquet",
                         data_root() / f"day_{d}_pumpswap_all_swaps.parquet",
                         data_root() / "pumpfun_token_creation.csv")
        snap = snap.join(mt_rows, on=["mint", "mt"], how="left").join(
            tr, on=["mint", "mt"], how="left").with_columns(pl.lit(d).alias("day"))
        snap.write_parquet(cached)
        frames.append(snap)
        print(f"base {d}: {snap.shape}", flush=True)
    return pl.concat(frames, how="vertical_relaxed")


NON_FEATURES = {"mint", "mt", "max_x", "final_x", "day", "is_test", "_maxx", "_fx", "_curve_last_ts"}


def feature_names(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURES]


def fit_predict(train: pl.DataFrame, pred: pl.DataFrame, feats: list[str], margin: float,
                policy: str = "margin", quantile: float = 0.01,
                cal: pl.DataFrame | None = None) -> pl.DataFrame:
    """Fit once; if policy=quantile, the threshold comes from `cal` rows scored
    by the same model (out-of-sample, train-day-only)."""
    from lightgbm import LGBMClassifier, LGBMRegressor
    X = train.select(feats).to_numpy().astype(np.float32)
    y = train["max_x"].to_numpy()
    Xp = pred.select(feats).to_numpy().astype(np.float32)
    miss_all = np.maximum(train["final_x"].to_numpy() - 1.3, -1.0)

    if policy == "quantile":
        sc = cal if cal is not None else train
        Xs = sc.select(feats).to_numpy().astype(np.float32)
        score_sets = [Xp, Xs]
    else:
        score_sets = [Xp]
    blocks = []
    for Xm in score_sets:
        probs, miss = [], []
        for L in LEVELS:
            yb = (y >= L).astype(int)
            m = LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31,
                               min_child_samples=60, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.7, reg_lambda=6.0, random_state=0,
                               verbose=-1, n_jobs=4)
            m.fit(X, yb)
            probs.append(m.predict_proba(Xm)[:, 1])
            mask = y < L
            r = LGBMRegressor(n_estimators=180, learning_rate=0.05, num_leaves=7,
                              min_child_samples=120, reg_lambda=10.0, random_state=0,
                              verbose=-1, n_jobs=4)
            r.fit(X[mask], miss_all[mask])
            miss.append(np.clip(r.predict(Xm), -1.0, L - 1.3))
        evs = np.stack([probs[i] * (L - 1.3) + (1 - probs[i]) * miss[i]
                        for i, L in enumerate(LEVELS)])
        blocks.append((evs.argmax(axis=0), evs.max(axis=0)))

    j_eval, best_eval = blocks[0]
    if policy == "quantile":
        thr = float(np.quantile(blocks[1][1], 1.0 - quantile))
    else:
        thr = margin
    tp = np.where(best_eval > thr, np.array(LEVELS)[j_eval], 0.0)
    return pred.with_columns(pl.Series("tp", tp), pl.Series("ev", best_eval))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--policy", choices=("margin", "quantile"), default="margin")
    ap.add_argument("--quantile", type=float, default=0.01)
    ap.add_argument("--hold-days", type=int, default=3)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO / "scratch" / "exp004_results.csv")
    args = ap.parse_args(argv)

    days = tape_days()
    labels = load_labels()
    labeled = sorted(days)
    base = build_base(labeled)
    base = base.with_columns(
        pl.col("max_x").cast(pl.Float32).alias("_maxx"),
        pl.col("final_x").cast(pl.Float32).alias("_fx"),
    )
    roster = build_roster(labeled)
    rep = pl.concat([reputation_for_day(roster, labels, d) for d in labeled])
    ds = base.join(rep, on=["mint", "day"], how="left")
    feats = feature_names(ds)
    print(f"features: {len(feats)}")

    train_days = [d for d in labeled if ds.filter((pl.col("day") == d) & (pl.col("is_test") == 0)).height > 0]
    eval_days = train_days[-EVAL_DAYS:]
    rows = []
    for d in eval_days:
        hist = [k for k in train_days if k < d]
        if len(hist) < 7:
            continue
        fit_days, cal_days = hist[:-args.hold_days], hist[-args.hold_days:]
        tr = ds.filter((pl.col("day").is_in(fit_days)) & (pl.col("is_test") == 0)).filter(
            pl.col("_maxx").is_not_null())
        cal = ds.filter((pl.col("day").is_in(cal_days)) & (pl.col("is_test") == 0)).filter(
            pl.col("_maxx").is_not_null())
        ev = ds.filter(pl.col("day") == d)
        dec = fit_predict(tr, ev, feats, args.margin, args.policy, args.quantile, cal)
        takes = int((dec["tp"] > 0).sum())
        pnl = sum(pnl_single(t, mx, fx) for t, mx, fx in
                  zip(dec["tp"], dec["_maxx"], dec["_fx"]) if t > 0 and mx is not None)
        hits = sum(t <= mx for t, mx in zip(dec["tp"], dec["_maxx"]) if t > 0 and mx is not None)
        rows.append({"day": d, "takes": takes, "hits": hits, "sum_pnl": pnl})
        print(rows[-1], flush=True)
    s = sum(r["sum_pnl"] for r in rows)
    worst = min(r["sum_pnl"] for r in rows)
    print(f"EXP-004 policy={args.policy} margin={args.margin} q={args.quantile}: folds={len(rows)} sum={s:.2f} worst={worst:.2f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(str(r) for r in rows) + "\n")

    if args.submit:
        tr_all = ds.filter((pl.col("is_test") == 0) & pl.col("_maxx").is_not_null())
        test_snap = ds.filter(pl.col("is_test") == 1)
        dec = fit_predict(tr_all, test_snap, feats, args.margin, args.policy, args.quantile)
        sample = pl.read_csv(data_root() / "sample_submission.csv")
        tp_map = dict(zip(dec["mint"].to_list(), dec["tp"].to_list()))
        out_csv = REPO / "scratch" / "submission_exp004.csv"
        with out_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["mint", "tp"])
            for m in sample["mint"].to_list():
                v = float(tp_map.get(m, 0.0))
                w.writerow([m, int(round(v)) if v > 0 else 0])
        print(f"wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
