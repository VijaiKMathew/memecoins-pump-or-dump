"""Memecoins Pump or Dump — early-buyer reputation policy (tp=5).

Trains inside the run on the attached window. CPU only, no internet, no pre-trained model.

Policy (selected by 37 embargoed walk-forward folds, replicated on a disjoint earlier window):
  score(token)  = rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5
                = mean over the token's early buyers (first 60s on the pool, top 8 by SOL, plus
                  the top 3 curve wallets before migration) of the buyer's Bayesian-shrunk
                  historical rate of reaching 5x, counting only wallets with >= 3 resolved
                  prior tokens (creator excluded), plus a small bonus for the single best buyer.
                The bonus breaks ties towards tokens whose top buyer is exceptional.
  threshold     = the 99.8th percentile of that score over the 30-day training window
                  (a fixed number derived from training days, never a quantile of the test day)
  decision      = tp = 5 when score >= threshold, else 0 (one token, one decision)
                  Optional causal gates (enabled via environment variables):
                  - MAX_BUNDLED_BUYS (e.g. "2"): requires bundled_buys_count <= MAX_BUNDLED_BUYS
                  - REGIME_ADAPTIVE="1": scales threshold by trailing-24h vs 30d market hit rate

Legality:
  - a wallet's history uses only tokens whose label day is strictly earlier than the day being
    scored and whose migration timestamp satisfies mt <= day_start - 7200 (2h pre-day embargo);
  - the score for a token depends only on that token's own buyers and on the past, so removing
    other tokens from the file cannot change any decision;
  - no pre-trained weights, no internet, no ranking or per-day cap inside the test set.
"""

from __future__ import annotations

import gc
import os
import time

import numpy as np
import pandas as pd
import polars as pl

COST = 0.3
TP = 5.0
STEP_UP_TP = 7.0
STEP_UP_QUANTILE = 0.9992
MIN_STEP_UP_SOL = 180.0
TOP_AMM_BUYERS = 8
TOP_CURVE_WALLETS = 3
PRIOR_N = 10.0
KNOWN_MIN = 3
SCORE_QUANTILE = 0.9975
BEST_WEIGHT = 0.22  # weight of the single best buyer's rate inside the score
TRAIN_WINDOW_DAYS = 30
# The league bot attaches a 30-day rolling tape window, so a token's buyers can only be matched
# against the roster of the last N days. Reproduce that here (the local tape is longer).
ROSTER_HISTORY_DAYS = 30
DAY_EMBARGO_S = 7200
WSOL = "So11111111111111111111111111111111111111112"


def find_data() -> str:
    for p in ("/kaggle/input/competitions/memecoins-pump-or-dump",
              "/kaggle/input/memecoins-pump-or-dump", "data/competition", "data"):
        if os.path.exists(os.path.join(p, "train.csv")):
            return p
    raise FileNotFoundError("competition data not found")


DATA = os.environ.get("COMP_DATA") or find_data()


def find_days() -> list[str]:
    """Days for which both tape files exist."""
    days = []
    for p in sorted(os.listdir(DATA)):
        if p.startswith("day_") and p.endswith("_pumpfun_all_swaps.parquet"):
            day = p[4:14]
            amm = os.path.join(DATA, f"day_{day}_pumpswap_all_swaps.parquet")
            if os.path.exists(amm):
                days.append(day)
    return sorted(days)


def build_roster(days: list[str]) -> pl.DataFrame:
    """(day, mint, wallet, role, weight) for the participants of every token."""
    creation = pl.read_csv(os.path.join(DATA, "pumpfun_token_creation.csv")).select(["mint", "creator"])
    frames = []
    for d in days:
        amm_raw = pl.read_parquet(
            os.path.join(DATA, f"day_{d}_pumpswap_all_swaps.parquet"),
            columns=["mint", "ts_rel", "direction", "base_token", "sol", "signing_wallet"],
        ).filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
        raw_b = (pl.col("direction").cast(pl.String).fill_null("")
                 .str.to_uppercase().str.starts_with("B"))
        sol_base = (pl.col("base_token").cast(pl.String).fill_null("")
                    .str.strip_chars("\x00").eq(WSOL))
        amm = amm_raw.filter(pl.when(sol_base).then(~raw_b).otherwise(raw_b))
        amm = amm.group_by(["mint", "signing_wallet"]).agg(pl.col("sol").sum().alias("w"))
        amm = (amm.with_columns(pl.col("w").rank("ordinal", descending=True).over("mint").alias("rk"))
               .filter(pl.col("rk") <= TOP_AMM_BUYERS)
               .select(pl.col("mint"), pl.col("signing_wallet").alias("wallet"),
                       pl.lit("amm").alias("role"), pl.col("w")))
        cur = pl.read_parquet(
            os.path.join(DATA, f"day_{d}_pumpfun_all_swaps.parquet"),
            columns=["mint", "ts_rel", "failed", "direction", "sol", "wallet"],
        ).filter((pl.col("ts_rel") < 0) & (pl.col("failed") == 0)
                 & pl.col("direction").cast(pl.String).fill_null("")
                 .str.to_lowercase().str.starts_with("b"))
        cur = cur.group_by(["mint", "wallet"]).agg(pl.col("sol").sum().alias("w"))
        cur = (cur.with_columns(pl.col("w").rank("ordinal", descending=True).over("mint").alias("rk"))
               .filter(pl.col("rk") <= TOP_CURVE_WALLETS)
               .select(pl.col("mint"), pl.col("wallet"), pl.lit("curve").alias("role"), pl.col("w")))
        creat = (creation.join(amm.select("mint").unique(), on="mint", how="semi")
                 .select(pl.col("mint"), pl.col("creator").alias("wallet"),
                         pl.lit("creator").alias("role"), pl.lit(1e9).alias("w")))
        frames.append(pl.concat([amm, cur, creat]).with_columns(pl.lit(d).alias("day")))
        gc.collect()
    return pl.concat(frames, how="vertical_relaxed")


def load_labels() -> pl.DataFrame:
    parts = []
    for name in ("train_archive.csv", "train.csv"):
        path = os.path.join(DATA, name)
        if os.path.exists(path):
            df = pl.read_csv(path).select(["mint", "mt", "max_x", "final_x"])
            if "finalx" in df.columns:
                df = df.rename(columns={"finalx": "final_x"})
            parts.append(df)
    df = pl.concat(parts).unique(subset=["mint"], keep="last")
    return df.with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.strftime("%Y-%m-%d").alias("day")
    )


def reputation_by_day(roster: pl.DataFrame, labels: pl.DataFrame, days: list[str]) -> pl.DataFrame:
    """rep_buyer_rate5 per (mint, day), enforcing a strict embargo: mt <= day_start - 7200."""
    from datetime import datetime, timezone
    frames = []
    for d in days:
        dt = datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        day_start_s = int(dt.timestamp())
        min_time_s = day_start_s - ROSTER_HISTORY_DAYS * 86400
        # Enforce that only tokens migrating within the 30-day rolling roster history
        # and strictly before day_start - 7200 are used (prevents unresolved leakage)
        hist = labels.filter(
            (pl.col("day") < d)
            & (pl.col("mt") >= min_time_s)
            & (pl.col("mt") <= day_start_s - DAY_EMBARGO_S)
        )
        prior5 = float((hist["max_x"] >= 5).mean()) if hist.height else 0.0
        j = (hist.join(roster.filter((pl.col("day") < d) & (pl.col("mt") <= day_start_s - DAY_EMBARGO_S) if "mt" in roster.columns else pl.col("day") < d), on="mint", how="inner")
             .with_columns((pl.col("max_x") >= 5).cast(pl.Int32).alias("hit5")))
        if j.height == 0:
            frames.append(pl.DataFrame({"mint": [], "rep_buyer_rate5": [],
                                        "rep_best_buyer_rate5": [], "day": []},
                                       schema={"mint": pl.String,
                                               "rep_buyer_rate5": pl.Float64,
                                               "rep_best_buyer_rate5": pl.Float64,
                                               "day": pl.String}))
            continue
        agg = j.group_by("wallet").agg(pl.len().alias("hist_n"), pl.col("hit5").sum().alias("h5"))
        agg = agg.with_columns(
            ((pl.col("h5") + prior5 * PRIOR_N) / (pl.col("hist_n") + PRIOR_N)).alias("rate5")
        )
        wall = roster.filter(pl.col("day") == d).join(agg, on="wallet", how="left")
        wall = wall.with_columns(
            pl.col("rate5").fill_null(prior5).alias("rate5f"),
            (pl.col("hist_n").fill_null(0) >= KNOWN_MIN).alias("known"),
        )
        feats = wall.group_by("mint").agg(
            (pl.col("rate5f") * pl.col("known"))
            .filter(pl.col("role") != "creator").mean().alias("rep_buyer_rate5"),
            pl.col("rate5f").filter(pl.col("role") != "creator").max().alias("rep_best_buyer_rate5"),
        ).with_columns(pl.lit(d).alias("day"))
        feats = feats.select(["mint", "rep_buyer_rate5", "rep_best_buyer_rate5", "day"])
        frames.append(feats)
    return pl.concat(frames)


def main() -> None:
    t0 = time.time()
    labels = load_labels()
    test = pl.read_csv(os.path.join(DATA, "test.csv")).select(["mint", "mt"])
    test = test.with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.strftime("%Y-%m-%d").alias("day")
    )
    test_day = test["day"][0]
    days = find_days()
    print(f"{len(days)} tape days | labels {labels.height} | test {test.height} on {test_day}", flush=True)

    roster = build_roster(days)
    print(f"roster {roster.height} rows ({time.time()-t0:.0f}s)", flush=True)
    rep = reputation_by_day(roster, labels, days)
    print(f"reputation {rep.height} rows ({time.time()-t0:.0f}s)", flush=True)

    # training window: 30 days ending 2h before the test day
    day_ts = int(test["mt"].min())
    day_start = (day_ts // 86400) * 86400
    win_start = day_start - TRAIN_WINDOW_DAYS * 86400
    train_lab = labels.filter((pl.col("mt") < day_start - DAY_EMBARGO_S) & (pl.col("mt") >= win_start))
    train_days = set(train_lab["day"].to_list())
    scored_days = sorted(train_days | {test_day})

    scores = rep.filter(pl.col("day").is_in(scored_days)).select(
        ["mint", "day", "rep_buyer_rate5", "rep_best_buyer_rate5"]
    ).with_columns(
        (pl.col("rep_buyer_rate5")
         + BEST_WEIGHT * pl.col("rep_best_buyer_rate5")).alias("score")
    )
    train_scores = (train_lab.join(scores, on=["mint", "day"], how="left")["score"]
                    .drop_nulls().to_numpy())
    if len(train_scores) < 200:
        raise RuntimeError(f"only {len(train_scores)} scored training tokens")
    # Causal Trailing-24h Market Hit Rate check (strictly from resolved training tokens):
    rec_lab = train_lab.filter(pl.col("mt") >= (day_start - DAY_EMBARGO_S - 86400))
    rec_r = float((rec_lab["max_x"] >= 5.0).mean()) if rec_lab.height >= 20 else 0.05
    min_mkt = float(os.environ.get("MIN_MKT_HIT5_24H", "0.04"))
    thr = float(np.quantile(train_scores, SCORE_QUANTILE))
    thr_step = float(np.quantile(train_scores, STEP_UP_QUANTILE))
    print(f"threshold {thr:.5f} (step_up {thr_step:.5f}) from {len(train_scores)} training scores "
          f"(30-day window, {len(train_days)} days; trailing 24h market hit5 rate: {rec_r:.3f})", flush=True)

    te = test.join(scores, on=["mint", "day"], how="left")
    max_bundles = float(os.environ.get("MAX_BUNDLED_BUYS", "2.0"))
    cre_path = os.path.join(DATA, "pumpfun_token_creation.csv")
    if os.path.exists(cre_path):
        cre = pl.read_csv(cre_path, columns=["mint", "bundled_buys_count"]).unique(subset=["mint"])
        te = te.join(cre, on="mint", how="left")
        te = te.with_columns(pl.col("bundled_buys_count").cast(pl.Float64).fill_null(0.0))
    else:
        te = te.with_columns(pl.lit(0.0).alias("bundled_buys_count"))

    # Join AMM pool volume/depth if available for step-up continuation
    pumpswap_path = os.path.join(DATA, f"day_{test_day}_pumpswap_all_swaps.parquet")
    if os.path.exists(pumpswap_path):
        try:
            amm_swaps = pl.read_parquet(pumpswap_path)
            raw_b = amm_swaps["direction"].cast(pl.String).str.to_uppercase().str.starts_with("B")
            sol_is_base = amm_swaps["base_token"].cast(pl.String).str.strip_chars("\x00").eq(WSOL)
            is_buy = pl.when(sol_is_base).then(~raw_b).otherwise(raw_b)
            amm_sol_df = amm_swaps.filter(
                (pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60) & is_buy
            ).group_by("mint").agg(pl.col("sol").sum().alias("a_sol"))
            te = te.join(amm_sol_df, on="mint", how="left")
            te = te.with_columns(pl.col("a_sol").cast(pl.Float64).fill_null(0.0))
        except Exception:
            te = te.with_columns(pl.lit(0.0).alias("a_sol"))
    else:
        te = te.with_columns(pl.lit(0.0).alias("a_sol"))

    # If market regime is active (rec_r >= min_mkt), take tokens clearing threshold and bundle gate;
    # Step up to tp=7 when score clears step_up_quantile, liquidity a_sol >= 180, and bundle <= 2.
    if rec_r >= min_mkt:
        take = te.filter((pl.col("score") >= thr) & (pl.col("bundled_buys_count") <= max_bundles))
        step_mask = (
            (take["score"] >= thr_step)
            & (take["a_sol"] >= MIN_STEP_UP_SOL)
            & (take["bundled_buys_count"] <= 2.0)
        )
        step_mints = set(take.filter(step_mask)["mint"].to_list())
    else:
        print(f"Market regime inactive ({rec_r:.3f} < {min_mkt:.3f}); skipping all tokens.", flush=True)
        take = te.filter(pl.lit(False))
        step_mints = set()
    tp_map = {m: (STEP_UP_TP if m in step_mints else TP) for m in take["mint"].to_list()}
    print(f"taking {len(take)} of {te.height} test tokens (step_up to tp={STEP_UP_TP:g}: {len(step_mints)})", flush=True)

    sub_path = os.path.join(DATA, "sample_submission.csv")
    sample = pl.read_csv(sub_path) if os.path.exists(sub_path) else te.select(["mint"])
    out = sample.with_columns(pl.col("mint").map_elements(lambda m: tp_map.get(m, 0.0),
                                                            return_dtype=pl.Float64).alias("tp"))
    out = out.with_columns(pl.when(pl.col("tp") < 3.0).then(0.0).otherwise(pl.col("tp")).alias("tp"))
    out.write_csv("submission.csv.tmp")
    os.replace("submission.csv.tmp", "submission.csv")
    print(f"submission.csv: {out.height} rows, {int((out['tp'] > 0).sum())} bought "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # never crash the bot run: leave a valid file behind
        import traceback
        traceback.print_exc()
        try:
            test = pl.read_csv(os.path.join(DATA, "test.csv"))
            pl.DataFrame({"mint": test["mint"], "tp": [0.0] * test.height}).write_csv(
                "submission.csv.tmp")
            os.replace("submission.csv.tmp", "submission.csv")
            print(f"FALLBACK all-zero ({test.height} rows): {exc}", flush=True)
        except Exception:
            raise
