"""Memecoins Pump or Dump — v28 Swarm Command & Loop Engineering Policy
(Public LB Top-10 Convexity Hunter + Private LB Top-10 Shakeup-Proof Portfolio).

Trains inside the run on the attached window. CPU only, no internet, no pre-trained model.
Supports `MEMECOINS_TRACK` ("private" default for 14-Day Bot League safety, "public" for Single-Day Public LB burst).

Legality:
  - strictly causal 2h pre-day embargo (mt <= day_start - 7200);
  - one token, one decision (100% batch-invariant);
  - no pre-trained weights, no internet, no test-day quantiles or daily take caps.
"""

from __future__ import annotations

import gc
import math
import os
import time

import numpy as np
import pandas as pd
import polars as pl

COST = 0.3
TP = 5.0
COMPRESSED_BASE_TP = 4.8
ABSORPTION_TP = 6.0
STEP_UP_TP = 8.0
MEGA_HIGH_CONV_TP = 19.5
MEGA_HIGH_CONV_MIN_SOL = 700.0
MEGA_HIGH_CONV_MIN_WALLETS = 180
MEGA_HIGH_CONV_MIN_OBI = 0.55
GOLDILOCKS_MAX_SOL = 550.0
GOLDILOCKS_TP_LOW_OBI = 11.0
GOLDILOCKS_TP_HIGH_OBI = 25.0
GOLDILOCKS_PRIVATE_TP_HIGH_OBI = 21.0
GOLDILOCKS_PRIVATE_CEIL_TP = 22.5
GOLDILOCKS_OBI_CUT = 0.55
SUPER_GOLDILOCKS_QUANTILE = 0.9996
SUPER_GOLDILOCKS_MIN_SOL = 200.0
SUPER_GOLDILOCKS_MAX_SOL = 430.0
SUPER_GOLDILOCKS_MIN_OBI = 0.57
SUPER_GOLDILOCKS_MIN_WALLETS = 130
SUPER_GOLDILOCKS_MAX_DD = 0.995
SUPER_GOLDILOCKS_MAX_EXIT = 0.05
SUPER_GOLDILOCKS_TP = 31.0
BALLISTIC_KAPPA = 1.35
BALLISTIC_MAX_TP = 38.0
BALLISTIC_PRIVATE_MAX_TP = 31.0
HAWKES_BREAKOUT_TP = 15.0
HAWKES_PUBLIC_TP = 15.5
HAWKES_BREAKOUT_MIN_OBI = 0.75
HAWKES_BREAKOUT_MIN_WALLETS = 120
HAWKES_BREAKOUT_MAX_EXIT = 0.05
STEP_UP_QUANTILE = 0.9992
MIN_STEP_UP_SOL = 180.0
MIN_BASE_SOL = 85.0
MIN_A_DD_FLOOR = 0.75
MIN_A_DD_MEGA_SOL = 550.0
MIN_A_DD_MEGA_FLOOR = 0.50
MAX_A_TOP1_SPOOF = 0.80
BASE_MAX_LATE_BUY_SHARE = 0.65
MIN_NET_CHURN_RATIO = 0.015
MIN_NET_CHURN_SOL_EXEMPT = 100.0
MIN_HAWKES_OBI_FLOOR = 0.0
MAX_HAWKES_OBI_SPOOF = 0.95
MAX_CURVE_EXIT_SHARE = 0.25
ABSORPTION_MAX_EXIT_SHARE = 0.40
ABSORPTION_MIN_SOL = 700.0
ABSORPTION_MIN_DD = 0.97
STEP_UP_MAX_CURVE_EXIT_SHARE = 0.20
MIN_LATE_BUY_SHARE = 0.35
MIN_NET_HOLD_RATIO = 0.70
BURNER_SHRINKAGE_N = 5.0
RATE12_BONUS_WEIGHT = 0.05
KNOWN_BLEND_WEIGHT = 0.35
KNOWN_SHARE_FLOOR = 1e-6
PRECISION_CUT_TARGET = 0.15
PRECISION_MIN_TOKENS = 50
SYBIL_BUN_REGIME_THR = 5.5
LOW_HIT10_REGIME_THR = 0.010
CURVE_GRAD_BONUS = 0.015
CURVE_GRAD_MIN_DUR = 60.0
CURVE_GRAD_MAX_DUR = 300.0
CURVE_GRAD_MIN_WALLETS = 100
CURVE_GRAD_MAX_TOP1 = 0.15
DECENTRALIZED_R12_MIN_SCORE = 0.154
DECENTRALIZED_R12_MIN_RATE12 = 0.0245
DECENTRALIZED_R12_MIN_WALLETS = 230
DECENTRALIZED_R12_MAX_TOP1 = 0.100
DECENTRALIZED_R12_MIN_NET_SOL = 4.0
DECENTRALIZED_R12_MAX_SOL = 400.0
DECENTRALIZED_R12_LOW_SOL_CUT = 250.0
DECENTRALIZED_R12_PUBLIC_HIGH_TP = 14.5
DECENTRALIZED_R12_BASE_TP = 11.5
TIER2_MIN_SCORE = 0.125
TIER2_MAX_SCORE = 0.215
TIER2_MIN_SOL = 180.0
TIER2_MAX_SOL = 550.0
TIER2_MAX_BUNDLES = 5.0
TIER2_COMPRESSED_BUNDLES = 2.0
TIER2_MAX_EXIT = 0.05
TIER2_MIN_WALLETS = 135
TIER2_MIN_DD = 0.765
TIER2_MAX_OBI = 0.25
TIER2_MIN_BUY_SHARE = 0.565
TIER2_MAX_BUY_SHARE = 0.665
TIER2_MAX_LATE_BUY_SHARE = 0.62
TIER2_SWEET_MIN_SOL = 190.0
TIER2_SWEET_MID_SOL = 290.0
TIER2_SWEET_MAX_SOL = 330.0
TIER2_SWEET_TP_10 = 10.0
TIER2_SWEET_TP_11 = 11.0
TIER2_SWEET_TP_15 = 15.0
TIER2_SWEET_TP_20 = 19.5
TIER2_STEP_UP_TP = 8.0
TIER2_STEP_UP_MIN_OBI = 0.70
TIER2_STEP_UP_MIN_WALLETS = 120
TIER2_STEP_UP_MIN_DD = 0.95
TRACK_C_MIN_MKT_RATE = 0.05
TRACK_C_MIN_SOL = 200.0
TRACK_C_MAX_SOL = 500.0
TRACK_C_MIN_WALLETS = 140
TRACK_C_MAX_TOP1 = 0.08
TRACK_C_MAX_EXIT = 0.03
TRACK_C_MIN_LATE_BUY = 0.60
TRACK_C_MIN_OBI = 0.78
TRACK_C_CROWD_MIN_OBI = 0.30
TRACK_C_FAST_GRAD_MIN_OBI = 0.68
TRACK_C_MIN_DD = 0.96
TRACK_C_MIN_BALLISTIC_5X = 0.80
TRACK_C_TP_BASE = 8.0
TRACK_C_CROWD_TP = 5.0
TRACK_C_TP_HIGH = 12.0
TRACK_C_FAST_GRAD_TP = 30.0
SLEEVE_TP = 5.8
SLEEVE_TARGET_TAKES = 10
SLEEVE_RELAXED_SOL = 95.0
SLEEVE_MIN_R5 = 0.080
L2B_MIN_SCORE = 0.128
L2B_MAX_BUNDLES = 2.0
L2B_MIN_ASOL = 26.5
L2B_MAX_ASOL = 85.0
L2B_MIN_NET_SOL = 8.0
L2B_MIN_BUY_SHARE = 0.70
L2B_MIN_OBI = 0.35
L2B_MIN_DD = 0.87
L2B_MAX_TOP1 = 0.25
L2B_MAX_EXIT = 0.25
L2B_PRIVATE_TP = 4.5
L2B_PUBLIC_TP = 4.8
MEGA_CATCH_MIN_SCORE = 0.135
MEGA_CATCH_HIGH_SCORE = 0.150
MEGA_CATCH_MIN_R12 = 0.021
MEGA_CATCH_MIN_ASOL = 500.0
MEGA_CATCH_HIGH_ASOL = 640.0
MEGA_CATCH_MIN_NET_SOL = 45.0
MEGA_CATCH_MIN_BUY_SHARE = 0.74
MEGA_CATCH_MIN_OBI = 0.525
MEGA_CATCH_MAX_EXIT = 0.05
MEGA_CATCH_MIN_WALLETS = 215
MEGA_CATCH_MAX_TOP1 = 0.171
MEGA_CATCH_MIN_DD = 0.78
MEGA_CATCH_MAX_BUNDLES = 7.0
MEGA_CATCH_LOW_TP = 4.5
MEGA_CATCH_MID_TP = 6.0
MEGA_CATCH_HIGH_TP = 6.5
MEGA_CATCH_BURST_TP = 9.0
COMP_MED_ASOL_THR = 140.0
COMP_MIN_SCORE = 0.205
COMP_MIN_SOL = 72.0
COMP_MIN_DD = 0.94
COMP_MIN_LATE = 0.48
COMP_MAX_LATE_UNLESS_R12 = 0.552
COMP_R12_OVERRIDE = 0.0065
COMP_MIN_KNOWN_SHARE = 0.790
COMP_MAX_EXIT = 0.02
COMP_MIN_OBI = 0.09
COMP_MAX_BUNDLES = 7.0
COMP_PRIVATE_TP = 3.5
COMP_PRIVATE_HIGH_R12_TP = 5.0
COMP_PUBLIC_TP = 3.5
COMP_PUBLIC_HIGH_R12_TP = 5.4
ZB_MIN_SCORE = 0.180
ZB_MIN_ASOL = 300.0
ZB_MIN_NET_SOL = 25.0
ZB_MIN_WALLETS = 300
ZB_MAX_TOP1 = 0.05
ZB_MAX_EXIT = 0.15
ZB_MIN_DD = 0.88
ZB_MIN_C_WALLETS = 150
ZB_MAX_C_TOP1 = 0.05
ZB_PRIVATE_TP = 6.0
ZB_PUBLIC_TP = 6.4
TOP_AMM_BUYERS = 32
TOP_CURVE_WALLETS = 15
PRIOR_N = 10.0
KNOWN_MIN = 3
SCORE_QUANTILE = 0.9975
BEST_WEIGHT = 0.22
TRAIN_WINDOW_DAYS = 30
ROSTER_HISTORY_DAYS = 60
DAY_EMBARGO_S = 7200
WSOL = "So11111111111111111111111111111111111111112"


class FeatureExtractionError(RuntimeError):
    """Raised when a tape feature block cannot be computed."""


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


def compute_continuous_ballistic_tp(
    a_net_sol: float,
    pool_sol: float,
    obi: float,
    floor_tp: float,
    ceil_tp: float = BALLISTIC_MAX_TP,
) -> float:
    """Multiplier 5: Continuous Constant-Product & EVT-GPD Ballistic Ceiling tp*."""
    if pool_sol <= 10.0 or a_net_sol <= 0.0:
        return floor_tp
    inflow_ratio = (BALLISTIC_KAPPA * max(a_net_sol, 0.0) * (1.0 + max(obi, 0.0))) / max(pool_sol, 25.0)
    m_star = (1.0 + inflow_ratio) ** 2
    tp_star = round(min(ceil_tp, max(floor_tp, m_star)), 1)
    return tp_star


def precision_cut(
    scores: np.ndarray,
    hits: np.ndarray,
    target_precision: float,
    min_tokens: int = PRECISION_MIN_TOKENS,
) -> float | None:
    """Lowest score whose tail still reaches `target_precision` without splitting tie groups."""
    s = np.asarray(scores, dtype=float)
    h = np.asarray(hits, dtype=float)
    ok = np.isfinite(s) & np.isfinite(h)
    s, h = s[ok], h[ok]
    n = s.size
    if n < min_tokens:
        return None
    order = np.argsort(-s)
    s_sorted = s[order]
    h_sorted = h[order]
    cum_hits = np.cumsum(h_sorted)
    sizes = np.arange(1, n + 1)
    prec = cum_hits / sizes
    last_of_group = np.ones(n, dtype=bool)
    last_of_group[:-1] = s_sorted[:-1] != s_sorted[1:]
    valid = np.where((prec >= target_precision) & (sizes >= min_tokens) & last_of_group)[0]
    if valid.size == 0:
        return None
    return float(s_sorted[int(valid.max())])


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
        is_buy = pl.when(sol_base).then(~raw_b).otherwise(raw_b)
        amm_wallets = (
            amm_raw.with_columns(is_buy.alias("is_buy"))
            .group_by(["mint", "signing_wallet"])
            .agg(
                pl.when(pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("w"),
                pl.when(~pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("sell_w"),
            )
            .filter(
                (pl.col("w") > 0.0)
                & (((pl.col("w") - pl.col("sell_w")).clip(lower_bound=0.0) / (pl.col("w") + 1e-9)) >= MIN_NET_HOLD_RATIO)
            )
        )
        amm = (amm_wallets.with_columns(pl.col("w").rank("ordinal", descending=True).over("mint").alias("rk"))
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
        if not os.path.exists(path):
            continue
        df = pl.read_csv(path)
        rename = {}
        if "final_x" not in df.columns and "finalx" in df.columns:
            rename["finalx"] = "final_x"
        if "max_x" not in df.columns and "maxx" in df.columns:
            rename["maxx"] = "max_x"
        if rename:
            df = df.rename(rename)
        df = df.select(["mint", "mt", "max_x", "final_x"])
        parts.append(df)
    if not parts:
        raise RuntimeError(f"no label files found in {DATA}")
    df = pl.concat(parts).unique(subset=["mint"], keep="last")
    return df.with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.strftime("%Y-%m-%d").alias("day")
    )


def reputation_by_day(roster: pl.DataFrame, labels: pl.DataFrame, days: list[str]) -> pl.DataFrame:
    """rep_buyer_rate5, rep_best_buyer_rate5, rep_buyer_rate12, and rep_known_share per (mint, day)."""
    from datetime import datetime, timezone
    frames = []
    for d in days:
        dt = datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        day_start_s = int(dt.timestamp())
        min_time_s = day_start_s - ROSTER_HISTORY_DAYS * 86400
        hist = labels.filter(
            (pl.col("day") < d)
            & (pl.col("mt") >= min_time_s)
            & (pl.col("mt") <= day_start_s - DAY_EMBARGO_S)
        )
        prior5 = float((hist["max_x"] >= 5).mean()) if hist.height else 0.0
        prior12 = float((hist["max_x"] >= 12).mean()) if hist.height else 0.0
        past_roster = roster.filter(
            (pl.col("day") < d) & (pl.col("mt") <= day_start_s - DAY_EMBARGO_S)
            if "mt" in roster.columns
            else pl.col("day") < d
        )
        j = (hist.join(past_roster, on="mint", how="inner")
             .with_columns(
                 (pl.col("max_x") >= 5).cast(pl.Int32).alias("hit5"),
                 (pl.col("max_x") >= 12).cast(pl.Int32).alias("hit12"),
             ))
        if j.height == 0:
            frames.append(pl.DataFrame({
                "mint": [], "rep_buyer_rate5": [], "rep_best_buyer_rate5": [],
                "rep_buyer_rate12": [], "rep_known_share": [], "day": [],
            }, schema={
                "mint": pl.String, "rep_buyer_rate5": pl.Float64,
                "rep_best_buyer_rate5": pl.Float64, "rep_buyer_rate12": pl.Float64,
                "rep_known_share": pl.Float64, "day": pl.String,
            }))
            continue
        agg = j.group_by("wallet").agg(
            pl.len().alias("hist_n"),
            pl.col("hit5").sum().alias("h5"),
            pl.col("hit12").sum().alias("h12"),
        )
        agg = agg.with_columns(
            ((pl.col("h5") + prior5 * PRIOR_N) / (pl.col("hist_n") + PRIOR_N)).alias("rate5"),
            ((pl.col("h12") + prior12 * PRIOR_N) / (pl.col("hist_n") + PRIOR_N)).alias("rate12"),
        )

        warm_wallets = agg.filter(pl.col("hist_n") >= KNOWN_MIN).select(["wallet", "rate5", "rate12"])
        past_buyers = j.filter(pl.col("role") != "creator").select(["mint", "wallet"]).unique()
        mint_warm = (
            past_buyers.join(warm_wallets, on="wallet", how="inner")
            .group_by("mint")
            .agg(
                pl.col("rate5").mean().alias("m_warm_r5"),
                pl.col("rate12").mean().alias("m_warm_r12"),
                pl.len().alias("m_warm_cnt"),
            )
        )
        burner_prop = (
            past_buyers.join(mint_warm, on="mint", how="inner")
            .group_by("wallet")
            .agg(
                pl.col("m_warm_r5").mean().alias("co_r5"),
                pl.col("m_warm_r12").mean().alias("co_r12"),
                pl.col("m_warm_cnt").sum().alias("co_n"),
            )
            .with_columns(
                ((pl.col("co_n") * pl.col("co_r5") + BURNER_SHRINKAGE_N * prior5) / (pl.col("co_n") + BURNER_SHRINKAGE_N)).alias("prop_rate5"),
                ((pl.col("co_n") * pl.col("co_r12") + BURNER_SHRINKAGE_N * prior12) / (pl.col("co_n") + BURNER_SHRINKAGE_N)).alias("prop_rate12"),
                (pl.col("co_n") >= 2).alias("prop_known"),
            )
            .select(["wallet", "prop_rate5", "prop_rate12", "prop_known"])
        )

        wall = (
            roster.filter(pl.col("day") == d)
            .join(agg, on="wallet", how="left")
            .join(burner_prop, on="wallet", how="left")
        )
        is_direct_known = pl.col("hist_n").fill_null(0) >= KNOWN_MIN
        is_prop_known = (~is_direct_known) & pl.col("prop_known").fill_null(False)
        wall = wall.with_columns(
            pl.when(is_direct_known)
            .then(pl.col("rate5"))
            .when(is_prop_known)
            .then(pl.col("prop_rate5"))
            .otherwise(prior5)
            .fill_null(prior5)
            .alias("rate5f"),
            pl.when(is_direct_known)
            .then(pl.col("rate12"))
            .when(is_prop_known)
            .then(pl.col("prop_rate12"))
            .otherwise(prior12)
            .fill_null(prior12)
            .alias("rate12f"),
            (is_direct_known | is_prop_known).alias("known"),
            pl.col("w").clip(lower_bound=0.0).sqrt().alias("sqrt_w"),
        )
        non_creator = pl.col("role") != "creator"
        feats = wall.group_by("mint").agg(
            (
                (pl.col("rate5f") * pl.col("known") * pl.col("sqrt_w")).filter(non_creator).sum()
                / (pl.col("sqrt_w").filter(non_creator).sum() + 1e-9)
            ).alias("rep_buyer_rate5"),
            pl.col("rate5f").filter(non_creator).max().alias("rep_best_buyer_rate5"),
            (
                (pl.col("rate12f") * pl.col("known") * pl.col("sqrt_w")).filter(non_creator).sum()
                / (pl.col("sqrt_w").filter(non_creator).sum() + 1e-9)
            ).alias("rep_buyer_rate12"),
            (
                (pl.col("known").cast(pl.Float64) * pl.col("sqrt_w")).filter(non_creator).sum()
                / (pl.col("sqrt_w").filter(non_creator).sum() + 1e-9)
            ).alias("rep_known_share"),
        ).with_columns(pl.lit(d).alias("day"))
        feats = feats.select(["mint", "rep_buyer_rate5", "rep_best_buyer_rate5", "rep_buyer_rate12", "rep_known_share", "day"])
        frames.append(feats)
    return pl.concat(frames)


def main() -> None:
    t0 = time.time()
    track_mode = os.environ.get("MEMECOINS_TRACK", "private").strip().lower()
    is_public_track = track_mode == "public"

    labels = load_labels()
    test = pl.read_csv(os.path.join(DATA, "test.csv")).select(["mint", "mt"])
    test = test.with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.strftime("%Y-%m-%d").alias("day")
    )
    test_day = test["day"][0]
    days = find_days()
    print(f"{len(days)} tape days | labels {labels.height} | test {test.height} on {test_day} | track={track_mode}", flush=True)

    roster = build_roster(days)
    print(f"roster {roster.height} rows ({time.time()-t0:.0f}s)", flush=True)
    rep = reputation_by_day(roster, labels, days)
    print(f"reputation {rep.height} rows ({time.time()-t0:.0f}s)", flush=True)

    day_ts = int(test["mt"].min())
    day_start = (day_ts // 86400) * 86400
    cutoff_s = day_start - DAY_EMBARGO_S
    win_start = day_start - TRAIN_WINDOW_DAYS * 86400
    train_lab = labels.filter((pl.col("mt") <= cutoff_s) & (pl.col("mt") >= win_start))
    train_days = set(train_lab["day"].to_list())
    scored_days = sorted(train_days | {test_day})

    scores = rep.filter(pl.col("day").is_in(scored_days)).select(
        ["mint", "day", "rep_buyer_rate5", "rep_best_buyer_rate5", "rep_buyer_rate12", "rep_known_share"]
    ).with_columns(
        pl.when(pl.col("rep_buyer_rate5").is_not_null())
        .then(
            (1.0 - KNOWN_BLEND_WEIGHT)
            * (
                pl.col("rep_buyer_rate5").fill_null(0.0)
                + BEST_WEIGHT * pl.col("rep_best_buyer_rate5").fill_null(0.0)
                + RATE12_BONUS_WEIGHT * pl.col("rep_buyer_rate12").fill_null(0.0)
            )
            + KNOWN_BLEND_WEIGHT
            * (
                pl.when(pl.col("rep_known_share").fill_null(0.0) > KNOWN_SHARE_FLOOR)
                .then(pl.col("rep_buyer_rate5").fill_null(0.0) / pl.col("rep_known_share").clip(lower_bound=KNOWN_SHARE_FLOOR))
                .otherwise(0.0)
                + BEST_WEIGHT * pl.col("rep_best_buyer_rate5").fill_null(0.0)
                + RATE12_BONUS_WEIGHT * pl.col("rep_buyer_rate12").fill_null(0.0)
            )
        )
        .otherwise(None)
        .alias("score")
    )

    tr_joined = train_lab.join(scores, on=["mint", "day"], how="left").filter(pl.col("score").is_not_null())
    train_scores = tr_joined["score"].to_numpy()
    if len(train_scores) < 200:
        raise RuntimeError(f"only {len(train_scores)} scored training tokens")

    train_hits = (tr_joined["max_x"] >= 5.0).cast(pl.Float64).to_numpy()
    p_cut = precision_cut(train_scores, train_hits, target_precision=PRECISION_CUT_TARGET, min_tokens=PRECISION_MIN_TOKENS)
    thr = float(p_cut) if p_cut is not None else float(np.quantile(train_scores, SCORE_QUANTILE))
    thr_step = float(np.quantile(train_scores, STEP_UP_QUANTILE))
    thr_super = float(thr_step + 0.02)

    rec_lab = train_lab.filter(pl.col("mt") >= (cutoff_s - 86400))
    rec_r = float((rec_lab["max_x"] >= 5.0).mean()) if rec_lab.height >= 20 else 0.05
    min_mkt = float(os.environ.get("MIN_MKT_HIT5_24H", "0.04"))

    # Causal 3-day regime diagnostics from embargoed training window (F-37 / F-38)
    rec3_lab = train_lab.filter(pl.col("mt") >= (cutoff_s - 3 * 86400))
    rec3_hit10 = float((rec3_lab["max_x"] >= 10.0).mean()) if rec3_lab.height >= 50 else 0.015
    cre_path = os.path.join(DATA, "pumpfun_token_creation.csv")
    cre_df = None
    rec3_mean_bun = 2.5
    if os.path.exists(cre_path):
        cre_df = pl.read_csv(cre_path, columns=["mint", "bundled_buys_count"]).unique(subset=["mint"]).with_columns(
            pl.col("bundled_buys_count").cast(pl.Float64).fill_null(0.0)
        )
        if rec3_lab.height >= 50:
            rec3_bun_df = rec3_lab.join(cre_df, on="mint", how="left")
            rec3_mean_bun = float(rec3_bun_df["bundled_buys_count"].fill_null(0.0).mean())
    sybil_bundle_regime = (rec3_mean_bun >= SYBIL_BUN_REGIME_THR) or (rec3_hit10 < LOW_HIT10_REGIME_THR)

    # Calibrate L2a sleeve cut from 30-day training window
    n_pool = len(train_scores)
    n_days_tr = max(len(train_days), 1)
    q_sleeve = float(np.clip((SLEEVE_TARGET_TAKES * n_days_tr) / max(n_pool, 1), 0.001, 0.999))
    sleeve_cut = float(np.quantile(train_scores, 1.0 - q_sleeve))

    best_step_tp = STEP_UP_TP
    print(
        f"In-run fitted: threshold={thr:.5f}, step_up={thr_step:.5f}, super={thr_super:.5f}, "
        f"sleeve_cut={sleeve_cut:.5f}, step_tp={best_step_tp:.1f}, "
        f"rec_r={rec_r:.3f}, rec3_bun={rec3_mean_bun:.2f}, rec3_hit10={rec3_hit10:.4f}, "
        f"sybil_regime={sybil_bundle_regime}",
        flush=True,
    )

    te = test.join(scores, on=["mint", "day"], how="left")
    max_bundles = float(os.environ.get("MAX_BUNDLED_BUYS", "2.0"))
    if cre_df is not None:
        te = te.join(cre_df, on="mint", how="left").with_columns(
            pl.col("bundled_buys_count").cast(pl.Float64).fill_null(0.0)
        )
    else:
        te = te.with_columns(pl.lit(0.0).alias("bundled_buys_count"))

    pumpswap_path = os.path.join(DATA, f"day_{test_day}_pumpswap_all_swaps.parquet")
    pumpfun_path = os.path.join(DATA, f"day_{test_day}_pumpfun_all_swaps.parquet")
    if os.path.exists(pumpswap_path):
        try:
            amm_swaps = pl.read_parquet(pumpswap_path)
            raw_b = amm_swaps["direction"].cast(pl.String).str.to_uppercase().str.starts_with("B")
            sol_is_base = amm_swaps["base_token"].cast(pl.String).str.strip_chars("\x00").eq(WSOL)
            is_buy = pl.when(sol_is_base).then(~raw_b).otherwise(raw_b)
            amm_swaps = amm_swaps.with_columns(is_buy.alias("is_buy"))
            late = pl.col("ts_rel") >= 45
            amm_60 = amm_swaps.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
            depth_cols = [
                c for c in ("pool_quote_token_reserves_after", "pool_quote_token_reserves_before", "user_quote_token_reserves")
                if c in amm_60.columns
            ]
            pool_sol_expr = (pl.coalesce(depth_cols).last() / 1e9) if depth_cols else (pl.col("sol").sum() * 0.5)
            amm_agg = amm_60.group_by("mint").agg(
                pl.col("sol").sum().alias("a_sol"),
                (
                    pl.when(pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum()
                    - pl.when(~pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum()
                ).alias("a_net_sol"),
                pool_sol_expr.alias("pool_sol_60s"),
                pl.col("signing_wallet").n_unique().alias("a_wallets"),
                (pl.col("is_buy").sum() / (pl.len() + 1e-9)).alias("a_buy_share"),
                (pl.col("new_price").drop_nulls().last() / (pl.col("new_price").drop_nulls().max() + 1e-12)).alias("a_dd"),
                (
                    pl.when(late & pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum()
                    / (pl.when(late).then(pl.col("sol")).otherwise(0.0).sum() + 1e-9)
                ).alias("a_late_buy_share"),
            )
            top1_amm = (
                amm_60.group_by(["mint", "signing_wallet"])
                .agg(pl.col("sol").abs().sum().alias("wv"))
                .group_by("mint")
                .agg((pl.col("wv").max() / (pl.col("wv").sum() + 1e-9)).alias("a_top1"))
            )
            te = te.join(amm_agg, on="mint", how="left").join(top1_amm, on="mint", how="left")
            te = te.with_columns(
                pl.col("a_sol").cast(pl.Float64).fill_null(0.0),
                pl.col("a_net_sol").cast(pl.Float64).fill_null(0.0),
                pl.col("pool_sol_60s").cast(pl.Float64).fill_null(120.0),
                pl.col("a_wallets").cast(pl.Int64).fill_null(0),
                pl.col("a_buy_share").cast(pl.Float64).fill_null(0.60),
                pl.col("a_dd").cast(pl.Float64).fill_null(1.0),
                pl.col("a_late_buy_share").cast(pl.Float64).fill_null(0.0),
                pl.col("a_top1").cast(pl.Float64).fill_null(1.0),
            )
        except Exception as exc:
            raise FeatureExtractionError(
                f"AMM feature extraction failed for test day {test_day}: {exc!r}"
            ) from exc
    else:
        raise FeatureExtractionError(
            f"no pumpswap tape for test day {test_day} in {DATA}"
        )

    if os.path.exists(pumpfun_path) and os.path.exists(pumpswap_path):
        try:
            cur_swaps = pl.read_parquet(pumpfun_path).filter((pl.col("ts_rel") < 0) & (pl.col("failed") == 0))
            if "tok" in cur_swaps.columns and "tok" in amm_swaps.columns:
                c_is_buy = (
                    pl.col("direction").cast(pl.String).fill_null("").str.to_lowercase().str.starts_with("b")
                    if "direction" in cur_swaps.columns
                    else (pl.col("sol") > 0)
                )
                c_wal = (
                    cur_swaps.with_columns(
                        pl.when(c_is_buy).then(pl.col("tok")).otherwise(-pl.col("tok")).alias("signed_tok"),
                    )
                    .group_by(["mint", "wallet"])
                    .agg(pl.col("signed_tok").sum().clip(lower_bound=0.0).alias("curve_held_tok"))
                    .filter(pl.col("curve_held_tok") > 0)
                )
                a_wal = (
                    amm_swaps.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
                    .with_columns(is_buy.alias("is_buy"))
                    .group_by(["mint", pl.col("signing_wallet").alias("wallet")])
                    .agg(
                        pl.when(~pl.col("is_buy")).then(pl.col("tok")).otherwise(0.0).sum().alias("amm_sell_tok")
                    )
                )
                inv = (
                    c_wal.join(a_wal, on=["mint", "wallet"], how="left")
                    .with_columns(
                        pl.min_horizontal("curve_held_tok", pl.col("amm_sell_tok").fill_null(0.0)).alias("exited_tok")
                    )
                    .group_by("mint")
                    .agg(
                        (pl.col("exited_tok").sum() / (pl.col("curve_held_tok").sum() + 1e-9)).alias("curve_inventory_exit_share")
                    )
                )
                te = te.join(inv, on="mint", how="left")
                te = te.with_columns(pl.col("curve_inventory_exit_share").cast(pl.Float64).fill_nan(0.0).fill_null(0.0))
            else:
                te = te.with_columns(pl.lit(0.0).alias("curve_inventory_exit_share"))

            c_grad = cur_swaps.group_by("mint").agg(
                (pl.col("ts_rel").max() - pl.col("ts_rel").min()).abs().alias("c_duration"),
                pl.col("wallet").n_unique().alias("c_wallets"),
            )
            c_top1 = (
                cur_swaps.group_by(["mint", "wallet"])
                .agg(pl.col("sol").abs().sum().alias("cwv"))
                .group_by("mint")
                .agg((pl.col("cwv").max() / (pl.col("cwv").sum() + 1e-9)).alias("c_top1_share"))
            )
            te = te.join(c_grad, on="mint", how="left").join(c_top1, on="mint", how="left").with_columns(
                pl.col("c_duration").cast(pl.Float64).fill_nan(0.0).fill_null(0.0),
                pl.col("c_wallets").cast(pl.Int64).fill_null(0),
                pl.col("c_top1_share").cast(pl.Float64).fill_nan(1.0).fill_null(1.0),
            )

            c_ev = cur_swaps.select([
                pl.col("mint").cast(pl.String),
                pl.col("ts_rel").cast(pl.Float64),
                c_is_buy.cast(pl.Float64).alias("is_buy"),
            ])
            a_ev = amm_swaps.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60)).select([
                pl.col("mint").cast(pl.String),
                pl.col("ts_rel").cast(pl.Float64),
                is_buy.cast(pl.Float64).alias("is_buy"),
            ])
            ev_all = pl.concat([c_ev, a_ev]).with_columns(
                ((pl.col("ts_rel") - 60.0) * 0.05).exp().alias("_decay")
            )
            hwk = ev_all.group_by("mint").agg(
                (pl.col("_decay") * pl.col("is_buy")).sum().alias("_hb"),
                (pl.col("_decay") * (1.0 - pl.col("is_buy"))).sum().alias("_hs"),
            ).with_columns(
                ((pl.col("_hb") - pl.col("_hs")) / (pl.col("_hb") + pl.col("_hs") + 1e-9)).alias("hawkes_obi_60s")
            ).select(["mint", "hawkes_obi_60s"])
            te = te.join(hwk, on="mint", how="left").with_columns(
                pl.col("hawkes_obi_60s").cast(pl.Float64).fill_nan(0.0).fill_null(0.0)
            )
        except Exception as exc:
            raise FeatureExtractionError(
                f"curve feature extraction failed for test day {test_day}: {exc!r}"
            ) from exc
    else:
        raise FeatureExtractionError(
            f"no pumpfun tape for test day {test_day} in {DATA}"
        )

    curve_fast_mask = (
        (pl.col("c_duration") >= CURVE_GRAD_MIN_DUR)
        & (pl.col("c_duration") <= CURVE_GRAD_MAX_DUR)
        & (pl.col("c_wallets") >= CURVE_GRAD_MIN_WALLETS)
        & (pl.col("c_top1_share") <= CURVE_GRAD_MAX_TOP1)
        & (pl.col("curve_inventory_exit_share") <= 0.05)
    )
    te = te.with_columns(
        pl.col("score").alias("raw_score"),
        pl.when(pl.col("score").is_not_null())
        .then(pl.col("score") + pl.when(curve_fast_mask).then(CURVE_GRAD_BONUS).otherwise(0.0))
        .otherwise(None)
        .alias("score"),
        (
            pl.col("a_net_sol").clip(lower_bound=0.0)
            / (pl.col("pool_sol_60s").clip(lower_bound=25.0) * (math.sqrt(5.0) - 1.0) + 1e-9)
        ).alias("ballistic_arrival_ratio_5x"),
    )

    tp_map: dict[str, float] = {}
    eff_base_tp = COMPRESSED_BASE_TP if sybil_bundle_regime else TP
    eff_t2_bundles = TIER2_COMPRESSED_BUNDLES if sybil_bundle_regime else TIER2_MAX_BUNDLES

    if rec_r >= min_mkt:
        exit_abs_ok = (
            (pl.col("curve_inventory_exit_share") <= MAX_CURVE_EXIT_SHARE)
            | (
                (pl.col("curve_inventory_exit_share") <= ABSORPTION_MAX_EXIT_SHARE)
                & (pl.col("a_sol") >= ABSORPTION_MIN_SOL)
                & (pl.col("a_dd") >= ABSORPTION_MIN_DD)
            )
        )
        churn_ok = (pl.col("a_sol") < MIN_NET_CHURN_SOL_EXEMPT) | (
            pl.col("a_net_sol") >= (MIN_NET_CHURN_RATIO * pl.col("a_sol"))
        )

        take = te.filter(
            pl.col("score").is_not_null()
            & (pl.col("score") >= thr)
            & (pl.col("bundled_buys_count") <= max_bundles)
            & exit_abs_ok
            & churn_ok
            & (pl.col("a_late_buy_share") >= 0.45)
            & (pl.col("a_late_buy_share") <= BASE_MAX_LATE_BUY_SHARE)
            & (pl.col("a_sol") >= MIN_BASE_SOL)
            & (pl.col("a_top1") <= MAX_A_TOP1_SPOOF)
            & (pl.col("hawkes_obi_60s") >= MIN_HAWKES_OBI_FLOOR)
            & (pl.col("hawkes_obi_60s") <= MAX_HAWKES_OBI_SPOOF)
            & (pl.col("a_dd") >= 0.85)
        )
        for row in take.to_dicts():
            m = row["mint"]
            sc = float(row["score"] or 0.0)
            asol = float(row["a_sol"] or 0.0)
            anet = float(row["a_net_sol"] or 0.0)
            psol = float(row["pool_sol_60s"] or 120.0)
            b_cnt = float(row["bundled_buys_count"] or 0.0)
            ex_sh = float(row["curve_inventory_exit_share"] or 0.0)
            obi = float(row["hawkes_obi_60s"] or 0.0)
            aw = int(row["a_wallets"] or 0)
            add = float(row["a_dd"] or 1.0)
            top1 = float(row["a_top1"] or 1.0)
            r12 = float(row["rep_buyer_rate12"] or 0.0)
            if (
                sc >= thr_super
                and SUPER_GOLDILOCKS_MIN_SOL <= asol <= SUPER_GOLDILOCKS_MAX_SOL
                and b_cnt <= 2.0
                and ex_sh <= SUPER_GOLDILOCKS_MAX_EXIT
                and obi >= SUPER_GOLDILOCKS_MIN_OBI
                and aw >= SUPER_GOLDILOCKS_MIN_WALLETS
                and add <= SUPER_GOLDILOCKS_MAX_DD
            ):
                tp_val = compute_continuous_ballistic_tp(
                    anet, psol, obi,
                    floor_tp=SUPER_GOLDILOCKS_TP,
                    ceil_tp=(BALLISTIC_MAX_TP if is_public_track else BALLISTIC_PRIVATE_MAX_TP),
                )
            elif sc >= thr_step and asol >= MIN_STEP_UP_SOL and b_cnt <= 2.0 and ex_sh <= STEP_UP_MAX_CURVE_EXIT_SHARE:
                if asol <= GOLDILOCKS_MAX_SOL:
                    if obi >= GOLDILOCKS_OBI_CUT:
                        tp_val = compute_continuous_ballistic_tp(
                            anet, psol, obi,
                            floor_tp=(GOLDILOCKS_TP_HIGH_OBI if is_public_track else GOLDILOCKS_PRIVATE_TP_HIGH_OBI),
                            ceil_tp=(28.0 if is_public_track else GOLDILOCKS_PRIVATE_CEIL_TP),
                        )
                    else:
                        tp_val = GOLDILOCKS_TP_LOW_OBI
                elif (
                    asol >= MEGA_HIGH_CONV_MIN_SOL
                    and sc >= thr_super
                    and aw >= MEGA_HIGH_CONV_MIN_WALLETS
                    and obi >= MEGA_HIGH_CONV_MIN_OBI
                    and ex_sh <= SUPER_GOLDILOCKS_MAX_EXIT
                ):
                    tp_val = MEGA_HIGH_CONV_TP
                else:
                    tp_val = best_step_tp
            elif obi >= HAWKES_BREAKOUT_MIN_OBI and aw >= HAWKES_BREAKOUT_MIN_WALLETS and ex_sh <= HAWKES_BREAKOUT_MAX_EXIT:
                tp_val = HAWKES_PUBLIC_TP if is_public_track else HAWKES_BREAKOUT_TP
            elif ex_sh > MAX_CURVE_EXIT_SHARE and asol >= ABSORPTION_MIN_SOL and add >= ABSORPTION_MIN_DD:
                tp_val = ABSORPTION_TP
            elif (
                not sybil_bundle_regime
                and sc >= DECENTRALIZED_R12_MIN_SCORE
                and r12 >= DECENTRALIZED_R12_MIN_RATE12
                and aw >= DECENTRALIZED_R12_MIN_WALLETS
                and top1 <= DECENTRALIZED_R12_MAX_TOP1
                and anet >= DECENTRALIZED_R12_MIN_NET_SOL
                and asol <= DECENTRALIZED_R12_MAX_SOL
            ):
                tp_val = (DECENTRALIZED_R12_PUBLIC_HIGH_TP if asol <= DECENTRALIZED_R12_LOW_SOL_CUT else DECENTRALIZED_R12_BASE_TP) if is_public_track else DECENTRALIZED_R12_BASE_TP
            else:
                tp_val = eff_base_tp
            tp_map[m] = tp_val

        # Tier 2 Adaptive Catch (with causal regime & spoof tightening)
        adapt_cond = (
            pl.col("score").is_not_null()
            & (pl.col("score") >= TIER2_MIN_SCORE)
            & (pl.col("score") <= TIER2_MAX_SCORE)
            & (pl.col("a_sol") >= TIER2_MIN_SOL)
            & (pl.col("a_sol") <= TIER2_MAX_SOL)
            & (pl.col("bundled_buys_count") <= eff_t2_bundles)
            & (pl.col("curve_inventory_exit_share") <= TIER2_MAX_EXIT)
            & (pl.col("a_late_buy_share") >= MIN_LATE_BUY_SHARE)
            & (pl.col("a_late_buy_share") <= TIER2_MAX_LATE_BUY_SHARE)
            & (pl.col("a_wallets") >= TIER2_MIN_WALLETS)
            & (pl.col("a_dd") >= TIER2_MIN_DD)
            & (pl.col("hawkes_obi_60s") >= MIN_HAWKES_OBI_FLOOR)
            & (pl.col("hawkes_obi_60s") <= TIER2_MAX_OBI)
            & (pl.col("a_buy_share") >= TIER2_MIN_BUY_SHARE)
            & (pl.col("a_buy_share") <= TIER2_MAX_BUY_SHARE)
            & (pl.col("a_top1") <= MAX_A_TOP1_SPOOF)
        )
        for row in te.filter(adapt_cond).to_dicts():
            m = row["mint"]
            if m not in tp_map:
                asol = float(row["a_sol"] or 0.0)
                sc = float(row["score"] or 0.0)
                add = float(row["a_dd"] or 0.0)
                if TIER2_SWEET_MID_SOL <= asol <= 320.0 and sc >= 0.155 and add < 0.85:
                    tp_map[m] = TIER2_SWEET_TP_20 if (is_public_track and asol <= 305.0) else TIER2_SWEET_TP_15
                elif TIER2_SWEET_MID_SOL <= asol <= TIER2_SWEET_MAX_SOL:
                    tp_map[m] = TIER2_SWEET_TP_11
                elif TIER2_SWEET_MIN_SOL <= asol <= TIER2_SWEET_MAX_SOL:
                    tp_map[m] = TIER2_SWEET_TP_10
                else:
                    tp_map[m] = eff_base_tp

        # Track C Ballistic Physics (Public LB single-day burst track)
        if is_public_track and rec_r >= TRACK_C_MIN_MKT_RATE:
            tc1 = (
                (pl.col("bundled_buys_count") <= 0.0)
                & (pl.col("curve_inventory_exit_share") <= TRACK_C_MAX_EXIT)
                & (pl.col("a_sol") >= TRACK_C_MIN_SOL)
                & (pl.col("a_sol") <= TRACK_C_MAX_SOL)
                & (pl.col("a_wallets") >= TRACK_C_MIN_WALLETS)
                & (pl.col("a_top1") <= TRACK_C_MAX_TOP1)
                & (pl.col("a_late_buy_share") >= TRACK_C_MIN_LATE_BUY)
                & (pl.col("hawkes_obi_60s") >= TRACK_C_CROWD_MIN_OBI)
                & (pl.col("a_dd") >= TRACK_C_MIN_DD)
            )
            tc2 = (
                (pl.col("bundled_buys_count") <= 0.0)
                & (pl.col("curve_inventory_exit_share") <= TRACK_C_MAX_EXIT)
                & (pl.col("c_duration") >= CURVE_GRAD_MIN_DUR)
                & (pl.col("c_duration") <= CURVE_GRAD_MAX_DUR)
                & (pl.col("c_wallets") >= CURVE_GRAD_MIN_WALLETS)
                & (pl.col("c_top1_share") <= 0.10)
                & (pl.col("a_sol") >= 180.0)
                & (pl.col("a_sol") <= TRACK_C_MAX_SOL)
                & (pl.col("a_top1") <= 0.20)
                & (pl.col("a_late_buy_share") >= TRACK_C_MIN_LATE_BUY)
                & (pl.col("hawkes_obi_60s") >= TRACK_C_FAST_GRAD_MIN_OBI)
                & (pl.col("a_dd") >= TRACK_C_MIN_DD)
            )
            for row in te.filter(tc1 | tc2).to_dicts():
                m = row["mint"]
                if m not in tp_map:
                    cdur = float(row["c_duration"] or 0.0)
                    cwal = int(row["c_wallets"] or 0)
                    ctop1 = float(row["c_top1_share"] or 1.0)
                    obi = float(row["hawkes_obi_60s"] or 0.0)
                    if 60.0 <= cdur <= 300.0 and cwal >= 100 and ctop1 <= 0.10 and obi >= TRACK_C_FAST_GRAD_MIN_OBI:
                        tp_map[m] = TRACK_C_FAST_GRAD_TP
                    elif obi >= 0.85:
                        tp_map[m] = TRACK_C_TP_HIGH
                    else:
                        tp_map[m] = TRACK_C_CROWD_TP

        # L2a Capped-Risk Sleeve (F-44: reserve floor >= 180, r5 >= 0.080, tp = 5.8)
        sleeve_cond = (
            pl.col("score").is_not_null()
            & (pl.col("score") >= sleeve_cut)
            & (pl.col("score") < thr)
            & (pl.col("rep_buyer_rate5").fill_null(0.0) >= SLEEVE_MIN_R5)
            & (pl.col("bundled_buys_count") <= 2.0)
            & (pl.col("a_late_buy_share") >= 0.45)
            & (pl.col("a_sol") >= (MIN_BASE_SOL + SLEEVE_RELAXED_SOL))
            & (pl.col("a_top1") <= MAX_A_TOP1_SPOOF)
            & (pl.col("a_dd") >= 0.85)
        )
        for row in te.filter(sleeve_cond).to_dicts():
            m = row["mint"]
            if m not in tp_map:
                tp_map[m] = SLEEVE_TP

    # Lever 7 (F-39 & F-43): L2b Clean Net-Inflow Continuation Sleeve (26.5 <= a_sol <= 85.0)
    if rec_r >= 0.022:
        l2b_cond = (
            pl.col("score").is_not_null()
            & (pl.col("score") >= L2B_MIN_SCORE)
            & (pl.col("bundled_buys_count") <= L2B_MAX_BUNDLES)
            & (pl.col("a_sol") >= L2B_MIN_ASOL)
            & (pl.col("a_sol") <= L2B_MAX_ASOL)
            & (pl.col("a_net_sol") >= L2B_MIN_NET_SOL)
            & (pl.col("a_buy_share") >= L2B_MIN_BUY_SHARE)
            & (pl.col("hawkes_obi_60s") >= L2B_MIN_OBI)
            & (pl.col("a_dd") >= L2B_MIN_DD)
            & (pl.col("a_top1") <= L2B_MAX_TOP1)
            & (pl.col("curve_inventory_exit_share") <= L2B_MAX_EXIT)
        )
        l2b_tp = L2B_PUBLIC_TP if is_public_track else L2B_PRIVATE_TP
        for row in te.filter(l2b_cond).to_dicts():
            m = row["mint"]
            if m not in tp_map:
                tp_map[m] = l2b_tp

        # Lever 8a (F-40a & F-41): L1_mega Hawkes Accumulation Pocket
        mega_catch_cond = (
            pl.col("raw_score").is_not_null()
            & (pl.col("raw_score") >= MEGA_CATCH_MIN_SCORE)
            & (pl.col("rep_buyer_rate12").fill_null(0.0) >= MEGA_CATCH_MIN_R12)
            & (pl.col("a_sol") >= MEGA_CATCH_MIN_ASOL)
            & (pl.col("a_net_sol") >= MEGA_CATCH_MIN_NET_SOL)
            & (pl.col("a_buy_share") >= MEGA_CATCH_MIN_BUY_SHARE)
            & (pl.col("hawkes_obi_60s") >= MEGA_CATCH_MIN_OBI)
            & (pl.col("curve_inventory_exit_share") <= MEGA_CATCH_MAX_EXIT)
            & (pl.col("a_wallets") >= MEGA_CATCH_MIN_WALLETS)
            & (pl.col("a_top1") <= MEGA_CATCH_MAX_TOP1)
            & (pl.col("a_dd") >= MEGA_CATCH_MIN_DD)
            & (pl.col("bundled_buys_count") <= MEGA_CATCH_MAX_BUNDLES)
        )
        for row in te.filter(mega_catch_cond).to_dicts():
            m = row["mint"]
            if m not in tp_map:
                asol = float(row["a_sol"] or 0.0)
                rsc = float(row["raw_score"] or 0.0)
                obi = float(row["hawkes_obi_60s"] or 0.0)
                if asol >= MEGA_CATCH_HIGH_ASOL and rsc >= MEGA_CATCH_HIGH_SCORE:
                    tp_map[m] = MEGA_CATCH_BURST_TP if (is_public_track and obi >= 0.60) else MEGA_CATCH_HIGH_TP
                elif asol >= MEGA_CATCH_HIGH_ASOL:
                    tp_map[m] = MEGA_CATCH_MID_TP
                else:
                    tp_map[m] = MEGA_CATCH_LOW_TP

        # Lever 8b (F-40b & F-42): L2c Compressed-Reserve High-Reputation Pocket
        if sybil_bundle_regime:
            comp_cond = (
                pl.col("score").is_not_null()
                & (pl.col("score") >= max(thr, COMP_MIN_SCORE))
                & (pl.col("a_sol") >= COMP_MIN_SOL)
                & (pl.col("a_dd") >= COMP_MIN_DD)
                & (pl.col("a_late_buy_share") >= COMP_MIN_LATE)
                & (
                    (pl.col("a_late_buy_share") <= COMP_MAX_LATE_UNLESS_R12)
                    | (pl.col("rep_buyer_rate12").fill_null(0.0) >= COMP_R12_OVERRIDE)
                )
                & (pl.col("rep_known_share").fill_null(0.0) >= COMP_MIN_KNOWN_SHARE)
                & (pl.col("curve_inventory_exit_share") <= COMP_MAX_EXIT)
                & (pl.col("hawkes_obi_60s") >= COMP_MIN_OBI)
                & (pl.col("bundled_buys_count") <= COMP_MAX_BUNDLES)
            )
            for row in te.filter(comp_cond).to_dicts():
                m = row["mint"]
                if m not in tp_map:
                    r12_v = float(row["rep_buyer_rate12"] or 0.0)
                    if is_public_track:
                        tp_map[m] = COMP_PUBLIC_HIGH_R12_TP if r12_v >= COMP_R12_OVERRIDE else COMP_PUBLIC_TP
                    else:
                        tp_map[m] = COMP_PRIVATE_HIGH_R12_TP if r12_v >= COMP_R12_OVERRIDE else COMP_PRIVATE_TP

        # Lever 9 (F-47): L0_zb Zero-Bundle Fast-Curve Decentralized Breakout
        zb_cond = (
            pl.col("score").is_not_null()
            & (pl.col("score") >= max(thr, ZB_MIN_SCORE))
            & (pl.col("bundled_buys_count") <= 0.0)
            & (pl.col("c_duration") >= CURVE_GRAD_MIN_DUR)
            & (pl.col("c_duration") <= CURVE_GRAD_MAX_DUR)
            & (pl.col("c_wallets") >= ZB_MIN_C_WALLETS)
            & (pl.col("c_top1_share") <= ZB_MAX_C_TOP1)
            & (pl.col("a_sol") >= ZB_MIN_ASOL)
            & (pl.col("a_net_sol") >= ZB_MIN_NET_SOL)
            & (pl.col("a_wallets") >= ZB_MIN_WALLETS)
            & (pl.col("a_top1") <= ZB_MAX_TOP1)
            & (pl.col("curve_inventory_exit_share") <= ZB_MAX_EXIT)
            & (pl.col("a_dd") >= ZB_MIN_DD)
        )
        zb_tp = ZB_PUBLIC_TP if is_public_track else ZB_PRIVATE_TP
        for row in te.filter(zb_cond).to_dicts():
            m = row["mint"]
            if m not in tp_map:
                tp_map[m] = zb_tp

    if os.environ.get("QAGGLE_DEBUG_DUMP"):
        te.write_csv("debug_te.csv")
        pl.DataFrame({"mint": list(tp_map.keys()), "tp": list(tp_map.values())}).write_csv("debug_tp.csv")
        print(f"DEBUG dump: rows={te.height} thr={thr:.8f} thr_step={thr_step:.8f} "
              f"rec_r={rec_r:.8f} train_scores={len(train_scores)} train_days={len(train_days)} "
              f"takes={len(tp_map)}", flush=True)

    step_cnt = sum(1 for v in tp_map.values() if v > TP)
    print(f"taking {len(tp_map)} of {te.height} test tokens (step_up > {TP:g}: {step_cnt})", flush=True)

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
    except FeatureExtractionError as exc:
        import traceback
        traceback.print_exc()
        print(f"ABORTED: {exc}", flush=True)
        print("No submission.csv written: the tape features could not be extracted.",
              flush=True)
        raise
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
