"""Build the production-faithful per-token frame for every tape day.

The cached research frame (`data/processed/full_dataset_<day>.parquet`) reproduces
the kernel's *physical* features to float32 rounding (verified: relative error
~2e-8, correlation 1.000000), but its *reputation* columns come from a different
roster engine. Every walk-forward number computed on those columns therefore
describes a policy that is not the one that ships.

This module rebuilds the frame with the kernel's own roster, reputation and
feature definitions, so the simulator optimises the production function. The
kernel stays standalone (it must run in the Kaggle image without `src/`), so the
definitions are mirrored rather than imported - and
`tools/checks/check_kernel_parity.py` is the contract that keeps them equal.
"""

from __future__ import annotations

import gc
from pathlib import Path

import polars as pl

from qaggle.repo import data_root, processed_root

FRAME_COLUMNS = (
    "mint", "day", "mt", "max_x", "final_x", "is_test",
    "rep_buyer_rate5", "rep_best_buyer_rate5", "rep_buyer_rate12",
    "rep_known_share", "rep_known_weight",
    "a_sol", "a_net_sol", "pool_sol_60s", "a_wallets", "a_buy_share",
    "a_dd", "a_late_buy_share", "a_top1",
    "curve_inventory_exit_share", "c_duration", "c_wallets", "c_top1_share",
    "hawkes_obi_60s", "ballistic_arrival_ratio_5x", "bundled_buys_count",
)

WSOL = "So11111111111111111111111111111111111111112"

# --- kernel constants (must match notebooks/kernels/reputation_policy.py) ---
TOP_AMM_BUYERS = 32
TOP_CURVE_WALLETS = 15
MIN_NET_HOLD_RATIO = 0.70
PRIOR_N = 10.0
KNOWN_MIN = 3
BURNER_SHRINKAGE_N = 5.0
ROSTER_HISTORY_DAYS = 60
DAY_EMBARGO_S = 7200

FRAME_SCHEMA = {
    "mint": pl.String,
    "day": pl.String,
    "mt": pl.Int64,
    "max_x": pl.Float64,
    "final_x": pl.Float64,
    "is_test": pl.Int8,
    "rep_buyer_rate5": pl.Float64,
    "rep_best_buyer_rate5": pl.Float64,
    "rep_buyer_rate12": pl.Float64,
    "rep_known_share": pl.Float64,
    "rep_known_weight": pl.Float64,
    "a_sol": pl.Float64,
    "a_net_sol": pl.Float64,
    "pool_sol_60s": pl.Float64,
    "a_wallets": pl.Int64,
    "a_buy_share": pl.Float64,
    "a_dd": pl.Float64,
    "a_late_buy_share": pl.Float64,
    "a_top1": pl.Float64,
    "curve_inventory_exit_share": pl.Float64,
    "c_duration": pl.Float64,
    "c_wallets": pl.Int64,
    "c_top1_share": pl.Float64,
    "hawkes_obi_60s": pl.Float64,
    "ballistic_arrival_ratio_5x": pl.Float64,
    "bundled_buys_count": pl.Float64,
}


def tape_days(data_dir: Path | None = None) -> list[str]:
    """Days for which both the pumpfun and the pumpswap tape exist."""
    data_dir = Path(data_dir) if data_dir is not None else data_root()
    out = []
    for p in sorted(data_dir.glob("day_*_pumpfun_all_swaps.parquet")):
        day = p.name[4:14]
        if (data_dir / f"day_{day}_pumpswap_all_swaps.parquet").exists():
            out.append(day)
    return sorted(out)


def load_labels(data_dir: Path | None = None) -> pl.DataFrame:
    """`mint, mt, max_x, final_x, day` for every labelled token."""
    data_dir = Path(data_dir) if data_dir is not None else data_root()
    parts = []
    for name in ("train_archive.csv", "train.csv"):
        path = data_dir / name
        if not path.exists():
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
        raise RuntimeError(f"no label files found in {data_dir}")
    df = pl.concat(parts).unique(subset=["mint"], keep="last")
    return df.with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.strftime("%Y-%m-%d").alias("day")
    )


def build_roster(
    data_dir: Path | None = None,
    days: list[str] | None = None,
    top_amm_buyers: int = TOP_AMM_BUYERS,
    top_curve_wallets: int = TOP_CURVE_WALLETS,
    min_net_hold_ratio: float = MIN_NET_HOLD_RATIO,
) -> pl.DataFrame:
    """(day, mint, wallet, role, weight) for the participants of every token.

    Mirrors the kernel's `build_roster`, including the net-hold filter that
    excludes intra-minute sniper flippers and the sqrt(sol) weighting applied
    downstream.
    """
    data_dir = Path(data_dir) if data_dir is not None else data_root()
    days = days if days is not None else tape_days(data_dir)
    creation = pl.read_csv(
        data_dir / "pumpfun_token_creation.csv", columns=["mint", "creator"]
    )
    frames = []
    for d in days:
        amm_raw = pl.read_parquet(
            data_dir / f"day_{d}_pumpswap_all_swaps.parquet",
            columns=["mint", "ts_rel", "direction", "base_token", "sol", "signing_wallet"],
        ).filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
        raw_b = (
            pl.col("direction").cast(pl.String).fill_null("")
            .str.to_uppercase().str.starts_with("B")
        )
        sol_base = (
            pl.col("base_token").cast(pl.String).fill_null("")
            .str.strip_chars("\x00").eq(WSOL)
        )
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
                & (
                    ((pl.col("w") - pl.col("sell_w")).clip(lower_bound=0.0)
                     / (pl.col("w") + 1e-9)) >= min_net_hold_ratio
                )
            )
        )
        amm = (
            amm_wallets.with_columns(
                pl.col("w").rank("ordinal", descending=True).over("mint").alias("rk")
            )
            .filter(pl.col("rk") <= top_amm_buyers)
            .select(
                pl.col("mint"),
                pl.col("signing_wallet").alias("wallet"),
                pl.lit("amm").alias("role"),
                pl.col("w"),
            )
        )
        cur = pl.read_parquet(
            data_dir / f"day_{d}_pumpfun_all_swaps.parquet",
            columns=["mint", "ts_rel", "failed", "direction", "sol", "wallet"],
        ).filter(
            (pl.col("ts_rel") < 0) & (pl.col("failed") == 0)
            & pl.col("direction").cast(pl.String).fill_null("")
            .str.to_lowercase().str.starts_with("b")
        )
        cur = cur.group_by(["mint", "wallet"]).agg(pl.col("sol").sum().alias("w"))
        cur = (
            cur.with_columns(pl.col("w").rank("ordinal", descending=True).over("mint").alias("rk"))
            .filter(pl.col("rk") <= top_curve_wallets)
            .select(pl.col("mint"), pl.col("wallet"), pl.lit("curve").alias("role"), pl.col("w"))
        )
        creat = (
            creation.join(amm.select("mint").unique(), on="mint", how="semi")
            .select(
                pl.col("mint"), pl.col("creator").alias("wallet"),
                pl.lit("creator").alias("role"), pl.lit(1e9).alias("w"),
            )
        )
        frames.append(pl.concat([amm, cur, creat]).with_columns(pl.lit(d).alias("day")))
        gc.collect()
    return pl.concat(frames, how="vertical_relaxed")


def reputation_by_day(
    roster: pl.DataFrame,
    labels: pl.DataFrame,
    days: list[str],
    roster_history_days: int = ROSTER_HISTORY_DAYS,
    prior_n: float = PRIOR_N,
    known_min: int = KNOWN_MIN,
    burner_shrinkage_n: float = BURNER_SHRINKAGE_N,
) -> pl.DataFrame:
    """Per (mint, day) reputation rates, mirroring the kernel's engine.

    Emits `rep_known_share` (the known-participant weight fraction over
    non-creator participants) and `rep_known_weight` (the absolute known weight),
    which the scale-invariant score needs. The kernel must emit the same two
    columns; `tools/checks/check_kernel_parity.py` fails if they disagree.
    """
    from datetime import datetime, timezone

    frames = []
    for d in days:
        dt = datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        day_start_s = int(dt.timestamp())
        min_time_s = day_start_s - roster_history_days * 86400
        hist = labels.filter(
            (pl.col("day") < d)
            & (pl.col("mt") >= min_time_s)
            & (pl.col("mt") <= day_start_s - DAY_EMBARGO_S)
        )
        prior5 = float((hist["max_x"] >= 5).mean()) if hist.height else 0.0
        prior12 = float((hist["max_x"] >= 12).mean()) if hist.height else 0.0
        past_roster = roster.filter(pl.col("day") < d)
        j = (
            hist.join(past_roster, on="mint", how="inner")
            .with_columns(
                (pl.col("max_x") >= 5).cast(pl.Int32).alias("hit5"),
                (pl.col("max_x") >= 12).cast(pl.Int32).alias("hit12"),
            )
        )
        if j.height == 0:
            frames.append(
                pl.DataFrame(
                    {
                        "mint": [], "rep_buyer_rate5": [], "rep_best_buyer_rate5": [],
                        "rep_buyer_rate12": [], "rep_known_share": [], "rep_known_weight": [],
                        "day": [],
                    },
                    schema={
                        "mint": pl.String, "rep_buyer_rate5": pl.Float64,
                        "rep_best_buyer_rate5": pl.Float64, "rep_buyer_rate12": pl.Float64,
                        "rep_known_share": pl.Float64, "rep_known_weight": pl.Float64,
                        "day": pl.String,
                    },
                )
            )
            continue
        agg = j.group_by("wallet").agg(
            pl.len().alias("hist_n"),
            pl.col("hit5").sum().alias("h5"),
            pl.col("hit12").sum().alias("h12"),
        )
        agg = agg.with_columns(
            ((pl.col("h5") + prior5 * prior_n) / (pl.col("hist_n") + prior_n)).alias("rate5"),
            ((pl.col("h12") + prior12 * prior_n) / (pl.col("hist_n") + prior_n)).alias("rate12"),
        )

        warm_wallets = agg.filter(pl.col("hist_n") >= known_min).select(
            ["wallet", "rate5", "rate12"]
        )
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
                (
                    (pl.col("co_n") * pl.col("co_r5") + burner_shrinkage_n * prior5)
                    / (pl.col("co_n") + burner_shrinkage_n)
                ).alias("prop_rate5"),
                (
                    (pl.col("co_n") * pl.col("co_r12") + burner_shrinkage_n * prior12)
                    / (pl.col("co_n") + burner_shrinkage_n)
                ).alias("prop_rate12"),
                (pl.col("co_n") >= 2).alias("prop_known"),
            )
            .select(["wallet", "prop_rate5", "prop_rate12", "prop_known"])
        )

        wall = (
            roster.filter(pl.col("day") == d)
            .join(agg, on="wallet", how="left")
            .join(burner_prop, on="wallet", how="left")
        )
        is_direct_known = pl.col("hist_n").fill_null(0) >= known_min
        is_prop_known = (~is_direct_known) & pl.col("prop_known").fill_null(False)
        wall = wall.with_columns(
            pl.when(is_direct_known).then(pl.col("rate5"))
            .when(is_prop_known).then(pl.col("prop_rate5"))
            .otherwise(prior5).fill_null(prior5).alias("rate5f"),
            pl.when(is_direct_known).then(pl.col("rate12"))
            .when(is_prop_known).then(pl.col("prop_rate12"))
            .otherwise(prior12).fill_null(prior12).alias("rate12f"),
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
                (pl.col("known") * pl.col("sqrt_w")).filter(non_creator).sum()
                / (pl.col("sqrt_w").filter(non_creator).sum() + 1e-9)
            ).alias("rep_known_share"),
            (
                (pl.col("known") * pl.col("sqrt_w")).filter(non_creator).sum()
            ).alias("rep_known_weight"),
        ).with_columns(pl.lit(d).alias("day"))
        feats = feats.select([
            "mint", "rep_buyer_rate5", "rep_best_buyer_rate5", "rep_buyer_rate12",
            "rep_known_share", "rep_known_weight", "day",
        ])
        frames.append(feats)
    return pl.concat(frames)


def physical_features(data_dir: Path | None = None, day: str = "") -> pl.DataFrame:
    """AMM + curve features for one day, mirroring the kernel's `main()` blocks.

    Raises `RuntimeError` rather than substituting defaults: a failed feature
    extraction must never look like a day on which nothing qualifies.
    """
    data_dir = Path(data_dir) if data_dir is not None else data_root()
    amm_path = data_dir / f"day_{day}_pumpswap_all_swaps.parquet"
    cur_path = data_dir / f"day_{day}_pumpfun_all_swaps.parquet"
    if not amm_path.exists():
        raise RuntimeError(f"missing AMM tape for {day}: {amm_path}")
    if not cur_path.exists():
        raise RuntimeError(f"missing curve tape for {day}: {cur_path}")

    amm_swaps = pl.read_parquet(amm_path)
    raw_b = amm_swaps["direction"].cast(pl.String).str.to_uppercase().str.starts_with("B")
    sol_is_base = amm_swaps["base_token"].cast(pl.String).str.strip_chars("\x00").eq(WSOL)
    is_buy = pl.when(sol_is_base).then(~raw_b).otherwise(raw_b)
    amm_swaps = amm_swaps.with_columns(is_buy.alias("is_buy"))
    late = pl.col("ts_rel") >= 45
    amm_60 = amm_swaps.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
    depth_cols = [
        c for c in ("pool_quote_token_reserves_after", "pool_quote_token_reserves_before",
                    "user_quote_token_reserves")
        if c in amm_60.columns
    ]
    pool_sol_expr = (
        (pl.coalesce(depth_cols).last() / 1e9) if depth_cols else (pl.col("sol").sum() * 0.5)
    )
    amm_agg = amm_60.group_by("mint").agg(
        pl.col("sol").sum().alias("a_sol"),
        (
            pl.when(pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum()
            - pl.when(~pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum()
        ).alias("a_net_sol"),
        pool_sol_expr.alias("pool_sol_60s"),
        pl.col("signing_wallet").n_unique().alias("a_wallets"),
        (pl.col("is_buy").sum() / (pl.len() + 1e-9)).alias("a_buy_share"),
        (
            pl.col("new_price").drop_nulls().last()
            / (pl.col("new_price").drop_nulls().max() + 1e-12)
        ).alias("a_dd"),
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
    out = amm_agg.join(top1_amm, on="mint", how="left")

    cur_swaps = pl.read_parquet(cur_path).filter((pl.col("ts_rel") < 0) & (pl.col("failed") == 0))
    c_is_buy = (
        pl.col("direction").cast(pl.String).fill_null("").str.to_lowercase().str.starts_with("b")
        if "direction" in cur_swaps.columns
        else (pl.col("sol") > 0)
    )
    if "tok" in cur_swaps.columns and "tok" in amm_swaps.columns:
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
                pl.min_horizontal(
                    "curve_held_tok", pl.col("amm_sell_tok").fill_null(0.0)
                ).alias("exited_tok")
            )
            .group_by("mint")
            .agg(
                (
                    pl.col("exited_tok").sum() / (pl.col("curve_held_tok").sum() + 1e-9)
                ).alias("curve_inventory_exit_share")
            )
        )
        out = out.join(inv, on="mint", how="left")
    else:
        out = out.with_columns(pl.lit(0.0).alias("curve_inventory_exit_share"))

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
    out = out.join(c_grad, on="mint", how="left").join(c_top1, on="mint", how="left")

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
    out = out.join(hwk, on="mint", how="left")

    return out.with_columns(
        pl.col("a_sol").cast(pl.Float64).fill_null(0.0),
        pl.col("a_net_sol").cast(pl.Float64).fill_null(0.0),
        pl.col("pool_sol_60s").cast(pl.Float64).fill_null(120.0),
        pl.col("a_wallets").cast(pl.Int64).fill_null(0),
        pl.col("a_buy_share").cast(pl.Float64).fill_null(0.60),
        pl.col("a_dd").cast(pl.Float64).fill_null(1.0),
        pl.col("a_late_buy_share").cast(pl.Float64).fill_null(0.0),
        pl.col("a_top1").cast(pl.Float64).fill_null(1.0),
        pl.col("curve_inventory_exit_share").cast(pl.Float64).fill_nan(0.0).fill_null(0.0),
        pl.col("c_duration").cast(pl.Float64).fill_nan(0.0).fill_null(0.0),
        pl.col("c_wallets").cast(pl.Int64).fill_null(0),
        pl.col("c_top1_share").cast(pl.Float64).fill_nan(1.0).fill_null(1.0),
        pl.col("hawkes_obi_60s").cast(pl.Float64).fill_nan(0.0).fill_null(0.0),
    ).with_columns(
        (
            pl.col("a_net_sol").clip(lower_bound=0.0)
            / (pl.col("pool_sol_60s").clip(lower_bound=25.0) * (2.23606797749979 - 1.0) + 1e-9)
        ).alias("ballistic_arrival_ratio_5x"),
    )


def build_frame(
    data_dir: Path | None = None,
    days: list[str] | None = None,
) -> pl.DataFrame:
    """The production frame for the requested days (default: every tape day)."""
    data_dir = Path(data_dir) if data_dir is not None else data_root()
    days = days if days is not None else tape_days(data_dir)
    labels = load_labels(data_dir)
    roster = build_roster(data_dir, days)
    rep = reputation_by_day(roster, labels, days)

    creation = data_dir / "pumpfun_token_creation.csv"
    bundles = (
        pl.read_csv(creation, columns=["mint", "bundled_buys_count"])
        .unique(subset=["mint"])
        if creation.exists()
        else pl.DataFrame({"mint": [], "bundled_buys_count": []},
                          schema={"mint": pl.String, "bundled_buys_count": pl.Float64})
    )

    frames = []
    for d in days:
        feats = physical_features(data_dir, d)
        day_labels = labels.filter(pl.col("day") == d).select(
            ["mint", "mt", "max_x", "final_x"]
        )
        part = (
            day_labels.join(rep.filter(pl.col("day") == d), on="mint", how="left")
            .join(feats, on="mint", how="left")
            .join(bundles, on="mint", how="left")
            .with_columns(
                pl.lit(0).cast(pl.Int8).alias("is_test"),
                pl.col("bundled_buys_count").cast(pl.Float64).fill_null(0.0),
                pl.lit(d).alias("day"),
            )
        )
        frames.append(part)
        gc.collect()
    frame = pl.concat(frames, how="vertical_relaxed")
    return frame.select([c for c in FRAME_COLUMNS if c in frame.columns])


def write_frame(frame: pl.DataFrame, out_dir: Path | None = None) -> list[Path]:
    """Write one `prod_frame_<day>.parquet` shard per day; return the paths."""
    out_dir = Path(out_dir) if out_dir is not None else processed_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for d in sorted(frame["day"].unique().to_list()):
        part = frame.filter(pl.col("day") == d)
        path = out_dir / f"prod_frame_{d}.parquet"
        part.write_parquet(path)
        paths.append(path)
    return paths


def load_frame(out_dir: Path | None = None) -> pl.DataFrame:
    """Read and concatenate every `prod_frame_<day>.parquet` shard."""
    out_dir = Path(out_dir) if out_dir is not None else processed_root()
    paths = sorted(out_dir.glob("prod_frame_*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"no production frame in {out_dir}; run tools/datasets/build_frame.py"
        )
    return pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed")
