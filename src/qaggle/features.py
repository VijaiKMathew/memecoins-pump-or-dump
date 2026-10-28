"""Snapshot features per token from day tape parquets (Polars, causal).

Windows:
  curve:   pumpfun swaps with ts_rel < 0 pre-migration phase
  amm:     pumpswap swaps with 0 <= ts_rel <= 60 (entry window; decision clock)
  launch:  pumpfun_token_creation.csv launch metadata

All features are token-local, cumulative, and computable by decision time
(mt + 60s). No cross-token or future stats. EXP-003.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

LAUNCH_FEATS = [
    "bundle_size", "gas_used", "amount_of_instructions", "amount_of_lookup_reads",
    "amount_of_lookup_writes", "bundled_buys_count", "dev_balance",
    "creation_ix_index", "direct_pf_invocation", "mayhem_mode", "is_cashback_enabled",
]


def _name_stats(name: str, symbol: str) -> dict:
    name = name or ""
    symbol = symbol or ""
    return {
        "name_len": len(name),
        "name_upper_share": sum(c.isupper() for c in name) / max(len(name), 1),
        "name_digit_share": sum(c.isdigit() for c in name) / max(len(name), 1),
        "symbol_len": len(symbol),
        "name_eq_symbol": float(name.strip().lower() == symbol.strip().lower()),
    }


def curve_feats(pumpfun: pl.DataFrame) -> pl.DataFrame:
    cur = pumpfun.filter(pl.col("ts_rel") < 0)
    g = cur.group_by("mint").agg(
        pl.len().alias("c_n"),
        pl.col("sol").sum().alias("c_sol_vol"),
        (pl.col("sol") > 0).sum().alias("c_n_buy"),
        (pl.col("sol") < 0).sum().alias("c_n_sell"),
        pl.col("sol").abs().median().alias("c_med_sol"),
        (pl.col("sol").abs() >= 5).sum().alias("c_whales"),
        pl.col("wallet").n_unique().alias("c_wallets"),
        (pl.col("failed") == 1).sum().alias("c_failed"),
        pl.col("ts_rel").min().alias("c_first"),
        pl.col("ts_rel").max().alias("c_last"),
        pl.col("new_price").drop_nulls().first().alias("c_p_first"),
        pl.col("new_price").drop_nulls().last().alias("c_p_last"),
        pl.col("new_price").drop_nulls().max().alias("c_p_max"),
        pl.col("ts").max().alias("_curve_last_ts"),
        # concentration: top wallet share of abs volume
    )
    top1 = (
        cur.with_columns((pl.col("sol").abs()).alias("v"))
        .group_by(["mint", "wallet"], maintain_order=False).agg(pl.col("v").sum().alias("wv"))
        .group_by("mint").agg(
            (pl.col("wv").max() / (pl.col("wv").sum() + 1e-9)).alias("c_top1_share"),
            pl.col("wallet").n_unique().alias("_dup"),
        ).drop("_dup")
    )
    cur = cur.with_columns((pl.col("sol").abs()).alias("v"))
    v_share_recent = (
        cur.with_columns((pl.col("ts_rel") >= -600).alias("recent"))
        .group_by("mint").agg(
            (pl.when(pl.col("recent")).then(pl.col("v")).otherwise(0.0).sum() / (pl.col("v").sum() + 1e-9)).alias("c_recent600_share"),
        )
    )
    g = g.join(top1, on="mint", how="left").join(v_share_recent, on="mint", how="left")
    g = g.with_columns(
        (pl.col("c_n_buy") / (pl.col("c_n") + 1e-9)).alias("c_buy_share"),
        (pl.col("c_failed") / (pl.col("c_n") + pl.col("c_failed") + 1e-9)).alias("c_failed_share"),
        (pl.col("c_p_last") / (pl.col("c_p_first") + 1e-12)).alias("c_ret"),
        (pl.col("c_p_last") / (pl.col("c_p_max") + 1e-12)).alias("c_dd"),
        (pl.col("c_last") - pl.col("c_first")).alias("c_duration"),
        (pl.col("c_whales") / (pl.col("c_n") + 1e-9)).alias("c_whale_share"),
    ).drop(["c_n_buy", "c_failed", "c_p_max", "c_first", "c_p_first"]).drop_nulls(subset=["c_p_last"])
    return g


def amm_feats(pumpswap: pl.DataFrame) -> pl.DataFrame:
    amm = pumpswap.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
    if amm.height == 0:
        return pl.DataFrame({"mint": pumpfun.get_column("mint") if hasattr(pumpfun, "get_column") else []})
    depth_first = pl.coalesce(["pool_quote_token_reserves_before", "user_quote_token_reserves"]) / 1e9
    late = (pl.col("ts_rel") >= 45)
    g = amm.group_by("mint").agg(
        pl.len().alias("a_n"),
        pl.col("sol").sum().alias("a_sol"),
        (pl.col("sol") > 0).sum().alias("a_n_buy"),
        pl.col("signing_wallet").n_unique().alias("a_wallets"),
        depth_first.first().alias("a_depth_first"),
        depth_first.last().alias("a_depth_last"),
        (pl.when(late).then(pl.col("sol")).otherwise(0.0).sum() / (pl.col("sol").abs().sum() + 1e-9)).alias("a_late_share"),
        pl.col("new_price").drop_nulls().first().alias("a_p_first"),
        pl.col("new_price").drop_nulls().last().alias("a_p_last"),
        pl.col("new_price").drop_nulls().max().alias("a_p_max"),
        pl.col("sol").first().alias("a_entry_sol"),
    )
    top1 = amm.group_by(["mint", "signing_wallet"]).agg(pl.col("sol").abs().sum().alias("wv"))
    top1 = top1.group_by("mint").agg(
        (pl.col("wv").max() / (pl.col("wv").sum() + 1e-9)).alias("a_top1"),
    )
    g = g.join(top1, on="mint", how="left")
    g = g.with_columns(
        (pl.col("a_n_buy") / (pl.col("a_n") + 1e-9)).alias("a_buy_share"),
        (pl.col("a_p_last") / (pl.col("a_p_max") + 1e-12)).alias("a_dd"),
        (pl.col("a_depth_last") / (pl.col("a_depth_first") + 1e-9)).alias("a_depth_ret"),
        (pl.col("a_p_last") / (pl.col("a_p_first") + 1e-12)).alias("a_ret"),
    ).drop(["a_n_buy", "a_p_max", "a_p_first"])
    return g


def launch_feats(creation_csv: Path) -> pl.DataFrame:
    schema = {c: pl.Float64 for c in LAUNCH_FEATS}
    lc = pl.read_csv(creation_csv, schema_overrides={"mint": pl.String, "created_ts": pl.Int64, **schema})
    out = lc.select(["mint", "created_ts", *LAUNCH_FEATS])
    return out


def build_day(mint_mt: pl.DataFrame, curve_path: Path, swap_path: Path, creation_csv: Path) -> pl.DataFrame:
    """mint_mt: columns [mint, mt]. Returns token-level snapshot features."""
    pf = pl.read_parquet(curve_path, columns=[
        "mint", "ts_rel", "ts", "sol", "failed", "wallet", "new_price"])
    ps = pl.read_parquet(swap_path, columns=[
        "mint", "ts_rel", "sol", "signing_wallet", "new_price",
        "pool_quote_token_reserves_before", "user_quote_token_reserves"])
    snap = mint_mt.join(curve_feats(pf), on="mint", how="left").join(amm_feats(ps), on="mint", how="left")
    snap = snap.join(launch_feats(creation_csv), on="mint", how="left")
    snap = snap.with_columns(
        (pl.col("mt") - pl.col("created_ts")).alias("age_s"),
        (pl.col("a_p_last") / (pl.col("c_p_last") + 1e-12)).alias("migration_pop"),
    ).drop(["created_ts"])
    snap = snap.drop_nulls(subset=["mt"]).sort("mt")
    feats = [c for c in snap.columns if c not in ("mint", "mt")]
    snap = snap.with_columns([pl.col(c).fill_null(np.nan).cast(pl.Float32) for c in feats])
    snap = snap.fill_nan(None)
    return snap
