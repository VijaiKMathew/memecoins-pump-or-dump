"""Snapshot features per token from day tape parquets (Polars, causal).

Windows:
  curve:   pumpfun swaps with ts_rel < 0 pre-migration phase (failed == 0 separated from failed != 0)
  amm:     pumpswap swaps with 0 <= ts_rel <= 60 (entry window; decision clock, WSOL-inverted)
  launch:  pumpfun_token_creation.csv launch metadata
  physics: cross-venue curve->AMM inventory exit & constant-product reserve physics

All features are token-local, cumulative, and computable by decision time
(mt + 60s). No cross-token or future stats.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

WSOL = "So11111111111111111111111111111111111111112"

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
    cur_all = pumpfun.filter(pl.col("ts_rel") < 0)
    if "direction" in cur_all.columns:
        is_buy_expr = pl.col("direction").cast(pl.String).fill_null("").str.to_lowercase().str.starts_with("b")
    else:
        is_buy_expr = pl.col("sol") > 0

    cur_all = cur_all.with_columns(is_buy_expr.alias("is_buy"))
    cur = cur_all.filter(pl.col("failed") == 0)

    failed_agg = cur_all.group_by("mint").agg(
        (pl.col("failed") != 0).sum().alias("c_failed"),
    )

    g = cur.group_by("mint").agg(
        pl.len().alias("c_n"),
        pl.col("sol").sum().alias("c_sol_vol"),
        pl.col("is_buy").sum().alias("c_n_buy"),
        (~pl.col("is_buy")).sum().alias("c_n_sell"),
        pl.when(pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("c_sol_buy"),
        pl.when(~pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("c_sol_sell"),
        pl.col("sol").abs().median().alias("c_med_sol"),
        (pl.col("sol").abs() >= 5).sum().alias("c_whales"),
        pl.col("wallet").n_unique().alias("c_wallets"),
        pl.col("ts_rel").min().alias("c_first"),
        pl.col("ts_rel").max().alias("c_last"),
        pl.col("new_price").drop_nulls().first().alias("c_p_first"),
        pl.col("new_price").drop_nulls().last().alias("c_p_last"),
        pl.col("new_price").drop_nulls().max().alias("c_p_max"),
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
    g = g.join(failed_agg, on="mint", how="left").join(top1, on="mint", how="left").join(v_share_recent, on="mint", how="left")
    g = g.with_columns(
        pl.col("c_failed").fill_null(0),
        (pl.col("c_n_buy") / (pl.col("c_n") + 1e-9)).alias("c_buy_share"),
        (pl.col("c_sol_buy") / (pl.col("c_sol_buy") + pl.col("c_sol_sell") + 1e-9)).alias("c_sol_buy_share"),
        (pl.col("c_failed") / (pl.col("c_n") + pl.col("c_failed") + 1e-9)).alias("c_failed_share"),
        (pl.col("c_p_last") / (pl.col("c_p_first") + 1e-12)).alias("c_ret"),
        (pl.col("c_p_last") / (pl.col("c_p_max") + 1e-12)).alias("c_dd"),
        (pl.col("c_last") - pl.col("c_first")).alias("c_duration"),
        (pl.col("c_whales") / (pl.col("c_n") + 1e-9)).alias("c_whale_share"),
    ).drop(["c_failed", "c_p_max", "c_first", "c_p_first"]).drop_nulls(subset=["c_p_last"])
    return g


def amm_feats(pumpswap: pl.DataFrame) -> pl.DataFrame:
    amm = pumpswap.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
    if amm.height == 0:
        return pl.DataFrame({"mint": pl.Series([], dtype=pl.String)})

    if "direction" in amm.columns:
        raw_b = pl.col("direction").cast(pl.String).fill_null("").str.to_uppercase().str.starts_with("B")
        if "base_token" in amm.columns:
            sol_is_base = pl.col("base_token").cast(pl.String).fill_null("").str.strip_chars("\x00").eq(WSOL)
            is_buy_expr = pl.when(sol_is_base).then(~raw_b).otherwise(raw_b)
        else:
            is_buy_expr = raw_b
    else:
        is_buy_expr = pl.col("sol") > 0

    amm = amm.with_columns(is_buy_expr.alias("is_buy"))

    depth_cols = [c for c in ("pool_quote_token_reserves_after", "pool_quote_token_reserves_before", "user_quote_token_reserves") if c in amm.columns]
    depth_first = (pl.coalesce(depth_cols) / 1e9) if depth_cols else pl.lit(np.nan)
    late = (pl.col("ts_rel") >= 45)
    g = amm.group_by("mint").agg(
        pl.len().alias("a_n"),
        pl.col("sol").sum().alias("a_sol"),
        pl.col("is_buy").sum().alias("a_n_buy"),
        (~pl.col("is_buy")).sum().alias("a_n_sell"),
        pl.when(pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("a_sol_buy"),
        pl.when(~pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("a_sol_sell"),
        pl.col("signing_wallet").n_unique().alias("a_wallets"),
        depth_first.first().alias("a_depth_first"),
        depth_first.last().alias("a_depth_last"),
        (pl.when(late).then(pl.col("sol")).otherwise(0.0).sum() / (pl.col("sol").abs().sum() + 1e-9)).alias("a_late_share"),
        (pl.when(late & pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum() / (pl.when(late).then(pl.col("sol")).otherwise(0.0).sum() + 1e-9)).alias("a_late_buy_share"),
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
        (pl.col("a_sol_buy") / (pl.col("a_sol_buy") + pl.col("a_sol_sell") + 1e-9)).alias("a_sol_buy_share"),
        (pl.col("a_sol_buy") - pl.col("a_sol_sell")).alias("a_net_sol"),
        (pl.col("a_p_last") / (pl.col("a_p_max") + 1e-12)).alias("a_dd"),
        (pl.col("a_depth_last") / (pl.col("a_depth_first") + 1e-9)).alias("a_depth_ret"),
        (pl.col("a_p_last") / (pl.col("a_p_first") + 1e-12)).alias("a_ret"),
    ).drop(["a_p_max", "a_p_first"])
    return g


def position_and_physics_feats(pumpfun: pl.DataFrame, pumpswap: pl.DataFrame) -> pl.DataFrame:
    """Cross-venue curve->AMM inventory exit and constant-product reserve physics."""
    cur = pumpfun.filter((pl.col("ts_rel") < 0) & (pl.col("failed") == 0))
    if "tok" not in cur.columns or "tok" not in pumpswap.columns:
        return pl.DataFrame({"mint": pl.Series([], dtype=pl.String)})

    c_is_buy = (
        pl.col("direction").cast(pl.String).fill_null("").str.to_lowercase().str.starts_with("b")
        if "direction" in cur.columns
        else (pl.col("sol") > 0)
    )
    c_wal = (
        cur.with_columns(
            pl.when(c_is_buy).then(pl.col("tok")).otherwise(-pl.col("tok")).alias("signed_tok"),
            pl.when(c_is_buy).then(pl.col("sol")).otherwise(0.0).alias("buy_sol"),
        )
        .group_by(["mint", "wallet"])
        .agg(
            pl.col("signed_tok").sum().clip(lower_bound=0.0).alias("curve_held_tok"),
            pl.col("buy_sol").sum().alias("curve_buy_sol"),
        )
        .filter(pl.col("curve_held_tok") > 0)
    )

    amm = pumpswap.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
    if amm.height == 0:
        return pl.DataFrame({"mint": pl.Series([], dtype=pl.String)})

    raw_b = (
        pl.col("direction").cast(pl.String).fill_null("").str.to_uppercase().str.starts_with("B")
        if "direction" in amm.columns
        else (pl.col("sol") > 0)
    )
    if "base_token" in amm.columns:
        sol_base = pl.col("base_token").cast(pl.String).fill_null("").str.strip_chars("\x00").eq(WSOL)
        a_is_buy = pl.when(sol_base).then(~raw_b).otherwise(raw_b)
    else:
        a_is_buy = raw_b

    a_wal = (
        amm.with_columns(a_is_buy.alias("is_buy"))
        .group_by(["mint", pl.col("signing_wallet").alias("wallet")])
        .agg(
            pl.when(~pl.col("is_buy")).then(pl.col("tok")).otherwise(0.0).sum().alias("amm_sell_tok"),
            pl.when(pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("amm_buy_sol"),
        )
    )

    merged = c_wal.join(a_wal, on=["mint", "wallet"], how="left").with_columns(
        pl.col("amm_sell_tok").fill_null(0.0),
        pl.min_horizontal("curve_held_tok", pl.col("amm_sell_tok").fill_null(0.0)).alias("exited_tok"),
        pl.col("curve_buy_sol").rank("ordinal", descending=True).over("mint").alias("whale_rk"),
    )

    inv = merged.group_by("mint").agg(
        (pl.col("exited_tok").sum() / (pl.col("curve_held_tok").sum() + 1e-9)).alias("curve_inventory_exit_share"),
        (
            pl.when(pl.col("whale_rk") <= 3).then(pl.col("exited_tok")).otherwise(0.0).sum()
            / (pl.when(pl.col("whale_rk") <= 3).then(pl.col("curve_held_tok")).otherwise(0.0).sum() + 1e-9)
        ).alias("curve_whale3_exit_share"),
    )
    return inv


def launch_feats(creation_csv: Path) -> pl.DataFrame:
    schema = {c: pl.Float64 for c in LAUNCH_FEATS}
    lc = pl.read_csv(creation_csv, schema_overrides={"mint": pl.String, "created_ts": pl.Int64, **schema})
    out = lc.select(["mint", "created_ts", *LAUNCH_FEATS])
    return out


def _read_parquet_cols(path: Path, wanted: list[str]) -> pl.DataFrame:
    schema_cols = set(pl.read_parquet_schema(path).keys())
    return pl.read_parquet(path, columns=[c for c in wanted if c in schema_cols])


def build_day(mint_mt: pl.DataFrame, curve_path: Path, swap_path: Path, creation_csv: Path) -> pl.DataFrame:
    """mint_mt: columns [mint, mt]. Returns token-level snapshot features."""
    pf = _read_parquet_cols(curve_path, [
        "mint", "ts_rel", "ts", "direction", "sol", "tok", "failed", "wallet", "new_price",
    ])
    ps = _read_parquet_cols(swap_path, [
        "mint", "ts_rel", "direction", "base_token", "sol", "tok", "signing_wallet", "new_price",
        "pool_quote_token_reserves_after", "pool_quote_token_reserves_before", "user_quote_token_reserves",
    ])
    snap = (
        mint_mt.join(curve_feats(pf), on="mint", how="left")
        .join(amm_feats(ps), on="mint", how="left")
        .join(position_and_physics_feats(pf, ps), on="mint", how="left")
    )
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
