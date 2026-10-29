# Task 01: Fix Trade Direction, WSOL Inversion & Leakage Bugs (Small/Medium Model Spec)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.mdCURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


## Target Files
1. `src/qaggle/features.py`
2. `tools/eval/experiments/exp004_rep.py`

---

## 1. ELI25 ("Explain Like I'm 25"): What Is Broken and Why?

In our raw trade files (`day_*_pumpfun_all_swaps.parquet` and `day_*_pumpswap_all_swaps.parquet`), the `sol` column is **always a positive number (`sol >= 0`)**—it measures the *size* of the trade, not whether someone bought or sold!
- **Bug 1 (Every trade counted as a buy):** `src/qaggle/features.py` currently writes `(pl.col("sol") > 0).sum().alias("c_n_buy")` and `(pl.col("sol") < 0).sum().alias("c_n_sell")`. Because `sol` is never negative, `c_n_sell` is **always 0** and `c_buy_share` is **always 100%** for every token!
- **Bug 2 (WSOL orientation inversion on PumpSwap):** In PumpSwap AMM swaps, the column `direction` (`"B"` or `"S"`) is relative to `base_token`. Usually `base_token` is the memecoin, so `"B"` = Buy memecoin. **However**, when `base_token == "So11111111111111111111111111111111111111112"` (Wrapped SOL), `"B"` means buying WSOL—which is **selling (dumping) the memecoin**!
- **Bug 3 (Failed transactions polluting curve volume):** In `pumpfun_all_swaps.parquet`, rows with `failed == 1` are reverted transactions that never executed. Counting them inside `c_n`, `c_sol_vol`, or `c_p_last` corrupts the curve features.
- **Bug 4 (`build_day()` missing columns & leaking `_curve_last_ts`):** `build_day()` in `src/qaggle/features.py` currently omits `"direction"` and `"base_token"` from `pl.read_parquet(..., columns=[...])` and leaves a raw Unix timestamp column `_curve_last_ts` in the output.
- **Bug 5 (`exp004_rep.py` broken `is_test` flag & seller roster bug):** In `tools/eval/experiments/exp004_rep.py`, line 185 sets `pl.lit(0).alias("is_test")` on the combined train+test rows (so `is_test == 1` is empty during `--submit`), and `build_roster` filters `sol > 0` without checking `direction`, mixing AMM dumpers into `TOP_AMM_BUYERS`.

```mermaid
flowchart LR
    Raw["Raw Swap Row\n(direction, base_token, sol, failed)"] --> CheckCurve{"Is Curve Tape?"}
    CheckCurve -->|"Yes (pumpfun)"| FailSplit{"failed == 0?"}
    FailSplit -->|"No (failed != 0)"| Shadow["Aggregate Separately:\nc_failed, c_failed_share\n(Never add to volume/price!)"]
    FailSplit -->|"Yes (Executed)"| DirC["is_buy = direction.lower().starts_with('b')"]
    CheckCurve -->|"No (pumpswap AMM)"| DirA["raw_b = direction.upper().starts_with('B')\nsol_base = (base_token == WSOL)\nis_buy = ~raw_b if sol_base else raw_b"]
    DirC & DirA --> Agg["Compute True Buy/Sell Counts,\nVolumes, Net Flow & Buyer Rosters"]
```

---

## 2. Surgical Instructions for Small/Medium Model

### Step 1: Replace `src/qaggle/features.py` with the Corrected Implementation

Update `src/qaggle/features.py` so that:
1. `WSOL = "So11111111111111111111111111111111111111112"` is defined at module level.
2. `curve_feats(pumpfun: pl.DataFrame)` separates `failed == 0` (executed) from `failed != 0` (reverted), computes `is_buy` from `direction`, drops `_curve_last_ts`, and handles missing `"direction"` gracefully if a legacy schema is passed.
3. `amm_feats(pumpswap: pl.DataFrame)` filters `0 <= ts_rel <= 60`, inverts `direction` when `base_token == WSOL`, computes true buy/sell counts and volumes (`a_n_buy`, `a_n_sell`, `a_sol_buy`, `a_sol_sell`, `a_net_sol`, `a_buy_share`, `a_sol_buy_share`), and computes `a_top1` on true buy/gross volume.
4. `build_day(...)` includes `"direction"` in `curve_path` columns and `"direction"`, `"base_token"`, `"pool_base_token_reserves_after"`, `"pool_quote_token_reserves_after"` in `swap_path` columns (using safe schema intersection via `pl.read_parquet_schema` so missing optional columns never crash).

```python
"""Snapshot features per token from day tape parquets (Polars, causal).

Windows:
  curve:   pumpfun swaps with ts_rel < 0 pre-migration phase
  amm:     pumpswap swaps with 0 <= ts_rel <= 60 (entry window; decision clock)
  launch:  pumpfun_token_creation.csv launch metadata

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
        cur.with_columns(pl.col("sol").abs().alias("v"))
        .group_by(["mint", "wallet"], maintain_order=False)
        .agg(pl.col("v").sum().alias("wv"))
        .group_by("mint")
        .agg((pl.col("wv").max() / (pl.col("wv").sum() + 1e-9)).alias("c_top1_share"))
    )
    v_share_recent = (
        cur.with_columns(
            pl.col("sol").abs().alias("v"),
            (pl.col("ts_rel") >= -600).alias("recent"),
        )
        .group_by("mint")
        .agg(
            (pl.when(pl.col("recent")).then(pl.col("v")).otherwise(0.0).sum() / (pl.col("v").sum() + 1e-9)).alias("c_recent600_share")
        )
    )

    g = (
        g.join(failed_agg, on="mint", how="left")
        .join(top1, on="mint", how="left")
        .join(v_share_recent, on="mint", how="left")
    )
    g = g.with_columns(
        pl.col("c_failed").fill_null(0),
        (pl.col("c_n_buy") / pl.max_horizontal(pl.col("c_n"), pl.lit(1))).alias("c_buy_share"),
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
    depth_expr = (pl.coalesce(depth_cols) / 1e9) if depth_cols else pl.lit(np.nan)
    late = pl.col("ts_rel") >= 45

    g = amm.group_by("mint").agg(
        pl.len().alias("a_n"),
        pl.col("sol").sum().alias("a_sol"),
        pl.col("is_buy").sum().alias("a_n_buy"),
        (~pl.col("is_buy")).sum().alias("a_n_sell"),
        pl.when(pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("a_sol_buy"),
        pl.when(~pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("a_sol_sell"),
        pl.col("signing_wallet").n_unique().alias("a_wallets"),
        depth_expr.first().alias("a_depth_first"),
        depth_expr.last().alias("a_depth_last"),
        (pl.when(late).then(pl.col("sol")).otherwise(0.0).sum() / (pl.col("sol").abs().sum() + 1e-9)).alias("a_late_share"),
        (pl.when(late & pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum() / (pl.when(late).then(pl.col("sol")).otherwise(0.0).sum() + 1e-9)).alias("a_late_buy_share"),
        pl.col("new_price").drop_nulls().first().alias("a_p_first"),
        pl.col("new_price").drop_nulls().last().alias("a_p_last"),
        pl.col("new_price").drop_nulls().max().alias("a_p_max"),
        pl.col("sol").first().alias("a_entry_sol"),
    )
    top1 = (
        amm.group_by(["mint", "signing_wallet"])
        .agg(pl.col("sol").abs().sum().alias("wv"))
        .group_by("mint")
        .agg((pl.col("wv").max() / (pl.col("wv").sum() + 1e-9)).alias("a_top1"))
    )
    g = g.join(top1, on="mint", how="left")
    g = g.with_columns(
        (pl.col("a_n_buy") / pl.max_horizontal(pl.col("a_n"), pl.lit(1))).alias("a_buy_share"),
        (pl.col("a_sol_buy") / (pl.col("a_sol_buy") + pl.col("a_sol_sell") + 1e-9)).alias("a_sol_buy_share"),
        (pl.col("a_sol_buy") - pl.col("a_sol_sell")).alias("a_net_sol"),
        (pl.col("a_p_last") / (pl.col("a_p_max") + 1e-12)).alias("a_dd"),
        (pl.col("a_depth_last") / (pl.col("a_depth_first") + 1e-9)).alias("a_depth_ret"),
        (pl.col("a_p_last") / (pl.col("a_p_first") + 1e-12)).alias("a_ret"),
    ).drop(["a_p_max", "a_p_first"])
    return g
```

And in `build_day(...)`, ensure `"direction"` and `"base_token"` are loaded from the parquet files:
```python
def _read_parquet_cols(path: Path, wanted: list[str]) -> pl.DataFrame:
    schema_cols = set(pl.read_parquet_schema(path).keys())
    return pl.read_parquet(path, columns=[c for c in wanted if c in schema_cols])

def build_day(mint_mt: pl.DataFrame, curve_path: Path, swap_path: Path, creation_csv: Path) -> pl.DataFrame:
    pf = _read_parquet_cols(curve_path, [
        "mint", "ts_rel", "ts", "direction", "sol", "failed", "wallet", "new_price"
    ])
    ps = _read_parquet_cols(swap_path, [
        "mint", "ts_rel", "direction", "base_token", "sol", "signing_wallet", "new_price",
        "pool_quote_token_reserves_after", "pool_quote_token_reserves_before", "user_quote_token_reserves"
    ])
    ...
```

### Step 2: Fix `tools/eval/experiments/exp004_rep.py`

In `tools/eval/experiments/exp004_rep.py`:
1. In `build_roster(days)`:
   - Read `"direction"` and `"base_token"` from `day_{d}_pumpswap_all_swaps.parquet`, compute `is_buy` with WSOL inversion, and filter `.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60) & pl.col("is_buy"))`.
   - Read `"direction"` and `"failed"` from `day_{d}_pumpfun_all_swaps.parquet`, and filter `.filter((pl.col("ts_rel") < 0) & (pl.col("failed") == 0) & pl.col("direction").cast(pl.String).str.to_lowercase().str.starts_with("b"))`.
2. In `reputation_for_day(roster, labels, d)` (`F-25` fix):
   - Normalize `share` strictly over non-creator buyers so the creator row's `w = 1e9` sentinel weight does not collapse `rep_wshare_rate5` to zero:
   ```python
   buyer_w = pl.when(pl.col("role") != "creator").then(pl.col("w")).otherwise(0.0)
   (buyer_w / (buyer_w.sum().over("mint") + 1e-9)).alias("share")
   ```
3. In `build_base(days)`, fix the `is_test` flag so test rows get `is_test = 1`:
   ```python
   tr = labels.filter(pl.col("day") == d).select(["mint", "mt", "max_x", "final_x"])
   te = test.filter(pl.col("day") == d).select(["mint", "mt"])
   mt_rows = pl.concat([
       tr.select(["mint", "mt"]).with_columns(pl.lit(0).alias("is_test")),
       te.select(["mint", "mt"]).with_columns(pl.lit(1).alias("is_test")),
   ])
   ```
4. Add `"_curve_last_ts"` to `NON_FEATURES` as an extra safeguard.

---

## 3. Verification & Acceptance Criteria

Run the following verification commands (using `uv run python` or `PYTHONPATH=src python3`):

```bash
uv run python -c "
import polars as pl
from qaggle.features import curve_feats, amm_feats, WSOL

# 1. Test curve direction & failed-swap separation
df_c = pl.DataFrame({
    'mint': ['m1', 'm1', 'm1'],
    'ts_rel': [-20, -10, -5],
    'direction': ['buy', 'sell', 'buy'],
    'sol': [1.5, 0.8, 99.0],
    'new_price': [1.0, 1.2, 5.0],
    'wallet': ['w1', 'w2', 'w3'],
    'failed': [0, 0, 1],
    'ts': [100, 105, 110],
})
res_c = curve_feats(df_c)
assert '_curve_last_ts' not in res_c.columns, 'Leaked _curve_last_ts must be dropped!'
assert res_c['c_n'][0] == 2, 'Failed swap must not be counted in c_n'
assert res_c['c_n_buy'][0] == 1 and res_c['c_n_sell'][0] == 1
assert abs(res_c['c_buy_share'][0] - 0.5) < 1e-6

# 2. Test AMM WSOL direction inversion
df_a = pl.DataFrame({
    'mint': ['m1', 'm1'],
    'ts_rel': [5, 15],
    'direction': ['B', 'B'],
    'base_token': ['m1', WSOL],  # Second row has WSOL as base_token -> 'B' is actually a SELL!
    'sol': [2.0, 1.0],
    'signing_wallet': ['w1', 'w2'],
    'new_price': [1.1, 1.0],
})
res_a = amm_feats(df_a)
assert res_a['a_n_buy'][0] == 1 and res_a['a_n_sell'][0] == 1, 'WSOL inversion failed!'
assert abs(res_a['a_net_sol'][0] - 1.0) < 1e-6
print('Task 01 unit tests PASSED!')
"
```

```bash
uv run pytest
uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
```
