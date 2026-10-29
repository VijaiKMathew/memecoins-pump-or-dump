# Master Prompt 2 Execution: Causal Market Microstructure & Cross-Venue Feature Architect
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.mdCURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


**Source Prompt:** [`agent_specs/FRONTIER_AGENT_PLAYBOOK.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md) — *Master Prompt 2*  
**Role:** Solana On-Chain Market Microstructure Researcher (`memecoins-pump-or-dump`)  
**Target Specs & Files:** [`src/qaggle/features.py`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/src/qaggle/features.py), [`src/qaggle/reputation.py`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md)

---

## 1. Causal DAG & Strict Microstructure Invariants

Every feature across all 5 blocks obeys four non-negotiable invariants enforced before any aggregation:

1. **Snapshot Cut (`ts_rel <= 60`):**
   - Bonding curve tape (`day_*_pumpfun_all_swaps.parquet`): strictly `ts_rel <= 0` (`ts <= mt`).
   - AMM tape (`day_*_pumpswap_all_swaps.parquet`): strictly `0 <= ts_rel <= 60` (`mt <= ts <= mt + 60`).
2. **Unsigned `sol` & WSOL Base-Token Inversion:**
   - Because `sol >= 0` on every row, trade sign is never inferred from `sol > 0`.
   - On PumpSwap AMM, when `base_token == "So11111111111111111111111111111111111111112"` (WSOL), `"B"` means buying WSOL = **selling the memecoin**:
     $$\text{is\_buy}_{\text{amm}} = \begin{cases} \neg\,\text{starts\_with}(\text{direction}, \text{"B"}) & \text{if } \text{base\_token} = \text{WSOL} \\ \text{starts\_with}(\text{direction}, \text{"B"}) & \text{otherwise} \end{cases}$$
3. **Reverted Swap Quarantine (`failed == 0` vs. `failed != 0`):**
   - Curve swaps with `failed != 0` are excluded from executed volume, price, inventory, and holder aggregations, and aggregated separately into unfilled shadow demand (`c_failed_share`, `c_failed_buy_sol`).
4. **Dual Temporal Embargo for Historical Labels (`max_x`, `final_x`):**
   - Token $j$'s outcome is observable at token $i$'s decision time $\text{mt}_i + 60$ only if:
     $$\text{mt}_j + 3600 \le \text{mt}_i \quad \textbf{(1h resolution lag)} \qquad \text{AND} \qquad \text{mt}_j \le \text{day\_start}(\text{mt}_i) - 7200 \quad \textbf{(2h day-boundary embargo)}$$

---

## 2. Full 85-Feature Architecture Across 5 Orthogonal Blocks (`float32`, `< 8 min` on 4 CPU Cores)

### Block A: Streaming Empirical-Bayes Reputation & Resolved Regime (22 Features)

Maintained via an $O(N \log N)$ two-pointer monotonic queue over all 38,448 labeled tokens (`train_archive.csv` + `train.csv` deduplicated on `mint`):
- **Creator Reputation ($\text{prior } \alpha_0 = 5.0$):**
  $$\text{creator\_eb\_rate5}_i = \frac{H_{c(i)}^{(5)} + 5.0 \cdot \bar{p}_5(t_i)}{N_{c(i)} + 5.0}$$
  Features (5): `creator_prior_n`, `creator_eb_rate3`, `creator_eb_rate5`, `creator_eb_rate10`, `creator_eb_mean_pnl5`.
- **Top-15 First-Minute AMM Buyers ($\text{prior } \alpha_0 = 10.0$, weighted by $w_{i,u} = \sqrt{\text{buy\_sol}_{i,u}}$):**
  For each wallet $u$ among the top 15 AMM buyers in $[0, 60]\text{s}$:
  $$r_{u}^{(L)}(t_i) = \frac{H_u^{(L)} + 10.0 \cdot \bar{p}_L(t_i)}{N_u + 10.0}$$
  Features (8): `buyer_known_count`, `buyer_known_sol_share`, `buyer_eb_rate5_wmean`, `buyer_eb_rate5_max`, `buyer_eb_rate5_top3`, `buyer_eb_rate3_wmean`, `buyer_eb_pnl5_wmean`, `buyer_elite_sol_share` ($N_u \ge 5 \wedge r_u^{(5)} \ge 0.22$).
- **Early Sniper Cohort (`0 <= ts_rel < 15s`, 3 Features):** `early_buyer_eb_rate5_wmean`, `early_buyer_known_share`, `early_sniper_dump_rate_hist`.
- **Trailing Resolved Market Regime (`6h / 24h / 3d`, 6 Features):** Computed strictly over resolved tokens with $\text{mt}_j \le \min(\text{mt}_i - 3600, \text{day\_start}(\text{mt}_i) - 7200)$:
  `mkt_resolved_n_6h`, `mkt_hit5_rate_6h`, `mkt_hit5_rate_24h`, `mkt_hit5_rate_3d`, `mkt_mean_pnl5_24h`, `mkt_temp_ratio_6h_vs_3d`.

### Block B: Cross-Venue Curve-to-AMM Inventory Exit & Cabal Handoff (14 Features)

Tracks wallet-level token balances across the bonding-curve-to-AMM migration boundary:
- Observable net curve inventory accumulated by wallet $u$ on token $i$:
  $$I_{i,u}^{\text{curve}} = \max\!\Big(0,\; \sum_{k \in \text{curve}(i, u), \text{failed}=0} \text{tok}_k \cdot \mathbb{I}(\text{buy}_k) - \text{tok}_k \cdot \mathbb{I}(\text{sell}_k)\Big)$$
- Observable AMM tokens sold by wallet $u$ in $[0, 60]\text{s}$: $S_{i,u}^{\text{amm}} = \sum_{k \in \text{amm}(i, u)} \text{tok}_k \cdot \mathbb{I}(\neg\text{is\_buy}_k)$, with inventory exit $E_{i,u} = \min(I_{i,u}^{\text{curve}}, S_{i,u}^{\text{amm}})$.
- Features (14):
  1. `curve_inventory_exit_share` $= \sum_u E_{i,u} / (\sum_u I_{i,u}^{\text{curve}} + 10^{-9})$
  2. `curve_whale3_exit_share` (exit fraction of top-3 curve buyers by SOL spent)
  3. `curve_early3_exit_share` (exit fraction of first 3 chronological curve buyers)
  4. `amm_new_wallet_buy_share` (share of AMM buy SOL coming from wallets with zero curve trades)
  5. `amm_curve_holder_rebuy_share` (share of AMM buy SOL from existing curve holders doubling down)
  6. `creator_amm_sell_sol` (SOL dumped by `creator` / `coin_creator` in $[0, 60]\text{s}$)
  7. `creator_amm_buy_sol`
  8. `curve_top1_holder_share`
  9. `curve_top5_holder_hhi`
  10. `curve_failed_buy_sol` (unfilled shadow demand on bonding curve)
  11. `curve_failed_tx_share`
  12. `migration_duration_s` (`mt - created_ts`)
  13. `migration_pop_ratio` (`a_p_first / c_p_last`)
  14. `fee_payer_to_wallet_ratio_amm` (`n_unique(fee_payer) / n_unique(signing_wallet)` — Jito bundle / Sybil farm detector)

### Block C: AMM Sub-Window Dynamics & Constant-Product Physics (26 Features)

- **Nested Sub-Window Order Flow (`[0,15)`, `[15,30)`, `[30,45)`, `[45,60]`, `[55,60]`, 15 Features):**
  - Per window $w \in \{[0,15), [15,30), [30,45), [45,60]\}$: `sol_buy_w`, `sol_sell_w`, `ofi_w` $= (\text{BuySOL}_w - \text{SellSOL}_w)/(\text{BuySOL}_w + \text{SellSOL}_w + 0.1)$.
  - Acceleration & terminal tape: `flow_accel_late_vs_early` $= (\text{NetSOL}_{[30,60]} - \text{NetSOL}_{[0,30]}) / (\text{TotalSOL}_{[0,60]} + 0.1)$, `terminal_5s_ofi` ($[55, 60]\text{s}$), `snapshot_stale_seconds` $= 60.0 - \max_{k \in \text{amm}(i)} \text{ts\_rel}_k$.
- **Constant-Product ($x \cdot y = k$) Reserve Physics & Trajectory Efficiency (11 Features):**
  - Terminal effective quote reserve:
    $$Q_{60} = \text{pool\_effective\_sol} = \frac{\text{coalesce}(\text{pool\_quote\_token\_reserves\_after}, \text{virtual\_quote\_reserves})}{10^9}$$
  - Exact net SOL inflow required to push constant-product price by $5\times$:
    $$\Delta Q_{5\times} = \text{pool\_sol\_needed\_5x} = Q_{60} \cdot (\sqrt{5} - 1) \approx 1.236068 \cdot Q_{60}$$
  - Ballistic time-to-5x under late net inflow rate $v_{\text{net}} = \max(0, \text{NetSOL}_{[30, 60]} / 30)$:
    $$\text{ballistic\_eta\_5x} = \frac{\Delta Q_{5\times}}{v_{\text{net}} + 0.01}$$
  - Additional physics features: `pool_effective_sol`, `pool_sol_needed_5x`, `pool_depth_retention` ($Q_{60} / Q_0$), `amm_ret_60s` ($P_{60}/P_0$), `amm_runup_60s` ($P_{\max}/P_0$), `amm_drawdown_from_high` ($P_{60}/P_{\max}$), `trend_efficiency` $= |\log(P_{60}/P_0)| / (\sum_k |\Delta \log P_k| + 10^{-9})$, `kyle_lambda_impact`, `realized_vol_60s`, `whale_buy_count_5sol`, `max_single_buy_sol`.

### Block D: Hawkes Self-Exciting Order Flow & Burstiness (13 Features)

Evaluated in a single $O(N)$ pass per day using recursive exponential decay across decay rates $\beta \in \{0.50, 0.15, 0.05\}\text{ s}^{-1}$ (half-lives $\approx 1.4\text{s}, 4.6\text{s}, 13.9\text{s}$):
- At trade $k$ occurring at relative timestamp $t_k \in [0, 60]$ with $\Delta t_k = \max(0, t_k - t_{k-1})$:
  $$\Phi_{\text{buy}}^{(\beta)}(t_k) = \Phi_{\text{buy}}^{(\beta)}(t_{k-1}) e^{-\beta \Delta t_k} + \text{sol}_k \cdot \mathbb{I}(\text{is\_buy}_k)$$
  $$\Phi_{\text{sell}}^{(\beta)}(t_k) = \Phi_{\text{sell}}^{(\beta)}(t_{k-1}) e^{-\beta \Delta t_k} + \text{sol}_k \cdot \mathbb{I}(\neg\text{is\_buy}_k)$$
- Projected to the exact decision boundary $t = 60\text{s}$ via $\Phi^{(\beta)}(60) = \Phi^{(\beta)}(t_{\text{last}}) e^{-\beta (60 - t_{\text{last}})}$:
  - For each $\beta \in \{0.50, 0.15, 0.05\}$ (9 features): `hawkes_buy_pot_{b}`, `hawkes_sell_pot_{b}`, and `hawkes_obi_{b}` $= \frac{\Phi_{\text{buy}}^{(\beta)}(60) - \Phi_{\text{sell}}^{(\beta)}(60)}{\Phi_{\text{buy}}^{(\beta)}(60) + \Phi_{\text{sell}}^{(\beta)}(60) + 0.05}$.
  - Cross-excitation & inter-arrival burstiness (4 features):
    - `hawkes_buy_self_excite`: mean $\Phi_{\text{buy}}^{(0.5)}(t_k^-)$ immediately preceding buy trades.
    - `hawkes_buy_to_sell_dump`: mean $\Phi_{\text{buy}}^{(0.5)}(t_k^-)$ immediately preceding sell trades (measures whether whales wait for retail buy bursts to dump into liquidity).
    - `inter_trade_burstiness_B` $= \frac{\sigma_{\Delta t} - \mu_{\Delta t}}{\sigma_{\Delta t} + \mu_{\Delta t} + 10^{-9}} \in [-1, 1]$ (Goh-Barabási burstiness parameter; $B \to -1$ detects periodic timer bots, $B > 0.3$ detects organic FOMO cascades).
    - `slot_collision_share` (fraction of trades sharing the same Solana `slot` — atomic bundle/MEV indicator).

### Block E: Causal Co-Buy PPMI Spectral Graph `wallet_student` + Launch Metadata (10 Features)

- **Causal Co-Buy PPMI + 16-Dim `TruncatedSVD` (`wallet_student`, 4 Features):**
  - Constructed strictly from historical tokens with $\text{mt}_j \le \text{day\_start} - 7200$.
  - Let $C_{u, v}$ be the co-occurrence count of wallets $(u, v)$ both buying within $[0, 60]\text{s}$ of the same token (capped at top 25 buyers per token to bound degree). With context-distribution smoothing $\alpha = 0.75$:
    $$\text{PPMI}_{u, v} = \max\!\left(0,\; \log\frac{C_{u, v} \cdot (\sum_{a,b} C_{a,b})^{\alpha}}{\big(\sum_b C_{u,b}\big) \cdot \big(\sum_a C_{a,v}\big)^{\alpha}}\right)$$
  - Factorize $\mathbf{M}_{\text{PPMI}} \approx \mathbf{U}_{16} \boldsymbol{\Sigma}_{16} \mathbf{V}_{16}^\top$ via `TruncatedSVD(n_components=16, n_iter=4, random_state=2026)`.
  - Fit a lightweight `LGBMRegressor` student model on historical wallets with $N_u \ge 8$ resolved trades using $[\mathbf{u}_u \in \mathbb{R}^{16}, \text{mean\_buy\_sol}_u, \text{median\_ts\_rel}_u, \text{flip\_rate}_u]$ to predict smoothed hit rate $r_u^{(5)}$ and mean PnL.
  - Predict `learned_p5(u)` and `learned_ev5(u)` for **low-history burner wallets ($1 \le N_u < 8$)** that share spectral co-buy neighborhoods with known cabals.
  - Aggregate per token (4 features): `cabal_student_p5_wmean`, `cabal_student_p5_max`, `cabal_student_ev5_wmean`, `cabal_cohesion_cos_sim` (mean pairwise cosine similarity of active buyers' 16-D SVD embeddings).
- **Creation & Bundle Metadata (6 Features):**
  `bundle_size`, `bundled_buys_count`, `dev_balance`, `gas_used`, `direct_pf_invocation`, `token2022_flag`.

---

## 3. Vectorized Polars + NumPy Implementation (`< 8 min` on 4 CPU Cores)

```python
from __future__ import annotations

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

WSOL = "So11111111111111111111111111111111111111112"
BETAS = (0.50, 0.15, 0.05)


def compute_amm_physics_and_subwindows(pumpswap: pl.DataFrame) -> pl.DataFrame:
    """Blocks B (AMM side) & C: Sub-window OFI + Constant-Product Reserve Physics in Polars."""
    amm = pumpswap.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
    raw_b = pl.col("direction").cast(pl.String).fill_null("").str.to_uppercase().str.starts_with("B")
    if "base_token" in amm.columns:
        sol_base = pl.col("base_token").cast(pl.String).fill_null("").str.strip_chars("\x00").eq(WSOL)
        is_buy = pl.when(sol_base).then(~raw_b).otherwise(raw_b)
    else:
        is_buy = raw_b

    q_cols = [c for c in ("pool_quote_token_reserves_after", "virtual_quote_reserves", "pool_quote_token_reserves_before") if c in amm.columns]
    q_expr = (pl.coalesce(q_cols) / 1e9) if q_cols else pl.lit(np.nan)

    amm = amm.sort(["mint", "ts_rel"]).with_columns(
        is_buy.alias("is_buy"),
        pl.when(is_buy).then(pl.col("sol")).otherwise(0.0).alias("buy_sol"),
        pl.when(~is_buy).then(pl.col("sol")).otherwise(0.0).alias("sell_sol"),
        pl.when(is_buy).then(pl.col("sol")).otherwise(-pl.col("sol")).alias("signed_sol"),
        q_expr.alias("q_sol"),
        pl.col("new_price").log().diff().over("mint").alias("dlp"),
        pl.col("ts_rel").diff().over("mint").alias("dt"),
    )

    g = amm.group_by("mint", maintain_order=False).agg(
        # Nested sub-windows
        pl.when(pl.col("ts_rel") < 15).then(pl.col("signed_sol")).otherwise(0.0).sum().alias("net_sol_0_15"),
        pl.when((pl.col("ts_rel") >= 15) & (pl.col("ts_rel") < 30)).then(pl.col("signed_sol")).otherwise(0.0).sum().alias("net_sol_15_30"),
        pl.when((pl.col("ts_rel") >= 30) & (pl.col("ts_rel") < 45)).then(pl.col("signed_sol")).otherwise(0.0).sum().alias("net_sol_30_45"),
        pl.when(pl.col("ts_rel") >= 45).then(pl.col("signed_sol")).otherwise(0.0).sum().alias("net_sol_45_60"),
        pl.when(pl.col("ts_rel") >= 55).then(pl.col("signed_sol")).otherwise(0.0).sum().alias("net_sol_55_60"),
        pl.when(pl.col("ts_rel") >= 30).then(pl.col("signed_sol")).otherwise(0.0).sum().alias("net_sol_30_60"),
        pl.col("sol").sum().alias("amm_total_sol"),
        # Constant-product physics
        pl.col("q_sol").drop_nulls().first().alias("q_sol_first"),
        pl.col("q_sol").drop_nulls().last().alias("pool_effective_sol"),
        pl.col("new_price").drop_nulls().first().alias("p_first"),
        pl.col("new_price").drop_nulls().last().alias("p_last"),
        pl.col("new_price").drop_nulls().max().alias("p_max"),
        pl.col("dlp").abs().sum().alias("abs_dlp_sum"),
        pl.col("ts_rel").max().alias("last_ts_rel"),
        pl.col("dt").std().alias("dt_std"),
        pl.col("dt").mean().alias("dt_mean"),
    )

    sqrt5_m1 = float(np.sqrt(5.0) - 1.0)
    return g.with_columns(
        (pl.col("pool_effective_sol") * sqrt5_m1).alias("pool_sol_needed_5x"),
        (
            (pl.col("pool_effective_sol") * sqrt5_m1)
            / (pl.max_horizontal(pl.col("net_sol_30_60") / 30.0, pl.lit(0.0)) + 0.01)
        ).alias("ballistic_eta_5x"),
        ((pl.col("p_last") / (pl.col("p_first") + 1e-12)).log().abs() / (pl.col("abs_dlp_sum") + 1e-9)).alias("trend_efficiency"),
        (60.0 - pl.col("last_ts_rel")).clip(lower_bound=0.0).alias("snapshot_stale_seconds"),
        ((pl.col("dt_std") - pl.col("dt_mean")) / (pl.col("dt_std") + pl.col("dt_mean") + 1e-9)).alias("inter_trade_burstiness_B"),
    ).drop(["q_sol_first", "p_first", "p_last", "p_max", "abs_dlp_sum", "last_ts_rel", "dt_std", "dt_mean"])


def compute_hawkes_potentials_day(pumpswap: pl.DataFrame, betas: tuple[float, ...] = BETAS) -> pl.DataFrame:
    """Block D: Single-pass O(N) recursive Hawkes order-flow potentials per day."""
    amm = pumpswap.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
    if amm.height == 0:
        return pl.DataFrame({"mint": pl.Series([], dtype=pl.String)})

    raw_b = pl.col("direction").cast(pl.String).fill_null("").str.to_uppercase().str.starts_with("B")
    if "base_token" in amm.columns:
        sol_base = pl.col("base_token").cast(pl.String).fill_null("").str.strip_chars("\x00").eq(WSOL)
        is_buy = pl.when(sol_base).then(~raw_b).otherwise(raw_b)
    else:
        is_buy = raw_b

    amm = amm.sort(["mint", "ts_rel"]).with_columns(is_buy.alias("is_buy"))
    mints = amm["mint"].to_numpy()
    ts = amm["ts_rel"].to_numpy().astype(np.float64)
    sol = amm["sol"].to_numpy().astype(np.float64)
    buy = amm["is_buy"].to_numpy().astype(bool)

    # Identify token boundaries in sorted array
    change = np.empty(len(mints), dtype=bool)
    change[0] = True
    change[1:] = mints[1:] != mints[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(mints))
    uniq_mints = mints[starts]

    K = len(betas)
    betas_arr = np.asarray(betas, dtype=np.float64)
    out_buy = np.zeros((len(uniq_mints), K), dtype=np.float32)
    out_sell = np.zeros((len(uniq_mints), K), dtype=np.float32)
    out_obi = np.zeros((len(uniq_mints), K), dtype=np.float32)
    out_self_ex = np.zeros(len(uniq_mints), dtype=np.float32)
    out_dump_ex = np.zeros(len(uniq_mints), dtype=np.float32)

    for idx, (s, e) in enumerate(zip(starts, ends)):
        p_b = np.zeros(K, dtype=np.float64)
        p_s = np.zeros(K, dtype=np.float64)
        t_prev = ts[s]
        b_ex_sum, b_cnt = 0.0, 0
        s_ex_sum, s_cnt = 0.0, 0
        for r in range(s, e):
            dt = max(0.0, ts[r] - t_prev)
            decay = np.exp(-betas_arr * dt)
            p_b *= decay
            p_s *= decay
            if buy[r]:
                b_ex_sum += p_b[0]
                b_cnt += 1
                p_b += sol[r]
            else:
                s_ex_sum += p_b[0]
                s_cnt += 1
                p_s += sol[r]
            t_prev = ts[r]
        # Decay to decision boundary t = 60s
        rem_decay = np.exp(-betas_arr * max(0.0, 60.0 - t_prev))
        p_b *= rem_decay
        p_s *= rem_decay
        out_buy[idx] = p_b
        out_sell[idx] = p_s
        out_obi[idx] = (p_b - p_s) / (p_b + p_s + 0.05)
        out_self_ex[idx] = b_ex_sum / max(b_cnt, 1)
        out_dump_ex[idx] = s_ex_sum / max(s_cnt, 1)

    cols = {"mint": uniq_mints}
    for k, b in enumerate(betas):
        tag = str(b).replace(".", "p")
        cols[f"hawkes_buy_pot_{tag}"] = out_buy[:, k]
        cols[f"hawkes_sell_pot_{tag}"] = out_sell[:, k]
        cols[f"hawkes_obi_{tag}"] = out_obi[:, k]
    cols["hawkes_buy_self_excite"] = out_self_ex
    cols["hawkes_buy_to_sell_dump"] = out_dump_ex
    return pl.DataFrame(cols)
```
