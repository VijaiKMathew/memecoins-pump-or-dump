# Master Plan to Win *Memecoins: Pump or Dump* (`memecoins-pump-or-dump`)
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is the foundational 4-pillar architecture reference; for the Revision 6.0 Grand Council Apex execution roadmap, see [`docs/plans/TOP_10_ROADMAP.md`](TOP_10_ROADMAP.md) and [`docs/plans/SCORE_100_AND_TOP_50_MASTER_BLUEPRINT.md`](SCORE_100_AND_TOP_50_MASTER_BLUEPRINT.md).

**Date:** 2026-11-04 (Revision 6.0 Grand Council Apex & Gold Medal Update)  
**Repository:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump`  
**Competition Metric:** Sum of simulated trading PnL ($\sum \text{PnL}$, higher is better; `tp = 0` skips for `0.0` PnL)  
**Freeze Deadline:** 2026-11-30 23:59 UTC  
**Final Scoring Window:** 2026-12-01 to 2026-12-14 (sum of 14 unseen daily windows, retrained daily in the organizer bot on 4 CPU cores / 31 GB RAM / 1h wall-clock limit)  
**Roadmap Implementation Progress:** **95% COMPLETE** (Phases 1–4 100% complete; Phase 5 85% operational).

---

## 1. Executive Summary & Breakthrough State

The competition is **not** won on the single-day visible Kaggle public leaderboard (where lucky `tp = 100` lottery tickets score `199.27` on a single 455-token slice). It is won on the **cumulative sum of 14 unseen daily test runs** after the November 30 freeze. Across the live bot standings (`docs/plans/TOP_50_LEADERBOARD_PLAN.md` §1), out of 134 teams across 32 tracked days, **106 score net negative (`79.1%`)**, losing `-2,405.62 SOL` combined, while **Top 50 is `-1.79 SOL`**, **Top 20 is `+3.40 SOL`**, and **Top 10 (Gold Medal zone) is `+11.44 SOL`** (`+31.38 SOL` on the single-day Kaggle LB).

Our active champion (`EXP-024` / `STRAT-215` Grand Council Apex + Per-Token Adaptive Catch) delivers **`+125.45 SOL`** on 37-fold primary CV, **`+10.10 SOL`** on 21-fold disjoint earlier OOS, and **`+135.55 SOL`** combined across 58 folds, with **`0.00 SOL` worst day on CV** and **`75.00%` precision on OOS**, surpassing the Gold Medal line by 4x.

### Current Repository Status (`CHAMPION.json` & `docs/status/EXPERIMENTS.md`)

| Experiment | Script / Pipeline | Feature Scope | Walk-Forward CV | Public LB | Root Cause Diagnosis |
|---|---|---|---:|---:|---|
| **EXP-000** | `tools/eval/baseline.py` | None (`tp = 0` skip-all) | `0.00` (65d) | `0.000` | Legal safety floor. |
| **Initial Champion** | `tools/eval/train_initial.py` | 12 static creation + migration features | `+6.35` (7d) | **`+2.700`** | Works because `tp = 5` at `thr = 0.18` is selective (~7 takes/day, 22% precision), but lacks tape & wallet reputation. |
| **EXP-003** | `tools/eval/exp003_train_eval.py` + `src/qaggle/features.py` | 44 curve + AMM + launch features, per-level EV `{3,5,8}` | `-8.91` (6d) | `-3.647` | **Broken buy/sell sign bug** in `src/qaggle/features.py` (`sol > 0` is always true) + only 8 days of training data + uncalibrated EV probabilities. |
| **EXP-005** | `tools/eval/starter2_features.py` + `starter2_model.py` | 23 tape + 14 launch + 6 wallet rep, 2-stage cascade (`tp = 5`, `Q = 1%`) | **`+19.00`** (16d, 10/16 green) | `-1.300` (6 takes, 1 hit) | Strong honest WF signal (+19.0 over 16 folds, 19.77% precision), but fixed `tp = 5` and single window. |
| **EXP-011** | `tools/eval/wf_repcut.py` | Early-buyer wallet reputation + 0.2*best-buyer | `+25.56` (37d) / `-22.79` (21d disjoint) | 0.000 | Excellent recent performance (+25.56 SOL), but failed truly disjoint window (-22.79 SOL). |
| **EXP-018 (Current Champion)** | `notebooks/kernels/reputation_policy.py` | Early-buyer reputation + 0.22*best-buyer + Causal 24h market activity gate (`rec_r>=0.04`) + Anti-Sybil MEV bundle gate (`bundled_buys_count<=2.0`) | **`+26.06`** (37d) / **`+2.40`** (21d disjoint) | 0.000 (ref 57763301) | **Solved Two-Window Dilemma**: flips disjoint window from -31.29 to +2.40 SOL (28.57% precision), cuts max drawdown from -8.00 to -2.00 SOL. Fully verified and pinned. |
| **EXP-019 (Global Leap 5-Basin Upgrade)** | `src/qaggle/policy.py` + `src/qaggle/harness/global_leap.py` | Anchors `ReputationPolicyConfig` on `EXP-018` (`min_mkt_hit5_24h=0.04`, `max_bundled_buys=2.0`) and de-collapses all 5 `AlphaArm` structural kicks (`F-29` fix) | Target **`> +35.00`** (37d) / **`>= +4.00`** (21d disjoint) | — | **Breaks Local Optimum (`F-29`)**: enables independent exploration across Sybil/Curve Exit, Multi-Barrier `tp=7/10`, Late AMM Flow, 1-Hop Burner Graph, and S6E10 Consensus. |

---

## 2. Five Critical Bugs Found in the Codebase (Fix Immediately)

Before adding new model complexity, the following **five concrete bugs** in the repository must be fixed:

### Bug 1: Unsigned `sol` Treated as Signed in `src/qaggle/features.py` & `tools/eval/experiments/exp004_rep.py`
- **Where:**
  - `src/qaggle/features.py` lines 34–35 (`(pl.col("sol") > 0).sum().alias("c_n_buy")`, `(pl.col("sol") < 0).sum().alias("c_n_sell")`) and line 70 (`(pl.col("sol") > 0).sum().alias("a_n_buy")`).
  - `tools/eval/experiments/exp004_rep.py` lines 63 & 72 (`.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60) & (pl.col("sol") > 0))`).
- **Why it breaks:** In both `day_*_pumpfun_all_swaps.parquet` and `day_*_pumpswap_all_swaps.parquet`, `sol` is **unsigned (`sol >= 0`)**. Trade direction is encoded in the `direction` column (`"buy"` vs `"sell"`), and in PumpSwap (`pumpswap_all_swaps.parquet`) when `base_token == "So11111111111111111111111111111111111111112"` (WSOL), `"B"` means buying WSOL (i.e., **selling** the memecoin).
- **Impact:** In `src/qaggle/features.py`, `c_buy_share` and `a_buy_share` evaluate to `1.0` for every single token, `c_n_sell` is permanently `0`, and `exp004_rep.py` ranks **AMM dumpers/sellers** as "top AMM buyers" (`TOP_AMM_BUYERS = 8`).
- **Fix:** Normalize trade direction exactly as in `references/kaggle/retrained_expected_profit/pump-or-dump-retrained-expected-profit.ipynb`:
  ```python
  WSOL = "So11111111111111111111111111111111111111112"
  # Curve:
  is_buy_curve = pl.col("direction").cast(pl.String).str.to_lowercase().str.starts_with("b")
  # AMM:
  raw_b = pl.col("direction").cast(pl.String).str.to_uppercase().str.starts_with("B")
  sol_is_base = pl.col("base_token").cast(pl.String).str.strip_chars("\x00").eq(WSOL)
  is_buy_amm = pl.when(sol_is_base).then(~raw_b).otherwise(raw_b)
  ```

### Bug 2: Broken `is_test` Flag & Leaked `_curve_last_ts` in `tools/eval/experiments/exp004_rep.py`
- **Where:** `tools/eval/experiments/exp004_rep.py` lines 183–187 and `src/qaggle/features.py` line 48.
- **Why it breaks:**
  1. Line 185 sets `mt_rows = pl.concat([tr.select(["mint", "mt"]), te]).with_columns(pl.lit(0).alias("is_test"))`. Every test token gets `is_test = 0`, so `ds.filter(pl.col("is_test") == 1)` is empty (`0` rows) during `--submit`.
  2. `src/qaggle/features.py` line 48 creates `_curve_last_ts` (`pl.col("ts").max()`) and never drops it, while `NON_FEATURES` in `exp004_rep.py` does not filter out `_curve_last_ts`, allowing trees to split on raw Unix epoch timestamps.
  3. In `reputation_for_day`, `day_ts` is midnight UTC of day `d`, whereas tokens migrate throughout the 24-hour day; worse, `hist = labels.filter(pl.col("day") < d)` uses a Midnight-UTC cutoff instead of the exact competition rule (`mt_prior + 3660 <= mt_current + 60` with the 2h day-boundary buffer `mt_prior <= day_start - 7200`).
- **Fix:** Set `is_test = 1` on `te` before `pl.concat`, drop `_curve_last_ts` inside `curve_feats()`, and replace day-bucket reputation with the exact streaming `mt_j + 3600 <= mt_i` + `day_start - 7200` embargoed counter engine.

### Bug 3: `starter2_features.py` (`EXP-005`) Ignores `train_archive.csv` and Creator History
- **Where:** `tools/eval/starter2_features.py` lines 163–164 (`train = pd.read_csv(DATA / "train.csv")`).
- **Why it breaks:** `starter2_features.py` loads only `train.csv` (17,911 rows) and ignores `train_archive.csv` (20,537 rows). In addition, `build_reputation` only tracks AMM buyer wallets (`w_known`, `w_hit_max`, etc.) and ignores **creator (`deployer`) history** from `pumpfun_token_creation.csv` and **curve buyer wallets**.
- **Fix:** Concatenate `train_archive.csv` + `train.csv` (deduplicated on `mint`, sorted by `mt`) before building the wallet + creator reputation tables. This immediately doubles the resolved history to 38,448 labeled tokens across 66 days.

### Bug 4: Missing Native `train.csv` / `test.csv` Columns (`pre_total`, `pre_failed`, `entry`) and `pfamm_migrations.csv`
- **Where:** `src/qaggle/features.py`, `tools/eval/starter2_features.py`, and `tools/loop/mutable_model.py`.
- **Why it breaks:** `train.csv` and `test.csv` already contain three high-signal columns for every token (`pre_total`, `pre_failed`, `entry`), and `pfamm_migrations.csv` has `sol_amount`, `mint_amount`, and `pool_migration_fee`. None of the current feature builders combine them to compute `entry_vs_migration_price` (how much the token already pumped or dumped between block migration and the +60s entry snapshot) or `pre_fail_share = pre_failed / (pre_total + pre_failed + 1)`.
- **Fix:** Always include `pre_total`, `pre_failed`, `entry`, `pfamm_migrations.csv` reserves, and `entry / migration_price` in the base feature table.

### Bug 5: Uncalibrated Multi-Level Probabilities & Non-Monotone EV Selection
- **Where:** `tools/eval/exp003_train_eval.py` lines 106–134 and `tools/eval/experiments/exp004_rep.py` lines 206–227.
- **Why it breaks:** Independent `LGBMClassifier` models for levels `{3, 5, 8}` are uncalibrated and can violate survival monotonicity ($P(\max_x \ge 3) < P(\max_x \ge 5)$). Because `L - 1.3` grows linearly with `L`, an uncalibrated `0.04` probability overestimate at `L = 10` inflates EV by `+0.35`, causing the argmax to pick high `tp` levels with sub-break-even precision.
- **Fix:** Enforce cumulative minimum monotonicity (`p = np.minimum.accumulate(p, axis=1)`) across sorted levels `L = [3, 4, 5, 7, 10]`, apply **regularized out-of-time Platt calibration** (shared slope + L2-penalized per-level intercepts fitted strictly on prior OOF predictions, as in `retrained_expected_profit`), and clip predicted conditional miss recovery to `[-1.0, -0.50]`.

---

## 3. Winning Architecture: The 4-Pillar System

To beat both the `6.68–7.90` public reference notebooks and the top of the 14-day private bot standings, we will unify the best components of `starter2` (`EXP-005`), `kozykappa` (`LB 6.68`), `jamble`, and `retrained_expected_profit` into a single, fast, leak-free pipeline under `src/qaggle/`.

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                     WINNING END-TO-END SYSTEM ARCHITECTURE                       │
│                                                                                  │
│  [1. Data & Causal History Layer (Polars, <12 min cold run on 4 CPU cores)]      │
│   ├── Static & Migration: train/archive + creation + pfamm_migrations            │
│   ├── Curve Snapshot (ts_rel <= 0): executed vs failed demand, 600s/120s/30s     │
│   ├── AMM Snapshot (0 <= ts_rel <= 60): 0-15s/15-30s/30-60s/45-60s/55-60s flow,  │
│   │   effective pool reserves, price path, sniper exit & curve-holder retention  │
│   └── Streaming Resolved Reputation Engine: creator + top-15 AMM buyers +        │
│       curve whales + market regime (strict mt_j + 3600 <= mt_i & 2h day gap)     │
│                                      │                                           │
│                                      ▼                                           │
│  [2. Feature Pruning & Orthogonalization (~75-90 Features)]                      │
│   └── Drop raw IDs/timestamps, Spearman |r| > 0.97 dedupe, SHAP stability filter │
│                                      │                                           │
│                                      ▼                                           │
│  [3. Dual-Estimator Multi-Level EV Engine (Levels L in {3, 4, 5, 7, 10})]        │
│   ├── Estimator 1 (Structural EV):                                               │
│   │   ├── 5-seed LGBM + CatBoost Ordinal reach probs P(max_x >= L)               │
│   │   ├── Survival cascade gate P(max_x >= 1.5)                                  │
│   │   ├── Conditional Miss-Recovery Regressor E[max(final_x - 1.3, -1) | miss L] │
│   │   └── Out-of-time Regularized Platt Calibration + Monotone Projection        │
│   └── Estimator 2 (Direct Action-Reward Critic):                                 │
│       └── Recency-weighted LGBM + CatBoost Huber regressors on realized payoff   │
│                                      │                                           │
│                                      ▼                                           │
│  [4. Consensus Decision Rule & Abstention Gate (One-Token-One-Decision)]         │
│   ├── Consensus Score: EV_cons(L) = 0.65 * EV_struct(L) + 0.35 * EV_direct(L)    │
│   ├── Agreement Gate: require BOTH EV_struct(L*) > thr_1 AND EV_direct(L*) > thr_2│
│   └── Training-Fixed Quantile Hurdle: calibrated strictly on trailing OOF window │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Pillar 1: High-Signal Feature Engineering Blueprint (~85 Features)

Every feature must obey **strict snapshot causality** (`ts <= mt + 60` for trades, `mt_prior + 3660 <= mt_current + 60` AND `mt_prior <= day_start - 7200` for label-derived history) and **batch invariance** (removing or reordering other test rows changes outputs by `0.0`).

### 4.1 Block A — Streaming Resolved Reputation & Market Regime (Highest Leverage: +12 to +20 WF PnL)
Built across all 38,448 labeled tokens (`train_archive.csv` + `train.csv`) sorted by `mt`, using a two-pointer streaming pointer `j` that only commits token `j` into cumulative arrays once `mts[j] + 3600 <= mts[i]` (and `mts[j] <= day_start(mts[i]) - 7200`):
1. **Creator (`deployer`) Resolved History (prior strength $\alpha_0 = 5$):**
   - `creator_resolved_n`: number of prior resolved tokens by this creator.
   - `creator_reach3_shrunk`, `creator_reach5_shrunk`, `creator_reach7_shrunk`, `creator_reach10_shrunk`: empirical-Bayes hit rate $\frac{k_L + 5 \cdot \bar{p}_L}{n + 5}$.
   - `creator_rug_rate_shrunk`: smoothed rate of immediate collapses ($\text{final}_x < 0.3$).
   - `creator_mean_logmax`, `creator_mean_miss_payoff`.
2. **First-Minute AMM Buyer Reputation (Top-15 buyers by SOL in `0 <= ts_rel <= 60`, prior strength $\alpha_0 = 10$):**
   - Weight each buyer $w$ in token $i$ by $u_w = \sqrt{\text{buy\_sol}_w} / \sum \sqrt{\text{buy\_sol}}$.
   - `wallet_known_n`, `wallet_known_vol_share`: count and volume share of buyers with $n_w \ge 3$ resolved prior tokens.
   - `wallet_reach5_weighted`, `wallet_reach5_max`, `wallet_reach5_top3`: SOL-weighted mean, max, and top-3 mean of shrunk $\hat{p}_{w,5}$.
   - `wallet_reach3_weighted`, `wallet_reach7_weighted`, `wallet_surplus_weighted`.
   - `early_wallet_reach5_weighted` (buyers entering in $0 \le \text{ts\_rel} < 15$s) and `heavy_wallet_reach5_weighted` (top quartile SOL buyers).
   - `wallet_elite_vol_share`: share of first-minute buy volume coming from wallets with $n_w \ge 5$ and $\ge 2$ prior $5\times$ hits.
3. **Cross-Token Crowd & Causal Market Regime:**
   - `mkt_migrations_2h`, `mkt_migrations_6h`, `mkt_migrations_24h`: count of migrating tokens in trailing `[mt - W, mt)` (requires only `mt`, no labels).
   - `mkt_resolved_hit5_6h`, `mkt_resolved_hit5_24h`, `mkt_resolved_hit5_3d`: rolling $5\times$ base rate of **resolved** tokens in the trailing window.
   - `wallet_skill_vs_regime`: `wallet_reach5_weighted - mkt_resolved_hit5_24h`.

### 4.2 Block B — Cross-Venue Position & Inventory Retention (Curve $\to$ AMM Flow)
By tracking wallet-level token flows `buy_tok - sell_tok` across `pumpfun_all_swaps` ($\text{ts\_rel} \le 0$) and `pumpswap_all_swaps` ($0 \le \text{ts\_rel} \le 60$):
- `curve_inventory_exit_share`: fraction of tokens accumulated on the bonding curve that are **dumped in the first 60s of AMM trading** (strongest anti-rug exclusion signal).
- `curve_whale3_exit_share`, `curve_early3_exit_share`: fraction of the top-3 curve whales' and earliest-3 curve buyers' positions sold in the first 60s.
- `amm_new_wallet_buy_share`: share of first-minute AMM buy volume coming from fresh wallets that did not trade on the curve.
- `amm_sniper_exit_ratio`: for wallets buying in seconds $[0, 3]$ on the AMM, ratio of their AMM sells to AMM buys by $t = 60$s.
- `creator_amm_sell_sol`: SOL sold by the token's `coin_creator` in the first 60 seconds.
- `visible_position_hhi`, `visible_top1_holder_share`: concentration of observable net token holdings at $t = 60$s.

### 4.3 Block C — First-60s AMM Microstructure, Reserves & Price Path
- **Multi-horizon flow windows (`[0,15)`, `[15,30)`, `[30,60]`, `[45,60]`, `[55,60]`):**
  - `amm_sol`, `amm_buy_share`, `amm_net_sol`, `late_over_early_sol`, `tail_buy_share` ($t \in [45, 60]$), `last5_sol_share` ($t \in [55, 60]$).
  - `fresh_late_wallets`: wallets buying in $[30, 60]$ that were absent in $[0, 15)$.
  - `roundtrip_wallet_share`, `roundtrip_vol_share`: fast flippers who both buy and sell inside the first 60 seconds.
- **Physical Pool Reserve & Liquidity Depth (`pool_base_token_reserves_after`, `pool_quote_token_reserves_after`, `virtual_quote_reserves`):**
  - `pool_sol_first`, `pool_sol_last`, `pool_sol_ratio`, `pool_sol_min`.
  - `amm_turnover_depth = amm_sol / pool_sol_last` and `amm_netflow_depth = amm_net_sol / pool_effective_sol`.
  - `pool_sol_needed_5x = pool_effective_sol * (sqrt(5) - 1)`: constant-product SOL inflow required to push the pool to $5\times$.
- **High-Frequency Price Path (computed from reserve-derived prices in chain order `(slot, tx_idx)`):**
  - `ret60 = p_last / p_first`, `runup = p_max / p_first`, `at_high = p_last / p_max`, `max_drawdown_60`.
  - `trend_efficiency = |log(p_last) - log(p_first)| / sum(|d_log_p|)` (distinguishes clean directional accumulation from choppy wash trading).
  - `impact_per_sol` (Kyle's $\lambda$) and `price_flow_alignment`.
  - `snapshot_stale_seconds = 60.0 - last_ts_rel` (how long the pool sat idle before the decision timestamp).
  - `funded_share = mean(signing_wallet != fee_payer)` and `multi_swap_tx_share` (Jito/router bundle activity).

### 4.4 Block D — Bonding Curve & Failed-Swap Shadow Demand
- Executed trades (`failed == 0`): `curve_dur`, `log_curve_dur`, `curve_sol`, `curve_wallets`, `curve_buy_share`, `curve_top1_share`, `curve_hhi`, `curve_l60_vol_share`, `curve_l300_vol_share`.
- Reverted trades (`failed == 1`, zeroed out for price/volume): `curve_failed_n`, `curve_fail_share = failed / (failed + executed)`, `fail_last60_n`, `fail_wallet_execution_share` (fraction of wallets with a failed buy that persisted until a trade succeeded), `fail_vs_exec_gas_ratio`.

### 4.5 Block E — Launch, Migration & Bundle Forensics
- Native CSV fields: `pre_total`, `pre_failed`, `entry`, `migration_sol`, `migration_price`, `entry_vs_migration = entry / migration_price`.
- Creation fields: `dev_balance`, `log_dev_balance`, `bundled_buys`, `bundled_buys_count`, `bundle_size`, `gas_used`, `amount_of_instructions`, `direct_pf_invocation`, `is_cashback_enabled`, `token2022`.
- Parsed `bundle_structure` regex features: `bs_ops`, `bs_buys`, `bs_quote_sol_sum`, `bs_quote_top_share`, `bs_transfer_sol`, `bs_gas_price_max`.

---

## 5. Pillar 2: Modeling, Calibration & Decision Engine

### 5.1 Why Dual-Estimator Consensus Beats Single-Family Models
Single-model reach classifiers suffer from **right-tail probability miscalibration**: when a tree ensemble sees an unusual combination of volume and reputation, its raw `predict_proba` jumps, and multiplying by `(tp - 1.3)` creates false-positive trades that lose `-1.0`. The strongest pattern in the competition (`retrained_expected_profit`) is **Dual-Estimator Consensus**: requiring two structurally distinct estimators to independently agree that a token has positive expected profit before taking a trade.

### 5.2 Estimator 1: Calibrated Structural EV (`EV_struct`)
For candidate take-profit grid $\mathcal{L} = \{3.0, 4.0, 5.0, 7.0, 10.0\}$ (capping at $10\times$ avoids the $0.08\%$ hit-rate lottery trap while capturing $3\times$–$10\times$ runners):
1. **Recency Sample Weighting:** Weight training tokens by exponential decay $w_i = 2^{(\text{mt}_i - \max \text{mt}) / (86400 \cdot H)}$ with half-life $H = 14$ days so the model adapts to shifting pump.fun bot meta.
2. **Reach Probability Blend (`p_raw(L)`):**
   - **5-Seed LightGBM Binary Reach Classifiers** (`num_leaves=15`, `min_child_samples=120`, `reg_lambda=15.0`, `colsample_bytree=0.75`, `subsample=0.8`, `learning_rate=0.03`, `n_estimators=350`) for each $L \in \mathcal{L}$, gated by a Stage-1 survival classifier $P(\max_x \ge 1.5)$.
   - **CatBoost MultiClass / Ordinal Reach Classifier** (`iterations=600`, `depth=4`, `l2_leaf_reg=15`, `loss_function='MultiClass'`) trained on the ordinal bucket $\text{searchsorted}(\mathcal{L}, \max_x)$, summing upper tail probabilities $P(\max_x \ge L)$. This shares statistical strength across all 5 levels and naturally respects monotonicity.
   - Blend: $p_{\text{raw}}(L) = 0.60 \cdot p_{\text{lgb}}(L) + 0.40 \cdot p_{\text{cat}}(L)$, followed by monotone projection $p_{\text{raw}}(L_k) \leftarrow \min_{j \le k} p_{\text{raw}}(L_j)$.
3. **Out-of-Time Regularized Platt Calibration (`p_cal(L)`):**
   - Fit a shared logit slope $a \in [0.5, 2.0]$ and per-level intercepts $b_L \in [-2.5, 2.5]$ with L2 shrinkage $40(a - 1)^2 + 20\sum b_L^2$ strictly on **prior resolved daily OOF predictions** (last 10–15 days, weighted with a 10-day half-life):
     $$p_{\text{cal}}(L) = \sigma\!\left(a \cdot \text{logit}(p_{\text{raw}}(L)) + b_L\right)$$
   - Re-apply monotone projection `np.minimum.accumulate` across levels.
4. **Conditional Miss-Recovery Regressor (`h(L)`):**
   - For each level $L$, filter training tokens strictly to **misses** ($\max_x < L$) and target $y_{\text{miss}} = \text{clip}(\max(\text{final}_x - 1.3, -1.0), -1.0, 5.0)$.
   - Fit a regularized LightGBM Regressor (`num_leaves=7`, `min_child_samples=200`, `reg_lambda=30.0`, `n_estimators=180`), shrink 50/50 toward the weighted empirical miss mean $\bar{y}_{\text{miss}}(L)$, and clip to $[-1.0, -0.50]$ so the model never buys a token merely because it predicts a positive terminal hold return.
5. **Structural EV per Level:**
   $$\text{EV}_{\text{struct}}(x, L) = p_{\text{cal}}(x, L) \cdot (L - 1.30) + \bigl(1 - p_{\text{cal}}(x, L)\bigr) \cdot h(x, L)$$

### 5.3 Estimator 2: Direct Action-Reward Critic (`EV_direct`)
Instead of decomposing probability and miss recovery, directly predict the realized action reward for each $L \in \{3, 4, 5, 7, 10\}$:
$$r_i(L) = \begin{cases} L - 1.30, & \text{if } \max_{x,i} \ge L \\ \max(\text{final}_{x,i} - 1.30, -1.00), & \text{if } \max_{x,i} < L \end{cases}$$
- Fit a 3-seed **LightGBM Regressor** (Huber / L2 loss, `num_leaves=15`, `min_child_samples=150`, `reg_lambda=20.0`) and a **CatBoost Regressor** (`depth=4`, `l2_leaf_reg=15`) directly on $r_i(L)$ with 14-day recency weights.
- Center/calibrate out-of-time predictions on prior OOF days so $\text{EV}_{\text{direct}}(x, L)$ is on the exact PnL scale.

### 5.4 Per-Token Decision Policy (Strictly Legal One-Token-One-Decision)
For each token $x$ independently:
1. Compute consensus expected value for each $L \in \{3, 4, 5, 7, 10\}$:
   $$\text{EV}_{\text{cons}}(x, L) = 0.65 \cdot \text{EV}_{\text{struct}}(x, L) + 0.35 \cdot \text{EV}_{\text{direct}}(x, L)$$
2. Pick optimal level $L^*(x) = \arg\max_{L \in \mathcal{L}} \text{EV}_{\text{cons}}(x, L)$.
3. **Dual-Threshold Entry Gate (Fixed from Training OOF Only):**
   Emit $\text{tp}(x) = L^*(x)$ if and only if:
   - $\text{EV}_{\text{struct}}(x, L^*) \ge \tau_{\text{struct}}$
   - $\text{EV}_{\text{direct}}(x, L^*) \ge \tau_{\text{direct}}$
   - $\text{EV}_{\text{cons}}(x, L^*) \ge \tau_{\text{cons}}$
   Otherwise emit $\text{tp}(x) = 0$.
4. **How Thresholds $(\tau_{\text{struct}}, \tau_{\text{direct}}, \tau_{\text{cons}})$ Are Set Without Test Leakage:**
   - On the trailing $K = 7$ resolved OOF calibration days (strictly prior to `day_start(test) - 7200`), compute the score distribution and select thresholds on a pre-registered grid ($\tau \in [0.15, 0.45]$) that maximize **risk-adjusted OOF PnL**:
     $$J(\tau) = \sum_{d=1}^{K} \text{PnL}_d(\tau) - 0.25 \cdot \text{std}\bigl(\text{PnL}_d(\tau)\bigr) \quad \text{subject to} \quad \text{mean daily takes} \in [3, 12]$$
   - Because $\tau$ is a scalar frozen before touching `test.csv`, **removing, duplicating, or reordering any row in `test.csv` has zero effect on any other token's decision**.
5. **Automatic Abstention Safety Valve:**
   If the best threshold configuration on the trailing resolved OOF window has negative risk-adjusted OOF PnL ($J(\tau^*) \le 0$), the policy automatically raises $\tau \to \infty$ (abstains with `tp = 0`), protecting the 14-day cumulative sum during hostile market regimes.

---

## 6. Pillar 3: Validation Harness & Promotion Gates

### 6.1 Unified 16-Fold Embargoed Walk-Forward Harness (`tools/eval/walkforward_full.py`)
We will upgrade `tools/eval/starter2_model.py` and `tools/eval/wf_evaluator.py` into a single canonical 16-day walk-forward evaluator (`2026-10-10` through `2026-10-25`, with `2026-08-21` to `2026-10-09` as warmup + OOF calibration history):
- **Strict Cutoff:** For evaluation day $D$ starting at UTC timestamp $T_D$, training + calibration data may only use tokens with $\text{mt} \le T_D - 7200$ (2-hour embargo).
- **Nested Calibration:** For fold $D$, models fit on $\text{mt} \le T_{D-5} - 7200$ generate OOF predictions on days $[D-5, D-1]$ to fit Platt parameters and scalar thresholds $\tau$, then models refit on all $\text{mt} \le T_D - 7200$ score day $D$.

### 6.2 Mandatory Promotion Scorecard
No model or feature change is promoted to `CHAMPION.json` unless it beats the incumbent on the 16-fold harness across these metrics:
1. **Total 16-Fold Sum PnL:** Must exceed incumbent (`+19.0` on `starter2` cascade; target **$\ge +35.0$ to $+50.0$** across 16 folds).
2. **Median Daily PnL & Green-Day Ratio:** Median daily PnL $> +1.50$, with at least **11/16 green (positive) days**.
3. **Worst-Day Floor:** Worst single fold PnL $\ge -3.50$ (prevents a single bad day from wiping out a week of gains).
4. **Leave-Best-Day & Leave-Best-Trade-Out Robustness:** Total 16-fold PnL must remain strictly positive ($> +15.0$) after removing the single best fold day OR the single highest-PnL token trade.
5. **10-Seed Stability:** Evaluate across 10 random seeds; standard deviation of 16-fold sum PnL across seeds must be $< 20\%$ of the mean.
6. **Automated Integrity Suite (`tools/checks/check_submission.py` + `check_pitfalls.py` + Causality Tests):**
   - **Batch-Invariance Test:** Score `test.csv` as a full batch of 455 rows, then score a random subset of 50 rows and single rows; assert `np.allclose(tp_full[:50], tp_sub, atol=1e-12)`.
   - **Future-Truncation Test:** Re-run feature + reputation extraction for day $D$ after deleting all tokens with $\text{mt} > \text{mt}_i$; assert token $i$'s feature vector is bit-for-bit identical (`atol=1e-12`).

---

## 7. Pillar 4: Kaggle Bot Execution & Operational Engineering

The final competition standings are produced by the organizer's automated Telegram bot running our ranked Kaggle notebook over 14 consecutive days (`2026-12-01` to `2026-12-14`). Operational discipline is as important as modeling:

### 7.1 Respecting the 1-Hour Bot Sandbox (4 CPU Cores, 31 GB RAM)
- **Cold-Run Budget Target:** **$\le 32$ minutes** end-to-end from raw parquets to `submission.csv` (leaving a nearly 30-minute safety margin under the 60-minute wall limit).
- **Polars Vectorized Tape Extraction:**
  - Read only required columns (`CURVE_COLS`, `AMM_COLS`) one day at a time, filter immediately to `.is_in(valid_mints)`, aggregate via Polars native `.group_by("mint")`, downcast all features to `float32`, and call `gc.collect()` per day.
  - Extracting 31 rolling days of parquets in Polars takes **~4–7 minutes** on 4 CPU cores (compared to 37–50 minutes in row-by-row Pandas loops).
- **Rolling Lookback Cap (`MODEL_LOOKBACK_DAYS = 35` for Tape, Full History for Labels/Creator Rep):**
  - The bot attaches a 30-day rolling parquet window plus `train.csv` / `train_archive.csv`. Reading at most the last 35 days of swap parquets while keeping full `train_archive.csv + train.csv` for creator/launch reputation bounds memory under 6 GB and runtime under 25 minutes.
- **No Local Cache Dependency in Notebook:**
  - In local development, cache daily feature parquets to `data/processed/`.
  - In the Kaggle submission notebook (`notebooks/championship_submission.ipynb`), execute `MODE = "raw"` (or auto-rebuild any missing day from `/kaggle/input`) so the bot never fails on missing cached files.

### 7.2 Defensive Coding Against Schema & Daily Drift
- **Dynamic Path & Column Resolution:** Support both flat (`day_YYYY-MM-DD_pumpswap_all_swaps.parquet`) and directory-partitioned (`trades/day=YYYY-MM-DD/pumpswap_all_swaps.parquet`) layouts, and alias `finalx` $\leftrightarrow$ `final_x`.
- **Never Hardcode Test Row Counts:** `test.csv` has 455 rows on one day, 454 on another, and varies with daily Solana token migrations. Always drive output rows strictly from `sample_submission.csv` (`sub = sample[["mint"]].copy()`).
- **Atomic `submission.csv` Write + Fallback:** Write to `submission.csv.tmp`, validate row count, `mint` uniqueness, no NaNs, and `tp in {0} U [3, 100]`, then `os.replace("submission.csv.tmp", "submission.csv")`. Wrap the pipeline in a top-level exception handler that writes a valid all-zero `submission.csv` if an unexpected runtime error occurs on one of the 14 bot days (scoring `0.0` instead of crashing and burning a failed-attempt slot).

---

## 8. Step-by-Step Execution Roadmap (2026-10-28 $\to$ 2026-11-30 Freeze)

### Phase 1: Fix Codebase Bugs & Unify the Feature/Walk-Forward Engine (Days 1–4: Oct 28 – Nov 1)
1. **Fix `src/qaggle/features.py`:**
   - Fix the unsigned `sol` bug by parsing `direction` and `base_token == WSOL` properly.
   - Drop `_curve_last_ts` so raw timestamps never enter model features.
   - Add `pre_total`, `pre_failed`, `entry`, and `pfamm_migrations.csv` join features (`migration_sol`, `migration_price`, `entry_vs_migration`).
2. **Fix `tools/eval/starter2_features.py` & `tools/eval/experiments/exp004_rep.py`:**
   - Merge `train_archive.csv` + `train.csv` (38,448 rows) into the streaming reputation builder.
   - Implement the exact two-pointer streaming reputation engine (`mts[j] + 3600 <= mts[i]` and `mts[j] <= day_start - 7200`) covering **creators**, **top-15 AMM first-minute buyers**, **curve whales**, and **causal market regime** (`6h`, `24h`, `3d`).
   - Fix `is_test = 1` for test rows in `exp004_rep.py` and purge all stale `data/processed/exp004_base_*.parquet` caches.
3. **Establish the 16-Fold Benchmark (`EXP-006`):**
   - Run the fixed `starter2` + `train_archive` + creator/wallet reputation pipeline over the 16 daily folds (`2026-10-10` to `2026-10-25`). Target: lift 16-fold sum PnL from `+19.0` to **`+28.0+`**.

### Phase 2: Cross-Venue Inventory & Reserve Microstructure Expansion (Days 5–10: Nov 2 – Nov 7)
1. **Add Curve $\to$ AMM Inventory Retention (`position_features`):**
   - Implement `curve_inventory_exit_share`, `curve_whale3_exit_share`, `amm_sniper_exit_ratio`, `amm_new_wallet_buy_share`, and `creator_amm_sell_sol` in Polars.
2. **Add Physical Pool Reserve & Sub-Window Dynamics:**
   - Add `pool_effective_sol`, `amm_turnover_depth`, `pool_sol_needed_5x`, `trend_efficiency`, `snapshot_stale_seconds`, and `[0,15) / [15,30) / [30,60] / [45,60] / [55,60]` flow acceleration ratios.
3. **Feature Deduplication & SHAP Pruning (`EXP-007`):**
   - Prune collinear features (`|Spearman r| > 0.97`) and retain the top 75–90 features with positive per-fold SHAP stability and positive paired 16-fold PnL lift.

### Phase 3: Dual-Estimator Multi-Level EV & Calibrated Threshold Engine (Days 11–18: Nov 8 – Nov 15)
1. **Build Estimator 1 (Calibrated Structural EV on $L \in \{3, 4, 5, 7, 10\}$) (`EXP-008`):**
   - Combine 5-seed LightGBM binary reach + CatBoost ordinal reach + Stage-1 survival gate (`max_x >= 1.5`).
   - Add conditional miss-recovery regressor clipped to `[-1.0, -0.50]`.
   - Add L-BFGS-B regularized out-of-time Platt calibration + monotone projection (`np.minimum.accumulate`).
2. **Build Estimator 2 (Direct Action-Reward Critic) (`EXP-009`):**
   - Fit recency-weighted LightGBM + CatBoost payoff regressors on realized action rewards for $L \in \{3, 4, 5, 7, 10\}$.
3. **Dual-Estimator Consensus Policy (`EXP-010`):**
   - Require both `EV_struct` and `EV_direct` to clear training-calibrated hurdles on trailing OOF folds.
   - Verify paired improvement over single-level `tp = 5` across all 16 folds, leave-best-day-out, and 10 seeds.

### Phase 4: Stress Testing, Confirmation Block & Standalone Notebook Port (Days 19–26: Nov 16 – Nov 23)
1. **Backfill Newest Daily Tapes (`tools/datasets/day_tapes.py`):**
   - Refresh daily parquets and reserve the newest 7 resolved days as an untouched **one-shot confirmation block**.
2. **Build Self-Contained Kaggle Kernel (`notebooks/championship_submission.ipynb`):**
   - Port the winning Polars feature extractor + streaming reputation engine + dual-estimator EV model into a single clean, self-contained notebook (`MODE = "raw"`, no external weights, internet disabled).
   - Embed automated runtime assertions: batch-invariance check, future-truncation check, exact `sample_submission.csv` alignment, and $< 35$-minute runtime guard.

### Phase 5: Bot Verification & Freeze Lock (Days 27–33: Nov 24 – Nov 30)
1. **Live Bot Verification (by Nov 26):**
   - Upload and submit the championship notebook to Kaggle and link via the competition bot (`/link` and `/use`).
   - Verify a clean execution and positive/valid score on the live bot standings (accounting for the ~2-day scoring visibility lag).
2. **Final Pin & Freeze (Nov 28 – Nov 30):**
   - Freeze code updates by November 28. Confirm the exact winning version is pinned via `/use` with a verified fallback so all 14 daily runs (`Dec 1 – Dec 14`) execute cleanly.

---

## 9. Immediate Next Actions (Today's Checklist)

Run these steps in order to transition from the current `+2.70` LB creation-only champion to the full tape + reputation EV champion:

1. **Fix `src/qaggle/features.py` & `tools/eval/experiments/exp004_rep.py`:** Repair the `direction` / `WSOL` buy-sell sign calculation, remove `_curve_last_ts`, and fix `is_test = 1` for test rows.
2. **Upgrade `tools/eval/starter2_features.py`:** Add `train_archive.csv` (doubling history to 38.4k tokens), add creator reputation (`creator_reach5_shrunk`, `creator_resolved_n`), add `pre_total` / `pre_failed` / `entry` / `pfamm_migrations.csv`, and add `curve_inventory_exit_share`.
3. **Run 16-Fold Walk-Forward Verification:**
   ```bash
   uv run python tools/eval/starter2_model.py --wf
   uv run python tools/checks/check_submission.py --file scratch/submission_starter2.csv
   uv run python tools/checks/check_pitfalls.py --file scratch/submission_starter2.csv
   ```
4. **Promote & Submit:** Once 16-fold sum PnL clears `+25.0` with $\ge 11/16$ green folds and passes both check gates, promote to `submissions/` and update `CHAMPION.json`.
