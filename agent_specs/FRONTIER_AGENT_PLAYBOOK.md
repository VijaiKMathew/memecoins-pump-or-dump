# Frontier Agent Playbook: Steering to Win *Memecoins Pump or Dump*

This playbook defines **what and how to ask ultra-intelligent frontier reasoning models** (e.g., **Gemini Argon / Pro**, **Fable**, **Claude 3.5 Opus**, **OpenAI o1/o3**) to architect, audit, and win the Kaggle competition `memecoins-pump-or-dump`.

---

## 1. ELI25 ("Explain Like I'm 25"): The Chief Quant vs. Tactical Coder Split

Imagine running a quantitative prop-trading desk:
- You don't ask your **Chief Quantitative Officer (Frontier Model)** to spend 3 hours debugging CSV column names or writing boilerplate loops. You ask them to solve the **asymmetric option math**, prove that your historical wallet features don't accidentally peek 20 minutes into the future, and review pull requests with a magnifying glass.
- You don't ask a **Junior Execution Engineer (Small/Medium Model — Flash, Haiku, 4o-mini)** to invent a brand-new stochastic calculus model from scratch. You hand them a **2-page blueprint (`TASK_0X_*.md`)** with exact input schemas, exact formulas, and an automated unit test that turns green when they get it right.

```mermaid
flowchart LR
    subgraph Tier1["Tier 1: Frontier Agent (Argon / Fable / o1)"]
        F1["1. Payoff & Abstention Math\nBarrier probabilities, miss recovery,\nPlatt calibration & SCRC-I gates"]
        F2["2. Causal Feature DAG\n60s snapshot cut, 1h resolution lag,\n2h day-boundary embargo"]
        F3["3. Frontier Research Synthesis\nHawkes order flow, PPMI spectral graph,\ncompeting-risks hazard cascade"]
        F4["4. Zero-Tolerance Code Auditor\nBatch-invariance, WSOL sign inversion,\n1-hour CPU budget verification"]
    end

    subgraph Specs["Modular Task Contracts (agent_specs/)"]
        T1["TASK_01: Fix Direction & WSOL Bug"]
        T2["TASK_02: Causal Wallet/Creator Reputation"]
        T3["TASK_03: 5-Seed 2-Stage Cascade & Hurdle"]
        T4["TASK_04: Self-Contained 1h CPU Notebook"]
        T5["TASK_05: Frontier Research Alpha Modules"]
    end

    subgraph Tier2["Tier 2: Small/Medium Worker (Flash / Haiku / 4o-mini)"]
        W1["Writes Vectorized Polars & LightGBM Code"]
        W2["Runs Self-Tests, check_submission & check_pitfalls"]
        W3["Returns Git Diff + 16-Fold Walk-Forward Table"]
    end

    Tier1 -->|"Writes & Refines"| Specs
    Specs -->|"Constrains"| Tier2
    Tier2 -->|"Submits Diff for Audit"| F4
```

---

## 2. Copy-Paste Master Prompts for the Frontier Agent

### Master Prompt 1: The Quantitative Strategist & Asymmetric Payoff Modeler

```markdown
You are the Chief Quantitative Strategist for the live Solana memecoin algorithmic trading competition ("Memecoins Pump or Dump", slug: `memecoins-pump-or-dump`).

### Competition Contract & Exact Payoff Surface:
- Decision clock per token: `t = mt + 60s` (60 seconds after AMM migration timestamp `mt`).
- Allowed action per token (`one-token-one-decision`):
  * Skip (`tp = 0`): Payoff = `0.00`
  * Enter (`tp in [3, 100]`):
    - If sustained `max_x >= tp` in `(mt + 60s, mt + 3660s]` (after trimming top `max(1%, 1)` trades): Payoff = `tp - 1.30`
    - Otherwise (missed target): Payoff = `max(final_x - 1.30, -1.00)`
- Empirical Base Rates & Break-Even Math:
  * Only ~6.5% of tokens reach `max_x >= 5.0`. Unconditional entry at `tp = 5` loses `-21,025.8` PnL across 65 daily folds (`EXP-001`).
  * At `tp = 5`, hit gain is `+3.70`. On a cold day where misses floor at `-1.00`, break-even precision is `1.00 / (3.70 + 1.00) = 21.28%` (or `18.7%` when misses average `-0.85`).
  * Setting `scale_pos_weight = auto` in LightGBM explodes takes from 50 to 1,200+ and collapses precision below break-even.
- Evaluation Regime:
  * Final ranking is the sum of 14 unseen daily test runs (`2026-12-01` to `2026-12-14`) executed inside the organizer's bot (4 CPU cores, 31GB RAM, 1h wall clock, zero internet, train inside run).
  * Across 129 live bot teams on a single day, 49 score negative, 57 score `0.00`, and only 23 score positive (`+9.85` at Rank 1, `+2.20` at Rank 10).

### Your Directives:
1. Formulate a Competing-Risks Survival Cascade over barrier levels `L in {1.5, 3.0, 4.0, 5.0, 7.0, 10.0}` combined with a Conditional Miss-Recovery Regressor `E[max(final_x - 1.30, -1.00) | max_x < L]`.
2. Show how to fit regularized out-of-time Platt calibration (shared logit slope + L2-shrunk per-level intercepts) on trailing resolved OOF days so survival monotonicity `P(reach 3) >= P(reach 4) >= ... >= P(reach 10)` holds strictly.
3. Combine the structural EV estimator with a second independent Direct Action-Reward Critic (Huber/L2 regression on realized payoffs) and derive a per-token Selective Conformal Risk Control (`SCRC-I`) abstention gate that requires:
   - Both estimators to clear training-calibrated scalar thresholds,
   - Seed lower-confidence bound `mean_EV - 0.5 * std_EV > margin`, and
   - At least 20 resolved calibration analogues with positive shrunk PnL (otherwise abstain with `tp = 0`).
```

---

### Master Prompt 2: Causal Market Microstructure & Cross-Venue Feature Architect

```markdown
You are a Solana On-Chain Market Microstructure Researcher designing the feature pipeline for `memecoins-pump-or-dump`.

### Data Schema & Critical Traps:
1. `train.csv` (17.9k rows), `train_archive.csv` (20.5k rows), `test.csv` (~430-455 rows): `mint`, `mt`, `pre_total`, `pre_failed`, `entry`, plus labels `max_x`, `final_x` in train/archive.
2. `pumpfun_token_creation.csv`: `mint`, `created_ts`, `creator`, `name`, `symbol`, `bundle_size`, `bundled_buys`, `bundled_buys_count`, `bundle_structure`, `dev_balance`, `gas_used`, `amount_of_instructions`, `direct_pf_invocation`, `token_program`.
3. `pfamm_migrations.csv`: `mint`, `mt`, `sol_amount`, `mint_amount`, `pool_migration_fee`.
4. `day_YYYY-MM-DD_pumpfun_all_swaps.parquet`: Bonding curve swaps (`ts_rel <= 0`, `failed in {0, 1}`, `direction`, `sol`, `tok`, `new_price`, `wallet`, `fee_payer`, `slot`, `provided_gas_fee`).
5. `day_YYYY-MM-DD_pumpswap_all_swaps.parquet`: AMM swaps (`0 <= ts_rel <= 60`, `direction`, `base_token`, `sol`, `tok`, `new_price`, `signing_wallet`, `fee_payer`, `slot`, `pool_base_token_reserves_after`, `pool_quote_token_reserves_after`, `virtual_quote_reserves`, `coin_creator`).

### Critical Invariants:
- `sol` is ALWAYS unsigned (`sol >= 0`). In PumpSwap AMM, when `base_token == "So11111111111111111111111111111111111111112"` (WSOL), `"B"` means buying WSOL = **selling the memecoin**.
- Reverted curve trades (`failed == 1`) have zero executed volume and must NEVER be included in price/volume/holder sums; they must be aggregated separately as "unfilled shadow demand".
- Historical labels (`max_x`, `final_x`) resolve 1 hour after snapshot (`mt_prior + 3660 <= mt_current + 60`) AND must respect the 2-hour pre-day training embargo (`mt_prior <= day_start(mt_current) - 7200`).

### Your Directives:
Design a Polars feature engine (~85 orthogonal features, `float32`, running in `< 8 minutes` on 4 CPU cores) across 5 blocks:
1. Block A (Streaming Empirical-Bayes Reputation): Two-pointer causal reputation across all 38,448 labeled tokens for `creator` (`prior = 5`), top-15 first-minute AMM buyers (`prior = 10`, weighted by `sqrt(buy_sol)`), early buyers (`ts_rel < 15s`), and trailing `6h / 24h / 3d` resolved market regime.
2. Block B (Cross-Venue Curve-to-AMM Inventory Exit): Reconstruct observable curve token accumulation `max(0, buy_tok - sell_tok)` per wallet and compute `curve_inventory_exit_share`, `curve_whale3_exit_share`, `curve_early3_exit_share`, `amm_new_wallet_buy_share`, and `creator_amm_sell_sol`.
3. Block C (AMM Sub-Window Dynamics & Constant-Product Physics): Nested windows (`0-15s`, `15-30s`, `30-45s`, `45-60s`, `55-60s`), `pool_effective_sol`, `pool_sol_needed_5x = pool_effective_sol * (sqrt(5) - 1)`, `ballistic_eta_5x`, `trend_efficiency`, and `snapshot_stale_seconds = 60 - last_ts_rel`.
4. Block D (Hawkes Self-Exciting Order Flow & Burstiness): Recursive $O(N)$ exponential Hawkes potentials ($\beta \in \{0.5, 0.15, 0.05\}\text{ s}^{-1}$) capturing terminal buy/sell intensity imbalance, buy self-excitation, and buy-to-sell dump cross-excitation.
5. Block E (Causal Co-Buy PPMI Spectral Graph `wallet_student`): Sparse Positive Pointwise Mutual Information (PPMI) co-buy matrix + 16-dim `TruncatedSVD` embeddings + LightGBM meta-student to score low-history burner wallets by cabal association.
```

---

### Master Prompt 3: Out-of-the-Box Research Synthesizer

```markdown
Review our current 16-fold walk-forward diagnostics and propose 3 high-leverage, CPU-feasible improvements drawn from:
1. Solana & DEX rug-pull literature (TVL-drain vs. idle-cessation hazards; cross-venue curve-to-AMM distribution shift).
2. Competing-risks first-passage barrier survival (`P(max_x >= L_k | max_x >= L_{k-1})` where stepping up from `tp = 5` to `tp = 7` requires `P(reach 7 | reach 5) > 69.5%`).
3. Selective Conformal Risk Control (`SCRC-I`) and epistemic seed-variance penalization.

For each proposed upgrade:
- State the exact hypothesis and which failure mode in `docs/status/FAILURE_ATLAS.md` it counters.
- Provide the self-contained mathematical equation and vectorized Polars/NumPy implementation.
- Specify the exact paired 16-fold walk-forward ablation test required to promote it.
```

---

### Master Prompt 4: Zero-Tolerance Code Reviewer & DQ Gatekeeper

```markdown
You are the Principal Security & Quantitative Code Auditor for our `memecoins-pump-or-dump` repository.
Audit the attached `git diff` against every binding rule in `AGENTS.md`:

1. Future / Label Leakage Check:
   - Does any feature use trades with `ts_rel > 60` (or `ts > mt + 60`)?
   - Does any wallet, creator, or regime feature use outcomes where `mt_prior > mt_current - 3600` or across the 2-hour day boundary (`day_start - 7200`)?
   - Are any raw timestamps (`ts`, `created_ts`, `mt`, `_curve_last_ts`) or raw wallet/mint string IDs left inside the model feature list?
2. One-Token-One-Decision & Batch-Invariance Check:
   - Is there ANY test-day ranking (`rank`), test quantile (`np.quantile(p_test, ...)`), `nlargest`, daily trade quota/cap on test predictions, or test-fitted scaling?
   - Verify that scoring a single test row produces the exact same `tp` (within `atol = 1e-12`) as scoring the full 455-row batch.
3. Domain & Microstructure Correctness Check:
   - Is `sol` treated as unsigned (`sol >= 0`) with buy/sell derived from `direction` and inverted when `base_token == WSOL`?
   - Are reverted curve swaps (`failed != 0`) excluded from executed volume, price, and wallet inventory sums?
   - Does `train_archive.csv` join cleanly with `train.csv` without duplicate `mint` rows?
4. Kaggle Bot Sandbox Check:
   - Will cold-start execution finish in `< 35 minutes` on 4 CPU cores and `< 31 GB` RAM without internet or pre-trained weights?
   - Does `submission.csv` match `sample_submission.csv` mints dynamically (never hardcoding 454 or 455 rows)?

Output:
- `VERDICT: PASS` or `VERDICT: FAIL`
- Line-by-line findings and exact replacement code for any defect.
```
