# Frontier Agent Playbook: Steering to Win *Memecoins Pump or Dump*
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


This playbook defines **what and how to ask ultra-intelligent frontier reasoning models** (e.g., **Gemini Argon / Pro**, **Fable**, **Claude 3.5 Opus**, **OpenAI o1/o3**) to architect, audit, and push past the **Gold Medal Cutoff** in the Kaggle competition `memecoins-pump-or-dump`.

---

## 1. Executive Context & Live Standings (2026-10-29)

To get a gold medal from a frontier model, you must feed it the **exact empirical reality of the battlefield**, not abstract generalities:

- **Competition Scale:** 287 teams. On Kaggle competitions with $< 500$ teams, **Gold Medal is strictly Top 10**!
- **Leaderboard Cutoffs:**
  * **Rank 1 (Leader):** **199.27 PnL** (`hft fund hire me @voropaew`, 57 submissions).
  * **Rank 2:** **117.20 PnL** (`Misha Shikhov`).
  * **Rank 10 (Gold Medal Line):** **+31.38 PnL** (`M.Devian Rafi Rhefanza Zackary`).
  * **Our Team:** `zoro-in-action` (User: `vijaikm`, Rank: **131 / 287**, Score: **+2.70 PnL**).
- **The Validated Repo Baseline (EXP-011 Champion):**
  * Policy: `score = rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5`, threshold = 99.8th percentile over 30-day training window, fixed `tp = 5`.
  * Walk-Forward Performance: **+26.56 PnL** over 37 embargoed daily folds, **+32.86 PnL** on 21 disjoint out-of-sample folds, **23.6% precision** (exceeding the 21.28% cold-day break-even bar). Published kernel: `vijaikm/memecoins-early-buyer-reputation-policy` (v4).
- **The Three Bottlenecks to Gold (> +31.38 PnL):**
  1. **Score Decay & Live Dormancy:** EXP-011 takes 0 tokens on recent visible test days (2026-10-23 through 10-29) because early-buyer reputation scores shifted lower under a cold market regime, and a fixed 30-day 99.8th percentile cut does not adapt without violating batch invariance.
  2. **Multi-Barrier Ceiling:** Fixed `tp = 5` caps reward at `+3.70` per hit. Leaders reaching 60–199 PnL capture 7x–15x runners (`+5.70` to `+13.70` per hit) where a single win covers 8–13 cold-token misses.
  3. **Burner Sybil Blindness:** GBDT blends dilute tail signal (13.8% precision vs 16.0% for raw reputation), while single-wallet reputation is blind to freshly funded burner wallets that co-buy in coordinated cabals.

```mermaid
flowchart TD
    subgraph FrontierBrain["Tier 1: Frontier Brain (Argon / Fable / o1 / Opus)"]
        F1["Prompt 1: Multi-Barrier Option Math & Causal Regime Adaptation\nSolve the dormancy dilemma; scale tp from 5 to {7, 10, 15}"]
        F2["Prompt 2: Co-Buy PPMI Spectral Graph & Sybil Cabal Hunter\nPropagate reputation to zero-history burner wallets"]
        F3["Prompt 3: Frontier Research Alpha & Extreme Value Theory\nHawkes cross-excitation, GPD tail hazard, SCRC-I conformal gates"]
        F4["Prompt 4: Zero-Tolerance DQ & Batch-Invariance Auditor\n26-point failure atlas verification against Kaggle bot disqualification"]
    end

    subgraph Execution["Tier 2: Global Leap Engine & Flash Workers (uv run python)"]
        E1["src/qaggle/harness/global_leap.py (UCB1 Elasticity Bandit + Structural Kicks + Pareto Archive)"]
        E2["tools/eval/subgroup_diagnostics.py (S6E10 Cohort Friction Profiling)"]
        E3["tools/loop/neighborhood_search.py & merge_champion.py (Two-Window Assembler)"]
        E4["tools/checks/two_window_gate.py & promotion_gate.py (Replication & OOS Verification)"]
    end

    FrontierBrain -->|"Architects Formulas & Specs"| Execution
    Execution -->|"Feeds Empirical Diagnostics & Logs"| FrontierBrain
```

---

## 2. Copy-Paste Master Prompts for Frontier Models (Argon / Fable / Opus / o1)

### Master Prompt 1: The Quantitative Strategist & Multi-Barrier Gold Medal Modeler

```markdown
You are the Chief Quantitative Strategist for the live Solana algorithmic trading competition "Memecoins Pump or Dump" (slug: `memecoins-pump-or-dump`).

### Official Competition Contract & Payoff Matrix:
- Decision Clock: `t = mt + 60s` (exactly 60 seconds after AMM migration `mt`). One-token-one-decision.
- Action:
  * Abstain (`tp = 0`): Payoff = `0.00`
  * Enter (`tp in [3, 100]`):
    - If sustained `max_x >= tp` in `(mt + 60s, mt + 3660s]` (after trimming top `max(1%, 1)` trades):
      Payoff = `tp - 1.30`
    - Otherwise (missed target):
      Payoff = `max(final_x - 1.30, -1.00)`
- Break-Even Precision Under Cold Market Conditions (where misses floor at `-1.00`):
  * `tp = 3`: hit `+1.70`, break-even precision = `1.00 / (1.70 + 1.00) = 37.04%`
  * `tp = 5`: hit `+3.70`, break-even precision = `1.00 / (3.70 + 1.00) = 21.28%`
  * `tp = 7`: hit `+5.70`, break-even precision = `1.00 / (5.70 + 1.00) = 14.93%`
  * `tp = 10`: hit `+8.70`, break-even precision = `1.00 / (8.70 + 1.00) = 10.31%`
  * `tp = 15`: hit `+13.70`, break-even precision = `1.00 / (13.70 + 1.00) = 6.80%`

### Empirical Ground Truth & The Gold Medal Bottleneck:
1. Current Live Standings (2026-10-29):
   - Total teams: 287. Gold Medal is strictly Top 10 (`score > +31.38`).
   - Leader is at `+199.27` (Rank 1); Rank 10 is at `+31.38`; our team is Rank 131 with `+2.70`.
   - Across 287 teams, 161 score negative (punished by uncalibrated models), 103 score 0.00, and only 23 are positive.
2. Our Champion Policy (EXP-011):
   - `score = rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5` (early-buyer Bayesian-shrunk reputation).
   - Fixed 30-day training threshold at 99.8th percentile, fixed `tp = 5`.
   - Result: Walk-forward `+26.56` (37 folds), out-of-sample `+32.86` (21 folds), 23.6% precision (clears 21.28% bar).
3. The Critical Problems Blocking Gold:
   - **Problem A (Dormancy / Regime Drift):** On recent live days (Oct 23 to Oct 29), the policy took 0 tokens (day max score ~0.089 vs 0.158 threshold). Early-buyer reputation drifted lower in a cold market regime, causing the policy to sit completely dormant.
   - **Problem B (Upside Ceiling):** Fixed `tp = 5` caps hit payoff at `+3.70`. To reach Rank 1-10 (`+31` to `+199`), we need selective promotion to higher barriers (`tp in {7, 10, 15}`) when tail momentum warrants it, without giving up precision.
   - **Problem C (Batch Invariance Constraint):** Rules strictly prohibit test-day rankings, test quantiles, or test-fitted normalization. Any threshold or regime adjustment must be 100% causal and batch-invariant.

### Your Directives:
1. **Causal Regime-Conditioned Thresholding:**
   Formulate a closed-form threshold function $\tau(R_t)$ where $R_t$ is the trailing 24h market regime metric computed strictly from tokens resolving before the 2-hour pre-day embargo (`mt_prior <= day_start - 7200`). Prove that $\tau(R_t)$ adapts sensitivity during cold regimes without lowering precision below the break-even band.
2. **Multi-Barrier Competing-Risks EV Engine:**
   Formulate the exact Expected Value equation:
   $$EV(x, L) = P(max\_x \ge L \mid x) \cdot (L - 1.30) + (1 - P(max\_x \ge L \mid x)) \cdot E[\max(final\_x - 1.30, -1) \mid max\_x < L, x]$$
   Derive the mathematical condition under which stepping from $L=5$ to $L=7$ or $L=10$ maximizes EV.
3. **Monotonic Platt Calibration:**
   Show how to fit joint logistic Platt scaling across barrier levels $L \in \{3, 5, 7, 10\}$ ensuring monotonicity $P(max\_x \ge 3) \ge P(max\_x \ge 5) \ge P(max\_x \ge 7) \ge P(max\_x \ge 10)$ without probability collapse.
4. **Selective Conformal Risk Control (SCRC-I):**
   Define an epistemic uncertainty abstention rule: compute prediction variance $\sigma^2(x)$ across 5 model seeds and enforce $tp = 0$ if $EV_{mean}(x) - \lambda \cdot \sigma(x) \le 0$ or if the number of calibration analogues $N_{analogue} < 15$.
```

---

### Master Prompt 2: Causal Microstructure, Cabal Graph & Sybil Hunter

```markdown
You are a Solana On-Chain Microstructure Specialist & Graph Data Architect designing the high-alpha feature engine for `memecoins-pump-or-dump`.

### Data Schema & Sandboxed Constraints:
1. `train.csv` (17.9k), `train_archive.csv` (20.5k), `test.csv` (427-455): `mint`, `mt`, `pre_total`, `pre_failed`, `entry`, `max_x`, `final_x`.
2. `pumpfun_token_creation.csv`: `mint`, `created_ts`, `creator`, `bundle_size`, `bundled_buys`, `bundled_buys_count`, `bundle_structure`, `dev_balance`, `gas_used`.
3. `pfamm_migrations.csv`: `mint`, `mt`, `sol_amount`, `mint_amount`, `pool_migration_fee`.
4. `day_YYYY-MM-DD_pumpfun_all_swaps.parquet`: Curve swaps (`ts_rel <= 0`, `failed in {0, 1}`, `direction`, `sol`, `tok`, `wallet`, `fee_payer`).
5. `day_YYYY-MM-DD_pumpswap_all_swaps.parquet`: AMM swaps (`0 <= ts_rel <= 60`, `direction`, `base_token`, `sol`, `tok`, `signing_wallet`, `pool_base_token_reserves_after`, `pool_quote_token_reserves_after`, `virtual_quote_reserves`).
6. Sandbox Limits: 4 CPU cores, 31GB RAM, total inference and training must run in `< 30 minutes` without internet access.

### Critical Microstructure Traps Discovered in Repository Audits:
- **Trap 1:** `sol` is ALWAYS unsigned (`sol >= 0`). Direction lives in `direction`. In PumpSwap AMM, when `base_token == WSOL`, a `"B"` (Buy) buys WSOL = **SELLS the memecoin**.
- **Trap 2:** Reverted curve swaps (`failed == 1`) have zero executed volume and must NEVER enter price/volume sums. They represent unfilled shadow demand.
- **Trap 3:** Token-local 87-feature GBDT blends dilute the extreme tail (13.8% precision at 5x vs 16.0% for raw early-buyer reputation).
- **Trap 4:** Burner Wallet Sybils: Top pumpers rotate fresh burner wallets for each token launch. A simple top-15 wallet reputation lookup sees them as zero-history unknown wallets.

### Your Directives:
Design vectorized, ultra-fast Polars algorithms for 4 high-alpha feature modules:
1. **Cabal & Sybil Co-Buy Graph (PPMI + TruncatedSVD):**
   Build a causal bipartite wallet co-investment graph using historical curve & AMM trades. Use Positive Pointwise Mutual Information (PPMI) between wallets co-participating in successful migrations and project into 16-dimensional spectral embeddings. How do you propagate reputation from known "smart wallets" to fresh burner wallets sharing co-funder or co-buy clusters?
2. **Cross-Venue Curve-to-AMM Inventory Exit Dynamics:**
   Reconstruct observable curve accumulation per wallet:
   $$\text{CurveNet}(w) = \sum_{t \le 0, failed=0} (\text{buy\_tok} - \text{sell\_tok})$$
   Measure the fraction of pre-migration supply dumped into the AMM within the first 60 seconds (`0 <= ts_rel <= 60`). Formulate `curve_inventory_exit_share`, `curve_whale_exit_share`, and `amm_fresh_capital_ratio`.
3. **Constant-Product AMM Physics & Ballistic Reachability:**
   Using the exact AMM reserves ($x \cdot y = k$), calculate the net SOL infusion required to drive price to barrier $L$:
   $$\Delta \text{SOL}_L = \text{pool\_effective\_sol} \cdot (\sqrt{L} - 1)$$
   Compute the ballistic momentum ratio $\eta_L = \frac{\text{SOL\_inflow}_{60s}}{\Delta \text{SOL}_L}$ and the depletion rate of quote reserves.
4. **Hawkes Self-Exciting Order Flow Imbalance:**
   Compute recursive $O(N)$ continuous-time Hawkes intensities for buy and sell order flow with decay rates $\beta \in \{0.5, 0.15, 0.05\}\text{ s}^{-1}$. Formulate the Order Book Imbalance (OBI) at snapshot $t=60\text{s}$ and the cross-excitation parameter from whale buys to retail follow-through.
```

---

### Master Prompt 3: Frontier Research Alpha Synthesizer

```markdown
Review the mathematical and empirical architecture of our repository `memecoins-pump-or-dump` and synthesize 3 high-leverage research improvements to achieve a **Gold Medal (> +31.38 PnL)**.

### Current Empirical Status:
- Champion: EXP-011 (`rep_buyer_rate5 + 0.2*rep_best_buyer_rate5`), threshold = 99.8th percentile over 30d, fixed `tp = 5`.
- Walk-forward: `+26.56` (37 folds), Out-of-sample: `+32.86` (21 folds), precision = 23.6% (bar = 21.28%).
- Rank 1 is `+199.27`; Rank 10 is `+31.38`.

### Synthesize 3 Research-Grade Modules:
1. **Extreme Value Theory (EVT) Peaks-Over-Threshold (POT) Tail Estimator:**
   Memecoin pumps exhibit heavy power-law tails ($P(X > x) \sim x^{-\alpha}$). Standard logistic loss penalizes probability errors uniformly across the distribution. Formulate a Generalized Pareto Distribution (GPD) exceedance model for $\max\_x \ge L$ conditional on clearing an initial hurdle $u = 2.0$.
2. **Competing-Risks Hazard Cascade (Rug-Pull vs Runner):**
   Decompose token outcome into two competing terminal states:
   - State A: TVL-drain / Liquidity Rug (`final_x < 0.2` within 10 minutes)
   - State B: Ballistic Runner (`max_x >= tp`)
   Show how to model the joint hazard rates $h_A(t)$ and $h_B(t)$ using first-minute microstructure covariates.
3. **Dual-Critic Selective Conformal Risk Control (SCRC-I):**
   Pair the structural survival EV estimator with an independent direct action-value critic. Formulate a finite-sample PAC-style conformal bound that guarantees the realized false positive rate on test tokens does not exceed the cold-day break-even threshold $\alpha = 0.2128$.

### Deliverable:
For each research module:
- Mathematical proof of why it avoids Failure Atlas F-16 through F-26.
- Vectorized Polars / NumPy implementation with zero external heavy libraries.
- Explicit pre-registered walk-forward validation criteria.
```

---

### Master Prompt 4: Zero-Tolerance Principal Code Auditor & DQ Gatekeeper

```markdown
You are the Principal Security & Quantitative Code Auditor for the `memecoins-pump-or-dump` repository.
Audit the attached `git diff` against every binding rule in `AGENTS.md` and the 26 failure modes in `docs/status/FAILURE_ATLAS.md`.

### 26-Point Failure Atlas & Disqualification Checklist:

1. **Future / Label Leakage Checks:**
   - [ ] No feature uses swaps with `ts_rel > 60` or `ts > mt + 60s` (F-03).
   - [ ] No outcome label (`max_x`, `final_x`) is accessed before its 1-hour resolution lag (`mt_prior + 3660 <= mt_current + 60`).
   - [ ] Wallet reputation features strictly respect the 2-hour pre-day embargo (`mt_prior <= day_start - 7200`) (F-06).
   - [ ] No raw timestamps (`ts`, `created_ts`, `mt`, `_curve_last_ts`) or raw IDs are fed to model features (F-13).

2. **One-Token-One-Decision & Batch-Invariance Checks:**
   - [ ] ZERO test-day rankings (`rank`), test quantiles (`np.quantile(p_test)`), or `nlargest` (F-01, F-02).
   - [ ] Decision on token $i$ is completely invariant to whether token $j$ is present in the test batch (F-08).
   - [ ] Thresholds and calibration parameters are strictly derived from training data prior to scoring test rows.

3. **Domain & Microstructure Correctness Checks:**
   - [ ] `sol` is treated as unsigned (`sol >= 0`). Direction is derived from `direction` and inverted when `base_token == WSOL` (F-20).
   - [ ] Reverted curve swaps (`failed != 0`) are excluded from volume, price, and inventory accumulation (F-20).
   - [ ] Cached datasets are properly deduplicated on `(mint, mt)` (F-21).
   - [ ] Platt scaling is fitted via logistic log-loss in logit space, never least-squares in probability space (F-23).

4. **Kaggle Bot Sandbox & Execution Checks:**
   - [ ] Runs cold-start in `< 30 minutes` on 4 CPU cores and `< 31 GB` RAM (F-09).
   - [ ] Internet access disabled; zero pre-trained weights or external downloads.
   - [ ] `submission.csv` dynamically matches `sample_submission.csv` row count and mint set (F-17).
   - [ ] Fallback mechanism: if model fails or outputs invalid tokens, falls back safely to all-zero `tp = 0`.

### Required Output:
- **AUDIT VERDICT:** `PASS` or `FAIL`
- **Violation Breakdown:** Line-by-line identification of any leakage, batch-dependence, or domain bugs.
- **Exact Replacement Diff:** Provide the exact drop-in fix for any failing line.
```

---

## 3. Copy-Paste Prompts for Flash / Fast Worker Models (`TASK_01` – `TASK_07`)

Once a Tier-1 Frontier model (Argon / Fable / Opus / o1) has reviewed the architecture, dispatch the implementation to fast **Tier-2 Flash models** (`Gemini Flash`, `Claude Haiku`, `GPT-4o-mini`) using the atomic task specs in `docs/specs/agent_specs/`:

| Flash Task Spec | Target Files | Copy-Paste Flash Prompt |
|---|---|---|
| [`TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md) | `src/qaggle/features.py`, `tools/eval/experiments/exp004_rep.py` | `"Read docs/specs/agent_specs/TASK_01_FIX_DIRECTION_AND_BUY_SELL_BUG.md and apply Steps 1-2 to fix unsigned sol direction, WSOL inversion, failed==0 separation, and F-25 buyer share normalization. Run the Section 3 verification commands."` |
| [`TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md) | `src/qaggle/reputation.py` | `"Read docs/specs/agent_specs/TASK_02_BUILD_CAUSAL_WALLET_REPUTATION.md and implement the two-pointer causal creator and wallet reputation engine with 1h resolution lag + 2h day embargo and Empirical-Bayes shrinkage. Run the Section 3 self-tests."` |
| [`TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md) | `src/qaggle/metric.py`, `tools/eval/cascade_model.py` | `"Read docs/specs/agent_specs/TASK_03_TWO_STAGE_LIGHTGBM_CASCADE.md and implement pnl_vectorized and the 5-seed two-stage LightGBM survival cascade with out-of-time hurdle calibration. Run the Section 3 verification commands."` |
| [`TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md) | `notebooks/pipelines/submission_pipeline.py`, `notebooks/kernels/reputation_policy.py` | `"Read docs/specs/agent_specs/TASK_04_SELF_CONTAINED_KAGGLE_NOTEBOOK.md and verify the self-contained Kaggle submission pipeline with dynamic path discovery, atomic .tmp replacement, and all-zero fallback protection."` |
| [`TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md) | `src/qaggle/features.py`, `src/qaggle/reputation.py`, `src/qaggle/ev_engine.py` | `"Read docs/specs/agent_specs/TASK_05_FRONTIER_RESEARCH_ALPHA_MODULES.md and implement cross-venue inventory exit, constant-product AMM physics, O(N) Hawkes potentials, PPMI+TruncatedSVD cabal embeddings, and the dual-critic SCRC-I engine."` |
| [`TASK_06_GOLD_MEDAL_REGIME_BURNER_AND_EVT_UPGRADE.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_06_GOLD_MEDAL_REGIME_BURNER_AND_EVT_UPGRADE.md) | `src/qaggle/reputation.py`, `src/qaggle/ev_engine.py`, `tools/eval/wf_repcut.py`, `notebooks/kernels/reputation_policy.py`, `tests/test_alpha_modules.py` | `"Read docs/specs/agent_specs/TASK_06_GOLD_MEDAL_REGIME_BURNER_AND_EVT_UPGRADE.md and implement regime_conditioned_threshold (--regime-adaptive), propagate_burner_reputation, fit_evt_gpd_tail, gpd_tail_survival, competing_risks_step_up_tp, fit_platt_monotonic, scrc_i_seed_gate, calibrate_scrc_i_pac_threshold, and estimate_competing_risks_hazards. Run Section 3 verification."` |
| [`TASK_07_ZERO_DQ_26_POINT_AUDIT_FIXES.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/TASK_07_ZERO_DQ_26_POINT_AUDIT_FIXES.md) | `tools/eval/wf_rep.py`, `tools/eval/wf_stage2.py`, `tools/eval/experiments/exp004_rep.py`, `tools/eval/wf_fast.py`, `tools/eval/full_pipeline.py`, `tools/eval/rep_sensitivity.py`, `src/qaggle/features.py` | `"Read docs/specs/agent_specs/TASK_07_ZERO_DQ_26_POINT_AUDIT_FIXES.md and apply the 4 Failure Atlas fixes (F-23 logistic Platt in wf_rep.py/wf_stage2.py, F-25 non-creator buyer share in exp004_rep.py, F-20 failed==0 Hawkes filter in features.py, and is_test=1 tagging in wf_fast.py/full_pipeline.py/rep_sensitivity.py). Run Section 3 verification."` |
| [`tasks/SYSTEM_CONTRACT.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tasks/SYSTEM_CONTRACT.md) & [`tasks/RUNBOOK_WORKER.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tasks/RUNBOOK_WORKER.md) | `src/qaggle/harness/global_leap.py`, `tools/harness/run_global_leap_harness.py`, `tools/loop/neighborhood_search.py`, `tools/loop/merge_champion.py` | `"Follow tasks/SYSTEM_CONTRACT.md and tasks/RUNBOOK_WORKER.md to run the Global Leap & Basin Hopping loop (UCB1 Elasticity Bandit + Structural Kicks + Two-Window Promotion Gate) and verify with uv run pytest."` |

---

## 4. Autonomous Global Leap & Basin Hopping Loop (`s6e10` × `quantum-circuit`)

To break out of local optima (`+25.56 SOL` current 37f), execute the integrated Global Leap suite.
The former `+34.46` / `+34.86` "global optima" pair was a within-window/cached-frame artefact; on the
truly disjoint `2026-08-31 → 09-20` window the best challenger is `−0.20` and is **rejected** (EXP-017).

```bash
# 1. Run S6E10 Subgroup & Cohort Friction Diagnostics
uv run python tools/eval/subgroup_diagnostics.py

# 2. Run Quantum-Circuit UCB1 Elasticity Bandit & Basin Hopping Harness
uv run python tools/harness/run_global_leap_harness.py --cycles 6

# 3. Run Deep Orthogonal Tree Search
uv run python tools/harness/run_tree_search.py

# 4. Run Santa/Quantum-Circuit Neighborhood Search & Two-Window Champion Assembler
uv run python tools/loop/neighborhood_search.py --max-evals 18
uv run python tools/loop/merge_champion.py
```
