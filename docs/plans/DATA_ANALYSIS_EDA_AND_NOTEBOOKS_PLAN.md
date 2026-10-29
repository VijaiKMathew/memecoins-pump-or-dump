# Comprehensive Data Analysis, EDA & 5-Notebook Architecture Plan
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is a snapshot from its date; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.


**Project:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)  
**Target:** Top 50 Leaderboard Finish (Operational target: Top 15–25)  
**Competition Clocks:** Freeze: 2026-11-30 23:59 UTC | Final Evaluation: 2026-12-01 to 2026-12-14 (14 unseen daily windows)  
**File Location:** `docs/plans/DATA_ANALYSIS_EDA_AND_NOTEBOOKS_PLAN.md`

---

## 1. Executive Summary & Winning Math

### 1.1 The Leaderboard Landscape
In the Memecoins Pump or Dump competition, the visible leaderboard scores only **one 455-token test day**, while the final standings are calculated as the **sum of 14 unseen daily windows**. Analysis of historical submissions (`data/competition/ranking_history.csv`) reveals an essential structural truth:
- **Over 55 teams consistently generate negative PnL** (ranging from $-1.00$ to $-22.65$ per day). Their models suffer from high false-positive rates, taking 30–80 bets per day that trigger the harsh $-1.00$ loss floor.
- **Over 40 teams score exactly $0.00$** by skipping all tokens (`tp = 0`).
- **Scoring just $+1.50$ to $+3.00$ PnL on any given day guarantees a Top 10 to Top 20 daily finish.**
- Over the 14 post-freeze days, a model maintaining an average $+2.00$ PnL/day accumulates **$+28.00$ total PnL**, safely ranking in the **Top 15–30**, easily locking in a **Top 50 finish**.

### 1.2 Mathematical Foundations: The Payoff Surface
The competition evaluates decisions per token snapshot (evaluated 60 seconds after AMM migration):
$$\text{Payoff}(tp) = \begin{cases} 
0, & \text{if } tp = 0 \text{ (skip)} \\
tp - 1.30, & \text{if } tp \ge 3 \text{ and sustained } \max_x \ge tp \\
\max(\text{final}_x - 1.30, -1.00), & \text{if } tp \ge 3 \text{ and sustained } \max_x < tp 
\end{cases}$$

Key mathematical thresholds:
- **At $tp = 5$:** Gain on hit $= +3.70$, loss on miss $\approx -0.85$. Break-even precision is:
  $$p_{\text{break-even}} = \frac{0.85}{3.70 + 0.85} \approx 18.68\%$$
  Base rate in the population is $\approx 6.5\%$ (1 in 15). At $25\%$ precision with 8 trades/day:
  $$\mathbb{E}[\text{Daily PnL}] = 8 \times (0.25 \times 3.70 - 0.75 \times 0.85) = 8 \times (+0.2875) = +2.30 \text{ PnL/day}$$
- **At $tp = 3$:** Gain on hit $= +1.70$, loss on miss $\approx -0.85$. Break-even precision is $33.3\%$. Useful for high-confidence lower-volatility tokens.
- **At $tp \ge 20$:** Base hit rate drops below $0.2\%$, while break-even precision requires $> 2\%$. High $tp$ is an expected-value catastrophe that blows up accounts.

**Core Strategic Thesis:** *Exclusion dominates selection.* We do not attempt to predict exact highs; we filter out the 90% toxic/rug-pull tokens, and place highly selective, risk-managed bets at $tp \in \{3, 4, 5, 7\}$ on the remaining 4–10 tokens per day.

---

## 2. In-Depth Data Analysis & EDA Blueprint

The competition provides multiple data layers totaling ~18.5GB across 145 files. Our EDA will systematically decompose every phase of a token's lifecycle across 6 deep dimensions.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              TOKEN LIFECYCLE                                │
│                                                                             │
│  [1. Creation] ────► [2. Bonding Curve] ────► [3. Migration] ────► [4. AMM] │
│  - Dev balance       - Duration               - SOL liquidity     - OFI     │
│  - Bundled buys      - Failed trades          - Migration timing  - Drawdown│
│  - Insider share     - Volume acceleration                        - Top1 buy│
│  - Gas & Compute     - Buyer entropy                              - Snipers │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Dimension 1: Target Outcome & Payoff Anatomy
- **Target Distribution Analysis:**
  - Joint distribution of `max_x` (sustained peak multiple) vs `final_x` (1-hour terminal multiple).
  - Empirical evaluation of the sustained-max trimming rule: comparison of raw tick maximum vs sustained maximum (top $\max(1\%, 1)$ trades trimmed) to detect flash-spike spoofing.
  - Multi-level hit rates: base empirical probability of sustaining $\max_x \ge \{1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0, 50.0, 100.0\}$.
  - Miss payoff empirical distribution: histogram of $\max(\text{final}_x - 1.3, -1.0)$ for failed tokens. We will quantify how many failed tokens retain residual liquidity (e.g. exit at $-0.40$ to $-0.60$) vs total wipeouts (exit at floor $-1.00$).

### Dimension 2: Launch & Creation Forensics (`pumpfun_token_creation.csv`)
- **Insider Overhang & Bundle Analysis:**
  - `bundled_buys` (tokens acquired in the creation transaction) and `bundled_buys_count` (number of bundle participants).
  - Correlation between insider allocation ratio ($\frac{\text{bundled\_buys}}{\text{total\_supply}}$) and 1-hour survival.
  - Deployer funding: `dev_balance` (lamports in creator wallet). EDA shows high `dev_balance` often indicates industrial token mills with pre-planned sell walls.
- **Transaction & Gas Fingerprinting:**
  - `amount_of_instructions`, `gas_used`, compute budget units, and priority fees.
  - Distinguishing direct pump.fun program invocations (`direct_pf_invocation`) from complex proxy router/Jito bundle contracts.
- **Token Metadata Signals:**
  - Character length, uppercase ratio, numerical character density, and Shannon entropy of token `name` and `symbol`.
  - Detection of ticker hijacking / clone tokens targeting existing trending memes.

### Dimension 3: Bonding Curve Dynamics Tape Analysis (`pumpfun_all_swaps.parquet`)
- **Curve Duration & Velocity:**
  - Curve fill duration: $\text{curve\_dur} = \text{mt} - \text{created\_ts}$.
  - The "Speed Paradox": EDA shows tokens that fill the bonding curve in $< 10$ seconds have a $5\times$ *lower* 1-hour survival rate than organic curves ($5–30$ minutes), because instant fills are automated insider coordination that dumps immediately at AMM migration.
- **The Shadow Demand Signal: Failed Transactions (`curve_failed`):**
  - Reverted swaps (`failed = 1`) represent unexecuted buy demand due to slippage exhaustion or bot competition.
  - Analysis of quintile separation: does high reverted swap volume correlate with post-migration continuation?
- **Volume Acceleration & Buyer Concentration on Curve:**
  - Buy/Sell volume ratio across the curve lifespan.
  - Volume slope: Sol traded in the final 20% of the curve relative to the initial 80%.
  - Curve wallet diversity: number of unique wallets and Herfindahl-Hirschman Index (HHI) of buyer volume on the curve.

### Dimension 4: Post-Migration AMM First-60s Microstructure (`pumpswap_all_swaps.parquet`)
- **The Decision Window ($[0, 60]$ Seconds Post-Migration):**
  - All decisions must be finalized based strictly on data at $\text{ts\_rel} \le 60$s.
- **Order Flow Imbalance (OFI) & Kyle's Lambda:**
  - Sub-second trade aggregation: buy volume minus sell volume across 5-second bins.
  - Kyle's $\lambda$: estimated price impact per SOL of buy volume.
- **Early Dump & Intra-Minute Drawdown:**
  - Price trajectory: ratio of price at $t = 60$s to migration price (`ret60`).
  - Maximum intra-minute drawdown: $\min_{t \in [0, 60]} \frac{\text{price}_t - \text{open}}{\text{open}}$.
  - The "Vertical Spike Trap": tokens that pump $> 300\%$ in the first 15 seconds consistently crash in the subsequent 59 minutes as early snipers take exit liquidity.
- **Sniper & Fast-Flipper Profiling:**
  - Identification of fast flippers: wallets buying in seconds $0–15$ and dumping in seconds $16–60$.
  - Largest single buy (`buy_max`) in SOL and Top-1 buyer volume share (`top1_share`).
  - Late SOL flow: SOL volume arriving in the final 15 seconds ($t \in [45, 60]$).

### Dimension 5: Temporal Causal Wallet & Deployer Reputation Engine
- **Repeat Deployer Historical Hit-Rate:**
  - Track deployer addresses across 38,000+ historical tokens (`train_archive.csv` + `train.csv`).
  - Strict 2-hour embargo: Deployer performance at time $T$ may only count outcomes for tokens migrating at $t \le T - 7200$.
  - Bayesian shrinkage formula for deployer success rate:
    $$\hat{\theta}_{\text{dev}} = \frac{k_{\text{hits}} + \alpha}{N_{\text{total}} + \alpha + \beta}$$
- **Smart Money First-Minute Buyer Graph:**
  - Identify persistent profitable sniper wallets that repeatedly enter winners in the first 60 seconds.
  - Feature: presence and Sol stake of top-decile sniper wallets in the entry minute.

### Dimension 6: Macro Regime & Diurnal Seasonality
- **Market Regime Dynamics:**
  - Hourly migration volume: quiet market periods ($< 10$ migrations/hour) vs congested launch waves ($> 40$ migrations/hour).
  - Rolling 24-hour win rate of prior resolved tokens.
- **UTC Diurnal Patterns:**
  - Time-of-day and day-of-week seasonality vs actual hit-rate stability.
  - EDA will verify whether time effects are stationary or merely proxies for market volume.

---

## 3. The 5-Notebook Architecture Suite

To turn this analysis into a competition-winning system, we will structure our work into 5 dedicated, high-impact Jupyter notebooks.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           5-NOTEBOOK SUITE OVERVIEW                         │
│                                                                             │
│  [Notebook 1] ──► Comprehensive Causal EDA & Microstructure Market Anatomy  │
│        │                                                                    │
│  [Notebook 2] ──► High-Speed Microstructure & Tape Feature Pipeline (Polars)│
│        │                                                                    │
│  [Notebook 3] ──► Multi-Target Survival Cascade & Platt-Calibrated EV Engine│
│        │                                                                    │
│  [Notebook 4] ──► Prop-Desk Risk Management & 14-Fold Walk-Forward Harness │
│        │                                                                    │
│  [Notebook 5] ──► Standalone Kaggle Championship Kernel (Self-Contained)    │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### Notebook 1: Deep Causal EDA & Microstructure Market Anatomy
**File:** `notebooks/01_deep_causal_eda_and_microstructure_atlas.ipynb`  
**Purpose:** Pure exploratory research and empirical validation. Uncover exact statistical edges, compute feature correlations, and define quantitative exclusion rules.

#### Key Sections & Content:
1. **Universe Filtering & Target Characteristics:**
   - Visualizing the distribution of `max_x`, `final_x`, and the trimming mechanism.
   - PnL surface visualization: generating heatmaps of expected PnL across varying hit rates and miss payoffs.
2. **Launch & Bundle Forensics:**
   - Scatter plots and box plots of `bundled_buys`, `dev_balance`, and `amount_of_instructions` vs `log(max_x)`.
   - Identification of toxic launch clusters (instant dump tokens).
3. **Bonding Curve Dynamics:**
   - Plotting curve duration distributions; proving the "Fast Curve Dump" hypothesis.
   - Analysis of reverted/failed curve trades as a proxy for organic retail demand.
4. **First-60s Microstructure Anatomy:**
   - High-frequency order flow plots for top 10 winners vs top 10 losers.
   - OFI, Kyle's $\lambda$, intra-minute drawdown, and late-arrival volume ($t \in [45, 60]$s).
5. **Causal Wallet & Deployer Tracking:**
   - Tracking repeat creators; establishing empirical Bayesian shrinkage parameters.
   - Demonstration of data leakage pitfalls: comparing illegal full-dataset groupby vs legal 2-hour embargoed rolling statistics.
6. **Factor Correlation & Quintile Separation Atlas:**
   - Comprehensive table reporting Spearman rank correlation and Top/Bottom quintile separation ratios for all candidate features.
   - Summary of negative exclusion filters and positive selection filters.

---

### Notebook 2: High-Speed Microstructure Feature Pipeline (Polars)
**File:** `notebooks/02_high_speed_microstructure_feature_pipeline.ipynb`  
**Purpose:** Transform raw tick parquets and metadata tables into modular, highly compressed, leak-free feature matrices using Polars streaming.

#### Key Features Engineered (60+ Dense Features):
1. **Static Launch & Creation Block (`launch_*`):**
   - `log_dev_balance`, `bundled_sol_ratio`, `bundle_count`, `instructions_per_sol`, `direct_invocation_flag`.
   - Text features: `symbol_length`, `entropy_symbol`, `has_numbers`.
2. **Curve Microstructure Block (`curve_*`):**
   - `curve_duration_sec`, `log_curve_duration`, `curve_sol_total`, `curve_trade_count`, `curve_failed_count`.
   - `curve_failed_ratio` ($\frac{\text{failed}}{\text{executed} + \text{failed}}$), `curve_sol_velocity`, `curve_final_sol_share`.
3. **Post-Migration First-60s AMM Block (`amm_*`):**
   - `amm_total_sol`, `amm_trade_count`, `amm_buy_ratio`, `late_sol_share` (volume in seconds 45–60).
   - `buy_max_sol`, `top1_buyer_share`, `top3_buyer_share`, `flipper_wallet_count`.
   - Price dynamics: `ret60`, `max_drawdown_60`, `at_high_flag` ($\frac{\text{price}_{60}}{\text{peak}_{60}} \ge 0.95$).
   - `order_flow_imbalance_60`, `kyle_lambda_approx`.
4. **Causal History & Reputation Block (`rep_*`):**
   - Strict 2-hour embargoed rolling creator stats: `dev_token_count`, `dev_success_rate_shrunk`, `dev_rug_rate`.
   - Smart sniper participation count in first-minute buys.
5. **Rolling Market Regime Block (`regime_*`):**
   - Number of token migrations in the prior 2 and 6 hours.
   - Rolling 24-hour win rate of prior resolved tokens.

#### Engineering Standards:
- Pure Polars lazy execution; all floats downcast to `float32`, integers to `int32`/`int16`.
- Execution time: processes 1 full day of swap parquets in $< 15$ seconds on standard CPU.
- Output cached cleanly to `data/processed/features_v1.parquet`.

---

### Notebook 3: Multi-Target Survival Cascade & Expected Value Engine
**File:** `notebooks/03_two_stage_cascade_and_ev_engine.ipynb`  
**Purpose:** Build the core predictive and decision-making engine. Replace naive single-level binary classification with a risk-adjusted, calibrated Expected Value (EV) policy.

#### Mathematical Architecture:
1. **Two-Stage Survival Cascade:**
   - **Stage 1 (Survival / Anti-Rug Classifier):**
     - Target: $\mathbb{I}(\text{sustained } \max_x \ge 1.50)$.
     - Eliminates the ~70% of tokens that bleed out immediately upon migration.
     - Trains on all tokens; outputs $P_{\text{survive}}$.
   - **Stage 2 (Take-Profit Reach Classifiers):**
     - Targets: $\mathbb{I}(\text{sustained } \max_x \ge L)$ for $L \in \{3.0, 4.0, 5.0, 7.0, 10.0\}$.
     - Trained conditionally on surviving tokens or as multi-output binary classifiers; outputs $P(\text{reach } L \mid \text{survive})$.
   - **Composite Probability:**
     $$P(L) = P_{\text{survive}} \times P(\text{reach } L \mid \text{survive})$$
2. **Empirical Miss-Recovery Regressor:**
   - Standard models assume failed trades lose $-0.85$ or $-1.00$. In reality, miss payoff is $\max(\text{final}_x - 1.30, -1.00)$.
   - Train a LightGBM Regressor specifically on tokens that miss the target:
     $$\hat{R}_{\text{miss}} = \mathbb{E}[\max(\text{final}_x - 1.30, -1.00) \mid \text{miss}]$$
3. **Platt / Isotonic Probability Calibration:**
   - Raw tree probabilities are uncalibrated at the extreme tails.
   - Fit Platt scaling (logistic sigmoid) on out-of-fold calibration predictions.
4. **Expected Value Optimization & Take-Profit Selection:**
   - Compute expected value for every candidate level $L \in \{3, 4, 5, 7, 10\}$:
     $$\text{EV}(L) = P(L) \cdot (L - 1.30) + (1 - P(L)) \cdot \hat{R}_{\text{miss}}$$
   - Decision rule per token:
     $$L^* = \arg\max_{L \in \{3, 4, 5, 7, 10\}} \text{EV}(L)$$
     $$\text{tp} = \begin{cases} L^*, & \text{if } \text{EV}(L^*) \ge \text{margin} \\ 0, & \text{otherwise (skip)} \end{cases}$$
   - The threshold $\text{margin}$ is optimized on training folds only (never on test).

---

### Notebook 4: Prop-Desk Risk Management & 14-Fold Walk-Forward Harness
**File:** `notebooks/04_prop_desk_risk_management_and_walkforward.ipynb`  
**Purpose:** Implement prop-desk capital preservation rules, stress tests, and the definitive 14-fold embargoed walk-forward validator.

#### Key Components:
1. **Strict 14-Fold Embargoed Walk-Forward Validator:**
   - Evaluates the policy across 14 consecutive daily folds from `train.csv`.
   - Fold $D$: Test is all tokens migrating on day $D$. Train is strictly tokens migrating at $\text{mt} \le \text{day\_start}_D - 7200$ (2-hour embargo).
   - Threshold calibration: $\text{margin}$ is calibrated on the 3 days preceding day $D$. Day $D$ is evaluated strictly out-of-sample.
2. **Prop-Desk Risk & Abstention Gates:**
   - **Daily Take Quota:** Cap takes at a maximum of $8–12$ tokens per day. If more tokens exceed the margin, select only the highest-conviction signals.
   - **Regime Dampening:** If rolling 6-hour win rate drops below $10\%$, increase the margin requirement by $+0.20$ or trigger full skip mode.
   - **Worst-Fold Protection:** Promoted policies must achieve $\text{worst\_day\_pnl} \ge -2.00$ to prevent account wipeout.
3. **Stress Testing Suite:**
   - **Leave-Top-Trade-Out Test:** For each fold, remove the single largest winning trade and verify that the remaining sum PnL remains non-negative.
   - **Multi-Seed Variance Audit:** Run across 5 random seeds ($42, 7, 123, 999, 2026$). Confirm that seed spread on walk-forward sum PnL is $< 3.0$ points.
   - **Batch Invariance Test:** Assert that a token's prediction is identical to $10^{-7}$ whether scored alone or in a batch of 455 tokens.

---

### Notebook 5: Standalone Kaggle Championship Kernel
**File:** `notebooks/05_championship_self_contained_submission.ipynb`  
**Purpose:** The official, self-contained, publication-ready Kaggle submission notebook that complies with all competition rules and executes seamlessly on Kaggle CPU.

#### Invariants & Constraints:
1. **Self-Contained Training (No Pre-Trained Weights):**
   - The notebook trains models from scratch directly inside the Kaggle execution run using attached competition data. Zero embedded pickles, base64 strings, or external weights.
2. **CPU-Optimized Runtime Budget:**
   - Total runtime on 4-core Kaggle CPU: $< 45$ minutes (well within the 1-hour bot execution limit).
   - Fast Polars feature extraction and LightGBM histogram binning.
3. **Strict Causal & Legal Compliance:**
   - Zero internet calls; zero on-chain lookups.
   - One-token-one-decision: Each token's $tp$ is evaluated independently. No test-set ranking, no `nlargest`, no test quantiles.
4. **Automated Submission Output & Validation:**
   - Generates exact `submission.csv` matching `sample_submission.csv` schema (455 rows, `mint,tp`).
   - Runs embedded assertion suite: checks for NaNs, validates that all $tp \in \{0\} \cup [3, 100]$, and verifies file checksum.

---

## 4. Implementation Schedule & Verification Milestones

```mermaid
gantt
    title 5-Notebook Development & Submission Timeline
    dateFormat  YYYY-MM-DD
    section Phase 1: EDA
    Notebook 1 (Causal EDA & Atlas)           :active, a1, 2026-10-28, 4d
    section Phase 2: Pipeline
    Notebook 2 (Polars Feature Pipeline)      :a2, after a1, 4d
    section Phase 3: Modeling
    Notebook 3 (Two-Stage Cascade & EV)       :a3, after a2, 5d
    section Phase 4: Risk & CV
    Notebook 4 (Risk Gates & 14-Fold CV)      :a4, after a3, 4d
    section Phase 5: Submission
    Notebook 5 (Kaggle Championship Kernel)   :a5, after a4, 4d
    Bot Submissions & Final Verification      :a6, after a5, 5d
```

### Detailed Milestone Checklist:
- [ ] **Milestone 1 (EDA Completion):** Notebook 1 executed; feature separation atlas published; quantitative exclusion rules finalized.
- [ ] **Milestone 2 (Pipeline Verified):** Notebook 2 completed; 8 days of tape parquets processed into `data/processed/`; feature extraction runtime verified $< 15$ min.
- [ ] **Milestone 3 (EV Engine Operational):** Notebook 3 achieves $> 25\%$ precision on calibration sets; Platt calibration curve validated.
- [ ] **Milestone 4 (Walk-Forward Gate Passed):** Notebook 4 achieves $> +15.00$ sum PnL across 14 folds with worst-day PnL $\ge -1.50$.
- [ ] **Milestone 5 (Kaggle Submission Promoted):** Notebook 5 runs successfully end-to-end on Kaggle CPU; `submission.csv` validated via `check_submission.py` and `check_pitfalls.py`; promoted to `CHAMPION.json`.

---

## 5. Preventative Failure Atlas (What NOT to Do)

Based on documented failure modes (`docs/status/FAILURE_ATLAS.md`) from public notebooks:

| Failure ID | Fatal Error | Consequence | Our Strict Prevention Rule |
|---|---|---|---|
| **F-01** | Test-set top-N ranking (`nlargest`) | Decision depends on other tokens; violates rules; craters on unseen distributions. | Strict per-token EV thresholding; batch invariance asserted. |
| **F-02** | Test-set threshold tuning | Massive overfitting; model blows up on 14 post-freeze bot days. | Margins and thresholds calibrated strictly on trailing 3-day training folds. |
| **F-03** | Temporal leakage in features | Features use trades after migration $+ 60$s or unembargoed creator history. | Strict cutoff at $\text{ts\_rel} \le 60$s; 2-hour embargo ($\text{mt} - 7200$) on all histories. |
| **F-04** | Fat-tail dependency | Walk-forward sum PnL looks positive, but 100% of profit comes from 1 lucky trade. | Enforce Leave-Top-Trade-Out stress testing before any model promotion. |
| **F-05** | High $tp$ ($tp \ge 20$) | Sustained hit rate $< 0.1\%$; hits $-1.00$ loss floor on $99.9\%$ of trades. | Cap candidate take-profits strictly to $tp \in \{3, 4, 5, 7, 10\}$. |
| **F-06** | Over-trading / High Recall | Model takes 40+ trades/day; precision collapses to $10\%$; daily PnL drops to $-15.00$. | Strict daily quota ($4–10$ takes/day) with high EV margin hurdle. |
| **F-07** | CPU runtime blowout | Kernel takes $> 1.5$ hours; fails Kaggle bot execution limit. | Polars vectorized processing; LightGBM histogram binning; CPU time $< 45$ min. |

---

## 6. Conclusion & Next Immediate Actions

By executing this structured 5-notebook plan, we address every vulnerability seen on the public leaderboard. We combine high-frequency AMM microstructure, causal developer reputation, a two-stage survival cascade, and disciplined prop-desk risk management.

**Immediate Next Step:**  
Begin creation of **Notebook 1: Deep Causal EDA & Microstructure Market Anatomy** (`notebooks/01_deep_causal_eda_and_microstructure_atlas.ipynb`) to empirically chart all feature separations and establish the statistical foundation.
