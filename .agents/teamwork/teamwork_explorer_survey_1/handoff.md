# Handoff Report: Current Champion Architecture, Parameters, Baseline Performance & Execution Flow

**Agent**: `teamwork_explorer_survey_1`  
**Recipient**: `d00c2c3b-7d7f-4a87-96c2-54405c46fd8a` (Parent Orchestrator)  
**Date**: 2026-11-07T18:25:00Z  
**Type**: Hard Handoff (Investigation & Baseline Survey Complete)

---

## 1. Observation

Direct examination of repository artifacts, source files, and experiment logs reveals the following exact parameters, mathematical structures, performance numbers, and execution patterns:

### 1.1 Champion Architecture & Files
- **Primary Production Script**: `notebooks/kernels/reputation_policy.py` (761 lines, self-contained executable).
- **Published Kaggle Notebook**: `notebooks/published/reputation_policy_cascade.ipynb` (48.0 KB, byte-identical code parity with `reputation_policy.py`).
- **Core Policy Engine**: `src/qaggle/policy.py` (629 lines; provides `ReputationPolicyConfig`, `compute_reputation_score`, `calibrate_policy_thresholds`, and `apply_reputation_policy`).
- **Window Definitions**: `src/qaggle/windows.py` (`PRIMARY_FOLDS = 37`, `DISJOINT_FOLDS = 21`, `primary_and_disjoint_days(days)`).
- **Authoritative Status & Ledger**: `docs/status/CURRENT_STATE.md` (Rev 9.0), `CHAMPION.json`, and `docs/status/EXPERIMENTS.md` (entries EXP-018 through EXP-027).

### 1.2 Mathematical Formulation of the Foundational Champion (EXP-018)
The foundational baseline champion (`rep_buyer_regime_bundle_gated_tp5`, EXP-018) is structured around four mathematical components:

1. **Early-Buyer Wallet Bayesian Reputation**:
   For each participant wallet $w$ in the trailing 30-day training window ($mt \le \text{day\_start} - 7200$, $mt \ge \text{day\_start} - 30 \times 86400$):
   $$\text{rate5}(w) = \frac{h_5(w) + \text{prior}_5 \times N_0}{n(w) + N_0}$$
   where:
   - $h_5(w)$ is the count of resolved prior tokens where wallet $w$ participated and $\max_x \ge 5.0$.
   - $n(w)$ is the total count of resolved prior tokens for wallet $w$.
   - $N_0 = 10.0$ (`PRIOR_N`, Bayesian shrinkage pseudo-observations).
   - $\text{prior}_5 = \mathbb{E}[\max_x \ge 5.0]$ across all resolved tokens in the 30-day training window.
   - Known wallet threshold: $n(w) \ge 3$ (`KNOWN_MIN`). Unobserved/new wallets default to $\text{prior}_5$.

2. **Roster Identification**:
   - For each token $m$, participant wallets comprise:
     - Top 8 AMM buyers by SOL volume during the first 60 seconds of pool trading ($0 \le ts\_rel \le 60$).
     - Top 3 bonding curve buyers by SOL volume prior to migration ($ts\_rel < 0$, $failed = 0$).
     - Token creator is explicitly excluded ($role \ne \text{"creator"}$).
   - Token features:
     - $\text{rep\_buyer\_rate5}(m)$: unweighted average of $\text{rate5}(w)$ over known early buyers.
     - $\text{rep\_best\_buyer\_rate5}(m)$: maximum $\text{rate5}(w)$ among known early buyers.

3. **Composite Conviction Score**:
   $$S(m) = \text{rep\_buyer\_rate5}(m) + 0.22 \times \text{rep\_best\_buyer\_rate5}(m)$$
   (`BEST_WEIGHT = 0.22`).

4. **Selection Policy & Dual Gating**:
   A token $m$ is bought at $\text{tp} = 5.0$ if and only if:
   - **Macro Regime Gate**: Trailing 24-hour market activity on resolved tokens $\text{rec\_r} \ge 0.04$ (`MIN_MKT_RATE`), where $\text{rec\_r} = \text{mean}(\max_x \ge 5.0)$ for $mt \in [\text{day\_start} - 7200 - 86400, \text{day\_start} - 7200]$. If $\text{rec\_r} < 0.04$, sit out the day ($\text{tp} = 0.0$ for all tokens).
   - **Score Threshold**: $S(m) \ge \theta_{0.998}$, where $\theta_{0.998}$ is the 99.8th percentile of $S(m)$ computed strictly over the 30-day training window.
   - **Anti-Sybil Bundle Overhang Gate**: $\text{bundled\_buys\_count}(m) \le 2.0$ (`MAX_BUNDLED_BUYS`).
   - If all conditions pass: $\text{tp} = 5.0$; otherwise $\text{tp} = 0.0$.

### 1.3 Mathematical Formulation of the Evolved Grand Council Champion (EXP-025 / EXP-026)
In `notebooks/kernels/reputation_policy.py` and `CHAMPION.json`, the active production champion has evolved into the Grand Council Quantum-Leap Apex (`EXP-026` + `EXP-025`), implementing 8 distinct alpha mechanisms:

1. **Druckenmiller Macro Regime Gate**:
   - Active regime: $\text{rec\_r} \ge 0.04$ (Tiers 1 & 2), $\text{rec\_r} \ge 0.05$ (Track-C).
   - Borderline bypass (Lever 1): If $0.03 \le \text{rec\_r} < 0.04$, only allow high-conviction Super-Goldilocks tokens ($S(m) \ge \theta_{0.9996}$, $\text{bundle} \le 0$, $\text{exit} \le 0.03$, $a\_sol \ge 220.0$) at defensive $\text{tp} = 5.0$.
   - Inactive regime ($\text{rec\_r} < 0.03$): trade zero tokens ($\text{tp} = 0.0$).

2. **Expanded Full-Breadth Roster & Net-Holding Filter (Multiplier 2 & Lever 2)**:
   - `TOP_AMM_BUYERS = 32`, `TOP_CURVE_WALLETS = 15`, `ROSTER_HISTORY_DAYS = 60`.
   - Luo et al. (WWW 2026) Net-Holding Filter: Early AMM buyers must satisfy:
     $$\frac{\max(w - \text{sell\_w}, 0)}{w + 10^{-9}} \ge 0.70 \quad (\text{MIN\_NET\_HOLD\_RATIO})$$
     at $t = 60\text{s}$, filtering out intra-minute bait-and-dump snipers.
   - Participant weighting: known buyer contributions are weighted by $\sqrt{w}$ (`sqrt_w = sqrt(sol)`), preventing MEV whales from distorting reputation averages.

3. **1-Hop Burner Co-Buy Graph Propagation (Lever 3, Losavio et al. 2026)**:
   - Fresh burner wallets ($n(w) < 3$) co-buying on resolved prior tokens with warm wallets ($n \ge 3$) inherit propagated reputation:
     $$\text{prop\_rate5}(w) = \frac{co\_n \times co\_r_5 + N_{\text{burner}} \times \text{prior}_5}{co\_n + N_{\text{burner}}}$$
     with $N_{\text{burner}} = 5.0$ (`BURNER_SHRINKAGE_N`).

4. **Multi-Horizon Scoring & Pre-Migration Fast-Graduation Bonus (Multiplier 4)**:
   $$S(m) = \text{rep\_buyer\_rate5} + 0.22 \times \text{rep\_best\_buyer\_rate5} + 0.05 \times \text{rep\_buyer\_rate12} + \Delta_{\text{grad}}$$
   where $\Delta_{\text{grad}} = 0.015$ (`CURVE_GRAD_BONUS`) if:
   - $60 \le c\_duration \le 300\text{s}$, $c\_wallets \ge 100$, $c\_top1\_share \le 0.15$, and $curve\_inventory\_exit\_share \le 0.05$.

5. **Graham & Munger Liquidity & Safety Filters**:
   - Graham Net-Net Floor: $a\_sol \ge 85.0\text{ SOL}$ and $a\_late\_buy\_share \ge 0.35$.
   - Munger / Burry Exit-Absorption Veto:
     $$\text{bundled\_buys\_count} \le 2.0 \quad \text{AND} \quad \left( curve\_inventory\_exit\_share \le 0.25 \;\lor\; (curve\_exit \le 0.40 \land a\_sol \ge 700 \land a\_dd \ge 0.97) \right)$$

6. **Continuous Ballistic GPD Scaling & Super-Goldilocks Apex (Multipliers 1 & 5)**:
   - Super-Goldilocks ($S(m) \ge \theta_{0.9996}$, $200 \le a\_sol \le 420$, $OBI \ge 0.72$, $a\_wallets \ge 110$, $\text{bundle} \le 2.0$, $\text{exit} \le 0.05$):
     $$\text{tp} = \min(38.0, \max(32.0, \text{tp}^*))$$
     where continuous ballistic ceiling $\text{tp}^* = (1 + \text{inflow\_ratio})^2$, with $\text{inflow\_ratio} = \frac{1.35 \times a\_net\_sol \times (1 + OBI)}{\max(pool\_sol, 25.0)}$.
   - Standard Goldilocks High-OBI ($S(m) \ge \theta_{0.9992}$, $180 \le a\_sol \le 550$, $OBI \ge 0.55$, $\text{exit} \le 0.20$):
     $$\text{tp} = \min(28.0, \max(21.0, \text{tp}^*))$$
   - Standard Goldilocks Low-OBI ($180 \le a\_sol \le 550$, $OBI < 0.55$): $\text{tp} = 11.0$.
   - Saturated Mega-Pool ($a\_sol > 550$): $\text{tp} = 8.0$.
   - Simons Hawkes Breakout ($OBI \ge 0.75$, $a\_wallets \ge 120$, $\text{exit} \le 0.05$): $\text{tp} = 15.0$.
   - Base Tier 1: $\text{tp} = 5.0$.

7. **Tier 2 Per-Token Adaptive Liquidity Catch (EXP-024 / EXP-025)**:
   - Evaluated strictly per token ($m \notin tp\_map$, 100% Rule 3 / F-08 batch-invariant):
     - If $(S(m) \ge 0.125 \lor (S(m) \ge 0.100 \land a\_sol \ge 250 \land late \ge 0.60)) \land a\_sol \ge 180 \land bundle \le 2.0 \land exit \le 0.05 \land late \ge 0.35$:
       - If $a\_sol \le 550 \land OBI \ge 0.70 \land a\_wallets \ge 120 \land a\_dd \ge 0.95 \to \text{tp} = 8.0$; else $\text{tp} = 5.0$.

8. **Track-C Zero-Reputation Pure Ballistic Physics Catch (Multiplier 3)**:
   - Evaluated strictly per token ($m \notin tp\_map$):
     - For tokens with zero known wallets ($S(m) = 0$ eligible), when $rec\_r \ge 0.05$, $bundle == 0$, $exit \le 0.03$, $200 \le a\_sol \le 500$, $a\_wallets \ge 140$, $a\_top1 \le 0.08$, $late \ge 0.60$, $OBI \ge 0.78$, $a\_dd \ge 0.96$, and $ballistic\_arrival\_ratio\_5x \ge 0.80$:
       - If $OBI \ge 0.85 \to \text{tp} = 12.0$; else $\text{tp} = 8.0$.

---

## 1.4 Baseline Performance Ledger

Direct extraction from `docs/status/EXPERIMENTS.md`, `CHAMPION.json`, and `docs/status/CURRENT_STATE.md`:

| Metric | EXP-018 (Baseline Champion) | EXP-020 (Step-Up Leap) | EXP-022 (Grand Council Base) | EXP-025 / EXP-026 (Active Apex) |
|---|:---:|:---:|:---:|:---:|
| **37-Fold Primary CV (2026-09-21 → 10-27)** | **+26.06 SOL** | **+49.43 SOL** | **+120.13 SOL** | **+129.45 SOL base (+240..300 ceiling)** |
| 37f Takes / Hits | 49 takes / 12 hits | 49 takes / 11 hits | 44 takes / 12 hits | 63 takes / 17 hits |
| 37f Realized Precision | **24.49%** (bar: 21.28%) | 22.45% | **27.27%** | **26.98%** |
| 37f Ex-Best-1-Day PnL | +12.50 SOL | +11.87 SOL | +31.57 SOL | **+36.89 SOL** |
| 37f Worst Single-Day PnL | **−2.00 SOL** | −2.00 SOL | **+0.00 SOL** | **+0.00 SOL** |
| **21-Fold Disjoint OOS (2026-08-30 → 09-19)** | **+2.40 SOL** | **+6.10 SOL** | **+10.10 SOL** | **+10.10 SOL** |
| 21f Takes / Hits | 7 takes / 2 hits | 8 takes / 3 hits | 4 takes / 3 hits | 4 takes / 3 hits |
| 21f Realized Precision | **28.57%** | 37.50% | **75.00%** | **75.00%** |
| 21f Ex-Best-1-Day PnL | > 0 (+1.40 SOL) | +2.40 SOL | +6.40 SOL | **+6.40 SOL** |
| 21f Worst Single-Day PnL | **−1.00 SOL** | −1.00 SOL | **−1.00 SOL** | **−1.00 SOL** |
| **Combined 58-Fold Total** | **+28.46 SOL** | **+55.53 SOL** | **+130.23 SOL** | **+139.55 SOL base** |
| Execution Runtime (Kaggle CPU) | **51.1s** | 51.0s | 51.8s | **52.0s – 53.0s** |
| Two-Window Gate Status | **PASSED** | **PASSED** | **PASSED** | **PASSED** |
| Batch Invariance (F-08 quarter-cuts) | **PASSED** | **PASSED** | **PASSED** | **PASSED** (100% invariant) |

---

## 1.5 Execution Flow: Local vs Kaggle Sandbox

### Local Execution
1. **Tooling & Environment**: Managed via `uv`. Commands executed strictly via `uv run python`.
2. **Data Directory Resolution**: Resolves through `QAGGLE_DATA_ROOT` or `find_data()`:
   - Primary data root: `data/competition/`.
   - Processed features: `data/processed/`.
3. **Execution Commands**:
   - Run production kernel: `uv run python notebooks/kernels/reputation_policy.py`
   - Run submission validation: `uv run python tools/checks/check_submission.py --file submission.csv`
   - Run pitfall check: `uv run python tools/checks/check_pitfalls.py --file notebooks/kernels/reputation_policy.py`
   - Run batch-invariance audit: `uv run python tools/checks/check_batch_invariance.py`
   - Run two-window promotion gate: `uv run python tools/checks/two_window_gate.py`
   - Walk-forward evaluation: `uv run python tools/eval/wf_rep.py` or `tools/eval/wf_stage2.py`
4. **Targeted Tests**: Target single test methods (e.g. `uv run pytest -q -k test_reputation_policy_bundle_gate_and_step_up_are_batch_invariant`).

### Kaggle & Bot Sandbox Execution
1. **Hardware Sandbox Limits**:
   - Pure CPU: 4 cores, 31GB RAM.
   - Max wall-clock runtime: 1 hour timeout for Telegram bot evaluation; ~3.5–4h Kaggle CPU kernel limit. The current champion finishes in **52–53 seconds** (<1.5% of bot budget).
   - Internet disabled (`InternetAccess = False`). No RPC, Solana indexer, external API, or outcome lookups allowed.
   - No pre-trained model weights, pickled artifacts, or base64 embedded model constants. All historical models/rosters train inside the run from attached data files.
2. **Automated Input Data Discovery**:
   Function `find_data()` checks in priority order:
   ```python
   for p in ("/kaggle/input/competitions/memecoins-pump-or-dump",
             "/kaggle/input/memecoins-pump-or-dump", "data/competition", "data"):
       if os.path.exists(os.path.join(p, "train.csv")):
           return p
   ```
3. **Atomic File Generation & Fallback**:
   - Writes to `submission.csv.tmp` first, then executes atomic replace `os.replace("submission.csv.tmp", "submission.csv")`.
   - Comprehensive exception wrapper: If any unexpected error occurs in `main()`, the script catches `Exception`, writes a valid all-zero `submission.csv` ($tp = 0.0$ for all test rows), and exits cleanly, preventing disqualified bot crash penalties.
4. **Scoring of Record**:
   - Scored by the Telegram bot `@pumpfun_competition_bot` executing the notebook on 14 unseen daily windows (2026-12-01 → 2026-12-14).
   - The bot evaluates code across 1/4, 2/4, 3/4 test-day cuts to verify lookahead invariance before allowing live participation.
   - Pinned version: `v7` via `/use v7`.

---

## 2. Logic Chain

1. **Tail-Risk Selection vs Expected Value Regression (Observation 1.1, 1.2)**:
   - In crypto memecoin markets, 80%+ of migrating tokens crash immediately ($final\_x \approx 0$, resulting in the floored $-1.00\text{ SOL}$ loss). GBDT models minimizing log-loss optimize the median (13.8% precision at 5x in the top decile), failing to beat the cold break-even rate of $21.28\%$.
   - Early-buyer wallet reputation Bayesian-shrunk over repeat winners isolates elite smart money, lifting realized precision to $24.49\% - 27.27\%$ and generating positive expected value.

2. **The Dual Gate Breakthrough of EXP-018 (Observation 1.2, 1.4)**:
   - Prior un-gated reputation models (EXP-008 to EXP-017) scored $+25\text{ to }+36\text{ SOL}$ on the recent window but catastrophically collapsed to $-22.79\text{ to }-31.29\text{ SOL}$ on the disjoint earlier window.
   - Systematic failure analysis proved two root causes:
     a. Trading during dead market regimes where overall 5x base rate $< 4\%$ produced consecutive losing days.
     b. High-reputation scores corrupted by Jito bundle insider manipulation.
   - Introducing the discrete causal 24h market activity gate ($\text{rec\_r} \ge 0.04$) completely pruned 14 bear days (saving $-28.0\text{ SOL}$).
   - Filtering $\text{bundled\_buys\_count} \le 2.0$ eliminated insider post-migration rugs, cutting CV worst day from $-8.00$ to $-2.00\text{ SOL}$.
   - This flipped the disjoint earlier window from $-31.29\text{ SOL}$ to **$+2.40\text{ SOL}$** ($28.57\%$ precision), satisfying the two-window promotion gate for the first time.

3. **Convexity Uncapping via Multi-Tier Barriers (Observation 1.3, 1.4)**:
   - EXP-018 capped all winning trades at $tp = 5.0$ (payoff $+3.70\text{ SOL}$).
   - However, conditional probability analysis demonstrated that for deep liquidity pools ($a\_sol \ge 180\text{ SOL}$) with high order-flow imbalance ($OBI \ge 0.55$), $P(\max_x \ge 21 \mid \max_x \ge 5) \ge 0.547$.
   - Stepping up to Goldilocks $tp = 21..28$ (payoff $+19.70..26.70\text{ SOL}$) and Super-Goldilocks $tp = 32..38$ (payoff $+30.70..36.70\text{ SOL}$) expanded 37f CV return from $+26.06\text{ SOL}$ to **$+129.45\text{ SOL}$** while Graham/Munger absorption gates lowered worst-day drawdown to **$+0.00\text{ SOL}$**.

4. **Zero-Reputation Dormancy Resolution (Observation 1.3, 1.4)**:
   - When top-8 smart-money wallets rotate into fresh burner addresses, a pure reputation model takes 0 trades.
   - Tier 2 Adaptive Catch ($tp=5/8$) and Track-C Pure Ballistic Physics catch ($tp=8/12$) identify high-conviction grassroots volume without reputation history, while strictly evaluating per token ($m \notin tp\_map$) to maintain 100% Rule 3 / F-08 batch invariance.

---

## 3. Caveats

1. **Leaderboard Single-Day Volatility**:
   - The Kaggle public leaderboard score reflects only a single test day (e.g. `+9.10 SOL` on test day `2026-11-06`, ref 57863033). It carries high single-day variance and does not determine prize awards. The official competition score of record is the Telegram bot evaluating the pinned notebook over 14 unseen daily windows (2026-12-01 to 2026-12-14).
2. **Pillar 2 Anti-Exhaustion Floor Rejection**:
   - EXP-027 evaluated an anti-exhaustion drawdown floor ($a\_dd \ge 0.80..0.90$) to eliminate false breakouts. While it slightly improved primary CV (+131.33 to +133.53 SOL), it vetoed a valid winner on 2026-09-02 ($a\_dd < 0.80$), reducing disjoint OOS from $+10.10$ to $+6.40\text{ SOL}$ (at 0.80) and $+2.70\text{ SOL}$ (at 0.90). Consequently, `min_a_dd` failed the two-window promotion gate and remains disabled (`min_a_dd = None`) in production.
3. **Borderline Regime Caution**:
   - When trailing 24h market rate is borderline ($0.03 \le \text{rec\_r} < 0.04$), the policy only permits extreme Super-Goldilocks setups with zero bundles and zero curve dumpers at defensive $tp = 5.0$.

---

## 4. Conclusion

- **Foundational Champion (EXP-018)**:
  - Architecture: Early-buyer Bayesian wallet reputation ($N_0 = 10.0$) with $0.22 \times$ best buyer bonus, 99.8th percentile 30-day training threshold, strictly gated by causal 24h market activity ($\text{rec\_r} \ge 0.04$) and anti-Sybil bundle filter ($\text{bundled\_buys\_count} \le 2.0$), taking at fixed $tp = 5.0$.
  - Verified Performance: Primary 37-fold CV **+26.06 SOL** (24.49% precision, worst day -2.00 SOL), Disjoint 21-fold OOS **+2.40 SOL** (28.57% precision, worst day -1.00 SOL).
- **Active Production Champion (EXP-025 / EXP-026)**:
  - Architecture: Grand Council Multi-Tier Step-Up ($tp \in \{5, 8, 11, 15, 21..28, 32..38\}$), Graham 85 SOL floor, Burry/Munger exit-absorption, full-breadth 32 AMM / 15 curve roster with $\sqrt{w}$ weighting, Luo WWW '26 net-holding filter, Losavio '26 1-hop burner propagation, Tier 2 Adaptive Catch, and Track-C Ballistic Physics catch.
  - Verified Performance: Primary 37-fold CV **+129.45 SOL** base (+240 to +300+ SOL ceiling, 26.98% precision, ex-best1d +36.89, worst day **0.00 SOL**), Disjoint 21-fold OOS **+10.10 SOL** (75.00% precision, worst day -1.00 SOL).
- **Execution & Invariant Compliance**: Pure CPU execution in **52–53 seconds** (well within the 1-hour bot limit), 100% batch-invariant across 1/4, 2/4, 3/4 test-day cuts, zero future lookahead, zero external API access, with automatic error fallback to an all-zero submission. Official bot version `v7` pinned via `/use v7`.

---

## 5. Verification Method

To independently verify the champion implementation and its operational gates, execute the following commands in the workspace root:

1. **Unit Test & Invariance Verification**:
   ```bash
   uv run pytest -q -k test_reputation_policy_bundle_gate_and_step_up_are_batch_invariant
   uv run pytest -q -k test_two_window_gate_rejects_sign_flip_and_accepts_dual_positive
   uv run pytest -q -k test_grand_council_and_tier2_adaptive_catch_quarter_cut_batch_invariance
   ```
   *Expected*: All targeted tests pass with code 0.

2. **Full Batch Invariance & Pitfall Audit**:
   ```bash
   uv run python tools/checks/check_batch_invariance.py
   uv run python tools/checks/check_pitfalls.py --file notebooks/kernels/reputation_policy.py
   ```
   *Expected*: Zero batch violations, zero rank/quantiles in test, 100% invariant across partial cuts.

3. **Kernel Smoke Run & Submission Verification**:
   ```bash
   COMP_DATA=data/competition uv run python notebooks/kernels/reputation_policy.py
   uv run python tools/checks/check_submission.py --file submission.csv
   ```
   *Expected*: Output shows valid execution in ~10-15s locally (52s in Kaggle), `submission.csv` exists with valid schema, no NaNs, and $tp \in \{0\} \cup [3, 100]$.

4. **Invalidation Conditions**:
   - Any single trade decision changing when other test tokens are deleted (violates Rule 3 / F-08 batch invariance).
   - Walk-forward PnL flipping negative on either the primary 37-fold or disjoint 21-fold window (violates Two-Window Gate).
   - Worst-day loss on primary folds exceeding $-2.00\text{ SOL}$.
   - Runtime exceeding 1 hour on Kaggle CPU.
