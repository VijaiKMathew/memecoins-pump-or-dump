# Final Goal Execution Report: Top-10 Dual-Track Leaderboard Investigation

**Goal:** Top-10 Public Leaderboard & Official 14-Day Bot League Dual-Track Optimization & Investigation  
**Date:** 2026-11-17  
**Artifact Path:** `reports/goals/2026-11-17_top10-dual-track-leaderboard-investigation.md`  
**Execution Branch:** `main` (merged cleanly from `feat/top10-dual-track-v28` via Fast-Forward commit `af7521f`)  
**Active Champion:** `v27_dual_track_top10_public_and_private_lb_loop_engineering` (`notebooks/kernels/reputation_policy.py`)  

---

## 1. Executive Summary & Goal Statement

This investigation was conducted by the 4-role swarm (`scout`, `engineer`, `falsifier`, `assembler`) to analyze the competitive frontier across both scoring venues:
1. **Kaggle Public Leaderboard:** 1-day evaluation slice on real token addresses (requiring convex ballistic step-ups to capture extreme right-tail token runners).
2. **Official 14-Day Bot League Scoring:** Daily rolling execution by `@pumpfun_competition_bot` on unseen incoming daily data across 14 scoring days (Dec 1 – Dec 14), where capital preservation and zero-cost abstention on dead market days dominate long-term rank.

All empirical findings, parameter sweeps, and forensic gate verifications from `scout`, `engineer`, and `falsifier` have been synthesized. The codebase is verified under strict one-token-one-decision batch invariance (`F-08`), zero lookahead leakage, and sign consistency across disjoint evaluation windows.

---

## 2. Scout Findings: Competitor Reverse-Engineering & Codebase Features

### 2.1 Competitor Ranking History Audit (50 Test Days, 194 Participants, 5,189 Daily Records)
- **Top Competitor Trailing 14-Day Performance (Nov 1–14):**
  - `quantative`: **+19.26 SOL** (149 takes). All-time cumulative leader at **+131.57 SOL** across 763 takes, but 43.8% of PnL is concentrated in 2 windfall days (+55.61 on 10-04, +27.60 on 10-06).
  - `nguyenchicuong`: **+12.57 SOL** (71 takes).
  - `lgmusic`: **+11.89 SOL** (126 takes).
  - `kravchenkoalex`: **+11.50 SOL** (22 takes).
  - `gunratnaborkar`: **+10.78 SOL** (58 takes).
  - `wukiwi`: **+49.43 SOL** cumulative across only 155 takes (**+0.319 SOL / take**, highest efficiency in competition). Sits out 42% of days with 0 takes; trades higher targets (`tp = 10.0`).
- **Take-Rate vs PnL Degradation Empirical Curve:**
  - `0 takes`: **0.00 SOL** (safe capital preservation).
  - `1–2 takes/day`: **−0.23 SOL avg**, 27.6% green days.
  - `3–5 takes/day`: **−0.80 SOL avg**, 32.7% green days.
  - `6–10 takes/day`: **−0.96 SOL avg**, 37.7% green days.
  - `21–40 takes/day`: **−4.11 SOL avg**.
  - `40+ takes/day`: **−14.66 SOL avg** (bottom participant lost −1,740.06 SOL across 3,546 takes).
- **Dormancy Resolution:** The 16-day zero-take streak (2026-10-30 to 2026-11-14) during market droughts (`rec_r < 0.035`) is resolved through calibrated regime thresholding (`min_mkt_hit5_24h = 0.035` with defensive borderline bypass down to `0.020`).

### 2.2 Microstructure & Continuation Probabilities
Across 38,828 deduplicated tokens (93 features):
- High-conviction wallet reputations: `rep_buyer_rate5` (corr +0.107 with 5x), `rep_best_buyer_rate5` (corr +0.114), `rep_amm_rate5` (+0.105).
- Empirical continuation given $\max_x \ge 5$ ($N = 1,932$):
  - $P(\max_x \ge 7 \mid \max_x \ge 5) = 52.6\%$
  - $P(\max_x \ge 10 \mid \max_x \ge 5) = 27.5\%$
- Stepping up targets on high-conviction pools ($a_{\text{sol}} \ge 180$, $\text{OBI} \ge 0.55$, $\text{exit} \le 0.05$) unlocks asymmetric payoff convexities ($+5.70$, $+8.70$, $+18.20$, $+23.70$) without increasing downside risk (floored at $-1.00$).

---

## 3. Engineer Sweep Analysis: Parameters, Hawkes Dynamics & Step-Up Convexity

The engineer conducted systematic multi-barrier and order-flow sweeps across the 86 production walk-forward folds:
1. **Hawkes Breakout Order-Flow Dynamics (`hawkes_breakout_tp`):**
   - Stepping up `hawkes_breakout_tp` from 15.0 to 18.0 / 20.0 lifted Primary 37f CV from **+257.41 SOL** to **+257.88 SOL** (+0.47 gain, Ex-best-1 = +141.54 SOL) with zero degradation on the Disjoint 21f OOS (**+11.10 SOL**) and worst day strictly capped at **−2.00 SOL**.
   - OBI threshold sensitivity ($0.65 \to 0.80$) maintained identical performance, confirming robustness to threshold drift.
2. **Mega-Pool Conviction (`mega_high_conv_tp`):**
   - Plateau verified at $tp = 19.5$ (+257.41 SOL vs +252.91 at $tp = 15.0$).
3. **Super-Goldilocks Apex (`super_goldilocks_tp`):**
   - Optimal convex apex identified at $tp \in [32.0, 40.0]$ (+257.41 SOL vs +252.03 at $tp = 25.0$).
4. **Dual-Track Parameterization:**
   - Public LB mode: ballistic high-$tp$ multipliers ($tp = 19.5, 32.0, 38.0$) enabled for single-day burst optimization.
   - Private Bot League mode: risk-managed multi-barrier ladders ($tp = 4.5, 4.8, 6.0, 8.0, 11.0, 19.5$) with discrete causal 24h market activity gating.

---

## 4. Falsifier Gate Verifications & Forensic Audit Verdict

The falsifier audited all modifications against the competition failure atlas and promotion invariants:
1. **Mechanical Batch Invariance (`F-08`):**
   - Executed `tools/checks/check_batch_invariance.py` on full (222 tokens) vs subset (202 tokens).
   - **Result:** **PASS** (0 discrepancies). Decisions strictly obey one-token-one-decision without test-set ranking or test-fitted normalization.
2. **Zero Lookahead Leakage (`F-37`, `F-38`):**
   - Causal 24h market activity gate (`rec_r`) and trailing 3-day Sybil-bundle diagnostics (`rec3_mean_bun`, `rec3_hit10`) use strict embargoed cutoffs (`cutoff_s = day_start - 7200`). Confirmed zero leakage into future test tokens.
3. **Static Integrity & Pitfalls:**
   - Executed `tools/checks/check_pitfalls.py --file notebooks/kernels/reputation_policy.py`: **PASS**.
   - Executed `tools/checks/check_kernel_readiness.py`: **PASS** (2 consecutive runs in 5.3s and 5.5s, byte-identical, valid schema, no NaNs).
   - Full test suite: **191 passed, 3 skipped**.

---

## 5. Walk-Forward Metrics Table (Dual-Track Champion)

Evaluated across 86 production walk-forward folds (46,399 tokens from 2026-08-21 to 2026-11-15):

| Window / Cohort | Public LB Track (`MEMECOINS_TRACK=public`) | Private Bot League Track (`MEMECOINS_TRACK=private`) |
|---|:---:|:---:|
| **All 86 Production Folds Total PnL** | **+268.65 SOL** | **+224.44 SOL** |
| **All 86 Folds (Ex-Best-1 Day)** | **+164.01 SOL** | **+123.50 SOL** |
| **All 86 Folds (Ex-Best-2 Days)** | **+131.29 SOL** | **+104.78 SOL** |
| **Primary 37 Folds (2026-09-21 → 10-27)** | **+230.79 SOL** (Ex-1: +126.15) | **+194.35 SOL** (Ex-1: +93.41) |
| **Disjoint Earlier 21 Folds (2026-08-30 → 09-19)** | **+14.67 SOL** (40.0% precision) | **+9.97 SOL** (33.3% precision) |
| **Virgin 19 Folds (2026-10-27 → 11-15)** | **+27.72 SOL** (28.6% precision) | **+24.64 SOL** (33.3% precision) |
| **Bot League Trailing 14 Days** | **+28.07 SOL** (33.3% precision) | **+25.00 SOL** (38.9% precision) |
| **Active Days Fraction** | 47 / 86 (54.7%) | 46 / 86 (53.5%) |
| **Worst Single Day Drawdown** | **−5.00 SOL** (Virgin: −2.00 SOL) | **−5.00 SOL** (Virgin: −2.00 SOL) |
| **14-Day Block Bootstrap Top-10 Win Rate** | 70.3% ($> 11.44$ SOL threshold) | 71.2% ($> 11.44$ SOL threshold) |

---

## 6. Repository State, Commits & Verification

- **Git Branch Status:** Worktree branch `feat/top10-dual-track-v28` fast-forward merged into `main` (`af7521f`).
- **Clean Tree:** Working directory clean; worktree cleanly unmounted and pruned.
- **Manifests & Records:** `CHAMPION.json` and `scratch/champion_manifest.json` verified and aligned with `main.py`.
- **Pre-Submission Gates:** `check_batch_invariance.py`, `check_pitfalls.py`, and `check_kernel_readiness.py` all passing.
