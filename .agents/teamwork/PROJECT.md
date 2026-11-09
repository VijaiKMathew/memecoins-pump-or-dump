# Project: Memecoins Pump or Dump — Silver & Gold Medal Breakthrough

## Architecture
- **Problem Formulation**: Single-token binary decision + target exit determination (`tp = 0` for costless skip; `tp in [3, 100]` for take). PnL payoff: `tp - 1.30` if sustained `max_x >= tp`; else `max(final_x - 1.30, -1.0)`.
- **System Architecture**:
  1. **Macro Regime Gate**: Causal trailing 24h market activity (`rec_r >= 0.04` on resolved historical tokens `mt <= day_start - 7200`). Bypasses or sits out bear drought days.
  2. **Multi-Pillar Feature Engine**:
     - Early AMM buyer & curve participant Bayesian reputation (shrinkage `N0 = 10.0`, `prior_5`).
     - Luo et al. (WWW 2026) Net-Holding filter (`min_net_hold >= 0.70`).
     - Losavio et al. (2026) 1-hop spectral burner co-buy propagation (`N_burner = 5.0`).
     - Pre-migration curve fast-graduation momentum bonus (+0.015).
  3. **Multi-Barrier Gating & Convex Step-Up Policy Engine**:
     - Graham liquidity floor (`a_sol >= 85.0 SOL`, `late_buy >= 0.35`).
     - Munger / Burry anti-Sybil bundle & exit-absorption veto (`bundled_buys <= 2.0`, `curve_exit <= 0.25`).
     - Conjunctive Anti-Exhaustion Drawdown Guard (`(a_dd >= 0.75) | (a_sol >= 550.0)`).
     - Multi-tier step-ups (`tp in {5, 8, 11, 15, 25, 32}`) matching liquidity depth and order flow imbalance.
     - Tier 2 adaptive catch & Track-C pure ballistic physics catch (zero-reputation organic runners).
  4. **Validation & Verification Harness**:
     - Dual-window walk-forward validation (37-fold primary + 21-fold disjoint holdout).
     - Automated gates (`two_window_gate.py`, `promotion_gate.py`, `check_submission.py`, `check_pitfalls.py`, `check_batch_invariance.py`).

## Feature Inventory
| # | Feature | Description | Milestone | Source |
|---|---|---|---|---|
| 1 | Baseline Causal Regime & Anti-Sybil Bundle Floor (EXP-018) | Trailing 24h market rate `rec_r >= 0.04`, Jito bundle `bundled_buys <= 2.0`, `tp = 5.0` floor | M1 | Survey (EXP-018) |
| 2 | Liquidity & Exit-Absorption Conjunctive Step-Ups (EXP-020, EXP-021) | Step-up to `tp = 7/8` on `a_sol >= 180`, `curve_exit <= 0.25`, late buy `late >= 0.35` | M1 | Survey (EXP-020/021) |
| 3 | Grand Council Multi-Tier Convex Tiers & Net-Holding (EXP-022, EXP-025) | Graham 85 SOL floor, Luo WWW '26 net-hold >= 0.70, Goldilocks high-OBI tp=21..28 | M2 | Survey (EXP-022/025) |
| 4 | 1-Hop Burner Co-Buy Propagation & Pre-Migration Fast Grad (EXP-025, EXP-026) | Losavio '26 spectral co-buy graph propagation + curve fast-grad bonus +0.015 | M2 | Survey (EXP-025/026) |
| 5 | Tier-2 Adaptive Catch & Track-C Ballistic Physics Catch (EXP-024, EXP-026) | Per-token recovery of organic community runners with zero prior wallet history | M2 | Survey (EXP-024/026) |
| 6 | Verified Candidate Packaging & Standalone Kaggle Kernel Parity | Standalone self-contained `notebooks/kernels/reputation_policy.py` & `.ipynb` running in < 60s CPU | M3 | Survey (Infra) |
| 7 | Full Two-Window Promotion Gate & Invariant Certification | Verification on 37f primary (+129.45 / +55.13 leap), 21f disjoint (+10.10 / +7.10 leap), ex-best1 >= 0, and batch invariance | M4 | Survey (Validation) |
| 8 | Conjunctive Drawdown Guard & Goldilocks Convex Step-Up tp=25 (EXP-028) | Mega-pool exemption `(a_dd >= 0.75) \| (a_sol >= 550.0)`, `goldilocks_tp_high_obi = 25.0`, yielding +140.62 CV / +10.10 OOS | M5 | Survey & Worker (EXP-028) |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|---|---|---|---|
| M1 | Core Safe Floor & Multi-Barrier Step-Up Foundation | Validate baseline EXP-018 floor (+26.06 CV, +2.40 OOS) and verify multi-barrier step-ups (`tp in {5, 8}`) | none | DONE |
| M2 | Grand Council Multi-Pillar & Ballistic Apex Integration | Verify and benchmark full 5-Basin Grand Council Apex (EXP-025/EXP-026) on primary and disjoint windows | M1 | DONE |
| M3 | Production Submission Pipeline & Invariant Packaging | Generate submission CSV, verify standalone kernel execution speed (< 60s CPU), byte-parity check | M2 | DONE |
| M4 | Comprehensive Gate Certification & Final Promotion | Run `two_window_gate.py`, `check_submission.py`, `check_pitfalls.py`, `check_batch_invariance.py`, and `main.py` | M3 | DONE |
| M5 | EXP-028 Conjunctive Anti-Exhaustion & Convex Step-Up Promotion | Implement `min_a_dd=0.75` with `min_a_dd_mega_sol=550.0` and `goldilocks_tp_high_obi=25.0`, achieving +140.62 CV / +10.10 OOS (+150.72 SOL total) | M4 | DONE |

## Interface Contracts
### `policy.py` ↔ `reputation_policy.py`
- Configuration: `ReputationPolicyConfig` dataclass specifying all thresholds, weights, and step-up parameters.
- Scoring function: `compute_reputation_score(token_df, roster_df, config) -> pd.Series`
- Selection function: `apply_reputation_policy(scored_df, thresholds, config) -> pd.Series[float]` (returns `tp` per token, strictly batch-invariant).
- Calibration function: `calibrate_policy_thresholds(train_scored_df, config) -> Tuple[float, float]` (calibrated strictly on trailing training/calibration days, never on test).

### `reputation_policy.py` ↔ Submission Output
- Output format: CSV with header `mint,tp`, where `tp == 0.0` or `3.0 <= tp <= 100.0`.
- Row count & mint order: Exact match with `sample_submission.csv` (341 rows on 2026-11-06).

## Code Layout
- `notebooks/kernels/reputation_policy.py`: Self-contained standalone production script.
- `notebooks/published/reputation_policy_cascade.ipynb`: Published notebook version.
- `src/qaggle/policy.py`: Shared modular implementation of the policy cascade.
- `src/qaggle/windows.py`: Official 37-fold primary and 21-fold disjoint fold definitions.
- `tools/checks/`: Gate scripts (`two_window_gate.py`, `promotion_gate.py`, `check_submission.py`, `check_pitfalls.py`, `check_batch_invariance.py`).
- `tools/eval/`: Walk-forward runners (`wf_repcut.py`, `wf_stage2.py`, `merge_champion.py`).
- `scratch/`: Scratch outputs, candidate CSVs (`scratch/submission_candidate.csv`), and `champion_manifest.json`.
- `CHAMPION.json`: Active champion definition of record.
