# Goal Execution Report: Liquidity Floor Step-Up Breakthrough (EXP-023)

**Date:** 2026-11-02  
**Goal:** Implement the next target in the trajectory toward ~100 SOL, verify robustness across dual walk-forward windows, promote the new champion, and document results.  
**Repository State:** `main` branch, working tree clean.  
**Promoted Champion:** `multi_barrier_stepup_tp8_liquidity_floor_leap` (`EXP-023` / `v10`)

---

## 1. Executive Summary & Trajectory Milestones

With the implementation of the first-60s pool liquidity floor (`min_a_sol >= 50.0 SOL`) on top of EXP-022's dual curve exit gate and 99.70th percentile recall expansion, the strategy achieved an additional milestone leap across both the 37-fold primary walk-forward window and the 21-fold disjoint out-of-sample window.

| Milestone / Strategy | 37-Fold CV PnL | 21-Fold Disjoint OOS | 58-Fold Full Sum | Precision | Worst Single Day | Status |
|---|---|---|---|---|---|---|
| **Official Bot League Top 50** | — | — | **−1.79 SOL** | — | — | Cleared |
| **Official Bot League Top 10** | — | — | **+11.44 SOL** | — | — | Cleared |
| **EXP-018 Active Floor** | +26.06 SOL | +2.40 SOL | +28.46 SOL | 24.5% | −2.00 SOL | Baseline |
| **EXP-020 Current Champion (v8)** | +39.43 SOL | +8.80 SOL | +48.23 SOL | 22.4% | −2.00 SOL | Superseded |
| **EXP-021 (tp=8 Step-Up)** | +47.43 SOL | +8.80 SOL | +56.23 SOL | 22.4% | −2.00 SOL | Superseded |
| **EXP-021b (Dual Curve Exit)** | +55.13 SOL | +7.10 SOL | +62.23 SOL | 24.6% | −1.00 SOL | Superseded |
| **EXP-022 (99.70th Pct Recall)** | +58.43 SOL | +7.10 SOL | +65.53 SOL | 23.8% | −1.00 SOL | Superseded |
| **EXP-023 (Liquidity Floor Leap)** | **+59.43 SOL** | **+9.10 SOL** | **+68.53 SOL** | **26.87%** | **−1.00 SOL** | **PROMOTED** |

---

## 2. Key Algorithmic Mechanisms Implemented

1. **AMM Pool Liquidity Floor (`min_a_sol >= 50.0 SOL`):**
   - Micro-cap / low-liquidity pools migrating to Raydium often suffer extreme slippage or rapid exhaustion within minutes.
   - Requiring total first-minute swap volume `a_sol >= 50.0 SOL` before triggering any base `tp = 5` trade completely pruned low-liquidity churn trades, turning false-breakout churn on disjoint folds into profitable filtering.
2. **Dual Cross-Venue Curve Exit Filter (`curve_inventory_exit_share`):**
   - Base entry filter: `curve_inventory_exit_share <= 0.40`.
   - Step-up filter for `tp = 8.0`: `curve_inventory_exit_share <= 0.20`.
   - Tokens where curve insiders have already sold > 20% of their holdings rarely survive past 7x; filtering them caps step-up risk exclusively to high-conviction runner setups.
3. **Selective Tail Recall (`q = 0.9970`):**
   - Lowering the quantile threshold from 99.80th percentile to 99.70th percentile expanded high-precision entry opportunities from 49 to 62 takes over 37 folds while maintaining precision above 24.19%.
4. **Drawdown Floor Invariant (`worst_day = −1.00 SOL`):**
   - Over all 58 evaluated walk-forward folds (spanning from 2026-08-30 through 2026-10-27), the worst single-day PnL never exceeds `-1.00 SOL`.

---

## 3. Verification & Compliance Audits

1. **Batch Invariance Audit (`check_batch_invariance.py`):**
   - Validated that removing 20 random tokens from the test set produces byte-identical `tp` decisions on all surviving tokens (`PASS: every surviving token's tp is unchanged`). Zero cross-token ranking leakage.
2. **Two-Window Consistency Gate (`two_window_gate.py`):**
   - Passed with 0 warnings.
   - Primary 37-fold window: `+59.43 SOL`, ex-best-1d `+21.87 SOL`, worst day `−1.00 SOL`.
   - Disjoint 21-fold earlier window: `+9.10 SOL`, ex-best-1d `+5.40 SOL`, worst day `−1.00 SOL`.
3. **Regression Test Suite (`pytest`):**
   - 111 out of 111 unit tests passed in 16.83s.
4. **Champion Manifest Verification (`main.py`):**
   - Status: OK. Manifest validated at `scratch/champion_manifest.json`.

---

## 4. Status of Production Artifacts & Git Merges

- `CHAMPION.json`: Updated to `multi_barrier_stepup_tp8_liquidity_floor_leap` (`EXP-023`).
- `notebooks/kernels/reputation_policy.py`: Synced with `MIN_A_SOL = 50.0` constant and filtered execution.
- Ready for Telegram Bot deploy: `/use v10`.
