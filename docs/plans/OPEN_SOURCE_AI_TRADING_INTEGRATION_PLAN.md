# Plan: Integrating Open-Source AI Trading Paradigms for Gold Medal Victory

**Document:** `docs/plans/OPEN_SOURCE_AI_TRADING_INTEGRATION_PLAN.md`  
**Date:** 2026-11-01  
**Target:** memecoins-pump-or-dump  
**Objective:** Scale performance from `EXP-018` (+26.06 SOL / +2.40 SOL) to Global Optima (> +31.38 Kaggle / Gold Medal Top 10) by operationalizing findings from Freqtrade/FreqAI, Hummingbot/Condor, Jesse, OctoBot, HKUDS/AI-Trader, and Maverick.

---

## 1. High-Level Strategy & Architecture

We adopt a **3-Phase Execution Plan** that systematically upgrades our existing pipeline while strictly adhering to Kaggle sandbox rules (CPU offline, 4 cores, strict embargoes, batch invariance):

```mermaid
flowchart LR
    P1["Phase 1: Hard Risk Muscle Layer<br/>(Hummingbot & Maverick)"] --> P2["Phase 2: Modular Tentacles & Flow Alpha<br/>(OctoBot & FreqAI)"]
    P2 --> P3["Phase 3: Multi-Pillar Consensus & Step-Up<br/>(AI-Trader & Jesse Audits)"]
    P3 --> Champion["Gold Medal Champion<br/>(Two-Window Promotion)"]
```

---

## 2. Phase Breakdown & Actionable Steps

### Phase 1: Hard Risk "Muscle" Layer (Hummingbot & Maverick)
**Goal:** Prevent catastrophic down-days and eliminate insider rug traps at zero compute overhead.

- [ ] **Task 1.1: Feature Pipeline Enhancement**
  - Verify and expose `curve_inventory_exit_share` (share of tokens sold immediately on migration by top early buyers) and `creator_rug_rate_shrunk` (Bayesian shrunk developer abandonment rate) in `data/processed/rep_clean_30dhist.parquet`.
  - Add unit tests verifying causal timestamp embargo (`mt <= day_start - 7200`) for creator features.
- [ ] **Task 1.2: Hard Muscle Gate Integration (`policy.py`)**
  - Integrate Hummingbot-style immutable execution veto:
    - `bundled_buys_count <= 2.0`
    - `curve_inventory_exit_share <= 0.25`
    - `creator_rug_rate_shrunk <= 0.55`
    - `a_sol >= 180.0` (for high-tp step-up consideration)
  - Verify worst-day loss remains bounded ($\ge -2.00$ SOL) across all walk-forward folds.

### Phase 2: Modular Tentacles & FreqAI Adaptive Regimes
**Goal:** Break the single-signal ceiling (`R1`) by federating wallet reputation with real-time AMM order-flow acceleration and dynamic thresholding.

- [ ] **Task 2.1: Order-Flow Tentacle Implementation**
  - Implement OctoBot-style modular tentacles:
    - *Tentacle 1 (Reputation):* `rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`
    - *Tentacle 2 (AMM Order Flow):* `a_late_buy_share` (first-minute buy momentum) + closed-form Hawkes whale-to-retail excitation (using self-exclusion `cum_sum() - own_term` to preserve batch invariance).
    - *Tentacle 3 (AMM Liquidity Depth):* Normalized pool depth ratio ($\log(a\_sol) / \log(\text{median\_sol})$).
- [ ] **Task 2.2: FreqAI Statistical Threshold Multiplier**
  - Replace static score quantiles with rolling trailing 30-day statistical cutoffs:
    $$\text{Threshold}_d = \mu_{\text{score}, 30d} + k \cdot \sigma_{\text{score}, 30d}$$
  - Modulate $k$ by trailing 24h market activity (`rec_r`), requiring higher statistical confirmation during quiet market conditions.

### Phase 3: AI-Trader Multi-Pillar Consensus & Jesse Significance Verification
**Goal:** Capture high-depth runners ($tp = 7 / 10$) without sacrificing precision, and certify out-of-sample replication.

- [ ] **Task 3.1: Dual-Critic Step-Up Policy (AI-Trader)**
  - Implement conjunctive step-up:
    - Base policy buys at $tp = 5$ on passing Tentacle consensus.
    - Steps up to $tp = 7$ (`+5.70 SOL`) or $tp = 10$ (`+8.70 SOL`) **if and only if**:
      - `score >= 99.92th` percentile
      - `a_sol >= 180.0`
      - Skeptic Critic $\mathbb{E}[\text{loss} \mid \text{miss}] > -0.65$ SOL (deep pools retain floor value).
- [ ] **Task 3.2: Rigorous Jesse-Style Significance Audit**
  - Run full walk-forward evaluation across:
    1. Current 37 folds (`2026-09-21 → 10-27`).
    2. Truly disjoint 21 folds (`2026-08-30 → 09-19`).
  - Compute ex-best-1-day and ex-best-3-trades PnL.
  - Run `tools/checks/check_batch_invariance.py` to ensure zero future-deletion variance (`F-08`).

---

## 3. Milestones & Promotion Gate Criteria

A candidate strategy is eligible for promotion to Champion if and only if it satisfies all of the following gates:

1. **Sum PnL (Current 37 Folds):** $\ge +28.00$ SOL (beating EXP-018's +26.06 SOL by $\ge +2.0$ SOL).
2. **Sum PnL (Disjoint 21 Folds):** $\ge +3.50$ SOL (beating EXP-018's +2.40 SOL, sign-consistent positive).
3. **Worst Single Day:** $\ge -2.00$ SOL (no catastrophic tail dumps).
4. **Realized Precision:** $\ge 24.0\%$ (well above the 21.28% cold-day break-even bar).
5. **Execution & Leakage Compliance:**
   - Byte-identical determinism on `tools/checks/check_kernel_readiness.py`.
   - Execution time $\le 60$ seconds in Kaggle CPU environment.
   - Batch invariance verified on `tools/checks/check_batch_invariance.py`.

---

## 4. Immediate Next Step

Run the updated global leap harness across the 5 non-collapsing orthogonal basins with the new muscle layer and tentacle parameters:
```bash
uv run python tools/harness/run_global_leap_harness.py --cycles 6
```
Then audit Pareto candidates using `tools/checks/two_window_gate.py`.
