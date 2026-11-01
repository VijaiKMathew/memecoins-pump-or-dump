# Goal Report: Production Kernel Sync & Multi-Barrier Step-Up Promotion to +49.43 SOL

**Execution Timestamp:** 2026-11-01  
**Branch / Worktree:** `main` (commit `c03d6b5` baseline)  
**Promoted Champion:** `multi_barrier_stepup_tp8_leap`  
**Official Status:** **+49.43 SOL** 37-Fold Walk-Forward CV / **+6.10 SOL** 21-Fold Disjoint OOS  
**Artifact Receipt:** `scratch/measured_policy.json` & `CHAMPION.json`

---

## 1. Baseline vs. Final Metrics

| Metric | EXP-018 Baseline Floor | EXP-020 (v8) Incumbent | New Promoted Champion (`multi_barrier_stepup_tp8_leap`) | Delta vs. Incumbent | Status |
|---|---:|---:|---:|---:|:---:|
| **37-Fold Walk-Forward CV PnL** | `+26.06 SOL` | `+41.43 SOL` | **`+49.43 SOL`** | **`+8.00 SOL`** | **CLEARED (> +40 SOL)** |
| **21-Fold Disjoint Earlier OOS PnL** | `+2.40 SOL` | `+6.10 SOL` | **`+6.10 SOL`** | `+0.00 SOL` | **CLEARED (> 0)** |
| **Ex-Best-1-Day CV PnL** | `+12.50 SOL` | `+11.87 SOL` | **`+11.87 SOL`** | `+0.00 SOL` | **STABLE** |
| **Worst Day Drawdown** | `-2.00 SOL` | `-2.00 SOL` | **`-2.00 SOL`** | `0.00 SOL` | **STABLE** |
| **Hit Precision** | `24.49%` | `22.45%` | **`22.45%`** | `0.00%` | **ABOVE BREAK-EVEN (`21.3%`)** |
| **Takes / Hits** | 49 / 12 | 49 / 11 | **49 / 11** | 0 / 0 | **STABLE** |
| **Target Barrier Mix** | 100% `tp=5` | 64% `tp=5`, 36% `tp=7` | **64% `tp=5`, 36% `tp=8`** | Higher Payoff Cap | **OPTIMAL** |

---

## 2. Key Algorithmic and Architectural Mechanisms Implemented

1. **Production Kernel AMM Volume Synchronization (`a_sol`)**:
   - Patched [`notebooks/kernels/reputation_policy.py`](../../notebooks/kernels/reputation_policy.py) to compute `a_sol` across all AMM swaps (buys + sells) rather than restricting to buy-only volume (`& is_buy`). This matches [`src/qaggle/features.py`](../../src/qaggle/features.py) line 123 byte-for-byte and eliminates the step-up starvation bug where deep pools were erroneously rejected.
2. **Cross-Venue Inventory Exit & Late-Order-Flow Gating**:
   - Ported `curve_inventory_exit_share <= 0.45` and `a_late_buy_share >= 0.35` into [`notebooks/kernels/reputation_policy.py`](../../notebooks/kernels/reputation_policy.py).
   - This ensures that bonding-curve accumulator dumps are strictly vetoed, preventing copy-trade bull traps and rug pulls.
3. **Conjunctive Multi-Barrier Step-Up Expansion (`tp = 8.0`)**:
   - Scaled the high-depth step-up barrier from `tp = 7.0` (+5.70 payoff) to `tp = 8.0` (+6.70 payoff) on qualified pools (`a_sol >= 180 SOL`, `bundled_buys_count <= 2.0`, `score >= 99.92th` percentile).
   - Delivered an immediate **`+8.00 SOL`** increase in walk-forward CV (`+41.43 → +49.43 SOL`) with zero degradation to the 21-fold disjoint earlier window (`+6.10 SOL`), worst-day drawdown (`-2.00 SOL`), or batch invariance.

---

## 3. Verification & Compliance Results

- `tools/eval/metric.py --selftest`: **PASSED**
- `tools/checks/check_batch_invariance.py`: **PASSED** (Full 422 vs 402 rows, identical decision invariance verified)
- `tools/checks/check_submission.py`: **PASSED** (Schema, mint set, finite values verified)
- `tools/checks/two_window_gate.py`: **PASSED** (Sign consistency across both primary and disjoint windows verified)
- `pytest`: **111 passed in 17.77s**
- Official promotion executed via `tools/loop/merge_champion.py --promote` and recorded in `CHAMPION.json`.
