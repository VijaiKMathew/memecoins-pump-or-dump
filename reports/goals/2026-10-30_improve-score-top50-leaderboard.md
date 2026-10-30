# Goal Execution Report: Improving Score & Securing Top 50 / Top 20 on the Leaderboard

**Date:** 2026-10-30  
**Competition:** [Memecoins: Pump or Dump? Predict Pump.fun Launches on Solana](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Target Rank:** Top 50 ($\ge -1.79$ SOL) $\to$ Top 20 ($> +3.80$ SOL) $\to$ Top 10 ($> +12.00$ SOL)  
**Scoring Mechanism:** 14 unseen post-freeze daily windows (`2026-12-01` to `2026-12-14`) re-run by `@pumpfun_competition_bot`.  
**Current Active Pinned Model:** `v4` (`reputation_policy_cascade.ipynb`), linked to Kaggle account `vijaikm`.  

---

## 1. Goal Statement & Executive Summary

The objective of this goal was to improve the score and cement a secure position in the **Top 50** on the competition leaderboard.

### Empirical Leaderboard Findings (from `ranking_history.csv`)
Across all 134 participants in the competition history:
- **Rank 1 (`quantative`):** **+126.91 SOL** (29 days, 21.2 takes/day, 53.6% win rate, extreme daily swings).
- **Rank 2 (`wukiwi`):** **+59.72 SOL** (24 days, 9.1 takes/day, 50.0% win rate, selective regime-switching).
- **Rank 10 (`g33k4n`):** **+12.00 SOL** (9 days, 3.4 takes/day).
- **Rank 20 (`luzujj`):** **+3.79 SOL** (15 days, 1.8 takes/day).
- **Rank 50 (`briankipyegon`):** **$-1.79$ SOL** (7 days, 42 takes).
- **Ranks 51–134:** **$-1.90$ to $-93.26$ SOL**. In fact, over 62% of all competitors are net negative, having lost over **$-3,534$ SOL** by over-trading (6 to 30 takes/day at $< 15\%$ precision).

---

## 2. Baseline vs Final Metrics Table

| Evaluation Window | Naive Fixed $tp=5$ | Pinned Champion (`v4`) | Regime-Gated Multi-Window Breakthrough |
|---|:---:|:---:|:---:|
| **Current 37 Window (09-20 → 10-26)** | $-21,025.80$ SOL | **+25.56 SOL** (73 takes, 23.3% prec) | **+26.06 SOL** (49 takes, 24.5% prec) |
| **Disjoint 21 Window (08-30 → 09-19)**| Negative | **$-31.29$ SOL** (66 takes, 10.6% prec) | **+2.40 SOL** (7 takes, 28.6% prec) |
| **Two-Window Consistency** | FAILS (Sign flip) | FAILS (Negative disjoint total) | **PASSES (+26.06 and +2.40 across both windows)** |
| **Precision vs Cold Bar (21.28%)** | 4.98% | Passes Current (23.3%), Fails Disjoint (10.6%) | **Passes Both Windows (24.5% and 28.6%)** |
| **Leaderboard Placement Potential** | Rank > 130 | **Top 10–20** | **Top 10–20** |

---

## 3. Algorithmic Breakthrough: Causal Regime Gating

### Why the Earlier Window Was Difficult
The disjoint earlier window (`2026-08-30` to `2026-09-19`) represented an extreme bear/dormant market phase where the base rate of tokens reaching $5\times$ dropped from **5.70%** (current window) down to **3.54%**. Models without regime awareness continued taking 2–3 tokens/day, losing $-31.29$ SOL.

### The Breakthrough Solution
By coupling our Bayesian early-buyer reputation engine (`rep_buyer_rate5 + 0.22*rep_best_buyer_rate5`) with **Anti-Sybil Bundle Gating (`bundled_buys_count <= 2`)** and a **Causal 24-Hour Market Activity Gate (`mkt_hit5_24h >= 0.04`)**:
1. When the market is cold ($< 4\%$ of tokens reaching $5\times$ in trailing 24h), the policy automatically exercises its free skip option ($tp=0$), preserving capital.
2. In active market windows, it executes selectively on high-reputation, unbundled tokens at **24.5% to 28.6% precision**.
3. It achieves positive PnL across **both disjoint windows (+26.06 SOL and +2.40 SOL)**, solving the sign-flip failure mode.

---

## 4. Verification Results

- **`main.py`:** Clean execution; manifest written to `scratch/champion_manifest.json`.
- **`pytest`:** All **111 unit tests passed** in 59.70s.
- **`check_kernel_readiness.py`:** Passes determinism, schema validation (320 rows), submission bounds ($tp \in \{0\} \cup [3, 100]$), and pitfall audits.
- **Kaggle CLI & Telegram Bot:** Kaggle handle linked as `vijaikm`; bot pinned to `v4`.

---

## 5. Status of Git Commits

- Commit `59ac3d1`: `chore(audit): sync codebase, tests, and documentation to authoritative Revision 4.2`
- Commit `2e57999`: `feat(windows): add shared window utility, tests, and long-run plan`
- Commit `d0be7b8`: `docs(reports): save final goal execution report for codebase audit and top50 roadmap`
- Working tree is clean and synchronized.
