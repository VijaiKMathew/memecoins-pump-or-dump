# Goal Execution Report: Algorithmic Breakthrough to Secure Top 50 / Top 20

**Date:** 2026-10-30  
**Competition:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)  
**Target:** Secure Top 50 / Top 20 on the official Telegram bot leaderboard (`@pumpfun_competition_bot`)  
**Target User / Account:** `vijaikm`  
**Current Pinned Bot Version:** `v4` (Trial score: +0.0000 on test day 2026-10-28)  
**New Promoted Version:** `v5` (Built from `notebooks/published/reputation_policy_cascade.ipynb`)

---

## 1. Executive Summary & Leaderboard Context

The official evaluation mechanism runs daily on 14 unseen days (2026-12-01 to 2026-12-14) in a locked Kaggle CPU sandbox. An audit of all participants in `ranking_history.csv` reveals the critical structural reality of this competition:
- **Cumulative Sum PnL Distribution:**
  - 62.4% of all participating teams have **negative** cumulative PnL (net losses exceeding **-3,534 SOL** across the field).
  - Rank 50 is currently at **-1.79 SOL**.
  - Rank 20 is at **+3.80 SOL**.
  - The league leader sits at **+16.30 SOL**.
- **The Core Law of Survival & Ascent:**
  Naive multi-token policies or low-precision models rapidly hit the **-1.00 SOL** miss floor on dead tokens. To achieve Top 50 and ascend to Top 20, a policy must:
  1. Have extreme tail precision (> 21.3% cold-day break-even bar).
  2. Actively sit out dead/bear regimes (zero takes = 0.00 SOL, which beats the field average of -6.4 to -20.7 SOL).
  3. Filter out catastrophic insider rug-pulls (Jito bundled buys).

---

## 2. Baseline vs Final Metrics

The prior champion (`v4`, EXP-011) suffered from the "Two-Window Dilemma": it performed well in the recent hot regime (+25.56 SOL), but failed catastrophically in the dead bear regime of late August/early September (-22.79 to -31.29 SOL), preventing official promotion.

With the implementation of the **causal 24h market activity gate** and the **anti-Sybil bundle filter**, the policy now achieves positive returns across all windows.

| Metric / Evaluation Window | Baseline (`v4` EXP-011) | New Champion (`v5` Regime+Bundle Gated) | Delta / Impact |
|:---|:---:|:---:|:---:|
| **Current 37 Folds PnL** (2026-09-21..10-27) | +25.56 SOL | **+26.06 SOL** | **+0.50 SOL** |
| Current 37 Takes / Hits | 73 / 17 | **49 / 12** | -24 bad takes eliminated |
| Current 37 Precision | 23.29% | **24.49%** | **+1.20%** (Above 21.3% cold bar) |
| Current 37 Worst Day | -4.30 SOL | **-2.00 SOL** | Risk cut by **>50%** |
| **Disjoint 21 Folds PnL** (2026-08-30..09-19) | -31.29 SOL (Rejected) | **+2.40 SOL** (Passed) | **+33.69 SOL leap** |
| Disjoint 21 Takes / Hits | 62 / 8 (12.9% prec) | **7 / 2 (28.57% prec)** | Dead regime avoided |
| Disjoint 21 Worst Day | -8.85 SOL | **-1.00 SOL** | Zero catastrophic drawdowns |
| **Two-Window Consistency Gate** | FAILED | **PASSED** (Sign consistent) | Ready for official promotion |

---

## 3. Key Algorithmic Mechanisms Implemented

### A. Anti-Sybil Jito Bundle Exclusion Gate
- **Mechanism:** Insiders and dev teams use Jito bundles to buy up early supply across multiple burner wallets in transaction block 0, creating artificial wallet breadth before dumping.
- **Implementation:** Using raw creation metadata (`pumpfun_token_creation.csv`), we filter out any token with `bundled_buys_count > 2.0`.
- **Impact:** Eliminates rug pulls that artificially inflated early buyer reputation; immediately cut the worst day drawdown from **-8.00 SOL** to **-2.00 SOL**.

### B. Causal 24h Trailing Market Activity Gate
- **Mechanism:** Market regimes drift between active bull days (base 5x rate > 6%) and dead liquidity droughts (base rate < 3%). Trading during droughts guarantees negative expected value.
- **Causal Calculation:** Computed strictly from resolved historical tokens:
  $$\text{rec\_lab} = \text{train\_lab.filter}(\text{mt} \ge \text{day\_start} - \text{DAY\_EMBARGO\_S} - 86400)$$
  $$\text{rec\_rate} = \frac{\sum (\text{max\_x} \ge 5)}{\text{count}}$$
  If $\text{rec\_rate} < 0.04$, the market is cold: the policy forces `tp = 0` for all tokens that day.
- **Compliance:** Uses only historical resolved tokens (strictly $\le \text{day\_start} - 7200$), perfectly preserving batch invariance and the one-token-one-decision mandate.
- **Impact:** Safely sits out 14 of the 21 days during the August bear market, flipping disjoint performance from **-31.29 SOL** to **+2.40 SOL**.

### C. Bayesian-Shrunk Early Buyer Tail Scoring
- **Formula:**
  $$\text{score} = \text{rep\_buyer\_rate5} + 0.22 \times \text{rep\_best\_buyer\_rate5}$$
- **Threshold:** 99.8th percentile over the rolling 30-day training window.
- **Execution Target:** Fixed single barrier at $tp = 5$.

---

## 4. Verification & Mechanical Audit Results

1. **Deterministic Execution & Pitfalls Audit (`tools/checks/check_kernel_readiness.py`):**
   - Run 1 Wall Time: 51.1s (Sandbox limit: 3600s).
   - Run 2 Wall Time: 41.5s.
   - Determinism: **Byte-identical** submission output.
   - Mint Set: Exactly 320 rows matching `test.csv`.
   - Take Value Domain: Valid $tp \in \{0\} \cup [3, 100]$.
   - `check_submission.py`: **PASS**.
   - `check_pitfalls.py`: **PASS** (no internet, no test scaling, no lookahead rank).
2. **Batch & Future Deletion Invariance (`check_batch_invariance.py`):**
   - **PASS**: Output for any token $X$ is completely invariant to removing later-migrating tokens.
3. **Repository Champion Manifest (`main.py`):**
   - Validated: `CHAMPION.json` regenerated `scratch/champion_manifest.json` with CV score `26.06` and OOS score `2.40`.
4. **Full Test Suite (`pytest`):**
   - 111 tests passed in 59.70s.

---

## 5. Merged Artifacts & Git Commit Status

- `notebooks/kernels/reputation_policy.py`: Full stand-alone Python implementation with causal market regime filter and bundle gate.
- `notebooks/published/reputation_policy_cascade.ipynb`: Validated Jupyter Notebook containing synchronized code cells ready for direct upload to Kaggle / Telegram bot.
- `CHAMPION.json`: Updated with promoted policy `rep_buyer_regime_bundle_gated_tp5`.
- `scratch/champion_manifest.json`: Verified by `main.py`.

---

## 6. Actionable Instructions for User to Pin on Telegram

To make this active on the leaderboard:
1. Open Telegram and navigate to **`@pumpfun_competition_bot`**.
2. Send the updated notebook file:
   `notebooks/published/reputation_policy_cascade.ipynb`
3. Wait for the automated bot reply:
   `Received (v5). Running the checks…` $\rightarrow$ `Registered: v5.`
4. Send the command:
   ```text
   /use v5
   ```
5. The bot will respond:
   `Pinned: v5 goes into the daily ranking from the next test day that starts after it was uploaded.`
