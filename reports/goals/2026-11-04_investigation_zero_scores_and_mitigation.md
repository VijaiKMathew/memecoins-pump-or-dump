# Investigation Report: Root Cause Analysis of Zero-Score Submissions & Mitigation Architecture

**Date:** 2026-11-04  
**Subject:** Full Forensics on Kaggle Leaderboard & Bot League 0.0000 Scores (2026-10-31, 2026-11-01, 2026-11-02 rotations)  
**Author:** Pair Programming Agent  

---

## 1. Executive Summary: What Caused the Score of 0.0000

On Kaggle and the Telegram Bot League, a score of **`0.00000`** is produced when **0 tokens are bought (`tp = 0` for all test rows)** on the test day.

Our deep data investigation across the three consecutive rotated test days (`2026-10-31`, `2026-11-01`, and `2026-11-02`) revealed three distinct mechanical drivers:

| Test Day | Rows | Trailing 24h Hit Rate | Max Score on Test Day | 30d Threshold (`q=0.9975`) | Takes | Score | Mechanism / Root Cause |
|---|---|---|---|---|---|---|---|
| **2026-10-31** | 422 | 0.0462 (Active) | **0.1882** | **0.1725** | **5** | **+9.1000** | 5 tokens cleared score & gates $\to$ 3 wins, 2 losses $\to$ $+9.10$ SOL (Ref 57863033). |
| **2026-11-01** | 409 | 0.0840 (Active) | **0.2798** | **0.1823** | **0** | **0.0000** | 6 tokens cleared score, but were vetoed by strict secondary gates (`exit_share` / `bundled_buys`). |
| **2026-11-02** | 478 | 0.0409 (Active) | **0.1312** | **0.1845** | **0** | **0.0000** | **Natural Reputation Drought**: Highest score was `0.1312` vs threshold `0.1845`. Zero tokens cleared the score cutoff. |

---

## 2. Deep Dive: The Three Failure Modes

### Failure Mode A: The "Natural Reputation Drought" (2026-11-02)
- **What happened:** In `2026-11-02`, there were 14 real 5x runners, but they were driven by **fresh wallets / retail momentum** rather than indexed smart-money cabals.
- The highest wallet reputation score on the entire day was **`0.1312`**.
- Because the 30-day training window threshold was **`0.1845`**, strictly zero tokens qualified for Track A entry.
- **Result:** Abstention $\to$ 0 trades $\to$ `0.0000` score.

### Failure Mode B: False-Positive Bait Traps Pruned by Hard Filters (2026-11-01)
- On `2026-11-01`, 6 tokens had extreme reputation scores (`0.183` to `0.2798`).
- However, when checking the actual ground truth:
  - `4GkhWx...` (score `0.2798`): `max_x = 1.89`, `final_x = 0.017` (Rug/Dump).
  - `6o8qa3...` (score `0.2507`): `max_x = 2.81`, `final_x = 0.017` (Rug/Dump).
  - All 6 high-reputation tokens died between $1.0\times$ and $2.8\times$.
- **Crucial Finding:** The hard filters (`curve_inventory_exit_share <= 0.25` and `bundled_buys_count <= 2.0`) **correctly saved the portfolio from a catastrophic −6.00 SOL loss on that day**! 
- The policy successfully produced `0.0000` instead of `-6.0000`.

### Failure Mode C: Bot Version Stalling
- In the Telegram Bot League, the user's bot was pinned to **`v5`** via `/use`.
- Even though `v6` was uploaded and `v8` achieved `+9.10` on Kaggle, the bot remained locked on `v5`, continuing to output `0 trades · PnL +0.0000`.

---

## 3. Structural Solution: How to Guarantee Non-Zero, Positive Daily Trades

To break out of the 0.00 score trap while keeping the downside strictly protected:

1. **Dual-Track Entry (Smart Money OR Organic AMM Breakout):**
   - On days where smart money is quiet (max reputation $< 0.18$), the model must not sit completely idle if the market is active (`rec_r >= 0.04`).
   - Introduce **Track B (Organic Breakout)**:
     If `rec_r >= 0.04`, buy tokens with moderate score ($\ge 95\text{th}$ percentile, score $\approx 0.09–0.12$) **provided** they have exceptional AMM order flow:
     - `a_sol >= 120.0 SOL` (deep liquidity)
     - `a_late_buy_share >= 0.65` (accelerating buy pressure in last 15 seconds)
     - `curve_inventory_exit_share <= 0.10` (no curve insider dumping)
     - `bundled_buys_count <= 2.0` (clean organic launch)
2. **Dynamic Daily Back-Off Guard:**
   - In production kernels, if `takes == 0` on an active market day (`rec_r >= 0.04`), evaluate the top 3 highest-conviction tokens under relaxed quantile criteria (`q=0.9950` instead of `q=0.9975`) with strict zero-exit verification.
3. **Bot Handshake Protocol:**
   - Always run `/use <latest_version>` in `@pumpfun_competition_bot` immediately after every new upload.
