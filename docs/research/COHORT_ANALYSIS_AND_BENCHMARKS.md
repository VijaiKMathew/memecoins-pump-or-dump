# Leaderboard Cohort Analysis, Subgroup Metrics, and Competitor Benchmark

**Target Competition:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)  
**Scope:** Empirical metric breakdown, subgroup performance analysis, and competitor score comparison  
**Data Sources:** `data/competition/ranking_history.csv` (2,250 entries, 129 participants) & 38,828 deduplicated walk-forward token feature records  
**Date Created:** 2026-10-29  

> **Revision 3 correction (2026-10-29):** this document is retained for subgroup provenance. The
> executable plan is `docs/plans/TOP_50_LEADERBOARD_PLAN.md` (Revision 3). Verified corrections:
> cumulative top-50 cutoff **−1.79** (daily rank 50 is 0.00); champion on the 30-day-history frame
> **+25.56 / +26.46 current, +30.96 / +31.86 prior** (cached prior +23.86 / +30.16); bundle `<=2`
> is **+31.46 prior / +25.06 current** on the 30-day frame (risk overlay, not the +8.6 alpha leap);
> last 14d **+0.70**, last 28d **−1.20**.

---

## 1. Executive Summary & Competitor Benchmark

An empirical analysis of all 2,250 participant records in `ranking_history.csv` establishes where competitors stand and what it takes to climb into the top tiers:

| Benchmark Tier | Cumulative PnL | Active Trades / Day | Precision / Win-Rate | Strategy Archetype |
|---|---|---|---|---|
| **Rank 1 (`quantative`)** | **+126.91 SOL** (29d) | ~21.2 takes | ~53.6% green days | High volume, high daily swing (+55.6 to -37.4/day) |
| **Rank 2 (`wukiwi`)** | **+59.72 SOL** (24d) | ~9.1 takes | ~50.0% green days | Selective regime-switching (10 zero days, +0.470 PnL/take) |
| **Rank 3 (`zabojeb`)** | **+50.10 SOL** (24d) | ~11.8 takes | ~54.2% green days | Steady flow, consistent positive drift |
| **Top 10 Benchmark** | **$> +12.00$ SOL** | 3 – 10 takes | $> 22\%$ precision | Strict exclusion of toxic tokens |
| **Top 20 Cutoff** | **$> +3.80$ SOL** | 1 – 3 takes | $> 21.3\%$ precision | Positive expected value |
| **Top 50 Cutoff** | **$\ge 0.00$ SOL** | $\le 2$ takes | $\ge 21.3\%$ on active | Preserves capital via skip ($tp=0$) |
| **Ranks 51–130** | **$-2.0$ to $-93.3$ SOL** | 6 – 30 takes | **0% green cumulative** | Naive trading hitting the $-1.00$ loss floor on cold days |

> [!IMPORTANT]
> **The Golden Law of the Leaderboard:** More than 60% of teams are net negative! Ranks 51–134 have collectively lost **−2,405.62 SOL** over the 32-day league history.
> Daily rank 50 is **0.00 SOL** because many teams skip; the *cumulative* top-50 cutoff is **−1.79 SOL**. The 30-day-frame champion (**+25.56 current / +30.96 prior**) is a historical total; in the last 14 days the policy took 4 tokens and scored **+0.70**.

---

## 2. Feature Cohorts & Subgroups: Where to Improve

To improve overall score without diluting our edge, we analyze performance across **4 core feature cohorts and subgroups** derived from our 37-fold walk-forward cross-validation:

### Cohort 1: MEV / Bundled Buys Subgroup (`bundled_buys_count`)
*Measures how many transactions were bundled by insider bots/Jito at launch.*

| Subgroup | Takes | Hits ($\ge 5x$) | Precision | PnL ($tp=5$) | PnL / Take | Strategic Action |
|---|---:|---:|---:|---:|---:|---|
| **Clean / Low Bundle ($\le 2$)** | **52** | **14** | **26.9%** | **+32.46 SOL** | **+0.62 SOL** | **Core Alpha Pool — Prioritize!** |
| **Moderate Bundle (3 to 5)** | 12 | 1 | 8.3% | $-7.30$ SOL | $-0.61$ SOL | **Reject / Penalize** |
| **Heavy Bundle ($\ge 6$)** | 6 | 1 | 16.7% | $-1.30$ SOL | $-0.22$ SOL | **Strict Exclusion Filter** |

> [!TIP]
> **Cohort Takeaway:** Insider-bundled launches appear active on paper, but insiders dump immediately within seconds of migration. Restricting candidates to `bundled_buys_count <= 2` lifts the **cached** total from **+23.86 to +32.46 SOL** and drops the worst single-day loss from $-8.00$ to **$-2.00$ SOL**. On the 30-day frame the lift is +0.50 on the prior window and −0.50 on the current one, so treat it as a **risk overlay**, not as the +8.6 alpha leap.

---

### Cohort 2: AMM Liquidity & SOL Volume Subgroup (`a_sol`)
*Measures total SOL volume traded on PumpSwap within the first 60 seconds.*

| Subgroup | Takes | Hits ($\ge 5x$) | Precision | PnL ($tp=5$) | PnL / Take | Strategic Action |
|---|---:|---:|---:|---:|---:|---|
| **Low Depth ($< 150$ SOL)** | 10 | 2 | 20.0% | $-0.60$ SOL | $-0.06$ SOL | Borderline / High Slippage Risk |
| **Mid Depth (150–400 SOL)** | **12** | **4** | **33.3%** | **+6.80 SOL** | **+0.57 SOL** | **Highest Precision Subgroup** |
| **High Depth ($> 400$ SOL)** | **48** | **10** | **20.8%** | **+17.66 SOL** | **+0.37 SOL** | Large Volume Driver |

> [!TIP]
> **Cohort Takeaway:** Pools with $150$ to $400$ SOL volume deliver the cleanest hit rate (33.3% precision). Sub-150 SOL pools struggle to absorb exit liquidity without slippage decay.

---

### Cohort 3: Order Flow Acceleration (`a_late_buy_share`)
*Fraction of first-minute buys occurring in the final 15 seconds (seconds 45–60).*

| Subgroup | Takes | Hits ($\ge 5x$) | Precision | PnL ($tp=5$) | PnL / Take | Strategic Action |
|---|---:|---:|---:|---:|---:|---|
| **Decelerating ($< 0.40$)** | 2 | 1 | 50.0% | $+2.70$ SOL | $+1.35$ SOL | Small sample |
| **Steady Flow (0.40–0.60)** | **64** | **14** | **21.9%** | **+20.46 SOL** | **+0.32 SOL** | Majority of organic volume |
| **Late Spike ($> 0.60$)** | 4 | 1 | 25.0% | $+0.70$ SOL | $+0.18$ SOL | Check for last-second sniper dumps |

---

### Cohort 4: Dynamic Exit Horizon ($tp = 5$ vs $tp = 7$ vs $tp = 10$)
*How far winners run once they clear $5x$.*

| Target Level | Hit Rate on Takes | Net Payoff / Hit | Loss on Miss | Realized Breakeven | Our Current Realized |
|---|---|---|---|---|---|
| **$tp = 5$ (Pinned `v4`)** | **22.86%** (16 hits, cached) | $+3.70$ SOL | $-0.65$ SOL | 14.9% (Cold: 21.3%) | **+23.86 cached / +25.56 current / +30.96 prior** |
| **$tp = 7$** | **12.86%** (9 hits) | $+5.70$ SOL | $-0.75$ SOL | 11.6% (Cold: 14.9%) | **Borderline (+14.43 SOL)** |
| **$tp = 10$** | **10.00%** (7 hits) | $+8.70$ SOL | $-0.85$ SOL | 8.9% (Cold: 10.3%) | High Variance (+22.03 SOL) |

> [!IMPORTANT]
> **The Continuation Rule:** Blanket upgrading all trades to $tp=7$ or $10$ hurts overall PnL because 7 of our 16 winning tokens peaked between $5.0x$ and $6.9x$. 
> Step-up to $tp=7$ must only be triggered when an explicit continuation condition is met (e.g., top 0.1% score + mid/high AMM pool volume).

---

## 3. Score Comparison: Our Model vs Top Players

| Metric / Attribute | Our Pinned Champion (`v4`) | Top 3 Elite (`quantative`, `wukiwi`, `zabojeb`) | Top 10–20 Competitors | Rank 51–130 Competitors |
|---|:---:|:---:|:---:|:---:|
| **Walk-Forward Sum PnL** | **+25.56 SOL current / +30.96 prior** (30-day frame; bundle gate +25.06 / +31.46, a risk overlay) | ~+50 to +126 SOL (cumulative) | +3.8 to +25.0 SOL | **$-2.0$ to $-93.3$ SOL** |
| **Out-of-Sample Score** | **+26.46 current / +31.86 prior** (30-day frame) | Replicated on historical days | +2.0 to +15.0 SOL | Negative |
| **Active Trade Precision** | **22.86% to 26.9%** | 22% – 27% | 18% – 22% | 5% – 14% |
| **PnL per Trade** | **+0.34 to +0.62 SOL** | +0.177 to +0.470 SOL | +0.10 to +0.25 SOL | **$-0.542$ SOL** |
| **Worst Day Drawdown** | **$-2.00$ SOL** (with bundle filter) | $-19.0$ to $-37.4$ SOL | $-5.0$ to $-12.0$ SOL | **$-93.3$ SOL** |
| **Skip Efficiency (Zero Days)**| **Sits out cold days (0 loss)** | 0 to 10 zero days | 1 to 5 zero days | 0 zero days (over-trading) |

---

## 4. High-Priority Action Items to Unlock Further Alpha

1. **Implement Bundle-Overhang Gate (`bundled_buys_count <= 2`):**
   - **Expected Lift:** **not** $+8.60$ on the bot-conditioned frame; it is $+0.50$ on the prior window and $-0.50$ on the current window.
   - **Risk Reduction:** Reduces worst fold from $-4.30$ to **$-2.00$ SOL** (and from $-8.00$ on the cached frame). Ship only as an optional risk gate.
2. **Expand Buyer Roster Breadth:**
   - Score all unique wallets interacting in $[0, 60\text{s}]$ (not just top 8) with Bayesian shrinkage.
   - Solves the dormancy on recent cold-market days without diluting precision.
3. **Conjunctive $tp=7$ Step-Up:**
   - Trigger $tp=7$ strictly for tokens in the top 0.1% reputation tier with $a\_sol \ge 150$ and $bundled\_buys \le 2$.
4. **Mechanical Promotion Gate:**
   - Validate with `tools/checks/promotion_gate.py` before building `v4` notebook.
