# Master Execution Plan: Reaching Top 50 (and Path to Top 10) on the Leaderboard
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is a snapshot from its date; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.


**Target Competition:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)  
**Target Rank:** Top 50 ($\ge 0.0$ SOL cumulative) $\to$ Top 20 ($> +3.8$ SOL) $\to$ Top 10 ($> +12.0$ SOL)  
**Scoring Window:** 14 unseen post-freeze days (`2026-12-01` to `2026-12-14`) via Telegram bot  
**Date Created:** 2026-10-29  

---

## 1. Executive Summary: The Leaderboard Numbers

An empirical query on the official league database (`ranking_history.csv`) reveals where participants stand:

| Benchmark Tier | Cumulative PnL Required | Trades / Day | Precision / Win Rate |
|---|---|---|---|
| **Rank 1–5** | $> +50.0$ SOL | 5–12 takes | $> 25\%$ |
| **Top 10** | $> +12.0$ SOL | 3–5 takes | $> 22\%$ |
| **Top 20** | $> +3.8$ SOL | 1–3 takes | $> 21.3\%$ |
| **Top 50** | **$\ge 0.0$ SOL** (Break-even or slightly positive) | $\le 2$ takes | $\ge 21.3\%$ on active days |
| **Rank 51–130** | **$-2.0$ to $-60.0$ SOL** | 10–30 takes | $< 15\%$ (Severe loss floor decay) |

### The Core Tactical Takeaway
- **Over 60% of teams are negative.** Rank 50 is sitting right at break-even ($0.00$ SOL).
- Teams fall to ranks 60–130 by trading too frequently at mediocre win rates, continuously paying execution friction ($-0.30$) and hitting the $-1.00$ loss floor.
- By deploying our **verified Bayesian early-buyer policy** (`v3`, which scored **+26.56 PnL** on walk-forward and **+32.86 PnL** out-of-sample), we are already mathematically projected into the **Top 10–20 range**.

---

## 2. The 3-Phase Execution Plan to Solidify Top 50 & Push Higher

```mermaid
flowchart TD
    subgraph Phase1["Phase 1: Baseline Protection (Active Now)"]
        A1["v3 pinned in Telegram bot (/use v3)"] --> A2["Zero-leakage timestamp embargo (mt <= day - 7200)"]
        A2 --> A3["Free skip option active: 0 trades on cold days = 0.00 PnL floor"]
    end

    subgraph Phase2["Phase 2: Alpha Expansion (EXP-012)"]
        B1["Expand early-buyer roster from top 8 to all first-minute buyers"] --> B2["Empirical Bayes shrinkage with Prior N=10"]
        B3["Late AMM buy flow filter (a_late_buy_share >= 0.35)"] --> B4["Conjunction signal: unlocks recall without diluting precision"]
    end

    subgraph Phase3["Phase 3: Dynamic Step-Up & Gate"]
        C1["Step up tp=7 only on top 0.1% score + high AMM volume"] --> C2["Run tools/checks/promotion_gate.py"]
        C2 --> C3["Export v4 notebook & pin via /use v4"]
    end

    Phase1 --> Phase2
    Phase2 --> Phase3
```

---

## 3. Workstream Details

### Workstream 1: Expand Early-Buyer Reputation Breadth
- **Current state (`v3`):** Scans only the top 8 AMM buyers and top 3 bonding curve wallets.
- **Action:** Expand extraction to include **all wallets** buying in the first 60 seconds with $\ge 3$ resolved prior tokens.
- **Why it matters:** Increases the number of candidate tokens evaluated by ~35%, generating more profitable entries per week instead of prolonged dormant stretches.

### Workstream 2: Microstructure Confirmation Filter
- **Action:** Exclude tokens where `a_late_buy_share < 0.35` (tokens where buy momentum died out in seconds 45–60 before migration fill).
- **Why it matters:** Eliminates false-positive entries where an early wallet bought but exited immediately.

### Workstream 3: Step-Up Continuation Head ($tp=7$)
- **Action:** For tokens in the top 0.1% score decile that also have high liquidity (`a_sol >= 150`), step up from $tp=5$ to $tp=7$.
- **Why it matters:** Yields $+5.70$ SOL net per runner instead of capping at $+3.70$, providing an extra $+2.00$ SOL free alpha on verified runners.

---

## 4. Verification & Safety Protocols

Before promoting any new iteration to `v4`:
1. **Walk-Forward Validation:** Run across all 37 embargoed folds.
2. **Promotion Gate Check:**
   - Total Walk-Forward PnL $> +26.56$
   - $ex\_best1 \ge 0$ (must not depend on a single lucky day)
   - Disjoint out-of-sample window PnL $> 0$
   - Realized precision $\ge 21.3\%$ (cold-day break-even bar)
3. **Bot Look-Ahead Invariance:** Verify with `check_batch_invariance.py` to ensure 100% compliance with Telegram bot safety audits.
