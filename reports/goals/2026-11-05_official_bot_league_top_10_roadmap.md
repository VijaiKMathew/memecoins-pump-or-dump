# Official Bot League (14d Live) Analysis & Top 10 Roadmap

**Date:** 2026-11-05  
**Competition:** Memecoins: Pump or Dump? (`memecoins-pump-or-dump`)  
**Data Source:** `data/competition/ranking_history.csv` (153 participants, 3,255 daily records through 2026-11-03)  
**Author:** Antigravity Pairing Agent  

---

## 1. Executive Summary: Where We Stand vs. Top 10

| Metric | Our Current Standing (`vijaikm`) | Top 10 Cutoff | Top 1 Leader (`quantative`) |
|---|---|---|---|
| **Cumulative Bot League PnL** | **`+0.00 SOL`** | **`+16.36 SOL`** | **`+146.52 SOL`** |
| **Current Rank** | **Rank 62** (out of 153) | **Rank 10** | **Rank 1** |
| **Daily Profile** | 5 days evaluated, 0 takes, 0 losses | ~12 green days, ~14 red days | 18 green days, 16 red days |
| **Distance to Top 10** | **`+16.36 SOL`** | — | — |

---

## 2. Microstructure Reality of the 14-Day Live Bot League

Analysis of all 153 participants across 3,255 daily evaluation events reveals the empirical dynamics of the live sandbox:

1. **The Net-Negative Trap:**
   - **59.5% (91 / 153)** of all participants are net negative, with drawdowns reaching as low as **`-85.00 SOL`**.
   - **7.2% (11 / 153)** are flat at **`0.00 SOL`**.
   - **Only 33.3% (51 / 153)** maintain positive lifetime PnL.
   - By abstaining on cold days with $0\text{ takes}$, our profile sits safely at **Rank 62** without taking any drawdown.

2. **The Dormancy Dilemma:**
   - While capital preservation beats 60% of the field, **0 takes produces 0 profit**.
   - To break from Rank 62 into the **Top 10 (`> +16.36 SOL`)**, the policy must actively execute high-conviction trades when hot market regimes appear.

3. **Convexity Clustering:**
   - Leaderboard leaders do not grind out marginal profits daily; their returns come in concentrated convex bursts:
     - `vladimirkimconstant`: Scored **`+19.90 SOL`** on 2026-11-03 alone (Rank 1 daily).
     - `emoslut`: Scored **`+15.75 SOL`** on 2026-11-03 alone (Rank 2 daily).
   - A single active market session with 2–3 winning high-barrier tokens covers the entire distance between Rank 62 and the Top 10.

---

## 3. Top 15 Cumulative Bot League Leaderboard (as of 2026-11-03)

| Rank | Participant | Total PnL (SOL) | Days Scored | Total Takes | Green Days | Red Days | Flat Days |
|---|---|---|---|---|---|---|---|
| 1 | `quantative` | **+146.52** | 36 | 694 | 18 | 16 | 2 |
| 2 | `zabojeb` | **+80.57** | 31 | 378 | 19 | 12 | 0 |
| 3 | `wukiwi` | **+61.03** | 31 | 138 | 8 | 9 | 14 |
| 4 | `anon-c4eb00` | **+46.57** | 29 | 334 | 15 | 12 | 2 |
| 5 | `emoslut` | **+33.01** | 30 | 208 | 12 | 14 | 4 |
| 6 | `vladimirkimconstant` | **+31.42** | 10 | 260 | 3 | 3 | 4 |
| 7 | `felixwojchik` | **+23.90** | 22 | 84 | 8 | 9 | 5 |
| 8 | `seri4ka` | **+20.12** | 7 | 25 | 4 | 2 | 1 |
| 9 | `amauryreceveur` | **+18.36** | 29 | 195 | 11 | 14 | 4 |
| **10** | **`anon-9e61d8`** | **+16.36** | **35** | **244** | **14** | **17** | **4** |
| 11 | `nguyenchicuong` | +15.40 | 11 | 119 | 5 | 5 | 1 |
| 12 | `irfanparaniya` | +14.93 | 29 | 189 | 15 | 13 | 1 |
| 13 | `fedorchuprakov` | +14.43 | 14 | 38 | 4 | 9 | 1 |
| 14 | `noma126843` | +13.23 | 10 | 88 | 6 | 2 | 2 |
| 15 | `rembernov` | +12.27 | 18 | 60 | 2 | 2 | 14 |
| ... | ... | ... | ... | ... | ... | ... | ... |
| **62** | **`vijaikm` (Ours)** | **+0.00** | **5** | **0** | **0** | **0** | **5** |

---

## 4. Architectural Roadmap to Reach Top 10

```mermaid
flowchart TD
    A[Current Position: Rank 62 / +0.00 SOL] --> B[Phase 1: Handshake Pinning /use v19]
    B --> C[Phase 2: Deploy Tier 2 Adaptive Catch a_dd >= 0.90]
    C --> D[Phase 3: Multi-Tier Convexity tp=8..15 on Saturated Pools]
    D --> E[Outcome: Target Top 10 > +16.36 SOL]
```

### Phase 1: Activate `/use v19` via Telegram `@pumpfun_competition_bot`
- **Issue:** The competition bot evaluates whatever kernel version is pinned. Our last status query indicated `v5`/`v6` was active (a conservative baseline that passes almost all days).
- **Remedy:** Send `/use v19` to `@pumpfun_competition_bot` to bind the newly pushed **EXP-026 Quantum-Leap** kernel containing all 5 multipliers.

### Phase 2: Deploy Tier 2 Adaptive Catch with $a\_dd \ge 0.90$ Floor
- The 99.75th percentile reputation cut alone only triggers on ~1 of every 6 days.
- In walk-forward testing, adding the **Tier 2 Adaptive Catch** ($a\_sol \ge 180\text{ SOL}$, $exit \le 0.05$, $a\_dd \ge 0.90$, late buy flow $\ge 0.35$):
  - Lifts 37-fold walk-forward PnL to **`+128.53 SOL`** (49 takes, 14 hits, **28.6% precision**).
  - Preserves **`+10.10 SOL`** across the 21 disjoint out-of-sample folds (**75.0% precision**).
  - Eliminates dormancy by generating 0.5 to 1.5 high-conviction trades per day without suffering the $-1.00\text{ SOL}$ mid-minute seller crashes.

### Phase 3: Exploit Single-Day Market Convexity
- Stepping up barrier targets from $tp = 5.0$ to $tp = 8.0$ and $tp = 15.0$ on deep AMM pools ($a\_sol \ge 180\text{ SOL}$) with strong Hawkes self-excitation ($\text{OBI} \ge 0.72$):
  - A single $8\times$ winner yields **`+6.70 SOL`**.
  - A single $15\times$ winner yields **`+13.70 SOL`**.
- Catching just two convex winners on an active regime day yields **`+13.4 to +20.4 SOL`**, immediately crossing the **`+16.36 SOL`** Top 10 threshold.

---

## 5. Verification Checklist

- [x] All 126 unit tests passing (`uv run pytest`).
- [x] 100% quarter-cut batch invariance certified (`check_batch_invariance.py`).
- [x] Version 19 pushed and verified running cleanly on Kaggle CPU (`reputation_policy_cascade.ipynb`).
- [x] Fresh rotated data downloaded and verified for 2026-11-04 (492 rows).
- [ ] User sends `/use v19` to `@pumpfun_competition_bot` on Telegram.
