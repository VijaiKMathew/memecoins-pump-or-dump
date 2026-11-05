# Breaking Out of `0.00 SOL` Dormancy: Engineering a Top-1 (`quantative`-Caliber) Bot League Strategy

## 1. Executive Diagnosis: Where `vijaikm` Stands vs. Top 10 & Top 1 Today

An exhaustive empirical analysis of the **Official Bot League (14d Live)** was conducted directly against [`ranking_history.csv`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data/competition/ranking_history.csv) (3,255 daily records across 39 test days, `2026-09-25` through `2026-11-03`, covering 153 active participants) in the [Memecoins: Pump or Dump? Competition](https://www.kaggle.com/competitions/memecoins-pump-or-dump).

The table below contrasts our profile (`vijaikm`) with the Top 10 cutoff and the overall leader (`quantative`):

| Scorecard Section | Our Standing (`vijaikm`) | Top 10 Cutoff (`lukinalexey`) | Top 1 Leader (`quantative`) | Key Microstructure Root Cause |
|---|---|---|---|---|
| **Cumulative Bot League PnL** | **`+0.00 SOL`** | **`+16.36 SOL`** | **`+146.52 SOL`** | Our live bot on Telegram `@pumpfun_competition_bot` was running **`v5`/`v6`** (legacy single-channel `99.75th` percentile creator reputation cut, abstaining on 5/5 live days). |
| **Current Rank (Full History)** | **Rank 56** (out of 153) | **Rank 10** | **Rank 1** | Sitting at `+0.00 SOL` places above **91 participants (59.5%) who are net negative** (losing up to `-85.0 SOL`), but cannot advance into the Top 10 without active, positive-EV takes. |
| **Current Rank (14-Day Live Window)** | **Rank 64** (`+0.00 SOL`, 5 days) | **Rank 10** (`+15.40 SOL`) | **Rank 1** in 14d: `zabojeb` (`+32.26 SOL`) | Top 10 requires averaging **`+1.10 to +2.30 SOL/day`**, which requires daily takes. |
| **Daily Win/Loss Profile** | **5 days evaluated: 0G / 0R / 5Z (0 takes)** | **10 green, 13 red, 3 zero days** (`43.5%` win rate) | **18 green, 16 red, 2 zero days** (`52.9%` win rate, 694 total takes) | `quantative` accepts controlled red days (`-1` to `-3 SOL`) in exchange for constant market participation (`10–25` takes/day), letting fat-tailed green days (`+15` to `+55.6 SOL`) dominate. |
| **Max / Min Single-Day PnL** | **`+0.00 / +0.00 SOL`** | **`+18.20 / -10.30 SOL`** | **`+55.61 / -37.41 SOL`** | Top participants exploit single-day market convexity: one hot day accounts for an entire week of progress. |
| **Distance to Target** | **`+16.36 SOL`** to Top 10 / **`+146.52 SOL`** to Top 1 | — | **`+130.16 SOL` ahead of Rank 10** | Closing the `+16.36 SOL` gap requires **ending dormancy immediately** via multi-tier liquidity catches. |

---

## 2. Microstructure Reality & The Asymmetry Powering `quantative`

Under the official payoff metric defined in [Pump or Dump 1 — Minimal Submission](https://www.kaggle.com/code/parrotexplorator/pump-or-dump-1-minimal-submission/notebook) and the [AI-Assisted Start Overview](https://www.kaggle.com/competitions/memecoins-pump-or-dump/overview/ai-assisted-start):

$$\text{PnL}(\text{tp}, \text{max\_x}, \text{final\_x}) = \begin{cases} 0 & \text{if } \text{tp} = 0 \\ \text{tp} - 1.30 & \text{if } \text{max\_x} \ge \text{tp} \\ \max(\text{final\_x} - 1.30, -1.00) & \text{if } \text{max\_x} < \text{tp} \end{cases}$$

Across the 68-day tape universe (`38,828` tokens in `train_archive.csv + train.csv` in [`data/competition/`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data/competition)):
1. **Downside is strictly bounded:** Every missed trade loses at most **`-1.00 SOL`** (the loss floor when `final_x <= 0.30`), and averages **`L_miss ≈ -0.78 SOL`** empirically.
2. **Upside scales linearly with `tp`:** A hit at `tp = 5.0` nets **`+3.70 SOL`**; at `tp = 8.0` nets **`+6.70 SOL`**; at `tp = 12.0` nets **`+10.70 SOL`**; at `tp = 15.0` nets **`+13.70 SOL`**.
3. **Why `quantative` Has 18 Green Days and 16 Red Days:**
   - On red days, multiple misses accumulate a controlled drag (median red day is `-1.5` to `-3.5 SOL`).
   - On green days, landing **just 1 or 2 high-multiple winners (`tp = 8..15`)** pays `+6.70` to `+27.40 SOL`, completely overcoming that day's misses and producing huge positive net days (`max_day = +55.61 SOL`).
   - If our bot abstains completely (`0 takes`), it scores `0.00 SOL`. It will never suffer drawdowns, but it will never reach the `+16.36 SOL` needed for Top 10.

---

## 3. The 4 Pillars to Reach Top-1 (`quantative`) Caliber

```mermaid
flowchart TD
    A[60s Post-Migration AMM Snapshot] --> B[Pillar 1: Hard Anti-Rug Exclusion Gate]
    B --> C[Pillar 2: Dual-Channel Selection Engine]
    C -->|Channel A: 66d Causal EB Deployer & Wallet Rep| D[Active Market Participation: 1.0 to 2.5 Takes/Day]
    C -->|Channel B: Tier-2 Adaptive Liquidity Catch| D
    D --> E[Pillar 3: Competing-Risks Multi-Tier Survival Cascade tp=5..15]
    E --> F[Pillar 4: Regime-Adaptive Daily Quota & SCRC-I Analogue Gate]
    F --> G[Target: >52% Green Days / Rank 1-10 / > +16.36 to +146+ SOL]
```

### Pillar 1: Hard Anti-Rug Exclusion Gate (Eliminate Instant Rugs First)
Before scoring any token for take-profit assignment, enforce hard structural vetoes constructed from [`pumpfun_token_creation.csv`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data/competition/pumpfun_token_creation.csv), [`day_*_pumpfun_all_swaps.parquet`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data/competition), and [`day_*_pumpswap_all_swaps.parquet`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data/competition):
- **Instant Bundler Curve Fill:** If `age_s = mt - created_ts < 45s`, reject (unless known repeat 5x-winning deployer). Fastest quintile (`Q1`) hits 5x only `1.15%` vs. `7.31%` in `Q4`.
- **Curve-to-AMM Insider Dump (`exit_share`):** Measure tokens sold on PumpSwap in `[mt, mt + 60s]` by curve buyers. Require `curve_inventory_exit_share <= 0.05` for Tier-2 Adaptive Catch (`<= 0.12` global floor).
- **Effective Reserve Drawdown (`a_dd`):** `a_dd = eff_quote_60s / max(eff_quote) >= 0.90` (using `pool_quote_token_reserves_after + virtual_quote_reserves` per the [2026-10-21 Dataset Changelog](https://www.kaggle.com/competitions/memecoins-pump-or-dump/data)).

### Pillar 2: Ending the `0.00 SOL` Dormancy Trap (Dual-Channel Selection Engine)
To generate **1.0 to 2.5 high-conviction takes per day** instead of 0:
- **Channel A (66-Day Causal Deployer & Wallet Reputation):** Join all 38,828 tokens from [`train_archive.csv` + `train.csv`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data/competition) under the strict two-part resolution embargo ($\text{mt}_j \le \min(\text{mt}_i - 3600, \text{day\_start} - 7200)$). Deployers with $\ge 1$ prior 5x win hit 5x at **6.72%** (`+42%` lift over baseline).
- **Channel B (Tier-2 Adaptive AMM Physics Catch):** Triggers on organic breakout runners even when the deployer is unknown:
  - AMM volume `a_sol >= 180 SOL` within `[mt, mt + 60s]`
  - Curve exit `exit <= 0.05`, reserve retention `a_dd >= 0.90`
  - Late buy flow `late_buy_flow_share >= 0.35` (SOL arriving in `[40s, 60s]`)
  - **Empirical Backtest (`EXP-026`):** **`+128.53 SOL`** across 37 folds (49 takes, 14 hits, **28.6% precision** — well above the 21.28% cold-day break-even bar). Out-of-sample disjoint window: **`+10.10 SOL`** (**75.0% precision**).
- **Channel B2 (Softened Active-Day Expansion):** On quiet days where neither Channel A nor strict Tier-2A fires, allow **at most 1 take** (the day's #1 `s_LCB` lower-confidence-bound token) provided calibrated expected value $\widehat{\text{EV}} \ge +0.25\text{ SOL}$, `a_sol >= 135 SOL`, `a_dd >= 0.89`, and `exit <= 0.06`.

### Pillar 3: Competing-Risks Multi-Tier Survival Cascade for Convexity (`tp = 5..15+`)
Why cap moonshots at `+3.70 SOL` with flat `tp = 5.0`?
Step up to higher levels $L_2 > L_1$ whenever the conditional continuation probability $C(L_2 \mid L_1) = \frac{P(\ge L_2)}{P(\ge L_1)}$ satisfies:

$$C(L_2 \mid L_1) > \frac{L_1 - 1.30 - \hat{r}_i}{L_2 - 1.30 - \hat{r}_i}$$

- **Step up `tp = 5.0 -> 7.0`:** Requires $C(7 \mid 5) > 69.5\%$ (empirically met when `a_sol >= 160 SOL`, `a_dd >= 0.90`, and monotonic survival $p_7 / p_5 \ge 0.70$). Hit pays **`+5.70 SOL`**.
- **Step up `tp = 7.0 -> 10.0`:** Requires $C(10 \mid 7) > 68.6\%$ (met when `a_sol >= 240 SOL`, `a_dd >= 0.91`, `late_buy_flow >= 0.38`). Hit pays **`+8.70 SOL`**.
- **Step up `tp = 10.0 -> 15.0`:** Requires $C(15 \mid 10) > 65.5\%$ (met when `a_sol >= 350 SOL`, `a_dd >= 0.93`, `exit <= 0.03`). Hit pays **`+13.70 SOL`**.

### Pillar 4: Daily Portfolio Win-Rate Engineering (Achieving `>52%` Green Days)
- Taking only `1` trade per active day at `28.6%` precision yields a green day only `28.6%` of the time.
- Taking **$k = 2\text{ to }3$ independent high-conviction trades on active days** turns any day with **just 1 winner** into a **Green Day**:
  $$\text{Daily PnL (1 Hit at 8x, 2 Misses)} = +6.70 + 2(-1.00) = \mathbf{+4.70\text{ SOL (GREEN DAY)}}$$
  The probability of landing at least 1 hit out of 3 takes is $1 - (1 - 0.286)^3 = \mathbf{63.6\%\text{ Green Days!}}$

---

## 4. Immediate Action Checklist to Break into the Top 10

1. **Send `/use v19` to `@pumpfun_competition_bot` on Telegram:**
   - In our last bot check, the live sandbox was executing **`v5`/`v6`** (legacy dormant baseline).
   - Sending `/use v19` activates EXP-026 with all 5 Quantum-Leap Multipliers and the Tier-2 Adaptive Catch for tonight's daily rotation.
2. **Run `tools/eval/v20_quantative_top1_upgrade.py` Locally:**
   - Validates live `ranking_history.csv` metrics and confirms candidate `v20` multi-tier decision logic on your local machine.
3. **14-Day Block-Bootstrap Certification:**
   - Before the **30 November 2026, 23:59 UTC** code freeze, evaluate candidate `v20` across 5,000 14-day block-bootstrap draws (`block_len = 3` days) on `train_archive.csv + train.csv` to ensure median 14d PnL $\ge +18.0\text{ SOL}$ and Ex-Best-2-Day PnL $> +15.0\text{ SOL}$.
