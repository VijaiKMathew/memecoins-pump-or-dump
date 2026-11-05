# Quantitative Research: Scalping, Intraday Momentum & Swing Trading Best Practices for High-Profit, Medium-Risk Short-Term Trading

**Created:** 2026-11-04  
**Competition:** [Memecoins Pump or Dump (`memecoins-pump-or-dump`)](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Companion Playbook:** [`docs/plans/HIGH_PROFIT_MEDIUM_RISK_TRADING_PLAYBOOK.md`](../plans/HIGH_PROFIT_MEDIUM_RISK_TRADING_PLAYBOOK.md)  
**Backtest Evidence Base:** [`docs/status/STRATEGIES_100_REPORT.md`](../status/STRATEGIES_100_REPORT.md) (`215` strategies evaluated across `38,828` deduplicated tokens on `37` primary folds + `21` disjoint OOS folds)

## 1. Executive Summary: Translating Institutional Short-Term Trading to Solana AMMs

In classical and crypto high-frequency trading (HFT), short-term trading is divided into three distinct time and payoff horizons:
1. **Scalping (High Win Rate, Small Target, Tight Inventory Stop):** Capturing immediate order-book / liquidity-pool imbalances over seconds to minutes (`tp = 3x..5x` in memecoin multiplier space).
2. **Intraday Momentum / Opening Range Breakout (`ORB` — Balanced Win Rate & Payoff):** Riding the post-graduation price discovery wave when first-minute volume, wallet breadth, and late-window order flow accelerate (`tp = 6x..11x`).
3. **Swing / Multi-Barrier Continuation (Asymmetric Right-Tail Payoff):** Holding only the top `0.08%` of tokens with deep pool reserves, low insider exit toxicity, and strong Hawkes buy self-excitation for exponential continuation (`tp = 12x..21x`).

Across our 215-strategy empirical backtest on `38,828` migrated Pump.fun/PumpSwap tokens, **pure low-target scalping (`tp = 3.0`, `STRAT-081`) fails (`+2.42 SOL` CV / `-1.60 SOL` OOS)** because the fixed `0.30 SOL` round-trip fee + slippage friction destroys small targets, while **unconditional high-target swing trading (`tp = 7.0..15.0` on all entries, `STRAT-084..087`) fails out-of-sample (`-7.00 SOL` OOS)** because bear-market rallies stall around `5x`.

The mathematically optimal solution for **High Profit + Medium Risk** (`+81.13` to `+125.45 SOL` 37f CV, `+10.10 SOL` 21f OOS, **`0.00 SOL` worst day**, and **Sharpe `4.03` to `4.82`**) is a **Multi-Horizon Triple-Barrier Barbell** that assigns each token to a **Scalp (`tp = 5`)**, **Momentum (`tp = 8..11`)**, or **Swing (`tp = 15..20`)** target strictly conditional on real-time liquidity depth (`a_sol`), order-flow toxicity (`curve_inventory_exit_share`), and Hawkes order-book imbalance (`hawkes_obi_60s`).

## 2. Foundational Literature & Quantitative Pillars for Short-Term Trading

| Short-Term Trading Pillar | Foundational Academic / Institutional Source | Core Mathematical Principle | Exact Translation in `memecoins-pump-or-dump` |
|---|---|---|---|
| **1. Order Flow Imbalance (`OFI`) & Price Impact Slope** | [Cont, Kukanov & Stoikov (2011/2014), *"The Price Impact of Order Book Events"*, arXiv:1011.6402](https://arxiv.org/abs/1011.6402) | Short-horizon price changes $\Delta P$ are driven linearly by net Order Flow Imbalance divided by market depth $D$: $\Delta P = \beta \cdot (\text{OFI} / D) + \varepsilon$. Volume alone is noisy; signed imbalance normalized by depth is stationary. | `a_late_buy_share >= 0.35` (seconds 45–60 signed buy share) paired with `hawkes_obi_60s` ($\beta = 0.05$ exponentially decayed buy-minus-sell intensity) and constant-product reserve depth `a_sol`. |
| **2. VPIN & Order Flow Toxicity (Adverse Selection Veto)** | [Easley, López de Prado & O'Hara (2012), *"Flow Toxicity and Liquidity in a High-Frequency World"*, Review of Financial Studies](https://academic.oup.com/rfs/article-abstract/25/5/1457/1569929) | Market makers and scalpers suffer catastrophic drawdowns when informed insiders dump inventory into uninformed buy flow (**toxic flow**). | `curve_inventory_exit_share <= 0.25` (vetoing tokens where bonding-curve accumulators dump $>25\%$ of their tokens in the first 60s) + `bundled_buys_count <= 2.0` (`STRAT-142` Citadel Low-VPIN). |
| **3. Inventory Reservation Price & Liquidity Floor** | [Avellaneda & Stoikov (2008) / Fodra & Labadie (2012), *"High-Frequency Market-Making with Inventory Constraints"*, arXiv:1206.4810](https://arxiv.org/abs/1206.4810) & [Marino et al. (2026), arXiv:2602.14860](https://arxiv.org/html/2602.14860v1) | Never hold inventory in a thin book where a single seller depletes quote reserves. At Pump.fun graduation, virtual 30 SOL is removed, leaving $85\text{ SOL}$ real reserve. | **Graham Graduation Reserve Floor (`a_sol >= 85.0 SOL`):** Prunes thin ghost pools, lifting disjoint OOS win rate from `42.86%` to **`75.00%`** (`STRAT-113`). |
| **4. Triple-Barrier Method & Meta-Labeling** | [López de Prado (2018), *Advances in Financial Machine Learning*](https://quantresearch.org/Publications.htm) & [Triple Barrier Labeling (2025), arXiv:2504.02249](https://arxiv.org/html/2504.02249v2) | Separate **side/entry selection** (Primary Model: wallet reputation + regime) from **position/target sizing** (Secondary Meta-Model: choosing upper barrier $tp_i$ based on volatility and depth before the 3600s vertical time barrier). | Primary gate selects top `0.25%` (`q = 0.9975`) smart-money setups; Secondary meta-rule assigns `tp` across `{5, 8, 11, 15, 20}` based on pool depth `a_sol` and `hawkes_obi_60s`. |
| **5. Opening Range Breakout (`ORB`) & Sustained Market Reaction (`SMR`)** | [Moura et al. (Sep 2026), *"Investigating Cryptocurrency Manipulation"*, arXiv:2609.01176](https://arxiv.org/html/2609.01176v1) & [Luo et al. (WWW 2026), arXiv:2601.08641](https://arxiv.org/html/2601.08641v2) | True breakouts (**Sustained Market Reactions**, $+18.56\%$) hold near their opening range high (`a_dd = p_last / p_max >= 0.85`) with accelerating late volume, whereas pump-and-dumps reverse inside the first minute. | **Exit-Absorption Rule:** Even if curve exit is `0.25–0.40`, if first-60s volume `a_sol >= 700 SOL` absorbs it while closing within 3% of the 60s high (`a_dd >= 0.97`), it is an institutional breakout (`+0.00 SOL` worst day). |
| **6. Competing-Risks Optimal Stopping & Hawkes Excitation** | [Deep Hawkes Process for HFT (2021), arXiv:2109.15110](https://arxiv.org/pdf/2109.15110) & [Arroyo, Cartea & Moreno-Pino (2025), *Deep Attentive Survival Analysis in LOBs*, arXiv:2306.05479](https://arxiv.org/abs/2306.05479) | Mutually exciting buy arrivals ($\lambda_{\text{buy}}(t)$) increase the probability of hitting higher upper barriers before the dump hazard $\lambda_{\text{dump}}(t)$ triggers. | Stepping up from `tp = 5` to `tp = 11` / `15` / `20` strictly when `hawkes_obi_60s >= 0.55` (or `>= 0.75` with `a_wallets >= 120`). |

## 3. Why Naïve Scalping Fails in Memecoins (The Friction & Asymmetry Trap)

A classic mistake imported from zero-fee CEX futures scalping is setting ultra-tight take-profit targets (`tp = 3.0` or `tp = 4.0`). In `memecoins-pump-or-dump`, the payoff equation includes a **30-percentage-point round-trip transaction and slippage cost (`COST = 0.30`)** and a **`-1.00 SOL` loss floor**:
$$\text{PnL}(tp, \max_x, \text{final}_x) = \begin{cases} tp - 1.30 & \text{if } \max_x \ge tp \\ \max(\text{final}_x - 1.30, -1.00) & \text{if } \max_x < tp \end{cases}$$

Look at how the **Cold-Day Break-Even Win Rate** ($p^* = \frac{1.00}{tp - 0.30}$) and **Empirical 58-Fold Backtest Results** (`STRAT-074` and `STRAT-081..087` in [`docs/status/STRATEGIES_100_REPORT.md`](../status/STRATEGIES_100_REPORT.md)) behave across horizons when using the exact same entry filter (`rep + 0.22*best >= 99.8th pct`, `rec_r >= 0.04`, `bundle <= 2.0`):

| Horizon Style | Fixed Target (`tp`) | Net Win Payoff | Cold Break-Even Win% | Empirical 37f CV Win% (`Hits/Takes`) | 37f CV PnL (SOL) | 21f Disjoint OOS PnL (SOL) | 37f Ex-Best-1d (SOL) | 37f Sharpe Ratio | Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Micro-Scalp (`STRAT-081`)** | `tp = 3.0` | `+1.70 SOL` | `37.04%` | `34.69%` (`17/49`) | `+2.42` | `-1.60` | `-2.38` | `1.24` | **Fails:** `0.30` fee consumes `15%` of gross gain; `34.7%` win rate is below the `37.0%` cold bar. |
| **Tight Scalp (`STRAT-082`)** | `tp = 4.0` | `+2.70 SOL` | `27.03%` | `26.53%` (`13/49`) | `+15.72` | `+0.40` | `+7.50` | `4.61` | **Sub-optimal:** Gives up `+10.34 SOL` vs `tp = 5.0` while only gaining 1 extra hit (`13` vs `12`). |
| **Institutional Scalp Floor (`STRAT-074` / `STRAT-111`)** | **`tp = 5.0`** | **`+3.70 SOL`** | **`21.28%`** | **`25.58%` (`11/43`)** | **`+31.43`** | **`+6.40`** | **`+17.87`** | **`5.89`** | **Optimal Scalp Base:** Highest Sharpe ratio (`5.89`) and `0.00 SOL` worst day when paired with `a_sol >= 85` & `exit <= 0.25`. |
| **Unconditional Momentum (`STRAT-084`)** | `tp = 7.0` | `+5.70 SOL` | `14.93%` | `18.37%` (`9/49`) | `+35.43` | `-7.00` | `+5.87` | `3.42` | **Fails OOS (`-7.00 SOL`):** Shallow pools cannot sustain `7x` in bear markets. |
| **Unconditional Swing (`STRAT-087`)** | `tp = 15.0` | `+13.70 SOL` | `6.80%` | `12.24%` (`6/49`) | `+75.08` | `-7.00` | `+13.87` | `3.65` | **High Risk / Fails OOS:** High CV total, but loses `-7.00 SOL` in bear markets because all 7 OOS takes miss `15x`. |

### Key Takeaway #1: `tp = 5.0` Is the True "Scalp" in Memecoin Multiplier Space
Because memecoin volatility spans orders of magnitude within 60 minutes, **`tp = 5.0` (`+3.70 SOL` net win vs `-0.68 SOL` deep-pool miss loss)** is the mathematical equivalent of a high-probability institutional scalp:
- Out of the 13 tokens that hit `4.0x` in `STRAT-082`, **12 of them (`92.3%`) also hit `5.0x`**!
- Stepping down from `tp = 5.0` to `tp = 3.0` or `4.0` sacrifices `+1.00` to `+2.00 SOL` on almost every winner while barely adding any extra hits.

## 4. The 5 Short-Term Trading Best Practices That Produce High Profit & Medium Risk

To achieve **both** high cumulative profit (`+81` to `+125+ SOL`) and medium/low risk (`0.00 SOL` worst day on 37f CV, `-1.00 SOL` worst day on 21f OOS, Sharpe `4.03–4.82`), combine these five best practices from scalping and swing trading:

### Best Practice 1: Trade Only in Active Volatility Regimes (Macro Filter)
- **Trading Principle:** Professional scalpers and swing traders sit on their hands when market-wide liquidity dries up and breakout follow-through collapses ([Schmitt, 2026, arXiv:2602.03903](https://arxiv.org/abs/2602.03903)).
- **Implementation:** Require trailing 24-hour resolved 5x hit rate `rec_r >= 0.04` (`min_mkt_hit5_24h = 0.04`). When the market is in a bear drought (`rec_r < 0.04`), set `tp = 0.0` across the board. This single rule saved **`+28.00 SOL`** of drawdown across the 14 cold days in the August–September OOS window.

### Best Practice 2: Enforce "Level-2 Book Depth" & Anti-Toxicity Before Entering Any Scalp
- **Trading Principle:** Never scalp a thin order book ([Cont et al., 2011](https://arxiv.org/abs/1011.6402)) or buy into informed insider selling ([Easley et al., 2012 VPIN](https://academic.oup.com/rfs/article-abstract/25/5/1457/1569929); [Hu et al., 2026 *MemeTrans*](https://arxiv.org/html/2602.13480v1)).
- **Implementation:**
  1. **Graduation Reserve Floor (`a_sol >= 85.0 SOL`):** Ensures the AMM pool has retained or expanded its 85 SOL graduation liquidity ([Marino et al., 2026](https://arxiv.org/html/2602.14860v1)).
  2. **Low VPIN / Inventory Exit Toxicity (`curve_inventory_exit_share <= 0.25`):** Ensures pre-migration bonding-curve buyers are holding rather than dumping into the first-60s AMM candle.
  3. **Opening Range Absorption Exception (`exit <= 0.40` AND `a_sol >= 700.0` AND `a_dd >= 0.97`):** If early profit-taking (`25%–40%` curve exit) is completely absorbed by massive institutional volume (`>= 700 SOL`) while price closes within `3%` of the 60-second high (`a_dd >= 0.97`), treat it as a textbook **Opening Range Breakout (`ORB`) absorption setup** and take the trade!

### Best Practice 3: Separate "Scalp Entries" from "Swing Continuations" via Pool Saturation Math
- **Trading Principle:** In swing trading, a stock or token needs sufficient liquidity to support institutional accumulation, **but if a pool is already over-saturated (`a_sol > 550 SOL` in the first 60 seconds), pushing it 20x higher requires an unrealistic amount of fresh SOL** ($\Delta y = y_{60}(\sqrt{20}-1) \approx 3.47 \times y_{60}$).
- **Implementation (The Goldilocks Reserve Discovery):**
  - **Scalp Tier (`tp = 5.0`, `+3.70 SOL`):** Default target for all valid setups with `85 <= a_sol < 180 SOL` or `score < 99.92th pct`, plus Tier 2 Adaptive Liquidity Catch setups (`score >= 0.125`, `a_sol >= 180`, `exit <= 0.05`).
  - **Saturated Mega-Pool Momentum Tier (`tp = 8.0`, `+6.70 SOL`):** When `score >= 99.92th pct`, `a_sol > 550 SOL`, and `exit <= 0.20`, cap the target at a realistic momentum multiple (`tp = 8.0`) rather than a 20x moonshot.
  - **Goldilocks Swing Tier (`180 <= a_sol <= 550 SOL`):** Deep enough to survive dips (`mean miss loss = -0.6755 SOL`), yet compact enough to explode 11x–20x when order flow is one-sided:
    - Moderate Hawkes OBI (`hawkes_obi_60s < 0.55`) $\to$ **Medium Swing (`tp = 11.0`, `+9.70 SOL`)**.
    - High Hawkes OBI (`hawkes_obi_60s >= 0.55`) $\to$ **Full Swing (`tp = 12.0..15.0` for Medium-Risk / High-Sharpe, or `tp = 20.0` for Max-Profit)**.

### Best Practice 4: Crowd-Breadth Breakout Confirmation (`a_wallets >= 110..120`)
- **Trading Principle:** In tape reading ([Luo et al., WWW 2026](https://arxiv.org/html/2601.08641v2)), a price spike driven by 5–10 wallets is easily manipulated by wash-trading bump bots, whereas a breakout backed by **110+ unique signing wallets in the first 60 seconds** (`a_wallets >= 110`) represents genuine viral retail participation.
- **Empirical Proof in Our Dataset:**
  - Filtering or stepping up on `a_wallets >= 120` (`STRAT-207`, `apex_ensemble_breadth_120wallets_tp20`) increases **37-fold CV win rate from `27.27%` to `35.29%` (`12/34` hits)** while keeping **21-fold OOS win rate at `75.00%` (`+10.10 SOL`)** and delivering **`+117.57 SOL` CV (`+127.67 SOL` combined)** with **`0.00 SOL` worst day**!
  - Even on tokens whose wallet reputation score is below the `99.92th` percentile step-up cut, if **`hawkes_obi_60s >= 0.75` AND `a_wallets >= 120` AND `curve_inventory_exit_share <= 0.05`**, upgrading from a `tp = 5.0` scalp to a **`tp = 15.0` swing breakout** (`Simons / Lynch Hawkes-Breadth Breakout`) boosts Ex-Best-1-Day PnL from `+21.57 SOL` to **`+31.57 SOL`**!

### Best Practice 5: Anti-Trap Tape Reading (Excluding 60-Second Flippers)
- **Trading Principle:** In short-term scalping, if the "smart money" whale you are copying is already selling into your entry candle, you are the exit liquidity ([Luo et al., WWW 2026, §4.3](https://arxiv.org/html/2601.08641v2)).
- **Implementation:** Track each early buyer's net position retention at `ts_rel = 60s` (`net_hold_ratio = (buy_sol - sell_sol) / buy_sol >= 0.75`) and require late-minute buy dominance (`a_late_buy_share >= 0.35`, i.e., buyers control $\ge 35\%$ of volume in seconds `45–60s`).

## 5. Risk-Reward Frontier: Comparing the 5 Short-Term Trading Archetypes

The table below compares the five promoted short-term trading archetypes from [`STRATEGIES_100_TRACKER.csv`](../../STRATEGIES_100_TRACKER.csv) across **Profit**, **Consistency (Ex-Best-1-Day)**, **Win Rate**, **Max Drawdown (Worst Day)**, and **Sharpe Ratio**:

| Short-Term Trading Archetype | Representative Strategy ID & Name | Target Horizon (`tp` Grid) | 37f CV PnL (SOL) | 21f OOS PnL (SOL) | 58f Total PnL (SOL) | 37f Ex-Best-1d (SOL) | CV Win% (`Hits/Takes`) | OOS Win% (`Hits/Takes`) | CV Worst Day (SOL) | CV Sharpe Ratio | Best Use Case |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1. Pure High-Sharpe Scalper** | `STRAT-111` (`persona_warren_buffett_moat_quality_tp5`) | Fixed Scalp `tp = 5` | `+31.43` | `+6.40` | `+37.83` | `+17.87` | `25.58%` (`11/43`) | `66.67%` (`2/3`) | **`+0.00`** | **`5.89`** | Ultra-conservative steady compounding; lowest variance. |
| **2. Conservative Momentum Scalper** | `STRAT-112` / `STRAT-130` (`persona_charlie_munger_inversion_veto_tp8`) | Scalp `tp = 5` + Momentum `tp = 8` | `+59.13` | `+10.10` | `+69.23` | `+21.57` | `27.27%` (`12/44`) | `75.00%` (`3/4`) | **`+0.00`** | **`4.82`** | High Sharpe (`4.82`) + nearly double the profit of pure `tp = 5`. |
| **3. Medium-Risk / High-Sharpe Swing (`tp=15` Cap)** | `STRAT-142` / `STRAT-213` (`citadel_low_vpin_orderflow_toxicity_tp15`) | `{5, 8, 11, 15}` (Caps max target at `15x`) | **`+100.13`** | **`+10.10`** | **`+110.23`** | **`+31.57`** | `27.27%` (`12/44`) | `75.00%` (`3/4`) | **`+0.00`** | **`4.46`** | **Ideal " ~100 Score + Medium Risk" Sweet Spot:** Hits `+100.13 SOL` CV / `+110.23 SOL` combined with higher Sharpe (`4.46`) and zero reliance on `20x` tail outliers! |
| **4. High-Precision Crowd-Breadth Swing** | `STRAT-207` (`apex_ensemble_breadth_120wallets_tp20`) | `{5, 8, 11, 15, 20}` + `a_wallets >= 120` | **`+117.57`** | **`+10.10`** | **`+127.67`** | `+27.01` | **`35.29%` (`12/34`)** | **`75.00%` (`3/4`)** | **`+0.00`** | `4.03` | Highest trade-level win rate (`35.29%` CV / `75.00%` OOS); prunes 10 low-breadth false positives. |
| **5. Multi-Horizon Barbell Champion (`EXP-024`)** | `STRAT-215` + `EXP-024` (`ai_hedge_fund_grand_council_adaptive_aggressive_catch`) | Tier 1 `{5, 8, 11, 15, 20}` + Tier 2 Scalp `tp = 5` | **`+125.45`** | **`+10.10`** | **`+135.55`** | **`+36.89`** | `26.98%` (`17/63`) | **`75.00%` (`3/4`)** | **`+0.00`** | `4.20` | **Maximum Total Profit & Active-Day Recall:** Combines Tier 1 swing step-ups with Tier 2 per-token scalps (`+36.89 SOL` Ex-Best-1d). |
