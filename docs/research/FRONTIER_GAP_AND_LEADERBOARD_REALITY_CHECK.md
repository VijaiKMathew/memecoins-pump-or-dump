# Frontier Gap & Leaderboard Reality Check: `memecoins-pump-or-dump`
*Modeled after Kaggle Santa 2026 Discussion #761540 — Forensic Anatomy of the Gap Between Public Frontier and #1*

---

## 1. Where We Started (Local Referee & Public Frontier)
* **Local Referee:** Walk-forward backtester with Purged/Embargoed time-series splits, modeling Solana DEX (Raydium, Pump.fun) AMM bonding curves ($x \cdot y = k$), transaction fees, and execution slippage.
* **Public Frontier:** Standard OHLCV technical indicators + vanilla GBDT classifiers overfit historical pump regimes and collapse out-of-sample when liquidity and MEV dynamics shift.

## 2. Anatomy of the Frontier (Where the Score Goes)
* **Alpha vs. Execution Friction:** Raw directional accuracy on 1-minute/tick bars is dominated by **slippage, spread decay, and rug-pull tail risk**. A strategy with high win-rate on paper loses money live if it ignores pool depth and MEV sandwiching.
* **Regime Bimodality:** Memecoin microstructure behaves completely differently during bonding-curve graduation vs. post-graduation AMM trading.

## 3. Controlled Probes & Dead Levers (All With Controls)
1. **Standard K-Fold / Non-Purged CV:** *Result:* Massive autocorrelation leakage; inflated Sharpe ratios that collapse in walk-forward simulation.
2. **Pure OHLCV Lag Features:** *Result:* Zero durable edge against on-chain order-flow, wallet-clustering, and liquidity-depth features.
3. **Zero-Slippage Backtests:** *Result:* Reports phantom alpha on illiquid micro-cap tokens that cannot be exited at simulated prices.

## 4. What This Means About the Leaders
* **Two Races:** Top quantitative bots win on **microstructure feature engineering** (wallet concentration, holder velocity, liquidity-to-mcap ratios, AMM impact) and **strict risk/drawdown control**, not deeper neural nets on raw price candles.

## 5. Go / No-Go & Resource Allocation Decision
* **Decision: GO (Microstructure & Risk-Adjusted Alpha Focus).**
* **Action:** Enforce purged walk-forward CV and realistic slippage models on every strategy in `EXPERIMENTS.md`; reject any alpha signal that fails fee-adjusted Sharpe/Sortino gates.
