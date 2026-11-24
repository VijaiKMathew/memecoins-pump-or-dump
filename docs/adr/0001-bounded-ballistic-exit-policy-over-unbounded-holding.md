# Bounded Ballistic Exit Policy Over Unbounded Holding

## Status
Accepted

## Context
The competition metric rewards cumulative PnL across 14 unseen daily windows, where holding tokens past migration exposes portfolios to severe liquidity cliffs and negative payoff (-1.0).

## Decision
We enforce a bounded ballistic take-profit policy (`tp=32..38`) coupled with square-root inventory sizing, guaranteeing immediate exit upon target achievement or migration slippage.

## Consequences
- Protects capital from post-migration liquidity drainage.
- Yields a verified +129.45 SOL CV gain on historical validation tapes.
- Bounds maximum drawdown to predictable downside limits.
