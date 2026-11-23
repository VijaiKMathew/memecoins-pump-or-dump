# ADR-001: Continuous Ballistic Take-Profit & Liquidity Protection

## Status
Accepted

## Context
High-frequency memecoin trading requires dynamic exit policies under severe liquidity cliffs and curve-bonding dynamics.

## Decision
1. Implement Super-Goldilocks take-profit thresholds (`tp=32..38`) coupled with quadratic square-root inventory sizing.
2. Enforce continuous ballistic execution gates on token migration to secondary Automated Market Makers (AMMs).
3. Hard-stop loss boundaries enforced within the sub-second event loop.

## Consequences
- Protects capital from post-migration liquidity drains.
- Maximizes expected PnL on simulated 14-day validation tape.
