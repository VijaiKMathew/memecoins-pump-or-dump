# Memecoins Simulation & Quantitative DEX Context

Event-driven quantitative DEX market simulation context optimizing cumulative PnL across daily token liquidity curves.

## Language

### Execution & Liquidity Curves

**Ballistic Take-Profit**:
A dynamic exit policy triggered upon token liquidity migration to secondary Automated Market Maker (AMM) pools.
_Avoid_: Profit target, limit order, exit cap

**Sustained Max Multiplier**:
The maximum trade price sustained after trimming the top 1% outlier trades to accurately model real execution slippage.
_Avoid_: Peak price, highest tick, raw high

**Liquidity Cliff**:
The catastrophic price and liquidity collapse occurring when early holders withdraw capital post-migration.
_Avoid_: Rug pull, dump phase, crash

**Curve-Bonding Trajectory**:
The sub-minute price trajectory governing pre-migration swap transactions on the bonding curve.
_Avoid_: Pre-sale curve, early volume, token birth

### Portfolio & Risk Management

**Square-Root Inventory Sizing**:
A non-linear capital allocation heuristic allocating position sizes proportional to the square root of pool liquidity.
_Avoid_: Fixed sizing, Kelly bet, flat position

**Execution Gate**:
A sub-second event loop condition determining whether trade entry is permitted prior to migration+60s.
_Avoid_: Entry check, filter, trigger
