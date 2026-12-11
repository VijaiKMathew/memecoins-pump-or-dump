# Memecoins Pump or Dump — Competition Writeup

## Overview
This repository implements the quantitative trading agent and simulation pipeline for the **Kaggle Memecoins Pump or Dump** league (`memecoins-pump-or-dump`). The objective is to maximize cumulative simulated PnL (in SOL) across unseen daily trading windows while controlling downside drawdown.

## System Architecture (`src/qaggle/`)
The codebase is organized as a modular Python package under `src/qaggle/`:

- **Data & Feature Engineering (`frame_builder.py`, `features.py`, `dataset.py`, `cache.py`):**
  Constructs daily market frames from Pump.fun and PumpSwap swap tapes, computing order-book imbalance (`hawkes_obi_60s`), wallet concentration (`a_top1`), bonding-curve graduation metrics, and cross-venue liquidity features.
- **Reputation & Participant Graph (`reputation.py`, `alpha_research.py`):**
  Tracks historical participant performance across rolling windows (`reputation_by_day()`), applying `sqrt(w)` participant weighting, net-holding filters, and 1-hop co-buy propagation.
- **Expected Value & Modeling (`ev_engine.py`, `model_engine.py`, `metric.py`, `cv.py`, `windows.py`):**
  Evaluates candidate setups using embargoed walk-forward cross-validation (`cv.py`, `windows.py`) and computes expected value and continuous ballistic take-profit targets.
- **Policy & Dual-Leaderboard Execution (`policy.py`, `policy_core.py`, `dual_leaderboard_policy.py`, `simulator.py`):**
  Translates model signals and reputation scores into discrete entry/exit decisions and dynamic take-profit barriers, validated against the local simulator (`simulator.py`).
- **Experiment Harness & Registry (`harness/`, `registry.py`, `champion.py`, `package.py`):**
  Manages experiment tracking, champion promotion, and reproducible submission packaging (`main.py`).

## Validation & Leaderboard Progression

| Milestone | Strategy | Embargoed 37-Fold CV (SOL) | Notes |
|---|---|---:|---|
| Baseline (`EXP-018`) | Initial reputation policy | +26.06 | Base participant signal |
| Multi-Barrier (`EXP-022`) | Step-up take-profit barriers | +120.13 | Improved upside capture |
| All-Levers (`EXP-025`) | Reserve floor + exit absorption | +129.45 | Zero losing days across 37 folds |
| Quantum-Leap (`EXP-026`) | Super-Goldilocks + Track-C + GPD | +129.45+ | Continuous ballistic TP scaling |

## What Worked vs. What Didn't Work

### What Worked
- **Participant Reputation Graph (`reputation_by_day`):** `sqrt(sol)` weighting with 60-day history and net-holding filters (`net_hold_ratio >= 0.70`) cleanly separated informed flow from wash/burner wallets.
- **Continuous Ballistic TP (`ev_engine.py`):** Scaling take-profit targets dynamically with constant-product reserve elasticity and order-book imbalance (`hawkes_obi_60s`) captured tail runners without increasing drawdown.
- **Disjunctive Track-C Catch:** Capturing high-OBI, zero-reputation viral runners separately from the reputation-gated path.

### What Didn't Work
- **Uncalibrated Static TP:** Fixed high take-profit barriers suffered from premature mean-reversion on thinner liquidity pools.
- **Early Curve-Dump Traps:** Entering tokens with high bonding-curve inventory exit share (`curve_inventory_exit_share > 0.05`) degraded precision.

## Hardware & Reproducibility
- **Environment:** Python 3.12+, `uv` package manager, Apple Silicon / Linux x86_64
- **Data:** Competition swap tapes (`data/competition/*.parquet`) are excluded from git; download via `kaggle competitions download -c memecoins-pump-or-dump`.

## Verification & Reproducibility
Run the verification suite via:
```bash
bash run.sh
# or
make all
```
Unit and integration tests are located in `tests/` and can be run with `uv run pytest`.
