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
  Manages experiment tracking, champion promotion, and reproducible submission packaging (`main.py`, `submission.csv`).

## Verification & Reproducibility
Run the verification suite via:
```bash
bash run.sh
# or
make all
```
Unit and integration tests are located in `tests/` and can be run with `uv run pytest`.
