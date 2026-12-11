# Memecoins Pump or Dump

Quantitative trading agent and ballistic PnL strategy for the 2026 Kaggle **Memecoins Pump or Dump** simulation league.

- **Competition:** [memecoins-pump-or-dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)
- **Metric:** Sum of simulated PnL (SOL) across 14 unseen daily windows
- **Solution Writeup:** [`WRITEUP.md`](WRITEUP.md)
- **Interactive Architecture Diagram:** [View Live Diagram](https://vijaikmathew.github.io/memecoins-pump-or-dump/docs/architecture.archify.html)
- **Interactive Showcase:** [View Live Showcase](https://vijaikmathew.github.io/memecoins-pump-or-dump/)

## Architecture Overview

The core library lives in [`src/qaggle/`](src/qaggle/):

| Module | Role |
|---|---|
| `frame_builder.py`, `features.py`, `dataset.py`, `cache.py` | Daily market frame construction, cross-venue liquidity & OBI features |
| `reputation.py`, `alpha_research.py` | Participant reputation graph, `sqrt(w)` weighting, co-buy propagation |
| `ev_engine.py`, `model_engine.py`, `metric.py`, `cv.py`, `windows.py` | Embargoed walk-forward CV, EV estimation, ballistic TP modeling |
| `policy.py`, `policy_core.py`, `dual_leaderboard_policy.py`, `simulator.py` | Entry/exit policy, dual-leaderboard risk hedging, local simulator |
| `harness/`, `registry.py`, `champion.py`, `package.py` | Experiment harness, champion registry, submission packaging |

## Quickstart

```bash
# Install dependencies
make setup

# Verify environment, entry point syntax, and competition config
make all

# Run tests
uv run pytest
```

## Repository Structure

- `src/qaggle/` — Core quantitative research, policy, and simulation library
- `configs/` — Competition and agent configuration files
- `notebooks/` — League notebooks and published kernels
- `docs/` — Architecture diagrams, plans, research notes, and status ledgers
- `reports/` — Strategy backtest reports and HTML showcases
- `tests/` — Unit and integration test suite
- `main.py` — Primary entry point
- `WRITEUP.md` — Competition methodology and architecture writeup
