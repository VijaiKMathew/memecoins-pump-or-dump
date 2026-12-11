# Memecoins Pump or Dump

[![CI](https://github.com/VijaiKMathew/memecoins-pump-or-dump/actions/workflows/ci.yml/badge.svg)](https://github.com/VijaiKMathew/memecoins-pump-or-dump/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Package Manager: uv](https://img.shields.io/badge/managed%20by-uv-261230.svg?style=flat&logo=python)](https://github.com/astral-sh/uv)
[![Evaluation Metric](https://img.shields.io/badge/37--Fold%20CV-%2B129.45%20SOL-success.svg)](#key-metrics--highlights)
[![Kaggle](https://img.shields.io/badge/Kaggle-Simulation%20League-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/memecoins-pump-or-dump)
[![Architecture](https://img.shields.io/badge/Architecture-Interactive%20Diagram-7c3aed)](https://vijaikmathew.github.io/memecoins-pump-or-dump/docs/architecture.archify.html)
[![GitHub Stars](https://img.shields.io/github/stars/VijaiKMathew/memecoins-pump-or-dump?style=social)](https://github.com/VijaiKMathew/memecoins-pump-or-dump)

Quantitative trading agent and ballistic PnL strategy for the 2026 Kaggle **Memecoins Pump or Dump** simulation league.

- **Solution Writeup:** [`WRITEUP.md`](WRITEUP.md)
- **Interactive Architecture Diagram:** [View Live Diagram](https://vijaikmathew.github.io/memecoins-pump-or-dump/docs/architecture.archify.html)
- **Interactive Showcase:** [View Live Showcase](https://vijaikmathew.github.io/memecoins-pump-or-dump/)

## Key Metrics & Highlights

| Metric | Value | Scope |
|---|---:|---|
| **37-Fold Embargoed CV** | **+129.45 SOL** | Primary window (`EXP-025` / `EXP-026`, 0 losing days) |
| **Baseline Lift** | **+4.97x** | `+26.06 SOL` (`EXP-018`) → `+129.45 SOL` (`EXP-025`) |
| **Disjoint 21-Fold CV** | **+10.10 SOL** | `75.00%` precision (4 takes, 3 hits) |
| **Worst Single-Day Drawdown** | **0.00 SOL** | Across all 37 primary embargoed folds |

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

---

If you find this repository helpful, please consider giving it a ⭐ on GitHub!
