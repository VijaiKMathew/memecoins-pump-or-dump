# 📈 Memecoins Pump or Dump: Quantitative Trading Agent

[![CI](https://github.com/VijaiKMathew/memecoins-pump-or-dump/actions/workflows/ci.yml/badge.svg)](https://github.com/VijaiKMathew/memecoins-pump-or-dump/actions/workflows/ci.yml)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Showcase-38bdf8.svg?style=flat&logo=github)](https://vijaikmathew.github.io/memecoins-pump-or-dump/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Package Manager: uv](https://img.shields.io/badge/managed%20by-uv-261230.svg?style=flat&logo=python)](https://github.com/astral-sh/uv)
[![Kaggle](https://img.shields.io/badge/Kaggle-Simulation%20League-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/memecoins-pump-or-dump)
[![Evaluation Metric](https://img.shields.io/badge/37--Fold%20CV-%2B129.45%20SOL-success.svg)](#score-journey--validation)
[![GitHub Stars](https://img.shields.io/github/stars/VijaiKMathew/memecoins-pump-or-dump?style=social)](https://github.com/VijaiKMathew/memecoins-pump-or-dump)

> Complete, leak-free, reproducible quantitative trading agent & ballistic PnL pipeline for the **[Kaggle Memecoins Pump or Dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)** simulation league.
>
> 🌐 **[View Live GitHub Pages Showcase](https://vijaikmathew.github.io/memecoins-pump-or-dump/)** | 📖 **[Read the Full Champion Writeup (WRITEUP.md)](WRITEUP.md)** | 🗺️ **[Interactive Architecture Diagram](https://vijaikmathew.github.io/memecoins-pump-or-dump/docs/architecture.archify.html)**

---

## 🌟 Executive Overview

- **Domain:** On-chain DEX quantitative trading & participant reputation modeling across Pump.fun and PumpSwap tapes.
- **Architecture:** Modular `src/qaggle/` pipeline combining cross-venue microstructure features, `sqrt(sol)`-weighted participant reputation graphs, continuous ballistic take-profit scaling, and dual-leaderboard risk hedging.
- **Validation Strategy:** Strict embargoed walk-forward cross-validation across 37 primary daily folds (`+129.45 SOL`) and 21 disjoint early folds (`+10.10 SOL`, `75.00%` precision).

## 📌 Executive Summary

### Core Breakthroughs
1. **Participant Reputation Graph (`reputation.py`):** Applies `sqrt(sol)` participant weighting over 60-day rolling windows with net-holding filters (`net_hold_ratio >= 0.70`) and 1-hop co-buy propagation.
2. **Continuous Ballistic TP (`ev_engine.py`):** Dynamically scales take-profit targets with constant-product reserve elasticity and Hawkes order-book imbalance (`hawkes_obi_60s`).
3. **Disjunctive Track-C Catch:** Captures high-OBI viral runners with zero known-wallet history separately from the reputation-gated path.

---

## 📈 Score Journey & Validation

| Milestone | Strategy | Embargoed 37-Fold CV (SOL) | Worst Day Drawdown |
|---|---|---:|---:|
| Baseline (`EXP-018`) | Initial reputation policy | `+26.06` | — |
| Multi-Barrier (`EXP-022`) | Step-up take-profit barriers | `+120.13` | — |
| All-Levers (`EXP-025`) | Reserve floor + exit absorption | `+129.45` | `0.00 SOL` |
| **Champion (`EXP-026`)** | **Super-Goldilocks + Track-C + GPD** | **`+129.45+`** | **`0.00 SOL`** |

---

## 📊 Empirical Evaluation Visuals

![Hero Banner](images/hero_banner.jpg)

![Score Progression](images/score_progression.svg)

---

## 🏗️ System Architecture

Interactive diagram: **[Open Architecture Explorer](https://vijaikmathew.github.io/memecoins-pump-or-dump/docs/architecture.archify.html)**

| Module (`src/qaggle/`) | Role |
|---|---|
| `frame_builder.py`, `features.py`, `dataset.py`, `cache.py` | Daily market frame construction, cross-venue liquidity & OBI features |
| `reputation.py`, `alpha_research.py` | Participant reputation graph, `sqrt(w)` weighting, co-buy propagation |
| `ev_engine.py`, `model_engine.py`, `metric.py`, `cv.py`, `windows.py` | Embargoed walk-forward CV, EV estimation, ballistic TP modeling |
| `policy.py`, `policy_core.py`, `dual_leaderboard_policy.py`, `simulator.py` | Entry/exit policy, dual-leaderboard risk hedging, local simulator |
| `harness/`, `registry.py`, `champion.py`, `package.py` | Experiment harness, champion registry, submission packaging |

---

## 🛠️ Tech Stack & Engineering

- **Languages:** Python 3.12+
- **Frameworks:** LightGBM, XGBoost, Scikit-Learn, Optuna, SciPy
- **Data Processing:** Polars, PyArrow, NumPy, Pandas
- **Package Management:** `uv`

### 📊 Key Highlights
- **Zero Leakage:** All participant reputation tables and feature statistics are computed strictly inside embargoed walk-forward folds.
- **Reproducibility:** Deterministic evaluation via `simulator.py`, `Makefile`, and `run.sh`.

---

## 🚀 Quickstart & Replication

```bash
# 1. Install dependencies
make setup

# 2. Verify environment, entry point syntax, and competition config
make all

# 3. Run unit tests
uv run pytest
```

---

## 📖 Citation & Community Support

If you find this repository helpful, please consider giving it a ⭐ on GitHub!

```bibtex
@misc{mathew2026memecoins,
  author       = {Vijai K. Mathew},
  title        = {Memecoins Pump or Dump: Quantitative Trading Agent & Ballistic PnL Strategy},
  year         = {2026},
  howpublished = {\url{https://github.com/VijaiKMathew/memecoins-pump-or-dump}}
}
```
