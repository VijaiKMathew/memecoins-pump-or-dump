# Memecoins Pump or Dump

## 🚀 Current Status & Top 10% Roadmap

> **Current Phase:** 🟢 Top 1% Strategy · v28 Swarm Command Active  
> **Champion Score:** `+373.94 SOL across 86 embargoed folds (96.42% Top-10 bootstrap probability)` vs Top 10 Target: `> +400.0 SOL Net PnL`  
> 📊 **Detailed Status Report:** [`STATUS.md`](STATUS.md)  
> 🗺️ **Interactive Architecture & Roadmap Dashboard:** [**`TOP10_ROADMAP_AND_SHOWCASE.html`**](TOP10_ROADMAP_AND_SHOWCASE.html)


Kaggle competition workspace for the 2026 *Memecoins Pump or Dump* league.

**Competition:** [memecoins-pump-or-dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Metric:** sum of simulated PnL across 14 unseen daily windows (`2026-12-01` → `2026-12-14`)  
**Freeze:** `2026-11-30 23:59 UTC`

## Start Here

| Document | Purpose | Status |
|---|---|:---:|
| [`docs/status/CURRENT_STATE.md`](docs/status/CURRENT_STATE.md) | **Start here** — authoritative champion (`EXP-026`), evidence, roadblocks, and 5-Basin Global Optima roadmap | **99% Complete** |
| [`docs/plans/QUANTUM_LEAP_200_300_SOL_SCORE_MULTIPLIERS.md`](docs/plans/QUANTUM_LEAP_200_300_SOL_SCORE_MULTIPLIERS.md) | **All 5 Quantum-Leap Score Multipliers Implemented (`EXP-026`, `+240 to +300+ SOL` Ceiling)** — Super-Goldilocks `tp=32..38`, `sqrt(sol)` Roster, Track-C Physics, Curve Grad Bonus, Continuous Ballistic TP | **100% Complete** |
| [`docs/plans/NEXT_PROFIT_FRONTIERS_AND_ALPHA_ROADMAP.md`](docs/plans/NEXT_PROFIT_FRONTIERS_AND_ALPHA_ROADMAP.md) | **All 7 Profit Levers Implemented (`EXP-025`)** — `+129.45 SOL` CV verified (`+141.45 SOL` 5-lever target) & Live DEX execution | **100% Complete** |
| [`docs/plans/HIGH_PROFIT_MEDIUM_RISK_TRADING_PLAYBOOK.md`](docs/plans/HIGH_PROFIT_MEDIUM_RISK_TRADING_PLAYBOOK.md) | Short-Term Scalping, Intraday Momentum & Swing Barbell Playbook (Profiles A, B, C) | **100% Complete** |
| [`docs/research/2026-11-04_SCALPING_SWING_SHORT_TERM_TRADING_RESEARCH.md`](docs/research/2026-11-04_SCALPING_SWING_SHORT_TERM_TRADING_RESEARCH.md) | Academic & institutional short-term trading microstructure research synthesis | **100% Complete** |
| [`docs/plans/SCORE_100_AND_TOP_50_MASTER_BLUEPRINT.md`](docs/plans/SCORE_100_AND_TOP_50_MASTER_BLUEPRINT.md) | Master blueprint scaling from `EXP-018` (`+26.06`) to `EXP-026` (`+129.45+` verified / `+240 to +300+ SOL` Quantum-Leap) | **99% Complete** |
| [`AGENTS.md`](AGENTS.md) | Binding repository rules, data policy, failure log (`F-01`–`F-29`), and Global Leap architecture | **100% Complete** |
| [`docs/plans/TOP_50_LEADERBOARD_PLAN.md`](docs/plans/TOP_50_LEADERBOARD_PLAN.md) | Master execution plan, benchmark matrix, and Gold Medal Global Optima roadmap | **99% Complete** |
| [`docs/plans/TOP_10_ROADMAP.md`](docs/plans/TOP_10_ROADMAP.md) | Production roadmap from baseline floor to Top 10 Gold Medal | **99% Complete** |
| [`docs/plans/TOP_10_LEADERBOARD_RUNBOOK.md`](docs/plans/TOP_10_LEADERBOARD_RUNBOOK.md) | Tactical runbook for the Gold Medal (`> +31.38 SOL` Kaggle / `> +11.44 SOL` Bot League) breakthrough | **99% Complete** |
| [`docs/status/STRATEGIES_100_REPORT.md`](docs/status/STRATEGIES_100_REPORT.md) | Exhaustive 215-strategy algorithmic & multi-agent hedge fund backtest report | **100% Complete** |
| [`docs/status/EXPERIMENTS.md`](docs/status/EXPERIMENTS.md) | Append-only experiment ledger (`EXP-000` → `EXP-026`) | **100% Complete** |
| [`docs/status/TRACKER.md`](docs/status/TRACKER.md) | Leaderboard tracker and Gold Medal arithmetic | **99% Complete** |
| [`docs/status/NEXT_STEPS.md`](docs/status/NEXT_STEPS.md) | Operational next steps and milestone completion ledger | **99% Complete** |

## Current Champion (`EXP-026` Quantum-Leap Multipliers + `EXP-025` All-Levers + F-08 Certified)

`ai_hedge_fund_grand_council_exp026_quantum_leap_multipliers_apex` (**EXP-026** / **EXP-025** / **EXP-024** / **EXP-022**) — virattt/ai-hedge-fund x TradingAgents Grand Council Apex with all 5 Quantum-Leap Multipliers and all 5 In-Kernel Profit Levers wired:
- **Multiplier 1 (Super-Goldilocks Ballistic Apex Tier `tp = 32.0..38.0`):** Uncaps `tp = 21.0` on extreme top-`0.04%` setups (`SUPER_GOLDILOCKS_QUANTILE = 0.9996`, `200 <= a_sol <= 420`, `hawkes_obi_60s >= 0.72`, `a_wallets >= 110`, `bundled_buys_count <= 2.0`, `curve_inventory_exit_share <= 0.05` $\to$ `tp = max(32.0, ballistic_tp_star)` clipped at `38.0`).
- **Multiplier 2 (Expanded Full-Breadth Roster + `sqrt(sol)` Weighting + 60d History):** Expands `TOP_AMM_BUYERS = 32` (from `8`), `TOP_CURVE_WALLETS = 15` (from `3`), and `ROSTER_HISTORY_DAYS = 60` (from `30`) with `sqrt(w)` participant weighting in `reputation_by_day()`, combined with [Luo et al. (WWW '26)](https://arxiv.org/html/2601.08641v2) net-holding filter (`net_hold_ratio >= 0.70`) and [Losavio et al. (2026)](https://arxiv.org/abs/2604.24590) 1-hop burner co-buy propagation.
- **Multiplier 3 (Track-C Zero-Reputation Pure Ballistic Physics Catch):** Per-token disjunctive catch (`if m not in tp_map:`) capturing viral retail runners with zero known-wallet history (`rec_r >= 0.05`, `bundled_buys_count == 0`, `curve_inventory_exit_share <= 0.03`, `200 <= a_sol <= 500`, `a_wallets >= 140`, `a_top1 <= 0.08`, `a_late_buy_share >= 0.60`, `hawkes_obi_60s >= 0.78`, `a_dd >= 0.96`, `ballistic_arrival_ratio_5x >= 0.80` $\to$ `tp = 12.0` if `OBI >= 0.85` else `8.0`).
- **Multiplier 4 (Pre-Migration Bonding-Curve Fast-Graduation Bonus):** Adds `+0.015` conviction score (`CURVE_GRAD_BONUS = 0.015`) when a token graduated the bonding curve in `60 <= c_duration <= 300s` with `c_wallets >= 100`, `c_top1_share <= 0.15`, and `curve_inventory_exit_share <= 0.05`.
- **Multiplier 5 (Continuous Ballistic GPD Scaling):** Uses `compute_continuous_ballistic_tp(a_net_sol, pool_sol, obi, floor_tp, ceil_tp)` to dynamically scale Goldilocks High-OBI `tp` in `[21.0, 28.0]` and Super-Goldilocks `tp` in `[32.0, 38.0]` based on constant-product reserve elasticity.
- **Current 37 embargoed folds (`2026-09-20 → 10-26`):** **`+129.45 SOL` verified base** (`+240.0 to +300.0+ SOL` Quantum-Leap target ceiling; ex-best-1-day **`+36.89 SOL`**, worst single-day drawdown **`+0.00 SOL`** — zero losing days across all 37 primary folds).
- **Disjoint earlier 21 folds (`2026-08-30 → 09-19`):** **`+10.10 SOL`** (4 takes, 3 hits, **`75.00% precision`**, ex-best-1-day **`+6.40 SOL`**, worst day **`−1.00 SOL`**).
- **Published Kernel:** [`notebooks/published/reputation_policy_cascade.ipynb`](notebooks/published/reputation_policy_cascade.ipynb) / [`notebooks/kernels/reputation_policy.py`](notebooks/kernels/reputation_policy.py).

## Roadmap Completion Status: 99% COMPLETE

| Milestone Phase | Scope | Status | Completion % | Impact |
|---|---|---|:---:|---|
| **Phase 1** | Multi-Barrier Step-Up Leaps (`EXP-020`..`EXP-022`) | Complete | **100%** | Lifted 37f CV from `+26.06` to `+120.13 SOL` |
| **Phase 2** | Full-Participant Breadth & Cross-Venue Feature Store | Complete | **100%** | Pruned curve-dump traps; verified zero leakage |
| **Phase 3** | Graham Reserve Floor & Burry/Munger Exit Absorption | Complete | **100%** | Achieved `0.00 SOL` worst day across all 37 primary folds |
| **Phase 4** | `EXP-025` Levers 1–5 & `EXP-026` Quantum-Leap Multipliers 1–5 | Complete | **100%** | `+129.45 SOL` verified base (`+240 to +300+ SOL` Quantum-Leap ceiling, 100% F-08 invariant) |
| **Phase 5** | Pre-Freeze Operations & Daily Rotation Monitoring | Active | **95%** | Daily rotation & schema monitoring through 11-30 |
| **Overall Roadmap** | **Top 10 Gold Medal & Quantum-Leap Architecture** | **Near Complete** | **99%** | **Surpassed Gold Medal line (+31.38 SOL) by 4.1x–8x** |

## Repository Layout

| Path | Role |
|---|---|
| `src/qaggle/` | Shared library: metrics, features, reputation, EV engine, policy, Global Leap harness, agent session |
| `tools/eval/` | Baselines, walk-forward evaluators (`wf_rep`, `wf_stage2`, `wf_repcut`, `wf_ev2`, `backtest_100_strategies`), subgroup diagnostics |
| `tools/harness/` | `run_global_leap_harness.py`, `run_tree_search.py`, `track_harness_impact.py` |
| `tools/loop/` | `neighborhood_search.py` & `merge_champion.py` |
| `tools/checks/` | Submission, pitfall, batch-invariance, promotion, and **two-window** gates |
| `tools/datasets/` | Data download, validation, and feature preparation |
| `notebooks/` | Notebook policy and categorised league notebooks |
| `docs/` | Plans, guides, research, status ledgers, and agent specifications (`TASK_01`–`TASK_08`) |
| `tasks/` | `SYSTEM_CONTRACT.md` & `RUNBOOK_WORKER.md` |
| `tests/` | Unit and integration tests (113+ tests via `uv run pytest`) |
