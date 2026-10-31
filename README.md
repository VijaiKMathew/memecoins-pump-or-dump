# Memecoins Pump or Dump

Kaggle competition workspace for the 2026 *Memecoins Pump or Dump* league.

**Competition:** [memecoins-pump-or-dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Metric:** sum of simulated PnL across 14 unseen daily windows (`2026-12-01` → `2026-12-14`)  
**Freeze:** `2026-11-30 23:59 UTC`

## Start Here

| Document | Purpose |
|---|---|
| [`docs/status/CURRENT_STATE.md`](docs/status/CURRENT_STATE.md) | **Start here** — authoritative champion (`EXP-018`), evidence, roadblocks, and 5-Basin Global Optima roadmap |
| [`AGENTS.md`](AGENTS.md) | Binding repository rules, data policy, failure log (`F-01`–`F-29`), and Global Leap architecture |
| [`docs/README.md`](docs/README.md) | Documentation map and canonical sources |
| [`docs/plans/TOP_50_LEADERBOARD_PLAN.md`](docs/plans/TOP_50_LEADERBOARD_PLAN.md) | Master execution plan, benchmark matrix, and Gold Medal Global Optima roadmap |
| [`docs/plans/TOP_50_TO_TOP_20_LONG_RUN_PLAN.md`](docs/plans/TOP_50_TO_TOP_20_LONG_RUN_PLAN.md) | Long-run campaign design from Top 50 → Top 20 → Top 10 (Gold Medal) |
| [`docs/plans/TOP_10_LEADERBOARD_RUNBOOK.md`](docs/plans/TOP_10_LEADERBOARD_RUNBOOK.md) | Tactical runbook for the Gold Medal (`> +31.38 SOL` Kaggle / `> +11.44 SOL` Bot League) breakthrough |
| [`docs/status/HARNESS_TRACKER.md`](docs/status/HARNESS_TRACKER.md) | Automated Global Leap & Harness² progression ledger (Local Optima vs. Global Optima) |
| [`docs/status/EXPERIMENTS.md`](docs/status/EXPERIMENTS.md) | Append-only experiment ledger (`EXP-000` → `EXP-019`) |
| [`docs/status/SUBMISSIONS.md`](docs/status/SUBMISSIONS.md) | Submission and live-result ledger |
| [`tasks/SYSTEM_CONTRACT.md`](tasks/SYSTEM_CONTRACT.md) | Autonomous Worker System Contract (`TASK_01`–`TASK_08`) |
| [`notebooks/README.md`](notebooks/README.md) | Notebook policy and current league notebooks |

## Current Champion (Certified Two-Window Safe Floor)

`rep_buyer_regime_bundle_gated_tp5` (**EXP-018**) — score tokens by `rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`, take at `tp = 5` when clearing the `99.8th` percentile of the 30-day training window, strictly gated by causal trailing 24h market activity (`rec_r >= 0.04`) and anti-Sybil Jito bundle filter (`bundled_buys_count <= 2.0`).
- **Current 37 embargoed folds (`2026-09-21 → 10-27`):** **+26.06 SOL**, 49 takes, 12 hits, **24.49% precision** (vs 21.28% cold-day break-even), worst day **−2.00 SOL** (cut down from −8.00 SOL).
- **Disjoint earlier 21 folds (`2026-08-30 → 09-19`):** **+2.40 SOL**, 7 takes, 2 hits, **28.57% precision**, worst day **−1.00 SOL** (flips the prior −31.29 / −22.79 SOL failure into positive out-of-sample replication).
- **Published Kernel:** [`notebooks/published/reputation_policy_cascade.ipynb`](notebooks/published/reputation_policy_cascade.ipynb) / [`notebooks/kernels/reputation_policy.py`](notebooks/kernels/reputation_policy.py) → published as `vijaikm/memecoins-early-buyer-reputation-policy` (51.1s CPU runtime, byte-identical output, linked on `@pumpfun_competition_bot`).

## Roadmap from Local Optima (`EXP-018`) to Global Optima (Gold Medal Top 10)

| Basin | Alpha Arm (`AlphaArm`) | Breakthrough Mechanism | Target Impact |
|---|---|---|---|
| **Basin 1** | `SYBIL_BUNDLE_GATE` | Jito bundle filter (`<= 2`) + Cross-venue curve exit gate (`curve_inventory_exit_share <= 0.25`) + Creator rug veto | Eliminates post-migration insider dumps; caps worst day at `−2.00 SOL` |
| **Basin 2** | `MULTI_BARRIER_STEPUP` | Regime-gated conjunctive step-up to `tp = 7` / `10` at `99.92th` pct + `a_sol >= 180 SOL` + $P(7 \mid 5) \ge 0.69$ | Breaks the `+3.70` single-barrier ceiling (`+5.70` to `+8.70` per hit) |
| **Basin 3** | `REGIME_ADAPTIVE` | Discrete causal 24h regime gate (`rec_r >= 0.04`) + late-minute order-flow recall (`a_late_buy_share >= 0.35`) | Solves `R1` cold-regime dormancy without trading bear droughts |
| **Basin 4** | `REPUTATION_BREADTH` | Full-participant 30d buyer roster + 1-hop burner Sybil graph propagation (`propagate_burner_reputation`) | Unmasks rotating smart-money burner cabals on active days |
| **Basin 5** | `ORTHOGONAL_CONSENSUS` | S6E10 Multi-Pillar Consensus + Miss-Recovery Regressor ($\mathbb{E}[\text{loss}\mid\text{miss}] > -0.75$) + `SCRC-I` gate | Pushes 37f CV **> +31.38 SOL** and 14d Bot PnL **> +11.44 SOL** (Gold Medal) |

## Repository Layout

| Path | Role |
|---|---|
| `src/qaggle/` | Shared library: metrics, features, reputation, EV engine, policy, Global Leap harness, agent session |
| `tools/eval/` | Baselines, walk-forward evaluators (`wf_rep`, `wf_stage2`, `wf_repcut`, `wf_ev2`), subgroup diagnostics |
| `tools/harness/` | `run_global_leap_harness.py`, `run_tree_search.py`, `track_harness_impact.py` |
| `tools/loop/` | `neighborhood_search.py` (Santa/Quantum-Circuit perturbation loop) & `merge_champion.py` |
| `tools/checks/` | Submission, pitfall, batch-invariance, promotion, and **two-window** gates |
| `tools/datasets/` | Data download, validation, and feature preparation |
| `notebooks/` | Notebook policy and categorised league notebooks |
| `docs/` | Plans, guides, research, status ledgers, and agent specifications (`TASK_01`–`TASK_08`) |
| `tasks/` | `SYSTEM_CONTRACT.md` & `RUNBOOK_WORKER.md` (Architect & Bricklayer 3-file / 5-step Flash TDD loop) |
| `tests/` | Unit and integration tests (111+ tests via `uv run pytest`) |

## Common Commands

```bash
uv sync
uv run pytest
uv run python tools/eval/metric.py --selftest
uv run python tools/harness/run_global_leap_harness.py --cycles 6
uv run python tools/harness/run_tree_search.py
uv run python tools/loop/neighborhood_search.py --max-evals 18
uv run python tools/loop/merge_champion.py
uv run python tools/checks/check_submission.py --file scratch/submission_baseline.csv
uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
uv run python main.py
```

## Working Rules

- Do not commit competition parquet files, `data/processed/`, `scratch/`, logs, or submissions.
- Every model must train inside the Kaggle run; no embedded weights or fitted artifacts.
- One token, one decision: no test-day ranking, test quantiles, daily buy caps, or test-fitted scaling.
- Use the current `sample_submission.csv` mint set; never hard-code a row count.
- Record every experiment and every submitted version in the status ledgers.
