# Memecoins Pump or Dump

Kaggle competition workspace for the 2026 *Memecoins Pump or Dump* league.

**Competition:** [memecoins-pump-or-dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Metric:** sum of simulated PnL across 14 unseen daily windows  
**Freeze:** 2026-11-30 23:59 UTC

## Start Here

| Document | Purpose |
|---|---|
| [`docs/status/CURRENT_STATE.md`](docs/status/CURRENT_STATE.md) | **Start here** — champion, evidence, roadblocks, next steps |
| [`AGENTS.md`](AGENTS.md) | Binding repository rules, data policy, failure log |
| [`docs/README.md`](docs/README.md) | Documentation map and canonical sources |
| [`docs/plans/TOP_50_LEADERBOARD_PLAN.md`](docs/plans/TOP_50_LEADERBOARD_PLAN.md) | Current execution plan and promotion gates |
| [`docs/status/TOP_50_ROADBLOCKS.md`](docs/status/TOP_50_ROADBLOCKS.md) | Current blockers and go/no-go criteria |
| [`docs/status/EXPERIMENTS.md`](docs/status/EXPERIMENTS.md) | Append-only experiment ledger |
| [`docs/status/SUBMISSIONS.md`](docs/status/SUBMISSIONS.md) | Submission and live-result ledger |
| [`notebooks/README.md`](notebooks/README.md) | Notebook policy and current league notebooks |

## Current Champion

`rep_buyer_plus_best_top0.2pct_tp5` (EXP-011) — buy at `tp = 5` when the token's early buyers
have a track record of reaching 5x, and only in the top 0.2% of the 30-day training window.
**+26.56** over 37 embargoed walk-forward folds, **+32.86** on a disjoint earlier window, 23.6%
precision against a 21.3% cold-day break-even.
Notebook: [`notebooks/published/reputation_policy_cascade.ipynb`](notebooks/published/reputation_policy_cascade.ipynb)
→ published as `vijaikm/memecoins-early-buyer-reputation-policy`.

## Repository Layout

| Path | Role |
|---|---|
| `src/qaggle/` | Shared library: metrics, features, reputation, EV engine, submission packaging |
| `tools/eval/` | Baselines, walk-forward evaluators (`wf_rep`, `wf_stage2`, `wf_repcut`, `wf_ev2`), calibration sweeps and experiment runners |
| `tools/eval/experiments/` | Snapshot, reputation, and benchmark experiment runners |
| `tools/checks/` | Submission, pitfall, batch-invariance and **promotion** gates |
| `tools/datasets/` | Data download, validation, and feature preparation |
| `notebooks/` | Notebook policy and categorised league notebooks |
| `notebooks/analysis/` | EDA and forensic analysis notebooks |
| `notebooks/kernels/` | Self-contained cascade and kernel sources |
| `notebooks/pipelines/` | Reusable submission pipeline scripts |
| `notebooks/published/` | Published Kaggle kernel source of truth |
| `notebooks/reference/` | Original organiser notebooks retained for provenance |
| `docs/` | Plans, guides, research, status ledgers, and agent specifications |
| `tests/` | Unit and integration tests |
| `data/` | Local competition data and processed features; ignored by git |

## Common Commands

```bash
uv sync
uv run pytest
uv run python tools/eval/metric.py --selftest
uv run python tools/eval/walkforward.py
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
