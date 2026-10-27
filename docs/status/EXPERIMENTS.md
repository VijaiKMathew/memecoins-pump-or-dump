# Experiments ledger (append-only)

<!-- Format:
## EXP-NNN · date · label
- hypothesis:
- change (exact diff / files):
- folds / walk-forward sum-PnL (per-fold table):
- seed spread:
- verdict: promoted / reverted / inconclusive
- mechanism ("why"):
-->

## EXP-000 · 2026-10-27 · baseline_all_zero
- hypothesis: skipping every token is legal and scores 0; it is the floor.
- change: `tools/eval/baseline.py` all-zero CSV.
- verdict: promoted (champion by default, `CHAMPION.json`).
- mechanism: payoff of `tp=0` is exactly 0.

## EXP-001 · 2026-10-27 · fixed-tp frontier, walk-forward folds live
- hypothesis: a no-information fixed tp cannot be profitable; the metric punishes unconditional entry.
- change: replaced `tools/eval/walkforward.py` placeholder with real daily embargoed folds (labels only: 66 days, archive+train, 38,448 rows; eval day from `mt`, train = `mt <= day_start − 7200`); policies `fixed:5`, `fixed:max`, `hourly_p@oof` (2h-bucket EV, margin grid on train tail).
- folds: `scratch/walkforward_results.csv` (65 eval folds).
- result: fixed:5 sumPnL=−21025.8 (0/65 green); fixed:max=0.0; hourly_p=0.0.
- verdict: promoted as the no-information line; tape-free policy champion remains all-zero.
- mechanism: unconditional tp=5 loses ~0.65/token avg; EV-argmax with p≈prior has EV ≤ margin nearly always.

## EXP-002 · 2026-10-27 · daily automation + newest-day-only tape fetch
- hypothesis: keeping only the freshest missing day's parquets satisfies the daily data job without the 18GB backfill.
- change: `tools/ops/daily_automation.py` → `tools/datasets/day_tapes.py --newest-missing` (works newest→older, stops at first complete day); `--backfill-all` retained but not scheduled.
- verdict: promoted; fetched day 2026-10-26 only (~220MB), stale 1.4GB removed.
- mechanism: incremental size-match skip; `.part` + verify before move.
