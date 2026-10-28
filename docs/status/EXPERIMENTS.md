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

## EXP-003 · 2026-10-28 · tape snapshot features + per-level EV
- hypothesis: token-local first-60s microstructure + launch metadata ranked by per-level LGBM reaches positive sum-PnL.
- change: `src/qaggle/features.py` (curve + AMM-minute + launch blocks, ~44 features, causal windows ts_rel<0 / [0,60]); `tools/eval/exp003_train_eval.py` (per-level reach classifiers {3,5,8} 2-seed + per-level miss-payoff regressor, EV argmax, fixed margin).
- data: 8 tape days (2026-10-19..26), 2.4k train tokens, walk-forward folds on 10-20..10-25.
- folds: sum −8.91, worst −8.90, 6 folds (margins 0.25/0.4/0.6/0.8/1.0 → −8.9/−15.1/−15.1/−11.5/−16.5). LB on visible day: −3.647 (ref 57723411).
- verdict: **reverted** (champion unchanged: all-zero). Infrastructure promoted.
- mechanism: token-local features alone rank too weakly vs the ~17% break-even at tp=3..8 with only 8 days of history; EV argmax with weak p still takes 11–32/day. Direction matches WF (−8.9 vs −3.6), so the fold harness is honest.
