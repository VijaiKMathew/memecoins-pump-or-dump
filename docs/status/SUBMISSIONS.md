# Submissions ledger (append-only)

| date | source | file | checks | walk-fwd | kafka/bot | notes |
|---|---|---|---|---|---|---|
| 2026-10-27 | `tools/eval/baseline.py` | `scratch/submission_baseline.csv` ✅ | check_submission + check_pitfalls pass | n/a (no decision) | — | all-zero baseline |

Note: scoring happens on the Telegram bot pipeline; 5 *failed* attempts/day
is the enforced limit (discussion 743975). Log every CSV promoted to
`submissions/` with its walk-forward table reference in EXPERIMENTS.md.

| 2026-10-28 | `scratch/submission_baseline.csv` | champion all-zero | pass | — | **57723410 LB 0.000** | champion submission |
| 2026-10-28 | `scratch/submission_exp003.csv` | EXP-003 EV policy | pass | −8.91 (6 folds) | **57723411 LB −3.647** | reverted; WF sign matched LB |
| 2026-10-27 | `scratch/submission_initial.csv` | creation-only LGBM P5 thr0.18 (other session) | pass | — | **57709532 LB +2.700** | best repo submission so far |
