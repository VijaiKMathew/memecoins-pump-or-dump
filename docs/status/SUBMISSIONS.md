# Submissions ledger (append-only)

| date | source | file | checks | walk-fwd | kafka/bot | notes |
|---|---|---|---|---|---|---|
| 2026-10-27 | `tools/eval/baseline.py` | `scratch/submission_baseline.csv` ✅ | check_submission + check_pitfalls pass | n/a (no decision) | — | all-zero baseline |

Note: scoring happens on the Telegram bot pipeline; 5 *failed* attempts/day
is the enforced limit (discussion 743975). Log every CSV promoted to
`submissions/` with its walk-forward table reference in EXPERIMENTS.md.
