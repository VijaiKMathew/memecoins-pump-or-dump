# Gold-medal playbook — Memecoins Pump or Dump
> **Historical snapshot** (written 2026-10-27); the current picture is [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md).


**Created:** 2026-10-27
**Last updated:** 2026-10-27
**Version:** 1.0

**Audience:** someone who already runs the starter guide and wants the
operating system that actually medals in prediction/trading-hybrid Kaggle
community contests.
**Companions:** `2026-10-27-first-4-weeks-plan.md`,
`2026-10-27-competition-harness-playbook.md`.

This competition is closer to a **risk-managed selection problem** than to a
cost-shrinking contest: per token you either skip (0) or underwrite a
capped-downside / asymmetric-upside bet. Gold teams here behave like prop
desks, not model zoos.

## 1. What a gold team actually is

Four jobs kept separate; one person can wear all four hats, never in one
notebook:

| role | job | this repo |
|---|---|---|
| scout | measure what separates tokens that sustain a high `max_x` from rest | notebooks, `docs/status/EXPERIMENTS.md` |
| engineer | change one feature/threshold at a time, measure cheaply | `src/qaggle/`, day-parquet scripts |
| falsifier | try to kill the candidate before it is loved | `tools/checks/check_pitfalls.py` + walk-forward folds |
| assembler | promote only validated improvements, keep `CHAMPION.json` current | `CHAMPION.json`, `submissions/`, `main.py` |

The falsifier is the scarce seat. In this competition its questions are:
does the gain survive leave-a-week-out? does it survive deleting the top-5
token-days (the trimming rule in the metric hints the field's tail is
fragile)? would the policy still pick the same `tp` if I shuffle
which tokens existed?

## 2. Where the edge plausibly lives

Rank hypotheses by how much of the payoff surface they touch:

1. **Selection, not tp-precision.** The payoff is 0 unless the token
   sustains `tp`. Accuracy of "will it run" dominates the exact integer
   choice. Spend compute on the ranking signal, not the tp calculator.
2. **Pre-migration tape behavior.** The 60s entry window is fixed; the
   information is in the pumpswap/pumpfun swap flow *before* migration.
   Volume acceleration, sell pressure decay, trade-size concentration.
3. **Loss-floor harvesting.** Downside is clipped at −1 but upside is not
   clipped; any filter that removes just the dead tokens turns fixed-tp
   from negative to positive even with modest dtype.
4. **Seasonality / day effects.** `mt` timestamps give time-of-day, week
   patterns; fold-leading them is `qp` but real. (Verify on folds.)
5. **Multi-day stability.** The final score is 14 unseen days: prefer a
   policy whose per-day PnL has a positive median over a fat-mean one.

## 3. Validation discipline

- Daily-embargoed walk-forward on `train_archive.csv`; champion
  promotion requires sum-PnL improvement with reported seed spread.
- Every "improvement" ships with: exact diff, folds, PnL per fold, and the
  mechanism ("why"). A number without a mechanism is a hypothesis.
- One `.md` experiment note per candidate in `docs/status/EXPERIMENTS.md`,
  pushed to *promoted / reverted* within 48h. Nothing lost in a branch.

## 4. Cadence

| clock | cadence | output |
|---|---|---|
| experiment loop | 1 candidate at a time | EXP entry + folds table |
| submission review | on every champion change | diff check + pitfalls gate |
| day | run `uv run pytest` + gates | clean tree |
| weekly | re-read Rules + Evaluation pages | doc update |

## 5. Freeze discipline

The last 3 days are for de-risking, not new signals:
1. Lock a champion whose **worst** fold PnL > 0 if possible.
2. Re-run the notebook end-to-end in the sandbox image & budget; catch
   runtime surprises before the freeze.
3. Verify the CSV never changes: mints in `sample_submission.csv`, `tp`
   domain, one row per mint, floats handled by the exact metric contract.
