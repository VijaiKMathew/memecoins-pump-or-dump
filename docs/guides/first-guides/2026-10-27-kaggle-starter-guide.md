# Memecoins Pump or Dump — starter guide
> **Historical snapshot** (written 2026-10-27); the current picture is [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md).


**Created:** 2026-10-27
**Last updated:** 2026-10-27
**Version:** 1.0

**Audience:** an engineer starting this competition with this checkout.
**Read time:** 15 min setup + 15 min verification.

Commands below are the ones this checkout runs. Facts that go stale live in
`configs/competition.json`. Data strategy rules are in `AGENTS.md`; follow
them when pulling from the 145-file / 18.53GB data list.

## 0. What you are joining

| item | value |
|---|---|
| competition | `memecoins-pump-or-dump` (Community, Dmitry Dryomov, $5000) |
| task | per-token, per-day decision: for each `mint` in a 1-day test window, pick take-profit `tp` |
| metric | **sum PnL, higher is better** (skip = 0) |
| submission | `mint,tp`, `tp=0` skip else `3..100` |
| deadline / freeze | 2026-11-30 23:59 UTC |
| final scoring | 2026-12-01 → 2026-12-14, sum of 14 unseen daily PnLs |
| caps | team size 10, `/link` required for prizes, scored on the leader notebook |

Payoff per token:

```
tp == 0          -> 0
sustained max_x >= tp  -> tp - 1 - 0.3
else             -> max(final_x - 1 - 0.3, -1)
```

Entry is the last trade at or before `migration + 60s`. Sustained max trims
the top `max(1%, 1)` trades before it is evaluated. One token, one decision.

## 1. Setup (Mac ok)

```bash
uv sync
uv run pytest
```

No pip-installs into a system interpreter. Always `uv run python`.

## 2. Verify the metric

```bash
uv run python tools/eval/metric.py --selftest
```

Read `src/qaggle/metric.py` against the Evaluation page. The three contract
constants are `FEE=0.3`, `LOSS_FLOOR=-1`, `TP∈{0}∪[3,100]`. Do not proceed
until the selftest is green and you can re-derive the payoff by hand.

## 3. Reproduce the baseline

```bash
uv run python tools/eval/baseline.py          # all-zero + fixed-tp sanity files
uv run python tools/checks/check_submission.py --file scratch/submission_baseline.csv
uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
```

Done when: both checks pass and the baseline PnL numbers are in the log.

## 4. Look at the data without downloading 18GB

```bash
head -5 data/competition/train.csv            # mint,mt,max_x,final_x (17.9k resolved)
head -5 data/competition/train_archive.csv    # 20.5k resolved, walk-forward folds
head -5 data/competition/test.csv             # mint,mt only (455 rows)
uv run python tools/datasets/prepare_data.py  # smoke path, samples only
```

Large daily tapes (`day_*_pumpfun_all_swaps.parquet`,
`day_*_pumpswap_all_swaps.parquet`, 46–240MB each) are **on demand, one day
at a time, never committed**. Verify raw files with
`tools/datasets/data_guard.py` after any download.

## 5. Cap your ambition honestly

The all-zero submission scores 0. A fixed `tp` without features is mostly
bounded by the loss floor: a token you pick that does not sustain `tp` loses
at most 1.0, so the simple arithmetic risk line is
`loss ≤ 1 per entry`. That asymmetry (capped loss, uncapped but fragile
payoff) is the whole game; the first-4-weeks plan uses it.

## 6. Upload

Competition sandbox is **CPU only (4 cores / 31GB, ~1h bot)**: internet
disabled, train inside the run, no embedded weights, no future leak, no
test-fitted constants. Promote a champion only after
`uv run python tools/eval/walkforward.py` improves sum-PnL.
