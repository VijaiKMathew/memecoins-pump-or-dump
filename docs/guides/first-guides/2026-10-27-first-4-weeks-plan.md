# First weeks plan — Memecoins Pump or Dump
> **Historical snapshot** (written 2026-10-27); the current picture is [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md).


**Created:** 2026-10-27
**Last updated:** 2026-10-27
**Version:** 1.0

Companions: `2026-10-27-kaggle-starter-guide.md`,
`2026-10-27-competition-harness-playbook.md`,
`2026-10-27-gold-medal-playbook.md`.

Today is 2026-10-27; freeze is **2026-11-30 23:59 UTC** — about 34 days.
The visible score is a sum over 455 test tokens, but the final score is the
sum of **14 unseen daily windows**. A submission that mines the one visible
day is worthless. Every week should produce a champion `tp` policy that is
defensible on embargoed walk-forward folds, not on the public board.

The all-zero baseline scores 0. Any positive sum-PnL that survives the
walk-forward is already ahead of "skip everything". Do not spend the budget
polishing plumbing.

## Days 1–3

| task | command or file | done when |
|---|---|---|
| setup + verify | starter guide §1–§2 | selftest green, pytest green |
| baseline | `tools/eval/baseline.py` | all-zero + fixed-tp PnLs logged |
| gates | `tools/checks/check_submission.py`, `check_pitfalls.py` | both pass on the baseline CSV |
| ledgers | `CHAMPION.json`, `docs/status/EXPERIMENTS.md` | EXP-000 recorded (exp-001) |
| data smoke | `tools/datasets/prepare_data.py` | sample parquets load in Polars |

No experiment script until the metric selftest and both gates are green.

## Week 1 — the instrument (the payoff surface)

**Goal:** know exactly what the metric pays before chasing any signal.

1. On `train.csv` + `train_archive.csv` (both fully resolved labels:
   `max_x`, `final_x`), compute per-`tp` oracle PnL: if you knew each
   token's future, which `tp` maximizes `pnl_single`? This upper-bounds
   everything and calibrates ambition.
2. Compute the fixed-`tp` frontier: for `tp ∈ {3,4,5,...}`, sum PnL on
   resolved data. Find the tp* that is merely "hold-level" profitable.
3. Build the walk-forward loop in `tools/eval/walkforward.py`: daily folds
   on `train_archive.csv`, thresholds from ≤ day T − 1, PnL on day T.
   Replace the placeholder. Nothing is promoted before this exists.
4. Sanity limits: what fraction of tokens ever sustain `max_x ≥ 3`? If it
   is small, selective skipping (financial `tp=0` for most tokens) is your
   default policy, and your job becomes a ranking problem.

## Week 2 — the first real signal

**Goal:** a features-only champion that beats fixed-tp* on walk-forward.

1. On-demand download **one day** of pumpfun+pumpswap swaps (per AGENTS.md
   data strategy). Never all 18GB.
2. Candidate features (cumulative only, ≤ snapshot + 60s): pre-migration
   swap count/volume slope, buy/sell ratio decay, bonded-ness hints from
   `pumpfun_token_creation.csv`, `pfamm_migrations.csv` consistency,
   time-of-day, mt seasonality.
3. Simple model: per-token continuation probability `P(sustained max_x ≥ tp)`
   as a function of features; choose `tp` / skip from expected PnL using
   the payoff table, thresholds fixed from fold-train.
4. Promotion gate: walk-forward sum-PnL > incumbent, seed spread reported.

## Week 3 — robustness

**Goal:** survive the 14 unseen days.

1. Check the champion across folds: is the PnL from a few lucky tokens?
   Drop a policy whose gain concentrates in 1–2 folds.
2. Sweep: perturb `tp` by ±1, shrink feature count; a hairline champion is
   not a champion.
3. Notebook constraint drill: feature pipeline trains top-to-bottom inside
   a kernel; CPU-only wall time ≪ 1h bot budget.
4. If needs ordering: prefer "less leak surface" over "+5 sum-PnL".

## Week 4 (+ days to freeze)

1. Final walk-forward champion → `submissions/`, update `CHAMPION.json`,
   run `main.py` to validate the CSV + manifest.
2. Publish the Kaggle notebook from `notebooks/`, run the clean-room check:
   no embedded weights, no base64, no literal per-test constants.
3. Do not submit early-and-often per se: reserve attention for the final
   configuration. The board is a sum of one day; think in distributions.
4. After freeze: do not scramble. Scoring days run 2026-12-01 → 12-14 with
   rules already locked in the notebook.

## Standing anti-goals

- No whole-file/cross-token stats computed on test (cumulative only).
- No best-N-per-day selection; one fixed policy for all tokens.
- No test quantiles, ranks, or scaling.
- No on-chain outcome lookup at inference.
- No parquet commits, no raw-file edits under `data/competition/`.
