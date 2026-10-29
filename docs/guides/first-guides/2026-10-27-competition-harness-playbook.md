# Harness playbook for this repo
> **Historical snapshot** (written 2026-10-27); the current picture is [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md).


**Created:** 2026-10-27
**Last updated:** 2026-10-27
**Version:** 1.0

This is the harness as it is wired for the memecoin take-profit contest.
Read it with `AGENTS.md` and the other files in `docs/guides/first-guides/`.

## 0. What transferred

| piece | in this repo |
|---|---|
| `AGENTS.md` as the binding rulebook | yes |
| metric contract test + submission gate | yes, sum-PnL selftest and `mint,tp` schema |
| pitfalls gate (no leak, no test fitting) | yes, `tools/checks/check_pitfalls.py` |
| walk-forward validation with embargoed folds | yes, `tools/eval/walkforward.py` |
| champion ledger | yes, `CHAMPION.json` |
| append-only status ledgers | minimal, `docs/status/` |
| kernel builder / verifier binaries | no (this competition reruns a Kaggle notebook) |

## 1. Tree

```
main.py                  validates champion CSV + writes manifest
CHAMPION.json            champion ledger (label, source, cv_score, lb_score)
AGENTS.md                binding rules; stale facts live in configs/
src/qaggle/              shared lib: repo, metric, champion, package, progress, cv
configs/competition.json  deadline, capture/format, sandbox rules
data/competition/        raw small files; on-demand day parquets (gitignored)
data/processed/          feature parquets (Polars, float32)
tools/checks/            submission + pitfalls gates
tools/eval/              metric, baseline, walk-forward
tools/datasets/          data_guard + prepare_data
tools/kaggle/            leaderboard / submissions helpers
notebooks/               league notebook drafts (must train inside the run)
submissions/             promoted submissions
scratch/                 temp outputs, manifests (gitignored)
```

Conventions that matter:

1. A submission moves from `scratch/` to `submissions/` only when
   walk-forward sum-PnL improves over `CHAMPION.json`.
2. Champion promotion requires beating the incumbent on **sum-PnL over
   folds**, not single-day luck; report seed spread.
3. `docs/status/` ledgers grow by appending.

## 2. The three insisted-upon invariants

These come from the Rules page and are enforced by reviewer logic, not only
by tools:

| invariant | form |
|---|---|
| no future | resolution time is 1h after the token's own snapshot; cumulative features only; no whole-file stats |
| one token one decision | `tp` for a mint must not change if later-migrating tokens are removed |
| thresholds fixed from train | any constant applied to test must be derived before test rows are touched |

`tools/checks/check_pitfalls.py` is a coarse net. The real gate is the
walk-forward: train on ≤ day T − 1 resolved tokens, decide day T, thresholds
never refreshed from day T.

## 3. Clocks

| clock | trigger | mechanism |
|---|---|---|
| session | agent start | read `AGENTS.md`, `CHAMPION.json`, `docs/status/` |
| experiment | you run it | `uv run pytest`, gates, walk-forward |
| submission | when promoted | `main.py` manifest write |

Maker: one experiment, one hypothesis. Grader: `tools/eval/walkforward.py`
plus both checks. Critic: re-read the diff for leak patterns
(rank-in-test, test quantiles, test scaling).

## 4. Gates

| gate | stops |
|---|---|
| `uv run python tools/eval/metric.py --selftest` | any metric refactor |
| `tools/checks/check_submission.py` | schema: mint set = sample, tp domain, no NaNs |
| `tools/checks/check_pitfalls.py` | leak patterns in code or CV |
| `uv run pytest` | regressions in qaggle lib |
| walk-forward sum-PnL vs `CHAMPION.json` | champion promotion |
