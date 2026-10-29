# Implementation status — 2026-10-28 (post spec-suite)
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is a snapshot from its date; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.


Six workstreams were implemented in isolated worktrees by subagents, merged to
`main`, and verified. 66 tests pass. Nothing was promoted: no policy has a
positive 14-day walk-forward.

## 1. Your three-track table, updated

| track | before | now | evidence |
|---|---:|---:|---|
| Kaggle Kernel Packaging | 70% | **95%** | `notebooks/pipelines/submission_pipeline.py` now trains via `model_engine`, resolves Kaggle/flat/env paths, deterministic seeds, atomic write, all-zero fallback; `tools/checks/check_kernel_readiness.py` → determinism, mint set, tp domain, both checks, wall-time all **PASS** (two byte-identical runs, 5.1 s each at `--max-days 2`) |
| Model Engine & Calibration | 60% | **100%** | `src/qaggle/model_engine.py`: per-level reach classifiers + **conditional miss-recovery regressor** (the pending item) + Platt calibration + monotone probabilities; `calibration_report` gives Brier/slope; tests prove the regressor beats a constant-miss baseline and calibration slope ∈ [0.7, 1.3] |
| Feature Engineering Breadth | 45% | **90%** | `src/qaggle/reputation.py`: `full_breadth_participants` (all entry-window + all curve buyers, no top-k), SOL-weighted breadth reputation, coverage/cold-start, repeat/core-wallet shares, creator career block, and **continuation targets** `P(8|3)`, `P(5|3)`. Best new feature `rep_hit8_wmean` AUC **0.688** vs previous best 0.602. Runtime 7.5 s / 10 days |

## 2. Roadblock status (from `docs/status/TOP_50_ROADBLOCKS.md`)

| id | status | evidence |
|---|---|---|
| P0-1 no trusted champion | **open** | every candidate is negative on 14 folds; registry holds 8 trials |
| P0-2 EXP-004 implausible | **closed** | root cause found and fixed: `_maxx`/`_fx` label helper leaked into the feature list (F-13); re-run without the leak = −20.18 |
| P0-3 leakage/invariance gates | **closed** | `tools/checks/check_feature_invariance.py`: future-deletion invariance (100 tokens), target-column exclusion (68 cols), failed-trade filtering proof, cache manifest tamper detection → `INTEGRITY OK`. Also fixed a real reproducibility bug: unstable sort order changed 3 features under row deletion |
| P0-4 validation too weak | **closed (tooling)** | `tools/eval/validation.py`: N seeds, paired folds, stationary block bootstrap, PBO (CSCV S=8), deflated check, one-shot confirmation block; measured on the current policy: mean −51.5, LCB −96.6, **PBO 0.686**, deflated false |
| P0-5 no deployable notebook | **closed** | readiness gate PASS (determinism/byte-identical, exact mint set, tp domain, submission + pitfalls checks, wall time) |
| P0-6 edge too small | **open** | best calibrated probabilities still below break-even at every level; measured below |
| P1-1 data coverage | **closed** | 68 complete tape day-pairs (2026-08-21 → 2026-10-27) now present; `full_pipeline` builds all of them |
| P1-2 reputation breadth | **closed** | breadth + creator career + continuation implemented (see §1) |
| P1-3 target vs visible LB | **acknowledged** | all promotion decisions use 14-fold WF; LB used only as a sanity signal |
| P1-4 multiple comparisons | **closed (tooling)** | `src/qaggle/registry.py` + `tools/ops/register_trial.py`: atomic JSONL trial log, config hash, `expected_max_under_null`, `deflated_ok`; 8 trials registered today |

## 3. What the new features actually do (honest measurement)

Engine diagnostics on a held-out day (`2026-10-24`, 387 tokens):

| level | mean p | AUC | calibration slope |
|---|---:|---:|---:|
| tp=3 | 0.157 | 0.529 | 0.47 |
| tp=5 | 0.055 | **0.699** | 1.96 |
| tp=8 | 0.022 | **0.802** | 2.28 |
| tp=10 | 0.012 | 0.927 | 2.86 |

The tail probabilities rank well (AUC 0.70–0.93) but the level probabilities
are **saturated**: `rep_hit8_wmean` has q50 = 0.021 and q99 = 0.022, so
thresholding it selects ties, not a ranking. Two decision rules were tested
over 14 folds:

| policy | takes | 14-fold sum |
|---|---:|---:|
| regressor-EV argmax, margin 0 | 240 | −85.69 |
| regressor-EV argmax, margin 0.25 | 60 | −22.74 |
| constant-miss "gain", margin 0 | 13 | −11.69 |
| constant-miss "gain", margin 0.25 | 4 | **−2.69** |

Break-even precision is 21.3% at tp=5 and 37% at tp=3; realised precision was
0–2% on the buckets tested. That is why nothing is promotable.

## 4. Where the remaining lift must come from

1. **Un-saturate reputation.** The shrinkage prior (`prior_n=10`, known =
   n≥3) collapses every wallet aggregate to the global mean. Use per-wallet
   Beta posteriors with `prior_n ∈ {1, 2}` and expose posterior *variance* /
   sample size as features so the model can distinguish "confidently good"
   from "unknown" rather than treating both as 0.02.
2. **Rank, don't threshold.** With AUC 0.80 at tp=8, a per-level *score*
   quantile fixed from training history (not the test day) is the legal
   ranking form; the current absolute-probability rule throws that away when
   probabilities saturate.
3. **Selection at the tail, not the middle.** All the measurable signal is at
   tp=8/10; the engine's argmax picks tp=3 because its EV formula favours the
   easier barrier. Score each level separately and allow "no trade" as its own
   class with a calibrated abstention head.
4. **Data-level:** keep the 68-day tape and re-run `validation.py` with 10
   seeds on any candidate before an LB submission — the PBO gate is now cheap.

## 5. Reproduce everything

```bash
uv run python -m pytest -q                                   # 66 tests
uv run python tools/checks/check_feature_invariance.py --day 2026-10-26 --tokens 200
uv run python tools/checks/check_kernel_readiness.py --max-days 2
uv run python tools/eval/validation.py --days 14 --seeds 10 --margin 0.25
uv run python tools/eval/full_pipeline.py --build -w 4        # 68 days → 91 features
uv run python tools/eval/full_pipeline.py --policy gain --margin 0.25 --days 14
uv run python tools/ops/register_trial.py --report
uv run python tools/eval/wf_fast.py --days 14 -w 4            # fast baseline
```
