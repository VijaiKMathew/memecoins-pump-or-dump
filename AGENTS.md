# Agent rules for this repository

**Created:** 2026-10-27
**Competition:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)
**Version:** 0.2

Binding rules for this competition repository. Facts that can go stale live in `configs/competition.json`.

## Competition

| item | value |
|---|---|
| slug | `memecoins-pump-or-dump` |
| title | Memecoins Pump or Dump |
| metric | sum PnL (higher is better, skip=0) |
| submission | `mint,tp` where `tp=0` skip else `[3,100]` |
| deadline / freeze | 2026-11-30 23:59 UTC |
| final scoring | 2026-12-01 to 2026-12-14, sum of 14 daily PnLs (unseen at freeze) |
| window | 30d train + 1d test, last 2h before test excluded |
| sandbox | CPU only, 4 cores / 31GB / 1h (bot) ~3.5-4h Kaggle CPU |
| team size | 10, scored on leader notebook, `/link` required for prizes |
| data | 145 files / 18.53GB, `train.csv` 17.9k / `test.csv` 455 rows / `train_archive.csv` 20.5k |

Payoff per token: `tp=0 -> 0`, else `tp-1-0.3` if sustained `max_x >= tp`, else `max(final_x-1-0.3, -1)`. Entry = last trade at or before migration+60s. Sustained max trims top `max(1%,1)` trades. See Evaluation page.

## Local Commands

Use `uv`. Do not pip-install into system interpreter. Always run via `uv run python` (never bare `python3`).

```bash
uv sync
uv run python tools/datasets/prepare_data.py
uv run python tools/eval/baseline.py
uv run python tools/eval/metric.py --selftest
uv run python tools/checks/check_submission.py --file scratch/submission_baseline.csv
uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
uv run python tools/checks/check_batch_invariance.py
uv run python tools/harness/run_global_leap_harness.py --cycles 6
uv run python tools/harness/run_tree_search.py
uv run python tools/harness/track_harness_impact.py
uv run python tools/eval/subgroup_diagnostics.py
uv run python tools/loop/neighborhood_search.py --max-evals 18
uv run python tools/loop/merge_champion.py
uv run python tools/agents/tmux_harness.py status
uv run python main.py
uv run pytest
```

## Data Strategy (do not download all 18GB)

- Committed / small: `train.csv`, `test.csv`, `sample_submission.csv`, `train_archive.csv`, `ranking_history.csv`, `00_*`–`03_*` samples, `pumpfun_token_creation.csv` (28MB), `pfamm_migrations.csv` (28MB) live in `data/competition/`.
- Large tape: `day_*_pumpfun_all_swaps.parquet` + `day_*_pumpswap_all_swaps.parquet` (~46–240MB each) — download on demand, one day at a time for smoke tests. Never commit parquets.
- Never modify raw files under `data/competition/`. Verify via `tools/datasets/data_guard.py`.
- Processed features go to `data/processed/*.parquet` (Polars, `float32`, downcast ints).

## Notebook Constraints (binding, from Rules page)

1. Train inside the run from attached data. No embedded weights / pickles / base64 / literal coefficients. Hyperparams OK.
2. Internet disabled. No on-chain outcome lookup (explorer / RPC / indexer / API).
3. No future: resolution time = 1h after own snapshot; no whole-file stats (cumulative only); one token one decision — `tp` for X must not change if later-migrating tokens removed. No best-N-per-day, no test quantiles/ranks, no test-fitted scaling. Thresholds fixed from training before touching test.
4. CPU only. Must finish in bot budget.
5. Published Kaggle notebook. All versions become public. Prize review window.

## Scoring of Record

Kaggle submissions are a **sandbox only**. The official score is the bot re-running the published
notebook on the 14 unseen days (2026-12-01 to 12-14); a Kaggle number is one day, scored once, and
never feeds the final table. Therefore: stop spending the 5/day Kaggle quota on policy iteration —
use the embargoed walk-forward as the promotion gate. Two Kaggle submissions still matter and only
two: the one `/link` handshake submission (the bot's code as the description, before the freeze) and
at most one final smoke test that the notebook produces a valid file in the real image.

## Current Champion

`rep_buyer_regime_bundle_gated_tp5` (EXP-018): score = `rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`
(early-buyer wallet reputation, Bayesian-shrunk rate of reaching 5x with a 22% bonus for the top individual buyer, full-day embargo); take at `tp = 5` when the score clears the 99.8th percentile of the 30-day training window, **strictly gated** by causal trailing 24h market activity (`rec_r >= 0.04`) and anti-Sybil MEV bundle filter (`bundled_buys_count <= 2.0`).
- **Current 37 folds (2026-09-21 → 10-27):** **+26.06 SOL**, 49 takes, 12 hits, **24.49% precision** (vs 21.28% cold bar), worst day **−2.00 SOL** (cut down from −8.00 SOL).
- **Truly disjoint 21-fold earlier window (2026-08-30 → 09-19):** **+2.40 SOL**, 7 takes, 2 hits, **28.57% precision**, worst day **−1.00 SOL** (flips the catastrophic −31.29 SOL / −22.79 SOL failure into positive replication).
- **Two-Window Consistency:** Passes sign consistency across adjacent and disjoint windows.
- **Published Kernel:** `notebooks/published/reputation_policy_cascade.ipynb` / `notebooks/kernels/reputation_policy.py` (Runs in 51.1s in Kaggle CPU image, byte-identical to local, pinned on Telegram bot `@pumpfun_competition_bot`).
Authoritative snapshot, ranked roadblocks and next steps: `docs/status/CURRENT_STATE.md`.

## Validation

- `tools/eval/metric.py`: PnL math + selftest.
- `tools/eval/walkforward.py`: embargoed daily folds (train on resolved tokens only, thresholds from train).
- `tools/checks/check_submission.py`: schema, `mint` set = `sample_submission.csv`, `tp` in `{0} U [3,100]`, row count, NaNs.
- `tools/checks/check_pitfalls.py`: no rank-in-test, no test scaling, no internet/pre-trained patterns.
- `tools/checks/check_batch_invariance.py`: refits on train, scores the test set twice (full vs 20 rows removed) and requires identical `tp` for surviving tokens — the mechanical one-token-one-decision audit (failure atlas F-08).
- `tools/eval/lift_analysis.py` + `tools/eval/honest_tp_sweep.py`: calibration research; the latter uses per-fold thresholds from calibration days only, so it is the honest cut x tp sweep.
- `tools/eval/wf_rep.py` / `tools/eval/wf_stage2.py`: the legal walk-forward evaluators (30-day window, 2h embargo, thresholds from a trailing calibration slice, ex-best-day robustness). `wf_stage2.py --fold-range=-32:-16` runs a disjoint earlier window for out-of-sample validation.
- `tools/eval/wf_ev.py`: per-token EV policy (Platt-calibrated multi-level heads, dual-critic SCRC-I gate, recency weighting).
- `tools/eval/abs_threshold_sweep.py`: absolute probability cuts on out-of-fold predictions.
- `tools/checks/promotion_gate.py`: the promotion gate (positive total, ex-best-1 >= 0, green folds, evidence count, out-of-sample replication).
- `tools/checks/two_window_gate.py`: two-window + multi-seed promotion gate enforcing sign consistency across adjacent and disjoint windows.
- `src/qaggle/dataset.py`: the only sanctioned loader for the cached feature dataset (it dedupes).
- Champion updates require improved walk-forward sum-PnL (not single-day luck). Seed spread reported.

## Directory Layout

| path | role |
|---|---|
| `main.py` | validate champion CSV + write manifest |
| `src/qaggle/` | shared lib (repo, metric, champion, package, progress, cv, policy, harness, agents) |
| `src/qaggle/harness/` | `global_leap.py` (UCB1 Elasticity Bandit, PlateauDetector, ParetoArchive, GlobalLeapOptimizer) |
| `configs/competition.json` | competition metadata |
| `configs/agents.json` | 4-role session (`scout`, `engineer`, `falsifier`, `assembler`) & hardware/score invariants |
| `data/competition/` | raw small files + on-demand day parquets |
| `data/processed/` | feature parquets |
| `tools/checks/` | submission, pitfalls, batch-invariance, promotion, and two-window gates |
| `tools/eval/` | metric, baseline (all-zero + fixed-tp), walk-forward, `subgroup_diagnostics.py` |
| `tools/eval/experiments/` | snapshot, reputation, and benchmark experiment runners |
| `tools/harness/` | `run_global_leap_harness.py`, `run_tree_search.py`, `run_harness2.py`, `track_harness_impact.py` |
| `tools/loop/` | `neighborhood_search.py` (Seed -> Neighborhood -> Kick) + `merge_champion.py` (Two-Window Assembler) |
| `tools/agents/` | `tmux_harness.py` + `role_session.py` (4-role session: `scout`, `engineer`, `falsifier`, `assembler`) |
| `tasks/` | `SYSTEM_CONTRACT.md` + `RUNBOOK_WORKER.md` (Architect & Bricklayer 3-file / 5-step Flash TDD loop) |
| `tools/bench/` | speed and throughput benchmarks |
| `tools/datasets/` | data_guard + prepare_data |
| `tools/kaggle/` | leaderboard / submissions via CLI, upload helpers |
| `scratch/` | temp outputs, champion manifest |
| `submissions/` | promoted submissions |
| `notebooks/published/` | published Kaggle kernel source of truth |
| `notebooks/kernels/` | self-contained cascade and kernel sources |
| `notebooks/pipelines/` | reusable submission pipelines |
| `notebooks/analysis/` | EDA and analysis notebooks |
| `notebooks/reference/` | original organiser notebooks retained for provenance |
| `tests/` | unit, metric, reputation, global-leap harness, and submission-pipeline tests |
| `docs/guides/` | onboarding, harness, architecture, and operating guides |
| `docs/plans/` | canonical execution plans and supplementary strategy drafts |
| `docs/research/` | public-frontier, similar-competition, and transfer research |
| `docs/status/` | experiments, submissions, tracker, roadblocks, failure atlas |
| `docs/specs/agent_specs/` | agent task contracts and implementation/audit records |

## Failure Log / Learned Rules

- The competition window rotates daily: re-download `train.csv`, `test.csv`, `sample_submission.csv`,
  `train_archive.csv`, `ranking_history.csv` and the new day's two parquets before every
  submission or notebook run. A stale row count returns `SubmissionStatus.ERROR`.
- Never evaluate on the raw cached feature parquet: every token is stored twice (`qaggle.dataset.load_dataset` dedupes on `mint,mt`). The duplication inflated per-day token counts and every walk-forward PnL total by ~2x and made one lucky day look like a trend.
- Always enforce strict timestamp embargoes (`mt <= day_start - 7200`) on historical reputation aggregates, not just date string filters (`day < d`): tokens migrating between 23:00 and 23:59:59 on day d-1 resolve inside the 1-hour window on day d and trigger lookahead warnings on automated bot code reviews.
- When uploading a new verified version to the Telegram bot, always send `/use <version>` (e.g. `/use v3`); otherwise the bot continues running the previously pinned version.
- A config chosen on the most recent fold window must be re-run on a disjoint earlier window before promotion: the same settings scored +5.71 on 2026-10-11..10-26 and -14.35 on 2026-09-25..10-10.
- `tools/eval/wf_fast.py --quantile` is illegal (the threshold came from the evaluation day's own scores). Use `tools/eval/wf_rep.py` / `wf_stage2.py`, which take thresholds from a trailing calibration slice.
- Never use a per-day take cap ("buy the best N of the day"): Rules section 4 forbids it by name, because the selection ranks the evaluation day's own scores. `tools/eval/full_pipeline.py --policy budget` is guarded and may only be used to *measure* the violation.
- Promotion requires `tools/checks/promotion_gate.py` to pass: positive total, ex-best-1-day >= 0, green *active* days >= 1/3, realised precision above the cold-day break-even, enough takes/hits, and out-of-sample replication.
- Never fit a Platt scaler by least squares in probability space and apply it through a sigmoid:
  it collapses every calibrated probability to ~0.5 and makes EV policies select hopeless tokens.
  Use `qaggle.ev_engine.fit_platt` (logistic log-loss).

- Never use scale_pos_weight=auto (or P3-target EV tp bundles) on this PnL task: takes explode 50->1200+, precision collapses below breakeven, wf sum-PnL goes deeply negative.
- Power-law P(reach L)=p^(log L/log tl) EV tp selection fails: precision drops to 0-7%; keep single fixed tp=5 until calibrated multi-level heads exist.
- When seed spread (here ~13 PnL points across seeds 42/7/123) exceeds gaps between configs, do not promote; the creation-only plateau is wf sum ≈ +6.3/7 folds.
- tools/loop scripts run as files need sys.path root insert for `tools.*` imports (script dir shadows repo root).
- The competition data rotates daily: `test.csv`/`sample_submission.csv` go stale within a day (454 rows on 10-26, 427 on 10-27), and submitting a stale row count returns `SubmissionStatus.ERROR` ("N rows but M expected"). Always re-download the five small CSVs and the new day's two parquets before building a submission.
- At tp=5 the breakeven precision is 21.3% on a cold day (misses floored at -1.0: p*3.7=(1-p)*1.0) and 14.7% only when misses average -0.64. Quote 21.3% as the bar, not 17.7%.
- Never call `subprocess.run` for a download without `timeout=`: a hung kaggle connection sat for 2h and blocked a 145-file loop with no error.
- Do not sweep tp x depth by re-fitting the cascade per tp: stage-1 (`alive`) is tp-independent, so compute it once per fold or the sweep costs >1h and prints nothing.
- Never pick the buy cut as a quantile of calibration-day scores: the score distribution drifts and a 2% cut bought 7.5% of the next day's tokens. Use an absolute probability cut (0.35 here) so the number of takes cannot silently triple.
- At tp=5 even the top score decile only reaches P(reach)=13.0% against a 21.3% cold-day bar, so tp=5 selection is structurally unable to pay; evaluate tp=7/10 before tuning features further.
- A CLI flag that argparse accepts but the code never branches on silently mislabels evidence: `wf_repcut.py --source fresh30` falls through to the cached full-history frame, so EXP-014's "30-day window" number was the cache. Every source choice must map to an explicit path, print that path, and have a test proving the sources differ before any bot-window claim is promoted (`F-27`).
- Re-measure the champion and every gate candidate on the *same* frame and window you will quote: the cached frame gave the bundle gate +32.46; the 30-day-history frame gave +31.46 on the prior window (+0.50) and +25.06 on the current window (−0.50). A gate that only helps on one frame is a risk overlay, not alpha.
- Build walk-forward fold windows from **labeled days only**: including the unlabeled 10-28 test day as a zero fold shifted the 37-day window and produced a spurious +27.56; the legal current window is +25.56 and the prior window is +30.96.
- A within-window OOS is not a disjoint earlier window: the champion's within-window OOS is +31.86 but the truly disjoint 2026-08-31..09-20 window is **−22.79**, so `two_window_gate` and `promotion_gate` reject it. Always run the disjoint window and never call a champion certified without it.
- `run_global_leap_harness.py` labels `all_days[-37:-16]` "OOS", but that slice sits *inside* the current 37-day window; never quote it as a disjoint holdout (the legal disjoint window is 2026-08-31→09-20, and the consensus apex scores −0.20 there on fresh30).
- The five global-leap arms collapse to the same `(config, score_expr)` after structural kicks, so `global_leap_results.json` can contain duplicated "top 2" candidates; dedupe by `(config, score_expr)` before certifying or submitting anything called "top 2".
- `rep_clean_30dhist.parquet` carries only the two reputation columns and labels; join `a_sol`, `bundled_buys_count`, and `rep_known_share` from the deduped cache by `mint`, and drop the `rep_known_share` term when certifying the consensus expression on fresh30.

## What Worked

- **EXP-018 champion**: score tokens by `rep_buyer_rate5 + 0.22*rep_best_buyer_rate5`, take at `tp = 5` when clearing 99.8th pct of 30d window, gated by causal trailing 24h market activity (`rec_r >= 0.04`) and anti-Sybil bundle gate (`bundled_buys_count <= 2.0`). **+26.06 SOL** on current 37 folds (24.5% precision, worst day -2.00), **+2.40 SOL** on truly disjoint 21 folds (28.6% precision, worst day -1.00; flipping -31.29 disjoint failure). Byte-identical, 51.1s execution.
- **EXP-011 champion**: score tokens by `rep_buyer_rate5 + 0.2*rep_best_buyer_rate5` (the early buyers' Bayesian-shrunk rate of reaching 5x with a 20% bonus for the top individual buyer, full-day embargo), take at `tp = 5` when the score clears the 99.8th percentile of the 30-day training window. +25.56 current, +30.96 prior, but failed disjoint 21 folds (-22.79); superseded by EXP-018.
- **EXP-009 champion**: score tokens by `rep_buyer_rate5` (the early buyers' Bayesian-shrunk rate
  of reaching 5x, full-day embargo), take at `tp = 5` when the score clears the 99.8th percentile
  of the 30-day training window. +19.11 over 37 folds, +16.31 on a disjoint earlier window,
  23.5% precision against a 21.3% cold-day bar. It sits out most days on purpose.
- The 87-feature GBDT is *worse* than that single feature in the tail (13.8% vs 16.0% at 5x):
  logloss blends do not optimise the extreme tail a selection policy lives in.
- `tools/eval/wf_stage2.py` two-stage design (reputation prefilter, then a per-level model with a
  trailing-calibration threshold) is the cleanest legal evaluator built so far; `--fold-range`
  makes out-of-sample validation a one-flag change.
- The strongest single feature is early-buyer wallet reputation (`rep_buyer_rate5`): its top 1%
  reaches 16.0% at 5x and 7.5% at 10x against base rates of 4.98% and 1.37%.
- `tools/checks/promotion_gate.py` rejected every candidate that looked positive on a single
  window, which is exactly the failure it exists to catch.
- Frozen embargoed 7-fold wf evaluator (train on mt<day-2h, threshold from trailing-3d cal) gives honest daily-variance picture (-9 to +18.6/day); single 80/20 split thresholds are unstable across round counts.
- Selectivity wins at tp=5: ~7 takes/day at 22% precision beats every higher-recall variant tried (96 loop evals).
- Port the organisers' kernels into the harness before tuning: `tools/eval/starter1.py` (6 count features) and `tools/eval/starter2_features.py` + `starter2_model.py` (23 tape + 14 launch + 6 reputation features, 5-seed cascade) reproduce the published pipeline; the reputation block is the only component the docs call a clear gain.
- Cache expensive feature builds to `data/processed/` with a day-set key file so a partially downloaded tape cannot silently poison later runs.
- Read `ranking_history.csv` weekly: takes vs PnL is monotonically negative beyond ~10/day (1-2 takes -0.38, 21-40 takes -6.43, 40+ -20.7), and the best 14-day cumulative in the whole league is +16.3, so any policy taking >10/day is fighting the observed distribution.
- An absolute probability cut at tp=10 (1.9 takes/day, 10.0% precision, worst fold -2.0) dominated every quantile cut on risk-adjusted walk-forward; the same config at a quantile cut had a -10.7 worst day.
- The 16-fold walk-forward total swung from +19.0 to -7.4 for the identical config after the window rolled one day, so never promote on a single wf comparison: re-run after a window shift or quote the worst fold.

- Never symlink the real `data/` directory into a git worktree (or any temp dir) and then run `git worktree remove --force`: the cleanup can destroy the shared data tree; use absolute paths/env vars or a separate copy instead.
- Before deleting or re-creating `data/` or `scratch/`, check `ps` for other agent sessions running `download_all.py`, `day_tapes.py`, or `daily_automation.py` in the same repo; another session may be downloading or editing concurrently.
- `kaggle competitions download -q` piped through a shell redirect can report failure for files that actually download; verify by listing the target directory instead of relying on the exit code.
- Champion promotion requires a positive walk-forward sum-PnL; a negatively-scored policy is submitted only as a labelled experiment (log ref + LB in `docs/status/SUBMISSIONS.md`), never promoted.
- A reputation feature whose `rep_known_share` is identically zero is a roster wiring bug (passing only a single day's roster instead of a cumulative trailing window), not a weak signal; always verify `rep_known_share > 0` before tuning shrinkage (`F-20`).
- Never use `.shift(1)` over tie-heavy event streams (e.g., `ts_rel == 0.0` in `hawkes_whale_to_retail_excite`): tie order depends on frame layout and breaks future-deletion invariance (`F-21`). Use closed-form self-exclusion (`cum_sum() - own_term`) instead.

## Global Leap & Basin Hopping Architecture (`playground-series-s6e10` × `quantum-circuit`)

To prevent scores from getting trapped in local optima (e.g. tweaking a single threshold by 0.0005 or re-fitting logloss GBDTs that dilute the 0.2% tail) and instead drive **architectural leaps (>= +2.0 SOL CV delta and OOS > +30.0 SOL)** toward the global optimum:

1. **Five Orthogonal Alpha Arms (`src/qaggle/harness/global_leap.py::AlphaArm`)**:
   - `REPUTATION_BREADTH`: Full-participant early-buyer reputation + best-buyer non-linear bonus + 1-hop burner Sybil propagation (`propagate_burner_reputation`).
   - `SYBIL_BUNDLE_GATE`: Anti-Sybil Jito bundle exclusion (`bundled_buys_count <= 2`) and cross-venue curve inventory exit filtering (`curve_inventory_exit_share`), eliminating insider rug-pulls (`+5.90 SOL` lift, cuts worst day from `-8.00` to `-2.00 SOL`).
   - `REGIME_ADAPTIVE`: Causal trailing-24h vs 30d market hit-rate threshold scaling (`regime_conditioned_threshold`) to overcome cold-regime dormancy (`R1` / `F-26`) while preserving batch invariance.
   - `MULTI_BARRIER_STEPUP`: Conjunctive continuation step-up (`tp = 7` or `10` when score clears `99.9th` percentile, AMM depth `a_sol >= 150 SOL`, and `bundled_buys_count <= 2`, solving `R2`).
   - `ORTHOGONAL_CONSENSUS`: `playground-series-s6e10`-style multi-pillar consensus (`ParetoArchive.synthesize_consensus_expression`) combining distinct Pareto-optimal score formulas.
2. **UCB1 Marginal Elasticity Bandit & Plateau Detector (`qaggle.harness.GlobalLeapOptimizer`)**:
   - Allocates exploration cycles across the 5 arms weighted by marginal PnL headroom elasticity (`ElasticityBandit`).
   - When an arm stalls (`improvement < +0.50 SOL` over 2 consecutive cycles or sits dormant on recent folds), `PlateauDetector` triggers a non-local **Structural Kick** (`apply_structural_kick`) that jumps to an orthogonal basin rather than hill-climbing noise.
3. **5-Objective Non-Dominated Pareto Archive (`qaggle.harness.ParetoArchive`)**:
   - Retains all Two-Window-passing candidates that are non-dominated across `(cv_pnl, oos_pnl, ex_best1, precision, -abs(worst_day))`.
4. **Subgroup & Cohort Friction Diagnostics (`tools/eval/subgroup_diagnostics.py`)**:
   - Never optimize aggregate PnL blindly. Run `uv run python tools/eval/subgroup_diagnostics.py` to audit performance across MEV Bundle cohorts, AMM SOL Depth cohorts, Order Flow Acceleration cohorts, and Cold/Hot Market Regimes (`docs/status/SUBGROUP_DIAGNOSTICS_REPORT.md`).
5. **Architect & Bricklayer Four-Role Orchestration (`configs/agents.json` & `tasks/`)**:
   - **Tier 1 (Frontier Architect — Argon / Fable / Opus / o1)**: Formulates causal mathematical invariants and dispatches atomic task specs (`docs/specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md`).
   - **Tier 2 (Flash Worker — Gemini Flash / Haiku / Qwen)**: Follows `tasks/SYSTEM_CONTRACT.md` and `tasks/RUNBOOK_WORKER.md` (strict 3-file context window + 5-step TDD loop).
   - **Four-Role Session (`tools/agents/tmux_harness.py`)**: Separates `scout` (cohort diagnostics), `engineer` (worktree implementation + neighborhood search), `falsifier` (`two_window_gate.py` + `check_batch_invariance.py`), and `assembler` (`tools/loop/merge_champion.py`).
