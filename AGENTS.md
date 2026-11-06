# Agent rules for this repository

**Created:** 2026-10-27
**Updated:** 2026-10-31
**Competition:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)
**Version:** 0.3 (Global Optima & Gold Medal Edition)

Binding rules for this competition repository. Facts that can go stale live in `configs/competition.json`.

## Competition

| item | value |
|---|---|
| slug | `memecoins-pump-or-dump` |
| title | Memecoins Pump or Dump |
| metric | sum PnL (higher is better, skip=0) |
| submission | `mint,tp` where `tp=0` skip else `[3,100]` |
| deadline / freeze | 2026-11-30 23:59 UTC |
| final scoring | 2026-12-01 to 2026-12-14, sum of 14 unseen daily PnLs (unseen at freeze) |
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
| `configs/agents.json` | 4-role session (`scout`, `engineer`, `falsifier`, `assembler`), 5 non-collapsing Global Optima basins, & hardware/score invariants |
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
| `docs/specs/agent_specs/` | agent task contracts (`TASK_01`–`TASK_08`) and implementation/audit records |

## Failure Log / Learned Rules

- The competition window rotates daily: re-download `train.csv`, `test.csv`, `sample_submission.csv`,
  `train_archive.csv`, `ranking_history.csv` and the new day's two parquets before every
  submission or notebook run. A stale row count returns `SubmissionStatus.ERROR`.
- Never evaluate on the raw cached feature parquet: every token is stored twice (`qaggle.dataset.load_dataset` dedupes on `mint,mt`). The duplication inflated per-day token counts and every walk-forward PnL total by ~2x and made one lucky day look like a trend.
- Always enforce strict timestamp embargoes (`mt <= day_start - 7200`) on historical reputation aggregates, not just date string filters (`day < d`): tokens migrating between 23:00 and 23:59:59 on day d-1 resolve inside the 1-hour window on day d and trigger lookahead warnings on automated bot code reviews.
- When uploading a new verified version to the Telegram bot, always send `/use <version>` (e.g. `/use v5`); otherwise the bot continues running the previously pinned version.
- A config chosen on the most recent fold window must be re-run on a disjoint earlier window before promotion: the same settings scored +5.71 on 2026-10-11..10-26 and -14.35 on 2026-09-25..10-10.
- `tools/eval/wf_fast.py --quantile` is illegal (the threshold came from the evaluation day's own scores). Use `tools/eval/wf_rep.py` / `wf_stage2.py`, which take thresholds from a trailing calibration slice.
- Never use a per-day take cap ("buy the best N of the day"): Rules section 4 forbids it by name, because the selection ranks the evaluation day's own scores. `tools/eval/full_pipeline.py --policy budget` is guarded and may only be used to *measure* the violation.
- Promotion requires `tools/checks/promotion_gate.py` and `tools/checks/two_window_gate.py` to pass: positive total, ex-best-1-day >= 0, green *active* days >= 1/3, realised precision above the cold-day break-even, enough takes/hits, and out-of-sample replication across the disjoint earlier window (`2026-08-30 → 09-19`).
- Never fit a Platt scaler by least squares in probability space and apply it through a sigmoid:
  it collapses every calibrated probability to ~0.5 and makes EV policies select hopeless tokens.
  Use `qaggle.ev_engine.fit_platt` (logistic log-loss).
- Never use scale_pos_weight=auto (or P3-target EV tp bundles) on this PnL task: takes explode 50->1200+, precision collapses below breakeven, wf sum-PnL goes deeply negative.
- Power-law P(reach L)=p^(log L/log tl) EV tp selection fails: precision drops to 0-7%; keep single fixed tp=5 until calibrated multi-level heads or conjunctive step-ups pass the disjoint window.
- When seed spread (here ~13 PnL points across seeds 42/7/123) exceeds gaps between configs, do not promote; the creation-only plateau is wf sum ≈ +6.3/7 folds.
- tools/loop scripts run as files need sys.path root insert for `tools.*` imports (script dir shadows repo root).
- At tp=5 the breakeven precision is 21.3% on a cold day (misses floored at -1.0: p*3.7=(1-p)*1.0) and 14.7% only when misses average -0.64. Quote 21.3% as the bar, not 17.7%.
- Never call `subprocess.run` for a download without `timeout=`: a hung kaggle connection sat for 2h and blocked a 145-file loop with no error.
- Do not sweep tp x depth by re-fitting the cascade per tp: stage-1 (`alive`) is tp-independent, so compute it once per fold or the sweep costs >1h and prints nothing.
- Never pick the buy cut as a quantile of calibration-day scores: the score distribution drifts and a 2% cut bought 7.5% of the next day's tokens. Use an absolute probability cut or 30-day training score percentile with causal 24h regime gating.
- A CLI flag that argparse accepts but the code never branches on silently mislabels evidence: `wf_repcut.py --source fresh30` fell through to the cached full-history frame (`F-27`, now fixed). Every source choice must map to an explicit path, print that path, and have a test proving the sources differ.
- Re-measure the champion and every gate candidate on the *same* frame and window you will quote: the cached frame gave the bundle gate +32.46; the 30-day-history frame gave +31.46 on the prior window (+0.50) and +25.06 on the current window (−0.50).
- Build walk-forward fold windows from **labeled days only**: including the unlabeled 10-28 test day as a zero fold shifted the 37-day window and produced a spurious +27.56.
- A within-window OOS is not a disjoint earlier window (`F-28`): EXP-011's within-window OOS was +31.86, but its truly disjoint 2026-08-30..09-19 window was **−31.29 / −22.79**. Adding the discrete causal 24h market activity gate (`rec_r >= 0.04`) + anti-Sybil bundle gate (`bundled_buys_count <= 2.0`) in **EXP-018** flipped the disjoint window to **+2.40 SOL** (28.57% precision, worst day −1.00).
- Never let the five global-leap arms mutate into the same `(config, score_expr)` state (`F-29`): in EXP-017, all 5 arms collapsed to an identical un-gated `step_up_tp=7.0` candidate that failed the disjoint window (`−0.20`). Each arm in `src/qaggle/harness/global_leap.py` and `tools/harness/run_global_leap_harness.py` must explore a distinct orthogonal basin anchored on the EXP-018 safe floor (`min_mkt_hit5_24h=0.04`, `max_bundled_buys=2.0`), and all outputs must be deduplicated by `(config, score_expr)`.
- `rep_clean_30dhist.parquet` carries only the two reputation columns and labels; join `a_sol`, `bundled_buys_count`, and `rep_known_share` from the deduped cache by `mint`, and drop the `rep_known_share` term when certifying the consensus expression on fresh30 unless rebuilt from the 30-day union roster.
- Never symlink the real `data/` directory into a git worktree (or any temp dir) and then run `git worktree remove --force`: the cleanup can destroy the shared data tree; use `QAGGLE_DATA_ROOT` instead.
- A reputation feature whose `rep_known_share` is identically zero is a roster wiring bug (passing only a single day's roster instead of a cumulative trailing window), not a weak signal; always verify `rep_known_share > 0` before tuning shrinkage (`F-20`).
- Never use `.shift(1)` over tie-heavy event streams (e.g., `ts_rel == 0.0` in `hawkes_whale_to_retail_excite`): tie order depends on frame layout and breaks future-deletion invariance (`F-21`). Use closed-form self-exclusion (`cum_sum() - own_term`) instead.
- Rebuild `full_dataset_*.parquet` only after `build_rosters` completes for every day, and run the rebuild from a file (`uv run python tools/datasets/rebuild_research_frame.py -w 4`), never `python - <<'PY'`: `ProcessPoolExecutor` uses spawn on macOS and fails with `<stdin>`.
- A CA-CFAR background-mean cut is a recall/trigger signal, not a base take threshold: replacing the 99.75th-percentile cut with it took 382 tokens at 18.1% precision and failed both the cold bar and the worst-day check.
- Before merging a worktree branch into `main`, back up and stash any uncommitted `main` work (`git diff > patch && git stash push -- <files>`) because the merge can touch the same `policy.py`/test files; pop and re-run the full suite after merging.
- The research competing-risks step-up is more conservative than the champion's goldilocks/mega-pool step-up: replacing the heuristic tiers cut 37f PnL from +120.13 to +35.13 at identical precision, so keep the heuristic tiers unless a calibrated rule clears the same convexity.
- Any new conjunctive veto knob (e.g. Pillar 2's `min_a_dd` anti-exhaustion floor) must be swept on BOTH the 37f primary and the truly disjoint 21f window before shipping enabled in the kernel: floors of 0.80–0.90 all lost the disjoint 2026-09-02 +3.70 winner (`a_dd < 0.80`, total 10.10 -> 2.70–6.40), so the knob ships disabled (`None`) pending two-window-positive evidence (EXP-027 in `docs/status/EXPERIMENTS.md`).

## What Worked

- **EXP-018 champion (Active Floor)**: score tokens by `rep_buyer_rate5 + 0.22*rep_best_buyer_rate5`, take at `tp = 5` when clearing 99.8th pct of 30d window, gated by causal trailing 24h market activity (`rec_r >= 0.04`) and anti-Sybil bundle gate (`bundled_buys_count <= 2.0`). **+26.06 SOL** on current 37 folds (24.5% precision, worst day -2.00), **+2.40 SOL** on truly disjoint 21 folds (28.6% precision, worst day -1.00; flipping -31.29 disjoint failure). Byte-identical, 51.1s execution.
- **EXP-011 champion**: score tokens by `rep_buyer_rate5 + 0.2*rep_best_buyer_rate5`, take at `tp = 5` at 99.8th pct. +25.56 current, +30.96 prior, but failed disjoint 21 folds (-22.79); superseded by EXP-018.
- **EXP-009 champion**: score tokens by `rep_buyer_rate5` at 99.8th pct, `tp = 5`. +19.11 over 37 folds, +16.31 on a disjoint earlier window, 23.5% precision.
- The 87-feature GBDT is *worse* than that single feature in the tail (13.8% vs 16.0% at 5x): logloss blends do not optimise the extreme tail a selection policy lives in.
- Read `ranking_history.csv` weekly: takes vs PnL is monotonically negative beyond ~10/day (1-2 takes -0.38, 21-40 takes -6.43, 40+ -20.7), and >79% of bot-league participants are net negative. Selectivity + zero-cost skipping on cold days is the structural foundation.
- For a sandbox submit, download the just-finished kernel's own output with `kaggle kernels output <id> -p /tmp/kernel_out_vXX` and validate it with `check_submission.py` + `check_pitfalls.py` instead of submitting a stale local `submission.csv`; verify the log line `submission.csv: N rows, M bought` matches the rotated test day.
- Never quote a multi-day walk-forward CV sum as the expected single-day leaderboard score: report per-day median, active-day fraction, and best-day share via `tools/eval/leaderboard_gap_audit.py`, because 72% of the `+129.45` CV came from one day and the live bot took 0 trades across 5 scored days (`docs/research/LEADERBOARD_GAP_ADVERSARIAL_AUDIT.md`).
- A `0.00 SOL worst day` is not risk control until the active-day fraction is shown: zero-take days produce a flat day for free, so gate promotion evidence on `active_day_fraction >= 0.20` and `takes_per_active_day >= 1.0` (the champion's 21f disjoint OOS had only 4 takes across 21 days).

## Roadmap from Local Optima (`EXP-018`, +26.06) to Global Optima (Gold Medal Top 10: > +31.38 Kaggle / > +11.44 14d Bot League)

Why `EXP-018` (`+26.06 SOL` 37f / `+2.40 SOL` disjoint 21f) is a **certified local optimum (safe floor)** rather than the **global optimum**:
1. **Single-Signal Tail Ceiling (`R1`):** Relying solely on top-8 early-buyer wallet reputation at the 99.8th percentile leaves the model dormant when smart money rotates into fresh burner wallets (`n < 3`) or when organic community runners are driven by cross-venue inventory retention + late-minute AMM order flow.
2. **Fixed `tp = 5` Payoff Cap (`R2`):** Capping every winning trade at `+3.70 SOL` forfeits `+5.70 SOL` (`tp = 7`) and `+8.70 SOL` (`tp = 10`) payoffs on high-depth runners (`a_sol >= 180 SOL`) where empirical continuation $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.69$.
3. **Homogeneous Miss Assumption (`R4`):** Treating every miss as `−1.00 SOL` ignores that deep, unbundled pools with zero curve insider exits hold terminal value (`final_x ~ 0.65–0.85`), softening misses to `−0.45` to `−0.65 SOL` and lowering the break-even precision bar from `21.28%` to `~15.5%`.

To escape this local optimum and achieve **architectural leaps (>= +2.0 SOL CV delta, > +31.38 SOL 37f total, and > +4.0 SOL disjoint 21f OOS)** toward the **Gold Medal Global Optimum**, the harness and 4-role agent system execute across **Five Non-Collapsing Orthogonal Basins (`src/qaggle/harness/global_leap.py::AlphaArm` & `docs/specs/agent_specs/TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md`)**:

1. **Basin 1 — `SYBIL_BUNDLE_GATE` (Anti-Sybil & Cross-Venue Inventory Retention):**
   - Combines Jito creation bundle exclusion (`bundled_buys_count <= 2.0`) with cross-venue bonding-curve exit filtering (`curve_inventory_exit_share <= 0.25`) and negative creator rug veto (`creator_rug_rate_shrunk <= 0.55`), eliminating insider post-migration dumps (`worst_day` capped at `−2.00 SOL`).
2. **Basin 2 — `MULTI_BARRIER_STEPUP` (Regime-Gated Conjunctive Continuation & EVT Tail Step-Up):**
   - Anchored on the `EXP-018` causal 24h regime gate (`min_mkt_hit5_24h = 0.04`), steps up from `tp = 5` (`+3.70`) to `tp = 7` (`+5.70`) or `tp = 10` (`+8.70`) **only** when `score >= 99.92th` percentile, AMM pool liquidity `a_sol >= 180 SOL`, `bundled_buys_count <= 2.0`, and calibrated continuation $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.69$ (`competing_risks_step_up_tp` / `gpd_tail_survival`).
3. **Basin 3 — `REGIME_ADAPTIVE` (Discrete Causal 24h Regime Gate + Late Order-Flow Recall):**
   - Replaces the falsified continuous threshold scaler (`regime_adaptive=True`, which scored `−7.35` on disjoint OOS) with the proven discrete 24h activity gate (`min_mkt_hit5_24h = 0.04`) paired with late-minute AMM order-flow acceleration (`a_late_buy_share >= 0.35` & `hawkes_whale_to_retail_excite`) to capture organic momentum on active days without trading bear droughts.
4. **Basin 4 — `REPUTATION_BREADTH` (30-Day Full-Participant Roster + 1-Hop Burner Sybil Propagation):**
   - Expands wallet scoring from top-8 buyers to all first-minute participants (`breadth_reputation_features`), applies 1-hop co-buy spectral reputation transfer (`propagate_burner_reputation` + PPMI `TruncatedSVD`), and adds confidence weighting (`rep_buyer_rate5 + 0.25 * rep_best_buyer_rate5 + 0.015 * rep_known_share`) to unmask rotating burner cabals.
5. **Basin 5 — `ORTHOGONAL_CONSENSUS` (`playground-series-s6e10` Multi-Pillar Consensus + Miss-Recovery Critic + `SCRC-I`):**
   - Synthesizes distinct Pareto-optimal score pillars (`ParetoArchive.synthesize_consensus_expression`) with conditional miss-recovery regression ($\mathbb{E}[\max(\text{final}_x - 1.3, -1) \mid \text{miss}] > -0.75$) and 5-seed Selective Conformal Risk Control (`scrc_i_seed_gate`), ensuring no single pillar or single window carries the portfolio.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.

## Harness²

Recursive agent harnessing is vendored at `harness2/` (profile-driven bridge
adapter from google-research/harness2). Use before relying on grep-heavy
conversation-driven harness editing:

- Preflight: `uv run python -m harness2.cli.check --bench memecoins-pump-or-dump --substrate ag`
- Deterministic gate probe (writes result.json, score 0..1): `python3 scratch/harness2/memecoins-pump-or-dump/base/scripts/score.py <out>`
- Profiles/tasks: `harness2/profiles/memecoins-pump-or-dump.json` (score_cmd, task briefs, leak_globs).
- Framework/global updates: \~/.agents/bin/harness2-sync.sh runs daily (LaunchAgent); edits go through the golden branch in `../harness2-upstream` (branch `kaggle-release`), never in vendored copies. Skill: global `harness2` skill (~/.agents/skills/harness2).
