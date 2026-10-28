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

## EXP-005 · 2026-10-28 · starter-2 port (tape + reputation + cascade)
- hypothesis: the organisers' full-feature kernel (tape microstructure + launch metadata + legal wallet reputation, two-stage cascade) clears break-even on 16 embargoed daily folds where creation-only plateaus at +6.3/7.
- change: `tools/eval/starter2_features.py` (23 tape feats, 14 launch feats, 6 reputation feats with 1h resolution lag, tape+rep cached to `data/processed/` with day-set cache keys); `tools/eval/starter2_model.py` (5-seed binary + cascade(kill=1.5), threshold = top-Q% of last 5 training days scored by a model fitted before them); `tools/eval/starter1.py` (minimal-kernel port, 6 count features). Full 18.53GB competition download via `tools/datasets/download_all.py` (validates existing parquet before skipping).
- data: 42 tape days available at run time (2026-09-26..10-26 complete, archive partial), train 17,911 / test 454, test tape + reputation coverage 1.000.
- folds: 16 daily folds (2026-10-10..10-25). binary(tape+launch): n/a captured; +reputation: depth1% +(-3.5), depth2% +12.2; **+reputation+cascade: depth1% +19.0 (10/16 green, 19.77% prec, 5.4 takes/day), depth2% +16.6, depth0.5% +1.9, depth5% −11.8**.
- visible day: 6 takes at tp=5, 1 hit → **LB −1.300** (ref 57725383).
- verdict: **reverted** for champion purposes (LB < +2.70 incumbent); infrastructure promoted. WF sign and LB sign disagreed at n=6 takes.
- mechanism: wallet reputation is the gain the kernel reports (tightest-depth precision lift); cascade adds shape, not magnitude. At 5–6 takes/day a single miss ≈ −1.0, so one day cannot separate 20% from 14% precision — the 16-fold total is the only usable signal.

## EXP-004 · 2026-10-28 · + creator/wallet resolved reputation
- hypothesis: wallet/creator reputations (the "multiplies everything" family) lift precision above break-even.
- change: `tools/eval/experiments/exp004_rep.py`; roster = top-8 AMM buyers + top-3 curve wallets + creator per mint; per-day as-of reputation (labels day < D only), Beta shrinkage prior_n=10 at n>=3 "known"; 14-day walk-forward (2026-10-13..10-26), 42 tape days of history.
- folds: margin 0.25 → **−23.70** (worst −9.30); quantile top-1% → **−30.69**; top-2% → −37.86; top-5% → −108.72.
- leak incident: first run scored +2560.92 (63% hits) because `_maxx`/`_fx` label helpers slipped into the feature list. Fixed (added to NON_FEATURES); recorded as F-13.
- diagnostics (`tools/eval/feature_auc.py`): base rates P(≥3)=.134, P(≥5)=.051, P(≥8)=.021; best rep AUC `rep_best_buyer_rate5`=0.630, buyer/amm rate5≈0.596, creator rep≈0.516 (82% of mints have no creator history), market regime≈0.53. Best tape feature `a_late_share`=0.598.
- verdict: **reverted**. Champion unchanged.
- mechanism: at tp=5 break-even precision is ~19.6% vs 5.1% base — a ~4x lift. AUC≈0.63 cannot deliver that at top-1%; the reputation direction is right but the coverage (top-8 buyers, n≥3, prior_n=10) is too thin. Creator history is near-useless at 42 days.

## EXP-005 · 2026-10-28 · starter1 port (creation/tape counts, tp=5, top-1%)
- hypothesis: the minimal 6-count starter is a promotable floor.
- change: ran `tools/eval/starter1.py` (LGBM P(max_x≥5), threshold = top-1% of last-5 train days, embargo 7200s).
- folds: **−4.40 over 7 days** (green 4/7, hit rate 8.3%, takes 0–12/day). LB of the same family on an earlier window: +2.70 (ref 57709532, 2 takes).
- verdict: **not promoted**; demoted the champion it had been given (2-take day luck, no WF support).
- mechanism: at 8.3% hit rate vs 19.6% break-even, the policy is a coin-flip with negative drift; a 2-take day can print anything.

## EXP-006 · 2026-10-28 · starter2 cascade (other session) — claimed WF +19.0/16d
- claim: tape+launch+wallet-reputation cascade, tp=5, Q=1%, walk-forward +19.0 over 16 days.
- LB measurements: **−1.30** (ref 57725383) and **−6.21** (ref 57732102, 10-27 window); q=2% variant errored on row count.
- verdict: **not promoted** despite positive WF: two independent unseen windows printed negative, i.e. the WF gain did not transfer.
- lesson: investigate regime drift between the WF window and the live windows before trusting a +19/16d claim (see FAILURE_ATLAS F-16).

## EXP-006 · 2026-10-28 · calibration research: where is the edge, if anywhere?
- hypothesis: the cascade's ranking is usable but the *level* and *cut* are wrong; calibration, not ranking, is the binding constraint.
- method: pooled 16-fold out-of-fold predictions (`scratch/oof_cascade.parquet`, 7,663 tokens) → decile lift table (`scratch/lift_by_decile.csv`); honest per-fold cut×tp sweep with thresholds from cal only (`scratch/honest_tp_sweep*.csv`); absolute-threshold sweep on the same OOF.
- results — **decile lift**: top decile P(reach 5x)=13.0%, P(10x)=3.3%. tp=5 needs 21.3% on a cold day, so even the best 10% of scores cannot pay for tp=5; tp=10 needs 10.3% and is reachable.
- results — **honest per-fold sweep** (thresholds from cal): top-2% cut + tp=10 = **+10.3** total, 11.1 takes/day, 5.1% precision, worst day −10.7. top-1% + tp=5 = **−7.4** (this is the config that was shipped to LB). top-5% is catastrophic (−14 to −88).
- results — **absolute cut** on OOF: `p >= 0.35` + tp=10 = **+12.5** total, **1.9 takes/day**, 10.0% precision, **worst day −2.0**, 5/12 active days green. `p >= 0.20` + tp=10 = +13.9 but worst day −9.0.
- results — **league table** (`ranking_history.csv`, last 14 days): takes and PnL are monotonically anti-correlated (1–2 takes: −0.38 mean; 6–10: −1.14; 21–40: −6.43; 40+: −20.7). Best 14-day cumulative in the whole league is **+16.3 (1.26/day)**; top daily scores (55, 35, 27) always involve high tp or a wide net on a hot day.
- verdict: **promoted as the notebook config** — absolute cut 0.35 with tp=10 (best worst-day, positive total). Quantile cuts reverted. LB not re-tested (daily limit exhausted).
- mechanism: a quantile cut is relative to a *calibration day* distribution that drifts (a 2% cut took 7.5% of the test day); an absolute probability cut is invariant to that drift. tp=10 also buys enough payoff per hit (8.7) to survive the ~0.4–0.6 average miss.

## EXP-007 · 2026-10-28 · docs/specs/agent_specs TASK_01–05 implemented (worktrees + subagents)
- hypothesis: the five spec tasks (bug fixes, causal reputation, cascade, notebook pipeline, frontier alpha) convert the negative pipeline into a promotable one.
- delivered (each in its own worktree, merged):
  - TASK_01 direction/WSOL/failed/`is_test` fixes — `features.py`, `exp004_rep.py`
  - TASK_02 `src/qaggle/reputation.py` (1h resolution lag + 2h day embargo, EB shrinkage) — 10 tests
  - TASK_03 `pnl_vectorized` + `tools/eval/cascade_model.py` (5-seed cascade, tau from trailing resolved days) — vector==scalar on 10k triples
  - TASK_04 `notebooks/pipelines/submission_pipeline.py` (self-contained, atomic, all-zero fallback) — dry run 427 rows, checks pass
  - TASK_05 `hawkes_feats` (3 betas + obi + burstiness), cabal PPMI+SVD student, `src/qaggle/ev_engine.py` dual-critic SCRC-I
- features rebuilt from the fixed tape: 87 columns, 67 days, 38,828 labelled rows.
- measurements after fixes:
  - best single-feature AUC: `a_sol_sell` 0.602 (was 0.598); `a_late_share` 0.582; `burstiness_B` 0.561; `hawkes_obi_60s` 0.424 (inverted 0.576)
  - EXP-004 (rep, margin .25, 14 folds): **−20.18** (was −23.70) — bug fixes help slightly, not enough
  - TASK_03 cascade 14 folds: tp=5 **−14.90** (42 takes, 9.5% precision); tp=8 **−1.88** (18 takes, 5.6%)
- verdict: **all tasks shipped, none promotable**. Champion stays all-zero.
- mechanism: break-even precision at tp=5 is ~19.6%; the best features sit at AUC≈0.60, giving ~9.5% precision at the calibrated threshold. The specs fixed correctness, not signal. Winning requires AUC≥0.72, i.e. genuinely new information (full wallet graph over all participants, not top-k; cross-venue flow; creator/insider linkage).
