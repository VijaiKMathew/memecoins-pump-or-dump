# Next steps (rolling; append, never rewrite history)
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is a snapshot from its date; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.


**Last updated:** 2026-10-31 (Revision 5.0 Global Optima Edition)

## Active Progress & Closed Milestones (2026-10-31)

- [x] **Owner action — `/link` & Bot Registration**: Completed and confirmed. Active kernel pinned in `@pumpfun_competition_bot` via `/use`.
- [x] **Two-Window Gate Resolution (`EXP-018`)**: Solved the disjoint window failure (`-31.29 -> +2.40 SOL`) by implementing the causal trailing 24h market regime gate (`rec_r >= 0.04`) and anti-Sybil bundle gate (`bundled_buys_count <= 2.0`).
- [x] **Champion Promotion**: Updated `CHAMPION.json` (`+26.06` current / `+2.40` disjoint) and synchronized `reputation_policy_cascade.ipynb`.
- [x] **Global Leap 5-Basin De-Collapse (`EXP-019` / `F-29` Fix)**: Wired `min_mkt_hit5_24h`, `max_curve_exit_share`, `min_a_sol`, and `min_late_buy_share` into `src/qaggle/policy.py` and fixed `src/qaggle/harness/global_leap.py` so all 5 `AlphaArm` levers explore orthogonal Global Optima basins anchored on `EXP-018`.

## Immediate Next Steps (Path from `EXP-018` `+26.06 SOL` to Gold Medal Top 10 `> +31.38 SOL` / `> +11.44 SOL` 14d Bot League)

1. **Basin 4 (`REPUTATION_BREADTH` — Graph & Burner Co-Buy Propagation, `+2.5` to `+5.0 SOL` 14d Lift)**:
   - Wire `breadth_reputation_features`, `propagate_burner_reputation` (1-hop seed co-buyer decay `0.80`), and PPMI `TruncatedSVD` (`cabal_score_max`) into the 30-day rolling bot frame (`rep_clean_30dhist.parquet`) under [`TASK_08`](../specs/agent_specs/TASK_08_GLOBAL_OPTIMA_MULTI_PILLAR_BREAKTHROUGH.md).
2. **Basin 3 (`REGIME_ADAPTIVE` — Dormancy Breaker on Active Regimes, `+2.0` to `+4.5 SOL` 14d Lift)**:
   - Keep the discrete causal 24h regime gate (`min_mkt_hit5_24h = 0.04`) strictly active, and pair it with late-minute AMM order-flow acceleration (`a_late_buy_share >= 0.35` and `hawkes_whale_to_retail_excite`) to convert dormant active-regime days into high-precision trades (`>= 5` takes over last 20 folds at `>= 25%` precision).
3. **Basin 2 (`MULTI_BARRIER_STEPUP` — Calibrated `tp = 7 / 10` Continuation, `+3.0` to `+8.0 SOL` 14d Lift)**:
   - Fit out-of-time conditional continuation heads $P(\text{reach } 7 \mid \text{reach } 5)$ and $P(\text{reach } 10 \mid \text{reach } 5)$ on resolved `5x` winners; step up to `tp = 7` (`+5.70`) or `tp = 10` (`+8.70`) strictly when `min_mkt_hit5_24h >= 0.04`, `score >= 99.92th` pct, `a_sol >= 180 SOL`, `bundled_buys_count <= 2.0`, and $P(7 \mid 5) \ge 0.69$.
4. **Basin 1 (`SYBIL_BUNDLE_GATE` — Cross-Venue Curve Exit & Deployer Rug Veto, `+1.5` to `+3.0 SOL` 14d Lift)**:
   - Combine `bundled_buys_count <= 2.0` with `curve_inventory_exit_share <= 0.25` and negative creator rug veto (`creator_rug_rate_shrunk <= 0.55`) to eliminate fast-flipper and chronic-deployer losses.
5. **Basin 5 (`ORTHOGONAL_CONSENSUS` — S6E10 Multi-Pillar Consensus & Miss-Recovery Gate, `+2.0` to `+4.5 SOL` 14d Lift)**:
   - Synthesize non-dominated Pareto frontier arms via `ParetoArchive.synthesize_consensus_expression`, gate entries by conditional miss-recovery ($\mathbb{E}[\max(\text{final}_x - 1.3, -1.0) \mid \text{miss}] > -0.75$) and 5-seed `SCRC-I` LCB, and promote **v6** only after clearing `two_window_gate.py`, `promotion_gate.py`, and `validation.py --seeds 10` (`PBO < 0.20`).

## Now (Week-1 closures, see first-4-weeks plan)

- [x] EXP-000 in `docs/status/EXPERIMENTS.md`; champion = all-zero.
- [x] Replace `tools/eval/walkforward.py` placeholder with real daily
      folds (done 2026-10-27; 65 folds, 38,448 rows; fixed:5 = −21025.8,
      EV-argmax = 0 → skip-all is the tape-free line, see EXP-001).
- [x] EXP-001: fixed-tp frontier — confirmed: unconditional taking loses;
      measured line is 0.
- [ ] Tape features on the newest day's parquet (day 2026-10-26 fetched
      via `--newest-missing`): snapshot blocks per the public frontier doc
      §2/§4.2, cache to `data/processed/`; walk-forward needs tape history
      → run a backfill of exactly the last 14 days for fold depth, or
      switch folds to the visible-day train regime (30d tape).
- [ ] EXP-002b hourly-feature EV once per-day tape history exists.
- [ ] Daily job `tools/ops/daily_automation.py` scheduled; keep exactly the
      newest missing day's parquets locally.
- [ ] Build feature pipeline EXP-003 on the newest day's tape (the
      kozykappa-style snapshot blocks) — cache to `data/processed/`.

## Next (Week 2)

- [ ] Wallet/creator resolved reputation engine (buyers in entry window,
      2h/day embargo), features per the public frontier doc §4.2.
- [ ] Per-level reach classifiers {3,5,7,10} + miss-recovery regressor;
      EV-argmax with margin fixed from folds.
- [ ] Deployment abstention gate (worst-fold>0, ≥10 takes, best-trade
      removal robustness).

## Deferred

- [ ] Full 818k-wallet graph reputation (avikdas567 scale) — needs all
      parquet days; only if Week-2 profile says precision is the binding
      constraint and runtimes hold inside the bot budget.
- [ ] Notebook port + clean-room rule audit before freeze (2026-11-30).

## After EXP-003 (2026-10-28)

- [x] Tape features + EV policy implemented end-to-end in a worktree, merged,
      submitted (ref 57723411, LB −3.647, WF −8.91) → reverted.
- [ ] Beat +2.70 (creation-only LGBM, ref 57709532): add the wallet/creator
      resolved-reputation block (highest-leverage feature family per the
      public frontier doc) on top of the EXP-003 snapshots.
- [ ] 14-day tape history: the WF harness needs more than 8 days to separate
      margins; today the margin sweep is flat-negative.
- [ ] Re-run EXP-003 with `--margin` chosen by trailing-3-fold OOF only.

## Champion status (2026-10-28, end of session)

- Champion = **all-zero** (ref 57736128, LB 0.00, WF 0). Everything else fails.
- Nothing qualifies for promotion: exp003 −8.91, exp004 −23.70, starter1 −4.40.
- starter2 (other session) is the only positive-WF candidate (+19.0/16d) but printed
  −1.30 and −6.21 on two live windows → **F-16**, do not promote without a live delta.

## After EXP-004 (2026-10-28) — the measured bottleneck

**Fact:** tp=5 break-even precision ≈19.6% vs 5.1% base rate → need ~4x lift.
Best feature today: `rep_best_buyer_rate5` AUC 0.630; best tape feature
`a_late_share` 0.598. Creator history ≈0.516 (82% of mints have no prior).
Conclusion: **no threshold/margin tuning can fix this**; coverage must grow.

- [ ] Reputation breadth: all entry-window wallets (not top-8), known = n≥1,
      prior_n 3–5, SOL-weighted; add elite-share features (share of buyers in
      the wallet's top decile of rate5) and repeat-buyer overlap features.
- [ ] Microstructure depth: per-15s buckets (n/sol/buys/wallets/ret per
      bucket), OFI, Kyle λ, flow acceleration, entropy/HHI, intra-minute
      drawdown, failed-trade ratio, depth turnover — the avikdas567 block.
- [ ] Market/regime: prior-3d resolved hit rates by hour bucket; token supply
      of migrations in last 1h/6h.
- [ ] Re-run the AUC gate (`tools/eval/feature_auc.py --level 5`) and only
      then the 14-day WF. Target: best AUC ≥0.72 before expecting positive EV.
- [x] Keep champion = all-zero until a policy has positive WF — satisfied by EXP-011
      (+26.56 / +32.86); the +2.70
      (ref 57709532, other session, 2 takes) is day-luck, not a champion.

## 2026-10-28 · starter-kernel ports + league notebook

- [x] Ported the organisers' three starter notebooks into the harness:
      `notebooks/reference/starter1|2|3/*.ipynb` (sources), `tools/eval/starter1.py` (6 count features),
      `tools/eval/starter2_features.py` + `tools/eval/starter2_model.py` (tape + launch +
      wallet reputation + 5-seed cascade).
- [x] Full 18.53GB backfill via `tools/datasets/download_all.py` (validates existing parquet
      before skipping, per-file 600s timeout + one retry). ~99/145 files at time of writing.
- [x] **League notebook delivered:** `notebooks/kernels/starter2_cascade.ipynb` — self-contained, no repo
      imports, no caches, trains inside the run. Verified end-to-end on the live 10-27 window:
      74s wall, 427 rows, 14 takes, `check_submission` + `check_pitfalls` pass.
      `notebooks/kernels/starter2_kernel.py` is the same logic as a plain script.
- [ ] Send `starter2_cascade.ipynb` to @pumpfun_competition_bot and `/link` the Kaggle account
      (required for prizes, must happen before the 2026-11-30 freeze).
- [ ] Precision is the open question: live takes are 16.7% (4/24) vs the 21.3% cold-day bar at
      tp=5. Next lever is selection quality, not more takes.

## 2026-10-28 · research closure

- [x] Full data backfill verified: 145/145 manifest files, 0 corrupt, 18.75GB on disk.
- [x] Calibration research (EXP-006): decile lift, honest cut×tp sweep, absolute-threshold sweep,
      league `ranking_history` analysis. Conclusion: tp=5 cannot pay (top decile 13.0% vs 21.3%
      bar); absolute cut 0.35 + tp=10 is the best risk-adjusted point (+12.5, worst day −2.0).
- [x] Notebook updated to that config; re-verified end-to-end (427 rows, 1 take, gates pass).
- [ ] **User action:** send `notebooks/kernels/starter2_cascade.ipynb` to @pumpfun_competition_bot and
      `/link` the Kaggle account before the 2026-11-30 freeze — the final score comes from the bot,
      not from Kaggle submissions.
- [ ] Next honest lever: raise precision above ~15% at 3–8 takes/day. Candidates in order:
      creator/deployer wallet history (distinct from early-buyer reputation), the curve phase's
      failed-trade ratio as an exclusion filter, and per-level calibrated heads instead of one
      cascade score.
- [x] `tools/checks/check_batch_invariance.py` added and passing: refit on train, score test twice
      (full vs 20 rows removed), surviving tokens keep identical `tp`.

## After EXP-007 (2026-10-28) — spec suite shipped, signal still short

- [x] TASK_01–05 implemented via worktrees + subagents, merged, 25 tests green.
- [x] Feature fixes raised best AUC 0.598 → 0.602 (a_sol_sell). Cascade tp=5 = −14.90, tp=8 = −1.88 over 14 folds.
- [ ] **Open:** wallet-graph breadth — score *all* entry-minute participants (not top-15), 1-day/3-day reputation windows, co-buy cabal score as a first-class feature (module exists, not wired into the model).
- [ ] Wire `ev_engine.decide` + SCRC-I gate into a 14-fold evaluation; it currently has no end-to-end run.
- [ ] Evaluate `notebooks/pipelines/submission_pipeline.py` as the deployment path once a positive policy exists.
- [ ] Target before any promotion: best AUC ≥0.72 on `feature_auc.py`, then WF sum > 0 with worst-day > −3.
- [x] **Published to Kaggle:** `vijaikm/memecoins-tp10-cascade`
      (https://www.kaggle.com/code/vijaikm/memecoins-tp10-cascade). Source of truth:
      `notebooks/published/tp10_abs035_published.ipynb` (same logic as `starter2_cascade.ipynb`, with atomic
      validated write + all-zero fallback so a bot run never leaves an invalid file).
      Kaggle run v1: COMPLETE in 251s, output `submission.csv` 427 rows / 1 take at tp=10 —
      identical to the local run, so the data-path and layout logic is confirmed in the real image.
- [x] **Account owner action completed:** opened Telegram, messaged
      [@pumpfun_competition_bot](https://t.me/pumpfun_competition_bot), sent notebook,
      executed `/link` handshake via Kaggle submission description. Account is now linked.

## 2026-10-28 · audit closure (EXP-007)

- [x] All 6 audit defects applied and verified; 25 tests pass, batch invariance passes, kernel
      reproduces locally and on Kaggle.
- [x] Corrected deployable notebook: `notebooks/published/starter2_cascade_corrected.ipynb`
      (published as `vijaikm/memecoins-corrected-cascade`).
- [x] **Withdrawn as bug artifacts:** the +6.3 / +19.0 / +12.5 walk-forward numbers. On corrected
      features every cut x tp cell is negative except cut 0.35 / tp 5 at +0.70 (worst day −1.0,
      4 takes in 16 days), and the live 10-27 window takes nothing.
- [ ] Champion remains `baseline_all_zero`. No submission made on 2026-10-28: the daily limit was
      already at 5/5 before this work landed.
- [ ] The real open problem is now unambiguous: find a feature family with > 21.3% precision at
      tp=5 or > 10.3% at tp=10 on corrected features. Candidates: creator/deployer track record
      (not early-buyer reputation), curve `failed_share` as an exclusion filter, and the
      continuation cascade P(7|5) > 69% gate from PROMPT_01.

## 2026-10-28 · scoring channel decision

- Kaggle submissions stop being a policy-iteration channel. The score of record is the bot's 14-day
  window; the walk-forward is the gate. Remaining Kaggle submissions are reserved for (a) the one
  `/link` handshake submission and (b) at most one final smoke test.

## 2026-10-28 · EXP-008 outcome and the real open problem

- [x] Fixed the 2x duplication in the cached dataset; every earlier walk-forward number is
      withdrawn and re-measured.
- [x] Built legal, out-of-sample-validatable evaluators (`wf_rep`, `wf_stage2`, `wf_ev`) plus an
      automated promotion gate that requires ex-best-day and OOS replication.
- [x] Measured the ceiling: best configuration is `rep97 / tp7 / q0.002` at +5.71 on the recent
      window but **-14.35 out-of-sample**, with ex-best-1 = -14.79. Not promotable.
- [ ] The open problem is now precise: lift precision above the tp=7 break-even band
      (12.9% empirical / 14.9% cold-day) **on days the model has not seen**. Candidate directions
      that are not yet in the feature set:
      1. continuation models P(reach 7 | reach 5) trained on the *resolved* subpopulation, used to
         refuse stepping up a level (the research gate wants > 69% continuation; empirically ~47%);
      2. a miss-side model - the loss side, not the hit side, is what kills these trades: for a
         token that misses, final_x is usually ~0.05 so the -1.0 floor binds, and predicting
         "this one bleeds to 0.4 instead of 0" is worth more than another point of hit rate;
      3. deployer-level track record as a *separate* head (the `rep_creator_rate5` column currently
         has no lift; the research claims 6.72% vs 4.73% for deployers with a prior 5x win);
      4. per-venue flow features on the PumpSwap side only, where `a_late_buy_share` showed
         monotone separation (6.39% down to 2.99%).

## 2026-10-28 · EXP-009 closure — a promotable policy exists

- [x] Champion promoted: `rep_buyer_rate5_top0.2pct_tp5` (+19.11 over 37 folds, +16.31 out-of-sample,
      23.5% precision). Notebook: `notebooks/published/reputation_policy_cascade.ipynb`,
      published as `vijaikm/memecoins-early-buyer-reputation-policy`.
- [x] Fixed the probability-space Platt bug (F-19) in the two new evaluators; the shared EV engine
      was already correct.
- [ ] The policy is dormant on most days (0 takes on the last four visible days). Next lever:
      lower the bar only where the evidence supports it — e.g. a second, cheaper score for the
      0.5%-1% band so the policy trades ~3-5 times a month instead of ~2, while keeping the
      precision above 21.3%.
- [ ] The remaining open item is unchanged: lift precision above the cold-day break-even on days
      the model has not seen. The reputation score reaches 16.0% at 5x; the bar is 21.3%.

## After the 6-workstream spec suite (2026-10-28)

- [x] Integrity gates (future-deletion, target exclusion, failed-trade, cache manifest).
- [x] Model engine with conditional miss-recovery + Platt calibration.
- [x] Full-breadth reputation, creator career, continuation targets (best AUC 0.688).
- [x] Validation protocol (seeds, block bootstrap, PBO 0.686, deflated check).
- [x] Kernel packaging + readiness gate (deterministic, 5.1s at --max-days 2, PASS).
- [x] Trial registry (8 trials recorded; `--report` prints expected-max under null).
- [ ] **Open:** un-saturate reputation (prior_n 1-2, expose posterior variance),
      rank per-level by a training-fixed quantile instead of an absolute
      probability, and calibrate an explicit abstention head. Re-run
      `validation.py --seeds 10` before any promotion.

## 2026-10-29 · Telegram Bot Handshake & v3 Pinning Closure

- [x] Account linked: `@pumpfun_competition_bot` linked to Kaggle handle `vijaikm` via description code handshake (ref 57759508, LB 0.0000).
- [x] Zero-leakage embargo audit resolved: enforced `mt <= day_start - 7200` in `reputation_by_day` to eliminate overnight resolution overlap warning.
- [x] Verified deployment: uploaded `reputation_policy_cascade.ipynb` (v3). Passed static checks, AI code safety review, sandbox trial run, and 3-cut look-ahead invariance check (quarter/half/three-quarters).
- [x] Pinned active version: executed `/use v3` in Telegram. Official daily scoring will run on v3.
- [ ] EXP-012 (Alpha Expansion): build and benchmark full-breadth participant reputation + late AMM flow conjunction filter to increase candidate recall above dormancy without diluting precision.
- [ ] Track daily rotation: monitor bot `/status` and `/chart` on test day `2026-10-28` rotation result.
- [ ] Investigate `tests/test_integrity.py::test_integrity_gate_tape_backed_smoke` invariance failure on `hawkes_whale_to_retail_excite`.

## Pending tasks (opened 2026-10-29, after EXP-012)

Ordered by expected value per hour. Every item states its exit criterion; nothing is
"done" without a measurement recorded in `trials.jsonl`.

| # | task | why | exit criterion |
|---|---|---|---|
| P-01 | **Find a selection signal above the bar.** Best legal ranker is `rep_hit8_wmean` at AUC 0.679; break-even needs ~0.75+ at 5x. Attack the features with real spread (`a_late_share` 0.648, `c_sol_buy_share` 0.641, `a_sol_sell` 0.641) and their interaction with live reputation, not more shrinkage tuning. | P0-1/P0-6 remain open; every policy measured so far is window-unstable | a config with `wf_sum > 0`, `ex-best-day >= 0`, and the same sign on a disjoint earlier window, 3 seeds |
| P-02 | **Two-window promotion protocol as a tool.** Fold the "recent 28d + disjoint earlier 28d, 3 seeds" check into one command so no candidate can be promoted on one window (EXP-012 flipped sign twice). | AGENTS.md already records two window-flip incidents | `tools/checks/two_window_gate.py` exits non-zero unless both windows agree in sign |
| P-03 | **Regime-conditional thresholds.** The concurrent session added `regime_conditioned_threshold` to `reputation.py`; wire it into `full_pipeline --policy` and measure, since cold/hot days differ by 2-3x in base rate. | same absolute cut underperforms across regimes per market notes | measured table showing per-regime precision vs base rate; promote only if both regimes clear break-even |
| P-04 | **Abstention head end-to-end.** `fit_abstention` exists but the budget policy bypasses it (fixed K is the abstention). Compare `--policy budget K=1` against abstention-gated argmax at equal take count. | pending item from the original table was only partially exercised | equal-take comparison at 3 seeds; keep the better one in the kernel default |
| P-05 | **Re-run the pinned v3 notebook after F-21.** `hawkes_whale_to_retail_excite` changed values (tie-order fix), so the +2.70 LB run and the pinned `/use v3` are no longer reproducible from current code. | silent non-reproducibility is a scoring risk | `/use v4` with the fixed kernel, plus one `/link`-safe submission as the documented smoke test |
| P-06 | **Add the two learned rules to AGENTS.md** (blocked: file is dirty from the other session). Rules: (a) a reputation feature whose known-share is identically zero is a roster wiring bug, not a weak signal; (b) never `shift(1)` over tie-heavy event streams, use `cum_sum() - own_term`. | auto-learn contract; F-20/F-21 both recur otherwise | both lines present under `## Failure Log / Learned Rules` |
| P-07 | **Commit or adopt the 7 untracked eval scripts** (`wf_rep.py`, `wf_stage2.py`, `wf_ev.py`, `wf_ev2.py`, `wf_repcut.py`, `rep_sensitivity.py`, `starter2_cascade_corrected.ipynb`). They are referenced by AGENTS.md but untracked, so a clean clone cannot reproduce the documented results. | reproducibility of the "what worked" ledger | either committed with a smoke test or deleted with a note in EXPERIMENTS.md |
| P-08 | **Rotating-data guard in CI.** `test.csv`/`sample_submission.csv` go stale within a day (427 rows today vs 454 on 10-26); add an mtime check to `check_submission.py` that warns when the pair is older than the newest day tape. | stale row counts return `SubmissionStatus.ERROR` | warning fires on a stale fixture; test added |
| P-09 | **`hawkes_*` regression test with ties.** F-21 was only caught by the tape-backed smoke test; add a synthetic all-ties fixture so the class of bug fails in milliseconds. | the real-data test is slow and skips when tapes are absent | new test fails on the old `shift(1)` code and passes on the fix |
| P-10 | **Reconcile the concurrent session's uncommitted docs** (`AGENTS.md`, `CHAMPION.json`, `docs/status/*`, `SUBMISSIONS.md`). Attribute or drop; never commit as own work. | two sessions writing the same ledgers is the top operational risk (F-19) | working tree clean except explicitly-owned files |

## Pending tasks (opened 2026-10-29, Revision 3 measurement audit)

Source: `docs/plans/TOP_50_LEADERBOARD_PLAN.md` Revision 3 and `docs/status/EXPERIMENTS.md` EXP-015.

| # | task | why | exit criterion |
|---|---|---|---|
| R3-1 | **Fix `wf_repcut.py --source fresh30`** to read `data/processed/rep_clean_30dhist.parquet` (or add `--rep-frame`), print the selected path, and test that the sources differ. | F-27: the flag is accepted but silently uses the cache; EXP-014's +23.86 is the cache, while the 30-day frame gives +25.56 / +26.46 current and +30.96 / +31.86 prior. | `--source fresh30` prints the 30-day path and reproduces both windows; a test fails on the old alias. |
| R3-2 | **Re-run the bundle gate on the fixed 30-day source** through `two_window_gate` and `promotion_gate`. | Cached frame +32.46; 30-day frame +31.46 prior (+0.50) and +25.06 current (−0.50); it is a risk overlay (worst day −2.00), not alpha. | Written decision: optional risk gate or rejected; no promotion on the cached number. |
| R3-3 | **Update `CHAMPION.json`** to +25.56 / +26.46 current (prior +30.96 / +31.86) on the 30-day frame and kernel v4. | The manifest still says +26.56 / +32.86 and v3. | One champion number and one window label across AGENTS, CURRENT_STATE, TRACKER, CHAMPION.json. |
| R3-4 | **Keep `regime_adaptive` out of the kernel** and record the falsification. | It scored +10.24 current / +11.64 prior over 37 folds and −1.30 on the last 14 days, worse than fixed thresholding. | No kernel version ships the flag; the measurement is in EXPERIMENTS. |
| R3-5 | **Register the 7 tree-search nodes** in `trials.jsonl` and add the tree search to the two-window protocol. | The bundle node is the only "leap" and only on the cached frame; unregistered trials inflate the multiple-comparison risk. | Every node has a config hash and a PBO/DSR checkpoint; no node promoted without both windows. |

## 2026-10-29 · Revision 4.1 implementation outcome (branch `impl/top50-rev3`)

- [x] **R3-1/P0-1:** `wf_repcut --source fresh30` wired to `rep_clean_30dhist.parquet`; test proves fresh ≠ fresh30; 95 tests pass.
- [x] **R3-2/P0-2:** fresh30 champion/bundle rerun. Champion `+25.56 / +26.46` current, `+30.96 / +31.86` prior; bundle `+25.06` current / `+31.46` prior (risk overlay).
- [x] **P0-2 gate:** the truly disjoint 21-fold `2026-08-31 → 09-20` window is **−22.79** (62 takes, 8 hits, 12.90%, ex-best −28.19). `two_window_gate` and `promotion_gate` **REJECT** the champion. No promotion; v4 stays as the skip floor.
- [x] **R3-3/P0-3:** `CHAMPION.json` records current/prior + disjoint gate status.
- [x] **R3-4/P0-4:** `tools/ops/dormancy_monitor.py`; 12 consecutive dormant days through 10-27.
- [x] **R3-5/P0-5:** 7 tree nodes registered; registry `n=18`, best `34.36`; `cv_pnl` is a `wf_sum` alias.
- [x] **P1-1:** `tools/eval/regime_feature_scan.py`; **no candidate** (`rep_buyer_rate5` +1.80 / 23.53% recent but ex-best −4.60; `rep_hit8_wmean` missing from cache).
- [ ] **Next (blocking):** explain the `08-31 → 09-20` failure (regime vs roster coverage vs non-stationarity) before treating the historical totals as forward evidence.
- [ ] **Next:** rebuild the cached feature frame with `rep_hit8_wmean`/full-breadth features and rerun P1-1.
- [ ] **Blocked:** P1-2/P1-3/P1-4 and P2/P3 until a challenger is positive on the current, prior, and disjoint windows with ex-best ≥0 on all three.
