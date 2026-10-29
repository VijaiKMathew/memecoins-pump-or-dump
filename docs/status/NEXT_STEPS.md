# Next steps (rolling; append, never rewrite history)

**Last updated:** 2026-10-27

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
- [ ] Keep champion = all-zero until a policy has positive WF; the +2.70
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

## 2026-10-28 · EXP-010/011 closure

- [x] Score sweep (10 formulas) → `rep_buyer_rate5 + w * rep_best_buyer_rate5` wins; the plain
      reputation mean (+20.1) is beaten by ~35%.
- [x] Band widening tested and **rejected**: at the 0.5% depth precision is 17.8%, below the
      21.3% bar, and no exclusion filter (late-buy share, curve age, failed share, known share)
      fixes it. The policy's dormancy is intrinsic — the population just below the cut does not pay.
- [x] Hyperparameter sensitivity (`tools/eval/rep_sensitivity.py`): 20/50 settings clear the gate;
      shipped weight chosen for stability (6/10 clears, no configuration collapses).
- [x] Notebook regenerated and published (kernel v3, `vijaikm/memecoins-early-buyer-reputation-policy`).
- [ ] Remaining: the 14-day bot score depends on the reputation distribution staying in its recent
      range; if the window's score distribution keeps falling (it has since 2026-10-23), the policy
      will sit out every scored day. Watch the daily threshold: if it keeps rising while the day's
      maxima fall, the policy needs a second, independent score.
