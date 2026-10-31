> **Status update 2026-10-31 (Revision 5.0 — Global Optima & Gold Medal Edition):** **P0-1 through P0-5 and P1-1 are complete, and the Two-Window Gate Dilemma (`F-28`) + 5-Arm Harness Collapse (`F-29`) are resolved.** Active Champion **EXP-018** (`rep_buyer_regime_bundle_gated_tp5`: `rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`, `q = 0.998, tp = 5`, gated by causal 24h market 5x rate `rec_r >= 0.04` and anti-Sybil bundle filter `bundled_buys_count <= 2.0`) scores **+26.06 SOL** on 37 current folds (`24.49%` precision, worst day `−2.00 SOL`) and **+2.40 SOL** on the truly disjoint 21-fold earlier window (`28.57%` precision, worst day `−1.00 SOL`, flipping `−22.79` / `−31.29`), passing both `two_window_gate.py` and `promotion_gate.py`. In **EXP-019**, `src/qaggle/policy.py` and `src/qaggle/harness/global_leap.py` were upgraded so all 5 `AlphaArm` levers explore orthogonal Global Optima basins anchored on `EXP-018`.
> **Current binding problem (Path from `+26.06` Local Optimum to Gold Medal Top 10 `> +31.38 SOL` / `> +11.44 SOL` 14d Bot League):**
> 1. **Basin 4 & Basin 3 (`R1` Active-Regime Recall):** Expand the 30-day rolling roster with 1-hop burner co-buy propagation (`propagate_burner_reputation`), PPMI `TruncatedSVD` (`cabal_score_max`), and late-minute AMM order-flow (`a_late_buy_share >= 0.35`) to convert dormant active-regime days into high-precision trades (`>= 5` takes over last 20 folds at `>= 25%` precision).
> 2. **Basin 2 (`R2` Multi-Barrier Continuation):** Step up from `tp = 5` (`+3.70`) to `tp = 7` (`+5.70`) or `tp = 10` (`+8.70`) strictly when `min_mkt_hit5_24h >= 0.04`, `score >= 99.92th` pct, `a_sol >= 180 SOL`, `bundled_buys_count <= 2.0`, and calibrated continuation $P(\text{reach } 7 \mid \text{reach } 5) \ge 0.69$.
> 3. **Basin 1 & Basin 5 (`R3`/`R4` Anti-Rug & Consensus):** Add cross-venue curve exit (`curve_inventory_exit_share <= 0.25`), deployer rug veto (`creator_rug_rate_shrunk <= 0.55`), conditional miss-recovery ($\mathbb{E}[\text{loss}\mid\text{miss}] > -0.75$), and S6E10 multi-pillar consensus (`TASK_08`). Full detail: [`docs/plans/TOP_50_LEADERBOARD_PLAN.md`](../plans/TOP_50_LEADERBOARD_PLAN.md) Revision 5.0.

# Top-50 Current Issues and Roadblocks
> **Current state:** [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


**Assessment date:** 2026-10-28  
**Competition:** Memecoins Pump or Dump  
**Freeze:** 2026-11-30 23:59 UTC  
**Final scoring:** 2026-12-01 through 2026-12-14, sum of 14 unseen daily PnLs  
**Status:** Not yet on a credible top-50 trajectory

> **Core finding:** the binding constraint is not a shortage of modeling ideas. It is the absence of a *trusted, reproducible, leakage-free, positive-expectancy policy* that also runs inside the bot. Several results are directionally encouraging, but the current evidence is contradictory and at least one result is statistically implausible. Submitting a sophisticated policy before resolving those issues is the fastest way to miss top 50.

---

## 1. Executive Verdict

There are three distinct states that must not be confused:

1. **Interesting local result** — a walk-forward number that looks good.
2. **Trusted policy** — a result that survives leakage audits, calibration, paired seed comparisons, and an independent holdout.
3. **Deployable policy** — a notebook that reproduces the trusted policy in the 1-hour CPU bot and is correctly pinned for the final scoring window.

The project currently has (1), not (2) or (3).

### Current strengths

- The competition contract is now understood: one token/one decision, no daily cap, one ranked notebook, one-hour outcome availability, two-hour day-boundary buffer, one-hour CPU scoring budget.
- A legal tape+reputation baseline exists and runs on the last 16 daily folds.
- Wallet/creator reputation is confirmed by the public frontier as the most valuable feature family.
- The repository has a real walk-forward harness and an all-zero fallback.
- The public frontier’s strongest legal self-reports are in the +13 to +15 range over 14 folds, so the problem is hard but not impossible.

### Current weaknesses

- The best recorded leaderboard result is only **+2.70** for one visible day.
- The best walk-forward result, **+19.0 over 16 folds**, produced **-1.30** on the next visible day.
- A later experiment reports an implausible **+2,560.9** over 14 folds with **61.6% hit rate** and **78.7 takes/day**; it is not in the experiment ledger, has no submission, and is far outside the public legal range.
- No policy has passed a clean causal audit, calibration gate, seed-stability gate, or independent holdout.
- No self-contained Kaggle notebook has been timed in the bot environment.

**The planning truth:** if the current +19.0 walk-forward result were trusted, the project would be close to a viable top-50 attempt. If it is not trusted — and it is not yet — the project is still at the research-validation stage.

---

## 2. Current Evidence Snapshot

| Evidence | Result | Interpretation |
|---|---|---|
| EXP-001, unconditional `tp=5` | -21,025.8 over 65 folds; 0/65 positive | Entry without selection is catastrophic; no-information trading is not a strategy |
| EXP-003, token-local tape + per-level EV | -8.91 over 6 folds; visible LB -3.647 | Token-local microstructure alone is too weak; the fold sign matched the LB |
| EXP-005, starter-2 port: tape + launch + wallet reputation + cascade, `tp=5`, top-1% depth | +19.0 over 16 folds; 10/16 positive; 19.77% precision; 5.4 takes/day; visible LB -1.30 | Best walk-forward result, but near break-even and contradicted by the LB |
| EXP-004, snapshots + resolved reputation | +2,560.9 over 14 folds; 1,023 takes; 630 hits; 61.6% hit rate | Implausible relative to base rates and legal public results; must be treated as suspect |
| `loop_best`, creation-only `tp=5` | +6.35 over 7 folds; 50 takes; 11 hits; 22% precision | A modest local candidate, not a proven champion |
| Recorded best LB | +2.70, creation-only LGBM `tp=5` threshold 0.18 | Visible one-day result; not a final-score estimate |
| All-zero fallback | 0.00 | Safety floor only; not a reliable top-50 strategy |

### Why EXP-004 is the most urgent open issue

EXP-004’s reported totals imply an average of about **183 PnL/day** and **78.7 takes/day**, with **61.6% hits** across levels 3/5/8. That is far beyond:

- the host’s reported base rate of roughly 6.6% reaching 5x;
- the strongest located legal public self-report of roughly +13 to +15 over 14 folds;
- the +19.0 walk-forward result at 5.4 takes/day.

At face value, EXP-004 would dominate every public legal approach by two orders of magnitude. That pattern almost always means one of the following:

1. **Target leakage** — `max_x` or `final_x` information entered features through a join, cache, or stale processed file.
2. **Evaluation leakage** — the evaluated rows are not truly out-of-time, or the label set differs from the model’s training set.
3. **Feature contamination** — full-day or post-snapshot tape information leaked into a feature despite the apparent `ts_rel` cuts.
4. **A measurement bug** — the evaluation is scoring a different population or summing labels incorrectly.

Until this is resolved, **EXP-004 must not be submitted and must not be used to choose the production direction**. This is the single largest risk of a false top-50 belief.

---

## 3. P0 Roadblocks

### P0-1. No trusted positive champion

**Issue:** The two strongest signals disagree. The starter-2 port has a strong 16-fold walk-forward total, but its next visible-day LB was negative. The creation-only model has the best LB (+2.70) but weak walk-forward evidence. EXP-004 is unexplained.

**Why it blocks top 50:** A top-50 policy needs a positive 14-day sum, not one strong fold. With 5–6 takes/day and one miss moving the daily score by roughly a full point, a 16-fold total can be driven by a handful of trades. The current evidence does not establish that the edge survives a new regime, a new day, or a different seed.

**Immediate action:** Freeze promotion. Re-run the leading candidates under one pre-registered evaluation. Require a fresh 5–7 day confirmation block, paired seeds, and an independent audit before any new LB submission.

**Exit criterion:** One policy has a positive out-of-fold total, positive block-bootstrap median, acceptable calibration, and at least 8/10 seed runs positive.

---

### P0-2. EXP-004 is statistically implausible and unlogged

**Issue:** The reported 61.6% hit rate and 78.7 takes/day are incompatible with the known base rate and every legal public benchmark. The experiment is not in `docs/status/EXPERIMENTS.md`, has no LB result, and has no recorded leakage audit.

**Why it blocks top 50:** If it is a leak, it will collapse on the final data and consume the remaining development time. If it is real, the project still cannot ship it without proving causality and reproducing it in the bot.

**Immediate action:** Quarantine the result. Reproduce it with the future-row deletion test, target-column audit, cache invalidation, and a fresh holdout. Check every join and every cached parquet for label columns. Do not build on it until it either reproduces cleanly or is rejected.

**Exit criterion:** Either a written audit proves the result causal and reproducible, or the experiment is marked invalid and removed from consideration.

---

### P0-3. Feature and leakage controls are not yet strong enough

**Issue:** The current feature code has at least one known semantic problem: `src/qaggle/features.py` computes curve price/volume/count features from all curve rows, including reverted transactions, while the data guidance says trade/volume/price features must filter `failed == 0`. The same file feeds EXP-003 and EXP-004. The starter-2 feature path filters failed rows for some curve aggregates but not all code paths.

**Why it blocks top 50:** Failed transactions are not executed market data. Including them can distort price, volume, wallet concentration, and migration features. More importantly, the current project has no automated proof that:

- a token’s features are unchanged when later-migrating tokens are deleted;
- a token’s `tp` is unchanged when later test rows are deleted;
- wallet/creator outcomes are available only after `mt + 3600`;
- cached feature files are invalidated after label or price corrections.

**Immediate action:** Treat this as an integrity gate, not a modeling preference. Audit `features.py` and the starter-2 feature path, invalidate all processed caches, and rebuild with explicit failed-trade filtering. Add a future-deletion invariance test and a target-column exclusion test before trusting any score.

**Exit criterion:** A clean feature build passes all leakage and invariance checks, and the audit is recorded with the exact cache hashes.

---

### P0-4. Validation is too weak for a 14-day decision

**Issue:** The strongest result uses 16 daily folds and 5 seeds, but the final target is 14 unseen days. At 5–6 takes/day, a single positive or negative trade can flip a day. There is no nested model-selection protocol, no calibration curve gate, no PBO/DSR, no representative 14-day bootstrap, and no one-shot confirmation block in the current workflow.

**Why it blocks top 50:** The project is selecting among many feature sets, margins, seeds, and thresholds. The best walk-forward number is therefore upward-biased. A +19 total can be the maximum of many noisy attempts rather than a repeatable edge.

**Immediate action:** Pre-register the candidate set and run:

- 10 seeds per candidate;
- paired fold comparisons;
- a stationary block bootstrap of the 14-day sum;
- Brier skill and calibration slope/intercept;
- PBO and a deflated significance check;
- a single confirmation block after candidate definitions are frozen.

**Exit criterion:** The winner is selected by paired, pre-registered evidence, not by the highest single-fold total.

---

### P0-5. No deployable Kaggle notebook or frozen submission path

**Issue:** The current work is local. The feature and reputation caches under `data/processed/` will not exist in the bot. There is no clean-room notebook timing, no CPU-only 1-hour run, no fixed-seed determinism check, no version-pinning manifest, and no completed team-link workflow.

**Why it blocks top 50:** A model that wins locally but times out, fails to load data, depends on a cache, or scores the wrong version contributes 0 on a final day. A single zero day is costly in a 14-day sum.

**Immediate action:** Build the notebook early, not in the last week. It must train from attached data inside the run, write the exact current mint set, and finish in under one hour on 4 CPU cores. Time a cold run and leave at least 10 minutes of buffer.

**Exit criterion:** Three clean-room runs reproduce the same decisions within tolerance, use under the runtime limit, and pass `check_submission` and `check_pitfalls`.

---

### P0-6. The edge is still too small and too fragile

**Issue:** The best credible-looking walk-forward candidate has 19.77% precision at `tp=5`, with 5.4 takes/day. If the average miss is roughly -0.8, the break-even precision at `tp=5` is about 17.8%; at a full -1 loss it is 21.3%. A 19.8% precision is therefore only marginally above break-even and can be erased by a small change in the miss distribution.

**Why it blocks top 50:** The strategy is not yet robustly profitable; it is near the boundary where a little calibration drift produces a negative final score. The public best legal template is also only in the +13 to +15 range over 14 folds, so the target requires both a real edge and disciplined execution.

**Immediate action:** Prioritize the highest-value sources of lift:

- creator and top-buyer reputation with one-hour resolution;
- first-minute order flow, depth, drawdown, concentration, and flipper behavior;
- a conditional miss-payoff model rather than a constant miss assumption;
- calibrated multi-level EV rather than fixed `tp=5`;
- training-only depth selection and abstention.

**Exit criterion:** Precision and realized EV are materially above the level-specific break-even after calibration, not merely in one walk-forward run.

---

## 4. P1 Roadblocks

### P1-1. Data coverage is incomplete

The local tape currently has **43 pumpfun files and 42 pumpswap files**, forming **42 complete day pairs**. The pairs cover roughly 2026-08-21 through 2026-10-26, but days 2026-09-02 through 2026-09-25 are absent, and 2026-09-01 has a pumpfun file without a matching complete pumpswap file. The local competition folder is about **12 GB**, not the full 18.5 GB.

This does not necessarily block a final notebook, because the bot attaches the current training data. It does block:

- deeper local wallet/creator history;
- tests of regime stability over the missing period;
- confidence that local folds represent the full competition distribution.

**Action:** Keep the last 30 days complete and current; backfill only if the reputation study shows that history depth is the binding constraint. Do not spend days downloading the entire archive before proving the feature value.

### P1-2. Creator and buyer reputation is incomplete

The starter-2 reputation path focuses on AMM first-minute buyers. The strongest public evidence says creator history and broader wallet reputation are the largest gains. The current code does not yet model:

- creator/deployer reputation and repeat-launch behavior;
- first-minute buyer quality with full historical resolution;
- curve-phase buyers, not just AMM buyers;
- bundle/insider overhang interaction with reputation;
- cold-start coverage for unseen wallets.

**Action:** Add creator reputation and a causal buyer graph before adding more generic microstructure features. Measure lift on paired folds.

### P1-3. The target is being confused with the visible leaderboard

The Kaggle public board is not the final scoring board. The 199.27 top score is consistent with high-`tp` lottery behavior, while the official bot table is a one-day result and the final is the sum of 14 future days. The project does not yet have a defensible estimate of the final top-50 cutoff.

**Action:** Use the public board only for operational testing. Select policy by 14-day walk-forward distribution, lower confidence bound, and tail behavior. Do not tune to a single visible day.

### P1-4. MULTIPLE-COMPARISON AND OVERFITTING RISK

The repository already contains many loop evaluations, margin sweeps, feature variants, and a `loop_best.json` result. Without a complete trial registry, the observed winner is selected from an unknown number of attempts.

**Action:** Record every experiment, including failures. Require PBO below 0.20 and a deflated significance check before promotion. A candidate that wins after dozens of trials needs stronger evidence than a pre-registered candidate.

### P1-5. Concurrent work and repository-state risk

Background jobs and other sessions have changed files, caches, and data during the day. The repository currently shows modified status files, new untracked tools, and a data tree that has changed during the session. This creates reproducibility risk: a result may depend on a cache or file written by another process.

**Action:** Freeze a clean experiment snapshot before the next comparison. Record cache hashes and file manifests. Do not run destructive cleanup while another download or feature build is active. Never symlink the real data directory into a temporary worktree and then remove the worktree.

### P1-6. Calendar and freeze risk

There are about 33 days to freeze. The notebook port, clean-room timing, official bot run, team linking, and version pinning all need buffer. The current plan’s final upload target is 2026-11-27; that leaves only three days before freeze and roughly one or two visible rotations.

**Action:** Move the notebook prototype earlier. Treat 2026-11-20 as the latest date for a working self-contained notebook, not the start of the port.

### P1-7. Stale documentation and mixed score semantics

Some planning documents still contain claims that are wrong or unsafe: “daily take caps,” “two final submissions,” “455 fixed rows,” “guaranteed top 50,” and an “over-55 negative teams” statistic. These do not change the model, but they distort prioritization and can lead to a rule violation.

**Action:** Use the v2.0 top-50 plan and the official competition pages as the source of truth. Do not copy old plan arithmetic into experiment decisions.

---

## 5. What Is Not the Main Blocker

These are real topics, but they are not the current binding constraint:

- **More model families:** a new transformer or exotic architecture will not fix a leakage or validation problem.
- **Higher `tp`:** `tp=100` can be legitimate, but it is a variance lottery for a policy with a thin edge. The current problem is repeatability, not upside.
- **The exact top-50 cutoff:** it is unknowable until the final window. Optimize the distribution, not a guessed cutoff.
- **The 199 public score:** it is not the final objective and is not a template for repeatable PnL.
- **More feature count:** 300 features will not help if the causal joins and target semantics are wrong.

---

## 6. Unblock Sequence

### Next 48 hours

1. Quarantine EXP-004 and write a one-page audit: feature sources, joins, label columns, cache inputs, evaluation population, and hit-rate calculation.
2. Rebuild features with failed-transaction filtering and invalidate all processed caches.
3. Re-run the starter-2 candidate on a frozen cache with a fixed seed list and record the exact file hashes.
4. Verify the current visible-day submission against the current `sample_submission.csv` exactly.
5. Stop accepting new model directions until the leakage question is resolved.

### This week

1. Establish a clean 30-day tape set and a 14-day outer evaluation that does not reuse the selection folds.
2. Add creator/deployer reputation and causal buyer reputation.
3. Compare fixed `tp=5` and multi-level EV on paired folds with 10 seeds.
4. Add calibration diagnostics and a conditional miss model.
5. Register every trial and compute a first PBO/DSR checkpoint.

### Next week

1. Run a one-shot confirmation block on the two finalists.
2. Choose the production core or the challenger using pre-registered gates.
3. Port the winner into a self-contained notebook.
4. Run three cold CPU executions and measure runtime, memory, determinism, and exact mint coverage.
5. Upload early enough to observe at least one official bot rotation.

### Freeze week

1. Pin the intended notebook version with `/use`.
2. Confirm team link and submission description requirements.
3. Do not change the model after the confirmation block.
4. Keep the all-zero fallback ready.
5. Record the final version, official result, and all open limitations.

---

## 7. Go / No-Go Criteria for a Top-50 Attempt

A candidate is not ready to represent the project unless all of these are true:

- [ ] A written leakage audit covers target joins, caches, failed transactions, wallet outcomes, and future-row deletion.
- [ ] The candidate is not EXP-004, or EXP-004 has been independently reproduced and proven causal.
- [ ] Out-of-fold total PnL is positive with a positive bootstrap median.
- [ ] At least 8 of 10 seed runs are positive, or the seed distribution is otherwise explicitly accepted.
- [ ] Precision and realized EV are above the level-specific break-even after calibration.
- [ ] The strategy does not cap daily buys, rank test tokens, use test quantiles, or fit scaling on test.
- [ ] The edge survives removal of the best day and the best trade, or the fragility is explicitly documented.
- [ ] PBO is below 0.20 and the deflated check is non-negative.
- [ ] A clean-room notebook trains from attached data, runs in under one hour on CPU, and reproduces the same output.
- [ ] The submission matches the current mint set exactly and passes both submission checks.
- [ ] The final version is uploaded by 2026-11-27 and pinned.
- [ ] Team members are linked.

If the candidate fails the first two items, the project is not ready to chase top 50; it is still debugging evidence.

---

## 8. Bottom Line

The project has enough ideas, enough data for a credible local baseline, and a viable public template. The actual blockers are:

1. **Evidence integrity** — EXP-004 is too good to trust without an audit.
2. **Validation power** — 16 folds and a handful of takes cannot distinguish a real edge from noise.
3. **Feature correctness** — failed transaction filtering and causal joins need a clean rebuild.
4. **Edge size** — the best legal-looking policy is near break-even, not comfortably above it.
5. **Deployment** — there is no self-contained, timed, pinned bot notebook yet.

Resolving those five issues is the path to a credible top-50 attempt. Adding another model before resolving them is the path to a convincing local score and a disappointing final result.

---

## 9. Source Notes

- `docs/status/EXPERIMENTS.md`: EXP-001, EXP-003, EXP-005 and the current experiment ledger.
- `docs/status/SUBMISSIONS.md`: recorded LB results and visible-day outcomes.
- `CHAMPION.json`: best recorded local/LB candidate metadata.
- `scratch/exp004_results.csv`: raw unlogged EXP-004 per-day output.
- `src/qaggle/features.py`: token-local snapshot feature builder; curve rows are not uniformly filtered for failed transactions.
- `tools/eval/starter2_features.py`: tape, launch, and reputation features; some curve aggregates filter failed rows, but the feature path needs a full audit.
- `tools/eval/starter2_model.py`: 16-fold starter-2 walk-forward and `tp=5` threshold policy.
- `tools/eval/experiments/exp004_rep.py`: reputation experiment that produced the implausible result.
- `docs/plans/TOP_50_LEADERBOARD_PLAN.md`: revised dual-track plan and gates.
- Official evaluation: <https://www.kaggle.com/competitions/memecoins-pump-or-dump/overview/evaluation>
- Official rules: <https://www.kaggle.com/competitions/memecoins-pump-or-dump/rules>
- Official data: <https://www.kaggle.com/competitions/memecoins-pump-or-dump/data>
- Official standings: <https://www.kaggle.com/competitions/memecoins-pump-or-dump/overview/standings>
