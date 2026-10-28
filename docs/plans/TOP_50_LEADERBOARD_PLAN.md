# Top-50 Execution Plan: Memecoins Pump or Dump

**Document version:** 2.0  
**Plan date:** 2026-10-28  
**Evidence cut-off:** 2026-10-28  
**Freeze:** 2026-11-30 23:59 UTC  
**Final scoring:** 2026-12-01 through 2026-12-14, sum of 14 daily PnLs on data unseen at freeze  
**Primary objective:** maximize the probability of a top-50 final finish  
**Secondary objective:** never turn a positive-edge policy into a negative score through operational or rule failures  
**Chosen posture:** dual-track — a robust production core plus a separately validated higher-upside challenger

> **Top 50 is a probabilistic objective, not an entitlement.** No amount of daily PnL arithmetic guarantees a rank on 14 unseen days. This plan optimizes the distribution of the final 14-day sum, with a hard preference for positive expectancy and a fallback to `tp=0` if no candidate clears the gates.

---

## 1. Executive Decision

The repository currently has an all-zero champion and no tape-based model. The public frontier has a credible, legal template but its self-reported results are modest. The correct plan is therefore not to chase the top public leaderboard score; it is to:

1. Reproduce the strongest **legal** public skeleton.
2. Make creator/wallet reputation and first-minute microstructure the primary edge.
3. Replace fixed-`tp` guessing with calibrated, action-contingent expected-value selection.
4. Validate on purged, embargoed, rolling daily folds and deflate for the number of experiments tried.
5. Ship exactly one ranked notebook, with enough operational margin that no final day scores zero because of a timeout or broken submission.

**The dual-track decision:**

| Track | Role | Policy | Promotion condition |
|---|---|---|---|
| **A. Production core** | Must-ship floor | Fixed `tp=5`, calibrated `P(max_x >= 5)`, training-fixed threshold, default skip | Positive walk-forward expectancy, acceptable calibration, full rule audit |
| **B. Upside challenger** | Attempt to improve rank | Multi-level reach + conditional miss recovery + EV argmax over `tp`, default skip | Must beat Track A on paired folds and pass overfitting/tail gates |

At freeze, the ranked notebook is **one** notebook. If Track B does not clear its gates, Track A ships. If neither clears the production floor, ship `tp=0` rather than a negative-expectancy lottery.

---

## 2. Why Version 1.0 Needed Replacement

The prior plan had the correct high-level direction but several binding errors and unsupported claims:

| Version 1.0 issue | Correct position |
|---|---|
| “Maximum 8–12 takes per day” | A daily buy cap is explicitly prohibited. Selectivity must come from per-token EV thresholds, never a daily quota. |
| “Choose two final submissions” | The bot scores one ranked notebook. A team is scored on its leader’s notebook. |
| “+21 to +35 cumulative guarantees Top 50” | Unsupported. The field, final cut, and 14 unseen days are unknown; top 50 cannot be guaranteed by a fixed PnL total. |
| “Exactly 455 test tokens” | Test size varies with market activity. The latest official table had 454; validation must follow `sample_submission.csv`. |
| “Two-hour wallet-history embargo” | The host excludes the last two hours before the test day. Outcome availability is one hour after each token’s own snapshot. Two hours is a conservative buffer, not the resolution rule. |
| “`final_x <= -0.8` rug threshold” | Dimensionally wrong: `final_x` is a price multiple. A held loss of approximately `-0.8` corresponds to roughly `final_x <= 0.5`. |
| “`tp >= 20` always a trap; never exceed 10” | The official overview reports approximately 0.4% reach at 20x and 0.08% at 50x, and `tp=100` can sometimes be legitimate. A `tp <= 10` policy is a risk choice for this plan, not a competition rule. |
| “Public LB is one day” | The official standings table is one shared day. Kaggle’s public sandbox scores each submission on its then-attached window. Neither is the final 14-day result. |
| “<1.5h CPU target” | Ambiguous. The bot allows 1 hour wall time on 4 CPU cores and 31 GB; a Kaggle development kernel is estimated at 3.5–4 hours. Both budgets must be respected separately. |

The other important correction is strategic: the visible Kaggle leaderboard is not the final frontier. Its 199.27 top score is consistent with a high-`tp` lottery — for example, two `tp=100` hits alone contribute `2 x (100 - 1.3) = 197.4` — whereas the final score is the sum of 14 future daily results. A robust plan must optimize repeatability, not one spectacular day.

---

## 3. Competition Contract

| Item | Binding fact |
|---|---|
| Entry decision | Snapshot at migration + 60 seconds; entry price is the price after the last trade at or before that snapshot |
| Outcome window | `(snapshot, snapshot + 1 hour]` |
| Reach definition | Sustained maximum after discarding the top `max(1%, 1)` highest-priced trades; if too few trades exist for the trim, no take-profit level is considered reached and the position is held to the end |
| `final_x` | Last price in the outcome window divided by entry price |
| Allowed action | `tp=0` means skip; otherwise `tp` is a real number in `[3, 100]` |
| Cost | `0.3` per entered position |
| Loss floor | `-1.0` per entered position |
| Train/test split | Rolling 30-day train and next-day test; the last two hours before test are excluded from train |
| Label availability | A token’s outcome becomes usable one hour after its own snapshot |
| Data tape | Growing from 2026-08-21, partitioned by UTC migration day; `train_archive.csv` extends history |
| Final ranking | One ranked notebook retrained daily; sum of 14 daily PnLs after freeze |
| Runtime | CPU only, 4 cores, 31 GB, 1 hour wall in the bot |
| Internet | Disabled during scoring; no on-chain outcome lookup |
| Code | Train inside the run; no embedded weights, pickles, base64 models, or literal fitted coefficients |
| Decision invariance | One token, one decision; no buy caps, best-N, test ranks, test quantiles, test scaling, or whole-file statistics |
| Publication | Every uploaded notebook version becomes public; prize review applies |
| Team | Maximum 10; scored on the leader’s notebook; every member must link |

**Hard-fail rules for every experiment:**

- No feature may use information after the token’s own snapshot.
- No cross-token outcome may be used before `mt + 3600`; retain the competition’s 2-hour day-boundary buffer.
- No test-day aggregate, rank, quantile, scaling, or take-count dependency.
- No hard-coded test row count.
- No on-chain lookup and no pretrained weights.
- No daily cap disguised as risk management.

---

## 4. Payoff Mathematics and the Real Difficulty

For an entered position:

- If the sustained maximum reaches `tp`: payoff is `tp - 1.3`.
- Otherwise: payoff is `max(final_x - 1.3, -1)`.

The expected value is:

`EV(tp | x) = p(tp | x) * (tp - 1.3) + (1 - p(tp | x)) * m(tp, x)`

where `m(tp, x)` is the expected held payoff conditional on missing `tp`.

The break-even hit probability, when the miss payoff is `m`, is:

`p* = -m / ((tp - 1.3) - m)`

| `tp` | Break-even at `m=-1.0` | Break-even at `m=-0.5` | Break-even at `m=0` |
|---:|---:|---:|---:|
| 3 | 37.0% | 22.7% | 0% |
| 5 | 21.3% | 11.9% | 0% |
| 7 | 15.9% | 8.4% | 0% |
| 10 | 10.3% | 5.4% | 0% |
| 20 | 5.1% | 2.6% | 0% |

Two implications drive the modeling plan:

1. **A fixed 22% precision target at `tp=5` is not a law.** It is approximately break-even only when misses lose nearly the full stake. Fitted miss recovery can lower the hurdle; a worse miss distribution can raise it.
2. **More takes are not automatically better.** Negative-EV entries destroy the sum. The correct control is a per-token EV hurdle with abstention, not a daily quota.

The base rate makes selection mandatory. The [host’s EDA](https://www.kaggle.com/code/parrotexplorator/pump-or-dump-3-data-analysis) reports roughly 6.6% of tokens reaching 5x in the available window, while unconditional entry at `tp=5` loses heavily. The repository’s own label-only walk-forward recorded `fixed:5` at -21,025.8 PnL across 65 daily folds. Any profitable plan needs a large conditional lift over the unconditional base rate.

---

## 5. Ranking Reality

### 5.1 What the two leaderboards mean

The only score that determines the competition result is the **sum of the 14 post-freeze daily PnLs** from one ranked notebook.

- **Official bot standings:** one common test day, currently the strongest signal about deployment behavior.
- **Kaggle public sandbox leaderboard:** each submission scored on the window attached at that time; useful for code testing, not comparable across dates and not the final objective.

### 5.2 Current snapshot: official bot, test day 2026-10-26

| Depth | Daily PnL |
|---|---:|
| Rank 1 | +9.85 |
| Rank 10 | +2.20 |
| Rank 25 | 0.00 |
| Rank 50 | 0.00 |

Across 129 listed participants: 23 positive, 57 exactly zero, and 49 negative.

This is one noisy day, not a forecast. It does show that the field is extremely polarized and that a policy producing a small positive daily result can rank near the top on a given day. It does **not** prove that a given 14-day total will finish top 50.

### 5.3 Current snapshot: Kaggle public sandbox

| Depth | Public score |
|---|---:|
| Rank 1 | 199.27247 |
| Rank 10 | 31.37649 |
| Rank 25 | 20.30696 |
| Rank 50 | 11.40000 |

These rows come from different windows and cannot be read as one common day or as a final-score forecast.

The strongest located **legal** public self-report is approximately +13 to +15 PnL over 14 folds, with 18–21% precision at a shallow calibrated depth ([Ruihe](https://www.kaggle.com/code/ruihe123/pump-or-dump-the-take-profit-is-a-decision), self-reported and not an untouched holdout). That is the realistic scale of a good legal edge in the visible regime. It is nowhere near the 199 public-sandbox outlier.

### 5.4 Planning targets, not guarantees

| Band | 14-day proxy total | Interpretation |
|---|---:|---|
| Safety floor | 0 | Better than a negative score, but not a reliable top-50 strategy |
| Ship floor | > 0, bootstrap median > 0, 90% lower bound > -2 | Candidate may ship if all integrity and calibration gates pass |
| Top-50 confidence | 90% block-bootstrap lower bound > 0 | Stronger evidence that the edge is not just fold noise |
| Operational target | +7 to +15 | Plausible top-50 zone if the field behaves like the visible regime; still uncertain |
| Stretch | +20 or more | Strong outcome; not required for shipping and not worth a fragile lottery |

These bands are internal planning hypotheses. They must not be presented as rank arithmetic.

---

## 6. Strategy: Dual-Track, One Final Notebook

### 6.1 Track A — production core

**Purpose:** a simple, auditable, positive-expectancy policy that can survive the final 14 days.

- Fixed `tp=5`.
- One calibrated reach model: `P(sustained max >= 5)`.
- Threshold selected only on trailing resolved training/calibration data.
- Default action is skip.
- Conservative depth emerging from the threshold, approximately 0.5–2% of the day’s tokens if the model supports it. This is an observed outcome, never a quota.
- No dependence on multi-level calibration or miss-regression complexity.

The core is deliberately less ambitious. It protects against model-risk failures in the 60-minute bot run.

### 6.2 Track B — upside challenger

**Purpose:** improve expected score by exploiting the full action set.

- Monotone reach probabilities for `tp` levels `{3, 4, 5, 6, 7, 8, 10}`.
- Conditional miss-payoff regressor fitted only on tokens that miss the candidate level.
- Calibrated probabilities on recent resolved data.
- EV argmax over the level grid.
- Skip unless the best calibrated EV clears a training-fitted margin.
- Initial `tp` ceiling of 10 as a variance-control prior. A higher level may be tested only with sufficient event support and a clear paired improvement.

### 6.3 Why both

Track A answers: “Can we avoid a negative final score?”  
Track B answers: “Can we add enough edge to move up the board?”

The challenger is not allowed to ship merely because it is more sophisticated. It must dominate the core under paired, leakage-free evaluation.

---

## 7. Data and Feature Program

### 7.1 Priority order

| Priority | Feature family | Rationale |
|---|---|---|
| P0 | Creator and wallet/participant reputation | Repeatedly identified as the strongest and most transferable public edge |
| P0 | First-minute AMM microstructure | Captures conviction, crowding, fragility, and post-entry path |
| P1 | Bonding-curve behavior and failed transactions | Exclusion signal; failed/late flow and instant fill are informative |
| P1 | Launch and insider overhang | Bundle/dev concentration can veto otherwise attractive setups |
| P2 | Causal market regime | Adjusts for changing migration volume and volatility |
| P2 | Text/metadata | Cheap to add, but lower priority than behavior and reputation |

### 7.2 Creator and wallet reputation

Build token-participant edges from the first 60 seconds after migration and from the bonding-curve phase. Add creator history from `pumpfun_token_creation.csv` and `train_archive.csv`.

Required causal protocol:

- A prior token contributes to reputation only when its outcome is resolved before the current token’s decision time.
- Use `mt_prior + 3600 <= mt_current` as the minimum outcome-availability rule.
- Keep the host’s two-hour pre-test exclusion as an additional boundary buffer.
- Compute all aggregates cumulatively; deleting later-migrating tokens must not change an earlier token’s features.
- Shrink noisy wallet/creator rates toward a global prior, for example a Beta-style posterior with prior strength 5–20.
- Test recency half-lives of approximately 3, 7, and 14 days; keep recency only if it survives paired folds and leaves adequate effective sample size.
- Never feed raw wallet addresses as identifiers; use only causal summary features.
- Report cold-start coverage: the fraction of test tokens with no resolved wallet/creator history.

Useful reputation features include prior launch count, smoothed hit rate at relevant levels, prior miss/rug rate, prior final-multiple distribution, buyer quality, and creator first-minute selling behavior.

### 7.3 First-minute and curve microstructure

**Curve phase:**

- Duration to migration and fill velocity.
- SOL volume and trade count in the final 10 minutes, 60 seconds, and 30 seconds.
- Buy/sell imbalance.
- Failed transaction count and share; exclude failed transactions from price, volume, and trade-count features.
- Unique wallets, top-1 share, HHI, and wallet concentration.
- Late inflow, gas/fee behavior, bundle indicators, and developer balance.

**AMM phase, snapshot window 0–60 seconds:**

- Volume and trade count in 0–15, 15–30, and 30–60 second buckets.
- Buy/sell imbalance and flow acceleration.
- Largest buy, top-1 buyer share, and buyer concentration.
- Liquidity-depth change, turnover, drawdown, run-up, and position relative to the first-minute high.
- Fast-flipper rate and wallet freshness where causally available.
- Slot clustering and fee-payer anomalies.
- Creator/dev selling during the entry window.

### 7.4 Feature discipline

- Target 60–90 features after deduplication, not 200+.
- Collapse correlated primitives into a small number of economically interpretable factors: price path, flow/size, insider concentration, liquidity/depth, and reputation.
- Keep extreme training labels; the right tail is the payoff. Do not winsorize the label distribution without evidence.
- Evaluate feature additions by paired fold deltas and calibration, not by a single impressive backtest.
- Avoid dataset-wide frequency encodings, TF-IDF over all names, and any normalization fitted on test rows.
- Report features that fail a future-row deletion test; remove them even if their backtest looks strong.

---

## 8. Modeling Plan

### 8.1 Primary model: calibrated action-contingent EV

1. Build a monotone reach model for the `tp` grid.
2. Fit a separate miss-payoff regressor on the conditional miss set for each level or with level interactions.
3. Clip predicted miss payoff to `[-1, tp - 1.3]`.
4. Calibrate reach probabilities on the most recent 5–7 resolved days.
5. Compute EV for every level.
6. Choose the EV-maximizing level.
7. Emit `tp=0` unless the chosen EV clears a margin or lower confidence bound fixed from training only.

**Calibration default:** Platt or beta calibration for small recent windows. Isotonic only when there are enough events per level, approximately 200+ events and 1,000+ calibration observations; otherwise it overfits.

**Monotonicity:** `P(reach 3) >= P(reach 4) >= ... >= P(reach 10)`. Independent classifiers can violate this and produce incoherent EV; enforce monotonicity or project the probabilities.

**Margin selection:** search a small pre-registered grid on inner training/calibration data only. Do not tune the margin on outer folds and then report the same folds as unbiased.

### 8.2 Challenger model: direct payoff

Fit a robust direct-payoff model for each candidate level, using Huber or quantile loss rather than plain squared error dominated by rare large wins.

Use it as a challenger, not an automatic replacement. Promote only if it improves paired walk-forward PnL and does not worsen calibration or tail behavior.

### 8.3 Ensemble

- Average predictions across 5–10 seeds.
- Report the seed distribution, not the best seed.
- Use the same folds for every model comparison.
- Keep the simplest model that clears the gates; complexity must earn its variance.

### 8.4 What not to do

- Do not rank or take the top N tokens of a test day.
- Do not set a daily take count.
- Do not use a test-day quantile or test-fitted scaling.
- Do not choose the threshold on the evaluation folds and report those folds as clean.
- Do not optimize probability AUC without checking calibration and realized EV.
- Do not assume the highest `tp` has the highest EV.

---

## 9. Validation Protocol

### 9.1 Outer evaluation

For each evaluation day `D`:

- Fit on tokens resolved before `D` with the 2-hour day-boundary buffer.
- Calibrate and select thresholds on a trailing resolved window inside training.
- Evaluate on all tokens of `D`.
- Never use `D` to fit features, choose features, tune thresholds, calibrate, or select models.
- Use at least 10 daily folds where data permit; target 14.
- Include `train_archive.csv` to deepen history, but keep fold boundaries causal.
- Purge overlapping label periods; random K-fold is not acceptable.

### 9.2 Nested tuning

Any choice that could overfit must occur inside the training portion of each outer fold:

- Feature shortlist.
- Hyperparameters.
- Calibration window.
- EV margin.
- `tp` ceiling.
- Ensemble weight.

The outer folds are for comparison and promotion, not for iterative tuning.

### 9.3 Metrics

Report every candidate with:

- Total and mean out-of-fold PnL.
- Median daily PnL.
- Positive-day frequency.
- Number of takes and takes per day.
- Hit precision and average win/loss.
- Worst day.
- CVaR 95% of daily PnL.
- Top-1 and top-5 share of positive PnL.
- Calibration Brier score and Brier skill versus the base rate.
- Calibration slope and intercept.
- Realized EV versus predicted EV.
- 14-day block-bootstrap distribution using 2–3 day blocks.
- Seed spread across at least 10 seeds.
- Trial count and selection-adjusted confidence.

### 9.4 Comparison rules

- Use paired folds and paired seeds.
- Primary comparison: mean daily PnL difference and total PnL difference.
- Secondary: lower confidence bound and positive-day frequency.
- Use a Wilcoxon signed-rank or Nadeau–Bengio corrected test for paired folds; treat `p < 0.10` as exploratory and `p < 0.05` as confirmatory.
- Use a stationary or block bootstrap for the 14-day sum; do not bootstrap individual tokens as if days were independent.
- Do not require every fold to be positive. A positive worst fold is a risk preference, not a generalization requirement.
- Treat a model whose edge disappears when the best trade or best day is removed as fragile.

### 9.5 Multiple-testing control

Maintain a trial registry from the first experiment. Record every distinct feature set, model, calibration choice, `tp` grid, margin, seed policy, and threshold rule, including failures.

Report:

- **PBO:** probability of backtest overfitting from combinatorial splits; require `< 0.20` for promotion and `< 0.10` for high confidence.
- **Deflated Sharpe Ratio:** deflate for the number of trials, skew, and kurtosis; require DSR > 0 or an equivalent deflated significance check.
- **Data-snooping test:** White Reality Check, Hansen SPA, or Romano–Wolf where feasible.
- **Minimum track record caveat:** 14 days is short; do not describe a small positive result as proven.

If the number of trials is large, the promotion bar rises. A candidate that wins after 100 attempts is not equivalent to a pre-registered candidate that wins on the first attempt.

### 9.6 One-shot confirmation block

Reserve the most recent fully resolved 5–7 day block available on 2026-11-20 — expected to be approximately 2026-11-13 through 2026-11-19 — for one confirmation look at the two finalists.

- Freeze the candidate definitions and gates before viewing the block.
- Evaluate both finalists once.
- Permit only integrity fixes, not performance tuning, after the look.
- If both fail, ship the production core or `tp=0`.
- Document the limitation: the confirmation block is small and cannot rescue a weak model.

---

## 10. Promotion Gates

### 10.1 Integrity gates — must pass

| Gate | Requirement |
|---|---|
| I1 | Exact submission schema; mints match the current `sample_submission.csv`; no NaNs |
| I2 | `tp` in `{0} U [3,100]`; no hard-coded 454/455 row count |
| I3 | Future-row deletion leaves the token’s `tp` unchanged at `atol 1e-12` |
| I4 | Removing later test tokens leaves earlier decisions unchanged |
| I5 | No test rank, quantile, best-N, daily cap, or test-fitted scaling |
| I6 | No whole-file statistics; all cross-token features are causal |
| I7 | No internet, on-chain lookup, pretrained weights, or embedded coefficients |
| I8 | CPU-only runtime under the 1-hour bot budget with margin |
| I9 | Atomic submission write and deterministic output for a fixed seed |

Any integrity failure rejects the candidate regardless of PnL.

### 10.2 Production-core gates

| Gate | Requirement |
|---|---|
| C1 | Out-of-fold total PnL > 0 |
| C2 | 90% block-bootstrap lower bound for the 14-day proxy > -2.0, with median > 0 |
| C3 | Brier skill > 0 at `tp=5`; calibration slope in [0.8, 1.2]; intercept approximately zero |
| C4 | Positive-day frequency at least 50% across available folds |
| C5 | Seed sign stability: at least 8 of 10 seeds have a positive OOF total, and the seed median total is positive |
| C6 | Leave-best-day and leave-best-trade results reported; edge must not vanish entirely |
| C7 | Clean-room notebook run passes all integrity gates |
| C8 | Top-50 confidence target: 90% block-bootstrap lower bound > 0; if unmet, document why the point estimate still justifies shipping over `tp=0` |

### 10.3 Challenger gates

The challenger must satisfy all production-core gates plus:

| Gate | Requirement |
|---|---|
| B1 | Paired mean daily PnL improvement over Track A > 0 |
| B2 | At least 9 of 14 paired folds improve (about 65%) when 14 folds are available, with the same proportion when fewer |
| B3 | 90% paired bootstrap lower bound on the improvement > 0 |
| B4 | Wilcoxon or Nadeau–Bengio exploratory `p < 0.10` |
| B5 | PBO < 0.20 and DSR > 0 |
| B6 | Calibration no worse than core at the shipping levels |
| B7 | CVaR 95% no worse than core by more than 25% |
| B8 | Top-1 positive-PnL share below 40%; top-5 share reported and reviewed |
| B9 | At least 8 of 10 seeds beat Track A, and the seed standard deviation is below 25% of the mean proxy PnL when the mean is positive |

If the challenger fails any gate, it remains an experiment. It does not ship.

### 10.4 Final-ship gate

- One ranked notebook, one selected policy.
- All team members linked if applicable.
- Notebook published.
- Final candidate uploaded with at least two days of buffer before freeze.
- Official bot one-day run observed.
- Version pinned with `/use` where applicable.
- Runtime measured on a clean run, not only a cached development run.
- If the bot run fails, fall back to the last verified version or the all-zero policy.

---

## 11. Calendar and Experiment Queue

### Phase 0 — Contract and evidence lock (2026-10-28 to 2026-10-29)

- Freeze this plan and the evaluation contract.
- Verify the PnL implementation against hand-computed cases: skip, hit, miss above the loss floor, miss at the floor, and sustained-max trimming.
- Record the official snapshot and both leaderboard snapshots in the status log.
- Establish the 14 outer folds and reserve the confirmation block.
- Audit the current champion: all-zero is legal and is the fallback, not the target.
- Start the trial registry before any modeling experiment.

**Exit:** no unresolved rule ambiguity; exact expected-row behavior follows the current sample submission; baseline and fallback are reproducible.

### Phase 1 — Legal baseline and tape features (2026-10-30 to 2026-11-05)

- Reproduce the host minimal model as a sanity baseline.
- Reproduce a legal fixed-`tp=5` calibrated baseline with 6–20 features.
- Build the first 60–90 feature snapshot with strict causal cuts.
- Add creator/wallet reputation before adding more exotic microstructure.
- Time the feature extraction on a cold run.
- Run the first 10–14 daily folds and compare against all-zero and unconditional `tp=5`.

**Exit:** a legal, reproducible baseline with calibration diagnostics and a measured runtime. No promotion on a single lucky fold.

### Phase 2 — EV engine (2026-11-06 to 2026-11-12)

- Add monotone reach models for the level grid.
- Add the conditional miss-payoff model.
- Compare Platt, beta, and isotonic calibration under event-count constraints.
- Fit the EV margin only inside training.
- Compare Track A and Track B on paired folds and seeds.
- Add the direct-payoff challenger.
- Report PBO and trial count.

**Exit:** either Track B beats Track A under the challenger gates, or Track A remains the production choice. Both outcomes are acceptable.

### Phase 3 — Robustness and confirmation (2026-11-13 to 2026-11-19)

- Seed spread across at least 10 seeds.
- Recency half-life comparison: 3, 7, 14 days, and none.
- Stress tests: remove the best trade, remove the best day, remove the best 1% of tokens, and block-bootstrap the 14-day sum.
- Calibration drift review: Brier score, slope, intercept, and feature distribution shifts.
- Trial-registry audit and multiple-testing adjustment.
- Freeze finalist definitions before the one-shot confirmation block.

**Exit:** one or two finalists, with pre-registered evidence and no open integrity issue.

### Phase 4 — Confirmation and notebook (2026-11-20 to 2026-11-25)

- Run the one-shot confirmation block.
- Select the shipping policy.
- Port the winning path into the self-contained notebook.
- Remove local-cache dependencies; the notebook must train from attached data inside the run.
- Run three clean-room executions: cold start, fixed seed, and varied seed.
- Measure wall time, memory, and output determinism.
- Run the future-row deletion, batch-invariance, and exact-mint audits on the notebook output.

**Exit:** a notebook that clears every integrity gate with at least a 10-minute runtime buffer.

### Phase 5 — Deployment and freeze (2026-11-26 to 2026-11-30)

- Upload the final candidate by 2026-11-27.
- Observe the official bot result on the first available rotation.
- Pin the intended version with `/use` if experimenting with earlier versions.
- Do not introduce substantive model changes after the confirmation block.
- On 2026-11-29, complete the final checklist and record the ranked version.
- On 2026-11-30, treat the deadline as a freeze, not a development day.

**Exit:** one ranked notebook, all links complete, no unresolved operational risk.

---

## 12. Experiment Register

| ID | Hypothesis | Primary comparison | Decision rule |
|---|---|---|---|
| EXP-100 | The local metric and split reproduce official payoff semantics | Hand-computed fixtures versus implementation | Reject any mismatch before modeling |
| EXP-101 | A legal fixed-`tp=5` baseline beats skip | OOF total and calibration | Baseline only; do not ship on one day |
| EXP-102 | Creator/wallet reputation adds conditional lift | Paired folds with and without reputation | Keep only if paired delta and calibration improve |
| EXP-103 | First-minute microstructure adds lift beyond reputation | Paired ablations | Keep only if incremental and causal |
| EXP-104 | Multi-level EV beats fixed `tp=5` | Track B versus Track A | Ship only if all challenger gates pass |
| EXP-105 | Direct payoff regression adds value | Track B plus direct versus Track B | Challenger only |
| EXP-106 | Recent-window calibration beats full-window calibration | Brier skill and realized EV | Prefer the simpler stable calibrator |
| EXP-107 | Recency weighting helps under drift | Half-life ablations with effective sample size | Keep only with paired evidence |
| EXP-108 | Ensemble seeds reduce variance without killing edge | Seed distribution and PBO | Ship the ensemble if stable |
| EXP-109 | The policy survives tail and overfitting stress | Leave-best-out, CVaR, PBO, DSR | Reject fragile winners |
| EXP-110 | The notebook works in the bot environment | Clean-room runtime and integrity audits | No ship without a clean run |

Every experiment is appended to the status ledger with: hypothesis, exact change, folds, seeds, score distribution, integrity result, and verdict. Failed experiments remain recorded.

---

## 13. Operational Runbook

### 13.1 Before uploading

- Confirm the current `sample_submission.csv` row count and mints.
- Confirm no duplicate mints and no missing mints.
- Confirm every `tp` is zero or within `[3,100]`.
- Confirm the output was produced without test-day ranking or scaling.
- Run the submission and pitfall checks.
- Confirm runtime on a cold run.
- Confirm internet and GPU are disabled in the notebook settings.
- Confirm no pretrained artifact is attached.

### 13.2 Upload discipline

- Upload only a candidate that has passed the local gates; failed bot attempts count against the daily allowance.
- Keep a manifest of version number, upload time, policy label, code hash, and official result.
- Use `/use` to pin the intended version.
- Remember that every version becomes public after the competition; do not upload secrets, local paths, or unfinished experiments.
- Do not assume a result is visible immediately; the bot has an approximately two-day visible lag.

### 13.3 Freeze discipline

- The final ranked notebook is one notebook.
- The latest eligible upload is the default ranked version; pin deliberately.
- Final upload by 2026-11-27; freeze with buffer.
- No model changes after 2026-11-29.
- The fallback is the last verified notebook or all-zero, not an untested last-minute idea.

---

## 14. Risk Register

| Risk | Consequence | Mitigation |
|---|---|---|
| Test-day ranking or daily cap | Rule violation; zero or disqualification | Per-token EV only; integrity tests |
| Future leak in wallet/creator history | Inflated backtest; final collapse | One-hour resolution rule and two-hour buffer; deletion tests |
| Whole-file statistic | Batch-dependent predictions | Cumulative-only features; invariance audit |
| Runtime over 1 hour | Zero for that day | 45-minute target; 90-feature cap; cold-run timing; no local cache |
| Exact row-count assumption | Invalid submission | Read current sample submission every run |
| Calibration drift | Too many negative-EV trades | Recent calibration, slope/intercept monitoring, abstention |
| Fat-tail dependence | One token explains the score | Top-share reporting, leave-best-out, CVaR, bootstrap |
| Excessive experimentation | Backtest overfitting | Trial registry, PBO, DSR, confirmation block |
| Public leaderboard chasing | Optimizes wrong objective | Official 14-day sum is the only target; public board is diagnostic |
| Seed instability | Promotion of noise | 10-seed distribution and paired comparisons |
| Bot/version mistake | Wrong notebook scored | Version manifest, `/use` pin, upload buffer |
| Team linkage failure | Prize ineligibility | Complete `/link` and submission description before freeze |
| Data correction/schema change | Broken pipeline | Revalidate columns and labels daily; no legacy field dependence |
| Model returns negative final score | Wasted season | All-zero fallback; production gate requires positive evidence |

---

## 15. Top-50 Scorecard

The plan is on track only when all of the following are true:

- [ ] A legal tape-based model exists; the champion is no longer all-zero.
- [ ] The production core has positive out-of-fold expectancy and acceptable calibration.
- [ ] The best candidate has a positive block-bootstrap lower bound, or the team consciously accepts the residual uncertainty.
- [ ] No integrity gate fails.
- [ ] The challenger either clears paired gates or is explicitly rejected.
- [ ] The final notebook runs cleanly on CPU in under one hour.
- [ ] The final submission matches the current test mint set exactly.
- [ ] The final version is uploaded by 2026-11-27 and pinned.
- [ ] The fallback all-zero path is ready if the model gate collapses.
- [ ] All team members are linked.
- [ ] Every experiment and every submitted version is logged.

A checked box is evidence of process quality, not proof of a top-50 finish.

---

## 16. Decision Rules at a Glance

1. **Ship the best policy that clears the gates, not the best backtest.**
2. **Prefer positive expectancy and operational reliability over a lottery.**
3. **Never introduce a daily take cap, test rank, or test quantile.**
4. **Use one-hour outcome availability and the host’s two-hour buffer.**
5. **Calibrate probabilities; do not optimize ranking alone.**
6. **Choose `tp` by EV; skip when EV is not credibly positive.**
7. **Cap `tp` at 10 unless a higher level has strong event support and paired evidence.**
8. **Deflate for every experiment tried.**
9. **Do not require a positive worst fold; require a defensible distribution and lower bound.**
10. **One notebook, one ranked version, one fallback.**

---

## 17. Evidence Base

### Official competition sources

- Overview: <https://www.kaggle.com/competitions/memecoins-pump-or-dump/overview>
- Evaluation: <https://www.kaggle.com/competitions/memecoins-pump-or-dump/overview/evaluation>
- Rules: <https://www.kaggle.com/competitions/memecoins-pump-or-dump/rules>
- Data: <https://www.kaggle.com/competitions/memecoins-pump-or-dump/data>
- Official standings: <https://www.kaggle.com/competitions/memecoins-pump-or-dump/overview/standings>
- Kaggle public leaderboard: <https://www.kaggle.com/competitions/memecoins-pump-or-dump/leaderboard>

### Public implementation evidence

These are self-reported or unverified public notebooks. They are evidence about what the field is trying, not proof of final performance.

- Host minimal submission: <https://www.kaggle.com/code/parrotexplorator/pump-or-dump-1-minimal-submission>
- Host full-feature model: <https://www.kaggle.com/code/parrotexplorator/pump-or-dump-2-full-feature-model>
- Host data analysis: <https://www.kaggle.com/code/parrotexplorator/pump-or-dump-3-data-analysis>
- Kozykappa causal reference: <https://www.kaggle.com/code/kozykappa/pump-fun-prediction-with-lb-score-6-67892>
- Artem causal benchmark: <https://www.kaggle.com/code/artemgoncarov/pumpfun-causal-reference-benchmark>
- ChaitanyaJamble multi-level EV: <https://www.kaggle.com/code/chaitanyajamble/memecoins-pump-or-dump-predictions-6>
- Ruihe calibrated take-profit decision: <https://www.kaggle.com/code/ruihe123/pump-or-dump-the-take-profit-is-a-decision>
- Shafiquat wallet-sniper reputation model: <https://www.kaggle.com/code/shafiquatalishah/memecoins-wallet-sniper>
- Iwanee wallet transformer and guarded admission: <https://www.kaggle.com/code/iwance/pump-or-dump-wallet-transformer>
- Jayden EV/rug-risk model: <https://www.kaggle.com/code/jaydenszeto123/pump-or-dump-ev-rug-risk>

### Methods evidence

- López de Prado, *Advances in Financial Machine Learning*: purging and embargo. <https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086>
- Bailey et al., “The Probability of Backtest Overfitting.” <https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf>
- Bailey and López de Prado, “The Deflated Sharpe Ratio.” <https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf>
- Harvey, Liu, and Zhu, multiple-testing framework for factor discovery. <https://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.PDF>
- White, “A Reality Check for Data Snooping.” <https://users.ssc.wisc.edu/~behansen/718/White2000.pdf>
- Platt, probabilistic outputs and sigmoid calibration. <https://home.cs.colorado.edu/~mozer/Teaching/syllabi/6622/papers/Platt1999.pdf>
- Niculescu-Mizil and Caruana, “Predicting Good Probabilities with Supervised Learning.” <https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf>
- scikit-learn calibration documentation: sigmoid versus isotonic and small-sample warning. <https://scikit-learn.org/stable/modules/calibration.html>
- Kull, Silva Filho, and Flach, “Beta Calibration.” <https://proceedings.mlr.press/v54/kull17a.html>
- Bouthillier et al., “Accounting for Variance in Machine Learning Benchmarks.” <https://arxiv.org/abs/2103.03098>
- Demšar, statistical comparisons over multiple data sets. <https://jmlr.org/papers/v7/demsar06a.html>
- Politis and Romano, “The Stationary Bootstrap.” <https://www.tandfonline.com/doi/abs/10.1080/01621459.1994.10476870>
- Rockafellar and Uryasev, “Optimization of Conditional Value-at-Risk.” <https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf>
- Gama et al., “A Survey on Concept Drift Adaptation.” <https://dl.acm.org/doi/10.1145/2523813>
- Arnott, Harvey, and Markowitz, “A Backtesting Protocol in the Era of Machine Learning.” <https://people.duke.edu/~charvey/Research/Published_Papers/G138_A_backtesting_protocol.pdf>

### Repository evidence

- `docs/status/EXPERIMENTS.md`: all-zero champion and the negative fixed-`tp=5` walk-forward result.
- `docs/status/FAILURE_ATLAS.md`: known leakage, tail, and runtime failure modes.
- `docs/research/competitions/2026-10-27-public-frontier.md`: lead list of public approaches; all material claims in this plan were independently rechecked against the sources above.
- `tools/eval/wf_evaluator.py`: current outer-fold structure; the plan strengthens it with nested selection and statistical gates.

---

## 18. What Success Looks Like

At freeze, a successful campaign has:

1. A legal, reproducible notebook that trains from attached data.
2. A policy with positive out-of-fold expectancy, credible calibration, and no rule violations.
3. A clear, documented reason for choosing Track A or Track B.
4. A quantified uncertainty statement, not a rank promise.
5. A fallback that prevents a negative operational accident.
6. One ranked version, uploaded early enough to be tested.

The top-50 objective is pursued by maximizing the probability of a positive 14-day sum while refusing fragile, rule-violating, or overfit strategies. A disciplined +5 to +15 proxy result is a better top-50 strategy than a 199-point public lottery.
