# Failure atlas (append-only; one entry per observed failure mode)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


Causal patterns of "what breaks" for trading-style submissions. Seed from
public notebooks' self-reports; add your own rows as EXPs land.

| id | failure mode | symptom | root cause | counter |
|---|---|---|---|---|
| F-01 | per-day top-N ranking in test | policy differs if tokens removed; LB craters on unseen days | violates one-token-one-decision | per-token EV threshold only (rules) |
| F-02 | threshold tuned on eval days | tiny public score, fails final bot days | test-fitted constants | thresholds + margins from fold-train only |
| F-03 | future in features | includes trades beyond mt+60s snapshot / uses later-migration tokens | pool aggregation whole-day | cut tape at snapshot+60s; cumulative windows |
| F-04 | fat-tail champion | walk-forward sum positive but one fold makes 100% of it | top-trades concentration (metric trims sustained-max only) | remove best `k` (folds, trades) when promoting |
| F-05 | tp=100 bag-holder bets | final_x rarely recovers; floor −1 eats PnL | upside of sustained tp=100 ≈ 98.7, hit prob ~0 | cap tp ≤ 10 until P(sustain ≥ 100) > few % |
| F-06 | history spill across day boundary | wallet stats computed with day's own future outcomes | embargo missing | outcome `mt_j` cutoff = `day_start − 7200` (kozykappa audit) |
| F-07 | public-LB chasing | sum over the single visible day ≠ 14-day mean | n=1 visible day | pick max total OOF with worst-day guard |
| F-08 | batch-dependent normalization | first-token prediction ≠ its top-half row prediction | any feature uses test-day aggregates | batch-invariance assert (rtol 1e-7) |
| F-09 | runtime blowout in notebook | feature engine >1h bot budget | per-trade python loops | Polars group-by; cache locally, time the notebook path |
| F-10 | weak-feature EV policy takes too many | WF −8.9 with 11–32 takes/day at 18% hit; break-even is 17.6% at tp=3 | per-level p barely above base rate; margin too low to pay for misses | require stronger selection (wallet/creator rep) or higher margin; measure takes/day vs break-even precision |
| F-11 | worktree symlink to real data + `git worktree remove --force` | `data/` wiped from the repo; 18GB re-download | data symlink pointed at main repo data; forced worktree cleanup chased it | never symlink the real data dir into a worktree; use absolute paths and copy nothing; audit before remove |
| F-12 | another agent session concurrently edits/dirties the same repo | files reappear, dirs deleted, downloads restart mid-run | shared working tree, no lock | check `ps` for other `download_all.py`/`day_tapes.py`/agents before destructive ops; coordinate or wait |
| F-13 | label helper column leaked into feature list | WF +2560 with 63% hits, 60-120 takes/day | `_maxx`/`_fx` added before `feature_names()` and not excluded | positive-but-absurd results = audit feature list; keep an explicit NON_FEATURES set + assert max AUC < 0.95 |
| F-14 | in-sample threshold calibration | quantile policy takes 0 tokens | threshold from train rows scored by a model fitted on those same rows | set thresholds on a held-out tail (last HOLD days) scored by a model fitted before them |
| F-15 | AUC below break-even lift | negative WF at every margin/quantile | best feature AUC ~0.63 vs required ~4x precision lift | gate on `tools/eval/feature_auc.py` before walk-forward; expand coverage, don't tune margins |
| F-16 | positive walk-forward, negative live window | starter2: WF +19.0/16d vs LB −1.30 and −6.21 | WF days (Oct 10-25) not representative of the live windows; threshold/quantile recalibrated on a different token mix | require ≥2 independent live windows or a rolling re-calibration before promotion; report WF *and* live delta |
| F-17 | stale champion CSV after data rotation | `main.py` fails with row-count/unknown-mint errors | test.csv/sample_submission.csv rotate daily | regenerate the champion CSV on every submission day (`tools/eval/baseline.py` for all-zero) |
| F-18 | spec suite passes tests but not economics | TASK_01–05 all green; every WF still negative | self-tests validate correctness (no leaks/inversions), never predictive lift | pair every spec acceptance with `feature_auc.py`; require AUC ≥0.72 before a 14-fold run |
| F-19 | concurrent session's uncommitted WIP blocks merges | `git merge` aborts with "commit or stash" | two agents share one working tree | back up to a patch, `git stash push` → merge → `git stash pop`; commit their WIP as an attributed commit rather than discarding |
| F-20 | unsigned `sol` treated as a buy/sell signal | 100% buy share, 0 sells per token; walk-forward +19 where corrected features are ~0 | `sol >= 0` always; direction lives in the `direction` column, and in PumpSwap a `B` with `base_token == WSOL` sells the memecoin | classify with `direction`, invert on `base_token == WSOL`, verify buys have positive price impact before trusting any flow feature |
| F-21 | duplicated rows in the cached feature dataset | every token present twice; per-day token counts and PnL totals inflated ~2x, and a lucky day could be double-counted | the per-day feature cache emits one row per tape appearance; the reputation join kept both | load through `qaggle.dataset.load_dataset` (dedupes on `mint, mt`); `wf_fast` dedupes on cache build |
| F-22 | config chosen on the most recent window | +5.71 on 2026-10-11..10-26, **-14.35** on 2026-09-25..10-10 with identical settings | fold window was inside the selection window; day-level PnL is fat-tailed so a 16-fold total can be carried by one day | always re-run the chosen config on a disjoint earlier window (`wf_stage2.py --fold-range`); `tools/checks/promotion_gate.py` requires out-of-sample replication |
| F-23 | least-squares "Platt" scaling in probability space | every calibrated probability collapses to ~0.5; EV policies select hopeless tokens (precision 0.000) and every threshold behaves identically | `y ≈ a·z + b` fitted in probability space, then applied as `sigmoid(a·z + b)` - the two spaces do not match | fit `sigmoid(a·z+b)` by logistic log-loss (`qaggle.ev_engine.fit_platt`, L-BFGS-B); check that a calibrated probability tracks the base rate |
| F-24 | a cached feature frame that predates a feature fix | the notebook computes different scores from the ones the walk-forward measured (max abs diff 0.03 on a 0.08 score) | the per-day roster cache was not rebuilt after the WSOL / `failed == 0` fixes | rebuild the reputation frame from a fresh roster before measuring; compare notebook output against the cached frame cell by cell |
| F-25 | a reputation column that is silently empty | `rep_wshare_rate5` is all zeros over 38,828 tokens, so any score built on it is constant | the `share` column it multiplies is not aligned with the joined rows | check `n_unique` and `min/max` of every candidate feature before using it; a constant column is a silent dead weight |
| F-26 | score distribution decay / dormancy under absolute thresholding | policy sits out completely (0 takes) across 5 consecutive live days | fixed 30-day training threshold (e.g. 99.8th percentile) doesn't adapt when daily market regime dries up or early-buyer wallet turnover spikes | implement causal rolling regime-conditioned thresholds (e.g. dynamic margin scaled by 24h market volatility) while preserving one-token-one-decision |
| F-27 | a CLI source flag accepted but not implemented | `--source fresh30` silently uses the cached full-history frame; EXP-014's "bot window" +23.86 is the cache, while the 30-day frame gives +25.56 current / +30.96 prior | argparse accepts `fresh30` but the code branches only on `fresh`; the 30-day frame file exists but is never read, and its builder is uncommitted | map every source choice to an explicit path, print it, and add a test proving the sources differ before quoting a bot-window number |
| F-28 | two-window sign flip & insider bundle drawdowns | within-window OOS looks green (+31.86), but truly disjoint window drops deeply negative (-22.79 to -31.29) and takes heavy hits on insider dump days | unconditioned buying into low-base-rate dead regimes (<4% 5x) and toxic Jito-bundled pump launches (`bundled_buys > 2`) | EXP-018: filter `bundled_buys_count <= 2.0` and gate on causal trailing 24h market activity (`rec_r >= 0.04`); flips disjoint window to +2.40 SOL |

## F-20 — reputation block was structurally dead (single-day roster)

`tools/eval/full_pipeline.py` passed only the target day's roster to
`breadth_reputation_features`. A wallet can only accumulate hits from *resolved*
labels, and the target day's tokens resolve after their own migration, so no
wallet in that roster could ever have history: `rep_known_share` measured exactly
0.0 for 14 consecutive days and every reputation column was a constant
(`q50 == q99 == 0.0208`). Fix: build per-day rosters once (`roster_<day>.parquet`)
and pass the **trailing 30-day union** (filtered per file to bound memory). After
the fix: `known_share 0.71`, `elite_share 0.083`, `rep_hit8_wmean` q50 0.0203 /
q99 0.0487 (413 distinct values), and it becomes the top-ranking feature
(AUC 0.679 at 5x). Lesson: a reputation feature whose "known" share is identically
zero is a wiring bug, not a weak signal — check coverage before tuning shrinkage.

## F-21 — `shift(1)` over tied timestamps breaks invariance

`hawkes_whale_to_retail_excite` used `cum_sum().over("mint").shift(1)` on a stream
with thousands of tied `ts_rel == 0.0` rows. Which tied row is "first" depends on
frame layout, so deleting unrelated tokens changed the value (0.000123 vs 0.002898)
and `check_feature_invariance` failed. Fix: self-exclusion
(`cum_sum() - own_term`) instead of `shift(1)`. Lesson: never use `shift` on
tie-heavy event streams; use a per-row closed form.
| F-22 | a per-day take cap offered as an abstention policy | `--policy budget` takes the top-N tokens of the day by the day's own scores, and its docstring called that "the legal form of abstention" | Rules section 4 forbids it by name ("buy the best N of the day", "a cap on buys per day"): the selection ranks the evaluation day's own scores, so a token's tp changes when other tokens are removed | `decide_budget` now refuses unless `allow_illegal=True` / `--i-know-budget-is-illegal` is passed; it exists only to measure the violation (EXP-012), never to produce a submission |
