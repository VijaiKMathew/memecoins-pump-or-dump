# Failure atlas (append-only; one entry per observed failure mode)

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
