# Top-50 Revision 3 — Implementation Tasks

Companion to `docs/plans/TOP_50_LEADERBOARD_PLAN.md` (Revision 3). These are the
executable P0 tasks plus the P1 screening harness. P2/P3 (promotion, freeze) are
gated and are not implemented until a candidate passes the two-window and
promotion gates.

## Global constraints (apply to every task)

- Work only in the worktree `worktrees/top50-rev3` on branch `impl/top50-rev3`.
- Use `uv run python` and `uv run pytest`; never bare `python3` or `pip install`.
- Data lives in the main checkout. For any command that needs data, export
  `QAGGLE_DATA_ROOT=/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data`.
  Never symlink or copy the real data tree into the worktree.
- TDD is mandatory for code: write the failing test first, run it and record the
  RED output, then implement, then run the focused test and the full suite.
- Do not modify `tools/harness/*`, `src/qaggle/harness/*`, `src/qaggle/agents.py`,
  `tools/agents/*`, or the untracked concurrent-session files. They are another
  session's work.
- Do not change the champion policy, thresholds, or `tp`; do not promote anything.
- Keep diffs small and in the existing style. No unrelated formatting.
- Run `uv run pytest -q` before committing. Commit one task per commit.
- Write the full report to `.superpowers/sdd/task-N-report.md`; return only the
  status, commits, one-line test summary, concerns, and report path.

## Task 1: Fix `wf_repcut --source fresh30`

**Goal:** `--source fresh30` must read the 30-day-history reputation frame, not
silently fall through to the cache. This is the F-27 fix (P0-1).

**Files:** `tools/eval/wf_repcut.py`, `tests/test_repcut_sources.py`.

**Requirements:**
1. Add a pure loader, e.g. `load_source_frame(source: str, root: Path | None = None) -> pl.DataFrame`:
   - `fresh` → `<root>/data/processed/rep_clean.parquet`
   - `fresh30` → `<root>/data/processed/rep_clean_30dhist.parquet`
   - `cache` → `load_dataset()`
   - Print which path was used (including the row count) for `fresh` and `fresh30`.
2. Keep the existing CLI behaviour for `fresh` and `cache` unchanged.
3. Add a test that builds two tiny parquet frames in a temp directory with a
   `sentinel` column (values 1 and 2), then asserts:
   - `load_source_frame("fresh", root=tmp)` reads 1;
   - `load_source_frame("fresh30", root=tmp)` reads 2;
   - `load_source_frame("cache", root=tmp)` calls the (monkeypatched) `load_dataset`.
   The test must fail on the current code before the implementation.
4. Do not require the full data tree for the unit test.

**Acceptance (run with the data env var):**
```bash
QAGGLE_DATA_ROOT=/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data \
  uv run python tools/eval/wf_repcut.py --source fresh30 \
  --score "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5" \
  --fold-range=-37: --out-prefix p0_fresh30_current
# q=0.002 / tp=5: total +25.56, 73 takes, 17 hits, prec 23.29, ex_best1 +9.60, worst -4.30

QAGGLE_DATA_ROOT=... uv run python tools/eval/wf_repcut.py --source fresh30 \
  --score "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5" \
  --fold-range=-38:-1 --out-prefix p0_fresh30_prior
# q=0.002 / tp=5: total +30.96, 77 takes, 19 hits, prec 24.68, ex_best1 +15.00, worst -4.30
```
The report must include the RED test output and both GREEN CLI rows.

## Task 2: Re-run champion and bundle gate; update CHAMPION.json

**Depends on:** Task 1.

**Goal:** produce the verified P0-2/P0-3 evidence and update the champion manifest.

**Files:** `CHAMPION.json`, `scratch/p0_fresh30_results.json`,
`docs/status/EXPERIMENTS.md` (append-only note under EXP-015).

**Requirements:**
1. Run four champion/bundle evaluations with `--source fresh30`:
   - current window `--fold-range=-37:` (champion, bundle `--max-bundled-buys 2`)
   - prior window `--fold-range=-38:-1` (champion, bundle)
2. Run the within-window OOS slices with `--source fresh30`:
   - current OOS `--fold-range=-37:-16` (expect +26.46)
   - prior OOS `--fold-range=-38:-17` (expect +31.86)
3. Read the `q=0.002`, `tp=5` row from each agg CSV and write
   `scratch/p0_fresh30_results.json` with the six rows (window, variant, total,
   takes, hits, prec, ex_best1, worst).
4. Update `CHAMPION.json`:
   - `cv_score`: 25.56; `cv_detail`: current 37 folds (2026-09-21..10-27), 73 takes,
     17 hits, 23.29%, ex-best-1 +9.60, worst -4.30.
   - `oos_score`: 26.46; `oos_detail`: first 21 folds of the current window
     (2026-09-21..10-11).
   - add `prior_window_score`: 30.96, `prior_window_oos`: 31.86,
     `prior_window_detail`: 2026-09-20..10-26, 77 takes, 19 hits, 24.68%,
     ex-best-1 +15.00, worst -4.30.
   - keep `lb_score` 0.0 and `lb_ref` 57763301; add a `verified` note
     `"2026-10-29 (Revision 3, fresh30)"`.
5. Append one short note under EXP-015: the fresh30 source reproduces both
   windows and the bundle gate is a risk overlay, not alpha.
6. Do not change any policy code or thresholds.

**Acceptance:** `uv run python -c "import json; json.load(open('CHAMPION.json'))"`
passes; the JSON contains the numbers above; the four CLI rows match the plan.

## Task 3: Add the dormancy monitor (P0-4)

**Goal:** a 20-day table of threshold, max score, takes, hits, PnL, trailing-24h
market hit rate, and a 3-consecutive-dormant-day alert.

**Files:** `tools/ops/dormancy_monitor.py`, `tests/test_dormancy_monitor.py`.

**Requirements:**
1. CLI: `--days 20`, `--source {fresh,fresh30,cache}` (default `fresh30`),
   `--out scratch/dormancy_monitor.csv`, `--consecutive-alert 3`,
   `--fail-on-dormant` (optional; default exit 0 even when alerting).
2. For each of the last N labeled days, compute the champion score
   (`rep_buyer_rate5 + 0.2*rep_best_buyer_rate5`), the 99.8th-percentile threshold
   over the trailing 30-day training window with the 2h embargo, the day's max
   score, takes/hits/precision/PnL at `tp=5`, and the trailing-24h market hit rate
   (`P(max_x >= 5)` over training rows with `mt >= cutoff - 86400`, fallback to the
   training-window rate when fewer than 20 rows).
3. Flag a day `dormant` when `takes == 0`. Alert when the last
   `--consecutive-alert` days are all dormant. Print a compact 20-day table.
4. Write the CSV with columns: `day,thr,max_score,takes,hits,prec,pnl,mkt_rate_24h,dormant`.
5. Extract testable pure helpers (`dormancy_rows`, `consecutive_dormant_days`)
   and unit-test them with a small synthetic frame; do not test the CLI by
   shelling out. Cover: one above-threshold day, one below-threshold day, and a
   two-day dormant streak.

**Acceptance:** `QAGGLE_DATA_ROOT=... uv run python tools/ops/dormancy_monitor.py
--days 20 --source fresh30 --out scratch/dormancy_monitor.csv` prints a table and
writes 20 rows; focused tests pass; full suite passes.

## Task 4: Register the tree-search nodes (P0-5)

**Goal:** move the 7 `scratch/harness_tree_search.json` nodes into the append-only
trial registry with idempotency.

**Files:** `tools/ops/register_tree_search.py`, `tests/test_register_tree_search.py`,
`docs/status/trials.jsonl`, `docs/status/TRIAL_REGISTRY.md` (generated by the registry).

**Requirements:**
1. Read a JSON list of nodes (id, name, parent_id, hypothesis_type, config_diff,
   cv_pnl, oos_pnl, ex_best1, precision, takes, hits, worst_day, pruned,
   prune_reason, is_leap).
2. Provide `register_nodes(nodes, trials_path, md_path)` that skips a node whose
   `qaggle.registry.config_hash(config_diff)` already exists in `trials.jsonl`
   (idempotent), otherwise calls `record_trial` with:
   - name `tree-<id>`
   - config `config_diff`
   - metrics `{cv_pnl, oos_pnl, ex_best1, precision, worst_day, takes, hits}`
   - notes `parent=<parent_id>; pruned=<bool>; leap=<bool>; <prune_reason>`
   - artifacts `["scratch/harness_tree_search.json"]`
3. CLI defaults to dry-run; `--apply` writes. Print how many were registered vs
   skipped.
4. Test with a temp `trials.jsonl`/`TRIAL_REGISTRY.md` and a 2-node sample:
   first call registers 2, second call registers 0 (idempotent); assert the
   config hashes and names.
5. Run `--apply` on the real `scratch/harness_tree_search.json` once and commit
   the two registry files. Do not register duplicates.

**Acceptance:** focused test passes; `uv run python tools/ops/register_trial.py
--report` shows the increased `n_trials`; the real registry contains the 7
`tree-*` names (or fewer if some hashes already existed, with a printed skip count).

## Task 5: Add the last-20-fold feature screen (P1-1)

**Goal:** a legal screening harness for the current regime. It must not use test-day
quantiles; thresholds come from the trailing 30-day training window.

**Files:** `tools/eval/regime_feature_scan.py`, `tests/test_regime_feature_scan.py`.

**Requirements:**
1. Load the cached feature dataset (`qaggle.dataset.load_dataset`) so all 91
   features are available. Honor `QAGGLE_DATA_ROOT`.
2. For each candidate feature, evaluate the last 20 labeled folds and the 20
   folds immediately before them (disjoint earlier window):
   - threshold = 99.8th percentile of the feature over the trailing 30-day
     training window (`mt <= day_start - 7200`);
   - take `tp=5` where `feature >= threshold`;
   - aggregate total, takes, hits, precision, active days, ex-best-1, worst day.
3. Default candidates: `rep_hit8_wmean`, `a_late_share`, `c_sol_buy_share`,
   `a_sol_sell`, `rep_buyer_rate5`, `rep_best_buyer_rate5`, `rep_known_share`,
   `a_sol`, `a_n`, `c_duration`, `bundled_buys_count`. Allow `--features` to
   override.
4. Mark a row `candidate` only when: recent total > 0, recent precision >= 21.3%,
   recent takes >= 5, recent ex-best-1 >= 0, and the earlier window total > 0.
5. Write `scratch/regime_feature_scan.csv`, print the top 10 by recent total.
6. Add a unit test with a synthetic frame where one feature is strongly
   predictive and one is noise; assert the predictive feature ranks first and
   the noise feature is not marked candidate. Test the pure scan function, not
   the CLI shell.

**Acceptance:** focused test passes; the tool runs on the cache and writes the
CSV; the report lists the top 10 and whether any row is `candidate` (it is
acceptable for none to be). Do not promote on this result alone.

## Task 6: Controller verification (not a subagent task)

- Run the full suite, `tools/checks/two_window_gate.py`, and
  `tools/checks/promotion_gate.py` on the fixed fresh30 results.
- If no candidate passes, keep v4 and record the negative result in
  `EXPERIMENTS.md` / `CURRENT_STATE.md`; do not change the kernel.
- If a candidate passes, dispatch the P1-4/P2 tasks separately; do not promote
  in this branch.
- Finish with the final whole-branch review and the finishing-a-development-branch
  skill.
