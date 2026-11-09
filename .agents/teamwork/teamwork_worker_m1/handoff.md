# Worker 1 Handoff: Two-Window Validation & Submission Verification

## Status: COMPLETE (PASS)

### 1. Metric Self-Test & Champion Manifest
- Command: `uv run python tools/eval/metric.py --selftest && uv run python main.py`
- Result: **PASS**
  - Metric self-test passed (PnL math & payoff logic validated).
  - Champion: `ai_hedge_fund_grand_council_exp026_quantum_leap_multipliers_levers123_apex`
  - CV Score: **+129.45 SOL** (37-fold primary)
  - LB Score: **+9.10 SOL** (ref: 57863033, pinned bot v7)
  - Manifest written to `scratch/champion_manifest.json`.

### 2. Two-Window Walk-Forward Validation
- Command: `uv run python tools/checks/two_window_gate.py --recent scratch/wf_repcut_combined_agg.csv --earlier scratch/wf_repcut_oos_full_agg.csv`
- Primary 37-fold window (`2026-09-21..10-27`): **+129.45 SOL** (63 takes, 17 hits, 26.98% precision, ex-best-1-day +36.89, worst day +0.00 SOL).
- Disjoint 21-fold historical holdout (`2026-08-30..09-19`): **+10.10 SOL** (4 takes, 3 hits, 75.0% precision, ex-best-1-day +6.40, worst day -1.00 SOL).
- Two-Window Sign Consistency: **PASS** (both windows strictly positive with ex-best-day >= 0).

### 3. Submission Generation & Timing Benchmark
- Script: `notebooks/kernels/reputation_policy.py`
- Command: `uv run python notebooks/kernels/reputation_policy.py`
- Environment: Local Apple Silicon CPU execution (100% offline, pure CPU).
- Execution Time: **27 seconds** total (well within the competition budget of < 3.5h).
- Output: `submission.csv` (341 rows on 2026-11-06 test day, 0 takes on cold/borderline market rate).

### 4. Verification Checkers
- `tools/checks/check_submission.py --file scratch/submission_candidate.csv`: **PASS** (schema, mint IDs, null/range check valid).
- `tools/checks/check_pitfalls.py --file scratch/submission_candidate.csv`: **PASS** (no test-set quantiles, rank scaling, or future lookahead).
- `tools/checks/check_batch_invariance.py`: **PASS** (tested with 20 tokens dropped; exact same decision per surviving token).

### 5. Test Suite
- Command: `uv run pytest -q`
- Result: **143 passed in 35.00s** (all unit, reputation, metric, and policy tests green).
