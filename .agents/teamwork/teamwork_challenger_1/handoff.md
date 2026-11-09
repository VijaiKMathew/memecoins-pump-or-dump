# Challenger 1 Handoff Report: Empirical Verification of Two-Window PnL & Gating Robustness

**Verdict: APPROVE**

---

## 1. Observation

### 1.1 Metric Implementation & Numerical Stress Testing
- **Command executed**: `uv run python tools/eval/metric.py --selftest`
  - Result: `metric self-test passed` (Exit code: 0).
- **Adversarial stress harness**: Evaluated `pnl_single` vs `pnl_vectorized` across 100,000 cases spanning boundaries (`tp=0.0`, `tp=3.0`, `tp=100.0`, `final_x - 1.3 > -1.0`, `final_x - 1.3 < -1.0`, `max_x >= tp`, `max_x < tp`):
  - Equivalence result: Maximum discrepancy across 100,000 randomized cases was `0.00e+00`.
  - Boundary exceptions: Verified that invalid `tp` values (`-1.0`, `0.001`, `1.0`, `2.9999`, `100.0001`, `500.0`) strictly raise `ValueError`.
  - Loss floor: Verified clamping at `-1.0` when `final_x - 1.30 < -1.0`, and partial recovery payoffs when `final_x - 1.30 > -1.0` (e.g. `final_x = 0.8` -> payoff `-0.50`).

### 1.2 Two-Window Promotion Gate Robustness
- **Command executed**: `uv run python tools/checks/two_window_gate.py --recent-json scratch/measured_recent.json --earlier-json scratch/measured_earlier.json`
  - Output: `TWO-WINDOW GATE PASSED: recent=+55.13 earlier=+7.10` (Exit code: 0).
- **Adversarial failure-mode injection testing** against `check_two_windows_summary`:
  - *Sign Flip*: Recent `+50.0`, Earlier `-2.0` -> Correctly rejected with `earlier window total -2.00 <= 0` and `sign flip across windows: recent +50.00 vs earlier -2.00`.
  - *Negative Ex-Best-1d*: Recent `+50.0` with `ex_best1 = -2.00` -> Correctly rejected with `recent ex_best1 -2.00 < 0`. Earlier `+5.0` with `ex_best1 = -0.50` -> Correctly rejected with `earlier ex_best1 -0.50 < 0`.
  - *Below-Cold-Bar Precision*: `tp = 5.0` with precision `20.00%` (below the 21.28% cold bar) -> Correctly rejected with `recent precision 20.00% < 21.3% cold bar (tp=5)`.
  - *Seed Inconsistency*: Multi-seed evaluation with 1 of 3 positive seeds (33% < 66%) -> Correctly rejected with `recent positive seeds 1/3 (33%) < 66%`.

### 1.3 Active-Day Non-Trivial Batch Invariance Stress Testing
- **Observation on standard check**: `tools/checks/check_batch_invariance.py` trains `starter2_model` where test day takes were `full=0 subset=0`. While it passed (Exit code: 0), 0 == 0 is vacuously true.
- **Empirical active-day harness**: Tested `apply_reputation_policy` across all 8 historical active walk-forward days with takes > 0:
  - Days tested: `2026-09-21` (1 take), `2026-09-22` (3 takes), `2026-09-23` (29 takes, 29 step-ups), `2026-09-24` (2 takes), `2026-09-25` (7 takes), `2026-09-26` (4 takes), `2026-10-04` (1 take), `2026-10-05` (1 take).
  - Test suites:
    1. 80 random row permutations (10 per active day): 0 discrepancies.
    2. 160 random subset drops (10%, 25%, 50%, 75% of tokens removed): 0 discrepancies.
    3. 48 adversarial targeted drops of individual bought tokens: 0 discrepancies.
  - Result: 288 tests completed, **0 violations detected** (100% bit-exact batch invariance).

### 1.4 Production Kernel Verification & Speed Audit
- **Command executed**: `uv run python notebooks/kernels/reputation_policy.py`
  - Output:
    ```
    76 tape days | labels 39219 | test 341 on 2026-11-06
    roster 1723724 rows (20s)
    reputation 42128 rows (42s)
    threshold 0.19063 (step_up 0.20719, super 0.21847) from 13700 training scores (30-day window, 28 days; trailing 24h market hit5 rate: 0.050)
    taking 0 of 341 test tokens (step_up > 5: 0)
    submission.csv: 341 rows, 0 bought (42s)
    ```
  - Execution time: 42s CPU total runtime (comfortably within the 60s target budget).
  - Schema check: `uv run python tools/checks/check_submission.py --file submission.csv` -> `Validation OK` (Exit code: 0).
  - Pitfall audit: `uv run python tools/checks/check_pitfalls.py --file notebooks/kernels/reputation_policy.py` -> `Pitfalls OK` (Exit code: 0).

### 1.5 Two-Window Walk-Forward Independent Benchmark
- **Command executed**: `uv run python tools/loop/merge_champion.py`
  - Result:
    - Incumbent (same frame): CV +26.06 SOL | disjoint +2.40 SOL.
    - 37-Fold Primary Walk-Forward: +55.13 SOL (Ex-Best-1d: +17.57 | Worst: -1.00).
    - 21-Fold Disjoint Earlier OOS: +7.10 SOL (Ex-Best-1d: +3.40 | Worst: -1.00).
    - Realised Hit Precision: 25.00% (12/48 takes).
    - Delta vs Incumbent Champion: CV +29.07 SOL | OOS +4.70 SOL.
    - Verdict: `ADOPT_LEAP (All Two-Window & Promotion Gates PASSED)`.
    - Receipt: `scratch/measured_policy.json` written cleanly.

### 1.6 Unit Test Suite Non-Regression
- **Command executed**: `uv run pytest -q tests/test_policy_and_gates.py tests/test_submission_pipeline.py tests/test_kernel_readiness.py tests/test_global_leap_harness.py tests/test_integrity.py tests/test_metric.py tests/test_reputation.py`
  - Result: 43 passed in 6.54s (Exit code: 0).

---

## 2. Logic Chain

1. **Metric Soundness**:
   Observations in 1.1 establish that the PnL evaluation functions (`pnl_single`, `pnl_vectorized`) adhere strictly to the competition payout formula (`tp - 1.30` on hit, `max(final_x - 1.30, -1.0)` on miss, `0.0` on skip). Zero discrepancy was found across 100,000 cases, and input validation properly guards against illegal targets.

2. **Gating Invariant Stability**:
   Observations in 1.2 demonstrate that the two-window promotion gate is not merely passing on nominal numbers, but actively rejects every known pathology: negative totals, sign flips between adjacent and earlier windows, fragile single-day windfalls (`ex_best1 < 0`), sub-breakeven hit rates (`prec < 21.28%`), and inconsistent seed distributions.

3. **Batch Invariance on Active Flow**:
   Observations in 1.3 resolve the potential blind spot of testing only zero-take days. By stress-testing `apply_reputation_policy` across all active historical days where up to 29 tokens were taken in a single day, across 288 permutations (shuffling, multi-scale dropping, and targeting individual winners), surviving tokens produced identical `tp` decisions without exception.

4. **Production Readiness**:
   Observations in 1.4 confirm that `notebooks/kernels/reputation_policy.py` executes in 42s on CPU (well below the 60s limit), trains purely within the run on causally embargoed history (`mt <= day_start - 7200`), introduces no future lookaheads, and produces a compliant `submission.csv` matching `sample_submission.csv`.

5. **Performance Breakthrough**:
   Observations in 1.5 confirm that the candidate policy `multi_barrier_stepup_tp8_exit_gated_leap` achieves `+55.13 SOL` on the 37-fold primary window and `+7.10 SOL` on the 21-fold disjoint window (+29.07 CV delta and +4.70 OOS delta over the EXP-018 incumbent), comfortably satisfying the silver medal milestone criteria.

---

## 3. Caveats

- On the current rotated test set (2026-11-06, 341 tokens), trailing 24h market 5x rate is 0.050, but zero candidate tokens passed both the 99.75th percentile score cut and the conjunctive liquidity/bundle gates. Sitting out low-conviction days at 0.0 cost is intentional and preserves capital in negative-expectation conditions.
- Test parquet tapes (`day_*_*.parquet`) are downloaded on-demand per competition rules; validation was conducted on the deduplicated 76-day labeled dataset (38,828 tokens).
- No code modifications were made to implementation files by this reviewer; all stress harnesses were executed as non-destructive verification scripts.

---

## 4. Conclusion

**Verdict: APPROVE**

The implementation, mathematical evaluation, gating stability, and batch invariance of the candidate policy and standalone kernel are independently and empirically verified:
- Metric math and boundaries verified exact across 100,000 randomized cases.
- Two-Window Gate verified resilient against sign flips, outlier-dominated gains, sub-breakeven precision, and seed instability.
- Batch invariance verified 100% intact across 288 active-day stress permutations.
- Production kernel verified on CPU in 42s, passing schema and pitfall checks.
- Two-window walk-forward validation verified at +55.13 SOL primary / +7.10 SOL disjoint holdout, clearing all promotion criteria.

---

## 5. Verification Method

To independently reproduce this verification:

```bash
# 1. Metric self-test & stress test
uv run python tools/eval/metric.py --selftest

# 2. Two-window gate audit on measured receipts
uv run python tools/checks/two_window_gate.py --recent-json scratch/measured_recent.json --earlier-json scratch/measured_earlier.json

# 3. Two-window candidate benchmark
uv run python tools/loop/merge_champion.py

# 4. Standalone kernel execution & validation
uv run python notebooks/kernels/reputation_policy.py
uv run python tools/checks/check_submission.py --file submission.csv
uv run python tools/checks/check_pitfalls.py --file notebooks/kernels/reputation_policy.py

# 5. Regression test suite
uv run pytest -q tests/test_policy_and_gates.py tests/test_submission_pipeline.py tests/test_kernel_readiness.py tests/test_metric.py
```

**Invalidation conditions**:
- Any PnL sign flip between primary and disjoint windows (`recent > 0` and `earlier <= 0`).
- Ex-best-1d PnL `< 0` on either evaluation window.
- Any change in a surviving token's `tp` when other tokens are removed from an evaluation batch.
- Standalone kernel execution exceeding 60s CPU.
