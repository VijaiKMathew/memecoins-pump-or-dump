# Handoff Report — Survey & Validation Infrastructure Analysis

**Agent:** `teamwork_explorer` (`teamwork_explorer_survey_3`)  
**Recipient:** Orchestrator (`9bef1b7b-f35b-4c74-9e78-5abb2623335f`)  
**Task:** Survey competition constraints, validation infrastructure, and quantitative promotion gates for integration into `docs/plans/TOP_10_ROADMAP.md`.  
**Associated Detailed Artifact:** `.agents/teamwork/teamwork_explorer_survey_3/analysis.md`

---

## 1. Observation

Direct code inspections, test executions, and empirical verifications across the repository:

1. **Competition Sandboxes & Window (`configs/competition.json:1-26`):**
   - Metric: `sum PnL`, `metric_direction: higher`, target column: `tp`.
   - Submission format: `mint,tp where tp=0 skip else [3,100]`.
   - Final scoring window: `2026-12-01 to 2026-12-14` (14 days, sum of daily PnL, unseen at freeze).
   - Freeze deadline: `2026-11-30T23:59:00Z`.
   - Sandbox constraints: `CPU only, 4 cores, 31GB RAM, 1h wall (bot) ~3.5-4h Kaggle CPU kernel`.
   - Causal boundaries: `cost_fee: 0.3`, `loss_floor: -1.0`, `entry: last trade at or before migration+60s`, `eval_window: 60 minutes after snapshot, sustained max after trimming top max(1%,1) trades`.
   - Rules: `train inside run, no pre-trained weights, no internet, no future leak, one token one decision`.

2. **Payoff Math & Break-Even (`src/qaggle/metric.py:24-32`, `tools/eval/metric.py`):**
   - Payoff function:
     ```python
     if tp == 0:
         return 0.0
     if max_x >= tp:
         return float(tp - 1.0 - FEE)
     return float(max(final_x - 1.0 - FEE, LOSS_FLOOR))
     ```
   - Running `uv run python tools/eval/metric.py --selftest` returns `metric self-test passed` (exit code 0).
   - Cold break-even precision bar at $LOSS\_FLOOR = -1.0$: $p \ge 1 / (tp - 0.30)$.
     - $tp = 3.0 \to 37.0\%$
     - $tp = 4.0 \to 27.0\%$
     - $tp = 5.0 \to 21.28\%$
     - $tp = 7.0 \to 14.93\%$
     - $tp = 10.0 \to 10.31\%$
   - Naive fixed-tp benchmark via `tools/eval/baseline.py`:
     - `train.csv tp=0: sumPnL=0.00 n=16935`
     - `train.csv tp=5: sumPnL=-9698.22 n=16935` (baseline precision is only ~4–5%).

3. **Walk-Forward Folds & Disjoint Earlier Window (`src/qaggle/windows.py:11-32`):**
   - Canonical split: `PRIMARY_FOLDS = 37`, `DISJOINT_FOLDS = 21`. Total labeled days needed: $58$.
   - Primary window: Last 37 labeled days (`2026-09-21` to `2026-10-27`).
   - Truly disjoint earlier window: 21 labeled days immediately preceding (`2026-08-30` to `2026-09-19`).
   - Timestamp embargo: `DAY_EMBARGO_S = 7200` (2 hours) before scoring day start (`mt <= day_start - 7200`).

4. **Promotion Checklist (`tools/checks/promotion_gate.py:48-80`):**
   - 9 criteria enforced: `total > 0`, `ex_best1 >= 0`, `green_active >= active_days / 3`, `active_days >= 5`, `worst >= -worst_takes`, `prec_frac >= COLD_BREAKEVEN[tp]`, `takes >= 30`, `hits >= 5`, and `oos.total > 0` & `oos.ex_best1 >= 0`.

5. **Two-Window Consistency Gate (`tools/checks/two_window_gate.py:52-89`):**
   - Asserts: `rec_total > 0.0` AND `ear_total > 0.0`.
   - Asserts: No sign flip across windows (`(rec_total > 0.0) == (ear_total > 0.0)`).
   - Asserts: `recent.ex_best1 >= 0.0` AND `earlier.ex_best1 >= 0.0`.
   - Asserts: `prec >= COLD_BREAKEVEN[tp]` on both windows.
   - Multi-seed check: If seeds provided, positive seed fraction $\ge 66\%$.

6. **Component Assembler Leap Threshold (`tools/loop/merge_champion.py:46, 178`):**
   - `LEAP_MIN_DELTA = 2.0`: Re-evaluates both candidate and incumbent on the exact same frame and window, requiring $\Delta_{\text{CV}} \ge +2.00$ SOL for promotion.

7. **Batch Invariance Audit (`tools/checks/check_batch_invariance.py`):**
   - Executing `uv run python tools/checks/check_batch_invariance.py` outputs:
     `PASS: every surviving token's tp is unchanged after removing 20 tokens (batch invariant)`.

8. **Banned Pattern Scanner (`tools/checks/check_pitfalls.py:11-18`):**
   - Executing `uv run python tools/checks/check_pitfalls.py --file configs/competition.json` outputs:
     `Pitfalls OK (submission exists: .../configs/competition.json)`.

9. **Freshness & Schema Verification (`tools/checks/check_submission.py`):**
   - Running against stale baseline caught:
     `STALE DATA WARNING: sample_submission.csv is older than day_2026-10-30_pumpfun_all_swaps.parquet`.
   - After regenerating with `tools/eval/baseline.py`, returns:
     `Validation OK: scratch/submission_baseline.csv`.

10. **Full Test Suite:**
    - Executing `uv run pytest -q` passed 111 tests in 23.39s.

---

## 2. Logic Chain

1. **Premise 1 (The Game):** The official competition score is the sum PnL across 14 unseen daily windows (`2026-12-01` to `2026-12-14`) evaluated by an automated Telegram bot running a published Kaggle notebook. The public Kaggle LB evaluates only a single rotating day and has high variance. Therefore, model promotion must be governed entirely by local embargoed walk-forward validation rather than single-day leaderboard chasing (`F-07`).
2. **Premise 2 (Asymmetric Payoff Dynamics):** At $tp = 5.0$, a hit returns $+3.70$ SOL while a cold miss loses $-1.00$ SOL. Expected value is positive if and only if realized precision exceeds $21.28\%$. Because baseline market precision is only ~4–5%, taking trades without strict wallet reputation, market activity gating, and bundle filtering produces massive losses (-9,698 SOL on train).
3. **Premise 3 (The Two-Window Dilemma & `F-28`):** Models optimized only on the recent October window (e.g. `EXP-011`) scored $+31.86$ SOL locally but crashed to $-31.29$ SOL on the disjoint August/September earlier window due to a severe bear drought (3.54% base rate vs 5.70% in October). Causal trailing 24h market gating (`rec_r >= 0.04`) and anti-Sybil bundle filtering (`bundled_buys_count <= 2.0`) in `EXP-018` flipped the disjoint window to $+2.40$ SOL while keeping 37-fold CV at $+26.06$ SOL. Thus, two-window sign consistency and disjoint earlier window replication are mandatory gates.
4. **Premise 4 (Avoiding Statistical Traps):** 
   - A strategy where one single lucky day produces all profit fails under real-world deployment; hence `ex_best1 >= 0` prevents fat-tail champions (`F-04`).
   - Test-set normalization, ranking (`rank()`), and best-N-per-day selection (`nlargest`) violate the rules and collapse on unseen batches; hence `check_batch_invariance.py` mechanically guarantees one-token-one-decision causal evaluation (`F-01`, `F-08`).
   - Minor random noise ($+0.1$ SOL) creates parameter churn; hence `merge_champion.py` enforces $\Delta_{\text{CV}} \ge +2.00$ SOL.
5. **Deduction (Roadmap Architecture):** To bridge the gap from the current local optimum floor (`EXP-018`, $+26.06$ SOL) to the Gold Medal Top 10 target ($> +31.38$ SOL Kaggle / $> +11.44$ SOL bot league), the 5 orthogonal basins must each be gated by these quantitative standards before code is merged into the champion notebook.

---

## 3. Caveats

1. **Daily Data Rotation:** The competition test set and raw tapes rotate daily. If rotating CSVs (`test.csv`, `sample_submission.csv`) are not updated daily, row count mismatches will occur (`F-17`).
2. **Kaggle Kernel Environment Latency:** While the local pipeline executes in ~51s, Kaggle CPU container cold starts and data unpacking can add ~2–3 minutes. The kernel execution budget must maintain a strict 1800s safety buffer.
3. **Historical Data Bound:** Disjoint window replication relies on the 21 days from `2026-08-30` to `2026-09-19`. Evaluating on earlier dates requires downloading additional raw day swap tapes.

---

## 4. Conclusion

The repository possesses a fully automated, mathematically rigorous, and mechanically audited validation harness. 

Every candidate model submitted for the Top 10 roadmap must satisfy:
1. **Walk-Forward CV:** 37 embargoed daily folds ($> 0$ PnL, $\text{ex\_best1} \ge 0$, $\text{green\_active} \ge 1/3$).
2. **Disjoint OOS Replication:** 21 earlier bear-drought folds ($> 0$ PnL, $\text{ex\_best1} \ge 0$, no sign flip).
3. **Precision Bar:** $\text{precision} \ge 21.28\%$ at $tp=5$, $\ge 14.93\%$ at $tp=7$.
4. **Drawdown Limits:** Worst day $\ge -2.00$ SOL.
5. **Invariance & Execution:** 100% batch invariant, CPU-only runtime $< 1800$s, no internet access, and no future leakage.
6. **Promotion Delta:** $\ge +2.00$ SOL lift over incumbent re-measured on the exact same frame.

All detailed findings, code line citations, and phase gate matrices have been written to `.agents/teamwork/teamwork_explorer_survey_3/analysis.md`.

---

## 5. Verification Method

To independently verify all claims and audit the validation harness:

```bash
# 1. Run full unit and invariance test suite (111 tests green)
uv run pytest -q

# 2. Verify metric self-test
uv run python tools/eval/metric.py --selftest

# 3. Verify batch invariance (mechanical one-token-one-decision check)
uv run python tools/checks/check_batch_invariance.py

# 4. Verify pitfall scanner
uv run python tools/checks/check_pitfalls.py --file configs/competition.json

# 5. Verify submission schema checker on baseline
uv run python tools/checks/check_submission.py --file scratch/submission_baseline.csv

# 6. Verify champion status
uv run python main.py
```
