# Verification Checks, Promotion Gates, and Champion Synchronization Handoff Report

**Explorer ID:** Explorer 3 (`teamwork_explorer_iter2_3`)  
**Mission:** Promotion Gates & Champion Artifact Synchronization Investigation  
**Date:** 2026-11-08  
**Repository:** `memecoins-pump-or-dump`  
**Status:** COMPLETE (Hard Handoff)

---

## 1. Observation

Direct investigation of the repository codebase revealed the exact architecture, acceptance criteria, thresholds, and artifact relationships governing policy verification, promotion, and champion synchronization.

### 1.1 Verification Checks & Promotion Gates

#### A. Submission Schema & Freshness: `tools/checks/check_submission.py` & `src/qaggle/package.py`
- **Location:** `tools/checks/check_submission.py:1-40` and `src/qaggle/package.py:30-108`.
- **Enforced Criteria in `validate_submission_file(path, sample_path)`:**
  1. **File Existence:** Target file must exist on disk (`package.py:60-61`).
  2. **Sample Path:** `sample_submission.csv` must exist (`package.py:64-65`).
  3. **Header Invariant:** CSV header must strictly equal `['mint', 'tp']` (`package.py:69-71`).
  4. **Row Count Parity:** `len(rows) == len(exp_mints)` (`package.py:74-75`). For example, 341 rows on 2026-11-06; 455 rows on 2026-10-25.
  5. **Uniqueness:** No duplicate mint strings permitted (`package.py:81-83`).
  6. **Mint Set Membership:** Every token mint must belong to the current day's `expected_mints` (`package.py:85-87`).
  7. **Numeric Parsing:** `tp` must be parseable as a standard float (`package.py:89-92`).
  8. **Finite Value:** `math.isnan(tp)` or non-finite values are strictly rejected (`package.py:93-95`).
  9. **Domain Invariant:** Every `tp` must satisfy `tp == 0.0 or (3.0 <= tp <= 100.0)` (`package.py:96-98`). Any take between `0 < tp < 3` or `tp > 100` fails.
  10. **Bijective Mapping:** `seen == exp_mints` (zero missing tokens, zero extraneous tokens) (`package.py:100-106`).
- **Data Freshness Invariant (`check_data_freshness`):**
  - Compares the file modification timestamp (`st_mtime_ns`) of `sample_submission.csv` and `test.csv` against the newest `day_*_all_swaps.parquet` (`package.py:44-54`).
  - Emits a `STALE DATA WARNING` if rotating CSVs lag the newest day tape. Under `--strict-freshness` (`check_submission.py:27-28`), staleness warnings are treated as hard failures to prevent submitting against an unrotated test set (Failure Atlas `P-08`).

#### B. Pitfalls & Disqualification Gate: `tools/checks/check_pitfalls.py`
- **Location:** `tools/checks/check_pitfalls.py:11-60`.
- **Enforced Criteria:**
  - Scans `tools/`, `src/`, and `notebooks/` across both `.py` and `.ipynb` files for banned anti-patterns (`BANNED_PATTERNS`, lines 11-18):
    1. `r"rank\s*\(\s*pct"`: test rank/quantile (one-token-one-decision violation).
    2. `r"nlargest\s*\(\s*\d+"`: best-N-per-day selection (forbidden by competition rules section 4).
    3. `r"StandardScaler.*fit.*test|fit.*test.*transform"`: test-fitted scaling or test-set normalization.
    4. `r"requests\.get|urllib\.request|socket\.|explorer|rpc"`: internet access or on-chain outcome lookups.
    5. `r"pickle\.load|torch\.load.*\.pt|joblib\.load"`: external pre-trained model weights.
    6. `r"base64\.b64decode"`: embedded binary blobs/coefficients.
  - Verifies that target submission file exists (`check_pitfalls.py:27-29`).

#### C. Batch Invariance Gate: `tools/checks/check_batch_invariance.py`
- **Location:** `tools/checks/check_batch_invariance.py:1-69`.
- **Enforced Criteria:**
  - Enforces the mechanical one-token-one-decision requirement (Failure Atlas `F-08`).
  - Loads training and test frames, computes `tp_full = decide(model(full))` on all test tokens, then randomly drops 20 test tokens:
    ```python
    keep = np.sort(rng.choice(len(full), size=len(full) - 20, replace=False))
    sub = full.iloc[keep].reset_index(drop=True)
    tp_sub = decide(model(sub))
    same = np.array_equal(tp_full[keep], tp_sub)
    ```
  - Requires `same == True`. If any surviving token's decision changes when other tokens are removed, the check returns exit code 1 (`FAIL`).

#### D. Two-Window Gate: `tools/checks/two_window_gate.py`
- **Location:** `tools/checks/two_window_gate.py:34-89`.
- **Enforced Criteria (`check_two_windows_summary`):**
  1. **Strict Dual-Window Profitability:** Primary walk-forward total (`rec_total`) > 0.0 AND disjoint earlier window total (`ear_total`) > 0.0 (`two_window_gate.py:55-58`).
  2. **No Sign Flip:** `(rec_total > 0.0) == (ear_total > 0.0)` (`two_window_gate.py:59-60`). Prevents promoting policies that flip sign between regimes (e.g. EXP-008 +5.71 recent vs -14.35 earlier; EXP-012 +8.38 recent vs -7.01 earlier).
  3. **Robustness Without Best Day:** `ex_best1 >= 0.0` on both windows (`two_window_gate.py:62-66`). Prevents policies where a single lucky day carries the portfolio (Failure Atlas `F-04`).
  4. **Cold-Day Realized Precision Floor:** For the chosen take-profit level `tp`, realized precision must clear the cold-day break-even bar `COLD_BREAKEVEN[tp]` (`two_window_gate.py:69-76`):
     - `tp = 3.0`: $\ge 37.0\%$
     - `tp = 4.0`: $\ge 27.0\%$
     - `tp = 5.0`: $\ge 21.3\%$ (Exact formula: $p \times (5 - 1 - 0.3) = (1 - p) \times 1.0 \implies 3.7p = 1 - p \implies p = \frac{1}{4.7} = 21.28\%$)
     - `tp = 7.0`: $\ge 14.9\%$
     - `tp = 10.0`: $\ge 10.3\%$
     - `tp = 15.0`: $\ge 6.8\%$
  5. **Seed Stability:** If multi-seed results are present, at least 66% of seeds must achieve strictly positive PnL (`min_positive_seed_fraction = 0.66`, lines 77-87).

#### E. Promotion Gate: `tools/checks/promotion_gate.py`
- **Location:** `tools/checks/promotion_gate.py:48-80`.
- **Enforced Criteria (`check(row, oos)`):**
  1. `row.total > 0`: Total walk-forward PnL must be positive.
  2. `row.ex_best1 >= 0`: Ex-best-1-day PnL must be non-negative.
  3. `green_active >= active_days / 3`: At least one third of actively traded days must be profitable (sits-out days do not penalize selectivity).
  4. `active_days >= 5`: Policy must trade on at least 5 distinct days.
  5. `row.worst >= -(worst_day_takes)`: Worst fold drawdown cannot lose more than the total capital staked on that day.
  6. `row.takes >= 30` and `row.hits >= 5`: Minimum statistical sample size.
  7. `prec_frac >= COLD_BREAKEVEN[tp]`: Realized hit precision must exceed cold break-even.
  8. `oos.total > 0` and `oos.ex_best1 >= 0`: Verified positive replication on the disjoint earlier window.

#### F. Kernel Readiness Gate: `tools/checks/check_kernel_readiness.py`
- **Location:** `tools/checks/check_kernel_readiness.py:1-256`.
- **Enforced Criteria:**
  1. **Determinism Assertion:** Runs the pipeline twice with identical seeds; requires output files to be byte-for-byte identical via `files_identical(out_a, out_b)` (`check_kernel_readiness.py:99-105, 207-212`).
  2. **Mint Set & TP Domain:** Matches exact `sample_submission.csv` mint set and validates `tp in {0} U [3, 100]`.
  3. **Embedded Gate Execution:** Subprocess calls `check_submission.py` and `check_pitfalls.py`.
  4. **Execution Time Budget:** Wall time must be well under the 3600s Kaggle budget (default limit: 1800s, lines 233-238).

#### G. Feature Integrity Gate: `tools/checks/check_feature_invariance.py`
- **Location:** `tools/checks/check_feature_invariance.py:1-269`.
- **Enforced Criteria:**
  1. `check_future_deletion`: Dropping later tokens must leave all features of earlier tokens 100% identical (`_assert_frames_equal`, lines 97-109, 111-128).
  2. `check_target_exclusion`: Feature frames must contain zero label columns (`LABEL_COLUMNS = {"max_x", "final_x", "tp", "payoff", "_maxx", "_fx"}`, lines 32, 130-136).
  3. `check_failed_trades`: Trades with `failed != 0` on the bonding curve must be excluded from volume and price features (`lines 158-192`).
  4. `check_manifest`: Feature cache manifest must verify cryptographic hash and source mtimes; tampering must fail verification (`lines 194-218`).

---

### 1.2 Champion Pipeline Artifacts & Synchronization State

```
                       ┌──────────────────────────────────────────────────────────┐
                       │                       CHAMPION.json                      │
                       │     (Authoritative Record of Active Champion Policy)     │
                       └─────────────────────────────┬────────────────────────────┘
                                                     │
                                       ┌─────────────┴─────────────┐
                                       ▼                           ▼
                        ┌──────────────────────────────┐ ┌──────────────────────────────┐
                        │ notebooks/kernels/           │ │ notebooks/published/         │
                        │ reputation_policy.py         │ │ reputation_policy_cascade    │
                        │ (Standalone Python Kernel)   │ │ .ipynb (Published Notebook)  │
                        └──────────────┬───────────────┘ └──────────────▲───────────────┘
                                       │                                │
                                       │    scratch/sync_kernel_        │
                                       └────to_notebook.py (injects)────┘
                                       │
                                       ▼
                        ┌──────────────────────────────┐
                        │ src/qaggle/policy.py         │
                        │ (Modular Policy & Config)    │
                        └──────────────┬───────────────┘
                                       │
                                       ▼
                        ┌──────────────────────────────┐
                        │ main.py                      │
                        │ (Validates & outputs         │
                        │ scratch/champion_            │
                        │ manifest.json)               │
                        └──────────────────────────────┘
```

#### 1. `CHAMPION.json`
- **Path:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/CHAMPION.json`
- **Role:** Authoritative descriptor of record for the currently promoted champion.
- **Observed Content (`CHAMPION.json:1-42`):**
  - `label`: `ai_hedge_fund_grand_council_exp026_quantum_leap_multipliers_levers123_apex`
  - `source`: `notebooks/published/reputation_policy_cascade.ipynb`
  - `script`: `notebooks/kernels/reputation_policy.py`
  - `policy`: Grand Council Quantum-Leap Apex description detailing all 5 multipliers and Levers 1-3.
  - `cv_score`: `129.45` (37-fold primary CV PnL).
  - `oos_score`: `10.1` (21-fold disjoint earlier OOS PnL).
  - `verified`: `2026-11-07`
  - `gate_status`: `PASSED all Two-Window, Promotion, Pitfall, and F-08 Quarter-Cut Batch-Invariance Gates...`
  - `bot_version`: `v7` (pinned via `/use v7`).
  - `files`: `["submission.csv", "submissions/submission_exp026_v21_quantum_leap_levers123_2026-11-07.csv", ...]`

#### 2. `scratch/champion_manifest.json`
- **Path:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/scratch/champion_manifest.json`
- **Role:** Generated manifest produced when `main.py` validates `CHAMPION.json`.
- **Observed Behavior:** `main.py:30-32` writes `json.dumps(champ, indent=2) + "\n"` directly to `scratch/champion_manifest.json` only after `check_champion()` passes.

#### 3. `notebooks/kernels/reputation_policy.py`
- **Path:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/reputation_policy.py`
- **Role:** Self-contained, standalone production script executed by the Kaggle runner.
- **Observed Structure (`lines 1-761`):**
  - Zero imports from local `qaggle` package; imports only standard library, `numpy`, `pandas`, `polars`.
  - Implements dynamic path resolution `find_data()` supporting `/kaggle/input/competitions/memecoins-pump-or-dump`, `/kaggle/input/memecoins-pump-or-dump`, and local `data/competition` (`lines 132-140`).
  - Implements causal 60-day participant roster construction (`build_roster`, lines 171-260).
  - Implements continuous ballistic TP scaling (`compute_continuous_ballistic_tp`, lines 155-168).
  - Implements fail-safe execution wrapper (`lines 747-760`): on any unexpected exception, catches the error and writes an atomic all-zero fallback `submission.csv` to ensure the bot never receives an unhandled crash or `SubmissionStatus.ERROR`.
  - **Runtime:** Measured at **27s** locally on macOS and **51.1s** in Kaggle CPU container (well within the < 60s target).

#### 4. `notebooks/published/reputation_policy_cascade.ipynb`
- **Path:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/published/reputation_policy_cascade.ipynb`
- **Role:** The published notebook file uploaded to Kaggle and fetched by `@pumpfun_competition_bot`.
- **Observed Structure (`lines 1-791`):**
  - Exactly 2 cells:
    * `Cell 0 (markdown)`: Comprehensive documentation detailing the early-buyer reputation policy, payoff structure, 37f and 21f walk-forward performance, break-even precision math, and legality rules (`lines 3-8`).
    * `Cell 1 (code)`: Full Python production source code (`lines 9-777`), which is synchronized directly from `notebooks/kernels/reputation_policy.py`.

#### 5. `scratch/sync_kernel_to_notebook.py`
- **Path:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/scratch/sync_kernel_to_notebook.py`
- **Role:** Synchronizer tool ensuring byte-identical parity between `reputation_policy.py` and `reputation_policy_cascade.ipynb`.
- **Observed Content (`lines 1-15`):**
  ```python
  py_path = Path("notebooks/kernels/reputation_policy.py")
  nb_path = Path("notebooks/published/reputation_policy_cascade.ipynb")
  py_text = py_path.read_text(encoding="utf-8")
  nb = json.loads(nb_path.read_text(encoding="utf-8"))
  nb["cells"][1]["source"] = py_text.splitlines(keepends=True)
  nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
  ```

#### 6. `src/qaggle/policy.py`
- **Path:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/src/qaggle/policy.py`
- **Role:** Modular library implementation used in walk-forward evaluation, unit tests, and global leap harnesses.
- **Observed Content (`lines 54-380`):**
  - `ReputationPolicyConfig`: Dataclass encoding all policy knobs (quantiles, weights, thresholds, step-ups, exit absorption, ballistic settings, Track-C gates).
  - `compute_reputation_score(df, cfg, score_expr)`: Evaluates formulaic reputation scores.
  - `calibrate_policy_thresholds(train_scores, train_max_x, train_mt, cutoff_ts, cfg)`: Computes base and step-up quantiles strictly from trailing resolved training windows (`mt <= cutoff_ts - 7200`).
  - `apply_reputation_policy(eval_df, eval_scores, thr_base, thr_step_up, cfg)`: Evaluates token decisions with 100% batch invariance.

#### 7. `main.py` and `src/qaggle/champion.py`
- **Path:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/main.py`
- **Role:** Central champion verification entry point.
- **Observed Mechanics (`champion.py:20-46`):**
  - Verifies that `source` path exists.
  - If `.ipynb`: validates valid JSON syntax and checks that at least one code cell exists.
  - If `.py`: validates that `def main(` entry point is defined.
  - If `.csv`: calls `validate_submission_file(source_path)`.

#### 8. Automated Promotion Assembler: `tools/loop/merge_champion.py`
- **Path:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/loop/merge_champion.py`
- **Observed Promotion Thresholds (`lines 46, 176-179, 208-229`):**
  - Enforces `LEAP_MIN_DELTA = 2.0` SOL over the incumbent champion on the primary 37-fold window.
  - Requires all conditions in `check_two_windows_summary()` to pass (`reasons == []`).
  - Requires `takes >= 30` and `hits >= 5`.
  - When `--promote` is passed and `clears_leap` is true, automatically updates `CHAMPION.json` with new scores, details, timestamp, and sets `previous_champion`.

---

## 2. Logic Chain

1. **Why the multi-gate hierarchy is structured as it is:**
   - In Kaggle competition `memecoins-pump-or-dump`, tokens migrate and resolve dynamically across time. Any test-set ranking (e.g. `nlargest` or `rank(pct=True)`) violates the one-token-one-decision principle because removing an unrelated token would alter the threshold or rank of surviving tokens (`F-08`).
   - The competition's asymmetric payoff structure rewards high positive convexity (`tp - 1.30` on sustained hits) while imposing a brutal `max(final_x - 1.30, -1.00)` penalty on false breakouts. A single bad day of 8 false breakouts loses 8.00 SOL.
   - Therefore, `check_batch_invariance.py` mechanically audits one-token-one-decision invariance by testing predictions with 20 dropped tokens.
   - `check_pitfalls.py` uses AST/regex scans to ensure no forbidden future leaks, test-quantile functions, or external internet calls exist anywhere in the repository.

2. **Why two windows are mathematically mandatory:**
   - Single-window cross-validation creates severe selection bias on lucky days. During EXP-008, a policy achieved +5.71 SOL on the recent window (`2026-10-11..10-26`), but when tested on the earlier window (`2026-09-25..10-10`), it lost -14.35 SOL.
   - Similarly, EXP-011 achieved +25.56 SOL on the recent window, but scored -22.79 SOL on the disjoint earlier window (`2026-08-30..09-19`).
   - The Two-Window Gate (`two_window_gate.py`) was introduced to enforce sign consistency across both disjoint windows (`recent_total > 0` AND `earlier_total > 0`), ensuring policies have true macro-regime robustness rather than local window overfitting.

3. **Why ex-best-1-day $\ge 0$ is strictly required:**
   - On extreme volatile runner days (e.g., a token running to 40x), a single hit can yield +30 to +40 SOL, masking negative expectation across the other 36 days.
   - Requiring `ex_best1 >= 0` proves that removing the single most profitable day leaves the policy net profitable or break-even, satisfying the anti-luck robustness criterion (`F-04`).

4. **Why synchronization across 6 distinct artifacts is critical:**
   - If `src/qaggle/policy.py` is updated during research but `notebooks/kernels/reputation_policy.py` is not, the local walk-forward scores diverge from what the production script generates.
   - If `notebooks/kernels/reputation_policy.py` is updated but `scratch/sync_kernel_to_notebook.py` is not executed, the published `.ipynb` running on the Telegram bot will run stale code (`F-27`).
   - If `CHAMPION.json` is updated without updating `main.py` / `scratch/champion_manifest.json`, repository verification audits fail.
   - Therefore, a synchronized, atomic promotion protocol is required.

---

## 3. Caveats

1. **Telegram Bot Evaluation Window:**
   - The Telegram bot `@pumpfun_competition_bot` scores new uploads starting on the next test day after upload (00:00 UTC). A newly uploaded and pinned kernel does not retroactively rescore completed test days.
2. **Rotating Data Freshness Dependency:**
   - The competition data rotates daily on Kaggle. If local tape or test CSVs have not been updated for the current day, `check_data_freshness()` will warn, and `submission.csv` will have stale mint IDs matching yesterday's test set.
3. **Execution Environment Differences:**
   - Local execution on macOS Darwin uses local threads; Kaggle CPU environment uses 4 vCPUs and 31 GB RAM under Linux. The code explicitly restricts thread pools (`OMP_NUM_THREADS=4`, `POLARS_MAX_THREADS=4`) to maintain identical timing and CPU compliance.

---

## 4. Conclusion & Promotion Protocol

### 4.1 Master Acceptance Criteria Summary Table

| Gate / Script | Primary Acceptance Criteria | Invalidation Conditions |
|---|---|---|
| **`check_submission.py`** | Header `['mint','tp']`, exact row count, unique valid mints, finite `tp in {0} U [3, 100]`, data freshness | Non-numeric/NaN `tp`, row count mismatch, duplicate mints, `0 < tp < 3`, stale CSVs |
| **`check_pitfalls.py`** | Zero banned patterns across `tools/`, `src/`, `notebooks/` | Use of `rank(pct=True)`, `nlargest`, `StandardScaler.fit(test)`, network/socket calls, pickle/joblib load |
| **`check_batch_invariance.py`** | `tp_full[keep] == tp_sub` when 20 random rows are dropped from test | Any token's `tp` changes when neighboring tokens are omitted (`F-08` violation) |
| **`two_window_gate.py`** | `total > 0` & `ex_best1 >= 0` on BOTH 37f primary and 21f disjoint OOS; realized precision $\ge$ cold breakeven; $\ge 66\%$ positive seeds | Sign flip between windows, `ex_best1 < 0`, precision below break-even, seed collapse |
| **`promotion_gate.py`** | Total > 0, ex-best-1 $\ge 0$, green active days $\ge 1/3$, active days $\ge 5$, worst fold $\ge$ -takes, takes $\ge 30$, hits $\ge 5$, OOS total > 0 | Total $\le 0$, negative ex-best-1, worst day loss > takes, insufficient takes/hits, OOS failure |
| **`check_kernel_readiness.py`** | Byte-identical determinism across 2 independent runs; mint set match; runtime $\ll$ 1800s | Output discrepancy across runs, non-zero exit, runtime timeout |
| **`check_feature_invariance.py`** | Future deletion invariance; zero label columns; `failed == 0` curve filter; valid cache manifest | Changed features on past tokens when future tokens removed, label leakage, unverified cache |

---

### 4.2 Exact Step-by-Step Champion Promotion Checklist

When a newly verified candidate policy demonstrates verified score improvement ($\Delta \text{CV} \ge +2.0\text{ SOL}$) and passes all gates, follow this mandatory 7-phase checklist:

```
[ ] PHASE 1: CANDIDATE VERIFICATION & EVIDENCE GATING
    [ ] 1. Run dual-window walk-forward evaluation:
            uv run python tools/loop/merge_champion.py
    [ ] 2. Verify candidate clears:
            - Primary 37-fold CV PnL: strictly exceeds incumbent by >= +2.0 SOL
            - Disjoint 21-fold OOS PnL: strictly > 0.0 SOL (and ex-best1 >= 0.0)
            - Evidence count: takes >= 30, hits >= 5, active days >= 5
            - Precision: >= cold break-even (21.28% for tp=5, 14.9% for tp=7)
    [ ] 3. Inspect generated receipt: scratch/measured_policy.json (verdict: ADOPT_LEAP).

[ ] PHASE 2: CODEBASE SYNCHRONIZATION
    [ ] 4. Update modular policy in src/qaggle/policy.py:
            - Update ReputationPolicyConfig default values if applicable.
            - Ensure compute_reputation_score and apply_reputation_policy reflect all new logic.
    [ ] 5. Update standalone production kernel in notebooks/kernels/reputation_policy.py:
            - Update constants (quantiles, weights, thresholds, step-up values).
            - Ensure fallback try/except wrapper remains intact.
    [ ] 6. Synchronize published Jupyter Notebook:
            uv run python scratch/sync_kernel_to_notebook.py
    [ ] 7. Update Cell 0 markdown documentation in notebooks/published/reputation_policy_cascade.ipynb:
            - Reflect updated policy description, thresholds, and walk-forward evidence.

[ ] PHASE 3: SUBMISSION GENERATION & RUNTIME AUDIT
    [ ] 8. Run the production script locally to generate submission.csv:
            uv run python notebooks/kernels/reputation_policy.py
    [ ] 9. Verify wall-clock execution time is under 60 seconds (target: < 60s, hard cap: 3600s).
    [ ] 10. Copy and archive candidate submission to submissions/ directory:
            cp submission.csv submissions/submission_<candidate_name>_<date>.csv

[ ] PHASE 4: REPOSITORY VERIFICATION GATES
    [ ] 11. Run submission schema and freshness check:
            uv run python tools/checks/check_submission.py --file submission.csv --strict-freshness
    [ ] 12. Run pitfalls check across all python and notebook files:
            uv run python tools/checks/check_pitfalls.py --file submission.csv
    [ ] 13. Run batch invariance test:
            uv run python tools/checks/check_batch_invariance.py
    [ ] 14. Run the comprehensive test suite:
            uv run pytest

[ ] PHASE 5: CHAMPION ARTIFACT PROMOTION
    [ ] 15. Update CHAMPION.json:
            - Update `label`, `cv_score`, `oos_score`, `cv_detail`, `oos_detail`, `verified`, `promoted`.
            - Set `previous_champion` to the former champion metadata.
            - Update `files` list with the new archived submission.
    [ ] 16. Run main.py to validate CHAMPION.json and write the manifest:
            uv run python main.py
    [ ] 17. Verify scratch/champion_manifest.json is updated and matches CHAMPION.json.

[ ] PHASE 6: KAGGLE & TELEGRAM BOT DEPLOYMENT
    [ ] 18. Push updated kernel to Kaggle:
            kaggle kernels push -p notebooks/published/
    [ ] 19. Upload notebooks/published/reputation_policy_cascade.ipynb to Telegram bot:
            Send file to @pumpfun_competition_bot.
    [ ] 20. Confirm bot static checks and trial run pass.
    [ ] 21. Pin the new version:
            Send `/use v<N>` (e.g. `/use v8`) to @pumpfun_competition_bot.
    [ ] 22. Record assigned submission reference and bot version in CHAMPION.json.

[ ] PHASE 7: EXPERIMENT LOGGING & STATE DOCUMENTATION
    [ ] 23. Log the experiment in docs/status/EXPERIMENTS.md with hypothesis, metrics, and gate results.
    [ ] 24. Update docs/status/CURRENT_STATE.md with new champion scores and revision entry.
    [ ] 25. Create final goal report in reports/goals/YYYY-MM-DD_<descriptive-slug>.md.
```

---

## 5. Verification Method

To independently verify all findings and gate mechanisms reported above, execute the following commands in the repository root:

```bash
# 1. Verify all unit tests for policy, gates, and kernel readiness
uv run pytest tests/test_kernel_readiness.py tests/test_policy_and_gates.py tests/test_integrity.py tests/test_validation.py -v

# 2. Verify submission schema on active submission
uv run python tools/checks/check_submission.py --file submission.csv

# 3. Verify pitfall scan on submission and codebase
uv run python tools/checks/check_pitfalls.py --file submission.csv

# 4. Verify one-token-one-decision batch invariance
uv run python tools/checks/check_batch_invariance.py

# 5. Verify champion manifest generation and synchronization
uv run python main.py

# 6. Verify kernel-to-notebook byte-identical synchronization
uv run python scratch/sync_kernel_to_notebook.py
```

### Invalidation Conditions
- Any failure in `check_batch_invariance.py` invalidates the policy as a violation of competition rule 4 (`F-08`).
- Any presence of banned keywords in `check_pitfalls.py` invalidates the codebase.
- Any discrepancy between `CHAMPION.json` and `main.py` validation causes `main.py` to exit code 1.
- Any discrepancy between `notebooks/kernels/reputation_policy.py` and `notebooks/published/reputation_policy_cascade.ipynb` invalidates the bot deployment pipeline.
