# Comprehensive Validation Infrastructure, Promotion Gates, and Invariant Verification Survey

## 1. Observation

### 1.1 Core PnL Metric Definition and Invariants
- **File**: `src/qaggle/metric.py` (called via `tools/eval/metric.py`):
  - Line 18–21:
    ```python
    FEE = 0.3
    LOSS_FLOOR = -1.0
    TP_MIN = 3.0
    TP_MAX = 100.0
    ```
  - Lines 24–31 (`pnl_single`):
    - `tp == 0` yields `0.0` (costless skip).
    - If `tp != 0`, requires `3.0 <= tp <= 100.0` (raises `ValueError` otherwise).
    - If sustained `max_x >= tp`: `pnl = tp - 1.0 - 0.3`.
    - If `max_x < tp`: `pnl = max(final_x - 1.0 - 0.3, -1.0)`.
  - Self-test (`selftest()` lines 60–67): Verified passing via `tools/eval/metric.py --selftest`.

### 1.2 Champion Tracking and Manifest Generation
- **Files**: `main.py`, `src/qaggle/champion.py`, `CHAMPION.json`:
  - `main.py` executes `load_champion()` and `check_champion()`.
  - `src/qaggle/champion.py` checks that:
    1. Source file exists at `repo_root() / champ["source"]`.
    2. If `.ipynb`: parsed as valid JSON with at least one code cell (`len(code_cells) > 0`).
    3. If `.py`: contains `def main(`.
    4. If CSV: passes `validate_submission_file(source_path)`.
  - On success, `main.py` writes formatted JSON manifest to `scratch/champion_manifest.json` and exits 0.

### 1.3 Promotion Gate (`tools/checks/promotion_gate.py`)
- **File**: `tools/checks/promotion_gate.py` (lines 45–80):
  - Cold-day break-even precision table (`COLD_BREAKEVEN` line 45):
    - `tp = 3.0`: 0.370 (37.0%)
    - `tp = 4.0`: 0.270 (27.0%)
    - `tp = 5.0`: 0.213 (21.3%)
    - `tp = 7.0`: 0.149 (14.9%)
    - `tp = 10.0`: 0.103 (10.3%)
    - `tp = 15.0`: 0.068 (6.8%)
  - Pass/Fail Criteria (`check(row, oos)` lines 48–80):
    1. **Cold Break-even**: `prec_frac >= COLD_BREAKEVEN[tp]`. Realised precision must clear the cold bar so edge does not depend on shallow misses.
    2. **Total PnL**: `row.total > 0`.
    3. **Robustness / Outlier Guard (F-04)**: `row.ex_best1 >= 0` (PnL excluding the single best day must be non-negative).
    4. **Active Green Days**: `green_active >= active_days / 3` (at least 1/3 of active trading days must be profitable).
    5. **Active Day Count**: `active_days >= 5` (avoids trivial zero-trade or single-lucky-day policies).
    6. **Worst Fold Bound**: `row.worst >= -abs(worst_day_takes)` (worst day cannot lose more than its total capital stake).
    7. **Sample Size Takes**: `row.takes >= 30`.
    8. **Sample Size Hits**: `row.hits >= 5`.
    9. **Out-of-Sample (OOS) Replication**: `oos` is strictly required (`oos is not None`), `oos.total > 0`, and `oos.ex_best1 >= 0`.

### 1.4 Two-Window Gate (`tools/checks/two_window_gate.py`)
- **File**: `tools/checks/two_window_gate.py` (lines 34–89):
  - Pass/Fail Criteria (`check_two_windows_summary`):
    1. **Dual Total PnL**: `rec_total > 0.0` AND `ear_total > 0.0`.
    2. **Sign Flip Guard (F-28)**: `(rec_total > 0.0) == (ear_total > 0.0)`. Flipping signs between adjacent/disjoint windows triggers an immediate hard reject.
    3. **Dual Ex-Best-1**: `recent["ex_best1"] >= 0.0` AND `earlier["ex_best1"] >= 0.0`.
    4. **Dual Precision Cold Bar**: Precision on both `recent` and `earlier` must meet or exceed `COLD_BREAKEVEN[tp]`.
    5. **Seed Consistency**: If multi-seed results are present (`per_seed_totals` or `total_by_seed`), `pos_frac = (arr > 0.0).mean() >= min_positive_seed_fraction` (default `0.66`, i.e., at least 66% of seeds must have positive total PnL).
  - Can accept input as paired CSVs (`--recent` and `--earlier`) or paired JSON files (`--recent-json` and `--earlier-json`).

### 1.5 Submission Verification & Invariant Checkers
- **Submission Validation (`tools/checks/check_submission.py` & `src/qaggle/package.py`)**:
  - Validates `path.is_file()`.
  - Header must be exactly `['mint', 'tp']`.
  - Row count must exactly match `sample_submission.csv`.
  - Mint set must match `sample_submission.csv` exactly (no duplicates, no missing mints, no extra mints).
  - Every `tp` value must be numeric, not NaN, and satisfy `tp == 0 or (3.0 <= tp <= 100.0)`.
  - **Freshness Check (`check_data_freshness` in `src/qaggle/package.py:30-55`)**:
    - Compares `mtime` of `test.csv` and `sample_submission.csv` against the newest `day_*_all_swaps.parquet`.
    - If rotating CSVs are older than the newest tape, issues `STALE DATA WARNING` (or fails with `--strict-freshness`).
- **Pitfall Checker (`tools/checks/check_pitfalls.py`)**:
  - Scans all `.py` and `.ipynb` files in `tools/`, `src/`, `notebooks/` against `BANNED_PATTERNS`:
    - `rank\s*\(\s*pct`: Test-set rank/quantile (one-token-one-decision violation).
    - `nlargest\s*\(\s*\d+`: Best-N-per-day selection.
    - `StandardScaler.*fit.*test|fit.*test.*transform`: Test-fitted scaling / leakage.
    - `requests\.get|urllib\.request|socket\.|explorer|rpc`: Internet or on-chain lookups.
    - `pickle\.load|torch\.load.*\.pt|joblib\.load`: External pre-trained weights.
    - `base64\.b64decode`: Embedded blobs.
- **Batch Invariance Audit (`tools/checks/check_batch_invariance.py`)**:
  - Enforces the mechanical one-token-one-decision audit (`F-08`).
  - Refits decision cascade on training data.
  - Scores the full test set (`tp_full`).
  - Drops 20 random tokens and re-scores the remaining subset (`tp_sub`).
  - Requires `np.array_equal(tp_full[keep], tp_sub)`. If even 1 surviving token changes its decision, it returns 1 (FAIL).

### 1.6 Canonical Fold Windows & Walk-Forward Protocol
- **Canonical Windows (`src/qaggle/windows.py`)**:
  - `PRIMARY_FOLDS = 37`
  - `DISJOINT_FOLDS = 21`
  - Formula:
    ```python
    ordered = sorted(days)
    primary = ordered[-37:]
    disjoint = ordered[-58:-37]
    ```
  - Total needed: 58 labeled days.
  - Historical dates (from `tools/eval/wf_research.py:44-48`):
    - Current primary 37-fold window: `2026-09-21` to `2026-10-27`.
    - Disjoint 21-fold holdout window: `2026-08-30` to `2026-09-19`.
    - Gap / Prior day: `2026-09-20` (prior window: `2026-09-20` to `2026-10-26`).
- **Causal Walk-Forward Evaluation Rules (`src/qaggle/policy.py`, `tools/eval/wf_repcut.py`)**:
  - Trailing training window: 30 days (`day_start - 30 * 86400`).
  - Embargo: 2 hours (`cutoff = day_start - 7200`). Only tokens with `mt <= cutoff` are included in training.
  - Labeled tokens only (`is_test == 0` and finite `max_x`).
  - Thresholds derived strictly from training tokens (or a trailing 5-day calibration slice inside the training window). Never derived from evaluation-day distributions.

### 1.7 Dataset Storage, Loading, and Deduplication
- **Raw Data (`data/competition/`)**:
  - Small CSVs: `sample_submission.csv` (16KB), `test.csv` (19KB), `train.csv` (1.4MB), `train_archive.csv` (2.2MB), `ranking_history.csv` (131KB).
  - Creation & Migration CSVs: `pumpfun_token_creation.csv` (31.4MB), `pfamm_migrations.csv` (31.3MB).
  - Day tape parquets: `day_YYYY-MM-DD_pumpfun_all_swaps.parquet` and `day_YYYY-MM-DD_pumpswap_all_swaps.parquet` (60MB–240MB each) covering `2026-08-21` through `2026-11-04`.
  - Guard: `tools/datasets/data_guard.py` enforces raw files under `data/competition/` are strictly read-only.
- **Processed Parquets (`data/processed/`)**:
  - Base features: `train.parquet`, `train_archive.parquet`, `test.parquet`.
  - Feature caches: `fast_dataset_*.parquet`, `full_dataset_*.parquet`.
  - Reputation frames: `rep_clean.parquet` (2.4MB), `rep_clean_30dhist.parquet` (2.4MB).
  - Daily wallet rosters: `roster_YYYY-MM-DD.parquet` (3MB–13MB each).
- **Critical Deduplication Requirement (`src/qaggle/dataset.py:25-40`)**:
  - Curve and AMM feature builders emit a row per tape appearance, resulting in identical `(mint, mt)` appearing up to twice.
  - Failing to deduplicate inflates token counts and PnL by ~2x and allows models to select the luckier record.
  - Mandatory function: `qaggle.dataset.load_dataset(dedupe=True)` executes:
    `df = df.unique(subset=["mint", "mt"], keep="first", maintain_order=True)`.
- **Environment & Path Isolation (`src/qaggle/repo.py`)**:
  - Honors `QAGGLE_DATA_ROOT` so git worktrees can access datasets without dangerous symlinks (`symlinks + git worktree remove --force` previously wiped shared data).

---

## 2. Logic Chain

1. **Evaluation & Invariant Soundness**:
   - The competition metric awards `tp - 1.3` on hits and `max(final_x - 1.3, -1.0)` on misses. At `tp = 5`, a miss incurs up to `-1.0` while a hit yields `+3.7`. Breakeven precision requires $p \times 3.7 - (1 - p) \times 1.0 \ge 0 \implies p \ge 1.0 / 4.7 \approx 21.28\%$.
   - `COLD_BREAKEVEN` in `promotion_gate.py` precisely encodes this mathematical requirement (`0.213` for `tp=5`).
   - The pitfall checks (`check_pitfalls.py`) and batch-invariance test (`check_batch_invariance.py`) mechanically enforce competition section 4: decisions must be independent and causal, with no rank-in-test, test-quantile, or cross-token interference.

2. **Dual-Window Gate as the Ultimate Defense Against Regime Overfit**:
   - Historical experiments documented in `FAILURE_ATLAS.md` (e.g. `F-22`, `F-28`) demonstrated that models fitting the recent bull/normal regime frequently collapsed when run on the earlier bear-market window (`2026-08-30` to `2026-09-19`), e.g., dropping from `+31.86` to `-31.29`.
   - `two_window_gate.py` prevents this by requiring that any promoted candidate be strictly positive on BOTH the 37-fold primary window (`[-37:]`) and the disjoint 21-fold earlier window (`[-58:-37]`).
   - Requiring `ex_best1 >= 0` on both windows guarantees that no single lucky day or outlier pump carries the performance.

3. **Walk-Forward Execution Discipline**:
   - Evaluators must construct folds using `src/qaggle/windows.py::primary_and_disjoint_days` on labeled days only (`is_test == 0` and finite `max_x`). Including unlabeled test days (such as `2026-10-28`) shifts the index and distorts validation scores (`F-27`).
   - Strict 2-hour embargo (`mt <= day_start - 7200`) ensures tokens resolving within the 1-hour post-migration window do not leak into evaluation.

---

## 3. Caveats

1. **Pre-requisite Data Files**: Running walk-forward evaluations requires the deduplicated feature cache (`fast_dataset_*.parquet` or `full_dataset_*.parquet`) and reputation parquets (`rep_clean_30dhist.parquet`). If missing, they must be built via `tools/eval/wf_fast.py --rebuild-features` or `tools/datasets/rebuild_research_frame.py`.
2. **Execution Runtime**: Running full 37-fold + 21-fold walk-forward evaluations on raw feature sets with multiple seeds can take 15–45 minutes. Quick checks should use pre-computed aggregates or targeted single-seed sweeps.
3. **Data Freshness Dependency**: Whenever the daily competition data rotates, `sample_submission.csv` and `test.csv` must be updated alongside new daily tapes to prevent `check_submission.py` or Kaggle submission errors (`SubmissionStatus.ERROR: N rows but M expected`).

---

## 4. Conclusion

The repository's validation infrastructure is structured with multiple layers of defense:
- **Level 1 (Submission & Invariants)**: `check_submission.py` ensures perfect schema/mint match and freshness; `check_pitfalls.py` blocks future leakage, internet calls, and test-scaling; `check_batch_invariance.py` verifies one-token-one-decision.
- **Level 2 (Single-Window Gate)**: `promotion_gate.py` enforces positive PnL, `ex_best1 >= 0`, green day fraction $\ge 1/3$, sample size thresholds ($\ge 30$ takes, $\ge 5$ hits), worst day loss bound, and cold-day break-even precision.
- **Level 3 (Two-Window & Multi-Seed Gate)**: `two_window_gate.py` enforces sign consistency across the primary 37-fold window (`[-37:]`) and the disjoint 21-fold holdout window (`[-58:-37]`), verifying robustness across bull and bear market regimes.
- **Level 4 (Champion Tracking)**: `main.py` validates the champion entry against `CHAMPION.json` and produces `scratch/champion_manifest.json`.

---

## 5. Verification Method

### 5.1 Verification Commands for Invariant Checks and Gates
To independently verify all tools and criteria, run the following commands:

```bash
# 1. Verify metric implementation and selftest
uv run python tools/eval/metric.py --selftest

# 2. Verify champion manifest generation
uv run python main.py

# 3. Verify batch invariance (one-token-one-decision audit)
uv run python tools/checks/check_batch_invariance.py

# 4. Verify pitfall checks across the codebase
uv run python tools/checks/check_pitfalls.py --file CHAMPION.json

# 5. Verify sample submission formatting and freshness
uv run python tools/checks/check_submission.py --file data/competition/sample_submission.csv
```

### 5.2 Exact CLI Commands for Walk-Forward Evaluation

#### A. Running Walk-Forward via `wf_repcut.py` (Single or Composite Score Cut)
```bash
# Primary 37-fold window (2026-09-21 to 2026-10-27):
uv run python tools/eval/wf_repcut.py \
  --source fresh30 \
  --score "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5" \
  --max-bundled-buys 2.0 \
  --fold-range=-37: \
  --out-prefix scratch/wf_repcut_primary

# Disjoint 21-fold holdout window (2026-08-30 to 2026-09-19):
uv run python tools/eval/wf_repcut.py \
  --source fresh30 \
  --score "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5" \
  --max-bundled-buys 2.0 \
  --fold-range=-58:-37 \
  --out-prefix scratch/wf_repcut_disjoint

# Evaluate through Two-Window Gate:
uv run python tools/checks/two_window_gate.py \
  --recent scratch/wf_repcut_primary_agg.csv \
  --earlier scratch/wf_repcut_disjoint_agg.csv

# Evaluate through Promotion Gate:
uv run python tools/checks/promotion_gate.py \
  --results scratch/wf_repcut_primary_agg.csv \
  --oos scratch/wf_repcut_disjoint_agg.csv
```

#### B. Running Walk-Forward via `wf_stage2.py` (Two-Stage Cascade)
```bash
# Primary 37-fold window:
uv run python tools/eval/wf_stage2.py \
  --fold-range=-37: \
  --presets rep75_bundle \
  --out-prefix wf_stage2_primary

# Disjoint 21-fold holdout window:
uv run python tools/eval/wf_stage2.py \
  --fold-range=-58:-37 \
  --presets rep75_bundle \
  --out-prefix wf_stage2_disjoint

# Verify via Two-Window Gate:
uv run python tools/checks/two_window_gate.py \
  --recent scratch/wf_stage2_primary_agg.csv \
  --earlier scratch/wf_stage2_disjoint_agg.csv
```

#### C. Running the Component Assembler & Champion Verifier (`tools/loop/merge_champion.py`)
```bash
# Head-to-head evaluation against incumbent across primary and disjoint windows:
uv run python tools/loop/merge_champion.py

# To promote candidate if all gates pass and delta >= +2.0 SOL:
uv run python tools/loop/merge_champion.py --promote
```
