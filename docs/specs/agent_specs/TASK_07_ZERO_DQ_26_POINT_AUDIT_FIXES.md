# Task 07: 26-Point Failure Atlas Remediation (`F-20`, `F-23`, `F-25`, `is_test` Integrity) (Flash / Worker Model Spec)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.mdCURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


## Target Files
1. `tools/eval/wf_rep.py`
2. `tools/eval/wf_stage2.py`
3. `tools/eval/experiments/exp004_rep.py`
4. `tools/eval/wf_fast.py`
5. `tools/eval/full_pipeline.py`
6. `tools/eval/rep_sensitivity.py`
7. `src/qaggle/features.py`

---

## 0. Copy-Paste System Prompt for Flash / Fast Coding Models

```markdown
You are a fast, surgical Python / Polars / NumPy bug-fix agent executing **TASK_07** in the `memecoins-pump-or-dump` repository.
Follow these strict rules:
1. Only edit the listed Target Files (`tools/eval/wf_rep.py`, `tools/eval/wf_stage2.py`, `tools/eval/experiments/exp004_rep.py`, `tools/eval/wf_fast.py`, `tools/eval/full_pipeline.py`, `tools/eval/rep_sensitivity.py`, `src/qaggle/features.py`).
2. Fix the exact Failure Atlas defects (`F-20`, `F-23`, `F-25`, and `is_test` tagging) described below without altering unrelated logic.
3. Run the verification commands at the end of this spec and confirm zero errors.
```

---

## 1. ELI25 ("Explain Like I'm 25"): The 4 Silent Codebase Bugs

During the 26-point Master Prompt 4 audit (`docs/status/FAILURE_ATLAS.md`), four subtle codebase bugs were uncovered across evaluation and feature scripts:

1. **Bug A (`F-23`: Least-Squares "Platt" Scaling in Probability Space in `wf_rep.py` & `wf_stage2.py`):**
   - Fitting `np.linalg.lstsq(np.column_stack([z, 1]), y)` regresses binary $\{0, 1\}$ labels linearly in probability space and then feeds those slope/intercept coefficients into a nonlinear sigmoid `1 / (1 + exp(-(a*z + b)))`. Because the two spaces do not match, every calibrated probability collapses to $\sim 0.50$, destroying EV selection!
   - **Fix:** Wire `from qaggle.ev_engine import fit_platt` (which fits logistic log-loss via `L-BFGS-B` in logit space).
2. **Bug B (`F-25`: Silent All-Zero `rep_wshare_rate5` Column in `exp004_rep.py`):**
   - In `build_roster()`, creator rows are given a sentinel weight `w = 1e9` (`1,000,000,000` SOL). In `reputation_for_day()`, `share` was computed over all rows as `w / (w.sum().over("mint") + 1e-9)`. Because the creator's `1e9` weight dominates the denominator, every buyer's `share` became $\sim 10^{-8}$, which underflows to `0.0` in `float32` and makes `rep_wshare_rate5` all zeros across 38,828 tokens!
   - **Fix:** Normalize `share` strictly over non-creator buyers (`role != "creator"`).
3. **Bug C (`F-20`: Reverted Curve Swaps Leaking into Hawkes Potentials in `src/qaggle/features.py`):**
   - `_event_stream(pumpfun, pumpswap)` unioned `pumpfun` curve swaps without filtering `failed == 0`, allowing reverted transactions (`failed == 1`) to excite Hawkes buy/sell order-flow potentials.
   - **Fix:** Filter `pumpfun` in `_event_stream()` to `(pl.col("ts_rel") < 0) & (pl.col("failed") == 0)`.
4. **Bug D (`is_test` Flag Hardcoded to `0` on `test.csv` Rows in `wf_fast.py`, `full_pipeline.py`, & `rep_sensitivity.py`):**
   - All three scripts concatenated `labels` and `test` rows and then called `.with_columns(pl.lit(0).alias("is_test"))`, marking test tokens as training rows.
   - **Fix:** Tag `labels` rows with `is_test = 0` and `test` rows with `is_test = 1` prior to concatenation.

---

## 2. Surgical Step-by-Step Fixes for Flash Models

### Step 1: Fix `F-23` in `tools/eval/wf_rep.py` and `tools/eval/wf_stage2.py`

In both `tools/eval/wf_rep.py` and `tools/eval/wf_stage2.py`, import `fit_platt` from `qaggle.ev_engine` and replace any `np.linalg.lstsq` `_platt` helper with:

```python
from qaggle.ev_engine import fit_platt


def _platt(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic log-loss Platt scaling (fixes F-23 probability-space lstsq bug)."""
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    return fit_platt(raw, y)
```

### Step 2: Fix `F-25` in `tools/eval/experiments/exp004_rep.py`

In `reputation_for_day()` inside `tools/eval/experiments/exp004_rep.py`, replace the `wall = wall.with_columns(...)` block so `share` is normalized strictly over non-creator buyers:

```python
    wall = r.join(agg, on="wallet", how="left")
    buyer_w = pl.when(pl.col("role") != "creator").then(pl.col("w")).otherwise(0.0)
    wall = wall.with_columns(
        pl.col("rate5").fill_null(prior[5]).alias("rate5f"),
        pl.col("rate3").fill_null(prior[3]).alias("rate3f"),
        pl.col("rate8").fill_null(prior[8]).alias("rate8f"),
        pl.col("mean_pay").fill_null(-0.5).alias("mean_payf"),
        (pl.col("hist_n").fill_null(0) >= 3).alias("known"),
        (buyer_w / (buyer_w.sum().over("mint") + 1e-9)).alias("share"),
    )
```

### Step 3: Fix `F-20` Hawkes Event Stream & Add Cross-Excitation / Physics Covariates in `src/qaggle/features.py`

1. In `_event_stream(pumpfun, pumpswap)` (`src/qaggle/features.py`), filter `pumpfun` to `ts_rel < 0` and `failed == 0`:
   ```python
   if pumpfun.height and {"mint", "ts_rel", "sol"} <= set(pumpfun.columns):
       pf_ok = pumpfun.filter(pl.col("ts_rel") < 0)
       if "failed" in pf_ok.columns:
           pf_ok = pf_ok.filter(pl.col("failed") == 0)
   ```
2. In `hawkes_feats(pumpfun, pumpswap)`, include `hawkes_whale_to_retail_excite` measuring fast-decay ($\beta = 0.15\text{ s}^{-1}$) whale buy excitation ($\text{sol} \ge 2.0$) preceding retail buys ($\text{sol} < 2.0$).
3. In `position_and_physics_feats(pumpfun, pumpswap)`, include `amm_fresh_capital_ratio`, `ballistic_arrival_ratio_5x`, and `quote_reserve_depletion_rate`.

### Step 4: Fix `is_test` Tagging in `tools/eval/wf_fast.py`, `tools/eval/full_pipeline.py`, and `tools/eval/rep_sensitivity.py`

Ensure training rows receive `pl.lit(0).alias("is_test")` and test rows receive `pl.lit(1).alias("is_test")` before `pl.concat([...])` in all three files.

---

## 3. Verification Commands for Flash Models

```bash
# Preferred (when uv is on PATH):
uv run pytest -q
uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
uv run python main.py
```

```bash
# Fallback (in sandboxes without uv on PATH):
PYTHONPATH=src python3 -m py_compile tools/eval/wf_rep.py tools/eval/wf_stage2.py tools/eval/experiments/exp004_rep.py tools/eval/wf_fast.py tools/eval/full_pipeline.py tools/eval/rep_sensitivity.py src/qaggle/features.py
PYTHONPATH=src python3 tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
PYTHONPATH=src python3 main.py
```
