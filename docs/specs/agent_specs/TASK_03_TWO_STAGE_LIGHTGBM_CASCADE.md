# Task 03: 5-Seed Two-Stage LightGBM Cascade & Out-of-Time Thresholding (Small/Medium Model Spec)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.mdCURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


## Target Files
1. `src/qaggle/metric.py` (Add `pnl_vectorized`)
2. `tools/eval/cascade_model.py` (New module for 5-seed cascade + out-of-time calibration)

---

## 1. ELI25 ("Explain Like I'm 25"): Why a 5-Seed Two-Stage Cascade Wins

1. **Why Single-Stage Binary Classification Fails:**
   - Only `~6.5%` of tokens reach `max_x >= 5.0`, while `~70%` of tokens immediately bleed out after migration (`max_x < 1.5`).
   - If you set `scale_pos_weight = auto` in LightGBM, the model predicts high probabilities on hundreds of tokens per day, dropping precision to `~6%` (far below the `21.3%` break-even hurdle at `tp = 5`) and losing `-21,000` PnL (`AGENTS.md`).
2. **How the Two-Stage Survival Cascade Works:**
   - **Stage 1 (Anti-Rug Survival Filter):** Predicts $P_{\text{alive}}(x) = P(\max_x \ge 1.5 \mid x)$ on all training tokens.
   - **Stage 2 (Conditional Runner Filter):** Trained *only* on surviving tokens ($\max_x \ge 1.5$) to predict $P_{\text{hit}}(x) = P(\max_x \ge K \mid \max_x \ge 1.5, x)$.
   - **Composite Score:** $S(x) = P_{\text{alive}}(x) \times P_{\text{hit}}(x)$.
3. **Why 5-Seed Averaging & Stage-1 Caching Are Mandatory (`AGENTS.md`):**
   - Single-seed LightGBM has a ~13 PnL point spread across random seeds (`42`, `7`, `123`). Averaging across 5 seeds (`SEEDS = (0, 1, 2, 3, 4)`) stabilizes the score ranking.
   - Stage 1 ($P(\max_x \ge 1.5)$) does **not** depend on the candidate `tp` level $K$, so computing Stage 1 once per fold makes sweeping $K \in \{4, 5, 6, 8\}$ $2\times$ faster!

```mermaid
flowchart LR
    X["Token Feature Vector x_i"] --> S1["Stage 1 (5-Seed LGBM)\nTrained on All Resolved Tokens\nP_alive = P(max_x >= 1.5 | x_i)"]
    X --> S2["Stage 2 (5-Seed LGBM)\nTrained ONLY on Survivors (max_x >= 1.5)\nP_hit = P(max_x >= K | max_x >= 1.5, x_i)"]
    S1 & S2 --> Mult["Composite Survival Score\nS(x_i) = P_alive * P_hit"]
    Mult --> Cal["Out-of-Time Threshold tau*\nSelected on Last 5 Resolved Train Days\n(With Risk-Adjusted Guard)"]
    Cal --> Dec{"S(x_i) >= tau*?"}
    Dec -->|"Yes"| Buy["tp = K"]
    Dec -->|"No"| Skip["tp = 0"]
```

---

## 2. Surgical Instructions for Small/Medium Model

### Step 1: Add `pnl_vectorized` to `src/qaggle/metric.py`

Append a fast NumPy vectorized PnL helper to `src/qaggle/metric.py` (preserving existing `pnl_single`, `pnl_sum`, and `selftest`):

```python
import numpy as np

def pnl_vectorized(
    tp: np.ndarray | list[float],
    max_x: np.ndarray | list[float],
    final_x: np.ndarray | list[float],
    cost: float = FEE,
) -> np.ndarray:
    tp_arr = np.asarray(tp, dtype=np.float64)
    mx_arr = np.asarray(max_x, dtype=np.float64)
    fx_arr = np.asarray(final_x, dtype=np.float64)
    hit = (mx_arr >= tp_arr) & (tp_arr > 0)
    held = np.maximum(fx_arr - 1.0 - cost, LOSS_FLOOR)
    return np.where(tp_arr <= 0, 0.0, np.where(hit, tp_arr - 1.0 - cost, held))
```

### Step 2: Implement `tools/eval/cascade_model.py`

Create `tools/eval/cascade_model.py` implementing the 5-seed two-stage cascade with out-of-time threshold calibration (never touching test quantiles or `scale_pos_weight`):

```python
"""5-Seed Two-Stage LightGBM Cascade Model with Out-of-Time Threshold Calibration.

Rules enforced:
- NO scale_pos_weight!
- 5-seed ensemble averaging to suppress seed variance.
- Stage-1 (alive: max_x >= 1.5) fitted once and reusable across target levels K.
- Threshold tau selected strictly on trailing resolved validation fold.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightgbm as lgb
import numpy as np

from qaggle.metric import pnl_vectorized

SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
KILL_BARRIER: float = 1.5

LGB_STAGE1_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "n_estimators": 350,
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
    "verbose": -1,
    "n_jobs": 4,
}

LGB_STAGE2_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "n_estimators": 300,
    "learning_rate": 0.035,
    "num_leaves": 15,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 8.0,
    "verbose": -1,
    "n_jobs": 4,
}


def fit_stage1(X_train: np.ndarray, max_x_train: np.ndarray, seeds: tuple[int, ...] = SEEDS) -> list[lgb.LGBMClassifier]:
    y_alive = (np.asarray(max_x_train) >= KILL_BARRIER).astype(np.int32)
    models = []
    for s in seeds:
        m = lgb.LGBMClassifier(random_state=s, **LGB_STAGE1_PARAMS)
        m.fit(X_train, y_alive)
        models.append(m)
    return models


def fit_stage2(
    X_train: np.ndarray,
    max_x_train: np.ndarray,
    target_tp: float = 5.0,
    seeds: tuple[int, ...] = SEEDS,
) -> list[lgb.LGBMClassifier]:
    mx = np.asarray(max_x_train)
    alive_mask = mx >= KILL_BARRIER
    if alive_mask.sum() < 100:
        alive_mask = np.ones(len(mx), dtype=bool)
    X_sub = X_train[alive_mask]
    y_hit = (mx[alive_mask] >= target_tp).astype(np.int32)
    models = []
    for s in seeds:
        m = lgb.LGBMClassifier(random_state=s, **LGB_STAGE2_PARAMS)
        m.fit(X_sub, y_hit)
        models.append(m)
    return models


def predict_cascade_scores(
    stage1_models: list[lgb.LGBMClassifier],
    stage2_models: list[lgb.LGBMClassifier],
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_score, std_score_across_seeds) for epistemic uncertainty gating."""
    per_seed = []
    for m1, m2 in zip(stage1_models, stage2_models):
        p1 = m1.predict_proba(X)[:, 1]
        p2 = m2.predict_proba(X)[:, 1]
        per_seed.append(p1 * p2)
    arr = np.stack(per_seed, axis=0)
    return arr.mean(axis=0), arr.std(axis=0)


def train_and_calibrate_cascade(
    X_train: np.ndarray,
    max_x_train: np.ndarray,
    final_x_train: np.ndarray,
    X_val: np.ndarray,
    max_x_val: np.ndarray,
    final_x_val: np.ndarray,
    target_tp: float = 5.0,
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[list[lgb.LGBMClassifier], list[lgb.LGBMClassifier], float, float]:
    """Fit 5-seed cascade on train and calibrate scalar threshold on val fold."""
    m1_list = fit_stage1(X_train, max_x_train, seeds=seeds)
    m2_list = fit_stage2(X_train, max_x_train, target_tp=target_tp, seeds=seeds)

    score_val, std_val = predict_cascade_scores(m1_list, m2_list, X_val)
    lcb_val = score_val - 0.25 * std_val

    q_thrs = [float(np.quantile(lcb_val, 1.0 - q / 100.0)) for q in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)]
    grid_thrs = np.linspace(0.12, 0.45, 34).tolist()
    candidates = sorted(set(q_thrs + grid_thrs))

    best_thr = float(np.quantile(lcb_val, 0.99))
    best_pnl = -1e9
    for thr in candidates:
        takes = lcb_val >= thr
        n_takes = int(takes.sum())
        if n_takes < 3:
            continue
        tp_vec = np.where(takes, target_tp, 0.0)
        pnl_val = float(pnl_vectorized(tp_vec, max_x_val, final_x_val).sum())
        if pnl_val > best_pnl:
            best_pnl = pnl_val
            best_thr = float(thr)

    return m1_list, m2_list, best_thr, best_pnl
```

---

## 3. Verification & Acceptance Criteria

Run the self-test and pitfall checker:

```bash
uv run python -c "
import numpy as np
from qaggle.metric import pnl_vectorized
from tools.eval.cascade_model import train_and_calibrate_cascade, predict_cascade_scores

rng = np.random.default_rng(42)
X_tr = rng.normal(size=(600, 10)).astype(np.float32)
mx_tr = np.where(X_tr[:, 0] > 1.0, 6.0, 0.8)
fx_tr = np.where(X_tr[:, 0] > 1.0, 4.0, 0.2)

X_va = rng.normal(size=(200, 10)).astype(np.float32)
mx_va = np.where(X_va[:, 0] > 1.0, 6.0, 0.8)
fx_va = np.where(X_va[:, 0] > 1.0, 4.0, 0.2)

m1, m2, thr, val_pnl = train_and_calibrate_cascade(X_tr, mx_tr, fx_tr, X_va, mx_va, fx_va, seeds=(0, 1))
s_full, _ = predict_cascade_scores(m1, m2, X_va[:10])
s_single, _ = predict_cascade_scores(m1, m2, X_va[:1])
assert np.allclose(s_full[0], s_single[0], atol=1e-12), 'Batch invariance violated!'
print(f'Cascade test PASSED! thr={thr:.4f} val_pnl={val_pnl:.2f}')
"
```

```bash
uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
```
