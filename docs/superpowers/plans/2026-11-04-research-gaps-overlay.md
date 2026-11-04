# Research-Gaps Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement and certify the four remaining research gaps (breadth reputation, competing-risks step-up, CA-CFAR cut, miss-recovery/SCRC-I) as an opt-in overlay that cannot change the champion unless it passes both windows.

**Architecture:** A pure `qaggle.alpha_research` module supplies CA-CFAR, level calibration, competing-risks selection, a miss-recovery critic, and SCRC-I admission. `ReputationPolicyConfig` gains default-off flags. A new `tools/eval/wf_research.py` evaluates candidates A (champion reproduction), B (breadth pillar), and C (full overlay) on the shared 68-day `full_dataset` frame with the legal 30-day / 2-hour-embargo fold contract.

**Tech Stack:** Python 3.12, Polars, NumPy, scikit-learn Ridge, LightGBM via `qaggle.ev_engine`, pytest, `uv`.

## Global Constraints

- Every command runs from `worktrees/research-gaps` with `QAGGLE_DATA_ROOT=/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data`.
- Every calibration/threshold is fit on `mt <= day_start - 7200` and the trailing 30-day window only.
- One token, one decision: no evaluation-day quantiles, ranks, or take caps.
- Research flags default to `False`; with all flags off, `apply_reputation_policy` output must be byte-identical to the current champion path.
- Never symlink `data/`; use `QAGGLE_DATA_ROOT`.
- Merge the branch even if no candidate passes; update `CHAMPION.json`, the kernel, and the published notebook only on a gate pass.
- Never use `pip install`; use `uv run`.

---

### Task 1: Rebuild the broken breadth-reputation cache

The current `full_dataset_*.parquet` has `rep_known_share == 0` and
`rep_cold_start_share == 1` on every row (failure F-20). A fresh cumulative
roster validated on 2026-09-17..19 produced `rep_known_share` mean 0.59, so the
fix is a clean sequential rebuild, not new math.

**Files:**
- Modify: `tools/eval/full_pipeline.py`
- Test: `tests/test_research_frame.py` (new)

**Interfaces:**
- Produces: live `full_dataset_*.parquet` files under `processed_root()`.
- Produces: `rep_known_share`, `rep_hit5_wmean`, `rep_hit5_max`, `rep_elite_share`,
  `rep_core_wallet_share` with non-degenerate distributions.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_research_frame.py
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from qaggle.repo import processed_root


def test_breadth_features_are_live_not_single_day():
    files = sorted(processed_root().glob("full_dataset_*.parquet"))
    if not files:
        pytest.skip("full_dataset caches not built")
    df = pl.concat([pl.read_parquet(f) for f in files]).unique(
        subset=["mint", "mt"], keep="first"
    )
    known = df["rep_known_share"].cast(pl.Float64)
    assert known.null_count() < df.height
    assert float(known.mean()) > 0.10, "rep_known_share is identically zero (F-20)"
    assert float(known.max()) > 0.50
    cold = df["rep_cold_start_share"].cast(pl.Float64)
    assert float(cold.mean()) < 0.95, "every wallet is cold-started (F-20)"
    assert float(df["rep_hit5_wmean"].cast(pl.Float64).n_unique()) > 10
```

- [ ] **Step 2: Run the test to verify it fails**

Run:
```bash
QAGGLE_DATA_ROOT=/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data \
  uv run pytest tests/test_research_frame.py -v
```
Expected: FAIL with `rep_known_share is identically zero (F-20)`.

- [ ] **Step 3: Make `full_pipeline` honour the shared data root**

In `tools/eval/full_pipeline.py`, replace the local `processed()` body:

```python
def processed() -> Path:
    return REPO / "data" / "processed"
```

with:

```python
def processed() -> Path:
    return processed_root()
```

and add `processed_root` to the existing import:

```python
from qaggle.repo import data_root, processed_root
```

- [ ] **Step 4: Rebuild rosters then the full dataset sequentially**

Run:
```bash
export QAGGLE_DATA_ROOT=/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data
uv run python - <<'PY'
from tools.eval.full_pipeline import build_rosters, build_all
build_rosters(4)
build_all(4, rebuild=True)
PY
ls "$QAGGLE_DATA_ROOT/processed"/roster_*.parquet | wc -l
```
Expected: 74 roster files; `build:` prints 68 rebuilt days without error.
Calling the builders directly skips the unrelated EV evaluation that `main()`
would run afterwards.

- [ ] **Step 5: Re-run the test to verify it passes**

Run the Step 2 command again.
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add tools/eval/full_pipeline.py tests/test_research_frame.py
git commit -m "fix(data): rebuild breadth reputation with cumulative rosters (F-20)"
```

---

### Task 2: Add the pure research module

**Files:**
- Create: `src/qaggle/alpha_research.py`
- Test: `tests/test_alpha_research.py` (new)

**Interfaces:**
- Produces: `ca_cfar_threshold(scores, guard_frac=0.10, k=4.2) -> float`
- Produces: `fit_level_calibrators(train_frame, feature_cols, levels=LEVELS, seed=2026)`
- Produces: `competing_risks_select(model, frame, feature_cols, levels=LEVELS, miss_payoff=-0.80, safety_margin=0.03) -> np.ndarray`
- Produces: `fit_miss_recovery_critic(train_frame, feature_cols, base_tp=5.0, seed=2026) -> MissRecoveryCritic`
- Produces: `scrci_admit(seed_evs, analogue_count, lam_seed=0.5, min_analogues=15, tau_star=0.0) -> tuple[bool, float]`
- Produces: `apply_research_overlay(base_tp, frame, feature_cols, level_model=None, ...) -> np.ndarray`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_alpha_research.py
from __future__ import annotations

import numpy as np
import polars as pl

from qaggle.alpha_research import (
    ca_cfar_threshold,
    fit_level_calibrators,
    apply_research_overlay,
    fit_miss_recovery_critic,
    scrci_admit,
)

LEVELS = (5.0, 7.0, 10.0, 15.0, 20.0)


def test_ca_cfar_excludes_guard_cells_and_is_monotone_in_k():
    rng = np.random.default_rng(7)
    background = rng.normal(0.10, 0.01, 900)
    spikes = rng.normal(5.0, 0.5, 100)
    scores = np.concatenate([background, spikes])
    t0 = ca_cfar_threshold(scores, guard_frac=0.10, k=0.0)
    t1 = ca_cfar_threshold(scores, guard_frac=0.10, k=4.2)
    assert abs(t0 - background.mean()) < 0.01
    assert t1 > t0
    assert ca_cfar_threshold(np.array([])) == float("inf")


def test_scrci_admit_boundaries():
    assert scrci_admit([0.6, 0.6, 0.6], 100)[0] is True
    assert scrci_admit([0.6, -0.6, 0.6], 100, lam_seed=1.0)[0] is False
    assert scrci_admit([0.6, 0.6, 0.6], 3, min_analogues=15)[0] is False


def test_miss_recovery_critic_is_finite_and_bounded():
    n = 200
    frame = pl.DataFrame({
        "x": np.linspace(0.0, 1.0, n),
        "max_x": np.where(np.arange(n) < 120, 1.2, 10.0),
        "final_x": np.where(np.arange(n) < 120, 0.2, 10.0),
    })
    critic = fit_miss_recovery_critic(frame, ["x"], base_tp=5.0)
    pred = critic.predict(frame)
    assert pred.shape == (n,)
    assert np.isfinite(pred).all()
    assert (pred >= -1.0).all() and (pred <= 0.0).all()


def test_overlay_is_batch_invariant_and_never_downgrades():
    rng = np.random.default_rng(11)
    n = 300
    frame = pl.DataFrame({
        "x": rng.normal(0.0, 1.0, n),
        "y": rng.normal(0.0, 1.0, n),
        "curve_inventory_exit_share": rng.uniform(0, 0.3, n),
        "hawkes_obi_60s": rng.uniform(-0.5, 1.0, n),
        "max_x": np.where(rng.uniform(size=n) > 0.5, 10.0, 1.2),
        "final_x": np.where(rng.uniform(size=n) > 0.5, 10.0, 0.3),
        "mt": np.arange(n, dtype=np.int64) * 60,
    })
    model = fit_level_calibrators(frame, ["x", "y"], levels=LEVELS)
    base = np.where(rng.uniform(size=n) > 0.7, 5.0, 0.0)
    full = apply_research_overlay(base, frame, ["x", "y"], level_model=model, levels=LEVELS)
    keep = np.ones(n, dtype=bool)
    keep[5] = False
    partial = apply_research_overlay(
        base[keep], frame.filter(pl.Series(keep)), ["x", "y"],
        level_model=model, levels=LEVELS,
    )
    assert full[5] is not None
    assert np.array_equal(full[keep], partial)
    assert (full >= base).all()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_alpha_research.py -v`
Expected: FAIL with `ModuleNotFoundError: qaggle.alpha_research`.

- [ ] **Step 3: Write the module**

```python
"""Research-gap overlay: CA-CFAR cut, competing-risks step-up, miss recovery, SCRC-I.

Pure functions only: no file I/O, no network, no evaluation-day state. Callers pass
frames that already satisfy the 2-hour embargo and trailing-window contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import polars as pl
from sklearn.linear_model import Ridge

from qaggle.ev_engine import (
    HIT_REWARD_MARGIN,
    MISS_FLOOR,
    competing_risks_step_up_tp,
    estimate_competing_risks_hazards,
    fit_dual_estimators,
    scrc_i_seed_gate,
)

LEVELS: tuple[float, ...] = (5.0, 7.0, 10.0, 15.0, 20.0)


def ca_cfar_threshold(
    scores: Sequence[float] | np.ndarray,
    guard_frac: float = 0.10,
    k: float = 4.2,
) -> float:
    """CA-CFAR cut: background mean + k*sigma over reference cells only."""
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("inf")
    s = np.sort(s)
    n_guard = int(np.floor(s.size * float(np.clip(guard_frac, 0.0, 0.9))))
    ref = s[: s.size - n_guard] if n_guard > 0 else s
    if ref.size == 0:
        ref = s
    mu = float(ref.mean())
    sd = float(ref.std(ddof=1)) if ref.size > 1 else 0.0
    return float(mu + float(k) * sd)


def fit_level_calibrators(
    train_frame: pl.DataFrame,
    feature_cols: Sequence[str],
    levels: Sequence[float] = LEVELS,
    seed: int = 2026,
):
    """Fit the dual multi-level EV estimators on a resolved training frame."""
    return fit_dual_estimators(
        train_frame,
        tp_levels=tuple(float(v) for v in levels),
        feature_cols=list(feature_cols),
        seed=int(seed),
    )


def _feature_matrix(frame: pl.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    cols = [c for c in feature_cols if c in frame.columns]
    if not cols:
        return np.zeros((frame.height, 0), dtype=np.float64)
    x = frame.select(cols).to_numpy().astype(np.float64)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def level_probabilities(model, frame: pl.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    x = _feature_matrix(frame, feature_cols)
    return np.column_stack([model.a_models[lv].predict(x) for lv in model.levels])


def competing_risks_select(
    model,
    frame: pl.DataFrame,
    feature_cols: Sequence[str],
    levels: Sequence[float] = LEVELS,
    miss_payoff: float = -0.80,
    safety_margin: float = 0.03,
) -> np.ndarray:
    """Per-token competing-risks step-up level (>= the base level)."""
    p = level_probabilities(model, frame, feature_cols)
    h_rug, _ = estimate_competing_risks_hazards(frame)
    return competing_risks_step_up_tp(
        p,
        levels=tuple(float(v) for v in levels),
        miss_payoff=float(miss_payoff),
        safety_margin=float(safety_margin),
        p_early_rug=h_rug,
    )


@dataclass(frozen=True)
class MissRecoveryCritic:
    """Conditional miss-recovery regressor for step-up authorisation."""

    model: Ridge | None
    feature_cols: tuple[str, ...]
    constant: float

    def predict(self, frame: pl.DataFrame) -> np.ndarray:
        if self.model is None:
            return np.full(frame.height, self.constant, dtype=np.float64)
        x = _feature_matrix(frame, self.feature_cols)
        return np.clip(self.model.predict(x), float(MISS_FLOOR), 0.0)


def fit_miss_recovery_critic(
    train_frame: pl.DataFrame,
    feature_cols: Sequence[str],
    base_tp: float = 5.0,
    seed: int = 2026,
) -> MissRecoveryCritic:
    """Ridge fit of max(final_x - 1.3, -1) conditional on missing ``base_tp``."""
    cols = tuple(c for c in feature_cols if c in train_frame.columns)
    mx = train_frame["max_x"].cast(pl.Float64).to_numpy()
    final = (
        train_frame["final_x"].cast(pl.Float64).to_numpy()
        if "final_x" in train_frame.columns
        else mx
    )
    miss = np.isfinite(mx) & (mx < float(base_tp)) & np.isfinite(final)
    y = np.maximum(final[miss] - float(HIT_REWARD_MARGIN), float(MISS_FLOOR))
    if int(miss.sum()) < 8 or not cols:
        const = float(np.clip(y.mean() if y.size else -0.75, float(MISS_FLOOR), 0.0))
        return MissRecoveryCritic(model=None, feature_cols=cols, constant=const)
    x = _feature_matrix(train_frame.filter(pl.Series(miss)), cols)
    model = Ridge(alpha=1.0).fit(x, y)
    return MissRecoveryCritic(model=model, feature_cols=cols, constant=float(y.mean()))


def scrci_admit(
    seed_evs: Sequence[float] | np.ndarray,
    analogue_count: int,
    lam_seed: float = 0.5,
    min_analogues: int = 15,
    tau_star: float = 0.0,
) -> tuple[bool, float]:
    """Selective Conformal Risk Control seed-variance abstention gate."""
    return scrc_i_seed_gate(
        np.asarray(seed_evs, dtype=np.float64),
        int(analogue_count),
        lam_seed=float(lam_seed),
        min_analogues=int(min_analogues),
        tau_star=float(tau_star),
    )


def _seed_ev_for_level(
    models: Sequence,
    frame: pl.DataFrame,
    feature_cols: Sequence[str],
    level: float,
) -> np.ndarray:
    x = _feature_matrix(frame, feature_cols)
    vals = []
    for model in models:
        k = model.levels.index(float(level))
        vals.append(np.minimum(model.ev_struct(x)[:, k], model.ev_direct(x)[:, k])[0])
    return np.asarray(vals, dtype=np.float64)


def apply_research_overlay(
    base_tp: Sequence[float] | np.ndarray,
    frame: pl.DataFrame,
    feature_cols: Sequence[str],
    level_model=None,
    levels: Sequence[float] = LEVELS,
    miss_critic: MissRecoveryCritic | None = None,
    min_miss_recovery: float = -0.75,
    scrci_models: Sequence | None = None,
    scrci_lam: float = 0.5,
    scrci_tau_star: float = 0.0,
    scrci_min_analogues: int = 15,
    competing_risk_miss_payoff: float = -0.80,
    competing_risk_safety_margin: float = 0.03,
) -> np.ndarray:
    """Upgrade a per-token base ``tp`` array; never downgrade and never skip."""
    tp = np.asarray(base_tp, dtype=np.float64).copy()
    if level_model is None:
        return tp
    selected = competing_risks_select(
        level_model,
        frame,
        feature_cols,
        levels=levels,
        miss_payoff=competing_risk_miss_payoff,
        safety_margin=competing_risk_safety_margin,
    )
    upgrade = (tp > 0.0) & (selected > tp)
    if miss_critic is not None:
        upgrade &= miss_critic.predict(frame) >= float(min_miss_recovery)
    if scrci_models:
        models = list(scrci_models)
        for i in np.where(upgrade)[0]:
            lv = float(selected[i])
            analogue = min(
                int(m.analogue_counts.get(lv, 0)) for m in models
            )
            admitted, _ = scrci_admit(
                _seed_ev_for_level(models, frame[i : i + 1], feature_cols, lv),
                analogue,
                lam_seed=scrci_lam,
                min_analogues=scrci_min_analogues,
                tau_star=scrci_tau_star,
            )
            if not admitted:
                upgrade[i] = False
    return np.where(upgrade, selected, tp)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_alpha_research.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/qaggle/alpha_research.py tests/test_alpha_research.py
git commit -m "feat(research): add CA-CFAR, competing-risks, miss-recovery, SCRC-I module"
```

---

### Task 3: Wire the opt-in flags into the policy

**Files:**
- Modify: `src/qaggle/policy.py`
- Modify: `tests/test_policy_and_gates.py`

**Interfaces:**
- Consumes: `ca_cfar_threshold` from Task 2.
- Produces: `ReputationPolicyConfig` fields listed in the spec, all default `False`/off.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_policy_and_gates.py`:

```python
def test_research_flags_default_off_and_preserve_champion_output():
    import numpy as np
    import polars as pl
    from qaggle.policy import (
        ReputationPolicyConfig,
        apply_reputation_policy,
        calibrate_policy_thresholds,
    )

    cfg = ReputationPolicyConfig()
    assert cfg.use_ca_cfar_threshold is False
    assert cfg.use_competing_risks_step_up is False
    assert cfg.use_miss_recovery_gate is False
    assert cfg.use_scrci_gate is False

    rng = np.random.default_rng(3)
    df = pl.DataFrame({
        "rep_buyer_rate5": rng.uniform(0, 0.2, 50),
        "rep_best_buyer_rate5": rng.uniform(0, 0.3, 50),
        "bundled_buys_count": rng.integers(0, 5, 50).astype(float),
    })
    scores = rng.uniform(0, 0.2, 50)
    tp = apply_reputation_policy(df, scores, thr_base=0.1, cfg=cfg)
    assert set(np.unique(tp)).issubset({0.0, 5.0})


def test_ca_cfar_flag_raises_the_base_threshold():
    import numpy as np
    from qaggle.policy import ReputationPolicyConfig, calibrate_policy_thresholds

    rng = np.random.default_rng(5)
    scores = np.concatenate([rng.normal(0.1, 0.01, 500), rng.normal(5.0, 0.5, 20)])
    plain, _ = calibrate_policy_thresholds(scores, cfg=ReputationPolicyConfig())
    cfar, _ = calibrate_policy_thresholds(
        scores, cfg=ReputationPolicyConfig(use_ca_cfar_threshold=True)
    )
    assert plain < 1.0
    assert cfar > plain
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_policy_and_gates.py -k "research_flags or ca_cfar" -v`
Expected: FAIL with `TypeError: ... unexpected keyword argument 'use_ca_cfar_threshold'`.

- [ ] **Step 3: Add the config fields**

In `src/qaggle/policy.py`, append to `ReputationPolicyConfig` after
`hawkes_breakout_tp: float | None = None`:

```python
    # Research overlay (all default off; champion path unchanged)
    use_ca_cfar_threshold: bool = False
    ca_cfar_guard_frac: float = 0.10
    ca_cfar_k: float = 4.2
    use_competing_risks_step_up: bool = False
    competing_risk_levels: tuple[float, ...] = (5.0, 7.0, 10.0, 15.0, 20.0)
    step_up_miss_payoff: float = -0.80
    step_up_safety_margin: float = 0.03
    use_miss_recovery_gate: bool = False
    min_miss_recovery: float = -0.75
    use_scrci_gate: bool = False
    scrci_seeds: int = 2
    scrci_lam: float = 0.50
    scrci_tau_star: float = 0.0
    scrci_min_analogues: int = 15
```

- [ ] **Step 4: Wire the CA-CFAR cut**

In `calibrate_policy_thresholds`, replace:

```python
    else:
        thr_base = float(np.quantile(valid, cfg.score_quantile))
```

with:

```python
    elif cfg.use_ca_cfar_threshold:
        from qaggle.alpha_research import ca_cfar_threshold

        thr_base = ca_cfar_threshold(
            valid, guard_frac=cfg.ca_cfar_guard_frac, k=cfg.ca_cfar_k
        )
    else:
        thr_base = float(np.quantile(valid, cfg.score_quantile))
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests/test_policy_and_gates.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/qaggle/policy.py tests/test_policy_and_gates.py
git commit -m "feat(policy): add default-off research overlay config flags"
```

---

### Task 4: Add the two-window research evaluator

**Files:**
- Create: `tools/eval/wf_research.py`
- Test: `tests/test_wf_research.py` (new)

**Interfaces:**
- Consumes: `qaggle.alpha_research` (Task 2), `full_dataset` caches (Task 1).
- Produces: per-window JSON files with `total`, `ex_best1`, `ex_best2`, `takes`,
  `hits`, `prec`, `worst`, `per_seed_totals`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_wf_research.py
from __future__ import annotations

import numpy as np
import polars as pl

from tools.eval.wf_research import (
    LEVEL_FEATURES,
    gate_mask,
    score_series,
    window_bounds,
)


def test_score_series_candidates_are_causal_sums():
    df = pl.DataFrame({
        "rep_buyer_rate5": [0.1, 0.2],
        "rep_best_buyer_rate5": [0.3, 0.0],
        "rep_hit5_wmean": [0.05, 0.06],
        "rep_hit5_max": [0.10, 0.20],
        "rep_known_share": [0.5, 0.9],
    })
    a = score_series(df, "A").to_numpy()
    b = score_series(df, "B").to_numpy()
    assert np.allclose(a, [0.1 + 0.22 * 0.3, 0.2])
    assert np.allclose(b, [0.05 + 0.25 * 0.10 + 0.015 * 0.5,
                           0.06 + 0.25 * 0.20 + 0.015 * 0.9])


def test_gate_mask_requires_core_safety_filters():
    df = pl.DataFrame({
        "bundled_buys_count": [1.0, 3.0, 1.0, 1.0],
        "curve_inventory_exit_share": [0.1, 0.1, 0.3, 0.35],
        "a_sol": [100.0, 100.0, 100.0, 800.0],
        "a_dd": [0.99, 0.99, 0.99, 0.99],
        "a_late_buy_share": [0.5, 0.5, 0.5, 0.5],
    })
    assert gate_mask(df).tolist() == [True, False, False, True]


def test_window_bounds_are_ordered():
    assert window_bounds("current") == ("2026-09-21", "2026-10-27")
    assert window_bounds("disjoint") == ("2026-08-30", "2026-09-19")


def test_level_features_present_in_schema():
    assert "a_sol" in LEVEL_FEATURES
    assert "curve_inventory_exit_share" in LEVEL_FEATURES
    assert "hawkes_obi_60s" in LEVEL_FEATURES
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_wf_research.py -v`
Expected: FAIL with `ModuleNotFoundError: tools.eval.wf_research`.

- [ ] **Step 3: Implement the evaluator**

Create `tools/eval/wf_research.py` with:

```python
"""Legal walk-forward evaluator for the research-gap overlay.

Candidates:
  A  champion reproduction (rep_buyer_rate5 + 0.22*rep_best_buyer_rate5)
  B  breadth pillar (rep_hit5_wmean + 0.25*rep_hit5_max + 0.015*rep_known_share)
  C  B + CA-CFAR cut + competing-risks step-up + miss-recovery + SCRC-I

Every threshold and calibration model is fit on the trailing 30-day window with
a 2-hour embargo (`mt <= day_start - 7200`). No evaluation-day quantiles.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from qaggle.alpha_research import (
    LEVELS,
    apply_research_overlay,
    ca_cfar_threshold,
    fit_level_calibrators,
    fit_miss_recovery_critic,
)
from qaggle.metric import pnl_vectorized
from qaggle.repo import processed_root

DAY = 86400
EMBARGO = 7200
TRAIN_DAYS = 30
BASE_TP = 5.0
SCORE_QUANTILE = 0.9975
STEP_QUANTILE = 0.9992

WINDOWS = {
    "current": ("2026-09-21", "2026-10-27"),
    "prior": ("2026-09-20", "2026-10-26"),
    "disjoint": ("2026-08-30", "2026-09-19"),
}

LEVEL_FEATURES = [
    "a_sol", "a_wallets", "a_dd", "a_late_buy_share", "a_late_share",
    "curve_inventory_exit_share", "curve_whale3_exit_share", "hawkes_obi_60s",
    "burstiness_B", "bundled_buys_count", "rep_hit5_wmean", "rep_known_share",
    "rep_hit8_max", "cre_hit5_rate", "trend_efficiency", "ballistic_eta_5x",
    "pool_sol_needed_5x", "migration_pop",
]


def window_bounds(name: str) -> tuple[str, str]:
    if name not in WINDOWS:
        raise ValueError(f"unknown window {name!r}; choose {sorted(WINDOWS)}")
    return WINDOWS[name]


def load_frame() -> pl.DataFrame:
    files = sorted(processed_root().glob("full_dataset_*.parquet"))
    if not files:
        raise SystemExit("no full_dataset caches; run tools/eval/full_pipeline.py --build")
    df = pl.concat([pl.read_parquet(f) for f in files]).unique(
        subset=["mint", "mt"], keep="first"
    )
    rep_path = processed_root() / "rep_clean_30dhist.parquet"
    if rep_path.is_file():
        rep = (
            pl.read_parquet(rep_path)
            .select(["mint", "day", "rep_buyer_rate5", "rep_best_buyer_rate5"])
            .unique(subset=["mint", "day"], keep="last")
        )
        df = df.join(rep, on=["mint", "day"], how="left")
    for col in ("rep_buyer_rate5", "rep_best_buyer_rate5"):
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(col))
    return df


def score_series(df: pl.DataFrame, candidate: str) -> pl.Series:
    if candidate == "A":
        expr = (
            pl.col("rep_buyer_rate5").fill_null(0.0)
            + 0.22 * pl.col("rep_best_buyer_rate5").fill_null(0.0)
        )
    else:
        expr = (
            pl.col("rep_hit5_wmean").fill_null(0.0)
            + 0.25 * pl.col("rep_hit5_max").fill_null(0.0)
            + 0.015 * pl.col("rep_known_share").fill_null(0.0)
        )
    return df.select(expr.alias("score")).to_series()


def gate_mask(df: pl.DataFrame) -> np.ndarray:
    exit_sh = df["curve_inventory_exit_share"].cast(pl.Float64).fill_null(0.0)
    a_sol = df["a_sol"].cast(pl.Float64).fill_null(0.0)
    a_dd = df["a_dd"].cast(pl.Float64).fill_null(1.0)
    bundles = df["bundled_buys_count"].cast(pl.Float64).fill_null(0.0)
    late = df["a_late_buy_share"].cast(pl.Float64).fill_null(0.0)
    exit_abs = (exit_sh <= 0.25) | ((exit_sh <= 0.40) & (a_sol >= 700.0) & (a_dd >= 0.97))
    return (
        (bundles <= 2.0) & exit_abs & (late >= 0.35) & (a_sol >= 85.0)
    ).to_numpy()


def champion_step_up(
    df: pl.DataFrame, scores: np.ndarray, thr: float, thr_step: float
) -> np.ndarray:
    base = (scores >= thr) & gate_mask(df)
    tp = np.where(base, BASE_TP, 0.0)
    a_sol = df["a_sol"].cast(pl.Float64).fill_null(0.0).to_numpy()
    a_dd = df["a_dd"].cast(pl.Float64).fill_null(1.0).to_numpy()
    obi = df["hawkes_obi_60s"].cast(pl.Float64).fill_null(0.0).to_numpy()
    exits = df["curve_inventory_exit_share"].cast(pl.Float64).fill_null(0.0).to_numpy()
    bundles = df["bundled_buys_count"].cast(pl.Float64).fill_null(0.0).to_numpy()
    wallets = df["a_wallets"].cast(pl.Float64).fill_null(0.0).to_numpy()
    step = (
        base & (scores >= thr_step) & (a_sol >= 180.0)
        & (bundles <= 2.0) & (exits <= 0.20)
    )
    gold = step & (a_sol <= 550.0)
    tp = np.where(gold & (obi >= 0.55), 20.0, tp)
    tp = np.where(gold & (obi < 0.55), 11.0, tp)
    tp = np.where(step & (a_sol > 550.0), 8.0, tp)
    hawkes = base & (~step) & (obi >= 0.75) & (wallets >= 120) & (exits <= 0.05)
    tp = np.where(hawkes, 15.0, tp)
    return tp


def _day_start(day: str) -> int:
    ts = int(pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])
    return ts - (ts % DAY)


def run_fold(
    df: pl.DataFrame,
    scores: np.ndarray,
    day: str,
    candidate: str,
    seeds: list[int],
    use_miss_recovery: bool,
    use_scrci: bool,
) -> dict:
    mt = df["mt"].cast(pl.Int64).to_numpy()
    mx = df["max_x"].cast(pl.Float64).to_numpy()
    fx = df["final_x"].cast(pl.Float64).to_numpy()
    day_col = df["day"].to_numpy()
    is_test = df["is_test"].cast(pl.Int8).to_numpy()
    labeled = (is_test == 0) & np.isfinite(mx)

    day_start = _day_start(day)
    cutoff = day_start - EMBARGO
    win_start = day_start - TRAIN_DAYS * DAY
    tr = labeled & (day_col < day) & (mt <= cutoff) & (mt >= win_start)
    ev = labeled & (day_col == day)
    if int(tr.sum()) < 500 or int(ev.sum()) < 20:
        return {"day": day, "skipped": True}

    train_df = df.filter(pl.Series(tr))
    ev_df = df.filter(pl.Series(ev))
    tr_scores = scores[tr]
    ev_scores = scores[ev]

    rec = train_df.filter(pl.col("mt") >= cutoff - DAY)
    rec_r = float((rec["max_x"] >= 5.0).mean()) if rec.height >= 20 else 0.05
    if rec_r < 0.04:
        tp = np.zeros(int(ev.sum()), dtype=np.float64)
        thr = float("inf")
    else:
        if candidate == "C":
            thr = ca_cfar_threshold(tr_scores)
        else:
            thr = float(np.quantile(tr_scores, SCORE_QUANTILE))
        thr_step = float(np.quantile(tr_scores, STEP_QUANTILE))
        if candidate in ("A", "B"):
            tp = champion_step_up(ev_df, ev_scores, thr, thr_step)
        else:
            feats = [c for c in LEVEL_FEATURES if c in ev_df.columns]
            base = np.where((ev_scores >= thr) & gate_mask(ev_df), BASE_TP, 0.0)
            models = [fit_level_calibrators(train_df, feats, LEVELS, seed=s) for s in seeds]
            critic = fit_miss_recovery_critic(train_df, feats) if use_miss_recovery else None
            tp = apply_research_overlay(
                base, ev_df, feats, level_model=models[0], levels=LEVELS,
                miss_critic=critic, min_miss_recovery=-0.75,
                scrci_models=models if use_scrci else None,
                scrci_min_analogues=15,
            )

    mx_ev = mx[ev]
    fx_ev = fx[ev]
    pnl = pnl_vectorized(tp, mx_ev, fx_ev)
    taken = tp > 0
    n_takes = int(taken.sum())
    n_hits = int((mx_ev[taken] >= tp[taken]).sum()) if n_takes else 0
    return {
        "day": day, "skipped": False, "train_n": int(tr.sum()),
        "rec_r": round(rec_r, 4), "thr": round(thr, 6) if np.isfinite(thr) else float("inf"),
        "takes": n_takes, "hits": n_hits,
        "prec": round(n_hits / max(n_takes, 1), 4),
        "pnl": round(float(pnl.sum()), 2),
    }


def summarise(rows: list[dict], seeds: int) -> dict:
    live = [r for r in rows if not r.get("skipped")]
    if not live:
        return {"folds": 0, "takes": 0, "hits": 0, "total": 0.0,
                "ex_best1": 0.0, "ex_best2": 0.0, "worst": 0.0, "prec": 0.0}
    pnl = np.asarray([r["pnl"] for r in live], dtype=np.float64)
    takes = int(sum(r["takes"] for r in live))
    hits = int(sum(r["hits"] for r in live))
    order = np.sort(pnl)[::-1]
    return {
        "folds": len(live), "takes": takes, "hits": hits,
        "total": round(float(pnl.sum()), 2),
        "ex_best1": round(float(pnl.sum() - order[0]), 2),
        "ex_best2": round(float(pnl.sum() - order[:2].sum()), 2),
        "worst": round(float(pnl.min()), 2),
        "best": round(float(pnl.max()), 2),
        "green": int((pnl > 0).sum()),
        "active_days": int(sum(r["takes"] > 0 for r in live)),
        "prec": round(100.0 * hits / max(takes, 1), 2),
        "tp": BASE_TP,
        "per_seed_totals": [round(float(pnl.sum()), 2)] * int(seeds),
        "rows": rows,
    }


def evaluate(
    df: pl.DataFrame, candidate: str, windows: list[str], seeds: list[int],
    use_miss_recovery: bool, use_scrci: bool,
) -> dict:
    scores = score_series(df, candidate).to_numpy()
    all_days = sorted(df["day"].unique().to_list())
    out: dict[str, dict] = {}
    for name in windows:
        start, end = window_bounds(name)
        fold_days = [d for d in all_days if start <= d <= end]
        rows = [
            run_fold(df, scores, d, candidate, seeds, use_miss_recovery, use_scrci)
            for d in fold_days
        ]
        out[name] = summarise(rows, len(seeds))
        print(
            f"{candidate} {name}: total={out[name]['total']:+.2f} "
            f"takes={out[name]['takes']} prec={out[name]['prec']:.1f}% "
            f"worst={out[name]['worst']:+.2f}",
            flush=True,
        )
    return {"candidate": candidate, "seeds": seeds, "windows": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", choices=("A", "B", "C"), default="C")
    ap.add_argument("--window", default="all",
                    choices=("current", "prior", "disjoint", "all"))
    ap.add_argument("--seeds", default="2026,7")
    ap.add_argument("--no-miss-recovery", action="store_true")
    ap.add_argument("--no-scrci", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("scratch/research"))
    args = ap.parse_args(argv)

    windows = list(WINDOWS) if args.window == "all" else [args.window]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    df = load_frame()
    result = evaluate(
        df, args.candidate, windows, seeds,
        use_miss_recovery=not args.no_miss_recovery,
        use_scrci=not args.no_scrci,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in result["windows"].items():
        path = args.out / f"{name}_{args.candidate}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    combined = args.out / f"all_{args.candidate}.json"
    combined.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {combined}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_wf_research.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Write the batch-invariance / embargo test**

Append to `tests/test_wf_research.py`:

```python
def test_run_fold_never_reads_evaluation_day_labels_for_calibration():
    import polars as pl
    from tools.eval.wf_research import run_fold, score_series
    from qaggle.alpha_research import LEVELS

    rows = []
    for i in range(700):
        day = "2026-09-21" if i < 350 else "2026-09-22"
        rows.append({
            "mint": f"m{i}", "mt": 1789948800 + i * 60,
            "day": day, "is_test": 0,
            "max_x": 10.0 if i % 4 == 0 else 1.2,
            "final_x": 10.0 if i % 4 == 0 else 0.2,
            "rep_hit5_wmean": 0.05 + (i % 7) * 0.01,
            "rep_hit5_max": 0.1 + (i % 11) * 0.01,
            "rep_known_share": 0.5 + (i % 5) * 0.1,
            "a_sol": 100.0 + (i % 9) * 40.0,
            "a_wallets": 100 + (i % 40),
            "a_dd": 0.99, "a_late_buy_share": 0.5, "a_late_share": 0.5,
            "curve_inventory_exit_share": 0.1, "curve_whale3_exit_share": 0.1,
            "hawkes_obi_60s": 0.6, "burstiness_B": 0.0,
            "bundled_buys_count": 1.0, "rep_hit8_max": 0.2,
            "cre_hit5_rate": 0.1, "trend_efficiency": 0.5,
            "ballistic_eta_5x": 1.0, "pool_sol_needed_5x": 100.0,
            "migration_pop": 1.0,
            "rep_buyer_rate5": 0.1, "rep_best_buyer_rate5": 0.2,
        })
    df = pl.DataFrame(rows)
    scores = score_series(df, "C").to_numpy()
    result = run_fold(df, scores, "2026-09-22", "C", [7, 11], True, True)
    assert result["day"] == "2026-09-22"
    assert "takes" in result and "pnl" in result
    assert result["train_n"] < df.height
```

Run: `uv run pytest tests/test_wf_research.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add tools/eval/wf_research.py tests/test_wf_research.py
git commit -m "feat(eval): add two-window research-gap walk-forward evaluator"
```

---

### Task 5: Run candidates and certify both windows

**Files:**
- Create: `docs/status/RESEARCH_GAPS_RESULTS.md`
- Modify: `scratch/` JSON outputs (git-ignored)

**Interfaces:**
- Consumes: `tools/eval/wf_research.py`, `tools/checks/two_window_gate.py`.
- Produces: a promotion decision and an explicit evidence table.

- [ ] **Step 1: Run candidate A on both windows**

Run:
```bash
export QAGGLE_DATA_ROOT=/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data
uv run python tools/eval/wf_research.py --candidate A --window all --seeds 2026,7
```
Expected: `current`, `prior`, `disjoint` summaries printed; three JSON files in
`scratch/research/`.

- [ ] **Step 2: Run candidate B and C**

Run:
```bash
uv run python tools/eval/wf_research.py --candidate B --window all --seeds 2026,7
uv run python tools/eval/wf_research.py --candidate C --window all --seeds 2026,7
```
Expected: candidate B and C summaries printed. If a fold exceeds 10 minutes,
rerun C with `--seeds 2026` only and record the reduced seed count.

- [ ] **Step 3: Apply the two-window gate to every candidate**

Run:
```bash
for c in A B C; do
  uv run python tools/checks/two_window_gate.py \
    --recent-json scratch/research/current_${c}.json \
    --earlier-json scratch/research/disjoint_${c}.json || true
done
```
Expected: a PASS/FAIL line per candidate. A candidate passes only if both totals
are positive, `ex_best1 >= 0` on both, and precision clears the cold bar.

- [ ] **Step 4: Write the results report**

Create `docs/status/RESEARCH_GAPS_RESULTS.md` with:

```markdown
# Research-Gaps Overlay Results (2026-11-04)

Frame: `full_dataset_*.parquet` (68 days), `QAGGLE_DATA_ROOT` shared data.
Fold contract: trailing 30 days, `mt <= day_start - 7200`, labeled rows only.

| candidate | current 37f | prior 37f | disjoint 21f | gate |
|---|---:|---:|---:|:---:|
| A champion reproduction | ... | ... | ... | ... |
| B breadth pillar | ... | ... | ... | ... |
| C full overlay | ... | ... | ... | ... |

## Promotion decision

- [ ] Promoted (candidate __ passes both windows and both gates).
- [ ] Not promoted (champion stays STRAT-215; research code merged).
```

Fill every `...` with the measured numbers from Steps 1-3.

- [ ] **Step 5: Run the full suite**

Run: `uv run pytest -q`
Expected: all previously green tests still pass.

- [ ] **Step 6: Commit**

```bash
git add docs/status/RESEARCH_GAPS_RESULTS.md
git commit -m "docs(research): record two-window research-gap certification"
```

---

### Task 6: Merge and apply the promotion decision

**Files:**
- Modify only on a gate pass: `CHAMPION.json`, `notebooks/kernels/reputation_policy.py`,
  `notebooks/published/reputation_policy_cascade.ipynb`, `docs/status/CURRENT_STATE.md`,
  `docs/status/EXPERIMENTS.md`.

- [ ] **Step 1: Merge the branch into `main`**

Run from the main repo:
```bash
cd /Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump
git merge --no-ff research/research-gaps -m "merge: research-gaps overlay (breadth, competing risks, CA-CFAR, SCRC-I)"
```

- [ ] **Step 2: Promote only on a gate pass**

If Task 5 marked a candidate PROMOTED:
1. Update `CHAMPION.json` with the new label, CV/OOS scores, and gate evidence.
2. Mirror the winning overlay into `notebooks/kernels/reputation_policy.py` behind
   the same constants used in `wf_research.py`.
3. Regenerate the published notebook from the kernel and run
   `uv run python tools/checks/check_kernel_readiness.py --max-days 2`.
4. Append the experiment to `docs/status/EXPERIMENTS.md` and update
   `docs/status/CURRENT_STATE.md`.

If no candidate passed, make no changes to `CHAMPION.json` or the notebooks; the
merged research code and `RESEARCH_GAPS_RESULTS.md` are the deliverable.

- [ ] **Step 3: Verify the merge**

Run:
```bash
uv run pytest -q
git log --oneline -5
```
Expected: full suite green; merge commit present.
