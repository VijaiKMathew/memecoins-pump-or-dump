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
            analogue = min(int(m.analogue_counts.get(lv, 0)) for m in models)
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
