"""Dual-Estimator Consensus + SCRC-I cohort guard for multi-level take-profit.

Two independent estimators vote on every take-profit level ``L`` in
``tp_levels`` (default ``LEVELS = (3, 4, 5, 7, 10)``):

1. **Structural EV** -- a multi-level competing-risks hazard cascade. One
   LightGBM classifier per level estimates ``P(max_x >= L)``; an out-of-time
   regularised Platt map ``sigmoid(a * logit(p) + b)`` recalibrates it, and a
   cumulative-minimum projection enforces monotonicity across levels. A
   conditional miss-recovery regressor (clipped to ``[-1.0, -0.50]``) supplies
   the non-hit payoff, so
   ``EV_struct(L) = p_L * (L - 1.3) + (1 - p_L) * miss_L``.
2. **Direct action-reward critic** -- a recency-weighted LightGBM regressor per
   level trained directly on the realised payoff ``payoff(max_x, final_x, L)``.
   (CatBoost is optional in the spec and is skipped when not installed.)

The **SCRC-I gate** only emits a level when *both* estimators exceed ``tau*``,
the seed lower confidence bound of analogue payoffs is strictly positive, and
at least ``min_analogues`` profitable calibration analogues support the level.
Among admitted levels the one with the largest ``min(EV_struct, EV_direct)`` is
chosen; otherwise ``0`` (skip) is emitted.

Public API
----------
``decide(features, calibration_frame, tp_levels=LEVELS, ...) -> np.ndarray``
    ``features`` is a Polars DataFrame (or 2-D array) for the tokens to score;
    ``calibration_frame`` is a resolved historical frame with the same feature
    columns plus ``max_x``, optional ``final_x`` and optional ``mt`` (used for
    the out-of-time split and recency weights). Returns one ``tp`` per row:
    ``0`` (skip) or one of ``tp_levels``.

``scrci_gate(ev_struct, ev_direct, analogue_counts, seed_lcb, ...) -> bool``
    Pure gate predicate, useful for auditing estimator disagreement.

Everything is fit inside the call from the supplied calibration frame; no
weights, pickles, or future information are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.optimize import minimize

LEVELS: tuple[float, ...] = (3.0, 4.0, 5.0, 7.0, 10.0)
HIT_REWARD_MARGIN = 1.3
MISS_FLOOR = -1.0
MISS_CLIP = (-1.0, -0.50)
PLATT_PENALTY_A = 40.0
PLATT_PENALTY_B = 20.0


def payoff(max_x: np.ndarray, final_x: np.ndarray, tp: float) -> np.ndarray:
    """Competition payoff proxy for one level (hit -> tp-1.3, miss -> max(final-1.3, -1))."""
    mx = np.asarray(max_x, dtype=np.float64)
    fx = np.asarray(final_x, dtype=np.float64)
    hit = mx >= tp
    return np.where(hit, tp - HIT_REWARD_MARGIN, np.maximum(fx - HIT_REWARD_MARGIN, MISS_FLOOR))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    eps = 1e-6
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _fit_platt(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Out-of-time regularised Platt map with the spec's 40/20 penalty."""
    z = _logit(raw)
    y = np.asarray(y, dtype=np.float64)

    def nll(theta: np.ndarray) -> float:
        a, b = theta
        p = _sigmoid(a * z + b)
        eps = 1e-9
        ll = -(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)).mean()
        return float(ll + PLATT_PENALTY_A * (a - 1.0) ** 2 + PLATT_PENALTY_B * b ** 2)

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _recency_weights(mt: np.ndarray | None, halflife_days: float) -> np.ndarray:
    if mt is None or len(mt) == 0:
        return np.linspace(0.5, 1.0, 1)
    mt = np.asarray(mt, dtype=np.float64)
    age = mt.max() - mt
    hl = max(float(halflife_days) * 86400.0, 1e-9)
    return 0.5 ** (age / hl)


def _lgb_classifier(seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=80, num_leaves=15, learning_rate=0.05,
        min_child_samples=10, subsample=0.9, colsample_bytree=0.9,
        random_state=seed, verbose=-1,
    )


def _lgb_regressor(seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=80, num_leaves=15, learning_rate=0.05,
        min_child_samples=8, subsample=0.9, colsample_bytree=0.9,
        random_state=seed, verbose=-1,
    )


@dataclass
class _LevelA:
    clf: lgb.LGBMClassifier | None
    prior: float
    platt: tuple[float, float]

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.clf is None:
            raw = np.full(len(x), self.prior, dtype=np.float64)
            return raw
        raw = self.clf.predict_proba(x)[:, 1]
        a, b = self.platt
        return _sigmoid(a * _logit(raw) + b)


@dataclass
class _DualEstimator:
    levels: tuple[float, ...]
    a_models: dict[float, _LevelA]
    miss_models: dict[float, lgb.LGBMRegressor | None]
    miss_const: dict[float, float]
    b_models: dict[float, lgb.LGBMRegressor | None]
    b_const: dict[float, float]
    analogue_counts: dict[float, int]
    seed_lcb: dict[float, float]

    def ev_struct(self, x: np.ndarray) -> np.ndarray:
        prob = np.column_stack([self.a_models[lv].predict(x) for lv in self.levels])
        prob = np.minimum.accumulate(prob, axis=1)
        cols = [
            prob[:, k] * (lv - HIT_REWARD_MARGIN) + (1.0 - prob[:, k]) * self._miss(lv, x)
            for k, lv in enumerate(self.levels)
        ]
        return np.column_stack(cols)

    def _miss(self, lv: float, x: np.ndarray) -> np.ndarray:
        model = self.miss_models.get(lv)
        if model is None:
            return np.full(len(x), self.miss_const[lv], dtype=np.float64)
        return np.clip(model.predict(x), *MISS_CLIP)

    def ev_direct(self, x: np.ndarray) -> np.ndarray:
        cols = []
        for lv in self.levels:
            model = self.b_models.get(lv)
            if model is None:
                cols.append(np.full(len(x), self.b_const[lv], dtype=np.float64))
            else:
                cols.append(model.predict(x))
        return np.column_stack(cols)


def _as_matrix(features, feature_cols: list[str] | None) -> tuple[np.ndarray, list[str]]:
    if isinstance(features, pl.DataFrame):
        cols = feature_cols or [
            c for c in features.columns
            if c not in ("mint", "mt", "max_x", "final_x") and features[c].dtype.is_numeric()
        ]
        x = features.select(cols).to_numpy().astype(np.float64)
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), cols
    x = np.asarray(features, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), feature_cols or []


def fit_dual_estimators(
    calibration_frame: pl.DataFrame,
    tp_levels: tuple[float, ...] = LEVELS,
    feature_cols: list[str] | None = None,
    seed: int = 2026,
    recency_halflife_days: float = 10.0,
    tau_star: float = 0.0,
    min_analogues: int = 20,
) -> _DualEstimator:
    """Fit both EV estimators and the SCRC-I analogue statistics."""
    levels = tuple(float(v) for v in tp_levels)
    if "max_x" not in calibration_frame.columns:
        raise ValueError("calibration_frame must contain 'max_x'")
    if "final_x" in calibration_frame.columns:
        final = calibration_frame["final_x"].cast(pl.Float64).to_numpy()
        final = np.where(np.isnan(final), calibration_frame["max_x"].cast(pl.Float64).to_numpy(), final)
    else:
        final = calibration_frame["max_x"].cast(pl.Float64).to_numpy()
    max_x = calibration_frame["max_x"].cast(pl.Float64).to_numpy()

    if "mt" in calibration_frame.columns:
        order = np.argsort(calibration_frame["mt"].cast(pl.Int64).to_numpy(), kind="stable")
    else:
        order = np.arange(len(calibration_frame))
    cal = calibration_frame[order]
    max_x = max_x[order]
    final = final[order]
    x, cols = _as_matrix(cal, feature_cols)
    mt = cal["mt"].cast(pl.Int64).to_numpy() if "mt" in cal.columns else None

    n = len(x)
    n_fit = max(int(round(n * 0.7)), min(n - 1, 1))
    if n < 8:
        n_fit = max(n // 2, 1)
    x_fit, x_cal = x[:n_fit], x[n_fit:]
    y_fit_max, y_cal_max = max_x[:n_fit], max_x[n_fit:]
    f_fit, f_cal = final[:n_fit], final[n_fit:]

    a_models: dict[float, _LevelA] = {}
    miss_models: dict[float, lgb.LGBMRegressor | None] = {}
    miss_const: dict[float, float] = {}
    b_models: dict[float, lgb.LGBMRegressor | None] = {}
    b_const: dict[float, float] = {}

    weights = _recency_weights(mt, recency_halflife_days)
    if len(weights) != n:
        weights = np.linspace(0.5, 1.0, n)

    for lv in levels:
        y = (y_fit_max >= lv).astype(np.int64)
        prior = float((y_fit_max >= lv).mean()) if len(y_fit_max) else 0.0
        clf = None
        if len(np.unique(y)) == 2 and len(y) >= 10:
            clf = _lgb_classifier(seed).fit(x_fit, y)
        if clf is not None and len(x_cal) >= 5:
            raw_cal = clf.predict_proba(x_cal)[:, 1]
            platt = _fit_platt(raw_cal, (y_cal_max >= lv).astype(np.float64))
        else:
            platt = (1.0, 0.0)
        a_models[lv] = _LevelA(clf=clf, prior=prior, platt=platt)

        missed = y_fit_max < lv
        miss_target = np.maximum(f_fit[missed] - HIT_REWARD_MARGIN, MISS_FLOOR)
        if missed.sum() >= 8:
            miss_models[lv] = _lgb_regressor(seed).fit(x_fit[missed], miss_target)
            miss_const[lv] = float(np.clip(miss_target.mean(), *MISS_CLIP))
        else:
            miss_models[lv] = None
            miss_const[lv] = float(np.clip(miss_target.mean() if len(miss_target) else -0.75, *MISS_CLIP))

        y_pay = payoff(y_fit_max, f_fit, lv)
        if len(x_fit) >= 10 and np.unique(np.round(y_pay, 6)).size > 1:
            b_models[lv] = _lgb_regressor(seed).fit(x_fit, y_pay, sample_weight=weights[:n_fit])
            b_const[lv] = float(np.average(y_pay, weights=weights[:n_fit]))
        else:
            b_models[lv] = None
            b_const[lv] = float(y_pay.mean() if len(y_pay) else 0.0)

    est = _DualEstimator(
        levels=levels, a_models=a_models, miss_models=miss_models, miss_const=miss_const,
        b_models=b_models, b_const=b_const, analogue_counts={}, seed_lcb={},
    )
    ev_struct_cal = est.ev_struct(x)
    ev_direct_cal = est.ev_direct(x)

    analogue_counts: dict[float, int] = {}
    seed_lcb: dict[float, float] = {}
    for k, lv in enumerate(levels):
        y_pay = payoff(max_x, final, lv)
        analogue = (
            (y_pay > 0.0)
            & (ev_struct_cal[:, k] > tau_star)
            & (ev_direct_cal[:, k] > tau_star)
        )
        cnt = int(analogue.sum())
        analogue_counts[lv] = cnt
        if cnt > 1:
            vals = y_pay[analogue]
            seed_lcb[lv] = float(vals.mean() - 1.96 * vals.std(ddof=1) / np.sqrt(cnt))
        elif cnt == 1:
            seed_lcb[lv] = float(y_pay[analogue][0])
        else:
            seed_lcb[lv] = float("-inf")

    est.analogue_counts = analogue_counts
    est.seed_lcb = seed_lcb
    return est


def scrci_gate(
    ev_struct: float,
    ev_direct: float,
    analogue_count: int,
    seed_lcb: float,
    tau_star: float = 0.0,
    min_analogues: int = 20,
) -> bool:
    """SCRC-I admission: both estimators > tau*, positive seed LCB, enough analogues."""
    return bool(
        ev_struct > tau_star
        and ev_direct > tau_star
        and analogue_count >= min_analogues
        and seed_lcb > 0.0
    )


def decide(
    features,
    calibration_frame: pl.DataFrame,
    tp_levels: tuple[float, ...] = LEVELS,
    feature_cols: list[str] | None = None,
    tau_star: float = 0.0,
    min_analogues: int = 20,
    seed: int = 2026,
    recency_halflife_days: float = 10.0,
) -> np.ndarray:
    """Return one take-profit per row: 0 (skip) or the admitted level."""
    est = fit_dual_estimators(
        calibration_frame, tp_levels=tp_levels, feature_cols=feature_cols,
        seed=seed, recency_halflife_days=recency_halflife_days,
        tau_star=tau_star, min_analogues=min_analogues,
    )
    x, _ = _as_matrix(features, feature_cols)
    ev_a = est.ev_struct(x)
    ev_b = est.ev_direct(x)
    levels = est.levels
    out = np.zeros(len(x), dtype=np.float64)
    for row in range(len(x)):
        best_lv, best_score = 0.0, float("-inf")
        for k, lv in enumerate(levels):
            if scrci_gate(
                ev_a[row, k], ev_b[row, k], est.analogue_counts[lv], est.seed_lcb[lv],
                tau_star=tau_star, min_analogues=min_analogues,
            ):
                score = min(ev_a[row, k], ev_b[row, k])
                if score > best_score:
                    best_lv, best_score = lv, score
        out[row] = best_lv
    return out
