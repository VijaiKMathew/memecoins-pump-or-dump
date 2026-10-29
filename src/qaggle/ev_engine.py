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


def fit_platt(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Public Platt scaling: logistic log-loss fit of sigmoid(a*z+b) on the logit of `raw`.

    A least-squares fit of y on z is WRONG here: it returns probability-space coefficients that
    are then fed to a sigmoid, which collapses every calibrated probability to ~0.5 and destroys
    every downstream expected-value decision.
    """
    return _fit_platt(np.asarray(raw, dtype=np.float64), np.asarray(y, dtype=np.float64))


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


def fit_evt_gpd_tail(
    max_x: np.ndarray,
    threshold_u: float = 2.0,
) -> tuple[float, float, float]:
    """Fit Extreme Value Theory (EVT) Peaks-Over-Threshold Generalized Pareto (GPD) tail.

    Given resolved historical ``max_x`` values, models the conditional excess
    ``Y = max_x - u | max_x >= u`` with a Generalized Pareto Distribution
    ``1 - G_{xi, sigma}(y) = (1 + xi * y / sigma) ** (-1 / xi)``.

    Returns ``(xi, sigma, p_exceed_u)`` where:
    - ``xi`` is the tail shape parameter (clipped to ``[-0.45, 0.85]`` for stability),
    - ``sigma > 0`` is the scale parameter,
    - ``p_exceed_u`` is the empirical base rate ``P(max_x >= u)``.
    """
    mx = np.asarray(max_x, dtype=np.float64)
    mx = mx[np.isfinite(mx)]
    if mx.size == 0:
        return 0.25, 2.0, 0.0
    exceed_mask = mx >= float(threshold_u)
    p_exceed_u = float(exceed_mask.mean())
    y = mx[exceed_mask] - float(threshold_u)
    y = y[y > 0.0]
    if y.size < 10:
        return 0.25, max(float(y.mean()) if y.size else 2.0, 0.5), p_exceed_u

    y_cap = np.minimum(y, np.quantile(y, 0.995) + 1e-6)
    m1 = float(y_cap.mean())
    v1 = float(y_cap.var(ddof=1)) if y_cap.size > 1 else m1 ** 2
    xi0 = float(np.clip(0.5 * (1.0 - (m1 ** 2) / max(v1, 1e-6)), -0.25, 0.50))
    sigma0 = max(m1 * (1.0 - xi0), 0.25)

    def nll(theta: np.ndarray) -> float:
        xi, log_sig = float(theta[0]), float(theta[1])
        sig = np.exp(log_sig)
        if abs(xi) < 1e-5:
            return float(np.mean(log_sig + y_cap / sig))
        inside = 1.0 + xi * (y_cap / sig)
        if np.any(inside <= 1e-6):
            return 1e12
        return float(log_sig + (1.0 + 1.0 / xi) * np.mean(np.log(inside)))

    res = minimize(
        nll,
        x0=np.array([xi0, np.log(sigma0)]),
        bounds=[(-0.45, 0.85), (np.log(0.1), np.log(100.0))],
        method="L-BFGS-B",
    )
    xi_hat = float(np.clip(res.x[0], -0.45, 0.85))
    sigma_hat = float(np.exp(res.x[1]))
    return xi_hat, sigma_hat, p_exceed_u


def gpd_tail_survival(
    levels: tuple[float, ...] | list[float] | np.ndarray,
    threshold_u: float,
    xi: float,
    sigma: float,
    p_exceed_u: float | np.ndarray,
) -> np.ndarray:
    """Evaluate monotone GPD tail exceedance probability P(max_x >= L) across levels.

    Uses Pickands-Balkema-de Haan survival law:
    ``P(max_x >= L) = P(max_x >= u) * (1 + xi * (L - u) / sigma) ** (-1 / xi)``.
    Guarantees strict monotonicity ``P(L_1) >= P(L_2)`` for ``L_1 < L_2`` without
    independent binary classifier variance explosion at ``tp in {7, 10, 15}``.
    """
    lvs = np.asarray(levels, dtype=np.float64)
    excess = np.maximum(lvs - float(threshold_u), 0.0)
    sig = max(float(sigma), 1e-6)
    if abs(float(xi)) < 1e-5:
        cond = np.exp(-excess / sig)
    else:
        inside = np.maximum(1.0 + float(xi) * (excess / sig), 1e-9)
        cond = inside ** (-1.0 / float(xi))
    p_u = np.asarray(p_exceed_u, dtype=np.float64)
    if p_u.ndim == 0:
        return np.clip(float(p_u) * cond, 0.0, 1.0)
    return np.clip(p_u[:, None] * cond[None, :], 0.0, 1.0)


def competing_risks_step_up_tp(
    p_levels: np.ndarray,
    levels: tuple[float, ...] = (5.0, 7.0, 10.0, 15.0),
    miss_payoff: float = -0.80,
    safety_margin: float = 0.03,
    p_early_rug: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Multi-barrier marginal EV step-up selector with competing-risks rug hazard.

    Given calibrated survival probabilities ``p_levels`` of shape ``(N, K)`` (or
    ``(K,)``) for sorted ``levels = (L_0, L_1, ..., L_{K-1})`` on tokens that have
    already passed the primary ``L_0 = 5.0`` entry gate, steps up from ``L_k`` to
    ``L_{k+1}`` iff:
    1. Competing-risks adjusted continuation probability exceeds the exact
       marginal break-even ratio plus ``safety_margin``:
       ``(1 - p_early_rug) * (P(L_{k+1}) / P(L_k)) >= (L_k - 1.3 - m) / (L_{k+1} - 1.3 - m) + safety_margin``
    2. Risk-adjusted expected value at ``L_{k+1}`` strictly exceeds ``L_k``.
    """
    lvs = np.asarray(levels, dtype=np.float64)
    p = np.asarray(p_levels, dtype=np.float64)
    scalar = p.ndim == 1
    if scalar:
        p = p.reshape(1, -1)
    p = np.minimum.accumulate(np.clip(p, 0.0, 1.0), axis=1)
    rug = np.broadcast_to(np.clip(np.asarray(p_early_rug, dtype=np.float64), 0.0, 1.0), (len(p),))

    chosen = np.full(len(p), float(lvs[0]), dtype=np.float64)
    m = float(miss_payoff)
    for k in range(len(lvs) - 1):
        l_cur, l_nxt = float(lvs[k]), float(lvs[k + 1])
        p_cur = np.maximum(p[:, k], 1e-9)
        p_nxt = p[:, k + 1]
        cond_ratio = (1.0 - rug) * (p_nxt / p_cur)
        hurdle = ((l_cur - HIT_REWARD_MARGIN - m) / max(l_nxt - HIT_REWARD_MARGIN - m, 1e-9)) + float(safety_margin)
        ev_cur = p_cur * (l_cur - HIT_REWARD_MARGIN) + (1.0 - p_cur) * m
        ev_nxt = (1.0 - rug) * p_nxt * (l_nxt - HIT_REWARD_MARGIN) + (1.0 - (1.0 - rug) * p_nxt) * m
        step_mask = (chosen == l_cur) & (cond_ratio >= hurdle) & (ev_nxt > ev_cur)
        chosen = np.where(step_mask, l_nxt, chosen)
    return chosen[0] if scalar else chosen


def fit_platt_monotonic(
    raw_probs_cal: np.ndarray,
    max_x_cal: np.ndarray,
    levels: tuple[float, ...] = (3.0, 5.0, 7.0, 10.0),
    lam_a: float = PLATT_PENALTY_A,
    lam_b: float = PLATT_PENALTY_B,
) -> tuple[float, np.ndarray]:
    """Fit joint logistic Platt calibration across barrier levels with shared slope a > 0.

    Minimizes L2-regularized binary cross-entropy in logit space across all levels
    ``L in levels`` simultaneously, preventing probability collapse (F-23) while
    preserving level ordering prior to cumulative-minimum projection.
    """
    z = _logit(raw_probs_cal)
    if z.ndim == 1:
        z = z.reshape(-1, 1)
    mx = np.asarray(max_x_cal, dtype=np.float64)
    y = np.column_stack([(mx >= float(lv)).astype(np.float64) for lv in levels])
    k_lv = len(levels)

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a = float(params[0])
        b = params[1:]
        logits = a * z + b[None, :]
        p = _sigmoid(logits)
        eps = 1e-9
        loss = -float(np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))
        reg = float(lam_a) * ((a - 1.0) ** 2) + float(lam_b) * float(np.sum(b ** 2))
        diff = (p - y) / max(y.size, 1)
        grad_a = float(np.sum(diff * z)) + 2.0 * float(lam_a) * (a - 1.0)
        grad_b = np.sum(diff, axis=0) + 2.0 * float(lam_b) * b
        return loss + reg, np.concatenate([[grad_a], grad_b])

    x0 = np.concatenate([[1.0], np.zeros(k_lv, dtype=np.float64)])
    bounds = [(0.25, 2.50)] + [(-2.50, 2.50)] * k_lv
    res = minimize(nll_and_grad, x0=x0, method="L-BFGS-B", jac=True, bounds=bounds)
    return float(res.x[0]), res.x[1:].astype(np.float64)


def apply_platt_monotonic(
    raw_probs: np.ndarray,
    a: float,
    b: np.ndarray,
) -> np.ndarray:
    """Apply joint Platt scaling and enforce strict survival monotonicity across levels."""
    z = _logit(raw_probs)
    scalar = z.ndim == 1
    if scalar:
        z = z.reshape(1, -1)
    b_arr = np.asarray(b, dtype=np.float64)
    p_cal = _sigmoid(float(a) * z + b_arr[None, :])
    mono = np.minimum.accumulate(p_cal, axis=1)
    return mono[0] if scalar else mono


def scrc_i_seed_gate(
    ev_seeds: np.ndarray,
    analogue_count: int,
    lam_seed: float = 0.50,
    min_analogues: int = 15,
    tau_star: float = 0.0,
) -> tuple[bool, float]:
    """Selective Conformal Risk Control (SCRC-I) epistemic seed-variance abstention gate.

    Given ``ev_seeds`` across S model seeds (e.g. S=5), computes epistemic mean
    ``ev_mean`` and standard deviation ``sigma_seed`` and admits the trade iff
    ``ev_mean - lam_seed * sigma_seed > tau_star`` and ``analogue_count >= min_analogues``.
    Returns ``(admitted, lcb_score)``.
    """
    arr = np.asarray(ev_seeds, dtype=np.float64)
    ev_mean = float(np.mean(arr))
    sigma_seed = float(np.std(arr))
    lcb = ev_mean - float(lam_seed) * sigma_seed
    admitted = bool(int(analogue_count) >= int(min_analogues) and lcb > float(tau_star))
    return admitted, lcb


def calibrate_scrc_i_pac_threshold(
    scores_cal: np.ndarray,
    max_x_cal: np.ndarray,
    tp_level: float = 5.0,
    max_false_positive_rate: float = 1.0 - (1.0 / 4.70),
    delta: float = 0.10,
    min_analogues: int = 15,
) -> float:
    """Finite-sample PAC-style conformal threshold calibration (Master Prompt 3).

    Finds the lowest score threshold ``tau*`` on resolved calibration tokens such
    that the finite-sample upper confidence bound on the miss rate (false positive
    rate ``P(max_x < tp_level | score >= tau)``) is at most ``max_false_positive_rate``
    (default ``1 - 0.2128 = 0.7872`` for cold-day break-even at ``tp = 5``).
    If no threshold clears the bound with ``>= min_analogues`` support, returns
    ``max(scores_cal) + 1.0`` so the policy safely abstains.
    """
    s = np.asarray(scores_cal, dtype=np.float64)
    mx = np.asarray(max_x_cal, dtype=np.float64)
    valid = np.isfinite(s) & np.isfinite(mx)
    s, mx = s[valid], mx[valid]
    if s.size < min_analogues:
        return float(np.max(s) + 1.0) if s.size else 1.0

    miss = (mx < float(tp_level)).astype(np.float64)
    best_tau = float(np.max(s) + 1.0)
    for q in np.linspace(0.90, 0.998, 50):
        tau = float(np.quantile(s, q))
        sel = s >= tau
        n_sel = int(sel.sum())
        if n_sel < int(min_analogues):
            continue
        emp_fp = (float(miss[sel].sum()) + 1.0) / (n_sel + 1.0)
        rad = np.sqrt(np.log(1.0 / max(float(delta), 1e-6)) / (2.0 * n_sel))
        fp_ucb = emp_fp + 0.25 * rad
        if fp_ucb <= float(max_false_positive_rate):
            best_tau = min(best_tau, tau)
            break
    return best_tau


def estimate_competing_risks_hazards(
    features_df: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Competing-Risks Hazard Cascade: State A (TVL-drain rug) vs State B (runner).

    Uses first-minute microstructure covariates (``curve_inventory_exit_share``,
    ``curve_whale3_exit_share``, ``quote_reserve_depletion_rate``, ``hawkes_obi_60s``,
    ``amm_fresh_capital_ratio``) to estimate:
    - ``h_rug`` in ``[0, 1]``: probability hazard of an early liquidity rug-pull
    - ``h_runner`` in ``[0, 1]``: propensity score for sustained ballistic continuation
    """
    n = features_df.height
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    def _col(name: str, default: float = 0.0) -> np.ndarray:
        if name not in features_df.columns:
            return np.full(n, default, dtype=np.float64)
        arr = features_df[name].cast(pl.Float64).to_numpy()
        return np.where(np.isfinite(arr), arr, default)

    exit_sh = np.clip(_col("curve_inventory_exit_share", 0.0), 0.0, 1.0)
    whale_exit = np.clip(_col("curve_whale3_exit_share", 0.0), 0.0, 1.0)
    depletion = np.clip(_col("quote_reserve_depletion_rate", 0.0), 0.0, 1.0)
    obi = np.clip(_col("hawkes_obi_60s", 0.0), -1.0, 1.0)
    fresh = np.clip(_col("amm_fresh_capital_ratio", 0.5), 0.0, 1.0)

    rug_logit = -1.2 + 1.8 * exit_sh + 1.4 * whale_exit + 1.6 * depletion - 0.8 * obi
    runner_logit = -1.5 + 1.5 * fresh + 1.2 * np.maximum(obi, 0.0) - 1.5 * exit_sh - 1.2 * depletion
    return _sigmoid(rug_logit), _sigmoid(runner_logit)

