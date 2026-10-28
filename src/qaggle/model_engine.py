"""Deterministic multi-level reach + conditional miss-recovery EV engine.

The engine scores a resolved-or-live token snapshot and picks a take-profit
level.  It combines, for every level ``L`` in ``levels``:

* ``P(max_x >= L)`` -- a LightGBM binary reach classifier (one seed, fixed
  rounds, no ``scale_pos_weight``);
* ``E[max(final_x - 1.3, -1) | max_x < L]`` -- a LightGBM regressor trained
  only on rows that miss ``L`` (the conditional miss-recovery model), with
  predictions clipped to ``[-1, L - 1.3]``;
* Platt calibration of each reach probability, fitted on a caller-supplied
  calibration frame (by default the last 20% of days in ``train_df``), then
  made monotone non-increasing across levels with a cumulative minimum.

Expected value per level uses the competition payoff::

    EV(L) = p_L * (L - FEE - 1) + (1 - p_L) * h_L

where ``h_L`` is the conditional miss-recovery prediction.  ``best_level`` is
the arg-max level, and a token is taken when ``best_ev`` clears a margin.

Public API
----------
``fit_engine(train_df, feature_cols, levels=(3, 5, 8, 10), seed=0,
calibration_frame=None)``
    Fit and return a :class:`ModelEngine`.  ``train_df`` needs Polars columns
    ``max_x``, ``final_x`` and the requested features.  When
    ``calibration_frame`` is ``None`` the last 20% of days (row tail if no
    ``day`` column) are held out of model fitting and used for Platt scaling.

``predict(engine, df)``
    Return a Polars frame with ``p_<L>``, ``ev_<L>`` per level plus
    ``best_level``, ``best_ev`` and ``take`` (``best_ev > 0``).

``decide(df, engine, margin)``
    Return an integer NumPy array of ``tp`` values (``0`` or a level) where a
    token is taken only if its ``best_ev`` strictly exceeds ``margin``.

``calibration_report(engine, df)``
    Return ``{level: {brier, slope, intercept, n, base_rate}}`` for ``df``.

Design constraints: no test-time fitting, no ``scale_pos_weight``, no
quantile/rank cuts, fixed seeds and rounds, so the same seed reproduces
identical predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

FEE: float = 0.3
LOSS_FLOOR: float = -1.0
DEFAULT_LEVELS: tuple[float, ...] = (3.0, 5.0, 8.0, 10.0)
CAL_DAY_FRACTION: float = 0.2
MIN_CAL_ROWS: int = 50
EPS: float = 1e-6

CLF_ROUNDS: int = 300
REG_ROUNDS: int = 300
NUM_THREADS: int = 4


@dataclass(frozen=True)
class ModelEngine:
    """Fitted engine. Treat as immutable; reuse across prediction frames."""

    levels: tuple[float, ...]
    feature_cols: tuple[str, ...]
    classifiers: dict[float, object]
    miss_models: dict[float, object]
    platt: dict[float, tuple[float, float]]
    seed: int


class _ConstantBinary:
    def __init__(self, p: float) -> None:
        self.p = float(p)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        return np.column_stack([np.full(n, 1.0 - self.p), np.full(n, self.p)])


class _ConstantRegressor:
    def __init__(self, value: float) -> None:
        self.value = float(value)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.value)


def _level_tag(level: float) -> str:
    return f"{level:g}"


def _matrix(df: pl.DataFrame, feature_cols: tuple[str, ...]) -> np.ndarray:
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    X = df.select([pl.col(c).cast(pl.Float64) for c in feature_cols]).to_numpy()
    X = np.asarray(X, dtype=np.float32)
    X[~np.isfinite(X)] = np.nan
    return X


def _labels(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    for col in ("max_x", "final_x"):
        if col not in df.columns:
            raise ValueError(f"train frame needs a {col!r} column")
    mx = df["max_x"].cast(pl.Float64).to_numpy()
    fx = df["final_x"].cast(pl.Float64).to_numpy()
    if not (np.isfinite(mx).all() and np.isfinite(fx).all()):
        raise ValueError("max_x/final_x contain nulls or non-finite values")
    return mx, fx


def _logistic_fit(
    p_raw: np.ndarray, y: np.ndarray, a_bounds: tuple[float, float] = (1e-3, 50.0)
) -> tuple[float, float]:
    """Fit y ~ sigmoid(a * logit(p_raw) + b) with L-BFGS-B on log-loss."""
    if y.size < MIN_CAL_ROWS or np.unique(y).size < 2:
        return 1.0, 0.0
    x = np.log(np.clip(p_raw, EPS, 1.0 - EPS) / (1.0 - np.clip(p_raw, EPS, 1.0 - EPS)))
    y = np.asarray(y, dtype=np.float64)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = theta
        eta = np.clip(a * x + b, -30.0, 30.0)
        mu = expit(eta)
        nll = np.sum(np.logaddexp(0.0, eta) - y * eta)
        grad = np.array([np.sum((mu - y) * x), np.sum(mu - y)])
        return float(nll), grad

    result = minimize(
        objective,
        np.array([1.0, 0.0]),
        jac=True,
        method="L-BFGS-B",
        bounds=[a_bounds, (-50.0, 50.0)],
        options={"maxiter": 200},
    )
    a, b = (float(v) for v in result.x)
    if not (np.isfinite(a) and np.isfinite(b)):
        return 1.0, 0.0
    return a, b


def _platt_apply(p_raw: np.ndarray, params: tuple[float, float]) -> np.ndarray:
    a, b = params
    x = np.log(np.clip(p_raw, EPS, 1.0 - EPS) / (1.0 - np.clip(p_raw, EPS, 1.0 - EPS)))
    return 1.0 / (1.0 + np.exp(-np.clip(a * x + b, -30.0, 30.0)))


def _platt_fit(p_raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    return _logistic_fit(p_raw, y)


def _logistic_slope(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan"), float("nan")
    return _logistic_fit(p, y, a_bounds=(-50.0, 50.0))


def _calibration_split(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Core-train / calibration split: last 20% of days, else last 20% rows."""
    if "day" in df.columns and df["day"].n_unique() >= 2:
        days = sorted(df["day"].cast(pl.Utf8).unique().to_list())
        n_hold = max(1, int(round(CAL_DAY_FRACTION * len(days))))
        hold = set(days[-n_hold:])
        cal = df.filter(pl.col("day").cast(pl.Utf8).is_in(list(hold)))
        core = df.filter(~pl.col("day").cast(pl.Utf8).is_in(list(hold)))
        if core.height >= MIN_CAL_ROWS and cal.height >= MIN_CAL_ROWS:
            return core, cal
    n_hold = max(1, int(round(CAL_DAY_FRACTION * df.height)))
    return df.head(df.height - n_hold), df.tail(n_hold)


def _fit_classifier(X: np.ndarray, y: np.ndarray, seed: int) -> object:
    if y.size == 0 or np.unique(y).size < 2:
        return _ConstantBinary(float(y.mean()) if y.size else 0.0)
    model = lgb.LGBMClassifier(
        objective="binary",
        metric="binary_logloss",
        boosting_type="gbdt",
        n_estimators=CLF_ROUNDS,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=NUM_THREADS,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    model.fit(X, y)
    return model


def _fit_miss_regressor(X: np.ndarray, target: np.ndarray, seed: int) -> object:
    if target.size < 10 or float(np.var(target)) == 0.0:
        value = float(target.mean()) if target.size else LOSS_FLOOR
        return _ConstantRegressor(value)
    model = lgb.LGBMRegressor(
        objective="l2",
        metric="l2",
        boosting_type="gbdt",
        n_estimators=REG_ROUNDS,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=NUM_THREADS,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    model.fit(X, target)
    return model


def fit_engine(
    train_df: pl.DataFrame,
    feature_cols: list[str] | tuple[str, ...],
    levels: tuple[float, ...] = DEFAULT_LEVELS,
    seed: int = 0,
    calibration_frame: pl.DataFrame | None = None,
) -> ModelEngine:
    """Fit per-level reach classifiers, miss regressors and Platt calibration."""
    if not isinstance(train_df, pl.DataFrame):
        raise TypeError("train_df must be a polars.DataFrame")
    levels = tuple(sorted({float(level) for level in levels}))
    if not levels or any(level <= 1.0 for level in levels):
        raise ValueError("levels must be positive barriers above 1.0")
    if any(not float(level).is_integer() for level in levels):
        raise ValueError("levels must be whole-number take-profit targets")
    feature_cols = tuple(str(c) for c in feature_cols)
    if not feature_cols:
        raise ValueError("feature_cols must not be empty")
    if "max_x" not in train_df.columns or "final_x" not in train_df.columns:
        raise ValueError("train_df needs max_x and final_x columns")

    df = train_df.filter(
        pl.col("max_x").is_not_null()
        & pl.col("final_x").is_not_null()
        & pl.col("max_x").is_finite()
        & pl.col("final_x").is_finite()
    )
    if df.height < MIN_CAL_ROWS * 2:
        raise ValueError(f"need at least {MIN_CAL_ROWS * 2} resolved rows, got {df.height}")

    if calibration_frame is None:
        core, cal = _calibration_split(df)
    else:
        core, cal = df, calibration_frame.filter(
            pl.col("max_x").is_not_null()
            & pl.col("final_x").is_not_null()
            & pl.col("max_x").is_finite()
            & pl.col("final_x").is_finite()
        )

    X_core = _matrix(core, feature_cols)
    mx_core, fx_core = _labels(core)
    X_cal = _matrix(cal, feature_cols)
    mx_cal, _ = _labels(cal)
    miss_core = np.maximum(fx_core - 1.0 - FEE, LOSS_FLOOR)

    classifiers: dict[float, object] = {}
    miss_models: dict[float, object] = {}
    platt: dict[float, tuple[float, float]] = {}

    for level in levels:
        y = (mx_core >= level).astype(np.int32)
        clf = _fit_classifier(X_core, y, seed)
        classifiers[level] = clf

        miss_mask = mx_core < level
        miss_target = np.clip(miss_core[miss_mask], LOSS_FLOOR, level - 1.0 - FEE)
        if miss_mask.sum() >= 10:
            reg = _fit_miss_regressor(X_core[miss_mask], miss_target, seed)
        else:
            reg = _ConstantRegressor(float(miss_target.mean()) if miss_target.size else LOSS_FLOOR)
        miss_models[level] = reg

        p_raw_cal = clf.predict_proba(X_cal)[:, 1]
        y_cal = (mx_cal >= level).astype(np.int32)
        platt[level] = _platt_fit(p_raw_cal, y_cal)

    return ModelEngine(
        levels=levels,
        feature_cols=feature_cols,
        classifiers=classifiers,
        miss_models=miss_models,
        platt=platt,
        seed=int(seed),
    )


def miss_predictions(engine: ModelEngine, df: pl.DataFrame, level: float) -> np.ndarray:
    """Clipped conditional miss-recovery predictions E[payoff | max_x < L]."""
    level = float(level)
    if level not in engine.miss_models:
        raise KeyError(f"level {level:g} was not fitted")
    X = _matrix(df, engine.feature_cols)
    h = np.asarray(engine.miss_models[level].predict(X), dtype=np.float64)
    return np.clip(h, LOSS_FLOOR, level - 1.0 - FEE)


def predict(engine: ModelEngine, df: pl.DataFrame) -> pl.DataFrame:
    """Return per-level probabilities/EVs plus the best level and take flag."""
    X = _matrix(df, engine.feature_cols)
    out: dict[str, np.ndarray] = {}

    previous_p: np.ndarray | None = None
    for level in engine.levels:
        tag = _level_tag(level)
        p_raw = engine.classifiers[level].predict_proba(X)[:, 1]
        p = _platt_apply(p_raw, engine.platt[level])
        if previous_p is not None:
            p = np.minimum(p, previous_p)
        previous_p = p

        h = np.clip(
            np.asarray(engine.miss_models[level].predict(X), dtype=np.float64),
            LOSS_FLOOR,
            level - 1.0 - FEE,
        )
        ev = p * (level - 1.0 - FEE) + (1.0 - p) * h
        out[f"p_{tag}"] = p
        out[f"ev_{tag}"] = ev

    ev_matrix = np.column_stack([out[f"ev_{_level_tag(level)}"] for level in engine.levels])
    best_idx = np.argmax(ev_matrix, axis=1)
    best_ev = ev_matrix[np.arange(ev_matrix.shape[0]), best_idx]
    best_level = np.asarray(engine.levels, dtype=np.float64)[best_idx]

    out["best_level"] = best_level
    out["best_ev"] = best_ev
    out["take"] = best_ev > 0.0
    return pl.DataFrame(out)


def decide(df: pl.DataFrame, engine: ModelEngine, margin: float) -> np.ndarray:
    """Return integer tp values: 0 when ``best_ev <= margin`` else best level."""
    pred = predict(engine, df)
    best_ev = pred["best_ev"].to_numpy()
    best_level = pred["best_level"].to_numpy()
    take = best_ev > float(margin)
    return np.where(take, best_level, 0.0).astype(np.int64)


def calibration_report(engine: ModelEngine, df: pl.DataFrame) -> dict[float, dict[str, float]]:
    """Per-level Brier score and logistic calibration slope/intercept."""
    mx, _ = _labels(df)
    pred = predict(engine, df)
    report: dict[float, dict[str, float]] = {}
    for level in engine.levels:
        p = pred[f"p_{_level_tag(level)}"].to_numpy()
        y = (mx >= level).astype(np.float64)
        slope, intercept = _logistic_slope(p, y)
        report[level] = {
            "brier": float(np.mean((p - y) ** 2)),
            "slope": float(slope),
            "intercept": float(intercept),
            "n": int(y.size),
            "base_rate": float(y.mean()) if y.size else float("nan"),
        }
    return report
