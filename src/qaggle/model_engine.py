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
  made monotone non-increasing across levels with a cumulative minimum;
* a calibrated abstention head, fitted on a trailing calibration frame, that
  predicts ``P(reach of the level a policy selects)`` from rank-transformed
  per-level probabilities plus the two strongest raw features (by
  calibration-day AUC) and gates takes at a fixed threshold.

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

``fit_abstention(engine, calib_df)``
    Fit the abstention head on a labelled calibration frame (trailing days).
    Returns an :class:`AbstentionHead` whose ``threshold`` is the
    calibration-day median abstention probability, so the calibration-day
    take-rate is halved relative to the ungated policy (the "budget-matching"
    gate, kept deliberately simple).

``abstention_scores(engine, head, df, pred=None)``
    Return ``{level: abstention_p}`` calibrated probabilities per level.

``decide(df, engine, margin, abstention=None, min_abstain_p=0.0)``
    Return integer ``tp`` values as before; when ``abstention`` is given a
    take additionally requires ``abstention_p > max(threshold,
    min_abstain_p)``.  ``abstention=None`` (or a head that was never fitted)
    is the identity -- no gate.

``calibration_report(engine, df)``
    Return ``{level: {brier, slope, intercept, n, base_rate}}`` for ``df``.

Design constraints: no test-time fitting, no ``scale_pos_weight``, no
absolute-probability or rank cuts inside the engine itself, fixed seeds and
rounds, so the same seed reproduces identical predictions.  Ranking/quantile
thresholds and per-day take budgets live in the *policy layer*
(``tools/eval/full_pipeline.py``), never here.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

FEE: float = 0.3
LOSS_FLOOR: float = -1.0
DEFAULT_LEVELS: tuple[float, ...] = (3.0, 5.0, 8.0, 10.0)
CAL_DAY_FRACTION: float = 0.2
MIN_CAL_ROWS: int = 50
EPS: float = 1e-6

CLF_ROUNDS: int = 300
REG_ROUNDS: int = 300
NUM_THREADS: int = 4

ABSTENTION_SEED: int = 7
ABSTENTION_L2: float = 1.0
ABSTENTION_TOP_K: int = 2


@dataclass(frozen=True)
class ModelEngine:
    """Fitted engine. Treat as immutable; reuse across prediction frames."""

    levels: tuple[float, ...]
    feature_cols: tuple[str, ...]
    classifiers: dict[float, object]
    miss_models: dict[float, object]
    platt: dict[float, tuple[float, float]]
    seed: int


@dataclass(frozen=True)
class LevelAbstention:
    """One calibrated logistic gate for a single reach level."""

    level: float
    feature_cols: tuple[str, ...]
    coefs: np.ndarray
    intercept: float
    center: np.ndarray
    scale: np.ndarray
    platt: tuple[float, float]


@dataclass(frozen=True)
class AbstentionHead:
    """Per-level abstention gates fitted on a trailing calibration frame.

    ``threshold`` is the median calibration-day abstention probability over
    tokens selected by the engine's own EV rule; a take must clear it (or the
    ``min_abstain_p`` floor, whichever is higher), halving the calibration-day
    take-rate in the spirit of a fixed take budget without looking at the
    eval day.
    """

    levels: tuple[float, ...]
    heads: dict[float, LevelAbstention]
    threshold: float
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


def decide(
    df: pl.DataFrame,
    engine: ModelEngine,
    margin: float,
    abstention: AbstentionHead | None = None,
    min_abstain_p: float = 0.0,
) -> np.ndarray:
    """Return integer tp values: 0 when ``best_ev <= margin`` else best level.

    With ``abstention`` fitted, a take additionally requires the calibrated
    abstention probability of the selected level to exceed
    ``max(head.threshold, min_abstain_p)``.  ``abstention=None`` is the
    identity (no gate).
    """
    pred = predict(engine, df)
    best_ev = pred["best_ev"].to_numpy()
    best_level = pred["best_level"].to_numpy()
    take = best_ev > float(margin)
    if abstention is not None:
        scores = abstention_scores(engine, abstention, df, pred=pred)
        take &= abstention_pass(abstention, scores, best_level, min_abstain_p)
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


def auc_score(scores: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUC with average-rank tie handling; NaN iff no positives."""
    y = np.asarray(y, dtype=np.int32)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(np.asarray(scores, dtype=np.float64), method="average")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _rank_cols(p_matrix: np.ndarray) -> np.ndarray:
    """Per-column in-frame rank scaled to (0, 1): rank/(n+1). Deterministic."""
    n = p_matrix.shape[0]
    out = np.empty_like(p_matrix, dtype=np.float64)
    for j in range(p_matrix.shape[1]):
        out[:, j] = rankdata(p_matrix[:, j], method="average") / (n + 1.0)
    return out


def _multivariate_logistic_fit(
    X: np.ndarray, y: np.ndarray, l2: float = ABSTENTION_L2
) -> tuple[np.ndarray, float]:
    """Logistic regression on standardised features via L-BFGS-B (no RNG)."""
    d = X.shape[1]
    if y.size < 2 * MIN_CAL_ROWS or np.unique(y).size < 2:
        rate = float(np.clip(y.mean() if y.size else 0.5, EPS, 1.0 - EPS))
        return np.zeros(d), float(np.log(rate / (1.0 - rate)))

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(X @ theta[:-1] + theta[-1], -30.0, 30.0)
        mu = expit(eta)
        nll = np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * l2 * np.sum(theta[:-1] ** 2)
        grad = np.concatenate([(mu - y) @ X - l2 * theta[:-1], [np.sum(mu - y)]])
        return float(nll), grad

    result = minimize(
        objective,
        np.zeros(d + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 300},
    )
    if not np.isfinite(result.x).all():
        return np.zeros(d), float(np.log(np.clip(y.mean(), EPS, 1.0 - EPS) / (1.0 - np.clip(y.mean(), EPS, 1.0 - EPS))))
    return np.asarray(result.x[:-1], dtype=np.float64), float(result.x[-1])


def _standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.nanmean(X, axis=0)
    scale = np.nanstd(X, axis=0)
    center = np.where(np.isfinite(center), center, 0.0)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    Xs = (X - center) / scale
    Xs[~np.isfinite(Xs)] = 0.0
    return Xs, center, scale


def _top2_raw_features(
    X_raw: np.ndarray, names: tuple[str, ...], y: np.ndarray
) -> tuple[str, ...]:
    aucs = [(auc_score(X_raw[:, j], y), names[j]) for j in range(len(names))]
    aucs = [a for a in aucs if np.isfinite(a[0])]
    aucs.sort(key=lambda t: (-t[0], t[1]))
    return tuple(name for _, name in aucs[:ABSTENTION_TOP_K])


def fit_abstention(
    engine: ModelEngine,
    calib_df: pl.DataFrame,
    seed: int | None = None,
    pred: pl.DataFrame | None = None,
) -> AbstentionHead:
    """Fit calibrated per-level abstention gates on a labelled calibration frame.

    ``calib_df`` must contain labelled rows (``max_x``) strictly from
    calibration days -- never the evaluation day.  For each level the gate is
    a logistic classifier on rank-transformed per-level probabilities plus the
    two strongest raw features (calibration-day AUC), Platt-calibrated on the
    same frame.  The final ``threshold`` is the median calibrated
    abstention probability over tokens selected by the engine's EV rule.
    Deterministic: dense optimiser from a zero start, fixed seed arg.
    """
    if seed is None:
        seed = ABSTENTION_SEED
    if "day" not in calib_df.columns:
        raise ValueError("calib_df needs a 'day' column")
    if calib_df.height < 2 * MIN_CAL_ROWS:
        raise ValueError(f"calib_df too small: {calib_df.height} rows")
    if pred is None:
        pred = predict(engine, calib_df)

    mx, _ = _labels(calib_df)
    p_matrix = np.column_stack(
        [pred[f"p_{_level_tag(level)}"].to_numpy() for level in engine.levels]
    )
    rank_p = _rank_cols(p_matrix)
    raw_matrix = _matrix(calib_df, engine.feature_cols)
    raw_names = tuple(engine.feature_cols)

    heads: dict[float, LevelAbstention] = {}
    for i, level in enumerate(engine.levels):
        y = (mx >= level).astype(np.float64)
        top_cols = _top2_raw_features(raw_matrix, raw_names, y)
        raw = raw_matrix[:, [raw_names.index(c) for c in top_cols]].astype(np.float64)
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        raw_s, center, scale = _standardize(raw)
        X = np.column_stack([rank_p, raw_s])
        coefs, intercept = _multivariate_logistic_fit(X, y)
        p_gate = expit(np.clip(X @ coefs + intercept, -30.0, 30.0))
        platt = _platt_fit(p_gate, y)
        heads[level] = LevelAbstention(
            level=level,
            feature_cols=top_cols,
            coefs=coefs,
            intercept=float(intercept),
            center=center,
            scale=scale,
            platt=platt,
        )

    scores = abstention_scores(engine, AbstentionHead(
        levels=engine.levels, heads=heads, threshold=0.5, seed=int(seed)
    ), calib_df, pred=pred)
    selected = pred["best_level"].to_numpy()
    abst_sel = np.empty(calib_df.height)
    for level in engine.levels:
        sel = selected == float(level)
        abst_sel[sel] = scores[level][sel]
    threshold = float(np.median(abst_sel)) if abst_sel.size else 0.5
    return AbstentionHead(
        levels=engine.levels,
        heads=heads,
        threshold=threshold,
        seed=int(seed),
    )


def abstention_scores(
    engine: ModelEngine,
    head: AbstentionHead,
    df: pl.DataFrame,
    pred: pl.DataFrame | None = None,
) -> dict[float, np.ndarray]:
    """Calibrated per-level abstention probabilities for every row of ``df``."""
    if pred is None:
        pred = predict(engine, df)
    if not head.heads:
        return {level: np.ones(pred.height, dtype=np.float64) for level in engine.levels}
    p_matrix = np.column_stack(
        [pred[f"p_{_level_tag(level)}"].to_numpy() for level in engine.levels]
    )
    rank_p = _rank_cols(p_matrix)
    raw_matrix = _matrix(df, engine.feature_cols)
    out: dict[float, np.ndarray] = {}
    for level in engine.levels:
        la = head.heads[level]
        raw_cols = [engine.feature_cols.index(c) for c in la.feature_cols]
        raw = raw_matrix[:, raw_cols].astype(np.float64)
        raw = (np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0) - la.center) / la.scale
        raw[~np.isfinite(raw)] = 0.0
        X = np.column_stack([rank_p, raw])
        z = expit(np.clip(X @ la.coefs + la.intercept, -30.0, 30.0))
        out[level] = np.clip(_platt_apply(z, la.platt), 0.0, 1.0)
    return out


def abstention_pass(
    head: AbstentionHead,
    scores: dict[float, np.ndarray],
    selected_levels: np.ndarray,
    min_abstain_p: float = 0.0,
) -> np.ndarray:
    """Boolean mask: take allowed only where abstention_p clears the gate.

    The gate is ``max(head.threshold, min_abstain_p)`` -- the fixed
    calibration-day median, overridable upward by an absolute floor that is
    set before the eval day is scored.
    """
    if head.heads == {}:
        return np.ones(len(selected_levels), dtype=bool)
    gate = head.threshold if float(min_abstain_p) <= 0.0 else max(head.threshold, float(min_abstain_p))
    n = len(selected_levels)
    ap = np.full(n, np.nan)
    for level in head.levels:
        sel = selected_levels == float(level)
        ap[sel] = scores[level][sel]
    if np.isnan(ap).any():
        raise ValueError("selected level has no abstention scores")
    return ap > gate
