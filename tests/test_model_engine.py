"""Behavioural tests for the multi-level EV engine on synthetic cohorts."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.stats import spearmanr

from qaggle.metric import pnl_vectorized
from qaggle.model_engine import (
    FEE,
    LOSS_FLOOR,
    calibration_report,
    decide,
    fit_engine,
    predict,
)

LEVELS = (3.0, 5.0, 8.0, 10.0)


def _synthetic_cohort(n: int = 12_000, seed: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    x1 = z + 0.4 * rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = 0.5 * z + rng.normal(size=n)
    x4 = rng.normal(size=n)
    max_x = np.exp(0.4 + 0.8 * z + 0.8 * rng.normal(size=n))
    survival = 1.0 / (1.0 + np.exp(-z))
    final_x = max_x * np.exp(-(1.0 + 1.2 * (1.0 - survival) + 0.4 * rng.normal(size=n)))
    day = np.array([f"2026-09-{d:02d}" for d in (np.arange(n) % 12) + 1])
    return pl.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x4": x4,
            "max_x": max_x,
            "final_x": final_x,
            "day": day,
        }
    )


@pytest.fixture(scope="module")
def cohort() -> tuple[object, pl.DataFrame, pl.DataFrame]:
    df = _synthetic_cohort()
    cut = int(0.7 * df.height)
    train, test = df.head(cut), df.tail(df.height - cut)
    engine = fit_engine(train, ["x1", "x2", "x3", "x4"], levels=LEVELS, seed=0)
    return engine, train, test


def test_best_ev_orders_payoff_and_take_precision(cohort):
    engine, _, test = cohort
    pred = predict(engine, test)
    tp = decide(test, engine, margin=0.0)
    max_x = test["max_x"].to_numpy()
    final_x = test["final_x"].to_numpy()

    realized_best = pnl_vectorized(pred["best_level"].to_numpy(), max_x, final_x)
    rho = spearmanr(pred["best_ev"].to_numpy(), realized_best).statistic
    assert rho > 0.15

    realized_take = pnl_vectorized(tp, max_x, final_x)
    taken = tp > 0
    assert taken.any()
    precision = float(np.mean(realized_take[taken] > 0.0))
    base_rate = float(np.mean(realized_best > 0.0))
    assert precision > base_rate


def test_miss_recovery_beats_constant_baseline(cohort):
    engine, train, test = cohort
    level = 5.0
    X_test = test.select(["x1", "x2", "x3", "x4"]).to_numpy()
    miss = (test["max_x"] < level).to_numpy()
    assert miss.sum() > 50

    true_miss = np.clip(
        np.maximum(test["final_x"].to_numpy() - 1.0 - FEE, LOSS_FLOOR),
        LOSS_FLOOR,
        level - 1.0 - FEE,
    )[miss]
    model_miss = np.clip(
        engine.miss_models[level].predict(X_test), LOSS_FLOOR, level - 1.0 - FEE
    )[miss]

    train_miss = (train["max_x"] < level).to_numpy()
    const_miss = np.clip(
        np.maximum(train["final_x"].to_numpy() - 1.0 - FEE, LOSS_FLOOR),
        LOSS_FLOOR,
        level - 1.0 - FEE,
    )[train_miss].mean()
    model_mae = float(np.mean(np.abs(model_miss - true_miss)))
    const_mae = float(np.mean(np.abs(const_miss - true_miss)))
    assert model_mae < const_mae


def test_calibration_slope_on_well_specified_data(cohort):
    engine, _, test = cohort
    report = calibration_report(engine, test)
    slope = report[8.0]["slope"]
    assert 0.7 <= slope <= 1.3
    assert report[8.0]["brier"] < 0.15


def test_two_fits_with_same_seed_are_identical(cohort):
    engine, train, test = cohort
    engine_again = fit_engine(train, ["x1", "x2", "x3", "x4"], levels=LEVELS, seed=0)
    pred_a = predict(engine, test)
    pred_b = predict(engine_again, test)
    for level in LEVELS:
        tag = f"{level:g}"
        assert np.array_equal(
            pred_a[f"p_{tag}"].to_numpy(), pred_b[f"p_{tag}"].to_numpy()
        )
        assert np.array_equal(
            pred_a[f"ev_{tag}"].to_numpy(), pred_b[f"ev_{tag}"].to_numpy()
        )
    assert np.array_equal(pred_a["best_level"].to_numpy(), pred_b["best_level"].to_numpy())
    assert np.array_equal(pred_a["best_ev"].to_numpy(), pred_b["best_ev"].to_numpy())
