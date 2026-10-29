"""Tests for the abstention head: range, determinism, and identity fallback."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from qaggle.model_engine import (
    abstention_scores,
    decide,
    fit_abstention,
    fit_engine,
    predict,
)
from tests.test_model_engine import LEVELS, _synthetic_cohort


@pytest.fixture(scope="module")
def setup() -> tuple[object, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    df = _synthetic_cohort()
    cut = int(0.7 * df.height)
    train, test = df.head(cut), df.tail(df.height - cut)
    engine = fit_engine(train, ["x1", "x2", "x3", "x4"], levels=LEVELS, seed=0)
    calib_days = sorted(train["day"].unique().to_list())[-3:]
    calib = train.filter(pl.col("day").is_in(calib_days))
    return engine, calib, test, train


def test_abstention_probabilities_within_unit_interval(setup):
    engine, calib, test, _ = setup
    head = fit_abstention(engine, calib)
    scores = abstention_scores(engine, head, test)
    for level, s in scores.items():
        assert np.isfinite(s).all()
        assert (s >= 0.0).all() and (s <= 1.0).all()
    assert 0.0 <= head.threshold <= 1.0


def test_two_fits_with_same_seed_are_identical(setup):
    engine, calib, test, _ = setup
    head_a = fit_abstention(engine, calib, seed=7)
    head_b = fit_abstention(engine, calib, seed=7)
    scores_a = abstention_scores(engine, head_a, test)
    scores_b = abstention_scores(engine, head_b, test)
    for level in LEVELS:
        assert np.array_equal(scores_a[level], scores_b[level])
    assert head_a.threshold == head_b.threshold
    tp_a = decide(test, engine, 0.0, abstention=head_a)
    tp_b = decide(test, engine, 0.0, abstention=head_b)
    assert np.array_equal(tp_a, tp_b)


def test_no_fit_is_identity_no_gate(setup):
    from qaggle.model_engine import AbstentionHead

    engine, _, test, _ = setup
    plain = decide(test, engine, 0.0)
    explicit_none = decide(test, engine, 0.0, abstention=None)
    empty_head = AbstentionHead(levels=LEVELS, heads={}, threshold=0.5, seed=0)
    with_empty_head = decide(test, engine, 0.0, abstention=empty_head)
    assert np.array_equal(plain, explicit_none)
    assert np.array_equal(plain, with_empty_head)
    pred = predict(engine, test)
    ungated = np.where(pred["best_ev"].to_numpy() > 0.0,
                       pred["best_level"].to_numpy(), 0.0).astype(np.int64)
    assert np.array_equal(plain, ungated)

