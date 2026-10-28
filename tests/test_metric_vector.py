"""Vectorized PnL must match the scalar metric on valid decisions."""

from __future__ import annotations

import numpy as np
import pytest

from qaggle.metric import pnl_single, pnl_vectorized


def test_vectorized_matches_scalar_on_10k_random_triples():
    rng = np.random.default_rng(42)
    n = 10_000
    tp = rng.choice(
        np.array([0.0, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 20.0, 50.0, 100.0]),
        size=n,
    )
    max_x = rng.lognormal(mean=0.0, sigma=1.0, size=n)
    final_x = rng.lognormal(mean=-0.7, sigma=0.8, size=n)

    expected = np.array(
        [pnl_single(float(t), float(mx), float(fx)) for t, mx, fx in zip(tp, max_x, final_x)]
    )
    actual = pnl_vectorized(tp, max_x, final_x)

    assert np.allclose(actual, expected, atol=1e-9, rtol=0.0)


def test_vectorized_accepts_lists_and_handles_skip():
    actual = pnl_vectorized([0, 5], [10.0, 10.0], [0.5, 0.5])
    assert np.allclose(actual, [0.0, 3.7], atol=1e-9, rtol=0.0)


def test_vectorized_boundaries_and_out_of_range_behavior():
    # Inclusive TP bounds match the scalar function.
    assert pnl_vectorized([3.0, 100.0], [3.0, 100.0], [0.0, 0.0]).tolist() == [1.7, 98.7]
    assert pnl_single(3.0, 3.0, 0.0) == 1.7
    assert pnl_single(100.0, 100.0, 0.0) == 98.7

    # The scalar rejects out-of-range positive tp; the vectorized helper follows
    # the competition payoff formula so array sweeps can include boundary values.
    with pytest.raises(ValueError):
        pnl_single(101.0, 200.0, 10.0)

    # tp <= 0 is a skip, including negative sentinels.
    assert pnl_vectorized([-1.0, 0.0], [200.0, 200.0], [10.0, 10.0]).tolist() == [0.0, 0.0]
    # tp > 100 uses the same win/miss formula as the scalar payoff.
    assert np.allclose(
        pnl_vectorized([101.0, 101.0], [200.0, 50.0], [10.0, 10.0]),
        [99.7, 8.7],
        atol=1e-9,
        rtol=0.0,
    )
