"""Tests for the pre-registered validation statistics (tools/eval/validation.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "eval"))

import validation as V  # noqa: E402


def _daily_series() -> np.ndarray:
    return np.array(
        [1.0, -1.0, 2.0, 0.0, 3.0, -2.0, 1.0, 0.5, -0.5, 1.2, 0.0, -0.3, 2.1, -1.1]
    )


def test_stationary_bootstrap_is_deterministic_for_a_fixed_seed():
    x = _daily_series()
    first = V.stationary_bootstrap_sum(x, block=1, n_resamples=2000, seed=12345)
    second = V.stationary_bootstrap_sum(x, block=1, n_resamples=2000, seed=12345)
    assert first == second
    assert first["lcb"] <= first["median"]
    assert 0.0 <= first["p_nonpositive"] <= 1.0


def test_stationary_bootstrap_changes_with_seed():
    x = _daily_series()
    a = V.stationary_bootstrap_sum(x, block=1, n_resamples=500, seed=1)
    b = V.stationary_bootstrap_sum(x, block=1, n_resamples=500, seed=2)
    assert a["median"] != b["median"] or a["mean"] != b["mean"]


def test_pbo_high_on_pure_noise():
    # Three fixed pure-noise matrices (16 trials x 48 days); CSCV cannot find a
    # persistent winner, so the IS winner lands below the OOS median most of the time.
    for rng_seed in (0, 2, 8):
        perf = np.random.default_rng(rng_seed).normal(size=(16, 48))
        result = V.pbo_cscv(perf, s_blocks=8)
        assert result["n_combinations"] == 70
        assert result["pbo"] > 0.5, (rng_seed, result["pbo"])


def test_pbo_low_on_persistent_edge():
    perf = np.random.default_rng(1).normal(size=(16, 48))
    perf[0] += 3.0
    result = V.pbo_cscv(perf, s_blocks=8)
    assert result["pbo"] < 0.2, result["pbo"]


def test_pbo_undefined_with_one_trial():
    result = V.pbo_cscv(np.zeros((1, 14)), s_blocks=8)
    assert result["pbo"] is None


def test_deflated_check_flags_noise_and_passes_persistent_edge():
    noise = np.random.default_rng(0).normal(size=(10, 14))
    assert V.deflated_check(noise)["deflated_ok"] is False

    edge = np.random.default_rng(0).normal(size=(10, 14)) * 0.5 + 3.0
    assert V.deflated_check(edge)["deflated_ok"] is True


def test_deflated_check_is_deterministic():
    noise = np.random.default_rng(7).normal(size=(6, 14))
    assert V.deflated_check(noise) == V.deflated_check(noise)


def test_paired_deltas_are_zero_when_seeds_are_identical():
    daily = np.tile(_daily_series(), (3, 1))
    deltas = V.paired_deltas(daily)
    assert len(deltas) == 2
    for row in deltas:
        assert row["mean_delta"] == 0.0
        assert row["folds_won"] == 0


def test_seed_summary_counts_per_seed_totals():
    daily = np.array([[1.0, 2.0], [-1.0, 1.0], [0.5, -2.0]])
    summary = V.seed_summary(daily)
    assert summary["per_seed_total"] == [3.0, 0.0, -1.5]
    assert summary["positive_seeds"] == 1
    assert summary["n_seeds"] == 3
