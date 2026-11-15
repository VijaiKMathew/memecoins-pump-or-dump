"""The shared policy core: scale-stable score and shift-robust cut."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from qaggle.policy_core import (
    SCORE_WEIGHTS,
    compute_scores,
    precision_cut,
    scale_invariant_score,
    tail_precision,
)


def test_scale_invariant_score_recovers_the_known_participant_mean() -> None:
    """Two tokens with the same underlying reputation but different roster
    dilution must get the SAME scale-invariant score."""
    known = pl.DataFrame({
        "rep_buyer_rate5": [0.20],
        "rep_known_share": [0.5],
    })
    diluted = pl.DataFrame({
        "rep_buyer_rate5": [0.10],
        "rep_known_share": [0.25],
    })
    assert scale_invariant_score(known)[0] == pytest.approx(0.40, abs=1e-9)
    assert scale_invariant_score(diluted)[0] == pytest.approx(0.40, abs=1e-9)


def test_compute_scores_emits_both_score_variants() -> None:
    df = pl.DataFrame({
        "rep_buyer_rate5": [0.10, 0.20],
        "rep_best_buyer_rate5": [0.05, 0.10],
        "rep_buyer_rate12": [0.01, 0.02],
        "rep_known_share": [0.5, 1.0],
    })
    out = compute_scores(df)
    assert "score" in out.columns and "score_known" in out.columns
    assert out["score"].to_list() == [
        0.10 + SCORE_WEIGHTS["best"] * 0.05 + SCORE_WEIGHTS["rate12"] * 0.01,
        0.20 + SCORE_WEIGHTS["best"] * 0.10 + SCORE_WEIGHTS["rate12"] * 0.02,
    ]


def test_precision_cut_finds_the_lowest_score_reaching_target_precision() -> None:
    scores = np.array([0.01, 0.02, 0.03, 0.10, 0.12, 0.50])
    hits = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    cut = precision_cut(scores, hits, target_precision=0.9, min_tokens=2)
    assert cut == 0.10
    assert tail_precision(scores, hits, cut) >= 0.9


def test_precision_cut_returns_none_when_the_curve_is_too_flat() -> None:
    scores = np.array([0.01, 0.02, 0.03])
    hits = np.array([0, 0, 0], dtype=float)
    assert precision_cut(scores, hits, target_precision=0.5, min_tokens=5) is None


def test_precision_cut_never_splits_a_tied_score_group() -> None:
    """A cut that splits a tie group admits more tokens than the validated precision.

    Without the group-boundary constraint this case returns 0.19, whose realised
    precision is 0.80 - below the 0.90 target it was accepted for.
    """
    scores = np.array([0.20, 0.20, 0.20, 0.19, 0.19])
    hits = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    cut = precision_cut(scores, hits, target_precision=0.9, min_tokens=2)
    assert cut == 0.20
    assert tail_precision(scores, hits, cut) >= 0.9


def test_precision_cut_keeps_its_training_precision() -> None:
    train_scores = np.array([0.10, 0.11, 0.12, 0.20, 0.22, 0.24] * 20)
    train_hits = (train_scores >= 0.20).astype(float)
    cut = precision_cut(train_scores, train_hits, target_precision=0.9, min_tokens=20)
    assert cut is not None
    assert tail_precision(train_scores, train_hits, cut) >= 0.9


def test_percentile_cut_drifts_with_the_distribution_but_precision_cut_does_not() -> None:
    train_scores = np.array([0.10, 0.11, 0.12, 0.20, 0.22, 0.24] * 20)
    train_hits = (train_scores >= 0.20).astype(float)
    shifted = train_scores * 0.6        # the market's score scale drifts down

    pct_before = float(np.quantile(train_scores, 0.9))
    pct_after = float(np.quantile(shifted, 0.9))
    assert pct_after < pct_before        # the percentile cut follows the drift

    # The precision cut is derived from labels, so it still selects a tail whose
    # precision meets the target after the shift.
    cut = precision_cut(shifted, train_hits, target_precision=0.9, min_tokens=20)
    assert cut is not None
    assert tail_precision(shifted, train_hits, cut) >= 0.9


def test_lowering_the_target_lowers_the_cut_monotonically() -> None:
    scores = np.array([0.10, 0.11, 0.12, 0.20, 0.22, 0.24] * 20)
    hits = (scores >= 0.20).astype(float)
    strict = precision_cut(scores, hits, target_precision=0.99, min_tokens=20)
    loose = precision_cut(scores, hits, target_precision=0.5, min_tokens=20)
    assert strict is not None and loose is not None
    assert strict >= loose
