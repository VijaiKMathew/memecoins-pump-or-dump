"""The shared policy core: scale-stable score, shift-robust cut, and v28 Swarm Command dual-track sleeves."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

try:
    import polars as pl
except ImportError:
    pl = None

from qaggle.policy_core import (
    SCORE_WEIGHTS,
    compressed_reserve_pocket_mask,
    compute_scores,
    detect_causal_sybil_regime,
    mega_pool_catch_mask,
    net_inflow_sleeve_mask,
    precision_cut,
    scale_invariant_score,
    tail_precision,
    zero_bundle_fast_curve_mask,
)


def _make_df(data: dict):
    if pl is not None:
        return pl.DataFrame(data)
    return pd.DataFrame(data)


def test_scale_invariant_score_recovers_the_known_participant_mean() -> None:
    """Two tokens with the same underlying reputation but different roster
    dilution must get the SAME scale-invariant score."""
    known = _make_df({
        "rep_buyer_rate5": [0.20],
        "rep_known_share": [0.5],
    })
    diluted = _make_df({
        "rep_buyer_rate5": [0.10],
        "rep_known_share": [0.25],
    })
    assert scale_invariant_score(known)[0] == pytest.approx(0.40, abs=1e-9)
    assert scale_invariant_score(diluted)[0] == pytest.approx(0.40, abs=1e-9)


def test_compute_scores_emits_both_score_variants() -> None:
    df = _make_df({
        "rep_buyer_rate5": [0.10, 0.20],
        "rep_best_buyer_rate5": [0.05, 0.10],
        "rep_buyer_rate12": [0.01, 0.02],
        "rep_known_share": [0.5, 1.0],
    })
    out = compute_scores(df)
    assert "score" in out.columns and "score_known" in out.columns
    assert list(out["score"]) == pytest.approx([
        0.10 + SCORE_WEIGHTS["best"] * 0.05 + SCORE_WEIGHTS["rate12"] * 0.01,
        0.20 + SCORE_WEIGHTS["best"] * 0.10 + SCORE_WEIGHTS["rate12"] * 0.02,
    ])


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
    shifted = train_scores * 0.6

    pct_before = float(np.quantile(train_scores, 0.9))
    pct_after = float(np.quantile(shifted, 0.9))
    assert pct_after < pct_before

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


def test_v28_causal_sybil_regime_and_sleeves() -> None:
    assert not detect_causal_sybil_regime(3.2, 0.015)
    assert detect_causal_sybil_regime(6.8, 0.015)
    assert detect_causal_sybil_regime(3.2, 0.008)

    l2b = net_inflow_sleeve_mask(
        score=np.array([0.135, 0.135, 0.110]),
        a_sol=np.array([30.0, 678.0, 30.0]),
        a_net_sol=np.array([12.0, 12.0, 12.0]),
        a_buy_share=np.array([0.75, 0.75, 0.75]),
        obi=np.array([0.45, 0.45, 0.45]),
        a_dd=np.array([0.92, 0.92, 0.92]),
        a_top1=np.array([0.18, 0.18, 0.18]),
        exit_share=np.array([0.05, 0.05, 0.05]),
        bundles=np.array([1.0, 1.0, 1.0]),
    )
    assert list(l2b) == [True, False, False]

    mega = mega_pool_catch_mask(
        raw_score=np.array([0.1373, 0.155, 0.120]),
        rep_buyer_rate12=np.array([0.0248, 0.018, 0.025]),
        a_sol=np.array([902.8, 1043.9, 1043.9]),
        a_net_sol=np.array([47.1, 62.8, 62.8]),
        a_buy_share=np.array([0.785, 0.785, 0.785]),
        obi=np.array([0.550, 0.528, 0.528]),
        exit_share=np.array([0.0, 0.0, 0.0]),
        a_wallets=np.array([282, 280, 280]),
        a_top1=np.array([0.123, 0.157, 0.157]),
        a_dd=np.array([0.880, 0.880, 0.880]),
        bundles=np.array([7.0, 7.0, 7.0]),
    )
    assert list(mega) == [True, False, False]

    l2c = compressed_reserve_pocket_mask(
        score=np.array([0.214, 0.214, 0.180]),
        cut=0.195,
        a_sol=np.array([77.6, 77.6, 77.6]),
        a_dd=np.array([0.945, 0.945, 0.945]),
        a_late_buy_share=np.array([0.599, 0.599, 0.500]),
        rep_buyer_rate12=np.array([0.0080, 0.0020, 0.0080]),
        rep_known_share=np.array([0.85, 0.85, 0.85]),
        exit_share=np.array([0.0, 0.0, 0.0]),
        obi=np.array([0.099, 0.099, 0.099]),
        bundles=np.array([7.0, 7.0, 7.0]),
    )
    assert list(l2c) == [True, False, False]

    zb = zero_bundle_fast_curve_mask(
        score=np.array([0.195, 0.150]),
        cut=0.175,
        bundles=np.array([0.0, 0.0]),
        c_duration=np.array([150.0, 150.0]),
        c_wallets=np.array([210.0, 210.0]),
        c_top1_share=np.array([0.03, 0.03]),
        a_sol=np.array([450.0, 450.0]),
        a_net_sol=np.array([35.0, 35.0]),
        a_wallets=np.array([400.0, 400.0]),
        a_top1=np.array([0.04, 0.04]),
        exit_share=np.array([0.10, 0.10]),
        a_dd=np.array([0.92, 0.92]),
    )
    assert list(zb) == [True, False]
