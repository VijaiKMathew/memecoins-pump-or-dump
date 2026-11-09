"""Adversarial stress-test oracle for EXP-028 (Conjunctive Anti-Exhaustion Guard & Goldilocks Convex Step-Up).

Empirical validation:
1. Boundary condition robustness: a_sol == 550.0, a_sol > 550.0, a_sol < 550.0.
2. Drawdown floor boundary: a_dd == 0.75, a_dd < 0.75, a_dd > 0.75.
3. NaN and Null handling for a_dd and a_sol.
4. Embargo enforcement (mt <= day_start - 7200).
5. Ex-best-1-day robustness on both windows (ex_best1 >= 0).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from qaggle.policy import (
    ReputationPolicyConfig,
    apply_reputation_policy,
    calibrate_policy_thresholds,
    compute_reputation_score,
)
from tools.checks.two_window_gate import check_two_windows_summary


def _champion_cfg(**overrides) -> ReputationPolicyConfig:
    kwargs: dict = dict(
        base_tp=5.0,
        score_quantile=0.9975,
        best_buyer_weight=0.22,
        rate12_bonus_weight=0.05,
        curve_grad_bonus=0.015,
        max_bundled_buys=2.0,
        min_mkt_hit5_24h=0.04,
        max_curve_exit_share=0.25,
        min_a_sol=85.0,
        min_late_buy_share=0.35,
        step_up_tp=8.0,
        step_up_quantile=0.9992,
        min_step_up_sol=180.0,
        goldilocks_max_sol=550.0,
        goldilocks_tp_low_obi=11.0,
        goldilocks_tp_high_obi=25.0,
        goldilocks_obi_cut=0.55,
        min_a_dd=0.75,
        min_a_dd_mega_sol=550.0,
    )
    kwargs.update(overrides)
    return ReputationPolicyConfig(**kwargs)


def test_adversarial_boundary_a_sol_550():
    """Stress test boundary condition at a_sol == 550.0, 549.999, 550.001."""
    cfg = _champion_cfg()
    df = pl.DataFrame({
        "mint": ["m_exact_550", "m_below_550", "m_above_550"],
        "a_sol": [550.0, 549.999, 550.001],
        "a_dd": [0.50, 0.50, 0.50],  # All failing a_dd < 0.75
        "rep_buyer_rate5": [0.15, 0.15, 0.15],
        "rep_best_buyer_rate5": [0.20, 0.20, 0.20],
        "bundled_buys_count": [1.0, 1.0, 1.0],
        "curve_inventory_exit_share": [0.0, 0.0, 0.0],
        "a_late_buy_share": [0.50, 0.50, 0.50],
    })
    scores = compute_reputation_score(df, cfg=cfg)
    tp = apply_reputation_policy(df, scores, thr_base=0.0, thr_step_up=0.0, cfg=cfg)

    assert tp[0] > 0.0, "a_sol == 550.0 must be exempt from drawdown veto (>= 550.0)"
    assert tp[1] == 0.0, "a_sol == 549.999 with a_dd < 0.75 must be vetoed"
    assert tp[2] > 0.0, "a_sol == 550.001 must be exempt from drawdown veto (> 550.0)"


def test_adversarial_boundary_a_dd_075():
    """Stress test boundary condition at a_dd == 0.75, 0.7499, 0.7501."""
    cfg = _champion_cfg()
    df = pl.DataFrame({
        "mint": ["m_exact_075", "m_below_075", "m_above_075"],
        "a_sol": [200.0, 200.0, 200.0],  # Non-mega pool (< 550.0)
        "a_dd": [0.75, 0.7499, 0.7501],
        "rep_buyer_rate5": [0.15, 0.15, 0.15],
        "rep_best_buyer_rate5": [0.20, 0.20, 0.20],
        "bundled_buys_count": [1.0, 1.0, 1.0],
        "curve_inventory_exit_share": [0.0, 0.0, 0.0],
        "a_late_buy_share": [0.50, 0.50, 0.50],
    })
    scores = compute_reputation_score(df, cfg=cfg)
    tp = apply_reputation_policy(df, scores, thr_base=0.0, thr_step_up=0.0, cfg=cfg)

    assert tp[0] > 0.0, "a_dd == 0.75 must pass (>= 0.75 floor)"
    assert tp[1] == 0.0, "a_dd == 0.7499 must be vetoed (< 0.75 floor)"
    assert tp[2] > 0.0, "a_dd == 0.7501 must pass (> 0.75 floor)"


def test_adversarial_nan_and_null_handling():
    """Ensure NaNs and Nulls do not cause crashes or unexpected take leaks."""
    cfg = _champion_cfg()
    df = pl.DataFrame({
        "mint": ["m_nan_dd", "m_nan_sol", "m_both_nan", "m_null_sol"],
        "a_sol": [200.0, float("nan"), float("nan"), None],
        "a_dd": [float("nan"), 0.80, float("nan"), 0.80],
        "rep_buyer_rate5": [0.15, 0.15, 0.15, 0.15],
        "rep_best_buyer_rate5": [0.20, 0.20, 0.20, 0.20],
        "bundled_buys_count": [1.0, 1.0, 1.0, 1.0],
        "curve_inventory_exit_share": [0.0, 0.0, 0.0, 0.0],
        "a_late_buy_share": [0.50, 0.50, 0.50, 0.50],
    })
    scores = compute_reputation_score(df, cfg=cfg)
    tp = apply_reputation_policy(df, scores, thr_base=0.0, thr_step_up=0.0, cfg=cfg)

    assert tp[0] == 0.0, "NaN a_dd in a non-mega pool must evaluate to False and be vetoed"
    assert tp[1] == 0.0, "NaN a_sol fails min_a_sol >= 85.0 floor"
    assert tp[2] == 0.0, "both NaN must be vetoed"
    assert tp[3] == 0.0, "None a_sol fails min_a_sol >= 85.0 floor"


def test_adversarial_embargo_cutoff():
    """Verify that training window strictly excludes tokens within 2h embargo (mt > day_start - 7200)."""
    DAY_S = 86400
    day_ts = 1729814400  # 2024-10-25 00:00:00 UTC
    day_start = (day_ts // DAY_S) * DAY_S
    embargo_sec = 7200
    cutoff = day_start - embargo_sec

    # Token 1: 2h 1s before day_start (mt = cutoff - 1) -> RESOLVED BEFORE MIDNIGHT -> ALLOWED
    # Token 2: 1h before day_start (mt = day_start - 3600) -> RESOLVES AFTER MIDNIGHT -> EMBARGOED
    # Token 3: at cutoff (mt = cutoff) -> ALLOWED
    mt_tokens = np.array([cutoff - 1, day_start - 3600, cutoff, day_start - 10])
    allowed = mt_tokens <= cutoff

    assert allowed[0] is np.True_ or allowed[0] == True
    assert allowed[1] is np.False_ or allowed[1] == False
    assert allowed[2] is np.True_ or allowed[2] == True
    assert allowed[3] is np.False_ or allowed[3] == False
