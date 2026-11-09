"""Pillar 2 (Luo WWW '26 anti-exhaustion) tests: global `min_a_dd` floor on base candidates.

The 2026-11-04 rotated day proved the failure mode: token `7xP2r...` graduated with
781 SOL volume / 213 buyers but a first-60s crash `a_dd = 0.53` (47% mid-minute dump),
stalling at 1.40x and costing -1.00 SOL. Every `a_dd`-relevant selection path must
require a minimum drawdown floor (`a_dd >= MIN_A_DD_FLOOR`), while preserving
100% batch invariance (F-08) and the default champion path (`None` = unchanged).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from qaggle.policy import (
    ReputationPolicyConfig,
    apply_reputation_policy,
    calibrate_policy_thresholds,
    compute_reputation_score,
)


def _base_cfg(**overrides) -> ReputationPolicyConfig:
    kwargs: dict = dict(
        base_tp=5.0,
        score_quantile=0.90,
        best_buyer_weight=0.2,
        max_bundled_buys=2.0,
    )
    kwargs.update(overrides)
    return ReputationPolicyConfig(**kwargs)


def _train_thresholds(cfg, eval_df: pl.DataFrame, step_quantile: bool = False) -> tuple[float, float | None]:
    """Calibrate from a fixed synthetic resolved training slice (never the eval frame)."""
    rng = np.random.default_rng(2026)
    train_scores = rng.uniform(0.02, 0.12, size=500)
    return calibrate_policy_thresholds(train_scores, cfg=cfg)


def _eval_frame(with_dd: bool = True) -> pl.DataFrame:
    data: dict = {
        "mint": ["m_deep_runner", "m_exhausted", "m_base_hit", "m_skip"],
        "rep_buyer_rate5": [0.15, 0.16, 0.112, 0.03],
        "rep_best_buyer_rate5": [0.20, 0.25, 0.05, 0.04],
        "bundled_buys_count": [1.0, 2.0, 2.0, 0.0],
        "a_sol": [250.0, 300.0, 100.0, 200.0],
    }
    # m_exhausted mirrors the 7xP2r... failure (781 SOL, 213 buyers, a_dd=0.53);
    # m_deep_runner is a healthy deep-pool breakout (a_dd=0.95).
    if with_dd:
        data["a_dd"] = [0.95, 0.53, 0.99, 1.0]
    return pl.DataFrame(data)


def test_min_a_dd_floor_blocks_exhausted_candidate():
    cfg = _base_cfg(min_a_dd=0.90)
    df = _eval_frame()
    scores = compute_reputation_score(df, cfg=cfg)
    thr_base, thr_step = _train_thresholds(cfg, df)
    tp = apply_reputation_policy(df, scores, thr_base, thr_step, cfg=cfg)
    assert tp[0] > 0.0      # healthy drawdown floor (0.95 >= 0.90) -> take
    assert tp[1] == 0.0     # exhausted 47% mid-minute crash (0.53 < 0.90) -> dropped
    assert tp[2] > 0.0      # high base take with near-perfect hold -> take
    assert tp[3] == 0.0     # below threshold -> skip


def test_min_a_dd_floor_blocks_step_up_tiers_too():
    cfg = _base_cfg(min_a_dd=0.90, step_up_tp=7.0, step_up_quantile=0.95, min_step_up_sol=150.0)
    df = pl.DataFrame({
        "mint": ["m_exhausted_deep", "m_deep_deep"],
        "rep_buyer_rate5": [0.16, 0.16],
        "rep_best_buyer_rate5": [0.25, 0.25],
        "bundled_buys_count": [1.0, 1.0],
        "a_sol": [400.0, 400.0],
        "a_dd": [0.72, 0.98],
    })
    scores = compute_reputation_score(df, cfg=cfg)
    thr_base, thr_step = _train_thresholds(cfg, df)
    tp = apply_reputation_policy(df, scores, thr_base, thr_step, cfg=cfg)
    assert tp[0] == 0.0     # sub-floor drawdown must not reach the convexity tier
    assert tp[1] == 7.0     # clean deep-pool candidate keeps the step-up


def test_none_default_keeps_pre_floor_behavior():
    pre = _base_cfg()
    post = _base_cfg(min_a_dd=None)
    df = _eval_frame()
    thr_pre = _train_thresholds(pre, df)
    thr_post = _train_thresholds(post, df)
    tp_pre = apply_reputation_policy(df, compute_reputation_score(df, cfg=pre), *thr_pre, cfg=pre)
    tp_post = apply_reputation_policy(df, compute_reputation_score(df, cfg=post), *thr_post, cfg=post)
    assert np.array_equal(tp_pre, tp_post)
    assert tp_post[1] > 0.0  # legacy behavior still takes the exhausted token


def test_missing_a_dd_column_degrades_to_pass():
    cfg = _base_cfg(min_a_dd=0.90)
    df = _eval_frame(with_dd=False)
    scores = compute_reputation_score(df, cfg=cfg)
    thr_base, thr_step = _train_thresholds(cfg, df)
    tp = apply_reputation_policy(df, scores, thr_base, thr_step, cfg=cfg)
    assert tp[0] > 0.0   # no a_dd information -> candidate survives (fill_null(1.0))
    assert tp[1] > 0.0


def test_min_a_dd_floor_is_batch_invariant():
    cfg = _base_cfg(min_a_dd=0.90)
    df = _eval_frame()
    scores = compute_reputation_score(df, cfg=cfg)
    thr_base, thr_step = _train_thresholds(cfg, df)
    tp_full = apply_reputation_policy(df, scores, thr_base, thr_step, cfg=cfg)
    sub_df = df.head(3)
    tp_sub = apply_reputation_policy(
        sub_df, compute_reputation_score(sub_df, cfg=cfg), thr_base, thr_step, cfg=cfg
    )
    assert np.array_equal(tp_full[:3], tp_sub)


def test_min_a_dd_floor_applies_to_adaptive_catch_track():
    """Tier-2 adaptive catch must inherit the anti-exhaustion floor."""
    cfg = _base_cfg(
        min_a_dd=0.90,
        adaptive_catch_enabled=True,
        adaptive_catch_min_score=0.05,
        adaptive_catch_min_sol=180.0,
        adaptive_catch_max_bundles=5.0,
        adaptive_catch_max_exit=0.05,
    )
    df = pl.DataFrame({
        "mint": ["m_adapt_ok", "m_adapt_exhausted"],
        "rep_buyer_rate5": [0.06, 0.06],
        "bundled_buys_count": [3.0, 3.0],
        "a_sol": [200.0, 200.0],
        "curve_inventory_exit_share": [0.02, 0.02],
        "mkt_resolved_hit5_24h": [0.06, 0.06],
        "a_late_buy_share": [0.4, 0.4],
        "a_dd": [0.94, 0.60],
    })
    scores = compute_reputation_score(df, cfg=cfg)
    thr_base, _ = _train_thresholds(cfg, df)
    tp = apply_reputation_policy(df, scores, thr_base, None, cfg=cfg)
    assert tp[0] > 0.0     # adaptive catch with healthy floor -> take
    assert tp[1] == 0.0    # adaptive catch on a crashing pool -> vetoed by floor


def test_min_a_dd_floor_exempts_mega_pools():
    """Mega-pools (a_sol >= min_a_dd_mega_sol) absorb violent two-way flow and are exempt from drawdown veto."""
    cfg = _base_cfg(min_a_dd=0.75, min_a_dd_mega_sol=550.0)
    df = pl.DataFrame({
        "mint": ["m_mega_absorber", "m_small_exhausted"],
        "rep_buyer_rate5": [0.15, 0.15],
        "rep_best_buyer_rate5": [0.20, 0.20],
        "bundled_buys_count": [1.0, 1.0],
        "a_sol": [2123.8, 300.0],
        "a_dd": [0.55, 0.55],
    })
    scores = compute_reputation_score(df, cfg=cfg)
    thr_base, thr_step = _train_thresholds(cfg, df)
    tp = apply_reputation_policy(df, scores, thr_base, thr_step, cfg=cfg)
    assert tp[0] > 0.0   # mega-pool (2123.8 >= 550.0) is exempt from a_dd=0.55 veto
    assert tp[1] == 0.0  # small pool (300.0 < 550.0) with a_dd=0.55 < 0.75 is dropped
