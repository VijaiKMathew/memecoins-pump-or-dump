"""Unit tests for unified policy engine (qaggle.policy), two-window gate (P-02), and rotating-data freshness (P-08)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl

from qaggle.package import check_data_freshness
from qaggle.policy import (
    ReputationPolicyConfig,
    apply_reputation_policy,
    calibrate_policy_thresholds,
    compute_reputation_score,
)
from tools.checks.two_window_gate import check_two_windows_summary


def test_reputation_policy_bundle_gate_and_step_up_are_batch_invariant():
    cfg = ReputationPolicyConfig(
        base_tp=5.0,
        score_quantile=0.90,
        best_buyer_weight=0.2,
        max_bundled_buys=2.0,
        step_up_tp=7.0,
        step_up_quantile=0.95,
        min_step_up_sol=150.0,
    )
    rng = np.random.default_rng(123)
    train_scores = rng.uniform(0.02, 0.12, size=500)
    thr_base, thr_step = calibrate_policy_thresholds(train_scores, cfg=cfg)
    assert thr_step >= thr_base

    eval_df = pl.DataFrame({
        "mint": ["m_clean_runner", "m_bundled_trap", "m_base_hit", "m_skip"],
        "rep_buyer_rate5": [0.15, 0.16, 0.112, 0.03],
        "rep_best_buyer_rate5": [0.20, 0.25, 0.05, 0.04],
        "bundled_buys_count": [1.0, 5.0, 2.0, 0.0],
        "a_sol": [250.0, 300.0, 100.0, 200.0],
    })
    scores = compute_reputation_score(eval_df, cfg=cfg)
    tp_full = apply_reputation_policy(eval_df, scores, thr_base, thr_step, cfg=cfg)

    assert tp_full[0] == 7.0   # clean bundle + high liquidity + clears step-up threshold -> tp=7
    assert tp_full[1] == 0.0   # bundled_buys_count=5 > 2 -> rejected despite high reputation
    assert tp_full[2] == 5.0   # clears base threshold, below step-up liquidity -> tp=5
    assert tp_full[3] == 0.0   # below base threshold -> skip

    # Batch invariance: removing other rows must not change surviving token decisions
    sub_df = eval_df.head(3)
    sub_scores = compute_reputation_score(sub_df, cfg=cfg)
    tp_sub = apply_reputation_policy(sub_df, sub_scores, thr_base, thr_step, cfg=cfg)
    assert np.array_equal(tp_full[:3], tp_sub)

    # Discrete 24h market regime gate (EXP-018) and curve inventory exit gate (Basin 1)
    cfg_gated = ReputationPolicyConfig(
        base_tp=5.0,
        score_quantile=0.90,
        best_buyer_weight=0.22,
        max_bundled_buys=2.0,
        min_mkt_hit5_24h=0.04,
        max_curve_exit_share=0.25,
    )
    eval_regime_df = pl.DataFrame({
        "mint": ["m_active_clean", "m_dead_regime", "m_curve_dump"],
        "rep_buyer_rate5": [0.15, 0.16, 0.16],
        "rep_best_buyer_rate5": [0.20, 0.25, 0.25],
        "bundled_buys_count": [1.0, 1.0, 1.0],
        "mkt_resolved_hit5_24h": [0.055, 0.025, 0.060],
        "curve_inventory_exit_share": [0.10, 0.10, 0.45],
    })
    scores_gated = compute_reputation_score(eval_regime_df, cfg=cfg_gated)
    tp_gated = apply_reputation_policy(eval_regime_df, scores_gated, thr_base, None, cfg=cfg_gated)
    assert tp_gated[0] == 5.0   # active market (>=4%) and low curve exit (<=0.25) -> take
    assert tp_gated[1] == 0.0   # dead market (<4%) -> skip
    assert tp_gated[2] == 0.0   # curve dump (>0.25) -> skip


def test_grand_council_and_tier2_adaptive_catch_quarter_cut_batch_invariance():
    """Verify Grand Council multi-tier step-ups (tp in {5, 8, 11, 15, 20}) and F-08 quarter-cut invariance."""
    cfg_council = ReputationPolicyConfig(
        base_tp=5.0,
        score_quantile=0.9975,
        best_buyer_weight=0.22,
        max_bundled_buys=2.0,
        min_mkt_hit5_24h=0.04,
        max_curve_exit_share=0.25,
        exit_absorption_enabled=True,
        min_a_sol=85.0,
        min_late_buy_share=0.35,
        step_up_tp=8.0,
        step_up_quantile=0.9992,
        min_step_up_sol=180.0,
        step_up_max_curve_exit_share=0.20,
        goldilocks_max_sol=550.0,
        goldilocks_tp_low_obi=11.0,
        goldilocks_tp_high_obi=20.0,
        hawkes_breakout_tp=15.0,
        adaptive_catch_enabled=True,
    )
    thr_base = 0.1844
    thr_step = 0.2200

    # Construct 4 tokens representing 1/4, 2/4, 3/4, and 4/4 cuts of a test day:
    # Row 0: Tier 2 adaptive runner (score=0.1312 < thr_base, a_sol=216.4, bundle=5, exit=0.0, late=0.36)
    # Row 1: Tier 1 Goldilocks + High Hawkes OBI runner (score=0.25 >= thr_step, a_sol=320, obi=0.62) -> tp=20.0
    # Row 2: Tier 1 Simons Hawkes-Breadth breakout (score=0.19 >= thr_base, a_sol=140, obi=0.80, a_wallets=150, exit=0.02) -> tp=15.0
    # Row 3: Tier 1 Exit-Absorbed whale runner (score=0.19 >= thr_base, a_sol=750, a_dd=0.98, exit=0.35) -> tp=5.0
    df_full = pl.DataFrame({
        "mint": ["m_tier2_q1", "m_goldilocks_q2", "m_hawkes_q3", "m_absorbed_q4"],
        "rep_buyer_rate5": [0.10, 0.20, 0.15, 0.15],
        "rep_best_buyer_rate5": [0.142, 0.25, 0.20, 0.20],
        "bundled_buys_count": [5.0, 1.0, 1.0, 1.0],
        "a_sol": [216.4, 320.0, 140.0, 750.0],
        "a_dd": [0.95, 0.96, 0.95, 0.98],
        "a_wallets": [60, 90, 150, 110],
        "curve_inventory_exit_share": [0.0, 0.10, 0.02, 0.35],
        "a_late_buy_share": [0.36, 0.48, 0.50, 0.42],
        "hawkes_obi_60s": [0.30, 0.62, 0.80, 0.40],
        "mkt_resolved_hit5_24h": [0.055, 0.055, 0.055, 0.055],
    })
    scores_full = compute_reputation_score(df_full, cfg=cfg_council)
    tp_full = apply_reputation_policy(df_full, scores_full, thr_base, thr_step, cfg=cfg_council)
    assert list(tp_full) == [5.0, 20.0, 15.0, 5.0]

    # Verify Telegram bot 1/4, 2/4, 3/4, 4/4 partial-day cuts produce 100% identical tp for every prefix token
    for k in (1, 2, 3, 4):
        sub_df = df_full.head(k)
        sub_scores = compute_reputation_score(sub_df, cfg=cfg_council)
        tp_sub = apply_reputation_policy(sub_df, sub_scores, thr_base, thr_step, cfg=cfg_council)
        assert np.array_equal(tp_full[:k], tp_sub), f"Batch invariance failed at cut {k}/4"


def test_exp025_all_levers_goldilocks_tp21_rate12_and_tier2_step_up_invariance():
    """Verify EXP-025 Levers 1, 4, and 5 (Goldilocks tp=21, rate12 bonus, Tier 2 tp=8 step-up) and quarter-cut invariance."""
    cfg_exp025 = ReputationPolicyConfig(
        base_tp=5.0,
        score_quantile=0.9975,
        best_buyer_weight=0.22,
        rate12_bonus_weight=0.05,
        max_bundled_buys=2.0,
        min_mkt_hit5_24h=0.04,
        max_curve_exit_share=0.25,
        exit_absorption_enabled=True,
        min_a_sol=85.0,
        min_late_buy_share=0.35,
        step_up_tp=8.0,
        step_up_quantile=0.9992,
        min_step_up_sol=180.0,
        step_up_max_curve_exit_share=0.20,
        goldilocks_max_sol=550.0,
        goldilocks_tp_low_obi=11.0,
        goldilocks_tp_high_obi=21.0,
        hawkes_breakout_tp=15.0,
        adaptive_catch_enabled=True,
        adaptive_catch_step_up_tp=8.0,
        adaptive_catch_step_up_min_obi=0.70,
        adaptive_catch_step_up_min_wallets=120,
        adaptive_catch_step_up_min_dd=0.95,
    )
    thr_base = 0.1900
    thr_step = 0.2300

    df_eval = pl.DataFrame({
        "mint": ["m_tier2_base_tp5", "m_tier2_step_tp8", "m_goldilocks_tp21", "m_hawkes_tp15"],
        "rep_buyer_rate5": [0.10, 0.10, 0.20, 0.15],
        "rep_best_buyer_rate5": [0.142, 0.142, 0.25, 0.20],
        "rep_buyer_rate12": [0.02, 0.04, 0.10, 0.05],
        "bundled_buys_count": [5.0, 4.0, 1.0, 1.0],
        "a_sol": [216.4, 310.0, 320.0, 140.0],
        "a_dd": [0.94, 0.97, 0.96, 0.95],
        "a_wallets": [60, 135, 90, 150],
        "curve_inventory_exit_share": [0.0, 0.02, 0.10, 0.02],
        "a_late_buy_share": [0.36, 0.45, 0.48, 0.50],
        "hawkes_obi_60s": [0.30, 0.74, 0.62, 0.80],
        "mkt_resolved_hit5_24h": [0.055, 0.055, 0.055, 0.055],
    })
    scores_eval = compute_reputation_score(df_eval, cfg=cfg_exp025)
    tp_eval = apply_reputation_policy(df_eval, scores_eval, thr_base, thr_step, cfg=cfg_exp025)
    assert list(tp_eval) == [5.0, 8.0, 21.0, 15.0]

    for k in (1, 2, 3, 4):
        sub_df = df_eval.head(k)
        sub_scores = compute_reputation_score(sub_df, cfg=cfg_exp025)
        tp_sub = apply_reputation_policy(sub_df, sub_scores, thr_base, thr_step, cfg=cfg_exp025)
        assert np.array_equal(tp_eval[:k], tp_sub), f"EXP-025 batch invariance failed at cut {k}/4"


def test_two_window_gate_rejects_sign_flip_and_accepts_dual_positive():
    rec_good = {
        "total": 26.56, "ex_best1": 9.60, "tp": 5.0, "prec": 23.6,
        "per_seed_totals": [24.1, 26.5, 29.0],
    }
    ear_good = {
        "total": 32.86, "ex_best1": 15.90, "tp": 5.0, "prec": 24.1,
        "per_seed_totals": [30.2, 33.1, 35.2],
    }
    assert check_two_windows_summary(rec_good, ear_good) == []

    # EXP-008 / EXP-012 sign-flip scenario
    ear_flip = {"total": -14.35, "ex_best1": -18.0, "tp": 5.0, "prec": 10.0}
    reasons = check_two_windows_summary(rec_good, ear_flip)
    assert any("sign flip" in r or "earlier window total" in r for r in reasons)

    # Seed instability scenario (< 66% positive seeds)
    rec_noisy = {**rec_good, "per_seed_totals": [35.0, -5.0, -8.0]}
    reasons_seed = check_two_windows_summary(rec_noisy, ear_good)
    assert any("positive seeds" in r for r in reasons_seed)


def test_check_data_freshness_warns_when_csv_older_than_newest_tape(tmp_path: Path):
    comp = tmp_path / "competition"
    comp.mkdir(parents=True)
    sample = comp / "sample_submission.csv"
    test = comp / "test.csv"
    tape = comp / "day_2026-10-28_pumpswap_all_swaps.parquet"

    sample.write_text("mint,tp\na,0\n", encoding="utf-8")
    test.write_text("mint,mt\na,1700000000\n", encoding="utf-8")
    tape.write_bytes(b"PAR1")

    base_ns = 1_760_000_000_000_000_000
    os.utime(sample, ns=(base_ns, base_ns))
    os.utime(test, ns=(base_ns, base_ns))
    os.utime(tape, ns=(base_ns + 10_000_000_000, base_ns + 10_000_000_000))

    warnings = check_data_freshness(comp)
    assert len(warnings) == 2
    assert any("sample_submission.csv" in w for w in warnings)

    # Refreshing CSV mtimes clears the warning
    os.utime(sample, ns=(base_ns + 20_000_000_000, base_ns + 20_000_000_000))
    os.utime(test, ns=(base_ns + 20_000_000_000, base_ns + 20_000_000_000))
    assert check_data_freshness(comp) == []


def test_research_flags_default_off_and_preserve_champion_output():
    cfg = ReputationPolicyConfig()
    assert cfg.use_ca_cfar_threshold is False
    assert cfg.use_competing_risks_step_up is False
    assert cfg.use_miss_recovery_gate is False
    assert cfg.use_scrci_gate is False

    rng = np.random.default_rng(3)
    df = pl.DataFrame({
        "rep_buyer_rate5": rng.uniform(0, 0.2, 50),
        "rep_best_buyer_rate5": rng.uniform(0, 0.3, 50),
        "bundled_buys_count": rng.integers(0, 5, 50).astype(float),
    })
    scores = rng.uniform(0, 0.2, 50)
    tp = apply_reputation_policy(df, scores, thr_base=0.1, cfg=cfg)
    assert set(np.unique(tp)).issubset({0.0, 5.0})


def test_ca_cfar_flag_uses_reference_cells_not_the_quantile():
    rng = np.random.default_rng(5)
    scores = np.concatenate([rng.normal(0.1, 0.01, 500), rng.normal(5.0, 0.5, 20)])
    plain, _ = calibrate_policy_thresholds(scores, cfg=ReputationPolicyConfig())
    cfar, _ = calibrate_policy_thresholds(
        scores, cfg=ReputationPolicyConfig(use_ca_cfar_threshold=True)
    )
    assert plain > 1.0
    assert cfar < 1.0


def test_exp026_quantum_leap_multipliers_and_quarter_cut_invariance():
    """Verify EXP-026 All 5 Quantum-Leap Multipliers (Super-Goldilocks tp=32, Curve Grad Bonus, Continuous Ballistic TP, Track-C Physics) and F-08 quarter-cut invariance."""
    cfg_exp026 = ReputationPolicyConfig(
        base_tp=5.0,
        score_quantile=0.9975,
        best_buyer_weight=0.22,
        rate12_bonus_weight=0.05,
        curve_grad_bonus=0.015,
        curve_grad_min_duration=60.0,
        curve_grad_max_duration=300.0,
        curve_grad_min_wallets=100,
        curve_grad_max_top1_share=0.15,
        max_bundled_buys=2.0,
        min_mkt_hit5_24h=0.04,
        max_curve_exit_share=0.25,
        exit_absorption_enabled=True,
        min_a_sol=85.0,
        min_late_buy_share=0.35,
        step_up_tp=8.0,
        step_up_quantile=0.9992,
        min_step_up_sol=180.0,
        step_up_max_curve_exit_share=0.20,
        goldilocks_max_sol=550.0,
        goldilocks_tp_low_obi=11.0,
        goldilocks_tp_high_obi=21.0,
        goldilocks_continuous_max_tp=28.0,
        super_goldilocks_quantile=0.9996,
        super_goldilocks_min_sol=200.0,
        super_goldilocks_max_sol=420.0,
        super_goldilocks_min_obi=0.72,
        super_goldilocks_min_wallets=110,
        super_goldilocks_max_exit=0.05,
        super_goldilocks_tp=32.0,
        super_goldilocks_max_tp=38.0,
        continuous_ballistic_enabled=True,
        ballistic_kappa=1.35,
        hawkes_breakout_tp=15.0,
        adaptive_catch_enabled=True,
        adaptive_catch_step_up_tp=8.0,
        track_c_physics_enabled=True,
        track_c_tp_base=8.0,
        track_c_tp_high_obi=12.0,
    )
    thr_base = 0.1900
    thr_step = 0.2300

    df_eval = pl.DataFrame({
        "mint": ["m_super_goldilocks_q1", "m_curve_grad_bonus_q2", "m_track_c_physics_q3", "m_cont_ballistic_q4"],
        "rep_buyer_rate5": [0.22, 0.145, 0.00, 0.175],
        "rep_best_buyer_rate5": [0.30, 0.15, 0.00, 0.25],
        "rep_buyer_rate12": [0.15, 0.04, 0.00, 0.10],
        "c_duration": [120.0, 150.0, 400.0, 500.0],
        "c_wallets": [140, 125, 80, 90],
        "c_top1_share": [0.08, 0.10, 0.20, 0.18],
        "bundled_buys_count": [1.0, 1.0, 0.0, 1.0],
        "a_sol": [290.0, 120.0, 280.0, 260.0],
        "a_net_sol": [260.0, 60.0, 230.0, 240.0],
        "pool_sol_60s": [90.0, 85.0, 95.0, 95.0],
        "a_dd": [0.98, 0.94, 0.98, 0.96],
        "a_wallets": [135, 75, 160, 100],
        "a_top1": [0.07, 0.12, 0.05, 0.09],
        "curve_inventory_exit_share": [0.02, 0.03, 0.01, 0.08],
        "a_late_buy_share": [0.55, 0.42, 0.68, 0.50],
        "hawkes_obi_60s": [0.80, 0.45, 0.88, 0.65],
        "ballistic_arrival_ratio_5x": [1.80, 0.50, 0.95, 1.50],
        "mkt_resolved_hit5_24h": [0.055, 0.055, 0.055, 0.055],
    })
    scores_eval = compute_reputation_score(df_eval, cfg=cfg_exp026)
    assert scores_eval[1] >= thr_base

    tp_eval = apply_reputation_policy(df_eval, scores_eval, thr_base, thr_step, cfg=cfg_exp026)
    assert 32.0 <= tp_eval[0] <= 38.0
    assert tp_eval[1] == 5.0
    assert tp_eval[2] == 12.0
    assert 21.0 <= tp_eval[3] <= 28.0

    for k in (1, 2, 3, 4):
        sub_df = df_eval.head(k)
        sub_scores = compute_reputation_score(sub_df, cfg=cfg_exp026)
        tp_sub = apply_reputation_policy(sub_df, sub_scores, thr_base, thr_step, cfg=cfg_exp026)
        assert np.array_equal(tp_eval[:k], tp_sub), f"EXP-026 batch invariance failed at cut {k}/4"


def test_next_submission_levers_1_2_3_quarter_cut_invariance():
    """Verify Next Submission improvements (Lever 1 borderline bypass, Lever 2 deep-pool Tier 2 catch, Lever 3 clean pool Track-C relaxation)."""
    cfg_next = ReputationPolicyConfig(
        base_tp=5.0,
        score_quantile=0.9975,
        best_buyer_weight=0.22,
        rate12_bonus_weight=0.05,
        max_bundled_buys=2.0,
        min_mkt_hit5_24h=0.04,
        max_curve_exit_share=0.25,
        exit_absorption_enabled=True,
        min_a_sol=85.0,
        min_late_buy_share=0.35,
        step_up_tp=8.0,
        step_up_quantile=0.9992,
        min_step_up_sol=180.0,
        super_goldilocks_tp=32.0,
        super_goldilocks_quantile=0.9996,
        super_goldilocks_min_score_offset=0.02,
        super_goldilocks_min_sol=200.0,
        super_goldilocks_max_sol=420.0,
        super_goldilocks_min_obi=0.72,
        super_goldilocks_min_wallets=110,
        super_goldilocks_max_exit=0.05,
        adaptive_catch_enabled=True,
        adaptive_catch_min_score=0.125,
        adaptive_catch_max_bundles=2.0,
        adaptive_catch_deep_score=0.100,
        adaptive_catch_deep_sol=250.0,
        adaptive_catch_deep_late_buy=0.60,
        track_c_physics_enabled=True,
        track_c_min_mkt_rate=0.05,
        track_c_min_wallets=140,
        track_c_min_dd=0.96,
        track_c_fast_grad_min_wallets=110,
        track_c_fast_grad_min_dd=0.90,
        track_c_fast_grad_min_dur=60.0,
        track_c_fast_grad_max_dur=180.0,
        track_c_fast_grad_max_top1=0.10,
        borderline_regime_bypass_enabled=True,
        borderline_min_mkt_rate=0.03,
        borderline_bypass_tp=5.0,
    )
    thr_base = 0.1900
    thr_step = 0.2300

    df_eval = pl.DataFrame({
        "mint": ["m_lever1_borderline", "m_lever2_deep_pool", "m_lever3_clean_track_c", "m_normal_skip"],
        "rep_buyer_rate5": [0.22, 0.08, 0.00, 0.02],
        "rep_best_buyer_rate5": [0.30, 0.10, 0.00, 0.02],
        "rep_buyer_rate12": [0.10, 0.02, 0.00, 0.00],
        "c_duration": [120.0, 300.0, 120.0, 500.0],
        "c_wallets": [140, 80, 110, 60],
        "c_top1_share": [0.05, 0.20, 0.08, 0.30],
        "bundled_buys_count": [0.0, 1.0, 0.0, 4.0],
        "a_sol": [260.0, 280.0, 240.0, 100.0],
        "a_net_sol": [230.0, 220.0, 210.0, 50.0],
        "pool_sol_60s": [90.0, 95.0, 95.0, 95.0],
        "a_dd": [0.98, 0.96, 0.92, 0.85],
        "a_wallets": [135, 90, 115, 40],
        "a_top1": [0.06, 0.09, 0.06, 0.25],
        "curve_inventory_exit_share": [0.02, 0.03, 0.02, 0.15],
        "a_late_buy_share": [0.55, 0.65, 0.65, 0.20],
        "hawkes_obi_60s": [0.80, 0.50, 0.88, 0.10],
        "ballistic_arrival_ratio_5x": [1.50, 1.20, 1.10, 0.30],
        "mkt_resolved_hit5_24h": [0.035, 0.055, 0.055, 0.055],
    })
    scores_eval = compute_reputation_score(df_eval, cfg=cfg_next)
    tp_eval = apply_reputation_policy(df_eval, scores_eval, thr_base, thr_step, cfg=cfg_next)

    # Row 0: Borderline regime 0.035 in [0.03, 0.04), Super-Goldilocks setup -> Lever 1 bypass tp=5.0
    assert tp_eval[0] == 5.0
    # Row 1: score ~0.103 (< 0.125), a_sol=280 >= 250, late=0.65 >= 0.60, bundle=1 <= 2 -> Lever 2 adaptive catch tp=5.0
    assert tp_eval[1] == 5.0
    # Row 2: zero reputation, clean fast-grad (dur=120, top1=0.08), wallets=115 >= 110, dd=0.92 >= 0.90 -> Lever 3 Track-C tp=12.0
    assert tp_eval[2] == 12.0
    # Row 3: normal skip -> tp=0.0
    assert tp_eval[3] == 0.0

    # Test F-08 Quarter-cut batch invariance
    for k in (1, 2, 3, 4):
        sub_df = df_eval.head(k)
        sub_scores = compute_reputation_score(sub_df, cfg=cfg_next)
        tp_sub = apply_reputation_policy(sub_df, sub_scores, thr_base, thr_step, cfg=cfg_next)
        assert np.array_equal(tp_eval[:k], tp_sub), f"Next submission batch invariance failed at cut {k}/4"


def test_exp029_rank1_apex_five_levers_and_quarter_cut_invariance():
    """Verify EXP-029 Rank-1 Five-Lever Apex policy (Levers 1..5, Track-C1/C2, Sweet-Spot Tier-2 step-ups, anti-spoof/balanced-flow veto) and F-08 invariance."""
    from qaggle.policy import champion_exp029_config

    cfg_exp029 = champion_exp029_config(track_c_physics_enabled=True)
    thr_base = 0.1900
    thr_step = 0.2300

    df_eval = pl.DataFrame({
        "mint": [
            "m_super_goldilocks_apex_tp32",
            "m_mega_high_conv_tp19_5",
            "m_track_c2_fast_grad_tp30",
            "m_tier2_sweet_spot_tp15",
            "m_balanced_flow_veto_skip",
        ],
        "rep_buyer_rate5": [0.22, 0.25, 0.00, 0.125, 0.12],
        "rep_best_buyer_rate5": [0.30, 0.30, 0.00, 0.16, 0.15],
        "rep_buyer_rate12": [0.10, 0.12, 0.00, 0.04, 0.02],
        "c_duration": [120.0, 240.0, 120.0, 300.0, 350.0],
        "c_wallets": [140, 130, 120, 90, 80],
        "c_top1_share": [0.05, 0.08, 0.06, 0.15, 0.18],
        "bundled_buys_count": [0.0, 1.0, 0.0, 2.0, 1.0],
        "a_sol": [425.5, 702.0, 280.0, 305.0, 320.0],
        "a_net_sol": [310.0, 500.0, 230.0, 220.0, 90.0],
        "pool_sol_60s": [95.0, 120.0, 95.0, 95.0, 95.0],
        "a_dd": [0.988, 0.94, 0.98, 0.90, 0.85],
        "a_wallets": [138, 184, 95, 150, 110],
        "a_top1": [0.06, 0.08, 0.12, 0.09, 0.09],
        "a_buy_share": [0.78, 0.76, 0.84, 0.60, 0.72],
        "curve_inventory_exit_share": [0.02, 0.04, 0.01, 0.02, 0.02],
        "a_late_buy_share": [0.55, 0.52, 0.68, 0.45, 0.45],
        "hawkes_obi_60s": [0.578, 0.56, 0.72, 0.12, 0.45],
        "ballistic_arrival_ratio_5x": [1.50, 1.40, 1.20, 0.90, 0.50],
        "mkt_resolved_hit5_24h": [0.055, 0.055, 0.055, 0.055, 0.055],
    })
    scores_eval = compute_reputation_score(df_eval, cfg=cfg_exp029)
    tp_eval = apply_reputation_policy(df_eval, scores_eval, thr_base, thr_step, cfg=cfg_exp029)

    assert 32.0 <= tp_eval[0] <= 38.0   # Lever 1 Super-Goldilocks Apex continuation (a_sol=425.5, obi=0.578, wallets=138)
    assert tp_eval[1] == 19.5   # Lever 1 Mega-pool high-conviction runner (a_sol=702, wallets=184, obi=0.56)
    assert tp_eval[2] == 30.0   # Lever 3 Track-C2 Fast-Graduation bonding curve physics catch
    assert tp_eval[3] == 15.0   # Lever 1 Tier-2 constant-product sweet-spot [290, 320] high-score runner
    assert tp_eval[4] == 0.0    # Lever 4 Tier-2 balanced two-way flow anti-trap veto (obi=0.12, buy_share=0.60)

    for k in (1, 2, 3, 4, 5):
        sub_df = df_eval.head(k)
        sub_scores = compute_reputation_score(sub_df, cfg=cfg_exp029)
        tp_sub = apply_reputation_policy(sub_df, sub_scores, thr_base, thr_step, cfg=cfg_exp029)
        assert np.array_equal(tp_eval[:k], tp_sub), f"EXP-029 batch invariance failed at cut {k}/5"
