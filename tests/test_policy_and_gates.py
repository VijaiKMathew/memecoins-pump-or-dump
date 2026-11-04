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
