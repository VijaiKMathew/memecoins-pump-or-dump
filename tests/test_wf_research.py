from __future__ import annotations

import numpy as np
import polars as pl

from tools.eval.wf_research import (
    LEVEL_FEATURES,
    gate_mask,
    run_fold,
    score_series,
    window_bounds,
)


def test_score_series_candidates_are_causal_sums():
    df = pl.DataFrame({
        "rep_buyer_rate5": [0.1, 0.2],
        "rep_best_buyer_rate5": [0.3, 0.0],
        "rep_hit5_wmean": [0.05, 0.06],
        "rep_hit5_max": [0.10, 0.20],
        "rep_known_share": [0.5, 0.9],
    })
    a = score_series(df, "A").to_numpy()
    b = score_series(df, "B").to_numpy()
    assert np.allclose(a, [0.1 + 0.22 * 0.3, 0.2])
    assert np.allclose(
        b, [0.05 + 0.25 * 0.10 + 0.015 * 0.5, 0.06 + 0.25 * 0.20 + 0.015 * 0.9]
    )
    assert np.allclose(score_series(df, "D").to_numpy(), a)
    assert np.allclose(score_series(df, "E").to_numpy(), a)
    assert np.allclose(score_series(df, "F").to_numpy(), a)


def test_gate_mask_requires_core_safety_filters():
    df = pl.DataFrame({
        "bundled_buys_count": [1.0, 3.0, 1.0, 1.0],
        "curve_inventory_exit_share": [0.1, 0.1, 0.3, 0.35],
        "a_sol": [100.0, 100.0, 100.0, 800.0],
        "a_dd": [0.99, 0.99, 0.99, 0.99],
        "a_late_buy_share": [0.5, 0.5, 0.5, 0.5],
    })
    assert gate_mask(df).tolist() == [True, False, False, True]


def test_window_bounds_are_ordered():
    assert window_bounds("current") == ("2026-09-21", "2026-10-27")
    assert window_bounds("disjoint") == ("2026-08-30", "2026-09-19")


def test_level_features_present_in_schema():
    assert "a_sol" in LEVEL_FEATURES
    assert "curve_inventory_exit_share" in LEVEL_FEATURES
    assert "hawkes_obi_60s" in LEVEL_FEATURES


def test_run_fold_never_reads_evaluation_day_labels_for_calibration():
    rows = []
    for i in range(1600):
        day = "2026-09-21" if i < 800 else "2026-09-22"
        rows.append({
            "mint": f"m{i}", "mt": 1789948800 + i * 60,
            "day": day, "is_test": 0,
            "max_x": 10.0 if i % 4 == 0 else 1.2,
            "final_x": 10.0 if i % 4 == 0 else 0.2,
            "rep_hit5_wmean": 0.05 + (i % 7) * 0.01,
            "rep_hit5_max": 0.1 + (i % 11) * 0.01,
            "rep_known_share": 0.5 + (i % 5) * 0.1,
            "a_sol": 100.0 + (i % 9) * 40.0,
            "a_wallets": 100 + (i % 40),
            "a_dd": 0.99, "a_late_buy_share": 0.5, "a_late_share": 0.5,
            "curve_inventory_exit_share": 0.1, "curve_whale3_exit_share": 0.1,
            "hawkes_obi_60s": 0.6, "burstiness_B": 0.0,
            "bundled_buys_count": 1.0, "rep_hit8_max": 0.2,
            "cre_hit5_rate": 0.1, "trend_efficiency": 0.5,
            "ballistic_eta_5x": 1.0, "pool_sol_needed_5x": 100.0,
            "migration_pop": 1.0,
            "rep_buyer_rate5": 0.1, "rep_best_buyer_rate5": 0.2,
        })
    df = pl.DataFrame(rows)
    scores = score_series(df, "C").to_numpy()
    result = run_fold(df, scores, "2026-09-22", "C", [7, 11], True, True)
    assert result["day"] == "2026-09-22"
    assert "takes" in result and "pnl" in result
    assert result["train_n"] < df.height
