"""Focused tests for Task 05: Hawkes, AMM physics, cabal student, SCRC-I gate."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from qaggle.ev_engine import decide, scrci_gate
from qaggle.features import hawkes_feats, position_and_physics_feats
from qaggle.reputation import cabal_wallet_scores

DATA_ROOT = Path(os.environ.get(
    "QAGGLE_DATA_ROOT",
    "/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data",
)) / "competition"
DAY = "2026-10-27"


def _day_frames(n_mints: int = 300):
    pf_path = DATA_ROOT / f"day_{DAY}_pumpfun_all_swaps.parquet"
    ps_path = DATA_ROOT / f"day_{DAY}_pumpswap_all_swaps.parquet"
    if not pf_path.exists() or not ps_path.exists():
        pytest.skip(f"day tape for {DAY} not available under {DATA_ROOT}")
    mints = pl.read_parquet(pf_path, columns=["mint"]).unique().head(n_mints)["mint"].to_list()
    pf = pl.read_parquet(pf_path, columns=[
        "mint", "ts_rel", "direction", "sol", "tok", "failed", "wallet", "new_price",
    ]).filter(pl.col("mint").is_in(mints))
    ps = pl.read_parquet(ps_path, columns=[
        "mint", "ts_rel", "direction", "base_token", "sol", "tok", "signing_wallet", "new_price",
        "pool_quote_token_reserves_after", "pool_base_token_reserves_after",
    ]).filter(pl.col("mint").is_in(mints))
    return pf, ps


def test_hawkes_potentials_nonnegative_and_finite_real_day():
    pf, ps = _day_frames()
    h = hawkes_feats(pf, ps)
    assert h.height > 0
    potential_cols = [c for c in h.columns if c.startswith(("hawkes_buy_", "hawkes_sell_"))]
    assert len(potential_cols) == 6
    vals = h.select(potential_cols).to_numpy().astype(np.float64)
    assert np.isfinite(vals).all()
    assert (vals >= 0).all()
    obi = h["hawkes_obi_60s"].to_numpy().astype(np.float64)
    burst = h["burstiness_B"].to_numpy().astype(np.float64)
    assert np.isfinite(obi).all() and (np.abs(obi) <= 1.0).all()
    assert np.isfinite(burst).all() and (np.abs(burst) <= 1.0).all()


def test_physics_features_present_and_finite_real_day():
    pf, ps = _day_frames()
    ph = position_and_physics_feats(pf, ps)
    assert ph.height > 0
    expected = ["curve_inventory_exit_share", "curve_whale3_exit_share",
                "pool_sol_needed_5x", "ballistic_eta_5x", "trend_efficiency"]
    for col in expected:
        assert col in ph.columns
    num = ph.select(expected).to_numpy().astype(np.float64)
    assert not np.isinf(num).any()
    assert np.isfinite(num[~np.isnan(num)]).all()
    needed = ph["pool_sol_needed_5x"].drop_nulls().to_numpy()
    assert needed.size > 0 and (needed > 0).all()


def _cabal_frames():
    n_tok = 20
    mints = [f"m{i}" for i in range(n_tok)]
    mts = [1000 + i * 100 for i in range(n_tok)]
    mx = [10.0 if i < 12 else 1.2 for i in range(n_tok)]
    tokens = pl.DataFrame({"mint": mints, "mt": mts, "max_x": mx})

    heavy = [f"w{i}" for i in range(5)]
    rows = []
    for j, mint in enumerate(mints):
        for w in heavy:
            rows.append((mint, w, 1.0 + 0.1 * j))
    rows.append((mints[0], "cold_wallet", 1.0))
    edges = pl.DataFrame(rows, schema=["mint", "wallet", "sol"], orient="row")
    return tokens, edges


def test_cabal_student_finite_for_warm_wallets_and_nan_for_cold():
    tokens, edges = _cabal_frames()
    scores = cabal_wallet_scores(tokens, edges, cutoff=10**9)
    assert scores.height > 0
    heavy = scores.filter(pl.col("n") >= 8)
    cold = scores.filter(pl.col("n") < 8)
    assert heavy.height == 5
    for col in ("learned_p5", "learned_ev5"):
        vals = heavy[col].to_numpy().astype(np.float64)
        assert np.isfinite(vals).all()
        cold_vals = cold[col].to_numpy().astype(np.float64)
        assert np.isnan(cold_vals).all()


def _synthetic_calibration(n: int = 200) -> pl.DataFrame:
    x = np.linspace(0.0, 1.0, n)
    hit = x > 0.5
    return pl.DataFrame({
        "x": x,
        "mt": (np.arange(n) * 86400).astype(np.int64),
        "max_x": np.where(hit, 10.0, 1.2),
        "final_x": np.where(hit, 10.0, 1.2),
    })


def test_scrci_gate_rejects_disagreement_and_admits_agreement():
    assert scrci_gate(0.60, -0.10, analogue_count=100, seed_lcb=0.5) is False
    assert scrci_gate(-0.10, 0.60, analogue_count=100, seed_lcb=0.5) is False
    assert scrci_gate(0.60, 0.55, analogue_count=100, seed_lcb=0.5) is True
    assert scrci_gate(0.60, 0.55, analogue_count=3, seed_lcb=0.5) is False
    assert scrci_gate(0.60, 0.55, analogue_count=100, seed_lcb=-0.1) is False


def test_decide_emits_level_on_profitable_agreement_and_skips_hopeless():
    cal = _synthetic_calibration()
    out = decide(pl.DataFrame({"x": [1.0, 0.0]}), cal)
    assert out.shape == (2,)
    assert out[0] > 0
    assert out[1] == 0.0


def test_regime_conditioned_threshold_batch_invariant_and_adaptive():
    from qaggle.reputation import regime_conditioned_threshold

    rng = np.random.default_rng(42)
    train_scores = rng.beta(1.5, 20.0, size=5000)
    tau_neutral = regime_conditioned_threshold(train_scores, mkt_rate_recent=0.05, mkt_rate_baseline=0.05)
    tau_cold = regime_conditioned_threshold(train_scores, mkt_rate_recent=0.025, mkt_rate_baseline=0.05)
    tau_hot = regime_conditioned_threshold(train_scores, mkt_rate_recent=0.10, mkt_rate_baseline=0.05)
    assert 0.08 <= tau_cold < tau_neutral < tau_hot


def test_propagate_burner_reputation_scores_sybil_co_buyers():
    from qaggle.reputation import propagate_burner_reputation

    tokens, edges = _cabal_frames()
    scores = cabal_wallet_scores(tokens, edges, cutoff=10**9)
    prop = propagate_burner_reputation(scores, edges)
    cold_row = prop.filter(pl.col("wallet") == "cold_wallet")
    assert cold_row.height == 1
    assert np.isfinite(float(cold_row["learned_p5"][0]))
    assert np.isfinite(float(cold_row["learned_ev5"][0]))


def test_evt_gpd_tail_and_competing_risks_step_up():
    from qaggle.ev_engine import (
        competing_risks_step_up_tp,
        fit_evt_gpd_tail,
        gpd_tail_survival,
    )

    rng = np.random.default_rng(7)
    max_x = 1.0 + rng.pareto(a=2.2, size=2000) * 1.5
    xi, sigma, p_u = fit_evt_gpd_tail(max_x, threshold_u=2.0)
    assert -0.45 <= xi <= 0.85
    assert sigma > 0.0 and 0.0 < p_u <= 1.0
    surv = gpd_tail_survival((5.0, 7.0, 10.0, 15.0), 2.0, xi, sigma, p_u)
    assert surv.shape == (4,)
    assert np.all(np.diff(surv) <= 0.0)

    # Strong continuation with low rug hazard steps up from 5 -> 7/10; high rug hazard stays at 5
    p_strong = np.array([[0.35, 0.30, 0.25, 0.10], [0.35, 0.30, 0.25, 0.10]])
    tps = competing_risks_step_up_tp(p_strong, levels=(5.0, 7.0, 10.0, 15.0), p_early_rug=np.array([0.0, 0.50]))
    assert tps[0] >= 7.0
    assert tps[1] == 5.0


def test_joint_platt_monotonic_and_scrc_i_seed_and_pac_gates():
    from qaggle.ev_engine import (
        apply_platt_monotonic,
        calibrate_scrc_i_pac_threshold,
        estimate_competing_risks_hazards,
        fit_platt_monotonic,
        scrc_i_seed_gate,
    )

    rng = np.random.default_rng(101)
    n = 400
    z = rng.normal(size=n)
    max_x = np.exp(1.2 + 0.9 * z)
    levels = (3.0, 5.0, 7.0, 10.0)
    raw = np.column_stack([1.0 / (1.0 + np.exp(-(z - 0.3 * k))) for k in range(len(levels))])
    a, b = fit_platt_monotonic(raw, max_x, levels=levels)
    assert 0.25 <= a <= 2.50 and b.shape == (4,)
    cal = apply_platt_monotonic(raw, a, b)
    assert cal.shape == (n, 4)
    assert np.all(np.diff(cal, axis=1) <= 1e-12)

    # Epistemic 5-seed abstention gate
    ok_low_var, lcb_ok = scrc_i_seed_gate(np.array([0.40, 0.42, 0.38, 0.41, 0.39]), analogue_count=20)
    bad_high_var, _ = scrc_i_seed_gate(np.array([0.40, -0.60, 1.20, -0.50, 0.50]), analogue_count=20)
    bad_low_n, _ = scrc_i_seed_gate(np.array([0.40, 0.42, 0.38, 0.41, 0.39]), analogue_count=10)
    assert ok_low_var is True and lcb_ok > 0.0
    assert bad_high_var is False
    assert bad_low_n is False

    # PAC conformal threshold calibration
    tau_pac = calibrate_scrc_i_pac_threshold(z, max_x, tp_level=5.0, min_analogues=15)
    assert np.isfinite(tau_pac)

    # Competing-risks hazard estimator
    feat_df = pl.DataFrame({
        "curve_inventory_exit_share": [0.05, 0.90],
        "curve_whale3_exit_share": [0.0, 0.95],
        "quote_reserve_depletion_rate": [0.02, 0.80],
        "hawkes_obi_60s": [0.60, -0.70],
        "amm_fresh_capital_ratio": [0.85, 0.10],
    })
    h_rug, h_run = estimate_competing_risks_hazards(feat_df)
    assert h_rug[1] > h_rug[0]
    assert h_run[0] > h_run[1]


def test_cabal_wallet_features_propagates_to_burners():
    from qaggle.reputation import cabal_wallet_features

    tokens, edges = _cabal_frames()
    feats_prop = cabal_wallet_features(tokens, edges, propagate_burners=True)
    assert feats_prop.height > 0
    assert "learned_p5_weighted" in feats_prop.columns


def test_hawkes_feats_permutation_and_future_deletion_invariant_on_all_ties():
    """P-09 regression: exact row-order and future-row-deletion invariance when all swaps share a single timestamp."""
    pf_base = pl.DataFrame({
        "mint": ["M1"] * 4,
        "ts_rel": [-10, -10, -10, -10],
        "direction": ["buy", "sell", "buy", "sell"],
        "sol": [1.5, 0.5, 2.0, 1.0],
        "tok": [100.0, 30.0, 120.0, 60.0],
        "failed": [0, 0, 0, 0],
        "wallet": ["wB", "wA", "wD", "wC"],
        "new_price": [1.0, 1.0, 1.0, 1.0],
    })
    ps_base = pl.DataFrame({
        "mint": ["M1"] * 5,
        "ts_rel": [12, 12, 12, 12, 12],
        "direction": ["B", "S", "B", "S", "B"],
        "base_token": ["M1"] * 5,
        "sol": [3.0, 1.0, 2.5, 0.8, 4.0],
        "tok": [300.0, 100.0, 250.0, 80.0, 400.0],
        "signing_wallet": ["s3", "s1", "s2", "s5", "s4"],
        "new_price": [1.2, 1.1, 1.3, 1.15, 1.4],
        "pool_quote_token_reserves_after": [90.0] * 5,
        "pool_base_token_reserves_after": [1e6] * 5,
    })

    h_orig = hawkes_feats(pf_base, ps_base)
    rng = np.random.default_rng(2026)
    for _ in range(5):
        pf_perm = pf_base.sample(fraction=1.0, shuffle=True, seed=int(rng.integers(1, 10_000)))
        ps_perm = ps_base.sample(fraction=1.0, shuffle=True, seed=int(rng.integers(1, 10_000)))
        h_perm = hawkes_feats(pf_perm, ps_perm)
        for col in h_orig.columns:
            if col == "mint":
                continue
            np.testing.assert_allclose(
                h_orig[col].to_numpy(),
                h_perm[col].to_numpy(),
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"Permutation variance in {col}",
            )

    # Appending future swaps outside the observation window (ts_rel > 60 on AMM, ts_rel >= 0 on curve)
    # must leave all Hawkes features identically unchanged.
    pf_future = pl.concat([
        pf_base,
        pl.DataFrame({
            "mint": ["M1"],
            "ts_rel": [5],
            "direction": ["sell"],
            "sol": [50.0],
            "tok": [5000.0],
            "failed": [0],
            "wallet": ["wFuture"],
            "new_price": [0.1],
        }),
    ])
    ps_future = pl.concat([
        ps_base,
        pl.DataFrame({
            "mint": ["M1"],
            "ts_rel": [61],
            "direction": ["S"],
            "base_token": ["M1"],
            "sol": [99.0],
            "tok": [9900.0],
            "signing_wallet": ["sFuture"],
            "new_price": [0.05],
            "pool_quote_token_reserves_after": [10.0],
            "pool_base_token_reserves_after": [2e6],
        }),
    ])
    h_future = hawkes_feats(pf_future, ps_future)
    for col in h_orig.columns:
        if col == "mint":
            continue
        np.testing.assert_allclose(
            h_orig[col].to_numpy(),
            h_future[col].to_numpy(),
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"Future-deletion variance in {col}",
        )


