"""Focused tests for Task 05: Hawkes, AMM physics, cabal student, SCRC-I gate."""

from __future__ import annotations

import math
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
    potential_cols = [c for c in h.columns if c.startswith("hawkes_buy_") or c.startswith("hawkes_sell_")]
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
