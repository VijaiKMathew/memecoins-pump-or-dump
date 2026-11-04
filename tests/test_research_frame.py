from __future__ import annotations

import polars as pl
import pytest

from qaggle.repo import processed_root


def test_breadth_features_are_live_not_single_day():
    files = sorted(processed_root().glob("full_dataset_*.parquet"))
    if not files:
        pytest.skip("full_dataset caches not built")
    df = pl.concat(
        [pl.read_parquet(f) for f in files], how="diagonal_relaxed"
    ).unique(subset=["mint", "mt"], keep="first")
    known = df["rep_known_share"].cast(pl.Float64)
    assert known.null_count() < df.height
    assert float(known.mean()) > 0.10, "rep_known_share is identically zero (F-20)"
    assert float(known.max()) > 0.50
    cold = df["rep_cold_start_share"].cast(pl.Float64)
    assert float(cold.mean()) < 0.95, "every wallet is cold-started (F-20)"
    assert float(df["rep_hit5_wmean"].cast(pl.Float64).n_unique()) > 10
