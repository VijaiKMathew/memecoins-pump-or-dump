"""Causality, embargo, and shrinkage tests for qaggle.reputation."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from qaggle.reputation import (
    DAY_EMBARGO_S,
    DAY_S,
    WIN_LAG_S,
    WSOL,
    _causal_cutoff,
    _shrink_rate,
    compute_creator_reputation,
    compute_wallet_reputation,
    first_minute_buyer_edges,
)


def _creator_df(mts, mxs, creators=None):
    n = len(mts)
    return pl.DataFrame({
        "mint": [f"m{i}" for i in range(n)],
        "creator": creators if creators is not None else ["c1"] * n,
        "mt": mts,
        "max_x": mxs,
    })


def _row(df: pl.DataFrame, mint: str) -> dict:
    return df.filter(pl.col("mint") == mint).row(0, named=True)


def _no_nan(df: pl.DataFrame, exclude=("mint",)) -> bool:
    cols = [c for c in df.columns if c not in exclude]
    return not np.isnan(df.select(cols).to_numpy().astype(np.float64)).any()


def test_causal_cutoff_formula():
    day2 = 2 * DAY_S
    mts = np.array([day2 + 100], dtype=np.int64)
    assert _causal_cutoff(mts, enforce_day_embargo=False)[0] == mts[0] - WIN_LAG_S
    assert _causal_cutoff(mts, enforce_day_embargo=True)[0] == day2 - DAY_EMBARGO_S
    assert _causal_cutoff(mts, enforce_day_embargo=True)[0] <= mts[0] - WIN_LAG_S


def test_creator_resolution_lag_excludes_unresolved_past():
    train = _creator_df([1000, 2000, 5000], [10.0, 1.0, 2.0])
    rep = compute_creator_reputation(train, enforce_day_embargo=False)

    m0 = _row(rep, "m0")
    m1 = _row(rep, "m1")
    m2 = _row(rep, "m2")

    assert m0["creator_past_launches"] == 0
    assert m1["creator_past_launches"] == 0
    assert m1["creator_past_wins"] == 0
    assert m1["creator_win_rate"] != pytest.approx(1.0)
    assert m2["creator_past_launches"] == 1
    assert m2["creator_past_wins"] == 1
    assert m2["creator_has_win"] == 1.0


def test_creator_resolution_lag_boundary_is_inclusive():
    train = _creator_df([1000, 1001, 4600, 4601], [10.0, 10.0, 2.0, 2.0])
    rep = compute_creator_reputation(train, enforce_day_embargo=False)
    at_cut = _row(rep, "m2")
    just_past = _row(rep, "m3")

    assert at_cut["creator_past_launches"] == 1
    assert just_past["creator_past_launches"] == 2


def test_creator_day_boundary_embargo():
    day2 = 2 * DAY_S
    mts = [1000, day2 - DAY_EMBARGO_S, day2 - DAY_EMBARGO_S + 1, day2 - WIN_LAG_S, day2 + 100]
    train = _creator_df(mts, [10.0, 10.0, 10.0, 10.0, 2.0])
    rep = compute_creator_reputation(train, enforce_day_embargo=True)
    cur = _row(rep, "m4")

    assert cur["creator_past_launches"] == 2
    assert cur["creator_past_wins"] == 2

    for mt_past in (day2 - DAY_EMBARGO_S + 1, day2 - WIN_LAG_S):
        assert mt_past > min(day2 + 100 - WIN_LAG_S, day2 - DAY_EMBARGO_S)


def test_shrinkage_bounded_and_monotone_in_hits():
    prior = 0.2
    hits = np.array([0, 1, 2, 3], dtype=np.float64)
    counts = np.full(4, 3.0)
    rates = _shrink_rate(hits, counts, prior, 5.0)

    assert np.all(rates > 0.0)
    assert np.all(rates < 1.0)
    assert np.all(np.diff(rates) > 0.0)
    assert rates[0] == pytest.approx((0 + 5 * prior) / (3 + 5))
    assert rates[-1] == pytest.approx((3 + 5 * prior) / (3 + 5))


def test_creator_output_rate_bounded_and_monotone_across_creators():
    mts = [0, 5000, 10000, 15000, 20000, 25000, 30000, 35000]
    mxs = [10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 2.0, 2.0]
    creators = ["hi", "hi", "hi", "lo", "lo", "lo", "hi", "lo"]
    rep = compute_creator_reputation(_creator_df(mts, mxs, creators), enforce_day_embargo=False)

    hi = _row(rep, "m6")
    lo = _row(rep, "m7")
    assert hi["creator_past_launches"] == 3
    assert hi["creator_past_wins"] == 3
    assert lo["creator_past_launches"] == 3
    assert lo["creator_past_wins"] == 0
    assert 0.0 < lo["creator_win_rate"] < hi["creator_win_rate"] < 1.0
    assert _no_nan(rep)


def _four_wallet_edges(mints, sol=1.0):
    return pl.DataFrame({
        "mint": [m for m in mints for _ in range(4)],
        "wallet": [f"w{k}" for _ in mints for k in range(4)],
        "sol": [sol] * (4 * len(mints)),
    })


def test_wallet_resolution_lag_excludes_unresolved_edges():
    mints = ["m0", "m1", "m2", "m3", "m4", "m5"]
    tokens = pl.DataFrame({
        "mint": mints,
        "mt": [0, 500, 1000, 2000, 3000, 5000],
        "max_x": [10.0, 10.0, 10.0, 10.0, 1.0, 1.0],
    })
    rep = compute_wallet_reputation(tokens, _four_wallet_edges(mints), enforce_day_embargo=False)

    early = _row(rep, "m4")
    latest = _row(rep, "m5")

    assert early["w_known"] == 0
    assert latest["w_known"] == 4
    assert latest["w_hit_max"] > 0.0
    assert _no_nan(rep)


def test_wallet_day_boundary_embargo():
    day2 = 2 * DAY_S
    mts = [1000, day2 - DAY_EMBARGO_S, day2 - DAY_EMBARGO_S + 1, day2 - WIN_LAG_S, day2 + 100]
    mints = [f"m{i}" for i in range(len(mts))]
    tokens = pl.DataFrame({"mint": mints, "mt": mts, "max_x": [10.0] * len(mts)})
    edges = _four_wallet_edges(mints)

    embargoed = _row(
        compute_wallet_reputation(tokens, edges, enforce_day_embargo=True),
        f"m{len(mts) - 1}",
    )
    unembargoed = _row(
        compute_wallet_reputation(tokens, edges, enforce_day_embargo=False),
        f"m{len(mts) - 1}",
    )

    assert embargoed["w_known"] == 0
    assert unembargoed["w_known"] == 4


def test_wallet_shrinkage_bounded():
    tokens = pl.DataFrame({
        "mint": ["a", "b", "c", "d"],
        "mt": [0, 4000, 8000, 12000],
        "max_x": [10.0, 1.0, 10.0, 1.0],
    })
    edges = pl.DataFrame({
        "mint": ["a", "b", "c", "d"],
        "wallet": ["w1", "w1", "w1", "w1"],
        "sol": [5.0, 3.0, 4.0, 1.0],
    })
    rep = compute_wallet_reputation(tokens, edges, enforce_day_embargo=False)

    assert rep.height == 4
    assert _no_nan(rep)
    for col in ("w_hit_max", "w_hit_mean", "w_hit_top3", "w_hit_weighted"):
        vals = rep[col].to_numpy()
        assert np.all(vals > 0.0)
        assert np.all(vals < 1.0)


def test_first_minute_buyer_edges_wsol_inversion_and_top_k():
    pumpswap = pl.DataFrame({
        "mint": ["A", "A", "A", "A", "A", "A"],
        "ts_rel": [0, 10, 20, 30, 61, 5],
        "sol": [5.0, 3.0, 1.0, 4.0, 100.0, 2.0],
        "signing_wallet": ["a", "b", "c", "wsolbuyer", "late", "sell"],
        "direction": ["B", "B", "B", "S", "B", "S"],
        "base_token": ["A", "A", "A", WSOL, "A", "A"],
    })
    edges = first_minute_buyer_edges(pumpswap, top_k=2)

    assert edges.height == 2
    assert set(edges["wallet"].to_list()) == {"a", "wsolbuyer"}
    assert _row(edges, "A")["wallet"] == "a"
    assert edges.filter(pl.col("wallet") == "wsolbuyer")["sol"][0] == 4.0
