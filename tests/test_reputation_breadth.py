"""Causality and cold-start tests for the breadth reputation extensions."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from qaggle.reputation import (
    CREATOR_PRIOR_N,
    DAY_EMBARGO_S,
    DAY_S,
    WALLET_PRIOR_N,
    WIN_LAG_S,
    WSOL,
    breadth_reputation_features,
    creator_career_features,
    full_breadth_participants,
)

BREADTH_FEATURES = [
    "rep_participants_n",
    "rep_known_share",
    "rep_cold_start_share",
    "rep_hit3_wmean",
    "rep_hit5_wmean",
    "rep_hit8_wmean",
    "rep_hit3_max",
    "rep_hit5_max",
    "rep_hit8_max",
    "rep_hit3_min",
    "rep_hit5_min",
    "rep_hit8_min",
    "rep_elite_share",
    "rep_repeat_buyer_share",
    "rep_core_wallet_share",
    "rep_cont5_given3",
    "rep_cont8_given3",
]

CREATOR_FEATURES = [
    "cre_n_prior_launches",
    "cre_launches_per_day",
    "cre_secs_since_prev_launch",
    "cre_is_repeat_launcher",
    "cre_hit3_rate",
    "cre_hit5_rate",
    "cre_cont5_given3",
    "cre_cont8_given3",
]


def _row(df: pl.DataFrame, mint: str) -> dict:
    return df.filter(pl.col("mint") == mint).row(0, named=True)


def _finite(df: pl.DataFrame, cols) -> bool:
    return not np.isnan(df.select(cols).to_numpy().astype(np.float64)).any()


def _roster(rows: list[tuple[str, str, float]]) -> pl.DataFrame:
    return pl.DataFrame({
        "mint": [r[0] for r in rows],
        "wallet": [r[1] for r in rows],
        "sol": [r[2] for r in rows],
    })


def _labels(rows: list[tuple[str, int, float]]) -> pl.DataFrame:
    return pl.DataFrame({
        "mint": [r[0] for r in rows],
        "mt": [r[1] for r in rows],
        "max_x": [r[2] for r in rows],
    })


def _pumpswap(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame({
        "mint": [r[0] for r in rows],
        "ts_rel": [r[1] for r in rows],
        "sol": [r[2] for r in rows],
        "signing_wallet": [r[3] for r in rows],
        "direction": [r[4] for r in rows],
        "base_token": [r[5] for r in rows],
    })


def _pumpfun(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame({
        "mint": [r[0] for r in rows],
        "ts_rel": [r[1] for r in rows],
        "sol": [r[2] for r in rows],
        "wallet": [r[3] for r in rows],
        "direction": [r[4] for r in rows],
        "failed": [r[5] for r in rows],
    })


def test_full_breadth_participants_keeps_every_buyer_without_top_k():
    amm_rows = [
        ("A", ts, float(i + 1), f"w{i}", "B", "A")
        for i, ts in enumerate(range(25))
    ]
    amm_rows += [
        ("A", 10, 7.0, "w3", "B", "A"),          # duplicate wallet, sums
        ("A", 5, 9.0, "seller", "S", "A"),        # sell, ignored
        ("A", 61, 9.0, "late", "B", "A"),         # outside the window
        ("A", 5, 4.0, "wsol", "S", WSOL),         # WSOL base => buy
    ]
    ps = _pumpswap(amm_rows)
    pf = _pumpfun([
        ("A", -100, 1.0, "w0", "buy", 0),
        ("A", -10, 2.0, "curve_new", "buy", 0),
        ("A", 10, 3.0, "post_migration", "buy", 0),
        ("A", -20, 4.0, "curve_failed", "buy", 1),
        ("A", -30, 5.0, "curve_seller", "sell", 0),
    ])

    out = full_breadth_participants(ps, pf).sort(["mint", "wallet"])
    wallets = set(out["wallet"].to_list())

    assert len(wallets) == 27  # 25 w0..w24 plus wsol and curve_new
    assert "seller" not in wallets and "late" not in wallets
    assert "post_migration" not in wallets
    assert "curve_failed" not in wallets and "curve_seller" not in wallets
    assert out.filter(pl.col("wallet") == "w3")["sol"][0] == pytest.approx(11.0)
    assert out.filter(pl.col("wallet") == "w0")["sol_curve"][0] == pytest.approx(1.0)
    assert out.filter(pl.col("wallet") == "curve_new")["sol_amm"][0] == 0.0


def test_full_breadth_participants_is_lazy_friendly():
    ps = pl.DataFrame({
        "mint": ["A"], "ts_rel": [1], "sol": [2.0],
        "signing_wallet": ["a"], "direction": ["B"], "base_token": ["A"],
    })
    out = full_breadth_participants(ps.lazy())
    assert out.height == 1
    assert set(out.columns) == {"mint", "wallet", "sol", "sol_amm", "sol_curve"}


def test_breadth_features_exclude_unresolved_future_row():
    roster = _roster([("X", "w1", 1.0), ("X", "w2", 1.0), ("X", "w3", 1.0)])
    base = _labels([("m0", 0, 10.0), ("m1", 1000, 5.0)])
    future = _labels([
        ("m0", 0, 10.0),
        ("m1", 1000, 5.0),
        ("m2", 5000 - WIN_LAG_S + 1, 10.0),  # 1s too fresh
    ])
    base_roster = pl.concat([roster, _roster([("m0", "w1", 1.0), ("m1", "w2", 1.0)])])
    future_roster = pl.concat([
        roster,
        _roster([("m0", "w1", 1.0), ("m1", "w2", 1.0), ("m2", "w3", 1.0)]),
    ])

    a = _row(
        breadth_reputation_features(base_roster, base, {"X": 5000}, enforce_day_embargo=False),
        "X",
    )
    b = _row(
        breadth_reputation_features(future_roster, future, {"X": 5000}, enforce_day_embargo=False),
        "X",
    )

    for col in BREADTH_FEATURES:
        assert a[col] == pytest.approx(b[col]), col


def test_breadth_features_resolution_lag_boundary_is_inclusive():
    roster = pl.concat([
        _roster([("X", "w1", 1.0), ("X", "w2", 1.0)]),
        _roster([("m0", "w1", 1.0), ("m1", "w2", 1.0)]),
    ])
    at_cut = _labels([("m0", 0, 1.0), ("m1", 5000 - WIN_LAG_S, 10.0)])
    just_after = _labels([("m0", 0, 1.0), ("m1", 5000 - WIN_LAG_S + 1, 10.0)])

    a = _row(breadth_reputation_features(roster, at_cut, {"X": 5000}, enforce_day_embargo=False), "X")
    b = _row(breadth_reputation_features(roster, just_after, {"X": 5000}, enforce_day_embargo=False), "X")

    assert a["rep_known_share"] == pytest.approx(1.0)
    assert b["rep_known_share"] == pytest.approx(0.5)


def test_breadth_features_day_embargo():
    cutoff = 2 * DAY_S + 100
    roster = pl.concat([
        _roster([("X", "w1", 1.0)]),
        _roster([("m0", "w1", 1.0)]),
    ])
    inside = _labels([("m0", 2 * DAY_S - DAY_EMBARGO_S, 10.0)])
    outside = _labels([("m0", 2 * DAY_S - DAY_EMBARGO_S + 1, 10.0)])

    emb_in = _row(breadth_reputation_features(roster, inside, {"X": cutoff}, enforce_day_embargo=True), "X")
    emb_out = _row(breadth_reputation_features(roster, outside, {"X": cutoff}, enforce_day_embargo=True), "X")
    raw_out = _row(breadth_reputation_features(roster, outside, {"X": cutoff}, enforce_day_embargo=False), "X")

    assert emb_in["rep_known_share"] == pytest.approx(1.0)
    assert emb_out["rep_known_share"] == pytest.approx(0.0)
    assert raw_out["rep_known_share"] == pytest.approx(1.0)


def test_breadth_cold_start_uses_neutral_prior_without_nan():
    roster = _roster([("X", "unseen", 2.0)])
    labels = _labels([("m0", 0, 1.0)])
    roster = pl.concat([roster, _roster([("m0", "someone_else", 1.0)])])

    feat = breadth_reputation_features(roster, labels, {"X": 5000}, enforce_day_embargo=False)
    row = _row(feat, "X")
    prior5 = (0 + 1.0) / (1 + 15.0)

    assert _finite(feat, BREADTH_FEATURES)
    assert row["rep_participants_n"] == 1
    assert row["rep_known_share"] == 0.0
    assert row["rep_cold_start_share"] == 1.0
    assert row["rep_hit5_wmean"] == pytest.approx(prior5)
    assert row["rep_hit5_max"] == pytest.approx(prior5)
    assert row["rep_hit5_min"] == pytest.approx(prior5)
    assert row["rep_cont5_given3"] == pytest.approx(1.0 / 15.0)


def test_breadth_empty_history_is_finite():
    roster = _roster([("X", "w1", 1.0)])
    labels = _labels([])
    feat = breadth_reputation_features(roster, labels, 5000, enforce_day_embargo=False)
    assert _finite(feat, BREADTH_FEATURES)
    assert _row(feat, "X")["rep_known_share"] == 0.0


def test_breadth_repeat_core_and_known_shares():
    hist = [
        ("m0", "w1"), ("m1", "w1"), ("m2", "w1"), ("m3", "w1"), ("m4", "w1"), ("m5", "w1"),
        ("m0", "w2"), ("m1", "w2"), ("m2", "w2"),
        ("m0", "w3"), ("m1", "w3"),
        ("m0", "w4"),
    ]
    roster = _roster([("X", w, 1.0) for w in ("w1", "w2", "w3", "w4", "w5")])
    roster = pl.concat([roster, _roster([(m, w, 1.0) for m, w in hist])])
    labels = _labels([(f"m{i}", i * 1000, 10.0 if i < 3 else 1.0) for i in range(6)])

    row = _row(
        breadth_reputation_features(roster, labels, {"X": 100_000}, enforce_day_embargo=False),
        "X",
    )

    assert row["rep_participants_n"] == 5
    assert row["rep_known_share"] == pytest.approx(4 / 5)
    assert row["rep_cold_start_share"] == pytest.approx(1 / 5)
    assert row["rep_repeat_buyer_share"] == pytest.approx(3 / 5)
    assert row["rep_core_wallet_share"] == pytest.approx(1 / 5)


def test_breadth_continuation_targets_are_shrunk_conditional_rates():
    hist = [("m0", 3.0), ("m1", 3.0), ("m2", 5.0), ("m3", 8.0)]
    roster = _roster([("X", "w", 1.0)] + [(m, "w", 1.0) for m, _ in hist])
    labels = _labels([(m, i * 1000, mx) for i, (m, mx) in enumerate(hist)])

    row = _row(
        breadth_reputation_features(roster, labels, {"X": 100_000}, enforce_day_embargo=False),
        "X",
    )
    prior_c5 = (2 + 1.0) / (4 + 15.0)
    prior_c8 = (1 + 1.0) / (4 + 15.0)
    exp5 = (2 + WALLET_PRIOR_N * prior_c5) / (4 + WALLET_PRIOR_N)
    exp8 = (1 + WALLET_PRIOR_N * prior_c8) / (4 + WALLET_PRIOR_N)

    assert row["rep_cont5_given3"] == pytest.approx(exp5)
    assert row["rep_cont8_given3"] == pytest.approx(exp8)
    assert 0.0 < row["rep_cont8_given3"] < row["rep_cont5_given3"] < 1.0


def test_creator_career_block_and_resolution_lag():
    labels = pl.DataFrame({
        "mint": ["m0", "m1", "m2"],
        "creator": ["c1", "c1", "c1"],
        "mt": [0, 100, 5000 - WIN_LAG_S + 1],
        "max_x": [10.0, 3.0, 8.0],
    })
    tokens = pl.DataFrame({"mint": ["X", "Y"], "creator": ["c1", "never"], "mt": [5000, 5000]})

    feat = creator_career_features(tokens, labels, enforce_day_embargo=False)
    x = _row(feat, "X")
    y = _row(feat, "Y")

    assert _finite(feat, CREATOR_FEATURES)
    assert x["cre_n_prior_launches"] == 2
    assert x["cre_hit3_rate"] > x["cre_hit5_rate"]
    assert x["cre_is_repeat_launcher"] == 1
    assert x["cre_secs_since_prev_launch"] == pytest.approx(4900)
    assert x["cre_launches_per_day"] == pytest.approx(2.0)

    assert y["cre_n_prior_launches"] == 0
    assert y["cre_secs_since_prev_launch"] == -1.0
    assert y["cre_is_repeat_launcher"] == 0
    assert 0.0 < y["cre_hit5_rate"] < 1.0


def test_creator_career_continuation_shrinkage_and_boundary():
    labels = pl.DataFrame({
        "mint": ["m0", "m1", "m2", "m3"],
        "creator": ["c1"] * 4,
        "mt": [0, 100, 200, 5000 - WIN_LAG_S],
        "max_x": [3.0, 3.0, 5.0, 8.0],
    })
    tokens = pl.DataFrame({"mint": ["X"], "creator": ["c1"], "mt": [5000]})

    row = _row(creator_career_features(tokens, labels, enforce_day_embargo=False), "X")
    prior_c5 = (2 + 1.0) / (4 + 15.0)
    prior_c8 = (1 + 1.0) / (4 + 15.0)
    exp5 = (2 + CREATOR_PRIOR_N * prior_c5) / (4 + CREATOR_PRIOR_N)
    exp8 = (1 + CREATOR_PRIOR_N * prior_c8) / (4 + CREATOR_PRIOR_N)

    assert row["cre_n_prior_launches"] == 4  # inclusive boundary
    assert row["cre_cont5_given3"] == pytest.approx(exp5)
    assert row["cre_cont8_given3"] == pytest.approx(exp8)
    assert row["cre_cont8_given3"] < row["cre_cont5_given3"]


def test_creator_career_day_embargo_and_future_exclusion():
    cutoff = 2 * DAY_S + 100
    labels = pl.DataFrame({
        "mint": ["m0", "m1"],
        "creator": ["c1", "c1"],
        "mt": [2 * DAY_S - DAY_EMBARGO_S, 2 * DAY_S - DAY_EMBARGO_S + 1],
        "max_x": [10.0, 10.0],
    })
    tokens = pl.DataFrame({"mint": ["X"], "creator": ["c1"], "mt": [cutoff]})

    emb = _row(creator_career_features(tokens, labels, enforce_day_embargo=True), "X")
    raw = _row(creator_career_features(tokens, labels, enforce_day_embargo=False), "X")

    assert emb["cre_n_prior_launches"] == 1
    assert raw["cre_n_prior_launches"] == 2


def test_wallet_posterior_features_causality_variance_and_cold_start():
    from qaggle.reputation import wallet_posterior_features

    roster = pl.concat([
        _roster([("X", "w_ace", 5.0), ("X", "w_cold", 1.0)]),
        _roster([("m0", "w_ace", 1.0), ("m1", "w_ace", 1.0), ("m2", "w_ace", 1.0)]),
    ])
    labels = _labels([
        ("m0", 100, 10.0),
        ("m1", 200, 6.0),
        ("m2", 5000 - WIN_LAG_S + 1, 10.0),  # unresolved at t=5000
    ])
    out = wallet_posterior_features(roster, labels, {"X": 5000}, prior_ns=(2.0, 1.0), enforce_day_embargo=False)
    assert out.height == 1
    row = _row(out, "X")
    assert row["repb2_hit5_n"] == pytest.approx(2.0)  # m2 excluded by resolution lag
    assert row["repb1_hit5_mean"] > row["repb2_hit5_mean"] > 0.0
    assert row["repb2_hit5_var"] > 0.0
    assert 0.0 < row["repb2_cont8_given3"] <= row["repb2_cont5_given3"] < 1.0


