"""The simulator must be causal, per-token, and embargoed."""

from __future__ import annotations

import numpy as np
import polars as pl

from qaggle.simulator import PolicyParams, simulate_day, summarize, walk_forward


def _frame(n_per_day: int = 150, hits_per_day: int = 4) -> pl.DataFrame:
    """Three synthetic days; the first `hits_per_day` tokens of each day hit 5x.

    Timestamps are real UTC midnights so the embargo arithmetic behaves exactly
    as it does on the competition data. The day size is chosen so that the
    default `min_train_tokens` (200) is satisfied by the two training days.
    """
    from qaggle.simulator import day_start_ts

    rows = []
    for day in ("2026-09-01", "2026-09-02", "2026-09-03"):
        base_ts = day_start_ts(day)
        for i in range(n_per_day):
            rows.append({
                "mint": f"{day}-{i:03d}", "day": day,
                "mt": base_ts + i * 60,
                "max_x": 6.0 if i < hits_per_day else 1.0,
                "final_x": 0.4,
                "is_test": 0,
                "score": 0.30 if i < hits_per_day else 0.01,
                "score_blend": 0.30 if i < hits_per_day else 0.01,
                "score_known": 0.30 if i < hits_per_day else 0.01,
                "rep_buyer_rate5": 0.30, "rep_best_buyer_rate5": 0.1,
                "rep_buyer_rate12": 0.0, "rep_known_share": 1.0,
                "a_sol": 300.0, "a_net_sol": 100.0, "pool_sol_60s": 120.0,
                "a_wallets": 200, "a_buy_share": 0.6, "a_dd": 0.95,
                "a_late_buy_share": 0.6, "a_top1": 0.1,
                "curve_inventory_exit_share": 0.01,
                "c_duration": 120.0, "c_wallets": 120, "c_top1_share": 0.05,
                "hawkes_obi_60s": 0.6,
                "ballistic_arrival_ratio_5x": 0.9, "bundled_buys_count": 0.0,
            })
    return pl.DataFrame(rows)


def test_cut_uses_only_the_embargoed_training_window() -> None:
    """A token whose score moves after the cutoff must not move the cut."""
    df = _frame()
    params = PolicyParams(core_quantile=0.9, window_days=2)
    base = simulate_day(df, "2026-09-03", params)

    # Inject a huge score on the evaluation day itself - the cut must not move.
    bumped = df.with_columns(
        pl.when(pl.col("day") == "2026-09-03").then(pl.col("score") * 1000.0)
        .otherwise(pl.col("score")).alias("score"),
        pl.when(pl.col("day") == "2026-09-03").then(pl.col("score_blend") * 1000.0)
        .otherwise(pl.col("score_blend")).alias("score_blend"),
    )
    after = simulate_day(bumped, "2026-09-03", params)
    assert after.cut == base.cut


def test_decisions_are_per_token_invariant() -> None:
    """Removing another token must not change any surviving token's tp (F-08)."""
    df = _frame()
    params = PolicyParams(core_quantile=0.9)
    full = simulate_day(df, "2026-09-03", params)
    reduced = simulate_day(
        df.filter(pl.col("mint") != "2026-09-03-005"), "2026-09-03", params
    )
    for mint, tp in full.tp_by_mint.items():
        if mint == "2026-09-03-005":
            continue
        assert reduced.tp_by_mint.get(mint, 0.0) == tp, mint


def test_tp_is_never_outside_the_allowed_range() -> None:
    df = _frame()
    res = simulate_day(df, "2026-09-03", PolicyParams(core_quantile=0.9))
    for tp in res.tp_by_mint.values():
        assert tp == 0.0 or 3.0 <= tp <= 100.0


def test_a_day_with_too_few_training_tokens_takes_nothing() -> None:
    """A degenerate training window must not produce a zero cut that admits everything."""
    df = _frame()
    params = PolicyParams(core_quantile=0.9975, min_train_tokens=10_000)
    res = simulate_day(df, "2026-09-03", params)
    assert res.takes == 0
    assert res.pnl == 0.0


def test_walk_forward_returns_one_row_per_day() -> None:
    df = _frame()
    rows = walk_forward(df, ["2026-09-02", "2026-09-03"], PolicyParams(core_quantile=0.9))
    assert rows.height == 2
    assert rows["day"].to_list() == ["2026-09-02", "2026-09-03"]


def test_summarize_reports_dormancy_metrics() -> None:
    rows = pl.DataFrame({
        "day": ["a", "b", "c", "d"],
        "takes": [3, 0, 0, 2],
        "hits": [1, 0, 0, 1],
        "pnl": [2.0, 0.0, 0.0, -1.0],
    })
    s = summarize(rows)
    assert s["active_days"] == 2
    assert abs(s["active_day_fraction"] - 0.5) < 1e-9
    assert s["zero_take_streak"] == 2
    assert abs(s["ex_best1"] - (-1.0)) < 1e-9
    assert abs(s["worst_day"] - (-1.0)) < 1e-9
    assert abs(s["best_day_share"] - 2.0) < 1e-9


def test_summarize_on_an_empty_frame_is_safe() -> None:
    empty = pl.DataFrame({
        "day": [], "takes": [], "hits": [], "pnl": [],
    }, schema={"day": pl.String, "takes": pl.Int64, "hits": pl.Int64, "pnl": pl.Float64})
    s = summarize(empty)
    assert s["total"] == 0.0
    assert s["active_day_fraction"] == 0.0


def test_the_regime_gate_blocks_takes_on_a_dead_market() -> None:
    df = _frame()
    # The synthetic market's trailing-24h hit rate is ~2.7%.
    live = simulate_day(
        df, "2026-09-03", PolicyParams(core_quantile=0.9, regime_min_mkt_hit5_24h=0.02)
    )
    dead = simulate_day(
        df, "2026-09-03", PolicyParams(core_quantile=0.9, regime_min_mkt_hit5_24h=0.99)
    )
    assert live.takes > 0
    assert dead.takes == 0


def test_the_sleeve_never_overlaps_the_core() -> None:
    df = _frame()
    params = PolicyParams(core_quantile=0.99, sleeve_enabled=True, sleeve_target_takes=5)
    res = simulate_day(df, "2026-09-03", params)
    core = {m for m, t in res.tp_by_mint.items() if t == params.core_tp}
    sleeve = {m for m, t in res.tp_by_mint.items() if t == params.sleeve_tp}
    assert not (core & sleeve)


def test_the_sleeve_is_stable_under_token_removal() -> None:
    """Removing an unrelated token must not change the sleeve's membership."""
    df = _frame()
    params = PolicyParams(core_quantile=0.99, sleeve_enabled=True, sleeve_target_takes=5)
    full = simulate_day(df, "2026-09-03", params)
    reduced = simulate_day(
        df.filter(pl.col("mint") != "2026-09-03-000"), "2026-09-03", params
    )
    assert set(full.tp_by_mint) - set(reduced.tp_by_mint) <= {"2026-09-03-000"}


def test_simulation_is_deterministic() -> None:
    df = _frame()
    p = PolicyParams(core_quantile=0.9, sleeve_enabled=True)
    a = simulate_day(df, "2026-09-03", p)
    b = simulate_day(df, "2026-09-03", p)
    assert a.tp_by_mint == b.tp_by_mint
    assert a.pnl == b.pnl
