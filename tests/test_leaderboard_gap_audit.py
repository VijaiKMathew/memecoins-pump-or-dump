import pandas as pd
import pytest

from tools.eval.leaderboard_gap_audit import (
    active_day_fraction,
    best_day_share,
    dormancy_verdict,
    ex_best_one,
    load_wf_rows,
    project_days,
    ranking_participant_summary,
    summarize_daily_pnl,
)


def test_best_day_share_and_ex_best_one():
    pnls = [1.0, 2.0, 3.0]
    assert best_day_share(pnls) == pytest.approx(50.0)
    assert ex_best_one(pnls) == pytest.approx(3.0)


def test_best_day_share_is_none_when_total_non_positive():
    assert best_day_share([-1.0, 0.0]) is None


def test_active_day_fraction():
    assert active_day_fraction([0, 0, 2, 3]) == pytest.approx(0.5)
    assert active_day_fraction([]) == 0.0


def test_project_days_scales_linear_expectation():
    assert project_days(10.1, 21, horizon=14) == pytest.approx(6.733333, rel=1e-5)


def test_summarize_daily_pnl_known_frame():
    rows = [
        {"day": "d1", "takes": 0, "hits": 0, "pnl": 0.0},
        {"day": "d2", "takes": 1, "hits": 0, "pnl": -1.0},
        {"day": "d3", "takes": 1, "hits": 1, "pnl": 3.7},
    ]
    s = summarize_daily_pnl(rows)
    assert s["n_days"] == 3
    assert s["total_pnl"] == pytest.approx(2.7)
    assert s["takes"] == 2
    assert s["hits"] == 1
    assert s["precision"] == pytest.approx(0.5)
    assert s["active_days"] == 2
    assert s["zero_take_days"] == 1
    assert s["active_day_fraction"] == pytest.approx(2 / 3)
    assert s["best_day"] == pytest.approx(3.7)
    assert s["ex_best1"] == pytest.approx(-1.0)
    assert s["worst_day"] == pytest.approx(-1.0)
    assert s["median_day"] == pytest.approx(0.0)
    assert s["best_day_share"] == pytest.approx(3.7 / 2.7 * 100)


def test_dormancy_verdict_rejects_sparse_champion_like_window():
    # 21 folds, only 4 active days -> 0.19 active fraction, below the 0.20 floor.
    rows = [
        {"day": f"d{i}", "takes": (1 if i < 4 else 0), "hits": (1 if i < 3 else 0), "pnl": 0.0}
        for i in range(21)
    ]
    s = summarize_daily_pnl(rows)
    ok, reasons = dormancy_verdict(s, min_active_fraction=0.20, min_takes_per_active_day=1.0)
    assert ok is False
    assert any("active-day" in r for r in reasons)


def test_dormancy_verdict_accepts_active_policy():
    rows = [
        {"day": f"d{i}", "takes": (2 if i % 2 == 0 else 0), "hits": 0, "pnl": 0.0}
        for i in range(10)
    ]
    s = summarize_daily_pnl(rows)
    ok, reasons = dormancy_verdict(s, min_active_fraction=0.20, min_takes_per_active_day=1.0)
    assert ok is True, reasons


def test_dormancy_verdict_fails_on_zero_active_days():
    s = summarize_daily_pnl([{"day": "d1", "takes": 0, "hits": 0, "pnl": 0.0}])
    ok, reasons = dormancy_verdict(s)
    assert ok is False
    assert reasons


def test_ranking_participant_summary_zero_trade_dormancy():
    df = pd.DataFrame(
        {
            "test_day": ["2026-10-30", "2026-10-31", "2026-11-01"],
            "participant": ["vijaikm"] * 3,
            "pnl_day": [0.0, 0.0, 0.0],
            "takes": [0.0, 0.0, 0.0],
            "status": ["ok"] * 3,
        }
    )
    s = ranking_participant_summary(df, "vijaikm")
    assert s["days_evaluated"] == 3
    assert s["active_days"] == 0
    assert s["takes"] == 0
    assert s["cum_pnl"] == pytest.approx(0.0)
    assert s["avg_takes_per_day"] == pytest.approx(0.0)


def test_load_wf_rows_filters_q_and_tp(tmp_path):
    p = tmp_path / "rows.csv"
    pd.DataFrame(
        {
            "day": ["d1", "d1", "d2"],
            "q": [0.002, 0.05, 0.002],
            "tp": [5.0, 5.0, 5.0],
            "takes": [1, 9, 1],
            "hits": [1, 1, 0],
            "pnl": [3.7, 1.0, -1.0],
        }
    ).to_csv(p, index=False)
    got = load_wf_rows(p, q=0.002, tp=5.0)
    assert len(got) == 2
    assert set(got["day"]) == {"d1", "d2"}
