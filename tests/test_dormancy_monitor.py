"""Unit tests for the dormancy monitor pure helpers (P0-4)."""

from __future__ import annotations

import numpy as np
import polars as pl

from qaggle.policy import ReputationPolicyConfig
from tools.ops.dormancy_monitor import consecutive_dormant_days, dormancy_rows

DAY = 86400


def _epoch(day: str) -> int:
    return int(pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])


def _synthetic_frame() -> tuple[pl.DataFrame, list[str]]:
    """1000 train rows under a 0.998 quantile plus three evaluation days."""
    train_day = "2026-01-01"
    eval_days = ["2026-01-10", "2026-01-11", "2026-01-12"]
    train_mt = _epoch(train_day) + 100
    n_train = 1000
    rows = {
        "mint": [f"train{i}" for i in range(n_train)],
        "mt": [train_mt + i for i in range(n_train)],
        "max_x": [1.0] * n_train,
        "final_x": [0.5] * n_train,
        "day": [train_day] * n_train,
        "rep_buyer_rate5": np.linspace(0.0, 1.0, n_train).tolist(),
        "rep_best_buyer_rate5": [0.0] * n_train,
        "is_test": [0] * n_train,
    }
    ev_scores = [0.999, 0.5, 0.5]
    for i, (day, score) in enumerate(zip(eval_days, ev_scores)):
        rows["mint"].append(f"ev{i}")
        rows["mt"].append(_epoch(day) + 100)
        rows["max_x"].append(10.0)
        rows["final_x"].append(2.0)
        rows["day"].append(day)
        rows["rep_buyer_rate5"].append(score)
        rows["rep_best_buyer_rate5"].append(0.0)
        rows["is_test"].append(0)
    return pl.DataFrame(rows), eval_days


def test_one_above_threshold_day_takes_and_pays():
    df, days = _synthetic_frame()

    rows = dormancy_rows(df, days)

    assert rows[0]["takes"] == 1
    assert rows[0]["hits"] == 1
    assert rows[0]["prec"] == 1.0
    assert rows[0]["pnl"] == 3.7
    assert rows[0]["max_score"] == 0.999
    assert rows[0]["dormant"] is False


def test_one_below_threshold_day_is_dormant():
    df, days = _synthetic_frame()

    rows = dormancy_rows(df, days)

    assert rows[1]["takes"] == 0
    assert rows[1]["pnl"] == 0.0
    assert rows[1]["dormant"] is True


def test_two_day_dormant_streak_is_detected():
    df, days = _synthetic_frame()

    rows = dormancy_rows(df, days)

    assert [r["dormant"] for r in rows] == [False, True, True]
    assert consecutive_dormant_days(rows) == 2


def test_consecutive_dormant_days_resets_on_activity():
    rows = [{"dormant": True}, {"dormant": False}, {"dormant": True}]

    assert consecutive_dormant_days(rows) == 1
    assert consecutive_dormant_days([]) == 0


def _step_up_frame() -> tuple[pl.DataFrame, list[str]]:
    train_day = "2026-01-01"
    eval_day = "2026-01-10"
    n_train = 1000
    train_mt = _epoch(train_day) + 100
    rows = {
        "mint": [f"train{i}" for i in range(n_train)] + ["ev0"],
        "mt": [train_mt + i for i in range(n_train)] + [_epoch(eval_day) + 100],
        "max_x": [1.0] * n_train + [6.0],
        "final_x": [0.5] * n_train + [2.0],
        "day": [train_day] * n_train + [eval_day],
        "rep_buyer_rate5": np.linspace(0.0, 1.0, n_train).tolist() + [0.9995],
        "rep_best_buyer_rate5": [0.0] * (n_train + 1),
        "is_test": [0] * (n_train + 1),
        "a_sol": [0.0] * n_train + [200.0],
        "bundled_buys_count": [0] * n_train + [1],
    }
    return pl.DataFrame(rows), [eval_day]


def test_step_up_hit_uses_actual_tp_not_base_tp():
    df, days = _step_up_frame()
    cfg = ReputationPolicyConfig(step_up_tp=7.0, max_bundled_buys=2, min_step_up_sol=150.0)

    rows = dormancy_rows(df, days, cfg=cfg)

    assert rows[0]["takes"] == 1
    assert rows[0]["hits"] == 0
    assert rows[0]["pnl"] == 0.7
