"""P1-1: the last-20-fold screen must rank a real signal above noise."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from tools.eval.regime_feature_scan import scan_feature, scan_features

DAY = 86400
N_DAYS = 8
N_TOKENS = 100
SIGNAL_PER_DAY = 5


def _base_row(
    day_idx: int,
    day: str,
    i: int,
    *,
    mt_offset: int,
    max_x: float,
    final_x: float,
    signal: float,
    noise: float,
    **extra: float,
) -> dict:
    row = {
        "mint": f"{day_idx}-{i}",
        "mt": int(np.datetime64(day, "s").astype("int64")) + mt_offset,
        "day": day,
        "is_test": 0,
        "max_x": float(max_x),
        "final_x": float(final_x),
        "signal": float(signal),
        "noise": float(noise),
    }
    row.update(extra)
    return row


def _synthetic_frame(n_days: int = N_DAYS) -> pl.DataFrame:
    rng = np.random.default_rng(42)
    rows: list[dict] = []
    for day_idx in range(n_days):
        day = f"2026-09-{day_idx + 1:02d}"
        signal = np.zeros(N_TOKENS, dtype=np.float64)
        signal[:SIGNAL_PER_DAY] = 10.0
        noise = rng.random(N_TOKENS)
        neg = -signal
        churn = np.zeros(N_TOKENS, dtype=np.float64)
        churn[SIGNAL_PER_DAY : SIGNAL_PER_DAY + 40] = 1.0
        max_x = np.where(signal > 0, 10.0, 1.0)
        final_x = np.full(N_TOKENS, 0.5)
        for i in range(N_TOKENS):
            rows.append(
                _base_row(
                    day_idx,
                    day,
                    i,
                    mt_offset=43200 + i,
                    max_x=max_x[i],
                    final_x=final_x[i],
                    signal=signal[i],
                    noise=noise[i],
                    neg=neg[i],
                    churn=churn[i],
                )
            )
    return pl.DataFrame(rows)


def test_predictive_feature_ranks_first_and_noise_is_not_candidate():
    df = _synthetic_frame()

    rows = scan_features(
        df,
        ["noise", "signal"],
        recent_folds=4,
        earlier_folds=4,
        window_days=30,
        min_train=50,
        min_eval=20,
    )
    by_feature = {row["feature"]: row for row in rows}

    assert rows[0]["feature"] == "signal"
    assert by_feature["signal"]["recent_total"] > by_feature["noise"]["recent_total"]
    assert by_feature["signal"]["candidate"] is True
    assert by_feature["signal"]["recent_prec"] == 100.0
    assert by_feature["noise"]["candidate"] is False


def test_earlier_window_reports_hits_active_ex_best_and_worst():
    df = _synthetic_frame()

    rows = scan_features(
        df,
        ["signal"],
        recent_folds=4,
        earlier_folds=4,
        window_days=30,
        min_train=50,
        min_eval=20,
    )
    row = rows[0]

    # The first earlier day has no trailing training window, so 3 of the 4
    # earlier days are evaluated: 15 takes, 15 hits, 3 active, 18.5 PnL each.
    assert row["earlier_takes"] == 15
    assert row["earlier_hits"] == 15
    assert row["earlier_active"] == 3
    assert row["earlier_ex_best1"] == pytest.approx(37.0)
    assert row["earlier_worst"] == pytest.approx(18.5)


def test_unlabeled_non_test_tail_day_is_excluded_from_fold_days():
    df = _synthetic_frame()
    tail = "2026-09-09"
    tail_rows = [
        {
            "mint": "tail-0",
            "mt": int(np.datetime64(tail, "s").astype("int64")) + 43200,
            "day": tail,
            "is_test": 0,
            "max_x": float("nan"),
            "final_x": float("nan"),
            "signal": 10.0,
            "noise": 0.5,
            "neg": -10.0,
            "churn": 0.0,
        }
    ]
    df = pl.concat([df, pl.DataFrame(tail_rows)])

    row = scan_feature(
        df,
        "signal",
        recent_folds=2,
        earlier_folds=2,
        window_days=30,
        min_train=50,
        min_eval=20,
    )

    # Two labeled recent days, 5 signal tokens each at 3.7 PnL: 37.0. If the
    # unlabeled tail day were counted, the recent window would contain one
    # labeled day and report 18.5.
    assert row["recent_total"] == pytest.approx(37.0)
    assert row["recent_active"] == 2


def test_unavailable_feature_rows_sort_after_numeric_rows():
    df = _synthetic_frame()

    rows = scan_features(
        df,
        ["missing_feature", "neg"],
        recent_folds=4,
        earlier_folds=4,
        window_days=30,
        min_train=50,
        min_eval=20,
    )

    assert rows[0]["feature"] == "neg"
    assert rows[0]["recent_total"] < 0
    assert rows[-1]["feature"] == "missing_feature"


def test_min_train_counts_only_finite_feature_values():
    rows: list[dict] = []
    for day_idx in range(4):
        day = f"2026-09-{day_idx + 1:02d}"
        for i in range(N_TOKENS):
            rows.append(
                _base_row(
                    day_idx,
                    day,
                    i,
                    mt_offset=43200 + i,
                    max_x=10.0,
                    final_x=0.5,
                    signal=10.0 if i < 10 else float("nan"),
                    noise=0.0,
                )
            )
    df = pl.DataFrame(rows)

    row = scan_feature(
        df,
        "signal",
        recent_folds=2,
        earlier_folds=2,
        window_days=30,
        min_train=100,
        min_eval=5,
    )

    # Only 10 finite values per training day; 3 prior days supply 30 finite
    # values, below min_train=100, so every fold must be skipped.
    assert row["recent_takes"] == 0


def test_window_start_uses_cutoff_minus_window_days():
    day1 = "2026-09-01"
    day2 = "2026-09-02"
    d2_start = int(np.datetime64(day2, "s").astype("int64"))
    cutoff = d2_start - 7200
    boundary_mt = cutoff - 30 * DAY

    rows = [
        {
            "mint": "boundary",
            "mt": boundary_mt,
            "day": day1,
            "is_test": 0,
            "max_x": 10.0,
            "final_x": 0.5,
            "feature": 5.0,
        }
    ]
    for i in range(10):
        rows.append(
            {
                "mint": f"eval-{i}",
                "mt": d2_start + 43200 + i,
                "day": day2,
                "is_test": 0,
                "max_x": 10.0,
                "final_x": 0.5,
                "feature": 5.0 if i < 6 else 0.0,
            }
        )
    df = pl.DataFrame(rows)

    row = scan_feature(
        df,
        "feature",
        recent_folds=1,
        earlier_folds=1,
        window_days=30,
        min_train=1,
        min_eval=1,
    )

    # The boundary token sits exactly at cutoff - 30d. The window must include
    # it, making the threshold 5.0 and selecting 6 of 10 eval tokens.
    assert row["recent_takes"] == 6


def test_non_feature_columns_are_rejected():
    df = _synthetic_frame()

    for column in ("mint", "mt", "day", "max_x", "final_x", "is_test", "_maxx", "_fx"):
        with pytest.raises(ValueError, match="not a feature"):
            scan_features(df, [column])


def test_noise_with_enough_takes_but_bad_precision_is_not_candidate():
    df = _synthetic_frame()

    row = scan_features(
        df,
        ["churn"],
        recent_folds=4,
        earlier_folds=4,
        window_days=30,
        min_train=50,
        min_eval=20,
    )[0]

    assert row["recent_takes"] >= 5
    assert row["recent_prec"] < 21.3
    assert row["candidate"] is False
