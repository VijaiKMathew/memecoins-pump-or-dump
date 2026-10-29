"""P1-1: the last-20-fold screen must rank a real signal above noise."""

from __future__ import annotations

import numpy as np
import polars as pl

from tools.eval.regime_feature_scan import scan_features

DAY = 86400
N_DAYS = 8
N_TOKENS = 100
SIGNAL_PER_DAY = 5


def _synthetic_frame() -> pl.DataFrame:
    rng = np.random.default_rng(42)
    days = [f"2026-09-{d:02d}" for d in range(1, N_DAYS + 1)]
    rows: list[dict] = []
    for day_idx, day in enumerate(days):
        day_start = int(np.datetime64(day, "s").astype("int64"))
        signal = np.zeros(N_TOKENS, dtype=np.float64)
        signal[:SIGNAL_PER_DAY] = 10.0
        noise = rng.random(N_TOKENS)
        max_x = np.where(signal > 0, 10.0, 1.0)
        final_x = np.full(N_TOKENS, 0.5)
        for i in range(N_TOKENS):
            rows.append(
                {
                    "mint": f"{day_idx}-{i}",
                    "mt": day_start + 43200 + i,
                    "day": day,
                    "is_test": 0,
                    "max_x": float(max_x[i]),
                    "final_x": float(final_x[i]),
                    "signal": float(signal[i]),
                    "noise": float(noise[i]),
                }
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
