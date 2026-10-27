"""Embargoed walk-forward CV for memecoins.

Rules enforced:
- Train only on tokens resolved >=1h before test day starts.
- Thresholds fixed from training, applied unchanged to test.
- One token one decision (no ranking / top-N / test quantiles).
"""

from __future__ import annotations

from qaggle.metric import pnl_sum


def daily_pnl(df, tp_col: str = "tp") -> float:
    return pnl_sum(
        df[tp_col].tolist(),
        df["max_x"].tolist(),
        df["final_x"].tolist(),
    )
