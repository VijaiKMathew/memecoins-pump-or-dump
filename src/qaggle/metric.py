"""PnL metric for memecoins-pump-or-dump.

Payoff per token (from Evaluation page):
  tp == 0 -> 0.0
  3 <= tp <= 100:
    pnl = tp - 1 - 0.3              if max_x >= tp (sustained max already trimmed)
    pnl = max(final_x - 1 - 0.3, -1) otherwise
Score = sum(pnl). Higher is better.
"""

from __future__ import annotations

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

FEE = 0.3
LOSS_FLOOR = -1.0
TP_MIN = 3.0
TP_MAX = 100.0


def pnl_single(tp: float, max_x: float, final_x: float) -> float:
    if tp == 0:
        return 0.0
    if not (TP_MIN <= tp <= TP_MAX):
        raise ValueError(f"tp must be 0 or in [{TP_MIN},{TP_MAX}], got {tp}")
    if max_x >= tp:
        return float(tp - 1.0 - FEE)
    return float(max(final_x - 1.0 - FEE, LOSS_FLOOR))


def pnl_sum(tps: list[float] | tuple, max_xs: list[float] | tuple, final_xs: list[float] | tuple) -> float:
    total = 0.0
    for tp, mx, fx in zip(tps, max_xs, final_xs):
        total += pnl_single(float(tp), float(mx), float(fx))
    return total


def pnl_vectorized(
    tp,
    max_x,
    final_x,
    cost: float = FEE,
):
    if np is None:
        return [
            0.0 if float(t) <= 0 else (float(t) - 1.0 - cost if float(m) >= float(t) else max(float(f) - 1.0 - cost, LOSS_FLOOR))
            for t, m, f in zip(tp, max_x, final_x)
        ]
    tp_arr = np.asarray(tp, dtype=np.float64)
    mx_arr = np.asarray(max_x, dtype=np.float64)
    fx_arr = np.asarray(final_x, dtype=np.float64)
    hit = (mx_arr >= tp_arr) & (tp_arr > 0)
    held = np.maximum(fx_arr - 1.0 - cost, LOSS_FLOOR)
    return np.where(tp_arr <= 0, 0.0, np.where(hit, tp_arr - 1.0 - cost, held))


def selftest() -> bool:
    assert pnl_single(0, 10.0, 0.5) == 0.0
    assert abs(pnl_single(5, 10.0, 0.5) - 3.7) < 1e-9
    assert abs(pnl_single(10, 10.0, 0.5) - 8.7) < 1e-9
    assert abs(pnl_single(20, 10.0, 0.5) - (-0.8)) < 1e-9
    assert pnl_single(5, 1.0, 0.0) == -1.0
    assert abs(pnl_sum([0, 5], [10.0, 10.0], [0.5, 0.5]) - 3.7) < 1e-9
    return True


if __name__ == "__main__":
    if selftest():
        print("metric self-test passed")
