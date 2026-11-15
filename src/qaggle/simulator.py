"""Vectorised, embargoed, per-token walk-forward simulator.

A kernel run costs ~45 s; this costs ~60 ms for the same 84 folds. That 1000x is
what makes a nested hyper-parameter search tractable.

Legality (asserted by tests/test_simulator.py):
  * the cut for day ``d`` is derived only from tokens with
    ``day_start(d) - window_days*86400 <= mt <= day_start(d) - embargo_sec``;
  * no ranking inside the evaluation day - every token above the absolute cut
    is taken, so removing another token cannot change a decision (F-08);
  * ``tp`` is 0 or in [3, 100].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from qaggle.metric import pnl_vectorized
from qaggle.policy_core import precision_cut

DAY = 86400


@dataclass(frozen=True)
class PolicyParams:
    """Every knob the policy exposes. All cuts are derived from training data."""

    score_col: str = "score_blend"
    core_quantile: float = 0.9975
    core_tp: float = 5.0
    precision_cut_target: float | None = None
    step_up_quantile: float = 0.9992
    step_up_enabled: bool = True
    min_train_tokens: int = 200
    sleeve_enabled: bool = False
    sleeve_target_takes: int = 6
    sleeve_tp: float = 5.0
    sleeve_min_score: float = 0.0
    sleeve_max_bundled_buys: float = 2.0
    sleeve_relaxed_a_sol: float = 0.0
    sleeve_relaxed_dd: float = 0.0
    min_a_sol: float = 85.0
    max_bundled_buys: float = 2.0
    max_curve_exit_share: float = 0.25
    min_late_buy_share: float = 0.35
    max_a_top1: float = 0.98
    min_a_dd: float = 0.75
    regime_min_mkt_hit5_24h: float = 0.04
    window_days: int = 30
    embargo_sec: int = 7200
    # tp tier ladder (mirrors the kernel's EXP-029 tiers)
    goldilocks_max_sol: float = 550.0
    goldilocks_obi_cut: float = 0.55
    goldilocks_tp_low_obi: float = 11.0
    goldilocks_tp_high_obi: float = 25.0
    mega_min_sol: float = 700.0
    mega_min_wallets: int = 180
    mega_tp: float = 19.5
    hawkes_min_obi: float = 0.75
    hawkes_min_wallets: int = 120
    hawkes_tp: float = 15.0
    absorption_min_sol: float = 700.0
    absorption_min_dd: float = 0.97
    absorption_tp: float = 6.0
    default_step_up_tp: float = 8.0


@dataclass(frozen=True)
class DayResult:
    """One evaluation day's decisions and outcome."""

    day: str
    takes: int
    hits: int
    pnl: float
    rec_r: float
    cut: float
    tp_by_mint: dict[str, float] = field(default_factory=dict)


def day_start_ts(day: str) -> int:
    """UTC midnight of `day` as a unix timestamp."""
    ts = pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0]
    return (int(ts) // DAY) * DAY


def _nan0(arr: np.ndarray, default: float) -> np.ndarray:
    out = np.where(np.isfinite(arr), arr, default)
    return out


def simulate_day(frame: pl.DataFrame, day: str, params: PolicyParams) -> DayResult:
    """One evaluation day. Thresholds come only from the embargoed training window."""
    start = day_start_ts(day)
    cutoff = start - params.embargo_sec
    win = start - params.window_days * DAY

    mt = frame["mt"].cast(pl.Int64).to_numpy()
    mx = frame["max_x"].cast(pl.Float64).to_numpy()
    fx = frame["final_x"].cast(pl.Float64).to_numpy()
    day_col = frame["day"].to_numpy()
    score = frame[params.score_col].cast(pl.Float64).to_numpy()

    train = (
        np.isfinite(score)
        & (day_col < day)
        & (mt <= cutoff)
        & (mt >= win)
    )
    ev = day_col == day
    if not train.any() or not ev.any():
        return DayResult(day=day, takes=0, hits=0, pnl=0.0, rec_r=float("nan"), cut=float("nan"))

    tr_scores = score[train]
    if tr_scores.size < params.min_train_tokens:
        # The kernel raises here ("only N scored training tokens"). Without a
        # warm-up window the score distribution is degenerate and the percentile
        # cut collapses to 0.0, which admits every token that passes the gates
        # (48 takes and -20.43 SOL on 2026-08-22).
        return DayResult(day=day, takes=0, hits=0, pnl=0.0, rec_r=float("nan"), cut=float("nan"))

    # --- cut -----------------------------------------------------------
    cut: float | None = None
    if params.precision_cut_target is not None:
        tr_hits = (mx[train] >= 5.0).astype(float)
        cut = precision_cut(tr_scores, tr_hits, params.precision_cut_target, min_tokens=50)
    if cut is None:
        cut = float(np.quantile(tr_scores, params.core_quantile))
    thr_step = float(np.quantile(tr_scores, params.step_up_quantile))

    # --- causal trailing-24h market state -------------------------------
    rec = train & (mt >= cutoff - DAY)
    rec_r = float((mx[rec] >= 5.0).mean()) if rec.sum() >= 20 else float("nan")

    # --- gates ---------------------------------------------------------
    a_sol = frame["a_sol"].cast(pl.Float64).to_numpy()
    a_dd = frame["a_dd"].cast(pl.Float64).to_numpy()
    a_top1 = frame["a_top1"].cast(pl.Float64).to_numpy()
    a_late = frame["a_late_buy_share"].cast(pl.Float64).to_numpy()
    a_buy = frame["a_buy_share"].cast(pl.Float64).to_numpy()
    a_wallets = frame["a_wallets"].cast(pl.Float64).to_numpy()
    obi = frame["hawkes_obi_60s"].cast(pl.Float64).to_numpy()
    exit_sh = frame["curve_inventory_exit_share"].cast(pl.Float64).to_numpy()
    bundles = frame["bundled_buys_count"].cast(pl.Float64).to_numpy()

    base = (
        ev
        & np.isfinite(score)
        & (score >= cut)
        & (_nan0(bundles, 0.0) <= params.max_bundled_buys)
        & (_nan0(exit_sh, 0.0) <= params.max_curve_exit_share)
        & (_nan0(a_late, 0.0) >= params.min_late_buy_share)
        & (_nan0(a_sol, 0.0) >= params.min_a_sol)
        & (_nan0(a_top1, 1.0) <= params.max_a_top1)
        & (_nan0(a_dd, 1.0) >= params.min_a_dd)
    )

    tp = np.zeros(frame.height, dtype=float)
    regime_ok = (not np.isfinite(rec_r)) or rec_r >= params.regime_min_mkt_hit5_24h
    if regime_ok:
        tp[base] = params.core_tp

        if params.step_up_enabled:
            # Mirrors the kernel's EXP-029 tier ladder.
            step_ok = (
                base
                & (score >= thr_step)
                & (_nan0(a_sol, 0.0) >= 180.0)
                & (_nan0(bundles, 0.0) <= 2.0)
                & (_nan0(exit_sh, 0.0) <= 0.20)
            )
            goldi = step_ok & (_nan0(a_sol, 0.0) <= params.goldilocks_max_sol)
            high_obi = goldi & (_nan0(obi, 0.0) >= params.goldilocks_obi_cut)
            low_obi = goldi & ~high_obi
            mega = (
                step_ok
                & (_nan0(a_sol, 0.0) >= params.mega_min_sol)
                & (_nan0(a_wallets, 0.0) >= params.mega_min_wallets)
                & (_nan0(obi, 0.0) >= params.goldilocks_obi_cut)
                & (_nan0(exit_sh, 0.0) <= 0.05)
            )
            other_step = step_ok & ~goldi & ~mega
            tp[high_obi] = params.goldilocks_tp_high_obi
            tp[low_obi] = params.goldilocks_tp_low_obi
            tp[mega] = params.mega_tp
            tp[other_step] = params.default_step_up_tp

            hawkes = (
                base
                & ~step_ok
                & (_nan0(obi, 0.0) >= params.hawkes_min_obi)
                & (_nan0(a_wallets, 0.0) >= params.hawkes_min_wallets)
                & (_nan0(exit_sh, 0.0) <= 0.05)
            )
            tp[hawkes] = params.hawkes_tp

            absorb = (
                base
                & ~step_ok
                & ~hawkes
                & (_nan0(exit_sh, 0.0) > params.max_curve_exit_share)
                & (_nan0(a_sol, 0.0) >= params.absorption_min_sol)
                & (_nan0(a_dd, 1.0) >= params.absorption_min_dd)
            )
            tp[absorb] = params.absorption_tp

        if params.sleeve_enabled:
            sleeve = (
                ev
                & np.isfinite(score)
                & (score >= params.sleeve_min_score)
                & (score < cut)
                & (_nan0(bundles, 0.0) <= params.sleeve_max_bundled_buys)
                & (_nan0(a_late, 0.0) >= params.min_late_buy_share)
                & (_nan0(a_sol, 0.0) >= params.min_a_sol + params.sleeve_relaxed_a_sol)
                & (_nan0(a_top1, 1.0) <= params.max_a_top1)
                & (_nan0(a_dd, 1.0) >= params.min_a_dd - params.sleeve_relaxed_dd)
            )
            # Calibrate the sleeve's absolute cut on the TRAINING window so the
            # expected number of sleeve takes per day is `sleeve_target_takes`.
            # The cut is a fixed number derived from training days; there is no
            # eval-day ranking and no per-day cap (Rules section 4).
            tr_pool = train & np.isfinite(score)
            n_pool = int(tr_pool.sum())
            n_days = int(len(np.unique(day_col[train])))
            if n_pool >= 50 and n_days >= 3:
                target_total = params.sleeve_target_takes * n_days
                q = float(np.clip(target_total / n_pool, 0.001, 0.999))
                sleeve_cut = float(np.quantile(score[tr_pool], 1.0 - q))
                sleeve = sleeve & (score >= sleeve_cut)
            tp[sleeve] = params.sleeve_tp

    tp = np.where((tp > 0) & ((tp < 3.0) | (tp > 100.0)), 0.0, tp)
    ev_idx = np.where(ev)[0]
    tp_ev = tp[ev_idx]
    pnl = pnl_vectorized(tp_ev, mx[ev_idx], fx[ev_idx])
    taken = tp_ev > 0
    takes = int(taken.sum())
    hits = int((mx[ev_idx][taken] >= tp_ev[taken]).sum())
    mints = frame["mint"].to_numpy()[ev_idx]
    tp_by_mint = {m: float(t) for m, t in zip(mints, tp_ev) if t > 0}
    return DayResult(
        day=day, takes=takes, hits=hits, pnl=float(pnl.sum()),
        rec_r=rec_r, cut=cut, tp_by_mint=tp_by_mint,
    )


def walk_forward(
    frame: pl.DataFrame,
    days: list[str],
    params: PolicyParams,
) -> pl.DataFrame:
    """One row per evaluation day: `day, takes, hits, pnl, rec_r, cut`."""
    rows = []
    for d in days:
        r = simulate_day(frame, d, params)
        rows.append({
            "day": r.day, "takes": r.takes, "hits": r.hits,
            "pnl": r.pnl, "rec_r": r.rec_r, "cut": r.cut,
        })
    return pl.DataFrame(rows, schema={
        "day": pl.String, "takes": pl.Int64, "hits": pl.Int64,
        "pnl": pl.Float64, "rec_r": pl.Float64, "cut": pl.Float64,
    })


def summarize(rows: pl.DataFrame) -> dict:
    """Per-day distribution and dormancy metrics for a walk-forward result."""
    if rows.height == 0:
        return {
            "total": 0.0, "days": 0, "takes": 0, "hits": 0, "precision": 0.0,
            "active_days": 0, "active_day_fraction": 0.0, "zero_take_streak": 0,
            "worst_day": 0.0, "best_day": 0.0, "ex_best1": 0.0, "ex_best2": 0.0,
            "median_day": 0.0, "p90_day": 0.0, "best_day_share": 0.0,
            "takes_per_active_day": 0.0,
        }
    pnl = rows["pnl"].to_numpy()
    takes = rows["takes"].to_numpy()
    hits = rows["hits"].to_numpy()
    total = float(pnl.sum())
    best = float(pnl.max())
    worst = float(pnl.min())
    streak = 0
    cur = 0
    for t in takes:
        cur = cur + 1 if t == 0 else 0
        streak = max(streak, cur)
    active = int((takes > 0).sum())
    sorted_pnl = np.sort(pnl)[::-1]
    ex_best2 = total - float(sorted_pnl[:2].sum())
    return {
        "total": total,
        "days": rows.height,
        "takes": int(takes.sum()),
        "hits": int(hits.sum()),
        "precision": float(hits.sum() / max(int(takes.sum()), 1)),
        "active_days": active,
        "active_day_fraction": active / rows.height,
        "zero_take_streak": streak,
        "worst_day": worst,
        "best_day": best,
        "ex_best1": total - best,
        "ex_best2": ex_best2,
        "median_day": float(np.median(pnl)),
        "p90_day": float(np.quantile(pnl, 0.90)),
        "best_day_share": (best / total) if total > 0 else float("inf"),
        "takes_per_active_day": float(takes.sum() / max(active, 1)),
    }


def labeled_days(frame: pl.DataFrame) -> list[str]:
    """Sorted days in the frame that carry a finite label."""
    ok = frame.filter((pl.col("is_test") == 0) & pl.col("max_x").is_finite())
    return sorted({d for d in ok["day"].to_list() if d is not None})
