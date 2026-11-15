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
from qaggle.policy_core import (
    DEFAULT_STEP_UP_TP,
    curve_graduation_bonus,
    SUPER_GOLDILOCKS_SCORE_OFFSET,
    assign_core_tp,
    assign_tier2_tp,
    calibrated_step_tp,
    precision_cut,
    tier2_catch_mask,
)

DAY = 86400


@dataclass(frozen=True)
class PolicyParams:
    """Every knob the policy exposes. All cuts are derived from training data."""

    score_col: str = "score"
    core_quantile: float = 0.9975
    core_tp: float = 5.0
    precision_cut_target: float | None = None
    step_up_quantile: float = 0.9992
    step_up_enabled: bool = True
    tier2_enabled: bool = True
    curve_grad_bonus: bool = True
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
    # The kernel applies the curve fast-graduation bonus to the EVALUATION
    # day's score only (the cut is derived from the un-bonused training
    # scores). Reproduced here so the simulator matches the kernel.
    if params.curve_grad_bonus:
        c_duration = frame["c_duration"].cast(pl.Float64).to_numpy()
        c_wallets = frame["c_wallets"].cast(pl.Float64).to_numpy()
        c_top1 = frame["c_top1_share"].cast(pl.Float64).to_numpy()
        _exit = frame["curve_inventory_exit_share"].cast(pl.Float64).to_numpy()
        bonus = curve_graduation_bonus(
            _nan0(c_duration, 0.0), _nan0(c_wallets, 0.0),
            _nan0(c_top1, 1.0), _nan0(_exit, 0.0),
        )
        score = np.where(np.isfinite(score), score + bonus, np.nan)

    a_sol = frame["a_sol"].cast(pl.Float64).to_numpy()
    a_net_sol = frame["a_net_sol"].cast(pl.Float64).to_numpy()
    pool_sol = frame["pool_sol_60s"].cast(pl.Float64).to_numpy()
    a_dd = frame["a_dd"].cast(pl.Float64).to_numpy()
    a_top1 = frame["a_top1"].cast(pl.Float64).to_numpy()
    a_late = frame["a_late_buy_share"].cast(pl.Float64).to_numpy()
    a_buy = frame["a_buy_share"].cast(pl.Float64).to_numpy()
    a_wallets = frame["a_wallets"].cast(pl.Float64).to_numpy()
    obi = frame["hawkes_obi_60s"].cast(pl.Float64).to_numpy()
    exit_sh = frame["curve_inventory_exit_share"].cast(pl.Float64).to_numpy()
    exit_share = exit_sh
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
        # The generic step-up tp is calibrated in-run on the TRAINING window.
        tr_pool = train & np.isfinite(score)
        step_tp = DEFAULT_STEP_UP_TP
        if params.step_up_enabled:
            step_tp = calibrated_step_tp(
                score[tr_pool], mx[tr_pool], fx[tr_pool], thr_step
            )
        idx = np.where(base)[0]
        if idx.size:
            tp[idx] = assign_core_tp(
                score[idx], a_sol[idx], a_net_sol[idx], pool_sol[idx],
                a_wallets[idx], a_dd[idx], obi[idx], exit_share[idx], bundles[idx],
                thr_step=thr_step, thr_super=thr_step + SUPER_GOLDILOCKS_SCORE_OFFSET,
                step_up_tp=step_tp,
            )

        # Tier-2 per-token adaptive catch: tokens BELOW the core cut that still
        # look like balanced-flow liquidity runners. The kernel takes these
        # even when they do not clear the score cut, which is why the champion
        # is not completely dormant.
        if params.tier2_enabled:
            t2 = tier2_catch_mask(
                score, a_sol, a_wallets, a_dd, a_buy, a_top1, a_late, obi,
                exit_share, bundles,
            ) & ev & ~base
            idx2 = np.where(t2)[0]
            if idx2.size:
                tp[idx2] = assign_tier2_tp(score[idx2], a_sol[idx2], a_wallets[idx2], a_dd[idx2])

        if params.sleeve_enabled:
            sleeve = (
                ev
                & np.isfinite(score)
                & (score >= params.sleeve_min_score)
                & (score < cut)
                & ~base
                & ~t2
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


def bootstrap_window(
    rows: pl.DataFrame,
    window: int = 14,
    n_boot: int = 20_000,
    seed: int = 42,
) -> dict:
    """Distribution of the sum of `window` daily PnLs drawn from the observed days.

    The score of record is the SUM over 14 unseen daily windows. The mean daily
    PnL is only half the story: a policy that trades on 8% of days has a high
    mean daily PnL but usually scores 0.00 over a 14-day window, while a policy
    that trades every day at a smaller mean has a much better chance of a
    non-zero score. Bootstrapping the observed days is the honest way to
    compare the two.

    The days are drawn WITHOUT replacement in blocks of `window` consecutive
    days, so the sample preserves the clustering of good and bad days that a
    uniform i.i.d. draw would destroy.
    """
    if rows.height == 0:
        return {
            "mean": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0,
            "p_negative": 1.0, "p_above_31": 0.0, "n_boot": 0,
        }
    pnl = np.asarray(rows["pnl"].to_numpy(), dtype=float)
    n = pnl.size
    rng = np.random.default_rng(seed)
    blocks = max(1, n // window)
    sums = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        start = rng.integers(0, n - window + 1)
        block = pnl[start:start + window]
        if block.size < window:  # pragma: no cover - only when n < window
            block = np.resize(block, window)
        sums[i] = float(block.sum())
    return {
        "mean": float(sums.mean()),
        "median": float(np.median(sums)),
        "p10": float(np.quantile(sums, 0.10)),
        "p90": float(np.quantile(sums, 0.90)),
        "p_negative": float((sums < 0).mean()),
        "p_above_31": float((sums > 31.38).mean()),
        "n_boot": n_boot,
    }
