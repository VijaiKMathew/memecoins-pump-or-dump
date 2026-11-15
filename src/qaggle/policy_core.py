"""Single source of truth for the policy's score, cut, and tp ladder.

The Kaggle kernel cannot import from `src/` (it must run standalone in the
Kaggle image), so `notebooks/kernels/reputation_policy.py` carries an inlined
copy of this file between the `POLICY_CORE_BEGIN` / `POLICY_CORE_END` markers.
`tools/kaggle/build_kernel.py` regenerates that block and
`tools/checks/check_kernel_parity.py` asserts the two decide identically.

Why a scale-stable score exists
--------------------------------
`rep_buyer_rate5 = sum(rate5f * known * sqrt(w)) / sum(sqrt(w))` divides by the
weight of ALL participants but sums only the KNOWN ones. When the roster's
known-share drifts (fresh burner wallets, smart-money rotation) the score shrinks
mechanically, while a percentile cut anchored to the trailing 30 days stays at
the old scale. On 2026-11-13 the whole day's score distribution (max 0.1596) sat
below the training window's p99 (0.1654), so the cut took zero tokens and the day
scored 0.0000 with the regime gate open.

Why a precision cut exists
--------------------------
A percentile cut is anchored to the score *distribution* and therefore breaks
when the distribution shifts. The precision at a cut is anchored to the *label*,
so it survives the shift. `precision_cut` inverts the training window's
empirical precision curve: the most inclusive cut whose tail still meets the
target precision.
"""

from __future__ import annotations

import numpy as np
import polars as pl

POLICY_CORE_BEGIN = "# >>> POLICY CORE BEGIN"
POLICY_CORE_END = "# <<< POLICY CORE END"

SCORE_WEIGHTS: dict[str, float] = {
    "best": 0.22,      # weight of rep_best_buyer_rate5
    "rate12": 0.05,    # weight of rep_buyer_rate12
    "known": 0.35,     # weight of the scale-invariant score in the blend
}

KNOWN_SHARE_FLOOR = 1e-6

# --- cut and tier constants (mirrored by the kernel) ---
SCORE_QUANTILE = 0.9975
STEP_UP_QUANTILE = 0.9992
BASE_TP = 5.0
ABSORPTION_TP = 6.0
DEFAULT_STEP_UP_TP = 8.0
HAWKES_BREAKOUT_TP = 15.0
GOLDILOCKS_TP_LOW_OBI = 11.0
GOLDILOCKS_TP_HIGH_OBI = 25.0
GOLDILOCKS_MAX_SOL = 550.0
GOLDILOCKS_OBI_CUT = 0.55
MEGA_TP = 19.5
MEGA_MIN_SOL = 700.0
MEGA_MIN_WALLETS = 180
SUPER_GOLDILOCKS_TP = 32.0
SUPER_GOLDILOCKS_MAX_TP = 38.0
SUPER_GOLDILOCKS_MIN_SOL = 200.0
SUPER_GOLDILOCKS_MAX_SOL = 430.0
SUPER_GOLDILOCKS_MIN_OBI = 0.57
SUPER_GOLDILOCKS_MIN_WALLETS = 130
SUPER_GOLDILOCKS_MAX_DD = 0.995
SUPER_GOLDILOCKS_MAX_EXIT = 0.05
SUPER_GOLDILOCKS_SCORE_OFFSET = 0.02
BALLISTIC_KAPPA = 1.35
STEP_UP_MIN_SOL = 180.0
STEP_UP_MAX_CURVE_EXIT_SHARE = 0.20
HAWKES_MIN_OBI = 0.75
HAWKES_MIN_WALLETS = 120
HAWKES_MAX_EXIT = 0.05
ABSORPTION_MIN_SOL = 700.0
ABSORPTION_MIN_DD = 0.97
ABSORPTION_MAX_EXIT_SHARE = 0.40
MAX_CURVE_EXIT_SHARE = 0.25
# Tier-2 adaptive catch
TIER2_MIN_SCORE = 0.125
TIER2_MAX_SCORE = 0.215
TIER2_MIN_SOL = 180.0
TIER2_MAX_SOL = 550.0
TIER2_MAX_BUNDLES = 5.0
TIER2_MAX_EXIT = 0.05
TIER2_MIN_WALLETS = 135
TIER2_MIN_DD = 0.765
TIER2_MAX_OBI = 0.25
TIER2_MIN_BUY_SHARE = 0.565
TIER2_MAX_BUY_SHARE = 0.665
TIER2_SWEET_MIN_SOL = 190.0
TIER2_SWEET_MID_SOL = 290.0
TIER2_SWEET_MAX_SOL = 330.0
TIER2_SWEET_MAX_SOL_NARROW = 320.0
TIER2_SWEET_TP_10 = 10.0
TIER2_SWEET_TP_11 = 11.0
TIER2_SWEET_TP_15 = 15.0
TIER2_SWEET_TP_20 = 19.5

TP_CANDIDATES = (5.0, 6.0, 8.0, 10.0, 11.0, 15.0, 19.5, 25.0, 32.0)


def scale_invariant_score(df: pl.DataFrame) -> np.ndarray:
    """Reputation score with a self-normalising denominator.

    `rep_buyer_rate5 = known_mean_rate * rep_known_share`, so dividing by the
    known-participant weight fraction recovers the mean rate over the KNOWN
    participants only. Two tokens with the same underlying reputation but
    different roster dilution (more unknown wallets) get the same value, which
    a percentile cut anchored to the raw score cannot see.
    """
    rate = df["rep_buyer_rate5"].cast(pl.Float64).to_numpy()
    share = df["rep_known_share"].cast(pl.Float64).to_numpy()
    share = np.nan_to_num(share, nan=0.0)
    out = np.where(share > KNOWN_SHARE_FLOOR, rate / np.maximum(share, KNOWN_SHARE_FLOOR), 0.0)
    return np.nan_to_num(out, nan=0.0)


def compute_scores(df: pl.DataFrame) -> pl.DataFrame:
    """Add `score` (diluted blend), `score_known` (scale-invariant blend) and
    `score_blend` (the convex combination used by default).

    A token with NO reputation row (no roster entry, or a day with no history)
    gets a NULL score, not 0.0. Filling the null with 0.0 conflates "this
    token's buyers never hit 5x" with "we know nothing about this token", and
    it silently poisons the training pool: the percentile cut then collapses
    to 0.0 and admits every token that clears the gates (48 takes and
    -21.82 SOL on 2026-08-22).
    """
    r5_raw = df["rep_buyer_rate5"].cast(pl.Float64).to_numpy()
    r5 = np.nan_to_num(r5_raw, nan=0.0)
    rb = np.nan_to_num(df["rep_best_buyer_rate5"].cast(pl.Float64).to_numpy(), nan=0.0)
    r12 = np.nan_to_num(df["rep_buyer_rate12"].cast(pl.Float64).to_numpy(), nan=0.0)
    share = np.nan_to_num(df["rep_known_share"].cast(pl.Float64).to_numpy(), nan=0.0)
    has_rep = np.isfinite(r5_raw)

    inv = np.where(share > KNOWN_SHARE_FLOOR, r5 / np.maximum(share, KNOWN_SHARE_FLOOR), 0.0)
    score = r5 + SCORE_WEIGHTS["best"] * rb + SCORE_WEIGHTS["rate12"] * r12
    score_known = inv + SCORE_WEIGHTS["best"] * rb + SCORE_WEIGHTS["rate12"] * r12
    blended = (
        (1.0 - SCORE_WEIGHTS["known"]) * score
        + SCORE_WEIGHTS["known"] * score_known
    )
    score = np.where(has_rep, score, np.nan)
    score_known = np.where(has_rep, score_known, np.nan)
    blended = np.where(has_rep, blended, np.nan)
    return df.with_columns(
        pl.Series("score", score),
        pl.Series("score_known", score_known),
        pl.Series("score_blend", blended),
    )


def precision_cut(
    scores: np.ndarray,
    hits: np.ndarray,
    target_precision: float,
    min_tokens: int = 20,
) -> float | None:
    """Lowest score whose tail still reaches `target_precision`.

    A percentile cut is anchored to the score *distribution* and therefore
    breaks when the distribution shifts. Precision at a cut is anchored to the
    *label*, so it survives the shift.

    The scores are sorted descending; for a cut at `s_sorted[idx]` the tail is
    the `idx + 1` largest scores, whose precision is `cum_hits[idx] / (idx + 1)`.
    Tail precision decreases as the tail grows, so the most inclusive cut that
    still meets the target is the LARGEST `idx` whose precision is at or above
    the target and whose tail holds at least `min_tokens` tokens.

    A cut value must not split a group of equal scores: if `s_sorted[idx] ==
    s_sorted[idx + 1]` then `score >= cut` would admit the whole tied group
    while the prefix we scored contains only part of it, and the realised
    precision would differ from the one we validated. Such an `idx` is skipped.

    Returns `None` when no cut qualifies.
    """
    s = np.asarray(scores, dtype=float)
    h = np.asarray(hits, dtype=float)
    ok = np.isfinite(s) & np.isfinite(h)
    s, h = s[ok], h[ok]
    n = s.size
    if n < min_tokens:
        return None
    order = np.argsort(-s)
    s_sorted = s[order]
    h_sorted = h[order]
    cum_hits = np.cumsum(h_sorted)
    sizes = np.arange(1, n + 1)
    precision = cum_hits / sizes
    last_of_group = np.ones(n, dtype=bool)
    last_of_group[:-1] = s_sorted[:-1] != s_sorted[1:]
    valid = np.where(
        (precision >= target_precision) & (sizes >= min_tokens) & last_of_group
    )[0]
    if valid.size == 0:
        return None
    return float(s_sorted[int(valid.max())])


def tail_precision(scores: np.ndarray, hits: np.ndarray, cut: float) -> float:
    """Realised precision of the tail `score >= cut`."""
    s = np.asarray(scores, dtype=float)
    h = np.asarray(hits, dtype=float)
    ok = np.isfinite(s) & np.isfinite(h)
    s, h = s[ok], h[ok]
    tail = s >= cut
    if not tail.any():
        return float("nan")
    return float(h[tail].mean())


def compute_continuous_ballistic_tp(
    a_net_sol: float,
    pool_sol: float,
    obi: float,
    floor_tp: float,
    ceil_tp: float = SUPER_GOLDILOCKS_MAX_TP,
) -> float:
    """Continuous constant-product & EVT-GPD ballistic ceiling tp*."""
    if pool_sol <= 10.0 or a_net_sol <= 0.0:
        return floor_tp
    inflow_ratio = (BALLISTIC_KAPPA * max(a_net_sol, 0.0) * (1.0 + max(obi, 0.0))) / max(pool_sol, 25.0)
    m_star = (1.0 + inflow_ratio) ** 2
    return round(min(ceil_tp, max(floor_tp, m_star)), 1)


def calibrated_step_tp(
    scores: np.ndarray,
    max_x: np.ndarray,
    final_x: np.ndarray,
    threshold: float,
    candidates: tuple[float, ...] = TP_CANDIDATES,
    min_rows: int = 5,
) -> float:
    """In-run empirical EV calibration of the generic step-up tp.

    `argmax_tp E[Payoff(tp) | score >= threshold]` on the TRAINING window only.
    This is a hyper-parameter derived in-run from the attached training data,
    which the Rules permit ("thresholds fixed from training before touching
    test").
    """
    s = np.asarray(scores, dtype=float)
    mx = np.asarray(max_x, dtype=float)
    fx = np.asarray(final_x, dtype=float)
    ok = np.isfinite(s) & np.isfinite(mx) & np.isfinite(fx) & (s >= threshold)
    if int(ok.sum()) < min_rows:
        return DEFAULT_STEP_UP_TP
    sx, mx_s, fx_s = s[ok], mx[ok], fx[ok]
    best_tp = DEFAULT_STEP_UP_TP
    best_ev = -1e9
    for cand in candidates:
        hit = mx_s >= cand
        pnl = np.where(hit, cand - 1.3, np.maximum(fx_s - 1.3, -1.0))
        ev = float(pnl.mean())
        if ev > best_ev:
            best_ev = ev
            best_tp = cand
    return float(best_tp)


def assign_core_tp(
    score: np.ndarray,
    a_sol: np.ndarray,
    a_net_sol: np.ndarray,
    pool_sol: np.ndarray,
    a_wallets: np.ndarray,
    a_dd: np.ndarray,
    obi: np.ndarray,
    exit_share: np.ndarray,
    bundles: np.ndarray,
    thr_step: float,
    thr_super: float,
    step_up_tp: float,
) -> np.ndarray:
    """The tp ladder for tokens that already cleared the core gates.

    Vectorised mirror of the kernel's `for row in take.to_dicts()` loop. The
    first matching branch wins, exactly as in the kernel.
    """
    n = len(score)
    tp = np.full(n, BASE_TP, dtype=float)

    super_goldi = (
        (score >= thr_super)
        & (a_sol >= SUPER_GOLDILOCKS_MIN_SOL)
        & (a_sol <= SUPER_GOLDILOCKS_MAX_SOL)
        & (bundles <= 2.0)
        & (exit_share <= SUPER_GOLDILOCKS_MAX_EXIT)
        & (obi >= SUPER_GOLDILOCKS_MIN_OBI)
        & (a_wallets >= SUPER_GOLDILOCKS_MIN_WALLETS)
        & (a_dd <= SUPER_GOLDILOCKS_MAX_DD)
    )
    step = (
        (score >= thr_step)
        & (a_sol >= STEP_UP_MIN_SOL)
        & (bundles <= 2.0)
        & (exit_share <= STEP_UP_MAX_CURVE_EXIT_SHARE)
    )
    goldi = step & (a_sol <= GOLDILOCKS_MAX_SOL)
    high_obi = goldi & (obi >= GOLDILOCKS_OBI_CUT)
    low_obi = goldi & ~high_obi
    mega = (
        step
        & (a_sol >= MEGA_MIN_SOL)
        & (score >= thr_super)
        & (a_wallets >= MEGA_MIN_WALLETS)
        & (obi >= GOLDILOCKS_OBI_CUT)
        & (exit_share <= SUPER_GOLDILOCKS_MAX_EXIT)
    )
    other_step = step & ~goldi & ~mega

    tp[low_obi] = GOLDILOCKS_TP_LOW_OBI
    tp[other_step] = step_up_tp
    tp[mega] = MEGA_TP

    # The Goldilocks high-OBI tier uses the continuous ballistic ceiling.
    idx = np.where(high_obi)[0]
    for i in idx:
        tp[i] = compute_continuous_ballistic_tp(
            float(a_net_sol[i]), float(pool_sol[i]), float(obi[i]),
            floor_tp=GOLDILOCKS_TP_HIGH_OBI, ceil_tp=28.0,
        )
    # Super-Goldilocks takes precedence over every other tier.
    idx = np.where(super_goldi)[0]
    for i in idx:
        tp[i] = compute_continuous_ballistic_tp(
            float(a_net_sol[i]), float(pool_sol[i]), float(obi[i]),
            floor_tp=SUPER_GOLDILOCKS_TP, ceil_tp=SUPER_GOLDILOCKS_MAX_TP,
        )

    hawkes = (
        ~super_goldi & ~step
        & (obi >= HAWKES_MIN_OBI)
        & (a_wallets >= HAWKES_MIN_WALLETS)
        & (exit_share <= HAWKES_MAX_EXIT)
    )
    tp[hawkes] = HAWKES_BREAKOUT_TP

    absorb = (
        ~super_goldi & ~step & ~hawkes
        & (exit_share > MAX_CURVE_EXIT_SHARE)
        & (a_sol >= ABSORPTION_MIN_SOL)
        & (a_dd >= ABSORPTION_MIN_DD)
    )
    tp[absorb] = ABSORPTION_TP
    return tp


def tier2_catch_mask(
    score: np.ndarray,
    a_sol: np.ndarray,
    a_wallets: np.ndarray,
    a_dd: np.ndarray,
    a_buy_share: np.ndarray,
    a_top1: np.ndarray,
    a_late_buy_share: np.ndarray,
    obi: np.ndarray,
    exit_share: np.ndarray,
    bundles: np.ndarray,
) -> np.ndarray:
    """The Tier-2 per-token adaptive-catch condition.

    These tokens are taken EVEN IF they are below the core cut, which is why
    the champion is not completely dormant on a few days.
    """
    return (
        (score >= TIER2_MIN_SCORE)
        & (score <= TIER2_MAX_SCORE)
        & (a_sol >= TIER2_MIN_SOL)
        & (a_sol <= TIER2_MAX_SOL)
        & (bundles <= TIER2_MAX_BUNDLES)
        & (exit_share <= TIER2_MAX_EXIT)
        & (a_late_buy_share >= 0.35)
        & (a_wallets >= TIER2_MIN_WALLETS)
        & (a_dd >= TIER2_MIN_DD)
        & (obi >= 0.0)
        & (obi <= TIER2_MAX_OBI)
        & (a_buy_share >= TIER2_MIN_BUY_SHARE)
        & (a_buy_share <= TIER2_MAX_BUY_SHARE)
        & (a_top1 <= 0.98)
    )


def assign_tier2_tp(
    score: np.ndarray,
    a_sol: np.ndarray,
    a_wallets: np.ndarray,
    a_dd: np.ndarray,
) -> np.ndarray:
    """The Tier-2 sweet-spot tp ladder.

    The branches are applied in the kernel's order of decreasing specificity:
    the kernel tests the narrowest band first, so the narrow bands must be
    written LAST here (each assignment overwrites the previous one).
    """
    n = len(score)
    tp = np.full(n, BASE_TP, dtype=float)
    wide = (a_sol >= TIER2_SWEET_MIN_SOL) & (a_sol <= TIER2_SWEET_MAX_SOL)
    mid = (a_sol >= TIER2_SWEET_MID_SOL) & (a_sol <= TIER2_SWEET_MAX_SOL)
    mid_narrow = (
        (a_sol >= TIER2_SWEET_MID_SOL) & (a_sol <= TIER2_SWEET_MAX_SOL_NARROW)
        & (score >= 0.155)
    )
    narrow = (
        (a_sol >= TIER2_SWEET_MID_SOL) & (a_sol <= TIER2_SWEET_MAX_SOL_NARROW)
        & (a_wallets >= 160) & (a_dd >= 0.85)
    )

    tp[wide] = TIER2_SWEET_TP_10
    tp[mid] = TIER2_SWEET_TP_11
    tp[mid_narrow] = TIER2_SWEET_TP_15
    tp[narrow] = TIER2_SWEET_TP_20
    return tp


CURVE_GRAD_BONUS = 0.015
CURVE_GRAD_MIN_DUR = 60.0
CURVE_GRAD_MAX_DUR = 300.0
CURVE_GRAD_MIN_WALLETS = 100
CURVE_GRAD_MAX_TOP1 = 0.15


def curve_graduation_bonus(
    c_duration: np.ndarray,
    c_wallets: np.ndarray,
    c_top1_share: np.ndarray,
    exit_share: np.ndarray,
) -> np.ndarray:
    """The pre-migration curve fast-graduation conviction bonus.

    NOTE: the kernel applies this to the EVALUATION day's score only, not to
    the training scores the cut is derived from. The asymmetry is reproduced
    here deliberately (so the simulator matches the kernel), but it means the
    evaluation day's score is systematically a little higher than the training
    day's score for the same underlying token quality.
    """
    return np.where(
        (c_duration >= CURVE_GRAD_MIN_DUR)
        & (c_duration <= CURVE_GRAD_MAX_DUR)
        & (c_wallets >= CURVE_GRAD_MIN_WALLETS)
        & (c_top1_share <= CURVE_GRAD_MAX_TOP1)
        & (exit_share <= 0.05),
        CURVE_GRAD_BONUS,
        0.0,
    )
