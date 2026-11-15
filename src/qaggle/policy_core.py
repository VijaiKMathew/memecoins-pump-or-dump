"""Single source of truth for the policy's score, cut, and tp ladder (v27 Dual-Track Loop Engineering).

The Kaggle kernel cannot import from `src/` (it must run standalone in the
Kaggle image), so `notebooks/kernels/reputation_policy.py` carries an inlined
copy of this logic. `tools/checks/check_kernel_parity.py` asserts the two decide
identically.
"""

from __future__ import annotations

from typing import Any
import numpy as np

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None  # type: ignore[assignment]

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
COMPRESSED_BASE_TP = 4.8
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

# Tier-2 adaptive catch + Lever 6 Causal Sybil-Bundle & Continuation Regime Gate (F-37/F-38)
SYBIL_BUN_REGIME_THR = 5.5
LOW_HIT10_REGIME_THR = 0.010
TIER2_MIN_SCORE = 0.125
TIER2_MAX_SCORE = 0.215
TIER2_MIN_SOL = 180.0
TIER2_MAX_SOL = 550.0
TIER2_MAX_BUNDLES = 5.0
TIER2_COMPRESSED_BUNDLES = 2.0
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

# Lever 7: L2b Clean Net-Inflow Continuation Sleeve (F-39)
L2B_MIN_SCORE = 0.128
L2B_MAX_BUNDLES = 2.0
L2B_MIN_ASOL = 25.0
L2B_MIN_NET_SOL = 8.0
L2B_MIN_BUY_SHARE = 0.70
L2B_MIN_OBI = 0.35
L2B_MIN_DD = 0.87
L2B_MAX_TOP1 = 0.25
L2B_MAX_EXIT = 0.25
L2B_PRIVATE_TP = 4.5
L2B_PUBLIC_TP = 4.8

# Lever 8a: L1_mega Hawkes Accumulation Pocket (F-40a)
MEGA_CATCH_MIN_SCORE = 0.150
MEGA_CATCH_MIN_ASOL = 500.0
MEGA_CATCH_HIGH_ASOL = 640.0
MEGA_CATCH_MIN_NET_SOL = 28.0
MEGA_CATCH_MIN_BUY_SHARE = 0.74
MEGA_CATCH_MIN_OBI = 0.50
MEGA_CATCH_MAX_EXIT = 0.05
MEGA_CATCH_MIN_WALLETS = 215
MEGA_CATCH_MAX_TOP1 = 0.18
MEGA_CATCH_MIN_DD = 0.78
MEGA_CATCH_MAX_BUNDLES = 7.0
MEGA_CATCH_LOW_TP = 4.5
MEGA_CATCH_HIGH_TP = 6.5

# Lever 8b: L2c Compressed-Reserve High-Reputation Pocket (F-40b)
COMP_MED_ASOL_THR = 140.0
COMP_MIN_SCORE = 0.205
COMP_MIN_SOL = 72.0
COMP_MIN_DD = 0.94
COMP_MIN_LATE = 0.48
COMP_MAX_EXIT = 0.02
COMP_MIN_OBI = 0.09
COMP_MAX_BUNDLES = 7.0
COMP_PRIVATE_TP = 3.5
COMP_PUBLIC_TP = 5.0

TP_CANDIDATES = (5.0, 6.0, 8.0, 10.0, 11.0, 15.0, 19.5, 25.0, 32.0)


def _col_to_float_array(df: Any, name: str) -> np.ndarray:
    """Extract a column from either a Polars DataFrame, Pandas DataFrame, or dict as float64."""
    col = df[name]
    if hasattr(col, "cast") and pl is not None:
        return col.cast(pl.Float64).to_numpy()
    if hasattr(col, "to_numpy"):
        return col.to_numpy(dtype=float)
    return np.asarray(col, dtype=float)


def scale_invariant_score(df: Any) -> np.ndarray:
    """Reputation score with a self-normalising denominator."""
    rate = _col_to_float_array(df, "rep_buyer_rate5")
    share = _col_to_float_array(df, "rep_known_share")
    share = np.nan_to_num(share, nan=0.0)
    out = np.where(share > KNOWN_SHARE_FLOOR, rate / np.maximum(share, KNOWN_SHARE_FLOOR), 0.0)
    return np.nan_to_num(out, nan=0.0)


def compute_scores(df: Any) -> Any:
    """Add `score` (diluted blend), `score_known` (scale-invariant blend) and
    `score_blend` (the convex combination used by default).
    """
    r5_raw = _col_to_float_array(df, "rep_buyer_rate5")
    r5 = np.nan_to_num(r5_raw, nan=0.0)
    rb = np.nan_to_num(_col_to_float_array(df, "rep_best_buyer_rate5"), nan=0.0)
    r12 = np.nan_to_num(_col_to_float_array(df, "rep_buyer_rate12"), nan=0.0)
    share = np.nan_to_num(_col_to_float_array(df, "rep_known_share"), nan=0.0)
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

    if hasattr(df, "with_columns") and pl is not None:
        return df.with_columns(
            pl.Series("score", score),
            pl.Series("score_known", score_known),
            pl.Series("score_blend", blended),
        )
    if hasattr(df, "copy"):
        out = df.copy()
        out["score"] = score
        out["score_known"] = score_known
        out["score_blend"] = blended
        return out
    out = dict(df)
    out["score"] = score
    out["score_known"] = score_known
    out["score_blend"] = blended
    return out


def precision_cut(
    scores: np.ndarray,
    hits: np.ndarray,
    target_precision: float,
    min_tokens: int = 20,
) -> float | None:
    """Lowest score whose tail still reaches `target_precision` without splitting tie groups."""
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
    """In-run empirical EV calibration of the generic step-up tp."""
    s = np.asarray(scores, dtype=float)
    mx = np.asarray(max_x, dtype=float)
    fx = np.asarray(final_x, dtype=float)
    ok = np.isfinite(s) & np.isfinite(mx) & np.isfinite(fx) & (s >= threshold)
    if int(ok.sum()) < min_rows:
        return DEFAULT_STEP_UP_TP
    mx_s, fx_s = mx[ok], fx[ok]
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


def detect_causal_sybil_regime(
    rec3_mean_bun: float,
    rec3_hit10: float,
    sybil_bun_thr: float = SYBIL_BUN_REGIME_THR,
    low_hit10_thr: float = LOW_HIT10_REGIME_THR,
) -> bool:
    """Detect whether the trailing 3-day embargoed training window is in a Sybil-Bundle / Compressed-10x regime."""
    if np.isfinite(rec3_mean_bun) and rec3_mean_bun >= sybil_bun_thr:
        return True
    if np.isfinite(rec3_hit10) and rec3_hit10 < low_hit10_thr:
        return True
    return False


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
    base_tp: float = BASE_TP,
) -> np.ndarray:
    """The tp ladder for tokens that already cleared the core gates."""
    n = len(score)
    tp = np.full(n, base_tp, dtype=float)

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

    idx = np.where(high_obi)[0]
    for i in idx:
        tp[i] = compute_continuous_ballistic_tp(
            float(a_net_sol[i]), float(pool_sol[i]), float(obi[i]),
            floor_tp=GOLDILOCKS_TP_HIGH_OBI, ceil_tp=28.0,
        )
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
    max_bundles: float = TIER2_MAX_BUNDLES,
) -> np.ndarray:
    """The Tier-2 per-token adaptive-catch condition (supports causal regime bundle tightening)."""
    return (
        (score >= TIER2_MIN_SCORE)
        & (score <= TIER2_MAX_SCORE)
        & (a_sol >= TIER2_MIN_SOL)
        & (a_sol <= TIER2_MAX_SOL)
        & (bundles <= max_bundles)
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
    base_tp: float = BASE_TP,
) -> np.ndarray:
    """The Tier-2 sweet-spot tp ladder."""
    n = len(score)
    tp = np.full(n, base_tp, dtype=float)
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


def net_inflow_sleeve_mask(
    score: np.ndarray,
    a_sol: np.ndarray,
    a_net_sol: np.ndarray,
    a_buy_share: np.ndarray,
    obi: np.ndarray,
    a_dd: np.ndarray,
    a_top1: np.ndarray,
    exit_share: np.ndarray,
    bundles: np.ndarray,
) -> np.ndarray:
    """Lever 7 (`F-39`): L2b Clean Net-Inflow Continuation Sleeve for compressed reserve regimes."""
    return (
        np.isfinite(score)
        & (score >= L2B_MIN_SCORE)
        & (bundles <= L2B_MAX_BUNDLES)
        & (a_sol >= L2B_MIN_ASOL)
        & (a_net_sol >= L2B_MIN_NET_SOL)
        & (a_buy_share >= L2B_MIN_BUY_SHARE)
        & (obi >= L2B_MIN_OBI)
        & (a_dd >= L2B_MIN_DD)
        & (a_top1 <= L2B_MAX_TOP1)
        & (exit_share <= L2B_MAX_EXIT)
    )


def mega_pool_catch_mask(
    raw_score: np.ndarray,
    a_sol: np.ndarray,
    a_net_sol: np.ndarray,
    a_buy_share: np.ndarray,
    obi: np.ndarray,
    exit_share: np.ndarray,
    a_wallets: np.ndarray,
    a_top1: np.ndarray,
    a_dd: np.ndarray,
    bundles: np.ndarray,
) -> np.ndarray:
    """Lever 8a (`F-40a`): L1_mega Hawkes Accumulation Pocket."""
    return (
        np.isfinite(raw_score)
        & (raw_score >= MEGA_CATCH_MIN_SCORE)
        & (a_sol >= MEGA_CATCH_MIN_ASOL)
        & (a_net_sol >= MEGA_CATCH_MIN_NET_SOL)
        & (a_buy_share >= MEGA_CATCH_MIN_BUY_SHARE)
        & (obi >= MEGA_CATCH_MIN_OBI)
        & (exit_share <= MEGA_CATCH_MAX_EXIT)
        & (a_wallets >= MEGA_CATCH_MIN_WALLETS)
        & (a_top1 <= MEGA_CATCH_MAX_TOP1)
        & (a_dd >= MEGA_CATCH_MIN_DD)
        & (bundles <= MEGA_CATCH_MAX_BUNDLES)
    )


def compressed_reserve_pocket_mask(
    score: np.ndarray,
    cut: float,
    a_sol: np.ndarray,
    a_dd: np.ndarray,
    a_late_buy_share: np.ndarray,
    exit_share: np.ndarray,
    obi: np.ndarray,
    bundles: np.ndarray,
) -> np.ndarray:
    """Lever 8b (`F-40b`): L2c Compressed-Reserve High-Reputation Retention Pocket."""
    return (
        np.isfinite(score)
        & (score >= max(cut, COMP_MIN_SCORE))
        & (a_sol >= COMP_MIN_SOL)
        & (a_dd >= COMP_MIN_DD)
        & (a_late_buy_share >= COMP_MIN_LATE)
        & (exit_share <= COMP_MAX_EXIT)
        & (obi >= COMP_MIN_OBI)
        & (bundles <= COMP_MAX_BUNDLES)
    )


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
    """The pre-migration curve fast-graduation conviction bonus."""
    return np.where(
        (c_duration >= CURVE_GRAD_MIN_DUR)
        & (c_duration <= CURVE_GRAD_MAX_DUR)
        & (c_wallets >= CURVE_GRAD_MIN_WALLETS)
        & (c_top1_share <= CURVE_GRAD_MAX_TOP1)
        & (exit_share <= 0.05),
        CURVE_GRAD_BONUS,
        0.0,
    )
