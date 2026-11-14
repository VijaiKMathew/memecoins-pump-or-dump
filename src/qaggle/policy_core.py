"""Single source of truth for the policy's score, cut, and tp ladder.

The Kaggle kernel cannot import from `src/` (it must run standalone in the
Kaggle image), so `notebooks/kernels/reputation_policy.py` carries an inlined copy
of the constants and functions below. `tools/checks/check_kernel_parity.py`
asserts the two agree numerically on real days.

Why a scale-stable score exists
--------------------------------
`rep_buyer_rate5 = sum(rate5f * known * sqrt(w)) / sum(sqrt(w))` divides by the
weight of ALL participants but sums only the KNOWN ones. When the roster's
known-share drifts (fresh burner wallets, smart-money rotation) the score shrinks
mechanically, while a percentile cut anchored to the trailing 30 days stays at
the old scale. On 2026-11-13 the whole day's score distribution (max 0.1596) sat
below the training window's p99 (0.1654), so the cut took zero tokens and the day
scored 0.0000 with the regime gate open.

`scale_invariant_score` divides by the KNOWN-participant weight only, so it does
not move when unknown wallets join the roster.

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

POLICY_CORE_BEGIN = "# >>> POLICY_CORE BEGIN"
POLICY_CORE_END = "# <<< POLICY CORE END"

SCORE_WEIGHTS: dict[str, float] = {
    "best": 0.22,      # weight of rep_best_buyer_rate5
    "rate12": 0.05,    # weight of rep_buyer_rate12
    "known": 0.35,     # weight of the scale-invariant score in the blend
}

KNOWN_SHARE_FLOOR = 1e-6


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
