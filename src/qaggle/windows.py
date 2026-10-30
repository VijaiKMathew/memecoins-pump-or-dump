"""Canonical walk-forward fold windows for the promotion gates.

Every evaluator must use the same split: the last 37 labeled days are the primary window
and the 21 labeled days immediately before them are the disjoint earlier window.  Keeping
the arithmetic in one place prevents the "OOS" mislabel that let a within-window split be
reported as a disjoint holdout.
"""

from __future__ import annotations

PRIMARY_FOLDS = 37
DISJOINT_FOLDS = 21


def primary_and_disjoint_days(
    days: list[str],
    primary_folds: int = PRIMARY_FOLDS,
    disjoint_folds: int = DISJOINT_FOLDS,
) -> tuple[list[str], list[str]]:
    """Return ``(primary_days, disjoint_days)`` from sorted labeled days.

    ``primary_days`` is the last ``primary_folds`` days. ``disjoint_days`` is the
    ``disjoint_folds`` days immediately before it, so the two windows never overlap.
    """
    needed = primary_folds + disjoint_folds
    if len(days) < needed:
        raise ValueError(f"need at least {needed} labeled days, got {len(days)}")
    ordered = sorted(days)
    primary = ordered[-primary_folds:]
    disjoint = ordered[-needed:-primary_folds]
    return primary, disjoint


def labeled_days(df) -> list[str]:
    """Sorted day strings that carry a finite label in a Polars frame."""
    import polars as pl

    labeled = df.filter((pl.col("is_test") == 0) & pl.col("max_x").is_finite())
    return sorted({d for d in labeled["day"].to_list() if d is not None})
