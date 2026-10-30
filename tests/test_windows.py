from __future__ import annotations

import pytest

from qaggle.windows import primary_and_disjoint_days


def test_windows_do_not_overlap_and_have_expected_sizes() -> None:
    days = [f"2026-08-{d:02d}" for d in range(1, 32)]
    days += [f"2026-09-{d:02d}" for d in range(1, 31)]
    primary, disjoint = primary_and_disjoint_days(days)
    assert len(primary) == 37
    assert len(disjoint) == 21
    assert set(primary).isdisjoint(disjoint)
    assert disjoint == days[-58:-37]
    assert primary == days[-37:]


def test_windows_reject_short_history() -> None:
    with pytest.raises(ValueError, match="need at least 58"):
        primary_and_disjoint_days([f"2026-09-{d:02d}" for d in range(1, 31)])


def test_windows_reject_unsorted_duplicates_by_normalizing() -> None:
    days = sorted({f"2026-09-{d:02d}" for d in range(1, 31)} | {f"2026-08-{d:02d}" for d in range(1, 32)})
    primary, disjoint = primary_and_disjoint_days(list(reversed(days)))
    assert primary[-1] == days[-1]
    assert disjoint[-1] < primary[0]
