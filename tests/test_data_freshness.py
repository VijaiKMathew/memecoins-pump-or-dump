"""A stale rotating window must be detected before it produces a submission."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.checks.check_data_freshness import check_data_freshness


def _write_window(tmp_path: Path, test_day: str, tape_day: str) -> None:
    ts = int(
        datetime.strptime(test_day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    )
    (tmp_path / "test.csv").write_text(f"mint,mt\nabc,{ts}\n", encoding="utf-8")
    for prefix in ("pumpfun", "pumpswap"):
        (tmp_path / f"day_{tape_day}_{prefix}_all_swaps.parquet").write_bytes(b"x")


def test_fresh_window_passes(tmp_path: Path) -> None:
    _write_window(tmp_path, "2026-11-13", "2026-11-13")
    ok, msg = check_data_freshness(tmp_path)
    assert ok, msg


def test_stale_window_fails(tmp_path: Path) -> None:
    _write_window(tmp_path, "2026-11-13", "2026-11-10")
    ok, msg = check_data_freshness(tmp_path)
    assert not ok
    assert "stale" in msg.lower()


def test_missing_test_csv_fails(tmp_path: Path) -> None:
    ok, msg = check_data_freshness(tmp_path)
    assert not ok
    assert "test.csv" in msg
