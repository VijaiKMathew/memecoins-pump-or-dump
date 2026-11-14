"""Guard: the rotating competition window must be the current one.

The competition publishes a new test day every 24h. A submission built on a stale
window is scored against the wrong day, and Kaggle rejects it with a row-count
mismatch. On 2026-11-14 the local copy was three days stale (test day 2026-11-11
while the competition had already rotated to 2026-11-13).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polars as pl

from qaggle.repo import data_root


def newest_tape_day(data_dir: Path) -> str | None:
    """The newest day for which a pumpfun tape exists."""
    days = sorted(
        p.name[4:14]
        for p in data_dir.glob("day_*_pumpfun_all_swaps.parquet")
        if len(p.name) >= 14
    )
    return days[-1] if days else None


def test_day_of(data_dir: Path) -> str | None:
    """The day the current test.csv belongs to."""
    path = data_dir / "test.csv"
    if not path.is_file():
        return None
    df = pl.read_csv(path, columns=["mint", "mt"])
    if df.height == 0:
        return None
    ts = (
        pl.from_epoch(pl.Series(df["mt"]), time_unit="s")
        .dt.strftime("%Y-%m-%d")
        .to_list()[0]
    )
    return str(ts)


def check_data_freshness(data_dir: Path | None = None) -> tuple[bool, str]:
    """True when the test day equals the newest tape day on disk."""
    data_dir = Path(data_dir) if data_dir is not None else data_root()
    tday = test_day_of(data_dir)
    tape = newest_tape_day(data_dir)
    if tday is None:
        return False, f"no test.csv rows in {data_dir}"
    if tape is None:
        return False, f"no tape files in {data_dir}"
    if tday != tape:
        return False, (
            f"stale window: test day {tday} != newest tape day {tape} "
            f"(run tools/datasets/refresh_competition.py)"
        )
    return True, f"fresh: test day {tday} == newest tape day {tape}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)
    ok, msg = check_data_freshness(Path(args.data_dir) if args.data_dir else None)
    print(("PASS" if msg and ok else "FAIL") + ": " + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
