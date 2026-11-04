"""Rebuild the cumulative-roster breadth features used by the research overlay.

Builds one `roster_<day>.parquet` per tape day and then rebuilds the
`full_dataset_<day>.parquet` caches. Both outputs land under `processed_root()`,
which honours `QAGGLE_DATA_ROOT` so a worktree can write to the shared data dir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.eval.full_pipeline import build_all, build_rosters


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-w", "--workers", type=int, default=4)
    ap.add_argument("--no-rebuild", action="store_true")
    args = ap.parse_args(argv)
    build_rosters(args.workers)
    build_all(args.workers, rebuild=not args.no_rebuild)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
