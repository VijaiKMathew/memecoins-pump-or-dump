#!/usr/bin/env python3
"""Refresh the rotating competition window.

Downloads the small CSVs always, then the tape parquets for the current test day
(and the day before it, for the rolling-roster history). Every network call has a
hard timeout: a hung kaggle connection once sat for 2h and blocked the whole loop.

The destination honours `QAGGLE_DATA_ROOT` (via `qaggle.repo.data_root`) so a
git worktree writes into the shared data tree instead of copying 18 GB. Never
symlink `data/` into a worktree: `git worktree remove --force` once destroyed
the shared tree.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from qaggle.repo import data_root

COMP = "memecoins-pump-or-dump"
SMALL = [
    "train.csv",
    "test.csv",
    "sample_submission.csv",
    "train_archive.csv",
    "ranking_history.csv",
    "pumpfun_token_creation.csv",
    "pfamm_migrations.csv",
]


def run(cmd: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def list_files() -> list[str]:
    names: list[str] = []
    token = ""
    for _ in range(40):
        cmd = ["kaggle", "competitions", "files", "-c", COMP, "--csv"]
        if token:
            cmd += ["--page-token", token]
        p = run(cmd, timeout=300)
        if p.returncode != 0:
            print(f"[list] rc={p.returncode}: {p.stderr[:400]}")
            break
        lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
        if not lines:
            break
        # first line is the header; last line may be a next-page token notice
        body = [ln for ln in lines[1:] if "," in ln]
        for ln in body:
            names.append(ln.split(",")[0].strip().strip('"'))
        nxt = [ln for ln in lines if ln.startswith("Next Page Token")]
        if not nxt:
            break
        token = nxt[0].split("=", 1)[1].strip()
        time.sleep(1.0)
    return sorted(set(names))


def download(name: str, dest_dir: Path | None = None) -> bool:
    """Download one competition file. Never raises; returns False on failure."""
    dest_dir = Path(dest_dir) if dest_dir is not None else data_root()
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  have {name}")
        return True
    try:
        p = run(
            ["kaggle", "competitions", "download", "-c", COMP, "-f", name, "-p", str(dest_dir)],
            timeout=1800,
        )
    except subprocess.TimeoutExpired:
        print(f"  FAIL {name}: download timed out after 1800s")
        return False
    if p.returncode != 0:
        print(f"  FAIL {name}: rc={p.returncode} {p.stderr[:300]} {p.stdout[-300:]}")
        return False
    if not dest.exists() or dest.stat().st_size == 0:
        print(f"  FAIL {name}: not on disk after download")
        return False
    print(f"  got  {name} ({dest.stat().st_size} bytes)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=2, help="tape days to fetch (current + N-1 previous)")
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    DATA = data_root()
    DATA.mkdir(parents=True, exist_ok=True)
    print(f"[info] data dir = {DATA}")
    names = list_files()
    print(f"[list] {len(names)} competition files")
    days = sorted({n[4:14] for n in names if n.startswith("day_") and len(n) > 14})
    print(f"[list] tape days {days[0]}..{days[-1]} ({len(days)})")

    if args.list_only:
        return 0

    ok = True
    for name in SMALL:
        if name in names:
            ok &= download(name, DATA)
        else:
            print(f"  skip {name} (not in competition listing)")

    import polars as pl
    test = pl.read_csv(DATA / "test.csv")
    td = (
        pl.from_epoch(pl.Series(test["mt"]), time_unit="s")
        .dt.strftime("%Y-%m-%d")
        .to_list()[0]
    )
    print(f"[info] test.csv rows={test.height} test_day={td}")

    want = days[-args.days:]
    for d in want:
        for prefix in ("pumpfun", "pumpswap"):
            name = f"day_{d}_{prefix}_all_swaps.parquet"
            if name in names:
                ok &= download(name, DATA)
    print("[done] ok" if ok else "[done] with failures")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
