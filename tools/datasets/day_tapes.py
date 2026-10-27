"""Day-tape management: backfill all days, or fetch only missing/newest days.

Usage:
  uv run python tools/datasets/day_tapes.py --backfill-all
  uv run python tools/datasets/day_tapes.py --newest-missing

Downloads day_{YYYY-MM-DD}_{pumpfun|pumpswap}_all_swaps.parquet into
data/competition/ (raw area) via the Kaggle CLI, skipping files that already
exist with matching size. Never overwrites or edits existing raw files.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from qaggle.repo import competition, data_root

SOURCE_SLUG = competition()["slug"]


def _kaggle_path() -> str:
    binary = shutil.which("kaggle")
    if binary is None:
        raise SystemExit("kaggle CLI is not on PATH")
    return binary


def remote_file_list() -> dict[str, int]:
    """name -> size (bytes) for day_* files on the competition dataset."""
    out = subprocess.run(
        [_kaggle_path(), "competitions", "files", SOURCE_SLUG, "--page-size", "400"],
        capture_output=True, text=True, check=True,
    ).stdout
    files: dict[str, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("day_"):
            try:
                files[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return files


def local_state(data_dir: Path) -> dict[str, int]:
    return {p.name: p.stat().st_size for p in data_dir.glob("day_*.parquet")}


def download_one(name: str, size: int, data_dir: Path) -> bool:
    target = data_dir / name
    if target.exists() and target.stat().st_size == size:
        return False
    tmp = target.with_suffix(".part")
    cmd = [_kaggle_path(), "competitions", "download", "-c", SOURCE_SLUG, "-f", name, "-p", str(tmp.parent)]
    print(f"downloading {name} ({size/1e6:.0f} MB)", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    # kaggle downloads to data_dir/name (or a zip for lazily-compressed files)
    got = tmp.parent / name
    if got.exists():
        shutil.move(str(got), str(tmp))
    if not tmp.exists():
        raise SystemExit(f"expected {name} not found after download")
    if tmp.stat().st_size != size:
        tmp.unlink()
        raise SystemExit(f"size mismatch for {name}: {tmp.stat().st_size} != {size}")
    shutil.move(str(tmp), str(target))
    print(f"  done in {time.time()-t0:.0f}s", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backfill-all", action="store_true")
    mode.add_argument("--newest-missing", action="store_true")
    args = parser.parse_args(argv)

    data_dir = data_root()
    data_dir.mkdir(parents=True, exist_ok=True)
    state = local_state(data_dir)
    remote = remote_file_list()
    if not remote:
        print("kaggle CLI returned no day files; check auth")
        return 1

    by_day: dict[str, list[tuple[str, int]]] = {}
    for name, size in remote.items():
        day = name.split("_")[1]
        by_day.setdefault(day, []).append((name, size))
    expected_per_day = 2

    if args.newest_missing:
        days = [d for d in sorted(by_day) if len(by_day[d]) >= expected_per_day]
        if not days:
            print("no complete days in competition data")
            return 1
        # Newest day whose files are not all present locally.
        for day in reversed(days):
            state_sizes = {f[0]: f[1] for f in by_day[day]}
            missing = [f for f in by_day[day] if state.get(f[0]) != f[1]]
            if missing:
                break
        else:
            print("no missing days")
            return 0

        downloaded = 0
        for name, size in missing:
            if download_one(name, size, data_dir):
                downloaded += 1
        print(f"fetched {downloaded} file(s) for day {day}")
        return 0

    # full backfill
    todo = [(name, size) for name, size in remote.items() if state.get(name) != size]
    print(f"backfill: {len(todo)} of {len(remote)} files missing ({sum(s for _, s in todo)/1e9:.2f} GB)")
    failed: list[str] = []
    for i, (name, size) in enumerate(sorted(todo), 1):
        print(f"[{i}/{len(todo)}]", end=" ")
        try:
            download_one(name, size, data_dir)
        except SystemExit as exc:
            print(f"FAILED {name}: {exc}", flush=True)
            failed.append(name)
            continue
        except subprocess.CalledProcessError as exc:
            print(f"FAILED {name}: kaggle rc={exc.returncode}", flush=True)
            failed.append(name)
    if failed:
        print(f"failed: {failed}")
        return 1
    print("backfill complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
