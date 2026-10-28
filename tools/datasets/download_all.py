"""Robust full-data downloader: validates existing parquet before skipping (killed runs leave partials)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pyarrow.parquet as pq

from qaggle.repo import data_root, repo_root

LOG = Path("/tmp/dl_full.log")
FILE_TIMEOUT = 600


def valid_parquet(path: Path) -> bool:
    try:
        return pq.ParquetFile(path).metadata.num_rows > 0
    except Exception:
        return False


def main() -> int:
    root = repo_root()
    dest = data_root()
    dest.mkdir(parents=True, exist_ok=True)
    listing = Path("/tmp/files.json")
    files = [f["name"] for f in json.loads(listing.read_text())]

    def day_of(name: str) -> str:
        m = re.search(r"day_(\d{4}-\d{2}-\d{2})", name)
        return m.group(1) if m else ""

    # priority: train/test window (09-26 onward) first, then older history
    prio = sorted([f for f in files if day_of(f) >= "2026-09-26"], key=day_of)
    rest = [f for f in files if f not in prio]
    order = prio + rest

    with LOG.open("a") as log:
        for i, name in enumerate(order, 1):
            target = dest / name
            if target.exists():
                if name.endswith(".parquet") and not valid_parquet(target):
                    log.write(f"[{i}/{len(order)}] CORRUPT-REDO {name}\n")
                    log.flush()
                    target.unlink()
                else:
                    log.write(f"[{i}/{len(order)}] SKIP {name}\n")
                    log.flush()
                    continue
            log.write(f"[{i}/{len(order)}] GET {name}\n")
            log.flush()
            ok = False
            for attempt in (1, 2):
                try:
                    subprocess.run(
                        ["kaggle", "competitions", "download", "-f", name, "-p", str(dest), "-q"],
                        check=False,
                        capture_output=True,
                        timeout=FILE_TIMEOUT,
                    )
                except subprocess.TimeoutExpired:
                    log.write(f"[{i}/{len(order)}] TIMEOUT {name} attempt {attempt}\n")
                    log.flush()
                    if name.endswith(".parquet") and target.exists() and not valid_parquet(target):
                        target.unlink()
                    continue
                ok = target.exists() and (not name.endswith(".parquet") or valid_parquet(target))
                if ok:
                    break
                if name.endswith(".parquet") and target.exists():
                    target.unlink()
            log.write(f"[{i}/{len(order)}] {'DONE' if ok else 'FAIL'} {name}\n")
            log.flush()
        log.write("ALL DONE\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
