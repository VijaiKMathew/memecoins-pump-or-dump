#!/usr/bin/env python3
"""Automated Daily Fold Ingestion & Pipeline Synchronization.

Performs end-to-end autonomous daily fold rotation:
1. Lists files on Kaggle competition `memecoins-pump-or-dump` with timeout guards.
2. Checks if a new test day or new daily tape parquets are available.
3. Downloads new metadata (test.csv, sample_submission.csv, train.csv, train_archive.csv, ranking_history.csv).
4. Downloads new pumpfun & pumpswap swap parquets for the active daily window.
5. Rebuilds processed parquet caches (prepare_data.py and frame_builder.py).
6. Runs check_data_freshness.py and check_batch_invariance.py.
7. Executes the champion kernel on the fresh test day and generates submission.csv.
8. Validates schema, pitfalls, and determinism.
9. Optionally submits to Kaggle via --submit.

Usage:
    uv run python tools/datasets/auto_daily_fold_ingest.py [--submit] [--dry-run]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from qaggle.repo import data_root

COMP = "memecoins-pump-or-dump"
METADATA_FILES = [
    "train.csv",
    "test.csv",
    "sample_submission.csv",
    "train_archive.csv",
    "ranking_history.csv",
    "pumpfun_token_creation.csv",
    "pfamm_migrations.csv",
]


def run_cmd(cmd: list[str], timeout: int = 900, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False, cwd=cwd or ROOT)


def fetch_remote_files() -> list[tuple[str, str]]:
    """Returns list of (filename, date_str)."""
    import re
    files = []
    token = ""
    for _ in range(40):
        cmd = ["kaggle", "competitions", "files", "-c", COMP]
        if token:
            cmd += ["--page-token", token]
        p = run_cmd(cmd, timeout=300)
        if p.returncode != 0:
            print(f"[list] error rc={p.returncode}: {p.stderr[:300]}")
            break
        lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
        for ln in lines:
            if ln.startswith("Next Page Token") or ln.startswith("name") or ln.startswith("---"):
                continue
            parts = ln.split()
            if len(parts) >= 3:
                files.append((parts[0], parts[2]))
        nxt = [ln for ln in lines if ln.startswith("Next Page Token")]
        if not nxt:
            break
        token = nxt[0].split("=", 1)[1].strip()
        time.sleep(0.5)
    return files


def download_file(name: str, dest_dir: Path) -> bool:
    dest = dest_dir / name
    print(f"--> Downloading {name} to {dest_dir}...")
    p = run_cmd(["kaggle", "competitions", "download", "-c", COMP, "-f", name, "-p", str(dest_dir)], timeout=1800)
    if p.returncode != 0:
        print(f"    FAIL: rc={p.returncode} {p.stderr[:300]}")
        return False
    if not dest.exists() or dest.stat().st_size == 0:
        print(f"    FAIL: file not on disk after download")
        return False
    print(f"    OK: {name} ({dest.stat().st_size} bytes)")
    return True


def run_pipeline(submit: bool = False, dry_run: bool = False) -> int:
    DATA = data_root()
    DATA.mkdir(parents=True, exist_ok=True)
    print(f"=== Starting Autonomous Daily Fold Ingestion ===")
    print(f"Local Data Directory: {DATA}")

    print("\n[Step 1] Querying Kaggle remote file inventory...")
    remote_files = fetch_remote_files()
    file_map = {name: dt for name, dt in remote_files}
    print(f"Found {len(file_map)} remote files.")

    # Identify latest remote tape day
    remote_days = sorted({
        name[4:14] for name in file_map if name.startswith("day_") and len(name) > 14
    })
    latest_remote_day = remote_days[-1] if remote_days else ""
    print(f"Latest tape day on Kaggle: {latest_remote_day}")

    if dry_run:
        print(f"[Dry-run] Would sync metadata and tape for {latest_remote_day}.")
        return 0

    print("\n[Step 2] Synchronizing metadata files...")
    for mf in METADATA_FILES:
        if mf in file_map:
            download_file(mf, DATA)

    print("\n[Step 3] Synchronizing tape parquets for active trailing days...")
    target_days = remote_days[-2:]
    for d in target_days:
        for prefix in ("pumpfun", "pumpswap"):
            pq_name = f"day_{d}_{prefix}_all_swaps.parquet"
            if pq_name in file_map:
                download_file(pq_name, DATA)

    print("\n[Step 4] Rebuilding data processed caches...")
    p_prep = run_cmd(["uv", "run", "python", "tools/datasets/prepare_data.py"])
    print(p_prep.stdout.strip())
    if p_prep.returncode != 0:
        print(f"Error in prepare_data: {p_prep.stderr}")
        return 1

    p_frame = run_cmd(["uv", "run", "python", "-c", "from qaggle.frame_builder import build_frame, write_frame; write_frame(build_frame())"])
    if p_frame.returncode != 0:
        print(f"Error rebuilding frame: {p_frame.stderr}")
        return 1
    print("Feature frame cache updated successfully.")

    print("\n[Step 5] Checking data freshness...")
    p_fresh = run_cmd(["uv", "run", "python", "tools/checks/check_data_freshness.py"])
    print(p_fresh.stdout.strip())
    if p_fresh.returncode != 0:
        print("Data freshness check failed.")
        return 1

    print("\n[Step 6] Running champion kernel on fresh test day...")
    p_kern = run_cmd(["uv", "run", "python", "notebooks/kernels/reputation_policy.py"])
    print(p_kern.stdout.strip())
    if p_kern.returncode != 0:
        print(f"Kernel execution failed: {p_kern.stderr}")
        return 1

    print("\n[Step 7] Validating submission and checks...")
    p_sub = run_cmd(["uv", "run", "python", "tools/checks/check_submission.py", "--file", "submission.csv"])
    p_pit = run_cmd(["uv", "run", "python", "tools/checks/check_pitfalls.py", "--file", "submission.csv"])
    p_inv = run_cmd(["uv", "run", "python", "tools/checks/check_batch_invariance.py"])
    print(p_sub.stdout.strip())
    print(p_pit.stdout.strip())
    print(p_inv.stdout.strip()[-100:])

    if p_sub.returncode != 0 or p_pit.returncode != 0 or p_inv.returncode != 0:
        print("Validation checks failed!")
        return 1

    if submit:
        print("\n[Step 8] Submitting to Kaggle...")
        msg = f"v28 Autonomous Ingest Champion ({latest_remote_day})"
        p_subm = run_cmd(["kaggle", "competitions", "submit", "-c", COMP, "-f", "submission.csv", "-m", msg])
        print(p_subm.stdout.strip())
        print(p_subm.stderr.strip())

    print("\n=== Automated Daily Fold Ingestion Complete ===")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submit", action="store_true", help="Submit generated submission.csv to Kaggle")
    ap.add_argument("--dry-run", action="store_true", help="Inspect without downloading")
    args = ap.parse_args()
    return run_pipeline(submit=args.submit, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
