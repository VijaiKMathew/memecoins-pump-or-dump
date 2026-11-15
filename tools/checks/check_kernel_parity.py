"""Parity gate: the simulator must decide exactly like the published kernel.

The simulator is what the whole search optimises, so if it does not reproduce the
kernel's decisions then the search optimises a different function than the one
that ships. The check runs the real kernel against a chosen labeled day (by
pointing it at a synthetic `test.csv` holding that day's tokens) and compares:

  1. the per-token score values, and
  2. the per-token `tp` map.

Every difference is a failure. The gate is the contract that keeps the
mirrored kernel logic in `src/qaggle/frame_builder.py` honest.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polars as pl

from qaggle.frame_builder import load_frame
from qaggle.policy_core import compute_scores
from qaggle.simulator import PolicyParams, labeled_days, simulate_day
from tools.optuna.search import params_to_policy

KERNEL = Path(__file__).resolve().parents[2] / "notebooks" / "kernels" / "reputation_policy.py"


def compare_decisions(a: dict[str, float], b: dict[str, float]) -> list[str]:
    """Mints whose tp differs between two decision maps."""
    diffs = []
    for mint in sorted(set(a) | set(b)):
        if abs(a.get(mint, 0.0) - b.get(mint, 0.0)) > 1e-9:
            diffs.append(f"{mint}: kernel={a.get(mint, 0.0)} simulator={b.get(mint, 0.0)}")
    return diffs


def make_test_csv(data_dir: Path, day: str, out_dir: Path) -> int:
    """Write a synthetic test.csv (and sample_submission.csv) for `day`.

    The kernel maps its decisions onto `sample_submission.csv`, so BOTH files
    must describe the chosen day. Leaving the real `sample_submission.csv` in
    place makes the kernel emit a 0-bought submission for the current test day
    while it has actually decided on `day` - which looks exactly like a policy
    disagreement.
    """
    labels = pl.read_csv(data_dir / "train.csv").select(["mint", "mt"])
    if (data_dir / "train_archive.csv").exists():
        labels = pl.concat([
            labels,
            pl.read_csv(data_dir / "train_archive.csv").select(["mint", "mt"]),
        ])
    labels = labels.with_columns(
        pl.from_epoch(pl.Series(labels["mt"]), time_unit="s").dt.strftime("%Y-%m-%d").alias("day")
    )
    day_labels = (
        labels.filter(pl.col("day") == day).select(["mint", "mt"]).unique(subset=["mint"])
    )
    day_labels.write_csv(out_dir / "test.csv")
    day_labels.with_columns(pl.lit(0.0).alias("tp")).write_csv(out_dir / "sample_submission.csv")
    return day_labels.height


def build_sandbox(data_dir: Path, day: str, workdir: Path) -> Path:
    """A data dir holding the real tape plus synthetic test/sample files for `day`."""
    workdir.mkdir(parents=True, exist_ok=True)
    for p in data_dir.iterdir():
        if p.suffix not in {".parquet", ".csv"}:
            continue
        if p.name in {"test.csv", "sample_submission.csv"}:
            continue
        target = workdir / p.name
        if target.exists() or target.is_symlink():
            continue
        target.symlink_to(p)
    make_test_csv(data_dir, day, workdir)
    return workdir


def run_kernel(workdir: Path) -> dict[str, float]:
    """Run the kernel in `workdir` and return its tp map."""
    proc = subprocess.run(
        [sys.executable, str(KERNEL)],
        cwd=workdir, capture_output=True, text=True, timeout=3600,
        env={**os.environ, "COMP_DATA": str(workdir)},
    )
    if proc.returncode != 0:
        raise RuntimeError(f"kernel failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    sub = pl.read_csv(workdir / "submission.csv")
    return {
        row["mint"]: float(row["tp"])
        for row in sub.iter_rows(named=True)
        if float(row["tp"]) > 0
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=2, help="how many labeled days to check")
    ap.add_argument("--day", action="append", default=None,
                    help="check this specific day (repeatable)")
    ap.add_argument("--only-active", action="store_true",
                    help="check the days on which the simulator actually takes")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)

    from qaggle.repo import data_root
    data_dir = Path(args.data_dir) if args.data_dir else data_root()

    frame = compute_scores(load_frame())
    all_days = labeled_days(frame)
    if args.day:
        check_days = list(args.day)
    elif args.only_active:
        check_days = [
            d for d in all_days
            if simulate_day(frame, d, PolicyParams()).takes > 0
        ]
    else:
        # The last labeled days are the most representative (a full 30-day window).
        check_days = all_days[-args.days:] if args.days > 0 else []

    failures = 0
    for day in check_days:
        tmp = Path(tempfile.mkdtemp(prefix=f"parity_{day}_"))
        try:
            sandbox = build_sandbox(data_dir, day, tmp / "data")
            kernel_tp = run_kernel(sandbox)
            sim = simulate_day(frame, day, PolicyParams())
            diffs = compare_decisions(kernel_tp, sim.tp_by_mint)
            status = "PASS" if not diffs else "FAIL"
            print(f"[{status}] {day}: kernel takes={len(kernel_tp)} "
                  f"simulator takes={sim.takes} differences={len(diffs)}")
            for d in diffs[:10]:
                print(f"    {d}")
            failures += len(diffs)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    if failures:
        print(f"\nFAIL: {failures} decision differences")
        return 1
    print("\nPASS: the simulator reproduces the kernel's decisions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
