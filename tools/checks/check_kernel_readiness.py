"""Kernel readiness gate for the self-contained submission pipeline.

Runs the pipeline twice with the same fixed seed and a small dry-run config,
then checks:

* byte-identical output across runs (determinism);
* the exact ``sample_submission.csv`` mint set;
* ``tp in {0} U [3, 100]``;
* ``tools/checks/check_submission.py`` and ``tools/checks/check_pitfalls.py``;
* wall time under the 1 h bot budget minus buffer (default 1800 s).

Prints a PASS/FAIL table and exits non-zero on any failure.

    QAGGLE_DATA_ROOT=/path/to/data PYTHONPATH=src \\
      python tools/checks/check_kernel_readiness.py --max-days 2
"""

from __future__ import annotations

import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


import argparse
import csv
import math
import os
import subprocess
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
PIPELINE = REPO_ROOT / "notebooks" / "pipelines" / "submission_pipeline.py"
TP_MIN = 3.0
TP_MAX = 100.0
DEFAULT_TIME_BUDGET_S = 1800.0


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without data)
# ---------------------------------------------------------------------------
def read_submission_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_mints(path: Path) -> list[str]:
    return [row.get("mint", "") for row in read_submission_rows(path)]


def compare_mints(expected: list[str], actual: list[str]) -> list[str]:
    """Return human-readable problems when the two mint sets differ."""
    expected_set = {str(mint) for mint in expected}
    actual_set = {str(mint) for mint in actual}
    if expected_set == actual_set:
        return []
    problems = []
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    if missing:
        problems.append(f"missing {len(missing)} mints (e.g. {missing[:3]})")
    if extra:
        problems.append(f"extra {len(extra)} mints (e.g. {extra[:3]})")
    return problems


def tp_domain_problems(path: Path) -> list[str]:
    """Validate header, duplicate mints and ``tp in {0} U [3, 100]``."""
    path = Path(path)
    if not path.is_file():
        return [f"file not found: {path}"]
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["mint", "tp"]:
            return [f"header mismatch: {reader.fieldnames} != ['mint', 'tp']"]
        rows = list(reader)

    problems: list[str] = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        mint = row.get("mint", "")
        if mint in seen:
            problems.append(f"row {index}: duplicate mint {mint}")
            break
        seen.add(mint)
        try:
            value = float(row.get("tp", ""))
        except (TypeError, ValueError):
            problems.append(f"row {index}: non-numeric tp {row.get('tp')!r}")
            break
        if not math.isfinite(value):
            problems.append(f"row {index}: non-finite tp {value!r}")
            break
        if not (value == 0.0 or TP_MIN <= value <= TP_MAX):
            problems.append(f"row {index}: tp {value} not in {{0}} U [{TP_MIN:g}, {TP_MAX:g}]")
            break
    return problems


def files_identical(path_a: Path, path_b: Path) -> bool:
    """Byte-for-byte comparison used as the determinism assertion."""
    path_a, path_b = Path(path_a), Path(path_b)
    if not (path_a.is_file() and path_b.is_file()):
        return False
    return path_a.read_bytes() == path_b.read_bytes()


# ---------------------------------------------------------------------------
# Process helpers
# ---------------------------------------------------------------------------
def _data_root() -> Path:
    root = Path(os.environ.get("QAGGLE_DATA_ROOT", REPO_ROOT / "data")).expanduser()
    if not (root / "competition" / "sample_submission.csv").is_file() and (root / "sample_submission.csv").is_file():
        return root.parent
    return root


def _env(seed: int, data_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["QAGGLE_DATA_ROOT"] = str(data_root)
    env["PIPELINE_SEED"] = str(seed)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_DIR) + (os.pathsep + existing if existing else "")
    return env


def _run(command: list[str], env: dict[str, str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout, check=False)


def _run_pipeline(out_path: Path, max_days: int, env: dict[str, str], timeout: float) -> tuple[bool, float, str]:
    command = [
        sys.executable,
        str(PIPELINE),
        "--dry-run",
        "--max-days",
        str(max_days),
        "--out",
        str(out_path),
    ]
    started = time.perf_counter()
    result = _run(command, env, timeout)
    elapsed = time.perf_counter() - started
    output = result.stdout + result.stderr
    clean_run = "submission written:" in output and "FALLBACK:" not in output
    ok = result.returncode == 0 and Path(out_path).is_file() and clean_run
    detail = ""
    if not ok:
        tail = output.strip().splitlines()[-3:]
        detail = " | ".join(tail) if tail else "pipeline did not report a clean run"
    return ok, elapsed, detail


def _run_checker(script: Path, submission: Path, env: dict[str, str], timeout: float) -> tuple[bool, str]:
    result = _run([sys.executable, str(script), "--file", str(submission)], env, timeout)
    if result.returncode == 0:
        lines = (result.stdout or "").strip().splitlines()
        return True, lines[-1] if lines else "ok"
    tail = (result.stdout + result.stderr).strip().splitlines()[-3:]
    return False, " | ".join(tail)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-days", type=int, default=2, help="training tape days per run (default 2)")
    parser.add_argument("--seed", type=int, default=123, help="PIPELINE_SEED for both runs (default 123)")
    parser.add_argument("--time-budget", type=float, default=DEFAULT_TIME_BUDGET_S, help="max seconds per run")
    parser.add_argument("--work-dir", type=Path, default=None, help="keep outputs here instead of a temp dir")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root = _data_root()
    sample_path = data_root / "competition" / "sample_submission.csv"
    if not sample_path.is_file():
        sample_path = data_root / "sample_submission.csv"
    if not sample_path.is_file():
        print(f"FAIL: sample_submission.csv not found under {data_root}")
        return 2

    expected_mints = read_mints(sample_path)
    env = _env(args.seed, data_root)
    timeout = args.time_budget + 120.0

    rows: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, bool(ok), detail))

    if args.work_dir is not None:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        cleanup = None
    else:
        cleanup = tempfile.TemporaryDirectory(prefix="kernel_readiness_")
        work_dir = Path(cleanup.name)

    out_a = work_dir / "submission_a.csv"
    out_b = work_dir / "submission_b.csv"

    run_a_ok, elapsed_a, detail_a = _run_pipeline(out_a, args.max_days, env, timeout)
    add("run 1", run_a_ok, detail_a or f"{elapsed_a:.1f}s")
    run_b_ok, elapsed_b, detail_b = _run_pipeline(out_b, args.max_days, env, timeout)
    add("run 2", run_b_ok, detail_b or f"{elapsed_b:.1f}s")

    outputs_ready = run_a_ok and run_b_ok
    deterministic = outputs_ready and files_identical(out_a, out_b)
    add(
        "determinism",
        deterministic,
        "byte-identical" if deterministic else ("skipped: run failed" if not outputs_ready else "files differ"),
    )

    if outputs_ready:
        actual_mints = read_mints(out_a)
        mint_problems = compare_mints(expected_mints, actual_mints)
        add("mint set", not mint_problems, "; ".join(mint_problems) or f"{len(actual_mints)} rows")
        domain_problems = tp_domain_problems(out_a)
        add("tp domain", not domain_problems, "; ".join(domain_problems) or "0 or [3,100]")
    else:
        add("mint set", False, "skipped: run failed")
        add("tp domain", False, "skipped: run failed")

    if outputs_ready:
        ok, detail = _run_checker(REPO_ROOT / "tools" / "checks" / "check_submission.py", out_a, env, 300.0)
        add("check_submission", ok, detail)
        ok, detail = _run_checker(REPO_ROOT / "tools" / "checks" / "check_pitfalls.py", out_a, env, 300.0)
        add("check_pitfalls", ok, detail)
    else:
        add("check_submission", False, "skipped: run failed")
        add("check_pitfalls", False, "skipped: run failed")

    slowest = max(elapsed_a, elapsed_b) if outputs_ready else float("inf")
    add(
        "wall time",
        outputs_ready and slowest < args.time_budget,
        f"max {slowest:.1f}s < {args.time_budget:.0f}s" if outputs_ready else "skipped: run failed",
    )

    width = max(len(name) for name, _, _ in rows)
    print(f"{'CHECK':<{width}}  RESULT  DETAIL")
    for name, ok, detail in rows:
        print(f"{name:<{width}}  {'PASS' if ok else 'FAIL':<6}  {detail}")

    total = elapsed_a + elapsed_b if outputs_ready else 0.0
    print(f"total pipeline wall time: {total:.1f}s (2 runs)")

    if cleanup is not None:
        cleanup.cleanup()

    return 0 if all(ok for _, ok, _ in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
