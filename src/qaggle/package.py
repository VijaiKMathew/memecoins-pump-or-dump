"""Submission file validation and rotating-data freshness checks."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from qaggle.repo import data_root, sample_submission_path, test_path


def file_fingerprint(path: Path) -> dict:
    path = Path(path)
    size = path.stat().st_size
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            hasher.update(chunk)
    return {"bytes": size, "sha256": hasher.hexdigest()}


def expected_mints(sample_path: Path | None = None) -> set[str]:
    target = Path(sample_path) if sample_path is not None else sample_submission_path()
    with target.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {row["mint"] for row in reader}


def check_data_freshness(comp_dir: Path | None = None) -> list[str]:
    """Return staleness warnings when test.csv / sample_submission.csv lag the newest day tape.

    Implements Pending Task P-08: because the competition window rotates daily,
    a stale `test.csv` or `sample_submission.csv` whose mtime is older than the
    newest `day_*_pumpswap_all_swaps.parquet` (or `day_*_pumpfun_all_swaps.parquet`)
    risks `SubmissionStatus.ERROR` ("N rows but M expected").
    """
    base = Path(comp_dir) if comp_dir is not None else data_root()
    if not base.is_dir():
        return []
    tapes = list(base.glob("day_*_all_swaps.parquet"))
    if not tapes:
        return []
    newest_tape = max(tapes, key=lambda p: p.stat().st_mtime_ns)
    tape_mtime = newest_tape.stat().st_mtime_ns
    warnings: list[str] = []
    for csv_name in ("sample_submission.csv", "test.csv"):
        csv_path = base / csv_name
        if csv_path.is_file() and csv_path.stat().st_mtime_ns < tape_mtime:
            warnings.append(
                f"STALE DATA WARNING: {csv_name} is older than {newest_tape.name}; "
                "re-download rotating competition CSVs before submitting"
            )
    return warnings


def validate_submission_file(path: Path, sample_path: Path | None = None) -> list[str]:
    problems: list[str] = []
    path = Path(path)
    if not path.is_file():
        return [f"File not found: {path}"]
    try:
        exp_mints = expected_mints(sample_path=sample_path)
    except FileNotFoundError:
        return ["sample_submission.csv missing, cannot validate mint set"]

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["mint", "tp"]:
            problems.append(f"Header mismatch: got {reader.fieldnames}, expected ['mint','tp']")
            return problems
        rows = list(reader)

    if len(rows) != len(exp_mints):
        problems.append(f"Row count mismatch: expected {len(exp_mints)}, got {len(rows)}")

    seen: set[str] = set()
    for i, row in enumerate(rows, start=1):
        mint = row.get("mint", "")
        tp_raw = row.get("tp", "")
        if mint in seen:
            problems.append(f"Row {i}: duplicate mint {mint}")
            break
        seen.add(mint)
        if mint not in exp_mints:
            problems.append(f"Row {i}: unknown mint {mint}")
            break
        try:
            tp = float(tp_raw)
        except ValueError:
            problems.append(f"Row {i}: non-numeric tp {tp_raw!r}")
            break
        if tp != tp:  # NaN
            problems.append(f"Row {i}: NaN tp")
            break
        if not (tp == 0 or (3 <= tp <= 100)):
            problems.append(f"Row {i}: tp {tp} not in {{0}} U [3,100]")
            break

    if seen != exp_mints:
        missing = exp_mints - seen
        extra = seen - exp_mints
        if missing:
            problems.append(f"Missing {len(missing)} mints (e.g. {sorted(list(missing))[:2]})")
        if extra:
            problems.append(f"Extra {len(extra)} mints")

    return problems
