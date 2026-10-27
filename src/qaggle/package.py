"""Submission file validation."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from qaggle.repo import repo_root, sample_submission_path


def file_fingerprint(path: Path) -> dict:
    path = Path(path)
    size = path.stat().st_size
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            hasher.update(chunk)
    return {"bytes": size, "sha256": hasher.hexdigest()}


def expected_mints() -> set[str]:
    with sample_submission_path().open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {row["mint"] for row in reader}


def validate_submission_file(path: Path) -> list[str]:
    problems: list[str] = []
    path = Path(path)
    if not path.is_file():
        return [f"File not found: {path}"]
    try:
        exp_mints = expected_mints()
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
