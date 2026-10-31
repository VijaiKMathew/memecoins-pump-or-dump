"""Append-only experiment trial registry and multiple-comparison report.

Every trial (including failures) is recorded so the observed winner is not
selected from an unknown number of attempts.  See
``docs/status/TOP_50_ROADBLOCKS.md`` P1-4 and §7.

Machine-readable log: ``docs/status/trials.jsonl`` (one JSON object per line).
Human ledger: ``docs/status/TRIAL_REGISTRY.md`` (one table row per trial).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone

UTC = timezone.utc
from pathlib import Path

import numpy as np

from qaggle.repo import repo_root

STATUS_DIR = repo_root() / "docs" / "status"
TRIALS_PATH = STATUS_DIR / "trials.jsonl"
REGISTRY_MD_PATH = STATUS_DIR / "TRIAL_REGISTRY.md"

RNG_SEED = 0
N_SIMULATIONS = 10_000
PRIMARY_METRIC = "wf_sum"
PRIMARY_METRIC_ALIASES = (PRIMARY_METRIC, "cv_pnl")

_MD_HEADER = """# Trial registry (append-only)

Every `qaggle.registry.record_trial` call appends one row here and one line to
`docs/status/trials.jsonl`. Failures are recorded too: the deflated check is only
meaningful when `n_trials` is the true number of attempts.

| utc | name | config_hash | metrics | notes | artifacts |
|---|---|---|---|---|---|
"""

_MD_LOCK = threading.Lock()


def _canonical(obj):
    """JSON-safe value with floats rounded to 6 dp (stable across formatting)."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    return obj


def config_hash(config: dict) -> str:
    """Stable sha256 of canonical JSON: sorted keys, floats rounded to 6 dp."""
    blob = json.dumps(
        _canonical(config),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _append_atomic(path: Path, line: str) -> None:
    """One write syscall under O_APPEND, then flush+fsync (concurrent-safe)."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _md_cell(value) -> str:
    return str(value).replace("\n", " ").replace("|", "\\|")


def _append_md_row(record: dict) -> None:
    row = (
        f"| {_md_cell(record['utc'])} "
        f"| {_md_cell(record['name'])} "
        f"| `{_md_cell(record['config_hash'])}` "
        f"| `{_md_cell(json.dumps(record['metrics'], sort_keys=True))}` "
        f"| {_md_cell(record['notes'])} "
        f"| {_md_cell(', '.join(record['artifacts']))} |\n"
    )
    with _MD_LOCK:
        REGISTRY_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
        needs_header = (
            not REGISTRY_MD_PATH.exists() or REGISTRY_MD_PATH.stat().st_size == 0
        )
        with REGISTRY_MD_PATH.open("a", encoding="utf-8") as handle:
            if needs_header:
                handle.write(_MD_HEADER)
            handle.write(row)
            handle.flush()
            os.fsync(handle.fileno())


def record_trial(
    name: str,
    config: dict,
    metrics: dict,
    notes: str = "",
    artifacts: list[str] | None = None,
) -> Path:
    """Append one trial to the JSONL log and the markdown ledger."""
    record = {
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "name": str(name),
        "config_hash": config_hash(config),
        "config": _canonical(config),
        "metrics": _canonical(metrics),
        "notes": str(notes),
        "artifacts": [str(a) for a in (artifacts or [])],
    }
    TRIALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    _append_atomic(
        TRIALS_PATH, json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    )
    _append_md_row(record)
    return TRIALS_PATH


def _read_trials() -> list[dict]:
    if not TRIALS_PATH.exists():
        return []
    trials = []
    with TRIALS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                trials.append(json.loads(line))
    return trials


def trial_count() -> int:
    """Number of recorded trials (non-empty JSONL lines)."""
    return len(_read_trials())


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _best_metric(trials: list[dict]) -> float:
    primary = []
    for trial in trials:
        metrics = trial.get("metrics")
        if not isinstance(metrics, dict):
            continue
        values = [
            float(metrics[name])
            for name in PRIMARY_METRIC_ALIASES
            if _is_number(metrics.get(name))
        ]
        if values:
            primary.append(max(values))
    if primary:
        return max(primary)
    fallback = [
        float(value)
        for t in trials
        for value in (t.get("metrics") or {}).values()
        if _is_number(value)
    ]
    return max(fallback) if fallback else 0.0


def _expected_max(n_trials: int) -> float:
    """Mean of the maximum of ``n_trials`` standard normals, fixed seed."""
    if n_trials <= 0:
        return 0.0
    rng = np.random.default_rng(RNG_SEED)
    draws = rng.standard_normal((N_SIMULATIONS, n_trials))
    return float(draws.max(axis=1).mean())


def multiple_comparison_report() -> dict:
    """Best observed metric vs the expected maximum of ``n_trials`` null trials."""
    trials = _read_trials()
    n_trials = len(trials)
    best_metric = _best_metric(trials)
    expected_max = _expected_max(n_trials)
    return {
        "n_trials": n_trials,
        "best_metric": float(best_metric),
        "expected_max_under_null": expected_max,
        "deflated_ok": bool(n_trials > 0 and best_metric > expected_max),
    }
