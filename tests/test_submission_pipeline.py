"""Tests for the self-contained Kaggle submission pipeline."""

from __future__ import annotations

import csv
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "notebooks" / "pipelines" / "submission_pipeline.py"

_spec = importlib.util.spec_from_file_location("submission_pipeline", SCRIPT)
pipeline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pipeline)


def _write_min_data(root: Path, mints: list[str]) -> Path:
    data_dir = root / "competition"
    data_dir.mkdir(parents=True)
    pd.DataFrame(
        {"mint": mints, "mt": [1_700_000_000 + i for i in range(len(mints))],
         "max_x": [1.0] * len(mints), "final_x": [1.0] * len(mints)}
    ).to_csv(data_dir / "train.csv", index=False)
    pd.DataFrame({"mint": mints, "mt": [1_700_000_000] * len(mints)}).to_csv(data_dir / "test.csv", index=False)
    pd.DataFrame({"mint": mints, "tp": [0] * len(mints)}).to_csv(data_dir / "sample_submission.csv", index=False)
    return data_dir


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_write_atomic_submission_sanitizes_and_orders(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "submission.csv"
    non_zero = pipeline.write_atomic_submission(
        ["a", "b", "c", "d"], {"a": 5.0, "b": float("nan"), "c": 2.0, "d": 101.0}, out
    )
    rows = _read_rows(out)
    assert [r["mint"] for r in rows] == ["a", "b", "c", "d"]
    assert [r["tp"] for r in rows] == ["5", "0", "0", "0"]
    assert non_zero == 1
    assert not list(out.parent.glob("*.tmp"))


def test_resolve_data_dir_honors_env(tmp_path: Path, monkeypatch) -> None:
    _write_min_data(tmp_path, ["a"])
    monkeypatch.setenv("QAGGLE_DATA_ROOT", str(tmp_path))
    assert pipeline.resolve_data_dir() == (tmp_path / "competition").resolve()


def test_discover_tape_days_supports_flat_and_partitioned(tmp_path: Path) -> None:
    tiny = pd.DataFrame({"mint": ["x"], "sol": [1.0]})
    (tmp_path / "day_2026-01-01_pumpfun_all_swaps.parquet").parent.mkdir(parents=True, exist_ok=True)
    tiny.to_parquet(tmp_path / "day_2026-01-01_pumpfun_all_swaps.parquet")
    tiny.to_parquet(tmp_path / "day_2026-01-01_pumpswap_all_swaps.parquet")
    part = tmp_path / "trades" / "day=2026-01-02"
    part.mkdir(parents=True)
    tiny.to_parquet(part / "pumpfun_all_swaps.parquet")
    tiny.to_parquet(part / "pumpswap_all_swaps.parquet")

    days = pipeline.discover_tape_days(tmp_path)
    assert [d[0] for d in days] == ["2026-01-01", "2026-01-02"]
    assert days[0][1].name.startswith("day_2026-01-01")
    assert days[1][2].parent.name == "day=2026-01-02"


def _run_script(data_root: Path, out: Path, extra: list[str], force_failure: bool) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["QAGGLE_DATA_ROOT"] = str(data_root)
    env.pop("QAGGLE_FORCE_FAILURE", None)
    if force_failure:
        env["QAGGLE_FORCE_FAILURE"] = "1"
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run", "--max-days", "1", "--out", str(out), *extra],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def test_forced_failure_leaves_valid_all_zero_submission(tmp_path: Path) -> None:
    _write_min_data(tmp_path, ["mint_a", "mint_b"])
    out = tmp_path / "fallback.csv"
    result = _run_script(tmp_path, out, ["--force-failure"], force_failure=True)
    assert result.returncode == 0, result.stderr
    assert out.is_file()
    rows = _read_rows(out)
    assert len(rows) == 2
    assert {r["mint"] for r in rows} == {"mint_a", "mint_b"}
    assert all(r["tp"] == "0" for r in rows)


def test_missing_tape_degrades_to_valid_all_zero_submission(tmp_path: Path) -> None:
    _write_min_data(tmp_path, ["mint_a", "mint_b", "mint_c"])
    out = tmp_path / "missing_tape.csv"
    result = _run_script(tmp_path, out, [], force_failure=False)
    assert result.returncode == 0, result.stderr
    rows = _read_rows(out)
    assert len(rows) == 3
    assert all(r["tp"] == "0" for r in rows)
    assert np.isfinite([float(r["tp"]) for r in rows]).all()
