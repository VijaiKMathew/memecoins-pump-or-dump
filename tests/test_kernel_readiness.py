"""Tests for the kernel readiness gate's pure helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tools" / "checks" / "check_kernel_readiness.py"

_spec = importlib.util.spec_from_file_location("check_kernel_readiness", CHECKER)
readiness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(readiness)


def _write_submission(path: Path, rows: list[tuple[str, object]]) -> Path:
    lines = ["mint,tp"] + [f"{mint},{tp}" for mint, tp in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_compare_mints_accepts_same_set_in_any_order() -> None:
    assert readiness.compare_mints(["a", "b", "c"], ["c", "a", "b"]) == []


def test_compare_mints_reports_missing_and_extra() -> None:
    problems = readiness.compare_mints(["a", "b", "c"], ["a", "b", "d"])
    joined = " ".join(problems)
    assert "missing 1" in joined
    assert "extra 1" in joined
    assert "c" in joined and "d" in joined


def test_tp_domain_accepts_zero_and_bounds(tmp_path: Path) -> None:
    path = _write_submission(tmp_path / "ok.csv", [("a", 0), ("b", 3), ("c", 100), ("d", 5.0)])
    assert readiness.tp_domain_problems(path) == []


def test_tp_domain_rejects_out_of_range_and_non_finite(tmp_path: Path) -> None:
    low = _write_submission(tmp_path / "low.csv", [("a", 2.9), ("b", 0)])
    assert readiness.tp_domain_problems(low)
    high = _write_submission(tmp_path / "high.csv", [("a", 100.1)])
    assert readiness.tp_domain_problems(high)
    nan = _write_submission(tmp_path / "nan.csv", [("a", "nan")])
    assert readiness.tp_domain_problems(nan)


def test_files_identical_for_determinism(tmp_path: Path) -> None:
    first = _write_submission(tmp_path / "first.csv", [("a", 0), ("b", 5)])
    second = _write_submission(tmp_path / "second.csv", [("a", 0), ("b", 5)])
    different = _write_submission(tmp_path / "different.csv", [("a", 0), ("b", 3)])
    assert readiness.files_identical(first, second)
    assert not readiness.files_identical(first, different)
