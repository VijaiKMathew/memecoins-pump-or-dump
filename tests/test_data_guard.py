"""The raw-data guard must actually detect modification.

The original `tools/datasets/data_guard.py` only printed a message, so nothing
stopped a tool from rewriting the raw competition data - and one such tool did
(796 MB written into `tools/data/`).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.datasets.data_guard import verify_manifest, write_manifest


def test_manifest_detects_a_modified_raw_file(tmp_path: Path) -> None:
    raw = tmp_path / "train.csv"
    raw.write_text("mint,mt\nabc,1\n", encoding="utf-8")
    write_manifest(tmp_path)
    ok, bad = verify_manifest(tmp_path)
    assert ok and bad == []

    raw.write_text("mint,mt\nabc,1\ndef,2\n", encoding="utf-8")
    ok, bad = verify_manifest(tmp_path)
    assert not ok
    assert any("train.csv" in b for b in bad)


def test_manifest_detects_a_deleted_raw_file(tmp_path: Path) -> None:
    raw = tmp_path / "test.csv"
    raw.write_text("mint,mt\nabc,1\n", encoding="utf-8")
    write_manifest(tmp_path)
    raw.unlink()
    ok, bad = verify_manifest(tmp_path)
    assert not ok
    assert any("test.csv" in b for b in bad)


def test_missing_manifest_is_not_a_failure(tmp_path: Path) -> None:
    (tmp_path / "train.csv").write_text("mint\n", encoding="utf-8")
    ok, bad = verify_manifest(tmp_path)
    assert ok and bad == []
