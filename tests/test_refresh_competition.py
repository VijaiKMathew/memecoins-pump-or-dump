"""The refresh tool must resolve the shared data dir, not a local copy.

A first version used `Path(__file__).resolve().parents[1]`, which resolved to
`tools/` and wrote 796 MB into `tools/data/competition/`. The destination must
come from `qaggle.repo.data_root()` so a git worktree writes into the shared
data tree (AGENTS.md: never symlink `data/` into a worktree).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qaggle.repo import data_root
from tools.datasets import refresh_competition as rc


def test_module_targets_the_shared_data_dir() -> None:
    resolved = data_root()
    assert resolved.name == "competition"
    assert (resolved.parent / "processed").exists(), (
        f"data_root() points at {resolved} but its sibling 'processed' dir is missing"
    )


def test_download_is_a_noop_for_an_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "train.csv"
    target.write_text("mint\n", encoding="utf-8")
    assert rc.download("train.csv", tmp_path) is True
    assert target.read_text(encoding="utf-8") == "mint\n"


def test_download_reports_failure_without_raising(tmp_path: Path) -> None:
    assert rc.download("definitely_not_a_competition_file.csv", tmp_path) is False
