"""Repository paths and configuration loader."""

from __future__ import annotations

import json
import os
from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError("pyproject.toml not found above qaggle.repo")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def competition() -> dict:
    return read_json(repo_root() / "configs" / "competition.json")


def data_root() -> Path:
    """Competition data dir. Honors QAGGLE_DATA_ROOT so worktrees can share
    the real data without symlinking it (symlinks + worktree cleanup wiped it once)."""
    override = os.environ.get("QAGGLE_DATA_ROOT")
    if override:
        return Path(override).expanduser().resolve() / "competition"
    return repo_root() / "data" / "competition"


def train_path() -> Path:
    return data_root() / "train.csv"


def train_archive_path() -> Path:
    return data_root() / "train_archive.csv"


def test_path() -> Path:
    return data_root() / "test.csv"


def sample_submission_path() -> Path:
    return data_root() / "sample_submission.csv"


def processed_root() -> Path:
    override = os.environ.get("QAGGLE_DATA_ROOT")
    if override:
        return Path(override).expanduser().resolve() / "processed"
    return repo_root() / "data" / "processed"


def train_parquet_path() -> Path:
    return processed_root() / "train.parquet"


def test_parquet_path() -> Path:
    return processed_root() / "test.parquet"
