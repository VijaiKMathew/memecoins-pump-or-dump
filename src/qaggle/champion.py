"""CHAMPION.json tracking."""

from __future__ import annotations

import json
from pathlib import Path

from qaggle.package import file_fingerprint, validate_submission_file
from qaggle.repo import repo_root


def champion_path() -> Path:
    return repo_root() / "CHAMPION.json"


def load_champion() -> dict:
    return json.loads(champion_path().read_text(encoding="utf-8"))


def check_champion() -> list[str]:
    champ = load_champion()
    source_path = repo_root() / champ["source"]
    problems = validate_submission_file(source_path)
    return problems


def write_champion(payload: dict) -> None:
    champion_path().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
