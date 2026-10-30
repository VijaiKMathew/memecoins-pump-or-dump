"""CHAMPION.json tracking."""

from __future__ import annotations

import json
from pathlib import Path

from qaggle.package import validate_submission_file
from qaggle.repo import repo_root


def champion_path() -> Path:
    return repo_root() / "CHAMPION.json"


def load_champion() -> dict:
    return json.loads(champion_path().read_text(encoding="utf-8"))


def check_champion() -> list[str]:
    """Validate the champion artifact.

    A champion may be a submission CSV (schema + mint set) or a league notebook / kernel script
    (the artifact the bot actually re-runs). For the latter we check that the file exists and
    that a notebook is valid JSON with at least one code cell.
    """
    champ = load_champion()
    source_path = repo_root() / champ["source"]
    if not source_path.exists():
        return [f"Champion source missing: {source_path}"]
    if source_path.suffix == ".ipynb":
        import json
        try:
            nb = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            return [f"Champion notebook is not valid JSON: {exc}"]
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        if not code_cells:
            return ["Champion notebook has no code cells"]
        return []
    if source_path.suffix == ".py":
        text = source_path.read_text(encoding="utf-8")
        if "def main(" not in text:
            return ["Champion script has no main() entry point"]
        return []
    return validate_submission_file(source_path)


def write_champion(payload: dict) -> None:
    champion_path().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
