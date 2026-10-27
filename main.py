"""Validate champion submission and write manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qaggle.champion import check_champion, load_champion
from qaggle.repo import repo_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args(argv)

    champ = load_champion()
    problems = check_champion()

    print(f"Champion: {champ['label']}")
    print(f"Source:   {champ['source']}")
    print(f"CV Score: {champ.get('cv_score')}")
    print(f"LB Score: {champ.get('lb_score')}")

    if problems:
        print("\nChampion validation failed:")
        for p in problems:
            print(f"  - {p}")
        return 1

    manifest_path = repo_root() / "scratch" / "champion_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(champ, indent=2) + "\n", encoding="utf-8")
    print(f"\nChampion status: OK, manifest {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
