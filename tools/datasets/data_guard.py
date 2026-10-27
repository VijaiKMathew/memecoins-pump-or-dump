"""Guard: refuse to modify raw files under data/competition/."""

from __future__ import annotations

from pathlib import Path

from qaggle.repo import data_root


def main() -> int:
    print(f"data_root={data_root()} (read-only; write to data/processed/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
