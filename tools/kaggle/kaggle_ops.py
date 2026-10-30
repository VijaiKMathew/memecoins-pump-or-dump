"""Leaderboard and submission listing through the Kaggle CLI."""

from __future__ import annotations

import argparse
import shutil
import subprocess

from qaggle.repo import competition


def _kaggle() -> str:
    binary = shutil.which("kaggle")
    if binary is None:
        raise SystemExit("kaggle CLI is not on PATH")
    return binary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("leaderboard", "submissions"))
    args = parser.parse_args(argv)
    slug = competition()["slug"]
    binary = _kaggle()
    if args.command == "leaderboard":
        cmd = [binary, "competitions", "submissions", slug]
    else:
        cmd = [binary, "competitions", "submissions", slug]
    result = subprocess.run(cmd, check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
