"""The documented verification command must run the project's own interpreter.

The venv console scripts kept a shebang for the repository's pre-move path
(`/Users/.../Other-AI-stuff/kaggle/memecoins-pump-or-dump/.venv/bin/python`), so
`uv run pytest` silently fell back to the system Homebrew Python 3.14 - which has
none of the project dependencies - and reported 16 collection errors on a green
suite. A green suite and a broken suite looked identical from the exit code of
the *collect* step, so the breakage went unnoticed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_pytest_collects_without_import_errors() -> None:
    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=repo, capture_output=True, text=True, timeout=900,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined[-4000:]
    assert "ModuleNotFoundError" not in combined
    assert " error" not in combined.splitlines()[-1].lower()


def test_console_script_shebang_points_at_this_repository() -> None:
    repo = Path(__file__).resolve().parents[1]
    script = repo / ".venv" / "bin" / "pytest"
    if not script.exists():
        return  # a non-venv checkout cannot assert on console scripts
    first = script.read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("#!"), first
    interpreter = Path(first[2:].strip())
    assert not interpreter.exists() or str(interpreter).startswith(str(repo)), (
        f"stale console-script shebang points outside the repository: {first}"
    )
