"""Pitfall gate: no future leak patterns, no test-rank, no internet, no pre-trained."""


from __future__ import annotations

import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


import argparse
import re

from qaggle.repo import repo_root

BANNED_PATTERNS = [
    (r"rank\s*\(\s*pct", "test rank/quantile (one-token-one-decision violation)"),
    (r"nlargest\s*\(\s*\d+", "best-N-per-day selection"),
    (r"StandardScaler.*fit.*test|fit.*test.*transform", "test-fitted scaling"),
    (r"requests\.get|urllib\.request|socket\.|explorer|rpc", "possible internet / on-chain lookup"),
    (r"pickle\.load|torch\.load.*\.pt|joblib\.load", "possible pre-trained weights"),
    (r"base64\.b64decode", "possible embedded blob"),
]

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="submission CSV (checked for existence) or notebook/script to scan; scans tools+notebooks by default")
    parser.add_argument("--scan-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    root = repo_root()
    target = args.file if args.file.is_absolute() else root / args.file
    if not target.exists():
        print(f"Missing file: {target}")
        return 1
    scan_roots = [root / "tools", root / "src", root / "notebooks"]
    if args.scan_dir:
        scan_roots = [args.scan_dir if args.scan_dir.is_absolute() else root / args.scan_dir]
    problems: list[str] = []
    skip_files = {Path(__file__).resolve()}
    for sroot in scan_roots:
        if not sroot.exists():
            continue
        for p in sroot.rglob("*.py"):
            if p.resolve() in skip_files:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pat, msg in BANNED_PATTERNS:
                if re.search(pat, text):
                    problems.append(f"{p.relative_to(root)}: {msg} (pattern {pat!r})")
    # Also scan ipynb
    for sroot in scan_roots:
        if not sroot.exists():
            continue
        for p in sroot.rglob("*.ipynb"):
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pat, msg in BANNED_PATTERNS:
                if re.search(pat, text):
                    problems.append(f"{p.relative_to(root)}: {msg}")
    if problems:
        print("Pitfalls FAILED:")
        for pr in problems:
            print(f"  - {pr}")
        return 1
    print(f"Pitfalls OK (submission exists: {target})")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
