"""Guard: refuse to modify raw files under data/competition/.

The previous implementation only printed a message, so nothing actually stopped a
tool from rewriting the raw competition data. This version keeps a SHA-256
manifest of the raw files and reports any file whose contents changed.

Re-run with `--write` after every legitimate rotation (the competition window
rotates daily, so `tools/datasets/refresh_competition.py` legitimately replaces
the raw files).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from qaggle.repo import data_root

MANIFEST_NAME = "MANIFEST.sha256"
RAW_SUFFIXES = (".csv", ".parquet")


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_files(data_dir: Path) -> list[Path]:
    """Every raw competition file, excluding the manifest itself."""
    return sorted(
        p
        for p in data_dir.iterdir()
        if p.is_file() and p.suffix in RAW_SUFFIXES and p.name != MANIFEST_NAME
    )


def write_manifest(data_dir: Path | None = None) -> Path:
    """Hash every raw file into `MANIFEST.sha256` and return its path."""
    data_dir = Path(data_dir) if data_dir is not None else data_root()
    path = data_dir / MANIFEST_NAME
    lines = [f"{_digest(p)}  {p.name}" for p in raw_files(data_dir)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def verify_manifest(data_dir: Path | None = None) -> tuple[bool, list[str]]:
    """True when every manifest entry still matches the file on disk."""
    data_dir = Path(data_dir) if data_dir is not None else data_root()
    manifest = data_dir / MANIFEST_NAME
    if not manifest.is_file():
        return True, []
    bad: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        target = data_dir / name
        if not target.is_file():
            bad.append(f"{name}: missing")
        elif _digest(target) != digest:
            bad.append(f"{name}: modified")
    return (not bad), bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="write the manifest and exit")
    args = ap.parse_args(argv)
    data_dir = data_root()
    if args.write:
        path = write_manifest(data_dir)
        print(f"wrote {path}")
        return 0
    ok, bad = verify_manifest(data_dir)
    print(f"data_root={data_dir}")
    if ok:
        print("OK: every raw file matches its manifest hash")
        return 0
    print("MODIFIED raw files:")
    for b in bad:
        print(f"  {b}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
