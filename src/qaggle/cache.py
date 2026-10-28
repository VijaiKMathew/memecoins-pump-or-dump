"""Feature-cache integrity: input fingerprints and sidecar manifests.

A processed cache is only trustworthy when it is tied to the exact input files
that produced it. The fingerprint is a sha256 over the sorted
``(name, size, mtime_ns)`` triples of the source paths, so any content rewrite
or touch invalidates the cache.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

MANIFEST_SUFFIX = ".manifest.json"
MANIFEST_VERSION = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stat_rows(paths) -> list[tuple[str, int, int]]:
    rows = []
    for path in sorted((Path(p) for p in paths), key=lambda p: str(p)):
        stat = path.stat()
        rows.append((path.name, stat.st_size, stat.st_mtime_ns))
    return rows


def input_fingerprint(paths) -> str:
    """sha256 over sorted ``(name, size, mtime_ns)`` for every source path."""
    payload = "\n".join(f"{name}\t{size}\t{mtime_ns}" for name, size, mtime_ns in _stat_rows(paths))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def manifest_path(cache_path) -> Path:
    return Path(f"{Path(cache_path)}{MANIFEST_SUFFIX}")


def write_manifest(cache_path, sources, columns, rows) -> Path:
    """Write ``<cache>.manifest.json`` and return its path."""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        raise FileNotFoundError(f"cache not found: {cache_path}")
    source_paths = [Path(p) for p in sources]
    manifest = {
        "version": MANIFEST_VERSION,
        "cache": cache_path.name,
        "cache_sha256": _sha256_file(cache_path),
        "columns": [str(c) for c in columns],
        "rows": int(rows),
        "sources": [
            {"name": name, "path": str(path.resolve()), "size": size, "mtime_ns": mtime_ns}
            for path, (name, size, mtime_ns) in zip(
                sorted(source_paths, key=lambda p: str(p)), _stat_rows(source_paths)
            )
        ],
        "fingerprint": input_fingerprint(source_paths),
    }
    out = manifest_path(cache_path)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def verify_manifest(cache_path) -> bool:
    """True only if the cache bytes and every source stat still match the manifest."""
    cache_path = Path(cache_path)
    out = manifest_path(cache_path)
    if not cache_path.is_file() or not out.is_file():
        return False
    try:
        manifest = json.loads(out.read_text(encoding="utf-8"))
        if manifest.get("version") != MANIFEST_VERSION:
            return False
        if manifest.get("cache") != cache_path.name:
            return False
        if manifest.get("cache_sha256") != _sha256_file(cache_path):
            return False
        sources = [Path(row["path"]) for row in manifest["sources"]]
        if any(not source.is_file() for source in sources):
            return False
        if input_fingerprint(sources) != manifest.get("fingerprint"):
            return False
        current = _stat_rows(sources)
        recorded = [(row["name"], int(row["size"]), int(row["mtime_ns"])) for row in manifest["sources"]]
        return current == recorded
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False
