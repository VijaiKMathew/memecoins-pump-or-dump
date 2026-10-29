"""Register tree-search nodes in the append-only trial registry (P0-5).

Skips any node whose ``config_diff`` hash already exists in ``trials.jsonl``, so
the tool is safe to re-run.  Defaults to a dry run; pass ``--apply`` to write.

Examples:
  uv run python tools/ops/register_tree_search.py
  uv run python tools/ops/register_tree_search.py --apply
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qaggle import registry  # noqa: E402

DEFAULT_INPUT = ROOT / "scratch" / "harness_tree_search.json"
ARTIFACT = "docs/status/harness_tree_search.json"
METRIC_KEYS = (
    "cv_pnl",
    "oos_pnl",
    "ex_best1",
    "precision",
    "worst_day",
    "takes",
    "hits",
)


@contextmanager
def _registry_paths(trials_path: Path, md_path: Path):
    """Point the registry module at explicit paths, restoring globals after."""
    previous = (registry.TRIALS_PATH, registry.REGISTRY_MD_PATH)
    registry.TRIALS_PATH = Path(trials_path)
    registry.REGISTRY_MD_PATH = Path(md_path)
    try:
        yield
    finally:
        registry.TRIALS_PATH, registry.REGISTRY_MD_PATH = previous


def _existing_hashes(trials_path: Path) -> set[str]:
    if not trials_path.exists():
        return set()
    hashes = set()
    with trials_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                hashes.add(json.loads(line)["config_hash"])
    return hashes


def _notes(node: dict) -> str:
    return (
        f"parent={node.get('parent_id')}; "
        f"pruned={bool(node.get('pruned'))}; "
        f"leap={bool(node.get('is_leap'))}; "
        f"{node.get('prune_reason') or ''}"
    )


def register_nodes(
    nodes: list[dict],
    trials_path: Path,
    md_path: Path,
    dry_run: bool = False,
) -> dict[str, list[str]]:
    """Register nodes not already present; return registered/skipped names."""
    trials_path = Path(trials_path)
    md_path = Path(md_path)
    seen = _existing_hashes(trials_path)
    registered: list[str] = []
    skipped: list[str] = []

    for node in nodes:
        config = node.get("config_diff") or {}
        digest = registry.config_hash(config)
        name = f"tree-{node['id']}"
        if digest in seen:
            skipped.append(name)
            continue
        if not dry_run:
            with _registry_paths(trials_path, md_path):
                registry.record_trial(
                    name,
                    config,
                    {key: node.get(key) for key in METRIC_KEYS},
                    notes=_notes(node),
                    artifacts=[ARTIFACT],
                )
        seen.add(digest)
        registered.append(name)

    return {"registered": registered, "skipped": skipped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--apply", action="store_true", help="write trials (default: dry run)"
    )
    args = parser.parse_args(argv)

    nodes = json.loads(args.input.read_text(encoding="utf-8"))
    result = register_nodes(
        nodes,
        registry.TRIALS_PATH,
        registry.REGISTRY_MD_PATH,
        dry_run=not args.apply,
    )

    mode = "apply" if args.apply else "dry-run"
    verb = "registered" if args.apply else "would register"
    print(f"{mode}: {verb} {len(result['registered'])}, skipped {len(result['skipped'])}")
    for name in result["registered"]:
        print(f"  + {name}")
    for name in result["skipped"]:
        print(f"  = {name} (exists)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
