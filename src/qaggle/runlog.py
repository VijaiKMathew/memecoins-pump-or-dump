"""Append-only structured event log (`logs/events.jsonl`) for multi-agent and harness runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone

UTC = timezone.utc
from pathlib import Path
from typing import Any

from qaggle.repo import repo_root


def events_log_path() -> Path:
    return repo_root() / "logs" / "events.jsonl"


def append_event(kind: str, **fields: Any) -> dict[str, Any]:
    """Append a structured JSON event line to `logs/events.jsonl`."""
    path = events_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kind": str(kind),
        **fields,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return record
