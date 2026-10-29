"""Tests for registering tree-search nodes in the append-only trial registry."""

from __future__ import annotations

import json

from qaggle.registry import config_hash
from tools.ops.register_tree_search import register_nodes

NODES = [
    {
        "id": "A",
        "parent_id": None,
        "config_diff": {"quantile": 0.998, "tp": 5},
        "cv_pnl": 1.5,
        "oos_pnl": 2.5,
        "ex_best1": 0.5,
        "precision": 0.22,
        "takes": 10,
        "hits": 3,
        "worst_day": -1.0,
        "pruned": False,
        "prune_reason": "",
        "is_leap": False,
    },
    {
        "id": "B",
        "parent_id": "A",
        "config_diff": {"quantile": 0.999, "tp": 7},
        "cv_pnl": -1.0,
        "oos_pnl": -0.5,
        "ex_best1": -1.5,
        "precision": 0.1,
        "takes": 4,
        "hits": 1,
        "worst_day": -3.0,
        "pruned": True,
        "prune_reason": "precision below break-even",
        "is_leap": True,
    },
]


def test_register_nodes_is_idempotent_on_config_hash(tmp_path):
    trials = tmp_path / "trials.jsonl"
    md = tmp_path / "TRIAL_REGISTRY.md"

    first = register_nodes(NODES, trials, md)
    assert first["registered"] == ["tree-A", "tree-B"]
    assert first["skipped"] == []

    rows = [json.loads(line) for line in trials.read_text().splitlines()]
    assert [row["name"] for row in rows] == ["tree-A", "tree-B"]
    assert [row["config_hash"] for row in rows] == [
        config_hash(NODES[0]["config_diff"]),
        config_hash(NODES[1]["config_diff"]),
    ]
    assert rows[1]["notes"] == (
        "parent=A; pruned=True; leap=True; precision below break-even"
    )
    assert rows[0]["artifacts"] == ["docs/status/harness_tree_search.json"]
    assert rows[1]["metrics"] == {
        "cv_pnl": -1.0,
        "oos_pnl": -0.5,
        "ex_best1": -1.5,
        "precision": 0.1,
        "worst_day": -3.0,
        "takes": 4,
        "hits": 1,
    }

    second = register_nodes(NODES, trials, md)
    assert second["registered"] == []
    assert second["skipped"] == ["tree-A", "tree-B"]
    assert len(trials.read_text().splitlines()) == 2
    assert md.read_text().count("| tree-") == 2
