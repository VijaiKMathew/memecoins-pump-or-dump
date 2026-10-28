"""Tests for the append-only experiment trial registry."""

from __future__ import annotations

import json
import threading

import pytest

from qaggle import registry


@pytest.fixture()
def isolated_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "TRIALS_PATH", tmp_path / "trials.jsonl")
    monkeypatch.setattr(registry, "REGISTRY_MD_PATH", tmp_path / "TRIAL_REGISTRY.md")
    return tmp_path


def test_config_hash_stable_across_dict_order_and_float_formatting():
    a = {
        "margin": 0.1 + 0.2,
        "depth": {"q": 1.23456741, "levels": [3, 5, 8]},
        "seed": 42,
    }
    b = {
        "seed": 42,
        "depth": {"levels": [3, 5, 8], "q": 1.23456744},
        "margin": 0.3,
    }
    assert registry.config_hash(a) == registry.config_hash(b)
    assert registry.config_hash(a) != registry.config_hash({**a, "seed": 7})


def test_record_trial_appends_one_valid_json_line_per_call(isolated_registry):
    first = registry.record_trial("exp-a", {"margin": 0.25}, {"wf_sum": 1.5})
    second = registry.record_trial(
        "exp-b",
        {"margin": 0.5},
        {"wf_sum": -2.0},
        notes="reverted",
        artifacts=["scratch/exp_b.csv"],
    )

    assert first == second == registry.TRIALS_PATH
    lines = registry.TRIALS_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    rows = [json.loads(line) for line in lines]
    assert [row["name"] for row in rows] == ["exp-a", "exp-b"]
    assert rows[1]["artifacts"] == ["scratch/exp_b.csv"]
    assert registry.trial_count() == 2

    md = registry.REGISTRY_MD_PATH.read_text(encoding="utf-8")
    assert md.startswith("# Trial registry (append-only)")
    assert md.count("| utc | name | config_hash | metrics | notes | artifacts |") == 1
    assert "exp-a" in md and "exp-b" in md


def test_expected_max_grows_with_n_trials():
    assert registry._expected_max(0) == 0.0
    assert registry._expected_max(1) < registry._expected_max(10)
    assert registry._expected_max(10) < registry._expected_max(100)


def test_deflated_ok_true_for_obviously_strong_metric(isolated_registry):
    registry.record_trial("strong", {}, {"wf_sum": 100.0})
    report = registry.multiple_comparison_report()

    assert report["n_trials"] == 1
    assert report["best_metric"] == 100.0
    assert report["deflated_ok"] is True


def test_deflated_ok_false_at_one_sigma_with_fifty_trials(isolated_registry):
    for index in range(50):
        registry.record_trial(f"trial-{index}", {"i": index}, {"wf_sum": 1.0})

    report = registry.multiple_comparison_report()

    assert report["n_trials"] == 50
    assert report["best_metric"] == 1.0
    assert 2.0 < report["expected_max_under_null"] < 2.6
    assert report["deflated_ok"] is False


def test_concurrent_appends_produce_100_valid_lines(isolated_registry):
    def worker(worker_id: int) -> None:
        for index in range(25):
            registry.record_trial(
                f"w{worker_id}-{index}", {"worker": worker_id}, {"wf_sum": float(index)}
            )

    threads = [threading.Thread(target=worker, args=(worker_id,)) for worker_id in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    lines = registry.TRIALS_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 100
    for line in lines:
        json.loads(line)
