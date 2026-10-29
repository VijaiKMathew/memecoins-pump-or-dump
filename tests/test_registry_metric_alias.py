"""Tests that ``cv_pnl`` is an alias of ``wf_sum`` in the registry report."""

from __future__ import annotations

from qaggle import registry


def test_best_metric_recognizes_cv_pnl_alias(monkeypatch):
    trials = [
        {"metrics": {"wf_sum": 10.0}},
        {"metrics": {"cv_pnl": 34.36}},
        {"metrics": {"other": 5.0}},
    ]
    monkeypatch.setattr(registry, "_read_trials", lambda: trials)

    report = registry.multiple_comparison_report()

    assert report["n_trials"] == 3
    assert report["best_metric"] == 34.36


def test_best_metric_does_not_double_count_both_aliases(monkeypatch):
    trials = [
        {"metrics": {"wf_sum": 10.0, "cv_pnl": 8.0}},
        {"metrics": {"cv_pnl": 12.0, "wf_sum": 11.0}},
    ]
    monkeypatch.setattr(registry, "_read_trials", lambda: trials)

    report = registry.multiple_comparison_report()

    assert report["n_trials"] == 2
    assert report["best_metric"] == 12.0
