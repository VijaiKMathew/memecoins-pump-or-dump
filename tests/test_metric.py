"""Smoke test for metric (pytest discovers tests/)."""

from __future__ import annotations

from qaggle.metric import pnl_single, selftest


def test_selftest():
    assert selftest()


def test_skip_is_zero():
    assert pnl_single(0, 100.0, 100.0) == 0.0
