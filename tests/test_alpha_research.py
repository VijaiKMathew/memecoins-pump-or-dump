from __future__ import annotations

import numpy as np
import polars as pl

from qaggle.alpha_research import (
    ca_cfar_threshold,
    fit_level_calibrators,
    apply_research_overlay,
    fit_miss_recovery_critic,
    scrci_admit,
)

LEVELS = (5.0, 7.0, 10.0, 15.0, 20.0)


def test_ca_cfar_excludes_guard_cells_and_is_monotone_in_k():
    rng = np.random.default_rng(7)
    background = rng.normal(0.10, 0.01, 900)
    spikes = rng.normal(5.0, 0.5, 100)
    scores = np.concatenate([background, spikes])
    t0 = ca_cfar_threshold(scores, guard_frac=0.10, k=0.0)
    t1 = ca_cfar_threshold(scores, guard_frac=0.10, k=4.2)
    assert abs(t0 - background.mean()) < 0.01
    assert t1 > t0
    assert ca_cfar_threshold(np.array([])) == float("inf")


def test_scrci_admit_boundaries():
    assert scrci_admit([0.6, 0.6, 0.6], 100)[0] is True
    assert scrci_admit([0.6, -0.6, 0.6], 100, lam_seed=1.0)[0] is False
    assert scrci_admit([0.6, 0.6, 0.6], 3, min_analogues=15)[0] is False


def test_miss_recovery_critic_is_finite_and_bounded():
    n = 200
    frame = pl.DataFrame({
        "x": np.linspace(0.0, 1.0, n),
        "max_x": np.where(np.arange(n) < 120, 1.2, 10.0),
        "final_x": np.where(np.arange(n) < 120, 0.2, 10.0),
    })
    critic = fit_miss_recovery_critic(frame, ["x"], base_tp=5.0)
    pred = critic.predict(frame)
    assert pred.shape == (n,)
    assert np.isfinite(pred).all()
    assert (pred >= -1.0).all() and (pred <= 0.0).all()


def test_overlay_is_batch_invariant_and_never_downgrades():
    rng = np.random.default_rng(11)
    n = 300
    frame = pl.DataFrame({
        "x": rng.normal(0.0, 1.0, n),
        "y": rng.normal(0.0, 1.0, n),
        "curve_inventory_exit_share": rng.uniform(0, 0.3, n),
        "hawkes_obi_60s": rng.uniform(-0.5, 1.0, n),
        "max_x": np.where(rng.uniform(size=n) > 0.5, 10.0, 1.2),
        "final_x": np.where(rng.uniform(size=n) > 0.5, 10.0, 0.3),
        "mt": np.arange(n, dtype=np.int64) * 60,
    })
    model = fit_level_calibrators(frame, ["x", "y"], levels=LEVELS)
    base = np.where(rng.uniform(size=n) > 0.7, 5.0, 0.0)
    full = apply_research_overlay(base, frame, ["x", "y"], level_model=model, levels=LEVELS)
    keep = np.ones(n, dtype=bool)
    keep[5] = False
    partial = apply_research_overlay(
        base[keep], frame.filter(pl.Series(keep)), ["x", "y"],
        level_model=model, levels=LEVELS,
    )
    assert np.array_equal(full[keep], partial)
    assert (full >= base).all()
