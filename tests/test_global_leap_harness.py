"""Unit tests for the Global Leap & Basin Hopping Harness (`qaggle.harness.global_leap`),
Four-Role Agent Orchestration (`qaggle.agents`), and Neighborhood Search.
Compatible with both `uv run pytest` and `PYTHONPATH=src python3 tests/test_global_leap_harness.py`.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qaggle.agents import load_agents, role_command
from qaggle.harness.global_leap import (
    AlphaArm,
    ElasticityBandit,
    GlobalLeapOptimizer,
    ParetoArchive,
    PlateauDetector,
    PolicyCandidateState,
    generate_policy_neighborhood,
)
from qaggle.policy import ReputationPolicyConfig


def test_elasticity_bandit_warms_up_and_prioritizes_high_headroom() -> None:
    bandit = ElasticityBandit()
    pulled = []
    for r in range(1, 6):
        arm = bandit.select_arm(total_rounds=r)
        pulled.append(arm)
        bandit.update(arm, reward=1.0)
    assert set(pulled) == set(AlphaArm)

    e_step = bandit.compute_elasticity(AlphaArm.MULTI_BARRIER_STEPUP)
    e_bundle = bandit.compute_elasticity(AlphaArm.SYBIL_BUNDLE_GATE)
    assert e_step > e_bundle > 0.0


def test_plateau_detector_triggers_and_resets() -> None:
    detector = PlateauDetector(window_size=2, min_delta_pnl=0.50)
    arm = AlphaArm.SYBIL_BUNDLE_GATE
    assert not detector.record_score(arm, 26.56)
    assert not detector.record_score(arm, 26.60)
    assert detector.record_score(arm, 26.70)
    assert detector.is_plateaued(arm)

    detector.reset_arm(arm)
    assert not detector.is_plateaued(arm)


def test_pareto_archive_dominance_and_consensus_synthesis() -> None:
    pareto = ParetoArchive()
    base = PolicyCandidateState(
        arm=AlphaArm.REPUTATION_BREADTH,
        name="exp011_base",
        config=ReputationPolicyConfig(),
        score_expr="rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5",
        cv_pnl=26.56,
        oos_pnl=32.86,
        ex_best1=9.60,
        oos_ex_best1=15.90,
        precision=23.6,
        worst_day=-8.00,
        passed_gates=True,
    )
    leap = PolicyCandidateState(
        arm=AlphaArm.MULTI_BARRIER_STEPUP,
        name="conjunctive_leap",
        config=ReputationPolicyConfig(max_bundled_buys=2.0, step_up_tp=7.0),
        score_expr="rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5 + 0.015 * rep_known_share",
        cv_pnl=34.46,
        oos_pnl=34.86,
        ex_best1=17.50,
        oos_ex_best1=17.90,
        precision=26.9,
        worst_day=-2.00,
        passed_gates=True,
        is_leap=True,
    )
    assert pareto.add(base)
    assert pareto.add(leap)
    assert len(pareto.archive) == 1
    assert pareto.get_best() == leap

    high_prec = PolicyCandidateState(
        arm=AlphaArm.SYBIL_BUNDLE_GATE,
        name="high_prec_bundle",
        config=ReputationPolicyConfig(max_bundled_buys=2.0),
        score_expr="rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5",
        cv_pnl=32.46,
        oos_pnl=32.46,
        ex_best1=15.50,
        oos_ex_best1=15.50,
        precision=28.0,
        worst_day=-2.00,
        passed_gates=True,
    )
    assert pareto.add(high_prec)
    assert len(pareto.archive) == 2
    consensus = pareto.synthesize_consensus_expression(top_k=2)
    assert "0.706" in consensus or "*" in consensus


def test_global_leap_optimizer_structural_kicks_and_neighborhood() -> None:
    opt = GlobalLeapOptimizer(baseline_pnl=26.06, leap_delta=2.0)
    seed_cfg = ReputationPolicyConfig(
        best_buyer_weight=0.22,
        max_bundled_buys=2.0,
        min_mkt_hit5_24h=0.04,
    )
    neighbors = generate_policy_neighborhood(seed_cfg, radius=1)
    assert len(neighbors) >= 9
    assert neighbors[0] == seed_cfg

    root = PolicyCandidateState(
        arm=AlphaArm.REPUTATION_BREADTH,
        name="root",
        config=seed_cfg,
    )
    kicked_signatures = set()
    for arm in AlphaArm:
        kicked = opt.apply_structural_kick(root, target_arm=arm)
        assert kicked.arm == arm
        assert kicked.metadata.get("kicked") is True
        assert kicked.config.max_bundled_buys == 2.0
        assert kicked.config.min_mkt_hit5_24h == 0.04
        sig = (
            kicked.config.step_up_tp,
            kicked.config.max_curve_exit_share,
            kicked.config.min_late_buy_share,
            kicked.score_expr,
        )
        kicked_signatures.add(sig)
    # F-29 regression guard: all 5 AlphaArm kicks must produce 5 distinct basin states
    assert len(kicked_signatures) == len(AlphaArm)


def test_load_agents_and_role_commands() -> None:
    session, roles = load_agents()
    assert session == "memecoins"
    assert set(roles) == {"scout", "engineer", "falsifier", "assembler"}
    cmd = role_command("falsifier")
    assert cmd[-2:] == ["--role", "falsifier"]
    try:
        role_command("nonexistent_role")
        raise AssertionError("Expected ValueError for nonexistent_role")
    except ValueError:
        pass


class TestGlobalLeapHarness(unittest.TestCase):
    def test_all(self) -> None:
        test_elasticity_bandit_warms_up_and_prioritizes_high_headroom()
        test_plateau_detector_triggers_and_resets()
        test_pareto_archive_dominance_and_consensus_synthesis()
        test_global_leap_optimizer_structural_kicks_and_neighborhood()
        test_load_agents_and_role_commands()


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_dedupe_candidates_collapses_identical_arm_outputs() -> None:
    from tools.harness.run_global_leap_harness import dedupe_candidates

    cfg = ReputationPolicyConfig(max_bundled_buys=2.0, step_up_tp=7.0)
    expr = "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5"
    first = PolicyCandidateState(arm=AlphaArm.REPUTATION_BREADTH, name="a", config=cfg, score_expr=expr, cv_pnl=30.0)
    dup = PolicyCandidateState(arm=AlphaArm.SYBIL_BUNDLE_GATE, name="b", config=cfg, score_expr=expr, cv_pnl=31.0)
    other = PolicyCandidateState(arm=AlphaArm.REGIME_ADAPTIVE, name="c", config=cfg, score_expr=expr, cv_pnl=29.0)
    distinct = PolicyCandidateState(
        arm=AlphaArm.REPUTATION_BREADTH,
        name="d",
        config=ReputationPolicyConfig(),
        score_expr="rep_buyer_rate5",
        cv_pnl=20.0,
    )
    out = dedupe_candidates([first, dup, other, distinct])
    assert len(out) == 2
    collapsed = [s for s in out if s.score_expr == expr]
    assert len(collapsed) == 1
    assert collapsed[0].name == "b"  # highest utility survives
