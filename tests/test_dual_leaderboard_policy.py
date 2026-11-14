"""Unit tests for dual_leaderboard_policy (Public LB Top-10 vs Private LB Top-10)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qaggle.dual_leaderboard_policy import (
    block_bootstrap_14d,
    compute_scale_stable_blend,
    private_lb_top10_config,
    public_lb_best_of_k_expectation,
    public_lb_top10_config,
)


class TestDualLeaderboardPolicy(unittest.TestCase):
    def test_configs_are_distinct_and_targeted(self) -> None:
        pub = public_lb_top10_config()
        priv = private_lb_top10_config()
        self.assertEqual(pub.objective, "public_lb_max_burst")
        self.assertEqual(priv.objective, "private_lb_14d_sum")
        self.assertTrue(pub.track_c_ballistic_enabled)
        self.assertTrue(pub.tier2_sweet_spot_enabled)
        self.assertFalse(priv.track_c_ballistic_enabled)
        self.assertTrue(priv.sleeve_enabled)
        self.assertGreaterEqual(priv.min_a_dd, 0.85)
        self.assertLessEqual(priv.max_a_top1, 0.90)

    def test_scale_stable_blend_survives_burner_dilution(self) -> None:
        # Undiluted token: r5 = 0.20, known_share = 0.50 -> inv = 0.40
        s_undiluted = compute_scale_stable_blend(
            rep_buyer_rate5=0.20,
            rep_best_buyer_rate5=0.30,
            rep_buyer_rate12=0.05,
            rep_known_share=0.50,
            known_blend_weight=1.0,
        )
        # Diluted token (twice as many unknown wallets): r5 = 0.10, known_share = 0.25 -> inv = 0.40
        s_diluted = compute_scale_stable_blend(
            rep_buyer_rate5=0.10,
            rep_best_buyer_rate5=0.30,
            rep_buyer_rate12=0.05,
            rep_known_share=0.25,
            known_blend_weight=1.0,
        )
        self.assertAlmostEqual(s_undiluted, s_diluted, places=7)

    def test_scale_stable_blend_preserves_nan_when_no_reputation(self) -> None:
        val = compute_scale_stable_blend(
            rep_buyer_rate5=float("nan"),
            rep_best_buyer_rate5=0.0,
            rep_buyer_rate12=0.0,
            rep_known_share=0.0,
        )
        self.assertTrue(math.isnan(val))

    def test_block_bootstrap_and_best_of_k_metrics(self) -> None:
        daily = [0.0, 3.7, -1.0, 14.2, 0.0, -2.0, 8.7, 1.7, 0.0, 22.5, -1.0, 4.7, 0.0, 6.4]
        boot = block_bootstrap_14d(daily, horizon_days=14, block_len=3, n_draws=500, seed=42)
        self.assertGreater(boot["mean_14d"], 20.0)
        self.assertGreater(boot["prob_top10_11_44"], 80.0)

        pub_sim = public_lb_best_of_k_expectation(daily, k_submissions=5, n_draws=500, seed=42)
        self.assertGreater(pub_sim["expected_max_k"], 10.0)
        self.assertGreater(pub_sim["prob_beat_9_10"], 50.0)


def test_pytest_entry() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestDualLeaderboardPolicy)
    res = unittest.TextTestRunner().run(suite)
    assert res.wasSuccessful()


if __name__ == "__main__":
    unittest.main()
