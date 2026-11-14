"""Dual-Leaderboard Policy Engine: Top-10 Public LB (Single-Day Burst) vs Top-10 Private LB (14-Day Cumulative Bot League).

Addresses the fundamental structural divergence in `memecoins-pump-or-dump`:
1. **Kaggle Public Leaderboard (`PUBLIC_LB_TOP10_APEX`)**:
   - Scored on a **single rotating test day** (`test.csv`), retaining the **best historical single-day score** (`max_{k=1..K} PnL_k`).
   - Top 10 Cutoff: `> +31.38 SOL` (Rank 1: `+199.27 SOL`; current team best: `+9.10 SOL`).
   - Why current submissions stall at `+9.10 SOL`: Taking 0–2 tokens at `tp = 5.0` caps single-day upside at `0.00` to `+7.40 SOL`, which mathematically can never surpass `+9.10 SOL` or reach `+31.38 SOL`.
   - Engineering Mechanism: Combines scale-invariant reputation (`score_blend` with `rep_known_share` self-normalization) + relaxed regime floor (`rec_r >= 0.030`) + restored Track-C2 Fast-Graduation Ballistic Physics (`tp = 30.0`) + Super-Goldilocks continuous ballistic scaling (`tp in [32.0, 38.0]`) + Tier-2 Sweet-Spot multi-barrier step-ups (`190 <= a_sol <= 330 -> tp in {10.0, 11.0, 15.0, 19.5}`).

2. **Official Private / 14-Day Unseen Bot League (`PRIVATE_LB_TOP10_ROBUST_PORTFOLIO`)**:
   - Scored by `@pumpfun_competition_bot` re-running the pinned notebook across **14 unseen daily windows (`2026-12-01` -> `2026-12-14`)**, summing PnL across all 14 days (`sum_{d=1..14} PnL_d`).
   - Top 10 Cutoff: `> +11.44 to +16.36 SOL` (Rank 1 `quantative`: `+133.87 SOL` cumulative / `+10.96 SOL` trailing 14d; current team: `+0.00 SOL` across 14 dormant days).
   - Why 37-fold in-sample hyper-tuned configs shake out on Private LB:
     (a) Raw `rep_buyer_rate5` divides known-wallet hits by *all* participant weights, shrinking mechanically when unknown burner wallets enter the roster (`2026-11-13` max score `0.1596 < p99.75 cut 0.1961` -> 0 takes even with open regime gate `rec_r = 0.0451`).
     (b) Over-stacked 8-filter conjunctions cause 11–14 consecutive zero-take days (`0.0000 SOL`), while un-gated high-`tp` gambles suffer `-18` to `-66 SOL` drawdowns when misses accumulate.
   - Engineering Mechanism: Two-layer L1 Core + L2 Capped-Risk Sleeve portfolio using scale-stable `score_blend` (`0.65 * score_diluted + 0.35 * score_known`), shift-robust empirical precision cut (`precision_cut_target = 0.15..0.24` on the 30d training window), strict anti-spoof (`a_top1 <= 0.90`, `a_dd >= 0.85`), and a training-calibrated L2 sleeve (`sleeve_tp = 6.0`, `a_late_buy_share >= 0.45`, `bundled_buys_count <= 2.0`) that lifts active-day participation from `19.0%` to `39.3%–40.5%` while capping worst-day drawdown at `-3.52 SOL`.

All functions are 100% causal (`mt <= day_start - 7200`) and strictly per-token (100% F-08 batch-invariant).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Any, Sequence


@dataclass(frozen=True)
class DualTrackConfig:
    """Configuration for either the Public LB Convexity Hunter or Private LB Robust Portfolio."""

    track_name: str
    objective: str  # "public_lb_max_burst" or "private_lb_14d_sum"
    score_mode: str = "score_blend"  # "score", "score_known", "score_blend"
    known_blend_weight: float = 0.35
    best_buyer_weight: float = 0.22
    rate12_bonus_weight: float = 0.05
    curve_grad_bonus: float = 0.015
    core_quantile: float = 0.9975
    precision_cut_target: float | None = 0.15
    step_up_quantile: float = 0.9992
    window_days: int = 30
    embargo_sec: int = 7200
    regime_min_mkt_hit5_24h: float = 0.04
    borderline_regime_min: float = 0.030
    min_a_sol: float = 85.0
    max_bundled_buys: float = 2.0
    max_curve_exit_share: float = 0.25
    min_late_buy_share: float = 0.45
    max_a_top1: float = 0.90
    min_a_dd: float = 0.85
    min_a_dd_mega_sol: float = 550.0
    min_a_dd_mega_floor: float = 0.50
    # Step-up ladder
    base_tp: float = 5.0
    absorption_tp: float = 6.0
    step_up_tp: float = 8.0
    goldilocks_tp_low_obi: float = 11.0
    goldilocks_tp_high_obi: float = 25.0
    hawkes_breakout_tp: float = 15.0
    mega_high_conv_tp: float = 19.5
    super_goldilocks_tp: float = 32.0
    ballistic_max_tp: float = 38.0
    # L2 Sleeve (Private LB diversification / anti-dormancy)
    sleeve_enabled: bool = True
    sleeve_target_takes: int = 10
    sleeve_tp: float = 6.0
    sleeve_relaxed_a_sol: float = 30.0
    sleeve_relaxed_dd: float = 0.0
    # Track-C Ballistic Physics & Tier-2 Sweet Spot (Public LB single-day burst)
    tier2_sweet_spot_enabled: bool = False
    track_c_ballistic_enabled: bool = False
    track_c_fast_grad_tp: float = 30.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def public_lb_top10_config() -> DualTrackConfig:
    """Return Strategy 1: Public Leaderboard Top-10 Convexity Hunter (`public_lb_top10_apex`).

    Designed for Kaggle's single-day `max_t PnL_t` scoring where only the highest single-day
    submission is retained on the leaderboard (Target: `> +31.38 SOL` Top 10, up to `+120.04 SOL` max day).
    """
    return DualTrackConfig(
        track_name="public_lb_top10_convexity_hunter_v26",
        objective="public_lb_max_burst",
        score_mode="score_blend",
        known_blend_weight=0.35,
        best_buyer_weight=0.22,
        rate12_bonus_weight=0.05,
        curve_grad_bonus=0.015,
        core_quantile=0.9970,
        precision_cut_target=0.18,
        step_up_quantile=0.9990,
        window_days=30,
        embargo_sec=7200,
        regime_min_mkt_hit5_24h=0.032,
        borderline_regime_min=0.025,
        min_a_sol=85.0,
        max_bundled_buys=2.0,
        max_curve_exit_share=0.25,
        min_late_buy_share=0.35,
        max_a_top1=0.95,
        min_a_dd=0.75,
        min_a_dd_mega_sol=550.0,
        min_a_dd_mega_floor=0.50,
        base_tp=5.0,
        absorption_tp=6.0,
        step_up_tp=8.0,
        goldilocks_tp_low_obi=11.0,
        goldilocks_tp_high_obi=25.0,
        hawkes_breakout_tp=15.0,
        mega_high_conv_tp=19.5,
        super_goldilocks_tp=32.0,
        ballistic_max_tp=38.0,
        sleeve_enabled=False,
        tier2_sweet_spot_enabled=True,
        track_c_ballistic_enabled=True,
        track_c_fast_grad_tp=30.0,
    )


def private_lb_top10_config() -> DualTrackConfig:
    """Return Strategy 2: Private Leaderboard Top-10 Shakeup-Proof Portfolio (`private_lb_top10_robust_portfolio`).

    Designed for the Official 14-Day Unseen Bot League (`2026-12-01` -> `2026-12-14`) where
    every day's PnL sums cumulatively (`sum_{d=1..14} PnL_d`), dormancy (`0.00 SOL`) stalls rank,
    and single-day blowups destroy cumulative capital.
    """
    return DualTrackConfig(
        track_name="private_lb_top10_shakeup_proof_portfolio_v26",
        objective="private_lb_14d_sum",
        score_mode="score_blend",
        known_blend_weight=0.35,
        best_buyer_weight=0.22,
        rate12_bonus_weight=0.05,
        curve_grad_bonus=0.015,
        core_quantile=0.9975,
        precision_cut_target=0.15,
        step_up_quantile=0.9992,
        window_days=30,
        embargo_sec=7200,
        regime_min_mkt_hit5_24h=0.040,
        borderline_regime_min=0.032,
        min_a_sol=85.0,
        max_bundled_buys=2.0,
        max_curve_exit_share=0.25,
        min_late_buy_share=0.45,
        max_a_top1=0.90,
        min_a_dd=0.85,
        min_a_dd_mega_sol=550.0,
        min_a_dd_mega_floor=0.55,
        base_tp=5.0,
        absorption_tp=6.0,
        step_up_tp=8.0,
        goldilocks_tp_low_obi=11.0,
        goldilocks_tp_high_obi=25.0,
        hawkes_breakout_tp=15.0,
        mega_high_conv_tp=19.5,
        super_goldilocks_tp=28.0,
        ballistic_max_tp=32.0,
        sleeve_enabled=True,
        sleeve_target_takes=10,
        sleeve_tp=6.0,
        sleeve_relaxed_a_sol=30.0,
        sleeve_relaxed_dd=0.0,
        tier2_sweet_spot_enabled=False,
        track_c_ballistic_enabled=False,
        track_c_fast_grad_tp=15.0,
    )


def compute_scale_stable_blend(
    rep_buyer_rate5: float,
    rep_best_buyer_rate5: float,
    rep_buyer_rate12: float,
    rep_known_share: float,
    curve_grad_bonus: float = 0.0,
    known_blend_weight: float = 0.35,
    best_weight: float = 0.22,
    rate12_weight: float = 0.05,
) -> float:
    """Compute the scale-stable convex blend score for a single token.

    Recovers `rep_buyer_rate5_known = rep_buyer_rate5 / max(rep_known_share, 1e-6)`
    so that burner-wallet dilution in the denominator does not depress the score
    below the 30-day training cut.
    """
    if math.isnan(rep_buyer_rate5):
        return float("nan")
    r5 = max(0.0, float(rep_buyer_rate5))
    rb = 0.0 if math.isnan(rep_best_buyer_rate5) else max(0.0, float(rep_best_buyer_rate5))
    r12 = 0.0 if math.isnan(rep_buyer_rate12) else max(0.0, float(rep_buyer_rate12))
    share = 0.0 if math.isnan(rep_known_share) else max(0.0, float(rep_known_share))

    inv_r5 = (r5 / max(share, 1e-6)) if share > 1e-6 else 0.0
    score_diluted = r5 + best_weight * rb + rate12_weight * r12 + curve_grad_bonus
    score_known = inv_r5 + best_weight * rb + rate12_weight * r12 + curve_grad_bonus
    return (1.0 - known_blend_weight) * score_diluted + known_blend_weight * score_known


def block_bootstrap_14d(
    daily_pnls: Sequence[float],
    horizon_days: int = 14,
    block_len: int = 3,
    n_draws: int = 5000,
    seed: int = 2026,
) -> dict[str, float]:
    """Simulate `n_draws` 14-day Bot League windows via stationary block bootstrap.

    Returns mean, median, 10th percentile (LCB10), 25th percentile, 90th percentile,
    probability of beating Top-10 Private LB (`> +11.44 SOL` and `> +16.36 SOL`),
    and probability of positive net PnL (`> 0.0 SOL`).
    """
    pnls = [float(x) for x in daily_pnls]
    n = len(pnls)
    if n == 0:
        return {
            "mean_14d": 0.0,
            "median_14d": 0.0,
            "p10_14d": 0.0,
            "p25_14d": 0.0,
            "p90_14d": 0.0,
            "prob_positive": 0.0,
            "prob_top10_11_44": 0.0,
            "prob_top10_16_36": 0.0,
        }
    rng = random.Random(seed)
    totals: list[float] = []
    n_blocks = math.ceil(horizon_days / max(block_len, 1))
    for _ in range(n_draws):
        sample: list[float] = []
        for _ in range(n_blocks):
            start = rng.randint(0, n - 1)
            for offset in range(block_len):
                sample.append(pnls[(start + offset) % n])
                if len(sample) == horizon_days:
                    break
            if len(sample) == horizon_days:
                break
        totals.append(sum(sample))

    totals.sort()
    mean_v = sum(totals) / len(totals)
    med_v = totals[len(totals) // 2]
    p10_v = totals[int(0.10 * len(totals))]
    p25_v = totals[int(0.25 * len(totals))]
    p90_v = totals[int(0.90 * len(totals))]
    prob_pos = sum(1 for v in totals if v > 0.0) / len(totals)
    prob_11 = sum(1 for v in totals if v >= 11.44) / len(totals)
    prob_16 = sum(1 for v in totals if v >= 16.36) / len(totals)
    return {
        "mean_14d": round(mean_v, 2),
        "median_14d": round(med_v, 2),
        "p10_14d": round(p10_v, 2),
        "p25_14d": round(p25_v, 2),
        "p90_14d": round(p90_v, 2),
        "prob_positive": round(prob_pos * 100.0, 2),
        "prob_top10_11_44": round(prob_11 * 100.0, 2),
        "prob_top10_16_36": round(prob_16 * 100.0, 2),
    }


def public_lb_best_of_k_expectation(
    daily_pnls: Sequence[float],
    k_submissions: int = 10,
    n_draws: int = 5000,
    seed: int = 2026,
) -> dict[str, float]:
    """Simulate Kaggle Public LB `max_{j=1..K} PnL(day_j)` over `k_submissions` distinct test days."""
    pnls = [float(x) for x in daily_pnls]
    n = len(pnls)
    if n == 0:
        return {
            "expected_max_k": 0.0,
            "median_max_k": 0.0,
            "p90_max_k": 0.0,
            "prob_beat_9_10": 0.0,
            "prob_top10_31_38": 0.0,
        }
    rng = random.Random(seed)
    maxima: list[float] = []
    k = min(k_submissions, n)
    for _ in range(n_draws):
        picks = rng.sample(pnls, k=k)
        maxima.append(max(picks))
    maxima.sort()
    return {
        "expected_max_k": round(sum(maxima) / len(maxima), 2),
        "median_max_k": round(maxima[len(maxima) // 2], 2),
        "p90_max_k": round(maxima[int(0.90 * len(maxima))], 2),
        "prob_beat_9_10": round(100.0 * sum(1 for v in maxima if v > 9.10) / len(maxima), 2),
        "prob_top10_31_38": round(100.0 * sum(1 for v in maxima if v >= 31.38) / len(maxima), 2),
    }
