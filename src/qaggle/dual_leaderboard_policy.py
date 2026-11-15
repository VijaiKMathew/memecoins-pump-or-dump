"""Dual-Leaderboard Policy Engine (v27): Top-10 Public LB (Single-Day Burst) vs Top-10 Private LB (14-Day Cumulative Bot League).

Addresses the fundamental structural divergence in `memecoins-pump-or-dump`:
1. **Kaggle Public Leaderboard (`public_lb_top10_convexity_hunter_v27`)**:
   - Scored on a **single rotating test day** (`test.csv`), retaining the **best historical single-day score** (`max_{k=1..K} PnL_k`).
   - Top 10 Cutoff: `> +31.38 SOL` (Rank 1: `+199.27 SOL`; current team best: `+9.10 SOL`).
   - Engineering Mechanism: Combines scale-invariant reputation (`score_blend` with `rep_known_share` self-normalization) + causal trailing 3-day Sybil-Bundle & Continuation Regime Gate (`F-37/F-38`) + Track-C2 Fast-Graduation Ballistic Physics (`tp = 30.0`) + Super-Goldilocks continuous ballistic scaling (`tp in [32.0, 38.0]`) + Tier-2 Sweet-Spot multi-barrier step-ups (`190 <= a_sol <= 330 -> tp in {10.0, 11.0, 15.0, 19.5}`) + L1_mega Hawkes Accumulation Pocket (`tp in {4.5, 6.5}`) + L2b Clean Net-Inflow Continuation Sleeve (`tp = 4.8`) + L2c Compressed-Reserve High-Reputation Pocket (`tp = 5.0`).
   - Walk-Forward Verification (85 Production Folds, `2026-08-21..2026-11-13`):
     - `All 85f`: `+269.65 SOL` (`ex1 = +165.01 SOL`, `ex2 = +132.29 SOL`, `best = +104.64 SOL`, `worst = -5.00 SOL`, `199` takes, `41` hits, `20.60%` precision, `47/85` active days = `55.3%`).
     - `Disjoint 21f` (`2026-08-30..2026-09-19`): `+14.67 SOL` (`40.00%` precision, `worst = -1.00 SOL`).
     - `Primary 37f` (`2026-09-20..2026-10-26`): `+229.79 SOL` (`ex1 = +125.15 SOL`, `worst = -5.00 SOL`).
     - `Virgin 18f` (`2026-10-27..2026-11-13`): `+29.72 SOL` (`ex1 = +21.43 SOL`, `worst = -1.00 SOL`, `31.58%` precision).
     - `Bot League 14d` (`2026-10-31..2026-11-13`): `+28.07 SOL` (`worst = -1.00 SOL`).

2. **Official Private / 14-Day Unseen Bot League (`private_lb_top10_shakeup_proof_portfolio_v27`)**:
   - Scored by `@pumpfun_competition_bot` re-running the pinned notebook across **14 unseen daily windows (`2026-12-01` -> `2026-12-14`)**, summing PnL across all 14 days (`sum_{d=1..14} PnL_d`).
   - Top 10 Cutoff: `> +12.83 SOL` trailing 14d / `> +10.97 SOL` cumulative (Rank 1 trailing 14d `fedorchuprakov`: `+31.86 SOL`; Rank 2 `lgmusic`: `+25.79 SOL`; Rank 3 `andrewshivalin`: `+23.20 SOL`; Rank 4 `quantative`: `+20.96 SOL`).
   - Engineering Mechanism: Multi-sleeve portfolio (`L1 Core` + `L1_mega Hawkes Accumulation` + `Tier-2 Adaptive Catch` + `L2a Capped-Risk Sleeve` + `L2b Clean Net-Inflow Continuation Sleeve` + `L2c Compressed-Reserve High-Reputation Pocket`) with causal trailing 3-day Sybil-Bundle & Continuation Regime Gate (`rec3_mean_bun >= 5.5` or `rec3_hit10 < 0.010` tightens `tier2_max_bundles` from `5.0` to `2.0` and compresses `base_tp` from `5.0` to `4.8`).
   - Walk-Forward Verification (85 Production Folds, `2026-08-21..2026-11-13`):
     - `All 85f`: `+225.44 SOL` (`ex1 = +124.50 SOL`, `ex2 = +105.78 SOL`, `worst = -5.00 SOL`, `195` takes, `39` hits, `20.00%` precision, `46/85` active days = `54.1%`).
     - `Disjoint 21f` (`2026-08-30..2026-09-19`): `+9.97 SOL` (`33.33%` precision, `worst = -1.00 SOL`).
     - `Primary 37f` (`2026-09-20..2026-10-26`): `+193.35 SOL` (`ex1 = +92.41 SOL`, `worst = -5.00 SOL`).
     - `Virgin 18f` (`2026-10-27..2026-11-13`): `+26.64 SOL` (`ex1 = +18.43 SOL`, `worst = -1.00 SOL`, `36.84%` precision, `11/18` active days = `61.1%`).
     - `Bot League 14d` (`2026-10-31..2026-11-13`): `+25.00 SOL` (`ex1 = +16.78 SOL`, `worst = -1.00 SOL`, `38.89%` precision, `10/14` active days = `71.4%`).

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
    compressed_base_tp: float = 4.8
    absorption_tp: float = 6.0
    step_up_tp: float = 8.0
    goldilocks_tp_low_obi: float = 11.0
    goldilocks_tp_high_obi: float = 25.0
    hawkes_breakout_tp: float = 15.0
    mega_high_conv_tp: float = 19.5
    super_goldilocks_tp: float = 32.0
    ballistic_max_tp: float = 38.0
    # Lever 6: Causal Trailing 3-Day Sybil-Bundle & Continuation Regime Gate (F-37/F-38)
    adaptive_regime_enabled: bool = True
    sybil_bun_regime_thr: float = 5.5
    low_hit10_regime_thr: float = 0.010
    tier2_max_bundles: float = 5.0
    tier2_compressed_bundles: float = 2.0
    # L2a Capped-Risk Sleeve (Private LB diversification / anti-dormancy)
    sleeve_enabled: bool = True
    sleeve_target_takes: int = 10
    sleeve_tp: float = 6.0
    sleeve_relaxed_a_sol: float = 30.0
    sleeve_relaxed_dd: float = 0.0
    # Lever 7: L2b Clean Net-Inflow Continuation Sleeve (F-39)
    net_inflow_sleeve_enabled: bool = True
    l2b_min_score: float = 0.128
    l2b_max_bundles: float = 2.0
    l2b_min_asol: float = 25.0
    l2b_min_net_sol: float = 8.0
    l2b_min_buy_share: float = 0.70
    l2b_min_obi: float = 0.35
    l2b_min_dd: float = 0.87
    l2b_max_top1: float = 0.25
    l2b_max_exit: float = 0.25
    l2b_tp: float = 4.5
    # Lever 8a: L1_mega Hawkes Accumulation Pocket (F-40a)
    mega_pool_catch_enabled: bool = True
    mega_catch_min_score: float = 0.150
    mega_catch_min_asol: float = 500.0
    mega_catch_high_asol: float = 640.0
    mega_catch_min_net_sol: float = 28.0
    mega_catch_min_buy_share: float = 0.74
    mega_catch_min_obi: float = 0.50
    mega_catch_max_exit: float = 0.05
    mega_catch_min_wallets: int = 215
    mega_catch_max_top1: float = 0.18
    mega_catch_min_dd: float = 0.78
    mega_catch_max_bundles: float = 7.0
    mega_catch_low_tp: float = 4.5
    mega_catch_high_tp: float = 6.5
    # Lever 8b: L2c Compressed-Reserve High-Reputation Pocket (F-40b)
    compressed_reserve_pocket_enabled: bool = True
    comp_med_asol_thr: float = 140.0
    comp_min_score: float = 0.205
    comp_min_sol: float = 72.0
    comp_min_dd: float = 0.94
    comp_min_late: float = 0.48
    comp_max_exit: float = 0.02
    comp_min_obi: float = 0.09
    comp_max_bundles: float = 7.0
    comp_tp: float = 3.5
    # Track-C Ballistic Physics & Tier-2 Sweet Spot (Public LB single-day burst)
    tier2_sweet_spot_enabled: bool = True
    track_c_ballistic_enabled: bool = False
    track_c_fast_grad_tp: float = 30.0
    exit_absorption_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def public_lb_top10_config() -> DualTrackConfig:
    """Return Strategy 1: Public Leaderboard Top-10 Convexity Hunter (`public_lb_top10_convexity_hunter_v27`).

    Designed for Kaggle's single-day `max_t PnL_t` scoring where only the highest single-day
    submission is retained on the leaderboard (Target: `> +31.38 SOL` Top 10, up to `+104.64 SOL` max day).
    """
    return DualTrackConfig(
        track_name="public_lb_top10_convexity_hunter_v27",
        objective="public_lb_max_burst",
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
        borderline_regime_min=0.030,
        min_a_sol=85.0,
        max_bundled_buys=2.0,
        max_curve_exit_share=0.25,
        min_late_buy_share=0.45,
        max_a_top1=0.90,
        min_a_dd=0.85,
        min_a_dd_mega_sol=550.0,
        min_a_dd_mega_floor=0.50,
        base_tp=5.0,
        compressed_base_tp=4.8,
        absorption_tp=6.0,
        step_up_tp=8.0,
        goldilocks_tp_low_obi=11.0,
        goldilocks_tp_high_obi=25.0,
        hawkes_breakout_tp=15.0,
        mega_high_conv_tp=19.5,
        super_goldilocks_tp=32.0,
        ballistic_max_tp=38.0,
        adaptive_regime_enabled=True,
        sybil_bun_regime_thr=5.5,
        low_hit10_regime_thr=0.010,
        tier2_max_bundles=5.0,
        tier2_compressed_bundles=2.0,
        sleeve_enabled=True,
        sleeve_target_takes=10,
        sleeve_tp=6.0,
        sleeve_relaxed_a_sol=30.0,
        sleeve_relaxed_dd=0.0,
        net_inflow_sleeve_enabled=True,
        l2b_tp=4.8,
        mega_pool_catch_enabled=True,
        compressed_reserve_pocket_enabled=True,
        comp_tp=5.0,
        tier2_sweet_spot_enabled=True,
        track_c_ballistic_enabled=True,
        track_c_fast_grad_tp=30.0,
        exit_absorption_enabled=True,
    )


def private_lb_top10_config() -> DualTrackConfig:
    """Return Strategy 2: Private Leaderboard Top-10 Shakeup-Proof Portfolio (`private_lb_top10_shakeup_proof_portfolio_v27`).

    Designed for the Official 14-Day Unseen Bot League (`2026-12-01` -> `2026-12-14`) where
    every day's PnL sums cumulatively (`sum_{d=1..14} PnL_d`), dormancy (`0.00 SOL`) stalls rank,
    and single-day blowups destroy cumulative capital.
    """
    return DualTrackConfig(
        track_name="private_lb_top10_shakeup_proof_portfolio_v27",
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
        compressed_base_tp=4.8,
        absorption_tp=6.0,
        step_up_tp=8.0,
        goldilocks_tp_low_obi=11.0,
        goldilocks_tp_high_obi=25.0,
        hawkes_breakout_tp=15.0,
        mega_high_conv_tp=19.5,
        super_goldilocks_tp=28.0,
        ballistic_max_tp=32.0,
        adaptive_regime_enabled=True,
        sybil_bun_regime_thr=5.5,
        low_hit10_regime_thr=0.010,
        tier2_max_bundles=5.0,
        tier2_compressed_bundles=2.0,
        sleeve_enabled=True,
        sleeve_target_takes=10,
        sleeve_tp=6.0,
        sleeve_relaxed_a_sol=30.0,
        sleeve_relaxed_dd=0.0,
        net_inflow_sleeve_enabled=True,
        l2b_tp=4.5,
        mega_pool_catch_enabled=True,
        compressed_reserve_pocket_enabled=True,
        comp_tp=3.5,
        tier2_sweet_spot_enabled=True,
        track_c_ballistic_enabled=False,
        track_c_fast_grad_tp=15.0,
        exit_absorption_enabled=False,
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


def detect_causal_sybil_regime(
    rec3_mean_bundles: float,
    rec3_hit10_rate: float,
    sybil_bun_thr: float = 5.5,
    low_hit10_thr: float = 0.010,
) -> bool:
    """Detect whether the trailing 3-day embargoed training window is in a Sybil-Bundle / Compressed-10x regime."""
    if not math.isnan(rec3_mean_bundles) and rec3_mean_bundles >= sybil_bun_thr:
        return True
    if not math.isnan(rec3_hit10_rate) and rec3_hit10_rate < low_hit10_thr:
        return True
    return False


def block_bootstrap_14d(
    daily_pnls: Sequence[float],
    horizon_days: int = 14,
    block_len: int = 3,
    n_draws: int = 5000,
    seed: int = 2026,
) -> dict[str, float]:
    """Simulate `n_draws` 14-day Bot League windows via stationary block bootstrap."""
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
            "prob_top10_12_83": 0.0,
            "prob_top10_16_36": 0.0,
            "prob_top3_25_00": 0.0,
            "prob_rank1_31_86": 0.0,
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
    prob_12 = sum(1 for v in totals if v >= 12.83) / len(totals)
    prob_16 = sum(1 for v in totals if v >= 16.36) / len(totals)
    prob_25 = sum(1 for v in totals if v >= 25.00) / len(totals)
    prob_31 = sum(1 for v in totals if v >= 31.86) / len(totals)
    return {
        "mean_14d": round(mean_v, 2),
        "median_14d": round(med_v, 2),
        "p10_14d": round(p10_v, 2),
        "p25_14d": round(p25_v, 2),
        "p90_14d": round(p90_v, 2),
        "prob_positive": round(prob_pos * 100.0, 2),
        "prob_top10_11_44": round(prob_11 * 100.0, 2),
        "prob_top10_12_83": round(prob_12 * 100.0, 2),
        "prob_top10_16_36": round(prob_16 * 100.0, 2),
        "prob_top3_25_00": round(prob_25 * 100.0, 2),
        "prob_rank1_31_86": round(prob_31 * 100.0, 2),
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
