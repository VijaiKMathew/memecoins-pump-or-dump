"""Unified causal reputation policy & multi-barrier step-up engine.

Centralizes the champion early-buyer reputation policy (`EXP-018` through `EXP-029`)
so that `notebooks/kernels/reputation_policy.py`, `tools/eval/wf_repcut.py`,
`tools/harness/run_global_leap_harness.py`, and `tools/checks/two_window_gate.py`
share one single, audited implementation.

Invariants enforced:
1. One token, one decision: every token is scored solely from its own snapshot/roster
   and strictly resolved past history (`mt_past <= day_start - 7200`).
2. Thresholds (`thr_base`, `thr_step_up`) are derived strictly from the trailing
   training window (`[day_start - window_days*86400, day_start - 7200]`), never
   from evaluation-day or test-day distributions.
3. Causal Global-Optima enhancements (`EXP-029` 5-Lever Rank-1 Apex):
   - Lever 1 (Super-Goldilocks Ballistic Apex & Multi-Barrier Continuation):
     Steps up `tp` to `32.0..38.0` on Super-Goldilocks setups, `19.5` on Mega-Pool
     high-conviction continuations (`a_sol >= 700, a_wallets >= 180, obi >= 0.55`),
     `6.0` on Burry/Munger Exit-Absorption whale runners (`0.25 < exit <= 0.40,
     a_sol >= 700, a_dd >= 0.97`), and `10.0 / 11.0 / 15.0 / 19.5` on Tier-2
     Constant-Product Sweet-Spot (`190 <= a_sol <= 330 SOL`) runners.
   - Lever 2 (Full-Breadth Participant Roster + `sqrt(sol)` Weighting):
     `TOP_AMM_BUYERS = 32`, `TOP_CURVE_WALLETS = 15`, `ROSTER_HISTORY_DAYS = 60`
     with `sqrt(w)` weighting and `+0.015` Curve Fast-Graduation Bonus.
   - Lever 3 (Track-C Zero-Reputation Pure Ballistic Physics Catch):
     Dual per-token disjunctive catch: (C1) Crowd-Breadth zero-bundle breakout
     (`a_wallets >= 140, a_top1 <= 0.08, obi >= 0.30, a_dd >= 0.96 -> tp = 5.0/12.0`)
     and (C2) Fast-Graduation Bonding-Curve ballistic breakout (`60 <= c_duration <= 300,
     c_wallets >= 100, c_top1_share <= 0.10, obi >= 0.68, a_dd >= 0.96 -> tp = 30.0`).
   - Lever 4 (Adversarial Net-Hold Anti-Sniper & Balanced-Flow Veto, Luo et al. WWW '26):
     `net_hold_ratio >= 0.70` in `build_roster()` + global anti-spoof guard
     (`a_top1 <= 0.98`, `0.0 <= hawkes_obi_60s <= 0.95`, mega-pool `a_dd >= 0.50`) +
     Tier-2 balanced two-way flow filter (`0.125 <= score <= 0.215`, `180 <= a_sol <= 550`,
     `a_wallets >= 135`, `a_dd >= 0.765`, `0.0 <= obi <= 0.25`, `0.565 <= a_buy_share <= 0.665`).
   - Lever 5 (1-Hop Burner Co-Buy Graph Propagation, Losavio et al. 2026):
     Propagates Empirical-Bayes shrunk reputation (`BURNER_SHRINKAGE_N = 5.0`) from
     warm known wallets (`hist_n >= 3`) to fresh co-buying burner wallets (`hist_n < 3`).
"""

from __future__ import annotations

from dataclasses import dataclass

try:
    import numpy as np
    import pandas as pd
    import polars as pl
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    pd = None  # type: ignore[assignment]
    pl = None  # type: ignore[assignment]

from qaggle.metric import pnl_vectorized

try:
    from qaggle.reputation import DAY_EMBARGO_S, DAY_S, regime_conditioned_threshold
except ImportError:  # pragma: no cover
    DAY_EMBARGO_S = 7200
    DAY_S = 86400
    regime_conditioned_threshold = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ReputationPolicyConfig:
    """Configuration for the causal early-buyer reputation policy."""

    base_tp: float = 5.0
    score_quantile: float = 0.998
    best_buyer_weight: float = 0.2
    amm_buyer_weight: float = 0.0
    rate12_bonus_weight: float = 0.0
    train_window_days: int = 30
    embargo_sec: int = DAY_EMBARGO_S
    max_bundled_buys: float | None = None
    min_mkt_hit5_24h: float | None = None
    max_curve_exit_share: float | None = None
    min_a_sol: float = 0.0
    min_late_buy_share: float = 0.0
    regime_adaptive: bool = False
    step_up_tp: float | None = None
    step_up_quantile: float = 0.999
    min_step_up_sol: float = 150.0
    step_up_max_curve_exit_share: float | None = None
    exit_absorption_enabled: bool = False
    exit_absorption_max_exit: float = 0.40
    exit_absorption_min_sol: float = 700.0
    exit_absorption_min_dd: float = 0.97
    exit_absorption_tp: float = 6.0
    goldilocks_max_sol: float | None = None
    goldilocks_tp_low_obi: float | None = None
    goldilocks_tp_high_obi: float | None = 25.0
    goldilocks_obi_cut: float = 0.55
    hawkes_breakout_tp: float | None = None
    hawkes_breakout_min_obi: float = 0.75
    hawkes_breakout_min_wallets: int = 120
    hawkes_breakout_max_exit: float = 0.05
    adaptive_catch_enabled: bool = False
    adaptive_catch_min_score: float = 0.125
    adaptive_catch_max_score: float = 0.215
    adaptive_catch_min_sol: float = 180.0
    adaptive_catch_max_sol: float = 550.0
    adaptive_catch_max_bundles: float = 5.0
    adaptive_catch_max_exit: float = 0.05
    adaptive_catch_deep_score: float = 0.100
    adaptive_catch_deep_sol: float = 250.0
    adaptive_catch_deep_late_buy: float = 0.60
    adaptive_catch_step_up_tp: float | None = None
    adaptive_catch_step_up_min_obi: float = 0.70
    adaptive_catch_step_up_min_wallets: int = 120
    adaptive_catch_step_up_min_dd: float = 0.95
    # EXP-026 Quantum-Leap Multipliers (Super-Goldilocks tp=32, Curve Grad Bonus, Track-C Physics, Continuous Ballistic TP)
    super_goldilocks_tp: float | None = None
    super_goldilocks_min_score_offset: float = 0.02
    super_goldilocks_quantile: float = 0.9996
    super_goldilocks_min_sol: float = 200.0
    super_goldilocks_max_sol: float = 420.0
    super_goldilocks_min_obi: float = 0.72
    super_goldilocks_min_wallets: int = 110
    super_goldilocks_max_exit: float = 0.05
    super_goldilocks_max_tp: float = 38.0
    goldilocks_continuous_max_tp: float = 28.0
    curve_grad_bonus: float = 0.0
    curve_grad_min_duration: float = 60.0
    curve_grad_max_duration: float = 300.0
    curve_grad_min_dur: float = 60.0
    curve_grad_max_dur: float = 300.0
    curve_grad_min_wallets: int = 100
    curve_grad_max_top1_share: float = 0.15
    curve_grad_max_top1: float = 0.15
    continuous_ballistic_enabled: bool = False
    ballistic_kappa: float = 1.35
    ballistic_max_tp: float = 38.0
    track_c_physics_enabled: bool = False
    track_c_min_mkt_rate: float = 0.05
    track_c_min_sol: float = 200.0
    track_c_max_sol: float = 500.0
    track_c_min_wallets: int = 140
    track_c_max_top1: float = 0.08
    track_c_max_exit: float = 0.03
    track_c_min_late_buy: float = 0.60
    track_c_min_obi: float = 0.78
    track_c_min_dd: float = 0.96
    track_c_min_ballistic_5x: float = 0.80
    track_c_fast_grad_min_wallets: int = 110
    track_c_fast_grad_min_dd: float = 0.90
    track_c_fast_grad_min_dur: float = 60.0
    track_c_fast_grad_max_dur: float = 180.0
    track_c_fast_grad_max_top1: float = 0.10
    track_c_tp_base: float = 8.0
    track_c_tp_high: float = 12.0
    track_c_tp_high_obi: float = 12.0
    # Lever 1: Borderline regime high-conviction Super-Goldilocks bypass (0.03 <= rec_r < min_mkt_hit5_24h)
    borderline_regime_bypass_enabled: bool = False
    borderline_min_mkt_rate: float = 0.03
    borderline_bypass_tp: float = 5.0
    # Pillar 2 (Luo WWW '26 anti-exhaustion): global first-60s drawdown floor applied to
    # base candidates and the Tier-2 adaptive catch.
    min_a_dd: float | None = None
    min_a_dd_mega_sol: float | None = 550.0
    min_a_dd_mega_floor: float = 0.50

    # EXP-029 Rank-1 Apex 5-Lever Enhancements (+289.81 SOL 37f CV / +11.10 SOL 21f Disjoint OOS / +300.91 SOL 58f Total)
    rank1_apex_enabled: bool = False
    max_a_top1: float = 0.98
    min_hawkes_obi: float = 0.0
    max_hawkes_obi: float = 0.95
    mega_high_conv_tp: float = 19.5
    mega_high_conv_min_sol: float = 700.0
    mega_high_conv_min_wallets: int = 180
    mega_high_conv_min_obi: float = 0.55
    super_goldilocks_apex_max_sol: float = 430.0
    super_goldilocks_apex_min_obi: float = 0.57
    super_goldilocks_apex_min_wallets: int = 130
    super_goldilocks_apex_max_dd: float = 0.995
    adaptive_catch_min_wallets: int = 135
    adaptive_catch_min_dd: float = 0.765
    adaptive_catch_max_obi: float = 0.25
    adaptive_catch_min_buy_share: float = 0.565
    adaptive_catch_max_buy_share: float = 0.665
    adaptive_catch_sweet_min_sol: float = 190.0
    adaptive_catch_sweet_mid_sol: float = 290.0
    adaptive_catch_sweet_max_sol: float = 330.0
    adaptive_catch_sweet_tp_10: float = 10.0
    adaptive_catch_sweet_tp_11: float = 11.0
    adaptive_catch_sweet_tp_15: float = 15.0
    adaptive_catch_sweet_tp_20: float = 19.5
    track_c_crowd_min_obi: float = 0.30
    track_c_crowd_tp: float = 5.0
    track_c_fast_grad_max_dur_apex: float = 300.0
    track_c_fast_grad_min_c_wallets: int = 100
    track_c_fast_grad_min_obi: float = 0.68
    track_c_fast_grad_tp: float = 30.0

    # Research overlay (all default off; champion path unchanged)
    use_ca_cfar_threshold: bool = False
    ca_cfar_guard_frac: float = 0.10
    ca_cfar_k: float = 4.2
    use_competing_risks_step_up: bool = False
    competing_risk_levels: tuple[float, ...] = (5.0, 7.0, 10.0, 15.0, 20.0)
    step_up_miss_payoff: float = -0.80
    step_up_safety_margin: float = 0.03
    use_miss_recovery_gate: bool = False
    min_miss_recovery: float = -0.75
    use_scrci_gate: bool = False
    scrci_seeds: int = 2
    scrci_lam: float = 0.50
    scrci_tau_star: float = 0.0
    scrci_min_analogues: int = 15


def champion_exp029_config(**overrides) -> ReputationPolicyConfig:
    """Return the promoted EXP-030 5-Lever In-Run Calibrated Rank-1 Apex configuration."""
    params = dict(
        base_tp=5.0,
        score_quantile=0.9975,
        best_buyer_weight=0.22,
        rate12_bonus_weight=0.05,
        curve_grad_bonus=0.015,
        max_bundled_buys=2.0,
        min_mkt_hit5_24h=0.04,
        max_curve_exit_share=0.25,
        min_a_sol=85.0,
        min_late_buy_share=0.35,
        exit_absorption_enabled=True,
        exit_absorption_max_exit=0.40,
        exit_absorption_min_sol=700.0,
        exit_absorption_min_dd=0.97,
        exit_absorption_tp=6.0,
        step_up_tp=8.0,
        step_up_quantile=0.9992,
        min_step_up_sol=180.0,
        step_up_max_curve_exit_share=0.20,
        goldilocks_max_sol=550.0,
        goldilocks_tp_low_obi=11.0,
        goldilocks_tp_high_obi=25.0,
        goldilocks_obi_cut=0.55,
        hawkes_breakout_tp=15.0,
        hawkes_breakout_min_obi=0.75,
        hawkes_breakout_min_wallets=120,
        hawkes_breakout_max_exit=0.05,
        super_goldilocks_tp=32.0,
        super_goldilocks_quantile=0.9996,
        super_goldilocks_min_sol=200.0,
        super_goldilocks_max_sol=420.0,
        super_goldilocks_min_obi=0.72,
        super_goldilocks_min_wallets=110,
        super_goldilocks_max_exit=0.05,
        continuous_ballistic_enabled=True,
        adaptive_catch_enabled=True,
        adaptive_catch_min_score=0.125,
        adaptive_catch_min_sol=180.0,
        adaptive_catch_max_bundles=5.0,
        adaptive_catch_max_exit=0.05,
        adaptive_catch_step_up_tp=8.0,
        track_c_physics_enabled=False,
        min_a_dd=0.75,
        min_a_dd_mega_sol=550.0,
        rank1_apex_enabled=True,
    )
    params.update(overrides)
    return ReputationPolicyConfig(**params)


def compute_reputation_score(
    df: pl.DataFrame,
    cfg: ReputationPolicyConfig | None = None,
    score_expr: str | None = None,
) -> np.ndarray:
    """Compute per-token reputation score array for `df`."""
    cfg = cfg or ReputationPolicyConfig()
    if score_expr:
        if "+" in score_expr or "*" in score_expr or "-" in score_expr:
            pdf = df.to_pandas()
            return pdf.eval(score_expr).astype("float64").to_numpy()
        return df[score_expr].cast(pl.Float64).to_numpy()

    buyer = df["rep_buyer_rate5"].cast(pl.Float64).to_numpy()
    best = (
        df["rep_best_buyer_rate5"].cast(pl.Float64).to_numpy()
        if "rep_best_buyer_rate5" in df.columns
        else np.zeros_like(buyer)
    )
    if cfg.amm_buyer_weight > 0.0 and "rep_amm_rate5" in df.columns:
        amm = df["rep_amm_rate5"].cast(pl.Float64).to_numpy()
        base = (1.0 - cfg.amm_buyer_weight) * buyer + cfg.amm_buyer_weight * amm
    else:
        base = buyer
    score_arr = base + float(cfg.best_buyer_weight) * best
    if cfg.rate12_bonus_weight > 0.0 and "rep_buyer_rate12" in df.columns:
        r12 = df["rep_buyer_rate12"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
        score_arr = score_arr + float(cfg.rate12_bonus_weight) * r12
    if cfg.curve_grad_bonus > 0.0 and {"c_duration", "c_wallets", "c_top1_share", "curve_inventory_exit_share"} <= set(df.columns):
        cdur = np.abs(df["c_duration"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy())
        cwal = df["c_wallets"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
        ctop1 = df["c_top1_share"].cast(pl.Float64).fill_nan(1.0).fill_null(1.0).to_numpy()
        cexit = df["curve_inventory_exit_share"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
        c_mask = (
            (cdur >= float(cfg.curve_grad_min_dur))
            & (cdur <= float(cfg.curve_grad_max_dur))
            & (cwal >= int(cfg.curve_grad_min_wallets))
            & (ctop1 <= float(cfg.curve_grad_max_top1))
            & (cexit <= 0.05)
        )
        score_arr = score_arr + np.where(c_mask, float(cfg.curve_grad_bonus), 0.0)
    return score_arr


def calibrate_policy_thresholds(
    train_scores: np.ndarray,
    train_max_x: np.ndarray | None = None,
    train_mt: np.ndarray | None = None,
    cutoff_ts: int | None = None,
    cfg: ReputationPolicyConfig | None = None,
) -> tuple[float, float]:
    """Return `(base_threshold, step_up_threshold)` from resolved training rows only."""
    cfg = cfg or ReputationPolicyConfig()
    valid = np.asarray(train_scores, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    if valid.size == 0:
        return float("inf"), float("inf")

    # Discrete causal 24h market activity gate (EXP-018 breakthrough)
    if cfg.min_mkt_hit5_24h is not None and train_max_x is not None and train_mt is not None and cutoff_ts is not None:
        mx = np.asarray(train_max_x, dtype=np.float64)
        mt = np.asarray(train_mt, dtype=np.int64)
        rec_mask = (mt >= cutoff_ts - DAY_S) & np.isfinite(mx)
        mkt_rec = float(np.mean(mx[rec_mask] >= 5.0)) if int(rec_mask.sum()) >= 20 else 0.05
        if mkt_rec < float(cfg.min_mkt_hit5_24h):
            return float("inf"), float("inf")

    if cfg.regime_adaptive and train_max_x is not None and train_mt is not None and cutoff_ts is not None:
        mx = np.asarray(train_max_x, dtype=np.float64)
        mt = np.asarray(train_mt, dtype=np.int64)
        mkt_base = float(np.mean(mx[np.isfinite(mx)] >= cfg.base_tp)) if np.isfinite(mx).any() else 0.05
        rec_mask = (mt >= cutoff_ts - DAY_S) & np.isfinite(mx)
        mkt_rec = float(np.mean(mx[rec_mask] >= cfg.base_tp)) if int(rec_mask.sum()) >= 20 else mkt_base
        thr_base = regime_conditioned_threshold(
            valid,
            mkt_rate_recent=mkt_rec,
            mkt_rate_baseline=mkt_base,
            base_quantile=cfg.score_quantile,
        )
    elif cfg.use_ca_cfar_threshold:
        from qaggle.alpha_research import ca_cfar_threshold

        thr_base = ca_cfar_threshold(
            valid, guard_frac=cfg.ca_cfar_guard_frac, k=cfg.ca_cfar_k
        )
    else:
        thr_base = float(np.quantile(valid, cfg.score_quantile))

    thr_step = float(np.quantile(valid, cfg.step_up_quantile))
    return thr_base, max(thr_step, thr_base)


def apply_reputation_policy(
    eval_df: pl.DataFrame,
    eval_scores: np.ndarray,
    thr_base: float,
    thr_step_up: float | None = None,
    cfg: ReputationPolicyConfig | None = None,
    extra_keep_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply fixed training thresholds to `eval_df` one token at a time (100% batch-invariant)."""
    cfg = cfg or ReputationPolicyConfig()
    scores = np.asarray(eval_scores, dtype=np.float64)
    n = len(scores)
    sel = np.isfinite(scores) & (scores >= float(thr_base))

    if extra_keep_mask is not None:
        sel = sel & np.asarray(extra_keep_mask, dtype=bool)

    bundles: np.ndarray | None = None
    if "bundled_buys_count" in eval_df.columns:
        bundles = eval_df["bundled_buys_count"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
        if cfg.max_bundled_buys is not None:
            sel = sel & (bundles <= float(cfg.max_bundled_buys))

    sol_col = "a_sol" if "a_sol" in eval_df.columns else ("amm_sol" if "amm_sol" in eval_df.columns else None)
    amm_sol = (
        eval_df[sol_col].cast(pl.Float64).fill_null(0.0).to_numpy()
        if sol_col is not None
        else np.full(n, float(cfg.min_step_up_sol), dtype=np.float64)
    )
    a_dd = (
        eval_df["a_dd"].cast(pl.Float64).fill_null(1.0).to_numpy()
        if "a_dd" in eval_df.columns
        else np.ones(n, dtype=np.float64)
    )

    use_apex = bool(cfg.rank1_apex_enabled)

    # Pillar 2: conjunctive anti-exhaustion drawdown floor with mega-pool exemption
    if cfg.min_a_dd is not None:
        mega_sol = float(cfg.min_a_dd_mega_sol if cfg.min_a_dd_mega_sol is not None else 550.0)
        if use_apex:
            dd_ok = (a_dd >= float(cfg.min_a_dd)) | ((amm_sol >= mega_sol) & (a_dd >= float(cfg.min_a_dd_mega_floor)))
        else:
            dd_ok = (a_dd >= float(cfg.min_a_dd)) | (amm_sol >= mega_sol)
        sel = sel & dd_ok

    exit_sh = (
        eval_df["curve_inventory_exit_share"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
        if "curve_inventory_exit_share" in eval_df.columns
        else np.zeros(n, dtype=np.float64)
    )

    absorbed = np.zeros(n, dtype=bool)
    if cfg.max_curve_exit_share is not None and "curve_inventory_exit_share" in eval_df.columns:
        exit_ok = exit_sh <= float(cfg.max_curve_exit_share)
        if cfg.exit_absorption_enabled:
            absorbed = (
                (exit_sh <= float(cfg.exit_absorption_max_exit))
                & (amm_sol >= float(cfg.exit_absorption_min_sol))
                & (a_dd >= float(cfg.exit_absorption_min_dd))
            )
            exit_ok = exit_ok | absorbed
        sel = sel & exit_ok

    # Per-token / per-row market regime filter if feature column exists in evaluation frame
    mkt_col = "mkt_resolved_hit5_24h" if "mkt_resolved_hit5_24h" in eval_df.columns else ("mkt_hit5_24h" if "mkt_hit5_24h" in eval_df.columns else None)
    mkt_active = np.ones(n, dtype=bool)
    if cfg.min_mkt_hit5_24h is not None and mkt_col is not None:
        mkt_rate = eval_df[mkt_col].cast(pl.Float64).fill_nan(0.05).fill_null(0.05).to_numpy()
        mkt_active = mkt_rate >= float(cfg.min_mkt_hit5_24h)
        sel = sel & mkt_active

    if cfg.min_a_sol > 0.0 and sol_col is not None:
        sel = sel & (amm_sol >= float(cfg.min_a_sol))

    late_col = "a_late_buy_share" if "a_late_buy_share" in eval_df.columns else ("a_late_share" if "a_late_share" in eval_df.columns else None)
    late_sh = (
        eval_df[late_col].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
        if late_col is not None
        else np.ones(n, dtype=np.float64)
    )
    if cfg.min_late_buy_share > 0.0 and late_col is not None:
        sel = sel & (late_sh >= float(cfg.min_late_buy_share))

    obi = (
        eval_df["hawkes_obi_60s"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
        if "hawkes_obi_60s" in eval_df.columns
        else np.zeros(n, dtype=np.float64)
    )
    a_wallets = (
        eval_df["a_wallets"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).cast(pl.Int64).to_numpy()
        if "a_wallets" in eval_df.columns
        else np.zeros(n, dtype=np.int64)
    )
    a_top1 = (
        eval_df["a_top1"].cast(pl.Float64).fill_nan(1.0).fill_null(1.0).to_numpy()
        if "a_top1" in eval_df.columns
        else np.zeros(n, dtype=np.float64)
    )

    if use_apex:
        anti_spoof_ok = (
            (a_top1 <= float(cfg.max_a_top1))
            & (obi >= float(cfg.min_hawkes_obi))
            & (obi <= float(cfg.max_hawkes_obi))
        )
        sel = sel & anti_spoof_ok
        base_target = np.where(
            absorbed & (exit_sh > float(cfg.max_curve_exit_share or 0.25)),
            float(cfg.exit_absorption_tp),
            float(cfg.base_tp),
        )
        tp = np.where(sel, base_target, 0.0)
    else:
        tp = np.where(sel, float(cfg.base_tp), 0.0)

    # Simons / Lynch Hawkes-Breadth breakout step-up (applied before Goldilocks so Goldilocks can supersede if higher)
    if cfg.hawkes_breakout_tp is not None and float(cfg.hawkes_breakout_tp) > float(cfg.base_tp):
        hwk_mask = (
            sel
            & (obi >= float(cfg.hawkes_breakout_min_obi))
            & (a_wallets >= int(cfg.hawkes_breakout_min_wallets))
            & (exit_sh <= float(cfg.hawkes_breakout_max_exit))
        )
        tp = np.where(hwk_mask, float(cfg.hawkes_breakout_tp), tp)

    if cfg.step_up_tp is not None and thr_step_up is not None and float(cfg.step_up_tp) > float(cfg.base_tp):
        clean_bundle = (bundles <= 2.0) if bundles is not None else np.ones(n, dtype=bool)
        clean_step_exit = np.ones(n, dtype=bool)
        if cfg.step_up_max_curve_exit_share is not None and "curve_inventory_exit_share" in eval_df.columns:
            clean_step_exit = exit_sh <= float(cfg.step_up_max_curve_exit_share)
        step_mask = (
            sel
            & (scores >= float(thr_step_up))
            & (amm_sol >= float(cfg.min_step_up_sol))
            & clean_bundle
            & clean_step_exit
        )
        if (
            cfg.goldilocks_max_sol is not None
            and cfg.goldilocks_tp_low_obi is not None
            and cfg.goldilocks_tp_high_obi is not None
        ):
            in_goldilocks = amm_sol <= float(cfg.goldilocks_max_sol)
            high_obi_val = np.full(n, float(cfg.goldilocks_tp_high_obi), dtype=np.float64)
            if cfg.continuous_ballistic_enabled and "a_net_sol" in eval_df.columns:
                anet = np.maximum(eval_df["a_net_sol"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy(), 0.0)
                psol = (
                    eval_df["pool_sol_60s"].cast(pl.Float64).fill_nan(120.0).fill_null(120.0).to_numpy()
                    if "pool_sol_60s" in eval_df.columns
                    else (
                        eval_df["a_depth_last"].cast(pl.Float64).fill_nan(120.0).fill_null(120.0).to_numpy()
                        if "a_depth_last" in eval_df.columns
                        else np.maximum(amm_sol * 0.5, 25.0)
                    )
                )
                inflow_r = (float(cfg.ballistic_kappa) * anet * (1.0 + np.maximum(obi, 0.0))) / np.maximum(psol, 25.0)
                m_star = np.round((1.0 + inflow_r) ** 2, 1)
                high_obi_val = np.clip(np.maximum(high_obi_val, m_star), float(cfg.goldilocks_tp_high_obi), 28.0)
            gold_tp = np.where(
                obi >= float(cfg.goldilocks_obi_cut),
                high_obi_val,
                float(cfg.goldilocks_tp_low_obi),
            )
            if use_apex:
                mega_high_conv = (
                    (amm_sol >= float(cfg.mega_high_conv_min_sol))
                    & (scores >= float(thr_step_up) + float(cfg.super_goldilocks_min_score_offset))
                    & (a_wallets >= int(cfg.mega_high_conv_min_wallets))
                    & (obi >= float(cfg.mega_high_conv_min_obi))
                    & (exit_sh <= float(cfg.super_goldilocks_max_exit))
                )
                mega_tp = np.where(mega_high_conv, float(cfg.mega_high_conv_tp), float(cfg.step_up_tp))
                step_target = np.where(in_goldilocks, gold_tp, mega_tp)
            else:
                step_target = np.where(in_goldilocks, gold_tp, float(cfg.step_up_tp))
            tp = np.where(step_mask, step_target, tp)

            # Multiplier 1 & 5 (Lever 1): Super-Goldilocks Ballistic Apex (tp = 32.0..38.0)
            if cfg.super_goldilocks_tp is not None and float(cfg.super_goldilocks_tp) > float(cfg.goldilocks_tp_high_obi):
                super_thr = float(thr_step_up) + float(cfg.super_goldilocks_min_score_offset)
                if use_apex:
                    super_mask = (
                        step_mask
                        & (scores >= super_thr)
                        & (amm_sol >= float(cfg.super_goldilocks_min_sol))
                        & (amm_sol <= float(cfg.super_goldilocks_apex_max_sol))
                        & (obi >= float(cfg.super_goldilocks_apex_min_obi))
                        & (a_wallets >= int(cfg.super_goldilocks_apex_min_wallets))
                        & (a_dd <= float(cfg.super_goldilocks_apex_max_dd))
                        & (exit_sh <= float(cfg.super_goldilocks_max_exit))
                    )
                else:
                    super_mask = (
                        step_mask
                        & (scores >= super_thr)
                        & (amm_sol >= float(cfg.super_goldilocks_min_sol))
                        & (amm_sol <= float(cfg.super_goldilocks_max_sol))
                        & (obi >= float(cfg.super_goldilocks_min_obi))
                        & (a_wallets >= int(cfg.super_goldilocks_min_wallets))
                        & (exit_sh <= float(cfg.super_goldilocks_max_exit))
                    )
                super_tp_val = np.full(n, float(cfg.super_goldilocks_tp), dtype=np.float64)
                if cfg.continuous_ballistic_enabled and "a_net_sol" in eval_df.columns:
                    anet = np.maximum(eval_df["a_net_sol"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy(), 0.0)
                    psol = (
                        eval_df["pool_sol_60s"].cast(pl.Float64).fill_nan(120.0).fill_null(120.0).to_numpy()
                        if "pool_sol_60s" in eval_df.columns
                        else (
                            eval_df["a_depth_last"].cast(pl.Float64).fill_nan(120.0).fill_null(120.0).to_numpy()
                            if "a_depth_last" in eval_df.columns
                            else np.maximum(amm_sol * 0.5, 25.0)
                        )
                    )
                    inflow_r = (float(cfg.ballistic_kappa) * anet * (1.0 + np.maximum(obi, 0.0))) / np.maximum(psol, 25.0)
                    m_star = np.round((1.0 + inflow_r) ** 2, 1)
                    super_tp_val = np.clip(np.maximum(super_tp_val, m_star), float(cfg.super_goldilocks_tp), float(cfg.ballistic_max_tp))
                tp = np.where(super_mask, super_tp_val, tp)
        else:
            tp = np.where(step_mask, float(cfg.step_up_tp), tp)

    # Per-token Batch-Invariant Tier 2 Adaptive Liquidity Catch (EXP-024 / EXP-025 / EXP-029 / F-08 compliant)
    if cfg.adaptive_catch_enabled and np.isfinite(thr_base):
        adapt_bundle_ok = (
            (bundles <= float(cfg.adaptive_catch_max_bundles))
            if bundles is not None
            else np.ones(n, dtype=bool)
        )
        adapt_late_ok = (
            (late_sh >= float(cfg.min_late_buy_share))
            if (cfg.min_late_buy_share > 0.0 and late_col is not None)
            else np.ones(n, dtype=bool)
        )
        if use_apex:
            a_buy_sh = (
                eval_df["a_buy_share"].cast(pl.Float64).fill_nan(0.60).fill_null(0.60).to_numpy()
                if "a_buy_share" in eval_df.columns
                else np.full(n, 0.60, dtype=np.float64)
            )
            adapt_mask = (
                (tp == 0.0)
                & mkt_active
                & np.isfinite(scores)
                & (scores >= float(cfg.adaptive_catch_min_score))
                & (scores <= float(cfg.adaptive_catch_max_score))
                & (amm_sol >= float(cfg.adaptive_catch_min_sol))
                & (amm_sol <= float(cfg.adaptive_catch_max_sol))
                & adapt_bundle_ok
                & (exit_sh <= float(cfg.adaptive_catch_max_exit))
                & adapt_late_ok
                & (a_wallets >= int(cfg.adaptive_catch_min_wallets))
                & (a_dd >= float(cfg.adaptive_catch_min_dd))
                & (obi >= float(cfg.min_hawkes_obi))
                & (obi <= float(cfg.adaptive_catch_max_obi))
                & (a_buy_sh >= float(cfg.adaptive_catch_min_buy_share))
                & (a_buy_sh <= float(cfg.adaptive_catch_max_buy_share))
                & (a_top1 <= float(cfg.max_a_top1))
            )
            in_sweet_10 = (amm_sol >= float(cfg.adaptive_catch_sweet_min_sol)) & (amm_sol <= float(cfg.adaptive_catch_sweet_max_sol))
            in_sweet_11 = (amm_sol >= float(cfg.adaptive_catch_sweet_mid_sol)) & (amm_sol <= float(cfg.adaptive_catch_sweet_max_sol))
            in_sweet_15 = (amm_sol >= float(cfg.adaptive_catch_sweet_mid_sol)) & (amm_sol <= 320.0) & (scores >= 0.155)
            in_sweet_20 = (amm_sol >= float(cfg.adaptive_catch_sweet_mid_sol)) & (amm_sol <= 320.0) & (a_wallets >= 160) & (a_dd >= 0.85)
            adapt_tp = np.where(
                in_sweet_20,
                float(cfg.adaptive_catch_sweet_tp_20),
                np.where(
                    in_sweet_15,
                    float(cfg.adaptive_catch_sweet_tp_15),
                    np.where(
                        in_sweet_11,
                        float(cfg.adaptive_catch_sweet_tp_11),
                        np.where(in_sweet_10, float(cfg.adaptive_catch_sweet_tp_10), float(cfg.base_tp)),
                    ),
                ),
            )
            tp = np.where(adapt_mask, adapt_tp, tp)
        else:
            base_adapt_score_ok = scores >= float(cfg.adaptive_catch_min_score)
            deep_adapt_score_ok = (
                (scores >= float(cfg.adaptive_catch_deep_score))
                & (amm_sol >= float(cfg.adaptive_catch_deep_sol))
                & (late_sh >= float(cfg.adaptive_catch_deep_late_buy))
            )
            adapt_score_ok = base_adapt_score_ok | deep_adapt_score_ok
            adapt_mask = (
                (tp == 0.0)
                & mkt_active
                & np.isfinite(scores)
                & adapt_score_ok
                & (amm_sol >= float(cfg.adaptive_catch_min_sol))
                & adapt_bundle_ok
                & (exit_sh <= float(cfg.adaptive_catch_max_exit))
                & adapt_late_ok
            )
            if cfg.min_a_dd is not None:
                mega_sol = float(cfg.min_a_dd_mega_sol if cfg.min_a_dd_mega_sol is not None else 550.0)
                adapt_mask = adapt_mask & ((a_dd >= float(cfg.min_a_dd)) | (amm_sol >= mega_sol))
            if cfg.adaptive_catch_step_up_tp is not None and float(cfg.adaptive_catch_step_up_tp) > float(cfg.base_tp):
                max_gold = float(cfg.goldilocks_max_sol) if cfg.goldilocks_max_sol is not None else 550.0
                adapt_step_mask = (
                    adapt_mask
                    & (amm_sol <= max_gold)
                    & (obi >= float(cfg.adaptive_catch_step_up_min_obi))
                    & (a_wallets >= int(cfg.adaptive_catch_step_up_min_wallets))
                    & (a_dd >= float(cfg.adaptive_catch_step_up_min_dd))
                )
                adapt_tp = np.where(adapt_step_mask, float(cfg.adaptive_catch_step_up_tp), float(cfg.base_tp))
                tp = np.where(adapt_mask, adapt_tp, tp)
            else:
                tp = np.where(adapt_mask, float(cfg.base_tp), tp)

    # Multiplier 3 (Lever 3): Track-C Zero-Reputation Pure Ballistic Physics Catch (100% per-token batch-invariant)
    if cfg.track_c_physics_enabled and np.isfinite(thr_base):
        mkt_c_ok = mkt_active
        if mkt_col is not None:
            mkt_rate = eval_df[mkt_col].cast(pl.Float64).fill_nan(0.05).fill_null(0.05).to_numpy()
            mkt_c_ok = mkt_rate >= float(cfg.track_c_min_mkt_rate)
        bundle_c_ok = (bundles <= 0.0) if bundles is not None else np.ones(n, dtype=bool)
        ballistic_5x = (
            eval_df["ballistic_arrival_ratio_5x"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
            if "ballistic_arrival_ratio_5x" in eval_df.columns
            else np.ones(n, dtype=np.float64)
        )
        c_dur = (
            eval_df["c_duration"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy()
            if "c_duration" in eval_df.columns
            else np.zeros(n, dtype=np.float64)
        )
        c_wal = (
            eval_df["c_wallets"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).cast(pl.Int64).to_numpy()
            if "c_wallets" in eval_df.columns
            else np.zeros(n, dtype=np.int64)
        )
        c_top1 = (
            eval_df["c_top1_share"].cast(pl.Float64).fill_nan(1.0).fill_null(1.0).to_numpy()
            if "c_top1_share" in eval_df.columns
            else np.ones(n, dtype=np.float64)
        )
        if use_apex:
            clean_fast_grad_apex = (
                (c_dur >= float(cfg.track_c_fast_grad_min_dur))
                & (c_dur <= float(cfg.track_c_fast_grad_max_dur_apex))
                & (c_wal >= int(cfg.track_c_fast_grad_min_c_wallets))
                & (c_top1 <= float(cfg.track_c_fast_grad_max_top1))
            )
            track_c1 = (
                bundle_c_ok
                & (exit_sh <= float(cfg.track_c_max_exit))
                & (amm_sol >= float(cfg.track_c_min_sol))
                & (amm_sol <= float(cfg.track_c_max_sol))
                & (a_wallets >= int(cfg.track_c_min_wallets))
                & (a_top1 <= float(cfg.track_c_max_top1))
                & (late_sh >= float(cfg.track_c_min_late_buy))
                & (obi >= float(cfg.track_c_crowd_min_obi))
                & (a_dd >= float(cfg.track_c_min_dd))
            )
            track_c2 = (
                bundle_c_ok
                & (exit_sh <= float(cfg.track_c_max_exit))
                & clean_fast_grad_apex
                & (amm_sol >= 180.0)
                & (amm_sol <= float(cfg.track_c_max_sol))
                & (a_top1 <= 0.20)
                & (late_sh >= float(cfg.track_c_min_late_buy))
                & (obi >= float(cfg.track_c_fast_grad_min_obi))
                & (a_dd >= float(cfg.track_c_min_dd))
            )
            track_c_mask = (tp == 0.0) & mkt_c_ok & (track_c1 | track_c2)
            track_c_tp = np.where(
                track_c2,
                float(cfg.track_c_fast_grad_tp),
                np.where(obi >= 0.85, float(cfg.track_c_tp_high), float(cfg.track_c_crowd_tp)),
            )
            tp = np.where(track_c_mask, track_c_tp, tp)
        else:
            clean_fast_grad = (
                (c_dur >= float(cfg.track_c_fast_grad_min_dur))
                & (c_dur <= float(cfg.track_c_fast_grad_max_dur))
                & (c_top1 <= float(cfg.track_c_fast_grad_max_top1))
            )
            track_c_wallets_req = np.where(clean_fast_grad, int(cfg.track_c_fast_grad_min_wallets), int(cfg.track_c_min_wallets))
            track_c_dd_req = np.where(clean_fast_grad, float(cfg.track_c_fast_grad_min_dd), float(cfg.track_c_min_dd))

            track_c_mask = (
                (tp == 0.0)
                & mkt_c_ok
                & bundle_c_ok
                & (exit_sh <= float(cfg.track_c_max_exit))
                & (amm_sol >= float(cfg.track_c_min_sol))
                & (amm_sol <= float(cfg.track_c_max_sol))
                & (a_wallets >= track_c_wallets_req)
                & (a_top1 <= float(cfg.track_c_max_top1))
                & (late_sh >= float(cfg.track_c_min_late_buy))
                & (obi >= float(cfg.track_c_min_obi))
                & (a_dd >= track_c_dd_req)
                & (ballistic_5x >= float(cfg.track_c_min_ballistic_5x))
            )
            track_c_tp = np.where(obi >= 0.85, float(cfg.track_c_tp_high), float(cfg.track_c_tp_base))
            tp = np.where(track_c_mask, track_c_tp, tp)

    # Lever 1: High-conviction Super-Goldilocks bypass on borderline regimes (0.03 <= rec_r < min_mkt_hit5_24h)
    if cfg.borderline_regime_bypass_enabled and mkt_col is not None and thr_step_up is not None:
        mkt_rate = eval_df[mkt_col].cast(pl.Float64).fill_nan(0.05).fill_null(0.05).to_numpy()
        borderline_regime = (mkt_rate >= float(cfg.borderline_min_mkt_rate)) & (mkt_rate < float(cfg.min_mkt_hit5_24h or 0.04))
        super_thr = float(thr_step_up) + float(cfg.super_goldilocks_min_score_offset)
        clean_zero_bundle = (bundles <= 0.0) if bundles is not None else np.ones(n, dtype=bool)
        borderline_mask = (
            (tp == 0.0)
            & borderline_regime
            & np.isfinite(scores)
            & (scores >= super_thr)
            & clean_zero_bundle
            & (exit_sh <= 0.03)
            & (amm_sol >= 220.0)
        )
        tp = np.where(borderline_mask, float(cfg.borderline_bypass_tp), tp)

    return tp


def walk_forward_reputation_policy(
    df: pl.DataFrame,
    cfg: ReputationPolicyConfig | None = None,
    fold_days: list[str] | None = None,
    score_expr: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Run embargoed daily walk-forward evaluation for `cfg`."""
    cfg = cfg or ReputationPolicyConfig()
    mt = df["mt"].cast(pl.Int64).to_numpy()
    mx = df["max_x"].cast(pl.Float64).to_numpy()
    fx = df["final_x"].cast(pl.Float64).to_numpy()
    scores = compute_reputation_score(df, cfg=cfg, score_expr=score_expr)
    is_test = (
        df["is_test"].cast(pl.Int8).to_numpy()
        if "is_test" in df.columns
        else np.zeros(df.height, dtype=np.int8)
    )
    labeled = (is_test == 0) & np.isfinite(mx)
    day_col = df["day"].to_numpy()

    if fold_days is None:
        fold_days = sorted({d for d, ok in zip(day_col, labeled.tolist()) if ok and d is not None})

    rows: list[dict] = []
    for day in fold_days:
        day_ts = int(pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])
        day_start = (day_ts // DAY_S) * DAY_S
        cutoff = day_start - int(cfg.embargo_sec)
        win_start = day_start - int(cfg.train_window_days) * DAY_S
        train_m = labeled & (day_col < day) & (mt <= cutoff) & (mt >= win_start)
        ev_m = labeled & (day_col == day)
        if int(train_m.sum()) < 500 or int(ev_m.sum()) < 20:
            continue

        tr_scores = scores[train_m]
        if int(np.isfinite(tr_scores).sum()) < 100:
            continue

        thr_base, thr_step = calibrate_policy_thresholds(
            tr_scores,
            train_max_x=mx[train_m],
            train_mt=mt[train_m],
            cutoff_ts=cutoff,
            cfg=cfg,
        )
        ev_idx = np.where(ev_m)[0]
        ev_df = df[ev_idx]
        tp = apply_reputation_policy(ev_df, scores[ev_idx], thr_base, thr_step, cfg=cfg)
        pnl = pnl_vectorized(tp, mx[ev_idx], fx[ev_idx])
        taken = tp > 0
        n_takes = int(taken.sum())
        n_hits = int((mx[ev_idx][taken] >= tp[taken]).sum()) if n_takes else 0
        rows.append({
            "day": day,
            "thr": round(float(thr_base), 6) if np.isfinite(thr_base) else float("inf"),
            "takes": n_takes,
            "hits": n_hits,
            "prec": round(n_hits / max(n_takes, 1), 4),
            "pnl": round(float(pnl.sum()), 2),
        })

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        return res_df, {
            "folds": 0, "takes": 0, "hits": 0, "total": 0.0, "worst": 0.0,
            "ex_best1": 0.0, "ex_best2": 0.0, "green": 0, "green_active": 0,
            "active_days": 0, "prec": 0.0, "worst_day_takes": 0,
        }

    sorted_pnl = res_df["pnl"].sort_values(ascending=False)
    active_df = res_df[res_df["takes"] > 0]
    worst_idx = int(res_df["pnl"].idxmin())
    total_takes = int(res_df["takes"].sum())
    total_hits = int(res_df["hits"].sum())
    summary = {
        "folds": int(res_df["day"].nunique()),
        "takes": total_takes,
        "hits": total_hits,
        "total": round(float(res_df["pnl"].sum()), 2),
        "worst": round(float(res_df["pnl"].min()), 2),
        "best": round(float(res_df["pnl"].max()), 2),
        "ex_best1": round(float(res_df["pnl"].sum() - sorted_pnl.iloc[0]), 2),
        "ex_best2": round(float(res_df["pnl"].sum() - sorted_pnl.iloc[:2].sum()), 2),
        "green": int((res_df["pnl"] > 0).sum()),
        "green_active": int((active_df["pnl"] > 0).sum()),
        "active_days": len(active_df),
        "takes_day": round(total_takes / max(int(res_df["day"].nunique()), 1), 2),
        "prec": round(100.0 * total_hits / max(total_takes, 1), 2),
        "worst_day_takes": int(res_df.loc[worst_idx, "takes"]),
    }
    return res_df, summary
