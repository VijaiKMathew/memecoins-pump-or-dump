"""Unified causal reputation policy & multi-barrier step-up engine.

Centralizes the champion early-buyer reputation policy (`EXP-018` and extensions)
so that `notebooks/kernels/reputation_policy.py`, `tools/eval/wf_repcut.py`,
`tools/harness/run_global_leap_harness.py`, and `tools/checks/two_window_gate.py`
share one single, audited implementation.

Invariants enforced:
1. One token, one decision: every token is scored solely from its own snapshot/roster
   and strictly resolved past history (`mt_past <= day_start - 7200`).
2. Thresholds (`thr_base`, `thr_step_up`) are derived strictly from the trailing
   training window (`[day_start - window_days*86400, day_start - 7200]`), never
   from evaluation-day or test-day distributions.
3. Causal Global-Optima enhancements:
   - Causal 24h market activity gate (`min_mkt_hit5_24h`, e.g. `0.04` in `EXP-018`):
     sits out cold bear-market droughts where trailing 24h resolved 5x hit rate is
     below `min_mkt_hit5_24h`, flipping the disjoint 21-fold OOS window from `-31.29`
     to `+2.40 SOL` while preserving 100% batch invariance.
   - Bundle-overhang gate (`bundled_buys_count <= max_bundled_buys`, default `None` or `2`):
     rejects heavily bundled insider launches that dump immediately post-migration.
   - Cross-venue inventory exit gate (`curve_inventory_exit_share <= max_curve_exit_share`):
     rejects tokens where bonding-curve accumulators dump into the first-60s AMM pool.
   - Regime-conditioned threshold scaling (`regime_adaptive=True`): scales the 30-day
     threshold by `(mkt_rate_24h / mkt_rate_30d) ** gamma`.
   - Conjunctive multi-barrier step-up (`step_up_tp`, e.g. `7.0` or `10.0`): upgrades `tp`
     from `base_tp` (5.0) to `step_up_tp` only when the token clears the top
     `step_up_quantile` (99.9th percentile), has `amm_sol >= min_step_up_sol` (150 SOL),
     and has clean bundle structure (`bundled_buys_count <= 2`).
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
    goldilocks_max_sol: float | None = None
    goldilocks_tp_low_obi: float | None = None
    goldilocks_tp_high_obi: float | None = None
    hawkes_breakout_tp: float | None = None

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
    return base + float(cfg.best_buyer_weight) * best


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
    """Apply fixed training thresholds to `eval_df` one token at a time."""
    cfg = cfg or ReputationPolicyConfig()
    scores = np.asarray(eval_scores, dtype=np.float64)
    n = len(scores)
    sel = np.isfinite(scores) & (scores >= float(thr_base))

    if extra_keep_mask is not None:
        sel = sel & np.asarray(extra_keep_mask, dtype=bool)

    bundles: np.ndarray | None = None
    if "bundled_buys_count" in eval_df.columns:
        bundles = eval_df["bundled_buys_count"].cast(pl.Float64).fill_null(0.0).to_numpy()
        if cfg.max_bundled_buys is not None:
            sel = sel & (bundles <= float(cfg.max_bundled_buys))

    if cfg.max_curve_exit_share is not None and "curve_inventory_exit_share" in eval_df.columns:
        exit_sh = eval_df["curve_inventory_exit_share"].cast(pl.Float64).fill_null(0.0).to_numpy()
        sel = sel & (exit_sh <= float(cfg.max_curve_exit_share))

    # Per-token / per-row market regime filter if feature column exists in evaluation frame
    mkt_col = "mkt_resolved_hit5_24h" if "mkt_resolved_hit5_24h" in eval_df.columns else ("mkt_hit5_24h" if "mkt_hit5_24h" in eval_df.columns else None)
    if cfg.min_mkt_hit5_24h is not None and mkt_col is not None:
        mkt_rate = eval_df[mkt_col].cast(pl.Float64).fill_null(0.05).to_numpy()
        sel = sel & (mkt_rate >= float(cfg.min_mkt_hit5_24h))

    sol_col = "a_sol" if "a_sol" in eval_df.columns else ("amm_sol" if "amm_sol" in eval_df.columns else None)
    if cfg.min_a_sol > 0.0 and sol_col is not None:
        amm_sol_filter = eval_df[sol_col].cast(pl.Float64).fill_null(0.0).to_numpy()
        sel = sel & (amm_sol_filter >= float(cfg.min_a_sol))

    late_col = "a_late_buy_share" if "a_late_buy_share" in eval_df.columns else ("a_late_share" if "a_late_share" in eval_df.columns else None)
    if cfg.min_late_buy_share > 0.0 and late_col is not None:
        late_sh = eval_df[late_col].cast(pl.Float64).fill_null(0.0).to_numpy()
        sel = sel & (late_sh >= float(cfg.min_late_buy_share))

    tp = np.where(sel, float(cfg.base_tp), 0.0)

    if cfg.step_up_tp is not None and thr_step_up is not None and float(cfg.step_up_tp) > float(cfg.base_tp):
        amm_sol = (
            eval_df[sol_col].cast(pl.Float64).fill_null(0.0).to_numpy()
            if sol_col is not None
            else np.full(n, float(cfg.min_step_up_sol), dtype=np.float64)
        )
        clean_bundle = (bundles <= 2.0) if bundles is not None else np.ones(n, dtype=bool)
        clean_step_exit = np.ones(n, dtype=bool)
        if cfg.step_up_max_curve_exit_share is not None and "curve_inventory_exit_share" in eval_df.columns:
            step_exit_sh = eval_df["curve_inventory_exit_share"].cast(pl.Float64).fill_null(0.0).to_numpy()
            clean_step_exit = step_exit_sh <= float(cfg.step_up_max_curve_exit_share)
        step_mask = (
            sel
            & (scores >= float(thr_step_up))
            & (amm_sol >= float(cfg.min_step_up_sol))
            & clean_bundle
            & clean_step_exit
        )
        tp = np.where(step_mask, float(cfg.step_up_tp), tp)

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
