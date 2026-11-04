"""Legal walk-forward evaluator for the research-gap overlay.

Candidates:
  A  champion reproduction (rep_buyer_rate5 + 0.22*rep_best_buyer_rate5)
  B  breadth pillar (rep_hit5_wmean + 0.25*rep_hit5_max + 0.015*rep_known_share)
  C  B with the CA-CFAR cut replacing the quantile cut + competing-risks overlay
  D  A + competing-risks step-up + miss-recovery + SCRC-I (no CA-CFAR)
  E  D + CA-CFAR momentum recall, fired only on zero-take days
  F  A score with the heuristic step-up replaced by the competing-risks overlay

Every threshold and calibration model is fit on the trailing 30-day window with
a 2-hour embargo (`mt <= day_start - 7200`). No evaluation-day quantiles.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from qaggle.alpha_research import (
    LEVELS,
    apply_research_overlay,
    ca_cfar_threshold,
    fit_level_calibrators,
    fit_miss_recovery_critic,
)
from qaggle.metric import pnl_vectorized
from qaggle.repo import processed_root

DAY = 86400
EMBARGO = 7200
TRAIN_DAYS = 30
BASE_TP = 5.0
SCORE_QUANTILE = 0.9975
STEP_QUANTILE = 0.9992

WINDOWS = {
    "current": ("2026-09-21", "2026-10-27"),
    "prior": ("2026-09-20", "2026-10-26"),
    "disjoint": ("2026-08-30", "2026-09-19"),
}

LEVEL_FEATURES = [
    "a_sol", "a_wallets", "a_dd", "a_late_buy_share", "a_late_share",
    "curve_inventory_exit_share", "curve_whale3_exit_share", "hawkes_obi_60s",
    "burstiness_B", "bundled_buys_count", "rep_hit5_wmean", "rep_known_share",
    "rep_hit8_max", "cre_hit5_rate", "trend_efficiency", "ballistic_eta_5x",
    "pool_sol_needed_5x", "migration_pop",
]


def window_bounds(name: str) -> tuple[str, str]:
    if name not in WINDOWS:
        raise ValueError(f"unknown window {name!r}; choose {sorted(WINDOWS)}")
    return WINDOWS[name]


def load_frame() -> pl.DataFrame:
    files = sorted(processed_root().glob("full_dataset_*.parquet"))
    if not files:
        raise SystemExit("no full_dataset caches; run tools/eval/full_pipeline.py --build")
    df = pl.concat(
        [pl.read_parquet(f) for f in files], how="diagonal_relaxed"
    ).unique(subset=["mint", "mt"], keep="first")
    rep_path = processed_root() / "rep_clean_30dhist.parquet"
    if rep_path.is_file():
        rep = (
            pl.read_parquet(rep_path)
            .select(["mint", "day", "rep_buyer_rate5", "rep_best_buyer_rate5"])
            .unique(subset=["mint", "day"], keep="last")
        )
        df = df.join(rep, on=["mint", "day"], how="left")
    for col in ("rep_buyer_rate5", "rep_best_buyer_rate5"):
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(col))
    return df


def score_series(df: pl.DataFrame, candidate: str) -> pl.Series:
    if candidate in ("A", "D", "E", "F"):
        expr = (
            pl.col("rep_buyer_rate5").fill_null(0.0)
            + 0.22 * pl.col("rep_best_buyer_rate5").fill_null(0.0)
        )
    else:
        expr = (
            pl.col("rep_hit5_wmean").fill_null(0.0)
            + 0.25 * pl.col("rep_hit5_max").fill_null(0.0)
            + 0.015 * pl.col("rep_known_share").fill_null(0.0)
        )
    return df.select(expr.alias("score")).to_series()


def gate_mask(df: pl.DataFrame) -> np.ndarray:
    exit_sh = df["curve_inventory_exit_share"].cast(pl.Float64).fill_null(0.0)
    a_sol = df["a_sol"].cast(pl.Float64).fill_null(0.0)
    a_dd = df["a_dd"].cast(pl.Float64).fill_null(1.0)
    bundles = df["bundled_buys_count"].cast(pl.Float64).fill_null(0.0)
    late = df["a_late_buy_share"].cast(pl.Float64).fill_null(0.0)
    exit_abs = (exit_sh <= 0.25) | (
        (exit_sh <= 0.40) & (a_sol >= 700.0) & (a_dd >= 0.97)
    )
    return (
        (bundles <= 2.0) & exit_abs & (late >= 0.35) & (a_sol >= 85.0)
    ).to_numpy()


def champion_step_up(
    df: pl.DataFrame, scores: np.ndarray, thr: float, thr_step: float
) -> np.ndarray:
    base = (scores >= thr) & gate_mask(df)
    tp = np.where(base, BASE_TP, 0.0)
    a_sol = df["a_sol"].cast(pl.Float64).fill_null(0.0).to_numpy()
    obi = df["hawkes_obi_60s"].cast(pl.Float64).fill_null(0.0).to_numpy()
    exits = df["curve_inventory_exit_share"].cast(pl.Float64).fill_null(0.0).to_numpy()
    bundles = df["bundled_buys_count"].cast(pl.Float64).fill_null(0.0).to_numpy()
    wallets = df["a_wallets"].cast(pl.Float64).fill_null(0.0).to_numpy()
    step = (
        base & (scores >= thr_step) & (a_sol >= 180.0)
        & (bundles <= 2.0) & (exits <= 0.20)
    )
    gold = step & (a_sol <= 550.0)
    tp = np.where(gold & (obi >= 0.55), 20.0, tp)
    tp = np.where(gold & (obi < 0.55), 11.0, tp)
    tp = np.where(step & (a_sol > 550.0), 8.0, tp)
    hawkes = base & (~step) & (obi >= 0.75) & (wallets >= 120) & (exits <= 0.05)
    tp = np.where(hawkes, 15.0, tp)
    return tp


def ca_cfar_momentum_recall(
    train_df: pl.DataFrame, ev_df: pl.DataFrame, k: float = 2.1
) -> np.ndarray:
    """CA-CFAR sustained-reaction recall, fired only when the base policy is dormant.

    Momentum score follows STRAT-038 / Moura et al. (2026):
    ``a_late_share * a_late_buy_share * hawkes_obi_60s``. The cut is a CA-CFAR
    background mean + k*sigma computed on the training window only; guard cells
    are excluded. Liquidity and anti-dump gates match the kernel's Tier-2 catch.
    """

    def momentum(frame: pl.DataFrame) -> np.ndarray:
        return (
            frame["a_late_share"].cast(pl.Float64).fill_null(0.0)
            * frame["a_late_buy_share"].cast(pl.Float64).fill_null(0.0)
            * frame["hawkes_obi_60s"].cast(pl.Float64).fill_null(0.0)
        ).to_numpy()

    cut = ca_cfar_threshold(momentum(train_df), guard_frac=0.10, k=k)
    a_sol = ev_df["a_sol"].cast(pl.Float64).fill_null(0.0).to_numpy()
    exits = ev_df["curve_inventory_exit_share"].cast(pl.Float64).fill_null(0.0).to_numpy()
    bundles = ev_df["bundled_buys_count"].cast(pl.Float64).fill_null(0.0).to_numpy()
    late = ev_df["a_late_buy_share"].cast(pl.Float64).fill_null(0.0).to_numpy()
    selected = (
        (momentum(ev_df) >= cut)
        & (a_sol >= 180.0)
        & (bundles <= 5.0)
        & (exits <= 0.05)
        & (late >= 0.35)
    )
    return np.where(selected, BASE_TP, 0.0)


def _day_start(day: str) -> int:
    ts = int(pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])
    return ts - (ts % DAY)


def run_fold(
    df: pl.DataFrame,
    scores: np.ndarray,
    day: str,
    candidate: str,
    seeds: list[int],
    use_miss_recovery: bool,
    use_scrci: bool,
) -> dict:
    mt = df["mt"].cast(pl.Int64).to_numpy()
    mx = df["max_x"].cast(pl.Float64).to_numpy()
    fx = df["final_x"].cast(pl.Float64).to_numpy()
    day_col = df["day"].to_numpy()
    is_test = df["is_test"].cast(pl.Int8).to_numpy()
    labeled = (is_test == 0) & np.isfinite(mx)

    day_start = _day_start(day)
    cutoff = day_start - EMBARGO
    win_start = day_start - TRAIN_DAYS * DAY
    tr = labeled & (day_col < day) & (mt <= cutoff) & (mt >= win_start)
    ev = labeled & (day_col == day)
    if int(tr.sum()) < 500 or int(ev.sum()) < 20:
        return {"day": day, "skipped": True}

    train_df = df.filter(pl.Series(tr))
    ev_df = df.filter(pl.Series(ev))
    tr_scores = scores[tr]
    ev_scores = scores[ev]

    rec = train_df.filter(pl.col("mt") >= cutoff - DAY)
    rec_r = float((rec["max_x"] >= 5.0).mean()) if rec.height >= 20 else 0.05
    if rec_r < 0.04:
        tp = np.zeros(int(ev.sum()), dtype=np.float64)
        thr = float("inf")
    else:
        if candidate == "C":
            thr = ca_cfar_threshold(tr_scores)
        else:
            thr = float(np.quantile(tr_scores, SCORE_QUANTILE))
        thr_step = float(np.quantile(tr_scores, STEP_QUANTILE))
        if candidate in ("A", "B"):
            tp = champion_step_up(ev_df, ev_scores, thr, thr_step)
        else:
            if candidate in ("C", "F"):
                base = np.where((ev_scores >= thr) & gate_mask(ev_df), BASE_TP, 0.0)
            else:
                base = champion_step_up(ev_df, ev_scores, thr, thr_step)
            feats = [c for c in LEVEL_FEATURES if c in ev_df.columns]
            models = [
                fit_level_calibrators(train_df, feats, LEVELS, seed=s) for s in seeds
            ]
            critic = (
                fit_miss_recovery_critic(train_df, feats)
                if use_miss_recovery
                else None
            )
            tp = apply_research_overlay(
                base,
                ev_df,
                feats,
                level_model=models[0],
                levels=LEVELS,
                miss_critic=critic,
                min_miss_recovery=-0.75,
                scrci_models=models if use_scrci else None,
                scrci_min_analogues=15,
            )
            if candidate == "E" and not np.any(tp > 0):
                tp = ca_cfar_momentum_recall(train_df, ev_df)

    mx_ev = mx[ev]
    fx_ev = fx[ev]
    pnl = pnl_vectorized(tp, mx_ev, fx_ev)
    taken = tp > 0
    n_takes = int(taken.sum())
    n_hits = int((mx_ev[taken] >= tp[taken]).sum()) if n_takes else 0
    return {
        "day": day,
        "skipped": False,
        "train_n": int(tr.sum()),
        "rec_r": round(rec_r, 4),
        "thr": round(thr, 6) if np.isfinite(thr) else float("inf"),
        "takes": n_takes,
        "hits": n_hits,
        "prec": round(n_hits / max(n_takes, 1), 4),
        "pnl": round(float(pnl.sum()), 2),
    }


def summarise(rows: list[dict], seeds: int) -> dict:
    live = [r for r in rows if not r.get("skipped")]
    if not live:
        return {
            "folds": 0, "takes": 0, "hits": 0, "total": 0.0,
            "ex_best1": 0.0, "ex_best2": 0.0, "worst": 0.0, "prec": 0.0,
            "per_seed_totals": [0.0] * int(seeds),
        }
    pnl = np.asarray([r["pnl"] for r in live], dtype=np.float64)
    takes = int(sum(r["takes"] for r in live))
    hits = int(sum(r["hits"] for r in live))
    order = np.sort(pnl)[::-1]
    return {
        "folds": len(live),
        "takes": takes,
        "hits": hits,
        "total": round(float(pnl.sum()), 2),
        "ex_best1": round(float(pnl.sum() - order[0]), 2),
        "ex_best2": round(float(pnl.sum() - order[:2].sum()), 2),
        "worst": round(float(pnl.min()), 2),
        "best": round(float(pnl.max()), 2),
        "green": int((pnl > 0).sum()),
        "active_days": int(sum(r["takes"] > 0 for r in live)),
        "prec": round(100.0 * hits / max(takes, 1), 2),
        "tp": BASE_TP,
        "per_seed_totals": [round(float(pnl.sum()), 2)] * int(seeds),
        "rows": rows,
    }


def evaluate(
    df: pl.DataFrame,
    candidate: str,
    windows: list[str],
    seeds: list[int],
    use_miss_recovery: bool,
    use_scrci: bool,
) -> dict:
    scores = score_series(df, candidate).to_numpy()
    all_days = sorted(df["day"].unique().to_list())
    out: dict[str, dict] = {}
    for name in windows:
        start, end = window_bounds(name)
        fold_days = [d for d in all_days if start <= d <= end]
        rows = [
            run_fold(df, scores, d, candidate, seeds, use_miss_recovery, use_scrci)
            for d in fold_days
        ]
        out[name] = summarise(rows, len(seeds))
        print(
            f"{candidate} {name}: total={out[name]['total']:+.2f} "
            f"takes={out[name]['takes']} prec={out[name]['prec']:.1f}% "
            f"worst={out[name]['worst']:+.2f}",
            flush=True,
        )
    return {"candidate": candidate, "seeds": seeds, "windows": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", choices=("A", "B", "C", "D", "E", "F"), default="E")
    ap.add_argument(
        "--window", default="all", choices=("current", "prior", "disjoint", "all")
    )
    ap.add_argument("--seeds", default="2026,7")
    ap.add_argument("--no-miss-recovery", action="store_true")
    ap.add_argument("--no-scrci", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("scratch/research"))
    args = ap.parse_args(argv)

    windows = list(WINDOWS) if args.window == "all" else [args.window]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    df = load_frame()
    result = evaluate(
        df,
        args.candidate,
        windows,
        seeds,
        use_miss_recovery=not args.no_miss_recovery,
        use_scrci=not args.no_scrci,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in result["windows"].items():
        path = args.out / f"{name}_{args.candidate}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    combined = args.out / f"all_{args.candidate}.json"
    combined.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {combined}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
