"""Full pipeline: base features + full-breadth reputation + creator career,
evaluated with the calibrated multi-level engine and the validation protocol.

Stage 1 (`--build`) writes one cached parquet per tape day with every feature.
Stage 2 (default) runs 14-day walk-forward with N seeds using
`qaggle.model_engine`, prints precision/EV/calibration, and writes a report.

  uv run python tools/eval/full_pipeline.py --build -w 4
  uv run python tools/eval/full_pipeline.py --days 14 --seeds 3 --margin 0.25
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "eval"))

from qaggle.metric import pnl_vectorized  # noqa: E402
from qaggle.model_engine import (  # noqa: E402
    abstention_pass,
    abstention_scores,
    fit_abstention,
    fit_engine,
    predict,
)
from qaggle.repo import data_root  # noqa: E402

LABEL_COLS = {"max_x", "final_x", "tp", "payoff", "_maxx", "_fx", "is_test", "day", "mint", "mt"}
LEVELS = (3.0, 5.0, 8.0, 10.0)


def processed() -> Path:
    return REPO / "data" / "processed"


def tape_days() -> list[str]:
    r = data_root()
    pf = {p.name.split("_")[1] for p in r.glob("day_*_pumpfun_all_swaps.parquet")}
    ps = {p.name.split("_")[1] for p in r.glob("day_*_pumpswap_all_swaps.parquet")}
    out = []
    for d in sorted(pf & ps):
        try:
            pl.read_parquet(r / f"day_{d}_pumpfun_all_swaps.parquet", n_rows=1)
            pl.read_parquet(r / f"day_{d}_pumpswap_all_swaps.parquet", n_rows=1)
            out.append(d)
        except Exception:
            continue
    return out


def load_labels() -> pl.DataFrame:
    r = data_root()
    parts = []
    for name in ("train_archive.csv", "train.csv"):
        p = r / name
        if p.is_file():
            parts.append(pl.read_csv(p).select(["mint", "mt", "max_x", "final_x"]))
    df = pl.concat(parts).unique(subset=["mint"], keep="last")
    return df.with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.date().dt.to_string("%Y-%m-%d").alias("day")
    )


def creation_frame() -> pl.DataFrame:
    r = data_root()
    return pl.read_csv(r / "pumpfun_token_creation.csv").select(["mint", "creator"])


def build_day_full(d: str) -> tuple[str, bool]:
    from qaggle.features import build_day
    from qaggle.reputation import (
        breadth_reputation_features,
        creator_career_features,
        full_breadth_participants,
    )

    out = processed() / f"full_dataset_{d}.parquet"
    if out.is_file():
        return d, False
    r = data_root()
    labels = load_labels()
    day_labels = labels.filter(pl.col("day") == d).select(["mint", "mt", "max_x", "final_x"])
    test = pl.read_csv(r / "test.csv", schema_overrides={"mt": pl.Int64}).with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.date().dt.to_string("%Y-%m-%d").alias("day")
    ).filter(pl.col("day") == d).select(["mint", "mt"])
    rows = pl.concat([
        day_labels.select(["mint", "mt"]).with_columns(pl.lit(0).alias("is_test")),
        test.select(["mint", "mt"]).with_columns(pl.lit(1).alias("is_test")),
    ])
    if rows.height == 0:
        return d, False

    snap = build_day(
        rows.select(["mint", "mt"]),
        r / f"day_{d}_pumpfun_all_swaps.parquet",
        r / f"day_{d}_pumpswap_all_swaps.parquet",
        r / "pumpfun_token_creation.csv",
    )
    ps = pl.read_parquet(r / f"day_{d}_pumpswap_all_swaps.parquet",
                         columns=["mint", "ts_rel", "sol", "signing_wallet", "direction", "base_token"])
    pf = pl.read_parquet(r / f"day_{d}_pumpfun_all_swaps.parquet",
                         columns=["mint", "ts_rel", "sol", "wallet", "direction", "failed"])
    roster = full_breadth_participants(ps, pf)
    breadth = breadth_reputation_features(roster, labels.select(["mint", "mt", "max_x"]), cutoff_mt=dict(
        zip(rows["mint"].to_list(), rows["mt"].to_list())
    ))
    cr = creation_frame()
    tok = rows.select(["mint", "mt"]).join(cr, on="mint", how="left").with_columns(pl.col("creator").fill_null(""))
    lab_creator = labels.join(cr, on="mint", how="left").with_columns(pl.col("creator").fill_null(""))
    career = creator_career_features(tok, lab_creator.select(["mint", "creator", "mt", "max_x"]))

    full = (
        snap.join(rows, on=["mint", "mt"], how="left")
        .join(breadth, on="mint", how="left")
        .join(career, on="mint", how="left")
        .join(day_labels, on=["mint", "mt"], how="left")
        .with_columns(pl.lit(d).alias("day"))
    )
    full.write_parquet(out)
    return d, True


def build_all(workers: int) -> None:
    days = tape_days()
    todo = [d for d in days if not (processed() / f"full_dataset_{d}.parquet").is_file()]
    print(f"build: {len(todo)} of {len(days)} days missing")
    if not todo:
        return
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        done = sum(int(ok) for _, ok in ex.map(build_day_full, todo))
    print(f"build: {done} days in {time.time()-t0:.1f}s")


def load_full() -> pl.DataFrame:
    files = sorted(processed().glob("full_dataset_*.parquet"))
    if not files:
        raise SystemExit("no full_dataset caches; run --build first")
    df = pl.concat([pl.read_parquet(f) for f in files])
    feats = [c for c in df.columns if c not in LABEL_COLS]
    leaked = LABEL_COLS & set(feats)
    assert not leaked, f"label columns leaked into features: {leaked}"
    return df


def feature_cols(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in LABEL_COLS]


def decide_gain(pred: pl.DataFrame, levels: tuple[float, ...], margin: float) -> tuple[np.ndarray, np.ndarray]:
    """EV with the contractual worst-case miss (-1) instead of the regressor.

    gain_L = p_L*(L-1.3) - (1-p_L)*1.0 ; argmax, take iff max gain > margin.
    This is the level-specific break-even rule and lets high-tp levels win
    when their calibrated probability is strong (their p-signal is the best).
    Returns (tp array, per-row selected level array).
    """
    lv = np.array(levels, dtype=np.float64)
    p = np.column_stack([pred[f"p_{int(L)}"].to_numpy() for L in lv])
    gains = p * (lv - 1.3) - (1.0 - p) * 1.0
    j = gains.argmax(axis=1)
    best = gains[np.arange(len(j)), j]
    take = best > float(margin)
    tp = np.where(take, lv[j], 0.0)
    return tp.astype(np.int64), lv[j]


def decide_regressor(pred: pl.DataFrame, levels: tuple[float, ...], margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Engine's own rule: best_ev > margin -> best_level. Returns (tp, level)."""
    lv = np.array(levels, dtype=np.float64)
    best_ev = pred["best_ev"].to_numpy()
    best_level = pred["best_level"].to_numpy()
    take = best_ev > float(margin)
    return np.where(take, best_level, 0.0).astype(np.int64), best_level


def breakeven(level: float) -> float:
    """p* solving p*(L-1.3) - (1-p)*1.0 = 0."""
    return 1.0 / (float(level) - 1.3)


def trailing_calibration(
    labelled: pl.DataFrame, eval_day: str, n_days: int = 7
) -> tuple[pl.DataFrame, list[str]]:
    """Last ``n_days`` labelled days strictly before ``eval_day``.

    Raises if the eval day leaked into the calibration slice.  Every
    threshold/quantile/AUC computed downstream comes from here only.
    """
    hist_days = [d for d in sorted(labelled["day"].unique().to_list()) if d < eval_day]
    if len(hist_days) < 2:
        raise ValueError(f"no labelled history before {eval_day}")
    cal_days = hist_days[-n_days:]
    calib = labelled.filter(pl.col("day").is_in(cal_days))
    if eval_day in set(calib["day"].unique().to_list()):
        raise ValueError(f"calibration slice leaked the eval day {eval_day}")
    return calib, cal_days


def calibration_auc(calib_pred: pl.DataFrame, calib: pl.DataFrame, levels: tuple[float, ...]) -> dict[float, float]:
    """Per-level AUC of p_L on the trailing calibration slice only."""
    from qaggle.model_engine import auc_score

    mx = calib["max_x"].to_numpy()
    return {
        L: auc_score(calib_pred[f"p_{int(L)}"].to_numpy(), (mx >= L).astype(np.int32))
        for L in levels
    }


def decide_rankq(
    pred: pl.DataFrame, calib_pred: pl.DataFrame, levels: tuple[float, ...], q: float
) -> tuple[np.ndarray, np.ndarray]:
    """Trailing-calibration rank cut.

    For each level L the threshold is the q-quantile of p_L over the trailing
    calibration slice (train history only, never the eval day; enforced by
    ``trailing_calibration``).  On the eval day the policy takes the level
    whose p_L exceeds its threshold by the largest margin, tp=0 if none does.

    Legal because the cut is computed from calibration days fixed before the
    eval day is scored and is the same for every eval-day token
    (one-token-one-decision).
    """
    lv = np.array(levels, dtype=np.float64)
    p_cal = np.column_stack([calib_pred[f"p_{int(L)}"].to_numpy() for L in lv])
    thresholds = {L: float(np.quantile(p_cal[:, i], q)) for i, L in enumerate(lv)}
    p_ev = np.column_stack([pred[f"p_{int(L)}"].to_numpy() for L in lv])
    margins = p_ev - np.array([thresholds[L] for L in lv])
    j = margins.argmax(axis=1)
    best = margins[np.arange(len(j)), j]
    take = best > 0.0
    return np.where(take, lv[j], 0.0).astype(np.int64), lv[j]


def decide_budget(
    pred: pl.DataFrame, calib: pl.DataFrame, calib_pred: pl.DataFrame,
    levels: tuple[float, ...], K: int, mt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed absolute per-day take budget.

    Why the budget is legal: the count K is a policy constant chosen before
    the eval day exists; each day exactly K tokens are taken, ranked by a
    score derived only from that token's own snapshot features.  No eval-day
    aggregate (quantile, rank within the day's distribution of *outcomes*, or
    fitted scaling) sets the threshold -- the binding is by *count*, not by
    any stat of the test day.

    Score = p_L* of the level whose calibration-day AUC is highest
    (detected from trailing calibration days only).  Each taken token's tp is
    the level with the largest break-even excess (p_L - breakeven_L); chain
    fallback: tp=8 when no level is finite (a probability saturating below
    every break-even still pays if the level p-signal is the strongest, so we
    fall back to tp=8 rather than skip).
    """
    from qaggle.model_engine import auc_score

    lv = np.array(levels, dtype=np.float64)
    mx_cal = calib["max_x"].to_numpy()
    aucs = np.array([
        auc_score(calib_pred[f"p_{int(L)}"].to_numpy(), (mx_cal >= L).astype(np.int32))
        for L in lv
    ])
    if not np.isfinite(aucs).all():
        aucs = np.where(np.isfinite(aucs), aucs, -np.inf)
    score_idx = int(np.argmax(aucs))
    score_level = lv[score_idx]
    score = pred[f"p_{int(score_level)}"].to_numpy()

    order = np.lexsort((mt, -score))
    K = max(0, min(int(K), len(order)))
    chosen = order[:K]

    be = np.array([breakeven(L) for L in lv])
    p_ev = np.column_stack([pred[f"p_{int(L)}"].to_numpy() for L in lv])
    excess = p_ev - be
    j = excess.argmax(axis=1)
    lvl = lv[j]
    fallback = ~np.isfinite(excess[np.arange(len(j)), j])
    lvl[fallback] = 8.0

    tp = np.zeros(len(score), dtype=np.int64)
    tp[chosen] = lvl[chosen].astype(np.int64)
    levels_arr = np.zeros(len(score), dtype=np.float64)
    levels_arr[chosen] = lvl[chosen]
    return tp, levels_arr


def gate_abstain(
    ctx: dict,
    tp: np.ndarray,
    selected_levels: np.ndarray,
    min_abstain_p: float,
) -> np.ndarray:
    """Apply the abstention head to a policy decision; drop gated-out takes."""
    if not tp.max(initial=0):
        return tp
    head = ctx["heads"]
    scores = ctx["abst_scores"]
    keep = abstention_pass(head, scores, selected_levels, min_abstain_p)
    tp = tp.copy()
    tp[~keep] = 0
    return tp


def matrix_configs() -> list[dict]:
    return [
        {"policy": "regressor", "margin": 0.0},
        {"policy": "regressor", "margin": 0.25},
        {"policy": "gain", "margin": 0.0},
        {"policy": "gain", "margin": 0.25},
        *[{"policy": "rankq", "q": q} for q in (0.98, 0.99, 0.995)],
        *[{"policy": "budget", "K": K} for K in (2, 5, 8)],
        *[{"policy": "budget", "K": K, "abstain": True, "min_abstain_p": 0.0} for K in (2, 5, 8)],
        *[{"policy": "budget", "K": K, "abstain": True, "min_abstain_p": m} for K, m in ((5, 0.7), (8, 0.7))],
        *[{"policy": "rankq", "q": q, "abstain": True, "min_abstain_p": 0.0} for q in (0.99, 0.995)],
        *[{"policy": "gain", "margin": m, "abstain": True, "min_abstain_p": 0.0} for m in (0.0, 0.25)],
    ]


def config_label(cfg: dict) -> str:
    if cfg["policy"] == "rankq":
        s = f"rankq q={cfg['q']}"
    elif cfg["policy"] == "budget":
        s = f"budget K={cfg['K']}"
    else:
        s = f"{cfg['policy']} margin={cfg['margin']}"
    if cfg.get("abstain"):
        s += f" +abstain(min={cfg.get('min_abstain_p', 0.0):g})"
    return s


def apply_policy(cfg: dict, ctx: dict) -> np.ndarray:
    levels = ctx["levels"]
    if cfg["policy"] == "regressor":
        tp, lvl = decide_regressor(ctx["pred"], levels, cfg["margin"])
    elif cfg["policy"] == "gain":
        tp, lvl = decide_gain(ctx["pred"], levels, cfg["margin"])
    elif cfg["policy"] == "rankq":
        tp, lvl = decide_rankq(ctx["pred"], ctx["calib_pred"], levels, cfg["q"])
    elif cfg["policy"] == "budget":
        tp, lvl = decide_budget(ctx["pred"], ctx["calib"], ctx["calib_pred"], levels, cfg["K"], ctx["mt"])
    else:
        raise ValueError(f"unknown policy {cfg['policy']}")
    if cfg.get("abstain"):
        tp = gate_abstain(ctx, tp, lvl, float(cfg.get("min_abstain_p", 0.0)))
    return tp


def evaluate_matrix(
    days: int, seeds: int, configs: list[dict], out: Path
) -> dict:
    """One engine fit per (seed, fold); every policy evaluated on top of it."""
    df = load_full()
    feats = feature_cols(df)
    print(f"dataset: {df.shape}, {len(feats)} features, {df['day'].n_unique()} days")
    labelled = df.filter(pl.col("max_x").is_not_null())
    uniq = sorted(labelled["day"].unique().to_list())
    eval_days = uniq[-days:]

    stats = {i: {"daily": {}, "takes": [0] * seeds, "hits": [0] * seeds}
             for i in range(len(configs))}
    n_folds = 0
    for seed in range(seeds):
        for d in eval_days:
            hist = [k for k in uniq if k < d]
            if len(hist) < 5:
                continue
            train = labelled.filter(pl.col("day").is_in(hist))
            ev = df.filter(pl.col("day") == d)
            engine = fit_engine(train, feats, levels=LEVELS, seed=seed)
            pred = predict(engine, ev)
            calib, cal_days = trailing_calibration(labelled, d, 7)
            calib_pred = predict(engine, calib)
            heads = fit_abstention(engine, calib)
            ctx = {
                "levels": LEVELS,
                "pred": pred,
                "calib_pred": calib_pred,
                "calib": calib,
                "heads": heads,
                "abst_scores": abstention_scores(engine, heads, ev, pred=pred),
                "mt": ev["mt"].to_numpy().astype(np.float64),
                "mx": ev["max_x"].fill_null(0.0).to_numpy(),
                "fx": ev["final_x"].fill_null(0.0).to_numpy(),
            }
            mx, fx = ctx["mx"], ctx["fx"]
            for i, cfg in enumerate(configs):
                tp = apply_policy(cfg, ctx).astype(float)
                pnl = pnl_vectorized(tp, mx, fx)
                st = stats[i]
                st["daily"].setdefault(d, [0.0] * seeds)[seed] += float(pnl.sum())
                st["takes"][seed] += int((tp > 0).sum())
                st["hits"][seed] += int(((tp > 0) & (tp <= mx)).sum())
            n_folds += 1
            print(f"fit seed={seed} day={d} calib={cal_days[0]}..{cal_days[-1]} done",
                  flush=True)

    results = []
    for i, cfg in enumerate(configs):
        st = stats[i]
        seed_totals = [round(sum(day_seeds), 2) for day_seeds in
                       zip(*(st["daily"][d] for d in st["daily"]))]
        day_means = [float(np.mean(st["daily"][d])) for d in st["daily"]]
        takes = int(np.sum(st["takes"]))
        hits = int(np.sum(st["hits"]))
        n_obs = max(seeds, 1)
        results.append({
            "label": config_label(cfg),
            "config": cfg,
            "takes": takes // n_obs,
            "precision": round(hits / takes, 4) if takes else 0.0,
            "sum_pnl": round(float(np.mean(seed_totals)), 2),
            "seed_totals": seed_totals,
            "worst_day": round(min(day_means), 2) if day_means else 0.0,
            "best_day": round(max(day_means), 2) if day_means else 0.0,
            "daily_mean_by_day": {d: round(float(np.mean(v)), 3)
                                  for d, v in st["daily"].items()},
        })
    report = {"folds": n_folds, "seeds": seeds, "days": eval_days, "results": results}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    _print_table(results)
    return report


def _print_table(results: list[dict]) -> None:
    print(f"{'policy':38s} {'takes':>6s} {'prec':>6s} {'14d sum':>9s} {'worst':>7s} {'best':>7s}")
    for r in results:
        print(f"{r['label']:38s} {r['takes']:6d} {r['precision']:6.1%} "
              f"{r['sum_pnl']:9.2f} {r['worst_day']:7.2f} {r['best_day']:7.2f}")


def evaluate(days: int, seeds: int, margin: float, out: Path, policy: str, **kw: float) -> dict:
    """Single-policy evaluation (kept for CLI/back-compat); same fold code."""
    if policy in ("regressor", "gain"):
        cfg = {"policy": policy, "margin": margin}
    elif policy == "rankq":
        cfg = {"policy": "rankq", "q": float(kw.get("q", 0.99))}
    else:
        cfg = {"policy": "budget", "K": int(kw.get("budget", 5))}
    return evaluate_matrix(days, seeds, [cfg], out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("-w", "--workers", type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--rankq-q", type=float, default=0.99)
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--min-abstain-p", type=float, default=0.0)
    ap.add_argument("--abstain", action="store_true",
                    help="gate takes with the fitted abstention head")
    ap.add_argument("--policy",
                    choices=("regressor", "gain", "rankq", "budget", "matrix"),
                    default="regressor")
    ap.add_argument("--out", type=Path, default=REPO / "scratch" / "full_pipeline_result.json")
    args = ap.parse_args(argv)
    if args.build:
        build_all(args.workers)
    if args.policy == "matrix":
        evaluate_matrix(args.days, args.seeds, matrix_configs(), args.out)
        return 0
    cfg: dict = {"policy": args.policy, "abstain": args.abstain,
                 "min_abstain_p": args.min_abstain_p}
    if args.policy in ("regressor", "gain"):
        cfg["margin"] = args.margin
    elif args.policy == "rankq":
        cfg["q"] = args.rankq_q
    else:
        cfg["K"] = args.budget
    evaluate_matrix(args.days, args.seeds, [cfg], args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
