"""Legal walk-forward evaluator for the EV policy (per-token take-profit selection).

Fixes the two defects in tools/eval/wf_fast.py:
  1. no test-set quantiles - the buy rule is an absolute EV margin, so a token's tp never
     depends on which other tokens are in the day (one token, one decision);
  2. the training window is the real one - 30 days ending 2h before the fold day.

Research levers exposed as config flags:
  levels          take-profit levels the EV selector may choose from
  scrci           dual-critic gate: both EV estimators must clear tau* with a positive seed LCB
  tau_star        EV hurdle
  excl_age_q      drop the fastest q fraction by age_s (instant curve fills hit 1.15% vs 7.31%)
  excl_dev_q      drop the largest q fraction by dev_balance (overhang Q4 3.38% vs Q3 6.89%)
  excl_failed_q   drop the largest q fraction by c_failed_share (crowded curve)
  halflife_days   recency sample weighting half-life (0 = off)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import polars as pl

from qaggle.dataset import feature_columns
from qaggle.dataset import load_dataset as load_dataset_shared
from qaggle.ev_engine import fit_dual_estimators, scrci_gate
from qaggle.metric import pnl_vectorized
from qaggle.repo import repo_root

NON_FEATURES = {"mint", "mt", "max_x", "final_x", "day", "is_test", "_maxx", "_fx"}
DAY = 86400

DEFAULT: dict = {
    "levels": (3.0, 5.0, 8.0),
    "scrci": True,
    "tau_star": 0.0,
    "min_analogues": 20,
    "halflife_days": 10.0,
    "window_days": 30,
    "embargo_sec": 7200,
    "excl_age_q": 0.0,
    "excl_dev_q": 0.0,
    "excl_failed_q": 0.0,
    "n_folds": 16,
    "seed": 2026,
}


def load_dataset() -> pl.DataFrame:
    return load_dataset_shared()


def exclusion_mask(train: pl.DataFrame, cfg: dict, eval_frame: pl.DataFrame) -> np.ndarray:
    """Research-derived exclusions; cut points come from the training fold only."""
    keep = np.ones(eval_frame.height, dtype=bool)
    specs = [("age_s", "excl_age_q", "low"), ("dev_balance", "excl_dev_q", "high"),
             ("c_failed_share", "excl_failed_q", "high")]
    for col, key, side in specs:
        q = float(cfg.get(key, 0.0) or 0.0)
        if q <= 0 or col not in train.columns:
            continue
        vals = train[col].cast(pl.Float64).to_numpy()
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        cut = float(np.quantile(vals, q)) if side == "low" else float(np.quantile(vals, 1 - q))
        ev = eval_frame[col].cast(pl.Float64).to_numpy()
        if side == "low":
            keep &= ~(ev <= cut)
        else:
            keep &= ~(ev >= cut)
    return keep


def run_fold(df: pl.DataFrame, cfg: dict, day: str, feat_cols: list[str]) -> dict:
    mt_all = df["mt"].cast(pl.Int64).to_numpy()
    day_ts = int(pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])
    day_start = (day_ts // DAY) * DAY
    labeled = (df["is_test"].cast(pl.Int8).to_numpy() == 0) & np.isfinite(
        df["max_x"].cast(pl.Float64).to_numpy())
    day_col = df["day"].to_numpy()
    cutoff = day_start - float(cfg["embargo_sec"])
    win_start = day_start - float(cfg["window_days"]) * DAY
    tr_mask = labeled & (day_col < day) & (mt_all <= cutoff) & (mt_all >= win_start)
    ev_mask = labeled & (day_col == day)
    if tr_mask.sum() < 500 or ev_mask.sum() < 30:
        return {"day": day, "skipped": True}
    train = df.filter(pl.Series(tr_mask))
    ev = df.filter(pl.Series(ev_mask))

    keep = exclusion_mask(train, cfg, ev)
    ev = ev.filter(pl.Series(keep))

    t0 = time.time()
    est = fit_dual_estimators(
        train.select(["max_x", "final_x", "mt"] + feat_cols),
        tp_levels=tuple(cfg["levels"]),
        feature_cols=feat_cols,
        seed=int(cfg["seed"]),
        recency_halflife_days=float(cfg["halflife_days"]),
        tau_star=float(cfg["tau_star"]),
        min_analogues=int(cfg["min_analogues"]),
    )
    x = ev.select(feat_cols).to_numpy().astype(np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    ev_a, ev_b = est.ev_struct(x), est.ev_direct(x)
    levels = est.levels
    tp = np.zeros(len(x), dtype=np.float64)
    if cfg.get("scrci", True):
        for row in range(len(x)):
            best_lv, best_score = 0.0, float("-inf")
            for k, lv in enumerate(levels):
                if scrci_gate(ev_a[row, k], ev_b[row, k], est.analogue_counts[lv],
                              est.seed_lcb[lv], float(cfg["tau_star"]), int(cfg["min_analogues"])):
                    score = min(ev_a[row, k], ev_b[row, k])
                    if score > best_score:
                        best_lv, best_score = lv, score
            tp[row] = best_lv
    else:
        ev_best = np.minimum(ev_a, ev_b)
        j = ev_best.argmax(axis=1)
        best = ev_best.max(axis=1)
        tp = np.where(best > float(cfg["tau_star"]), np.array(levels)[j], 0.0)

    mx = ev["max_x"].cast(pl.Float64).to_numpy()
    fx = ev["final_x"].cast(pl.Float64).to_numpy()
    pnl = pnl_vectorized(tp, mx, fx)
    takes = tp > 0
    hits = int((mx[takes] >= tp[takes]).sum()) if takes.any() else 0
    return {
        "day": day, "skipped": False, "n": int(len(x)), "takes": int(takes.sum()),
        "hits": hits, "prec": round(hits / max(int(takes.sum()), 1), 4),
        "pnl": round(float(pnl.sum()), 2), "fit_s": round(time.time() - t0, 1),
        "train_n": int(tr_mask.sum()),
    }


def evaluate(cfg: dict, df: pl.DataFrame | None = None) -> dict:
    df = df if df is not None else load_dataset()
    feat_cols = feature_columns(df)
    days = sorted(d for d in df["day"].unique().to_list()
                  if d is not None and (df.filter((pl.col("day") == d)
                                                 & (pl.col("is_test") == 0)).height > 30))
    fold_days = days[-int(cfg["n_folds"]):]
    rows = []
    for d in fold_days:
        r = run_fold(df, cfg, d, feat_cols)
        rows.append(r)
        if not r.get("skipped"):
            print(f"  {d} takes={r['takes']:4d} prec={r['prec']:.3f} pnl={r['pnl']:+8.2f} "
                  f"({r['fit_s']}s)", flush=True)
    live = [r for r in rows if not r.get("skipped")]
    total = sum(r["pnl"] for r in live)
    takes = sum(r["takes"] for r in live)
    hits = sum(r["hits"] for r in live)
    return {
        "total": round(total, 2), "folds": len(live),
        "takes": takes, "takes_day": round(takes / max(len(live), 1), 2),
        "hits": hits, "prec": round(hits / max(takes, 1), 4),
        "green": sum(1 for r in live if r["pnl"] > 0),
        "worst": round(min((r["pnl"] for r in live), default=0.0), 2),
        "best": round(max((r["pnl"] for r in live), default=0.0), 2),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--levels", default="3,5,8")
    ap.add_argument("--scrci", type=int, default=1)
    ap.add_argument("--tau-star", type=float, default=0.0)
    ap.add_argument("--min-analogues", type=int, default=20)
    ap.add_argument("--halflife-days", type=float, default=10.0)
    ap.add_argument("--excl-age-q", type=float, default=0.0)
    ap.add_argument("--excl-dev-q", type=float, default=0.0)
    ap.add_argument("--excl-failed-q", type=float, default=0.0)
    ap.add_argument("--folds", type=int, default=16)
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    cfg = dict(DEFAULT)
    cfg.update({
        "levels": tuple(float(x) for x in args.levels.split(",") if x),
        "scrci": bool(args.scrci), "tau_star": args.tau_star,
        "min_analogues": args.min_analogues, "halflife_days": args.halflife_days,
        "excl_age_q": args.excl_age_q, "excl_dev_q": args.excl_dev_q,
        "excl_failed_q": args.excl_failed_q, "n_folds": args.folds,
    })
    t0 = time.time()
    res = evaluate(cfg)
    res["cfg"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    res["tag"] = args.tag
    print("\n" + json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    print(f"wall={time.time()-t0:.0f}s")
    out = repo_root() / "scratch" / "wf_ev_results.jsonl"
    with out.open("a") as f:
        f.write(json.dumps(res) + "\n")
    print(f"logged -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
