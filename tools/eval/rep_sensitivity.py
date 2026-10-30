"""Sensitivity of the reputation policy to its own hyperparameters.

The score depends on four knobs: the Bayesian prior weight (`PRIOR_N`), how many resolved prior
tokens make a wallet "known" (`KNOWN_MIN`), how many early buyers count (`TOP_AMM_BUYERS`,
`TOP_CURVE_WALLETS`), and the weight of the best-buyer bonus (`BEST_WEIGHT`). A policy that only
works at one setting of those knobs is a knife edge; this re-measures the walk-forward across
them so the promotion can be judged on a plateau rather than a peak.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "notebooks" / "kernels"))

import numpy as np
import pandas as pd
import polars as pl
import reputation_policy as RP

from qaggle.metric import pnl_vectorized
from qaggle.repo import repo_root
from qaggle.windows import DISJOINT_FOLDS

BASE = {"PRIOR_N": RP.PRIOR_N, "KNOWN_MIN": RP.KNOWN_MIN, "TOP_AMM_BUYERS": RP.TOP_AMM_BUYERS,
            "TOP_CURVE_WALLETS": RP.TOP_CURVE_WALLETS}

CONFIGS: list[tuple[str, dict]] = [
    ("base", {}),
    ("prior5", {"PRIOR_N": 5.0}),
    ("prior20", {"PRIOR_N": 20.0}),
    ("prior50", {"PRIOR_N": 50.0}),
    ("known2", {"KNOWN_MIN": 2}),
    ("known5", {"KNOWN_MIN": 5}),
    ("amm4", {"TOP_AMM_BUYERS": 4}),
    ("amm16", {"TOP_AMM_BUYERS": 16}),
    ("curve1", {"TOP_CURVE_WALLETS": 1}),
    ("curve6", {"TOP_CURVE_WALLETS": 6}),
]

BONUS = (0.0, 0.05, 0.1, 0.2, 0.5)


def build_frame(cfg: dict) -> pl.DataFrame:
    for k, v in cfg.items():
        setattr(RP, k, v)
    days = RP.find_days()
    labels = RP.load_labels()
    roster = RP.build_roster(days)
    rep = RP.reputation_by_day(roster, labels, days)
    test = pl.read_csv(Path(RP.DATA) / "test.csv").select(["mint", "mt"]).with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.strftime("%Y-%m-%d").alias("day"))
    test_l = test.with_columns(
        pl.lit(None).cast(pl.Float64).alias("max_x"),
        pl.lit(None).cast(pl.Float64).alias("final_x"),
        pl.lit(1).cast(pl.Int8).alias("is_test"),
    ).select(["mint", "mt", "max_x", "final_x", "day", "is_test"])
    train_l = labels.select(["mint", "mt", "max_x", "final_x", "day"]).with_columns(
        pl.lit(0).cast(pl.Int8).alias("is_test")
    )
    out = pl.concat([train_l, test_l], how="vertical")
    out = out.join(rep, on=["mint", "day"], how="left")
    return out


def measure(df: pl.DataFrame, score: str, q: float = 0.002, tp: float = 5.0,
            folds: int = 37, window_days: int = 30) -> dict:
    mt = df["mt"].cast(pl.Int64).to_numpy()
    mx = df["max_x"].cast(pl.Float64).to_numpy()
    fx = df["final_x"].cast(pl.Float64).to_numpy()
    pdf = df.select(["rep_buyer_rate5", "rep_best_buyer_rate5"]).to_pandas()
    s = pdf.eval(score).astype("float64").to_numpy()
    labeled = (df["is_test"].cast(pl.Int8).to_numpy() == 0) & np.isfinite(mx)
    day_col = df["day"].to_numpy()
    days = sorted({d for d, n in zip(day_col, labeled.tolist()) if n and d is not None})
    all_rows, oos_rows = [], []
    primary_days = days[-folds:]
    needed = folds + DISJOINT_FOLDS
    disjoint_days = days[-needed:-folds] if len(days) >= needed else []
    primary_set = set(primary_days)
    for day in sorted(primary_set | set(disjoint_days)):
        day_ts = int(pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])
        day_start = (day_ts // 86400) * 86400
        train_m = labeled & (day_col < day) & (mt <= day_start - 7200) & (mt >= day_start - window_days * 86400)
        ev_m = labeled & (day_col == day)
        if train_m.sum() < 500 or ev_m.sum() < 20:
            continue
        tr = s[train_m]
        tr = tr[np.isfinite(tr)]
        if len(tr) < 100:
            continue
        thr = float(np.quantile(tr, 1 - q))
        sel = ev_m & np.isfinite(s) & (s >= thr)
        idx = np.where(ev_m)[0]
        tpv = np.where(sel[idx], tp, 0.0)
        pnl = float(pnl_vectorized(tpv, mx[idx], fx[idx]).sum())
        rec = {"day": day, "takes": int(sel.sum()),
               "hits": int((mx[sel] >= tp).sum()) if sel.any() else 0, "pnl": pnl}
        if day in primary_set:
            all_rows.append(rec)
        else:
            oos_rows.append(rec)
    A = pd.DataFrame(all_rows)
    O = pd.DataFrame(oos_rows)
    if A.empty:
        return {}
    prec = 100 * A.hits.sum() / max(A.takes.sum(), 1)
    oos_total = float(O.pnl.sum()) if not O.empty else 0.0
    oex = (float(O.pnl.sum() - O.pnl.sort_values(ascending=False).iloc[0]) if not O.empty else 0.0)
    act = A[A.takes > 0]
    return {"total": round(A.pnl.sum(), 2), "oos": round(oos_total, 2), "prec": round(prec, 2),
            "ex_best1": round(A.pnl.sum() - A.pnl.sort_values(ascending=False).iloc[0], 2),
            "oos_ex_best1": round(oex, 2), "takes": int(A.takes.sum()), "hits": int(A.hits.sum()),
            "green_active": int((act.pnl > 0).sum()), "active": len(act), "worst": round(A.pnl.min(), 2)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold-range", default="-37:")
    ap.add_argument("--out", type=Path, default=Path("scratch/rep_sensitivity.csv"))
    args = ap.parse_args(argv)
    rows = []
    for name, delta in CONFIGS:
        cfg = copy.deepcopy(BASE)
        cfg.update(delta)
        t0 = time.time()
        df = build_frame(cfg)
        for bonus in BONUS:
            score = "rep_buyer_rate5" if bonus == 0 else f"rep_buyer_rate5 + {bonus} * rep_best_buyer_rate5"
            res = measure(df, score)
            if res:
                rows.append({"config": name, "bonus": bonus, **res})
        print(f"  {name} done ({time.time()-t0:.0f}s): "
              f"{rows[-1]['total']:+.2f} total, {rows[-1]['prec']:.1f}% prec, "
              f"ex_best1 {rows[-1]['ex_best1']:+.2f}, oos {rows[-1]['oos']:+.2f}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(repo_root() / args.out, index=False)
    print("\n=== sensitivity (tp=5, top 0.2%) ===")
    print(R[R.bonus == 0.1].to_string(index=False))
    print("\n=== best-buyer bonus sweep at the base config ===")
    print(R[R.config == "base"].to_string(index=False))
    ok = R[(R.total > 0) & (R.ex_best1 >= 0) & (R.oos > 0) & (R.prec >= 21.3) & (R.takes >= 30)
           & (R.hits >= 5)]
    print(f"\n{len(ok)}/{len(R)} settings clear the promotion criteria -> "
          f"{'PLATEAU' if len(ok) >= len(R) * 0.6 else 'KNIFE EDGE'}")
    return 0


if __name__ == "__main__":

    raise SystemExit(main())
