"""Dormancy monitor for the champion reputation policy (P0-4).

Prints and writes a per-day table of the champion threshold, the day's max
score, takes/hits/precision/PnL at `tp=5`, the trailing-24h market hit rate,
and whether the policy sat out the day. Alerts on a run of dormant days so a
cold-regime stall (F-26 / R1) cannot go unnoticed.

Legal: thresholds come only from the trailing 30-day training window with the
2h embargo; nothing is derived from the evaluation day's own scores.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import polars as pl

from qaggle.metric import pnl_vectorized
from qaggle.policy import (
    ReputationPolicyConfig,
    apply_reputation_policy,
    calibrate_policy_thresholds,
    compute_reputation_score,
)
from tools.eval.wf_repcut import load_source_frame

DAY = 86400
COLUMNS = [
    "day",
    "thr",
    "max_score",
    "takes",
    "hits",
    "prec",
    "pnl",
    "mkt_rate_24h",
    "dormant",
]


def dormancy_rows(
    df: pl.DataFrame,
    days: list[str] | None = None,
    *,
    n_days: int = 20,
    cfg: ReputationPolicyConfig | None = None,
) -> list[dict]:
    """Build one monitor row per requested labeled day (default: last `n_days`)."""
    cfg = cfg or ReputationPolicyConfig()
    mt = df["mt"].cast(pl.Int64).to_numpy()
    mx = df["max_x"].cast(pl.Float64).to_numpy()
    fx = df["final_x"].cast(pl.Float64).to_numpy()
    is_test = (
        df["is_test"].cast(pl.Int8).to_numpy()
        if "is_test" in df.columns
        else np.zeros(df.height, dtype=np.int8)
    )
    scores = compute_reputation_score(df, cfg=cfg)
    labeled = (is_test == 0) & np.isfinite(mx)
    day_col = df["day"].to_numpy()

    if days is None:
        labeled_days = sorted(
            {d for d, ok in zip(day_col, labeled.tolist()) if ok and d is not None}
        )
        days = labeled_days[-n_days:]

    rows: list[dict] = []
    for day in days:
        day_ts = int(pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])
        day_start = (day_ts // DAY) * DAY
        cutoff = day_start - int(cfg.embargo_sec)
        win_start = day_start - int(cfg.train_window_days) * DAY
        train_m = labeled & (day_col < day) & (mt <= cutoff) & (mt >= win_start)
        ev_m = labeled & (day_col == day)

        tr_scores = scores[train_m]
        thr, thr_step = calibrate_policy_thresholds(tr_scores, cfg=cfg)

        rec_24h_m = train_m & (mt >= cutoff - DAY)
        mkt_base = float((mx[train_m] >= cfg.base_tp).mean()) if train_m.any() else 0.0
        mkt_rate_24h = (
            float((mx[rec_24h_m] >= cfg.base_tp).mean())
            if int(rec_24h_m.sum()) >= 20
            else mkt_base
        )

        ev_idx = np.where(ev_m)[0]
        ev_scores = scores[ev_idx]
        tp = apply_reputation_policy(df[ev_idx], ev_scores, thr, thr_step, cfg=cfg)
        pnl = pnl_vectorized(tp, mx[ev_idx], fx[ev_idx])
        taken = tp > 0
        n_takes = int(taken.sum())
        n_hits = int((mx[ev_idx][taken] >= tp[taken]).sum()) if n_takes else 0
        finite = ev_scores[np.isfinite(ev_scores)]
        max_score = float(finite.max()) if finite.size else float("nan")

        rows.append({
            "day": day,
            "thr": round(float(thr), 6) if np.isfinite(thr) else float("nan"),
            "max_score": round(max_score, 6) if np.isfinite(max_score) else float("nan"),
            "takes": n_takes,
            "hits": n_hits,
            "prec": round(n_hits / max(n_takes, 1), 4),
            "pnl": round(float(pnl.sum()), 2),
            "mkt_rate_24h": round(mkt_rate_24h, 4),
            "dormant": n_takes == 0,
        })
    return rows


def consecutive_dormant_days(rows: list[dict]) -> int:
    """Length of the trailing run of dormant days."""
    streak = 0
    for row in reversed(rows):
        if not row["dormant"]:
            break
        streak += 1
    return streak


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--source", default="fresh30", choices=("fresh", "fresh30", "cache"))
    ap.add_argument("--out", default="scratch/dormancy_monitor.csv")
    ap.add_argument("--consecutive-alert", type=int, default=3)
    ap.add_argument("--fail-on-dormant", action="store_true",
                    help="exit non-zero when the alert fires (default: exit 0)")
    args = ap.parse_args(argv)

    df = load_source_frame(args.source)
    rows = dormancy_rows(df, n_days=args.days)
    table = pd.DataFrame(rows, columns=COLUMNS)
    print(f"=== dormancy monitor | source={args.source} | {len(table)} days ===")
    print(table.to_string(index=False))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {out}")

    streak = consecutive_dormant_days(rows)
    if streak >= args.consecutive_alert:
        print(f"ALERT: {streak} consecutive dormant days (>= {args.consecutive_alert})")
        return 1 if args.fail_on_dormant else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
