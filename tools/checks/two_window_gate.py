"""Two-window + multi-seed promotion gate (Pending Task P-02).

Prevents promoting any candidate whose walk-forward PnL flips sign between
adjacent windows (e.g., EXP-008 +5.71 recent vs -14.35 earlier; EXP-012 +8.38
recent vs -7.01 earlier) or fails seed consistency.

Usage:
  uv run python tools/checks/two_window_gate.py \
      --recent scratch/wf_repcut_combined_agg.csv \
      --earlier scratch/wf_repcut_oos_full_agg.csv

  uv run python tools/checks/two_window_gate.py \
      --recent-json scratch/full_pipeline_recent.json \
      --earlier-json scratch/full_pipeline_earlier.json
"""

from __future__ import annotations

import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


import argparse
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from qaggle.repo import repo_root
from tools.checks.promotion_gate import COLD_BREAKEVEN


def check_two_windows_summary(
    recent: dict,
    earlier: dict,
    require_ex_best1: bool = True,
    min_positive_seed_fraction: float = 0.66,
) -> list[str]:
    """Validate that a candidate is strictly positive and robust on BOTH windows.

    Parameters
    ----------
    recent : dict
        Summary metrics on the primary/recent window (`total`, `ex_best1`, `takes`,
        `hits`, `prec`, optional `per_seed_totals` or `total_by_seed`).
    earlier : dict
        Summary metrics on the disjoint earlier out-of-sample window.
    """
    reasons: list[str] = []

    rec_total = float(recent.get("total", recent.get("seed_mean", 0.0)))
    ear_total = float(earlier.get("total", earlier.get("seed_mean", 0.0)))

    if rec_total <= 0.0:
        reasons.append(f"recent window total {rec_total:+.2f} <= 0")
    if ear_total <= 0.0:
        reasons.append(f"earlier window total {ear_total:+.2f} <= 0")
    if (rec_total > 0.0) != (ear_total > 0.0):
        reasons.append(f"sign flip across windows: recent {rec_total:+.2f} vs earlier {ear_total:+.2f}")

    if require_ex_best1:
        if "ex_best1" in recent and float(recent["ex_best1"]) < 0.0:
            reasons.append(f"recent ex_best1 {float(recent['ex_best1']):+.2f} < 0")
        if "ex_best1" in earlier and float(earlier["ex_best1"]) < 0.0:
            reasons.append(f"earlier ex_best1 {float(earlier['ex_best1']):+.2f} < 0")

    for tag, win in (("recent", recent), ("earlier", earlier)):
        tp = float(win.get("tp", win.get("level", 5.0)))
        bar = COLD_BREAKEVEN.get(tp)
        if bar is not None and ("prec" in win or "precision" in win):
            raw_p = float(win.get("prec", win.get("precision", 0.0)))
            prec_frac = raw_p / 100.0 if raw_p > 1.0 else raw_p
            if prec_frac < bar:
                reasons.append(f"{tag} precision {prec_frac*100:.2f}% < {bar*100:.1f}% cold bar (tp={tp:g})")

        seed_totals = win.get("per_seed_totals")
        if seed_totals is None and isinstance(win.get("total_by_seed"), dict):
            seed_totals = list(win["total_by_seed"].values())
        if seed_totals:
            arr = np.asarray(seed_totals, dtype=np.float64)
            pos_frac = float((arr > 0.0).mean())
            if pos_frac < min_positive_seed_fraction:
                reasons.append(
                    f"{tag} positive seeds {int((arr > 0.0).sum())}/{len(arr)} "
                    f"({pos_frac:.0%}) < {min_positive_seed_fraction:.0%}"
                )

    return reasons


def _load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "rule" in df.columns and "preset" not in df.columns:
        df = df.rename(columns={"rule": "preset"})
    if "preset" not in df.columns:
        df["preset"] = "rep"
    for col in ("ex_best1", "ex_best2"):
        if col not in df.columns:
            df[col] = 0.0
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recent", type=Path, help="recent/primary walk-forward agg CSV")
    ap.add_argument("--earlier", type=Path, help="disjoint earlier walk-forward agg CSV")
    ap.add_argument("--recent-json", type=Path, help="recent full_pipeline JSON report")
    ap.add_argument("--earlier-json", type=Path, help="disjoint earlier full_pipeline JSON report")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args(argv)

    root = repo_root()

    if args.recent_json and args.earlier_json:
        rec_p = args.recent_json if args.recent_json.is_absolute() else root / args.recent_json
        ear_p = args.earlier_json if args.earlier_json.is_absolute() else root / args.earlier_json
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        ear = json.loads(ear_p.read_text(encoding="utf-8"))
        reasons = check_two_windows_summary(rec, ear)
        if reasons:
            print("TWO-WINDOW GATE FAILED:")
            for r in reasons:
                print(f"  - {r}")
            return 1
        print(
            f"TWO-WINDOW GATE PASSED: recent={rec.get('seed_mean', rec.get('total')):+.2f} "
            f"earlier={ear.get('seed_mean', ear.get('total')):+.2f}"
        )
        return 0

    if not (args.recent and args.earlier):
        ap.error("provide either (--recent and --earlier) CSVs or (--recent-json and --earlier-json)")

    rec_df = _load_csv(args.recent if args.recent.is_absolute() else root / args.recent)
    ear_df = _load_csv(args.earlier if args.earlier.is_absolute() else root / args.earlier)
    key = ["preset", "tp", "q"] if {"preset", "tp", "q"} <= set(rec_df.columns) else ["preset", "tp"]
    ear_indexed = ear_df.set_index(key)

    rows = []
    for _, row in rec_df.sort_values("total", ascending=False).head(args.top).iterrows():
        k = tuple(row[c] for c in key)
        if k not in ear_indexed.index:
            rows.append({
                "candidate": str(k), "recent_total": row.total, "earlier_total": float("nan"),
                "verdict": "rejected", "reasons": "missing in earlier window",
            })
            continue
        ear_row = ear_indexed.loc[k]
        if isinstance(ear_row, pd.DataFrame):
            ear_row = ear_row.iloc[0]
        reasons = check_two_windows_summary(row.to_dict(), ear_row.to_dict())
        rows.append({
            "candidate": str(k),
            "recent_total": float(row.total),
            "earlier_total": float(ear_row.total),
            "recent_ex1": float(row.get("ex_best1", 0.0)),
            "earlier_ex1": float(ear_row.get("ex_best1", 0.0)),
            "verdict": "PASS" if not reasons else "rejected",
            "reasons": "; ".join(reasons),
        })

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    passed = out[out["verdict"] == "PASS"]
    return 0 if len(passed) > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
