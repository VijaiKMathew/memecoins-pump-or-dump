"""Legal current-regime feature screen (P1-1).

For each candidate feature, evaluate the last `recent_folds` labeled days and the
`earlier_folds` days immediately before them. On every fold day the buy cut is the
99.8th percentile of the feature over the trailing 30-day training window
(`mt <= day_start - 7200`), so the threshold never sees the evaluation day. Tokens
at or above the cut are taken at `tp=5` and scored with `qaggle.metric`.

This is a screen, not a promotion gate: a row marked `candidate` still has to pass
the two-window and promotion gates before it can change the champion policy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import polars as pl

from qaggle.dataset import load_dataset
from qaggle.metric import pnl_vectorized

DAY = 86400
THRESHOLD_Q = 0.998
MIN_PREC = 21.3
DEFAULT_TP = 5.0
NON_FEATURES = frozenset(
    {"mint", "mt", "day", "max_x", "final_x", "is_test", "_maxx", "_fx"}
)
SPECIAL_REASONS = frozenset({"missing_feature", "insufficient_days"})
DEFAULT_FEATURES = (
    "rep_hit8_wmean",
    "a_late_share",
    "c_sol_buy_share",
    "a_sol_sell",
    "rep_buyer_rate5",
    "rep_best_buyer_rate5",
    "rep_known_share",
    "a_sol",
    "a_n",
    "c_duration",
    "bundled_buys_count",
)
COLUMNS = [
    "feature",
    "recent_total",
    "recent_takes",
    "recent_hits",
    "recent_prec",
    "recent_active",
    "recent_ex_best1",
    "recent_worst",
    "earlier_total",
    "earlier_takes",
    "earlier_hits",
    "earlier_prec",
    "earlier_active",
    "earlier_ex_best1",
    "earlier_worst",
    "candidate",
    "reason",
]


def _empty_metrics() -> dict:
    return {
        "total": 0.0,
        "takes": 0,
        "hits": 0,
        "prec": 0.0,
        "active": 0,
        "ex_best1": 0.0,
        "worst": 0.0,
    }


def _aggregate(records: list[dict]) -> dict:
    if not records:
        return _empty_metrics()
    totals = [r["total"] for r in records]
    takes = sum(r["takes"] for r in records)
    hits = sum(r["hits"] for r in records)
    total = float(sum(totals))
    return {
        "total": total,
        "takes": takes,
        "hits": hits,
        "prec": 100.0 * hits / takes if takes else 0.0,
        "active": sum(1 for r in records if r["takes"] > 0),
        "ex_best1": total - max(totals),
        "worst": min(totals),
    }


def _evaluate_days(
    days: list[str],
    *,
    feature_values: np.ndarray,
    labeled: np.ndarray,
    mt: np.ndarray,
    max_x: np.ndarray,
    final_x: np.ndarray,
    day_values: np.ndarray,
    tp: float,
    window_days: int,
    embargo_sec: int,
    min_train: int,
    min_eval: int,
) -> list[dict]:
    records = []
    finite = np.isfinite(feature_values)
    for day in days:
        day_start = int(np.datetime64(day, "s").astype("int64"))
        cutoff = day_start - embargo_sec
        window_start = cutoff - window_days * DAY
        train = (
            labeled
            & finite
            & (day_values < day)
            & (mt <= cutoff)
            & (mt >= window_start)
        )
        if int(train.sum()) < min_train:
            continue
        threshold = float(np.nanquantile(feature_values[train], THRESHOLD_Q))
        if not np.isfinite(threshold):
            continue
        ev = labeled & (day_values == day) & finite
        if int(ev.sum()) < min_eval:
            continue
        selected = feature_values[ev] >= threshold
        tps = np.where(selected, tp, 0.0)
        pnl = pnl_vectorized(tps, max_x[ev], final_x[ev])
        records.append(
            {
                "day": day,
                "total": float(pnl.sum()),
                "takes": int(selected.sum()),
                "hits": int(((max_x[ev] >= tp) & selected).sum()),
            }
        )
    return records


def _row(feature: str, recent: dict, earlier: dict, reason: str | None = None) -> dict:
    candidate = (
        reason is None
        and recent["total"] > 0
        and recent["prec"] >= MIN_PREC
        and recent["takes"] >= 5
        and recent["ex_best1"] >= 0
        and earlier["total"] > 0
    )
    if candidate:
        reason = "candidate"
    elif reason is None:
        if recent["total"] <= 0:
            reason = "recent_total<=0"
        elif recent["prec"] < MIN_PREC:
            reason = f"recent_prec<{MIN_PREC}%"
        elif recent["takes"] < 5:
            reason = "recent_takes<5"
        elif recent["ex_best1"] < 0:
            reason = "recent_ex_best1<0"
        else:
            reason = "earlier_total<=0"
    return {
        "feature": feature,
        "recent_total": round(recent["total"], 2),
        "recent_takes": recent["takes"],
        "recent_hits": recent["hits"],
        "recent_prec": round(recent["prec"], 2),
        "recent_active": recent["active"],
        "recent_ex_best1": round(recent["ex_best1"], 2),
        "recent_worst": round(recent["worst"], 2),
        "earlier_total": round(earlier["total"], 2),
        "earlier_takes": earlier["takes"],
        "earlier_hits": earlier["hits"],
        "earlier_prec": round(earlier["prec"], 2),
        "earlier_active": earlier["active"],
        "earlier_ex_best1": round(earlier["ex_best1"], 2),
        "earlier_worst": round(earlier["worst"], 2),
        "candidate": candidate,
        "reason": reason,
    }


def scan_feature(
    df: pl.DataFrame,
    feature: str,
    *,
    tp: float = DEFAULT_TP,
    recent_folds: int = 20,
    earlier_folds: int = 20,
    window_days: int = 30,
    embargo_sec: int = 7200,
    min_train: int = 500,
    min_eval: int = 30,
) -> dict:
    """Screen one feature over the recent and disjoint earlier fold windows."""
    if feature in NON_FEATURES:
        raise ValueError(f"{feature!r} is not a feature (label/identifier column)")
    if feature not in df.columns:
        return _row(feature, _empty_metrics(), _empty_metrics(), reason="missing_feature")

    labeled = (
        (df["is_test"].cast(pl.Int8).to_numpy() == 0)
        & np.isfinite(df["max_x"].cast(pl.Float64).to_numpy())
        & np.isfinite(df["final_x"].cast(pl.Float64).to_numpy())
    )
    days = sorted({str(d) for d in df["day"].to_numpy()[labeled] if d is not None})
    if len(days) < recent_folds + earlier_folds:
        return _row(feature, _empty_metrics(), _empty_metrics(), reason="insufficient_days")

    recent_days = days[-recent_folds:]
    earlier_days = days[-(recent_folds + earlier_folds):-recent_folds]

    common = {
        "feature_values": df[feature].cast(pl.Float64).to_numpy(),
        "labeled": labeled,
        "mt": df["mt"].cast(pl.Int64).to_numpy(),
        "max_x": df["max_x"].cast(pl.Float64).to_numpy(),
        "final_x": df["final_x"].cast(pl.Float64).to_numpy(),
        "day_values": df["day"].to_numpy(),
        "tp": tp,
        "window_days": window_days,
        "embargo_sec": embargo_sec,
        "min_train": min_train,
        "min_eval": min_eval,
    }
    recent = _aggregate(_evaluate_days(recent_days, **common))
    earlier = _aggregate(_evaluate_days(earlier_days, **common))
    return _row(feature, recent, earlier)


def scan_features(
    df: pl.DataFrame,
    features: list[str] | None = None,
    **kwargs,
) -> list[dict]:
    """Screen several features, ranked by recent-window total PnL."""
    chosen = list(features) if features is not None else list(DEFAULT_FEATURES)
    invalid = sorted(set(chosen) & NON_FEATURES)
    if invalid:
        raise ValueError(f"not a feature (label/identifier column): {', '.join(invalid)}")
    rows = [scan_feature(df, feature, **kwargs) for feature in chosen]
    rows.sort(
        key=lambda row: (row["reason"] in SPECIAL_REASONS, -row["recent_total"])
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default=",".join(DEFAULT_FEATURES),
                    help="comma-separated feature names")
    ap.add_argument("--tp", type=float, default=DEFAULT_TP)
    ap.add_argument("--recent-folds", type=int, default=20)
    ap.add_argument("--earlier-folds", type=int, default=20)
    ap.add_argument("--window-days", type=int, default=30)
    ap.add_argument("--embargo-sec", type=int, default=7200)
    ap.add_argument("--min-train", type=int, default=500)
    ap.add_argument("--min-eval", type=int, default=30)
    ap.add_argument("--out", default="scratch/regime_feature_scan.csv")
    args = ap.parse_args(argv)

    features = [f.strip() for f in args.features.split(",") if f.strip()]
    invalid = sorted(set(features) & NON_FEATURES)
    if invalid:
        ap.error(f"not a feature (label/identifier column): {', '.join(invalid)}")
    df = load_dataset()
    rows = scan_features(
        df,
        features,
        tp=args.tp,
        recent_folds=args.recent_folds,
        earlier_folds=args.earlier_folds,
        window_days=args.window_days,
        embargo_sec=args.embargo_sec,
        min_train=args.min_train,
        min_eval=args.min_eval,
    )

    table = pl.DataFrame(rows, schema=COLUMNS) if rows else pl.DataFrame(schema={c: pl.Utf8 for c in COLUMNS})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(out)

    print(f"features={len(rows)} tp={args.tp:g} window={args.window_days}d "
          f"recent={args.recent_folds} earlier={args.earlier_folds}")
    print(table.head(10).to_pandas().to_string(index=False))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
