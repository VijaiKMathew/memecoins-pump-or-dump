"""Walk-forward for the single strongest feature used as an absolute score cut.

The 87-feature GBDT is *worse* than `rep_buyer_rate5` alone in the extreme tail (13.8% vs 16.0%
at 5x on the top decile): logloss optimisation does not care about the tail, but a selection
policy lives or dies there. So score tokens directly by early-buyer wallet reputation and take
those whose score clears an absolute threshold.

Legal: the threshold is a fixed number derived from training days (never a quantile of the
evaluation day's own scores, never a rank, never a per-day cap), and each token is decided alone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import polars as pl

from qaggle.dataset import load_dataset
from qaggle.metric import pnl_vectorized
from qaggle.repo import data_root, processed_root
from qaggle.reputation import regime_conditioned_threshold

DAY = 86400
LEVELS = (5.0, 7.0, 10.0, 15.0)
SCORE = "rep_buyer_rate5"
# training quantiles of the score, i.e. "keep the top q% of training tokens"
QUANTS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.10)

SOURCE_FILES = {
    "fresh": "rep_clean.parquet",
    "fresh30": "rep_clean_30dhist.parquet",
}


def load_source_frame(source: str, root: Path | None = None) -> pl.DataFrame:
    """Load the frame a `--source` choice names (F-27: never silently fall through).

    `fresh` and `fresh30` are distinct on-disk reputation frames; `cache` is the
    deduplicated shared dataset. An explicit `root` resolves to `<root>/data/processed`
    (used by tests); otherwise the QAGGLE_DATA_ROOT-aware `processed_root()` is used.
    """
    if source == "cache":
        return load_dataset()
    if source not in SOURCE_FILES:
        raise ValueError(f"unknown source: {source!r}")
    processed = (root / "data" / "processed") if root is not None else processed_root()
    path = processed / SOURCE_FILES[source]
    df = pl.read_parquet(path)
    print(f"source: {source} reputation frame, path={path}, rows={len(df)}", flush=True)
    return df


def attach_bundle_column(
    df: pl.DataFrame,
    max_bundled_buys: float | None,
    data_dir: Path | None = None,
) -> pl.DataFrame:
    """Attach ``bundled_buys_count`` from the creation CSV when a gate is requested.

    ``max_bundled_buys=None`` or an already-present column is a no-op. The CSV is
    resolved through :func:`qaggle.repo.data_root` (honouring ``QAGGLE_DATA_ROOT``),
    so a run without a local ``data/competition`` copy cannot silently skip the
    gate. A missing file or an unjoinable column raises instead of skipping.
    """
    if max_bundled_buys is None:
        return df
    if "bundled_buys_count" in df.columns:
        return df

    creation_path = (data_dir or data_root()) / "pumpfun_token_creation.csv"
    if not creation_path.is_file():
        raise FileNotFoundError(
            f"bundle gate requested but creation CSV not found: {creation_path}"
        )
    print(f"bundle gate: creation path={creation_path}", flush=True)

    try:
        cre = pl.read_csv(creation_path, columns=["mint", "bundled_buys_count"])
    except pl.exceptions.ColumnNotFoundError as exc:
        raise ValueError(
            f"bundle gate requested but {creation_path} lacks a required "
            "mint/bundled_buys_count column"
        ) from exc
    cre = cre.unique(subset=["mint"])
    out = df.join(cre, on="mint", how="left")
    if "bundled_buys_count" not in out.columns:
        raise ValueError(
            f"bundle gate requested but bundled_buys_count is missing after "
            f"joining {creation_path}"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold-range", default="")
    ap.add_argument("--folds", type=int, default=16)
    ap.add_argument("--score", default=SCORE,
                    help="column name, or a pandas expression like "
                         "'rep_buyer_rate5 * rep_known_share'")
    ap.add_argument("--out-prefix", default="wf_repcut")
    ap.add_argument("--window-days", type=int, default=30)
    ap.add_argument("--drop-col", default="",
                    help="extra exclusion: drop tokens in the top fraction of this column "
                         "(e.g. a_late_buy_share, whose highest bucket is the worst)")
    ap.add_argument("--drop-frac", type=float, default=0.0)
    ap.add_argument("--max-bundled-buys", type=float, default=None,
                    help="optional bundle-overhang gate (e.g. 2 to require bundled_buys_count <= 2)")
    ap.add_argument("--regime-adaptive", action="store_true",
                    help="scale threshold by causal trailing-24h vs 30d market hit rate (fixes F-26 dormancy)")
    ap.add_argument("--source", default="cache", choices=("cache", "fresh", "fresh30"),
                    help="cache = the shared feature dataset; fresh = the rebuilt reputation frame; "
                         "fresh30 = the 30-day-history reputation frame (rep_clean_30dhist.parquet)")
    args = ap.parse_args(argv)
    df = load_source_frame(args.source)
    df = attach_bundle_column(df, args.max_bundled_buys)
    mt = df["mt"].cast(pl.Int64).to_numpy()
    mx = df["max_x"].cast(pl.Float64).to_numpy()
    fx = df["final_x"].cast(pl.Float64).to_numpy()
    if "+" in args.score or "*" in args.score:
        # composite score: pandas expression over the cached columns
        pdf = df.to_pandas()
        score = pdf.eval(args.score).astype("float64").to_numpy()
    else:
        score = df[args.score].cast(pl.Float64).to_numpy()
    labeled = (df["is_test"].cast(pl.Int8).to_numpy() == 0) & np.isfinite(mx)
    day_col = df["day"].to_numpy()
    labeled_days = sorted({d for d, n in zip(day_col, labeled.tolist()) if n and d is not None})
    if args.fold_range:
        a, b = args.fold_range.split(":")
        days = labeled_days[int(a) if a else None:int(b) if b else None]
    else:
        days = labeled_days[-args.folds:]

    bundles = (
        df["bundled_buys_count"].cast(pl.Float64).fill_null(0.0).to_numpy()
        if "bundled_buys_count" in df.columns
        else None
    )

    rows = []
    for day in days:
        day_ts = int(pl.Series([day]).str.to_datetime("%Y-%m-%d").dt.epoch("s")[0])
        day_start = (day_ts // DAY) * DAY
        cutoff = day_start - 7200
        win = day_start - args.window_days * DAY
        train_m = labeled & (day_col < day) & (mt <= cutoff) & (mt >= win)
        ev_m = labeled & (day_col == day)
        if train_m.sum() < 500 or ev_m.sum() < 20:
            continue
        tr_scores = score[train_m]
        tr_scores = tr_scores[np.isfinite(tr_scores)]
        if len(tr_scores) < 100:
            continue
        rec_24h_m = train_m & (mt >= cutoff - DAY)
        mkt_base = float((mx[train_m] >= 5.0).mean())
        mkt_rec = float((mx[rec_24h_m] >= 5.0).mean()) if rec_24h_m.sum() >= 20 else mkt_base
        drop_mask = np.zeros(len(score), dtype=bool)
        if args.drop_col and args.drop_frac > 0 and args.drop_col in df.columns:
            col = df[args.drop_col].cast(pl.Float64).to_numpy()
            tr_c = col[train_m]
            tr_c = tr_c[np.isfinite(tr_c)]
            if len(tr_c) > 50:
                cut = float(np.quantile(tr_c, 1 - args.drop_frac))
                drop_mask = np.isfinite(col) & (col >= cut)
        if args.max_bundled_buys is not None and bundles is not None:
            drop_mask = drop_mask | (bundles > float(args.max_bundled_buys))
        for q in QUANTS:
            if args.regime_adaptive:
                thr = regime_conditioned_threshold(
                    tr_scores, mkt_rate_recent=mkt_rec, mkt_rate_baseline=mkt_base, base_quantile=1.0 - q
                )
            else:
                thr = float(np.quantile(tr_scores, 1 - q))
            sel = ev_m & np.isfinite(score) & (score >= thr) & (~drop_mask)
            ev_idx = np.where(ev_m)[0]
            for L in LEVELS:
                tp = np.where(sel[ev_idx], L, 0.0)
                pnl = pnl_vectorized(tp, mx[ev_idx], fx[ev_idx])
                n = int(sel.sum())
                hits = int((mx[sel] >= L).sum()) if n else 0
                rows.append({"day": day, "q": q, "tp": L, "score": args.score, "thr": thr,
                             "takes": n, "hits": hits,
                             "prec": round(hits / max(n, 1), 4),
                             "pnl": round(float(pnl.sum()), 2)})
    R = pd.DataFrame(rows)
    R.to_csv(f"scratch/{args.out_prefix}_rows.csv", index=False)
    agg = R.groupby(["q", "tp"]).agg(
        folds=("day", "nunique"),
        takes=("takes", "sum"),
        hits=("hits", "sum"),
        total=("pnl", "sum"),
        worst=("pnl", "min"),
        best=("pnl", "max"),
        green=("pnl", lambda s: int((s > 0).sum())),
    ).reset_index()
    eb = []
    for (q, L), g in R.groupby(["q", "tp"]):
        s = g["pnl"].sort_values(ascending=False)
        act = g[g["takes"] > 0]
        worst_idx = g["pnl"].idxmin()
        eb.append({
            "q": q, "tp": L,
            "ex_best1": round(float(g.pnl.sum() - s.iloc[0]), 2),
            "ex_best2": round(float(g.pnl.sum() - s.iloc[:2].sum()), 2),
            "green_active": int((act["pnl"] > 0).sum()),
            "active_days": len(act),
            "worst_day_takes": int(g.loc[worst_idx, "takes"]),
        })
    agg = agg.merge(pd.DataFrame(eb), on=["q", "tp"])
    agg["preset"] = "rep"
    agg["rule"] = "rep"
    agg["takes_day"] = (agg.takes / agg.folds).round(2)
    agg["prec"] = (100 * agg.hits / agg.takes.clip(lower=1)).round(2)
    agg["pnl_per_take"] = (agg.total / agg.takes.clip(lower=1)).round(4)
    agg = agg[agg.takes > 0]
    print(f"=== {args.score} | window {days[0]}..{days[-1]} ({len(days)} folds) ===")
    print(agg.sort_values("total", ascending=False).head(14).to_string(index=False))
    print("\n--- ranked by ex-best-1 ---")
    print(agg.sort_values("ex_best1", ascending=False).head(8).to_string(index=False))
    agg.to_csv(f"scratch/{args.out_prefix}_agg.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
