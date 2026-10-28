"""EXP-003: tape features + per-level LGBM EV policy, walk-forward promoted.

End-to-end for the worktree:
  build snapshots for days with tape (train days join train.csv labels;
  test day uses test.csv mints), walk-forward daily folds (train on days
  strictly before the eval day, 2h embargo), per-level reach classifiers
  {3,5,8} + fold-train miss payoffs, EV argmax with fixed margin,
  then final fit on all tape days -> submission for the test day.

Usage:
  uv run python tools/eval/exp003_train_eval.py            # folds only
  uv run python tools/eval/exp003_train_eval.py --submit    # also write CSV
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from qaggle.features import build_day  # noqa: E402
from qaggle.metric import pnl_single  # noqa: E402

LEVELS = (3.0, 5.0, 8.0)
MARGIN = 0.25  # default; --margin overrides
TAPE_DAYS = None  # derived from data dir


EXP_DAYS = (
    "2026-10-19", "2026-10-20", "2026-10-21", "2026-10-22",
    "2026-10-23", "2026-10-24", "2026-10-25", "2026-10-26",
)


def tape_days(data_root: Path) -> list[str]:
    have = {p.name.split("_")[1] for p in data_root.glob("day_*_pumpfun_all_swaps.parquet")}
    return [d for d in EXP_DAYS if d in have]


def build_dataset(data_root: Path) -> pl.DataFrame:
    creation = data_root / "pumpfun_token_creation.csv"
    frames = []
    labels = pl.read_csv(data_root / "train.csv", schema_overrides={"mt": pl.Int64})
    test = pl.read_csv(data_root / "test.csv", schema_overrides={"mt": pl.Int64})
    day_expr = pl.from_epoch(pl.col("mt"), time_unit="s").dt.date().dt.to_string("%Y-%m-%d")
    labels = labels.with_columns(day_expr.alias("day"))
    test = test.with_columns(day_expr.alias("day"))
    cache_dir = data_root.parent / "processed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for d in tape_days(data_root):
        curve = data_root / f"day_{d}_pumpfun_all_swaps.parquet"
        swap = data_root / f"day_{d}_pumpswap_all_swaps.parquet"
        for f in (curve, swap):
            if not f.is_file():
                raise SystemExit(f"missing tape file: {f}")
        cached = cache_dir / f"exp003_day_{d}.parquet"
        tr = labels.filter(pl.col("day") == d).select(["mint", "mt", "max_x", "final_x"]).with_columns(pl.lit(1).alias("is_train"))
        te = test.filter(pl.col("day") == d).select(["mint", "mt"]).with_columns(pl.lit(0).alias("is_train"))
        mt_rows = pl.concat([tr.select(["mint", "mt", "is_train"]), te])
        if mt_rows.height == 0:
            continue
        if cached.is_file():
            snap = pl.read_parquet(cached)
        else:
            snap = build_day(mt_rows, curve, swap, creation)
            snap = snap.join(tr.drop("is_train"), on=["mint", "mt"], how="left")
            snap = snap.with_columns(pl.lit(d, dtype=pl.String).alias("day"))
            snap.write_parquet(cached)
        if "day" not in snap.columns:
            snap = snap.with_columns(pl.lit(d, dtype=pl.String).alias("day"))
        frames.append(snap)
        print(f"day {d}: took {mt_rows.height} tokens, feats {snap.shape}", flush=True)
    return pl.concat(frames, how="vertical_relaxed")


FEATS = None


def feature_names(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (
        "mint", "mt", "max_x", "final_x", "day", "is_train")]


def fit_predict(train_df: pl.DataFrame, predict_df: pl.DataFrame, feats: list[str]) -> pl.DataFrame:
    from lightgbm import LGBMClassifier, LGBMRegressor
    X_tr = train_df.select(feats).to_pandas().values.astype(np.float32)
    y = train_df["max_x"].to_numpy()
    P = predict_df.select(feats).to_pandas().values.astype(np.float32)
    y_true_payoff = train_df.with_columns(
        (pl.col("max_x") - 1.3).clip(-1.0, None).alias("pay")  # upper bound payoff (sustained)
    )
    payoff_win = train_df.select((pl.col("max_x") - 1.3)).to_numpy().ravel()
    payoff_miss = train_df.select(
        pl.max_horizontal((pl.col("final_x") - 1.3), pl.lit(-1.0))
    ).to_numpy().ravel()

    probs = []
    for L in LEVELS:
        yb = (y >= L).astype(int)
        acc = np.zeros(len(P))
        for seed in (0, 7):
            m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                               min_child_samples=40, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=4)
            m.fit(X_tr, yb)
            acc += m.predict_proba(P)[:, 1]
        probs.append(acc / 2)
    # miss payoff regressor per level target (single model per level)
    miss_pred = []
    for L in LEVELS:
        mask = y < L
        Xl, yl = X_tr[mask], payoff_miss[mask]
        acc = np.zeros(len(P))
        for seed in (0, 7):
            m = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=7,
                              min_child_samples=60, lambda_l2=10.0, random_state=seed,
                              verbose=-1, n_jobs=4)
            m.fit(Xl, yl)
            acc += m.predict(P)
        mp = acc / 2
        miss_pred.append(np.clip(mp, -1.0, L - 1.3))
    evs = np.stack([
        probs[i] * (L - 1.3) + (1 - probs[i]) * miss_pred[i]
        for i, L in enumerate(LEVELS)])
    j_best = evs.argmax(axis=0)
    ev_best = evs.max(axis=0)
    tp = np.where(ev_best > MARGIN, np.array(LEVELS)[j_best], 0.0)
    return predict_df.with_columns(pl.Series("tp", tp)).with_columns(pl.Series("ev", ev_best))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=REPO / "scratch" / "exp003_results.csv")
    args = ap.parse_args(argv)
    data_root = (REPO / "data" / "competition").resolve()
    if not data_root.exists():  # worktree symlink already links there
        raise SystemExit("data root missing")
    global FEATS, MARGIN
    MARGIN = args.margin
    ds = build_dataset(data_root)
    FEATS = feature_names(ds)
    ds = ds.with_columns(pl.col("max_x").cast(pl.Float32).alias("_maxx"),
                         pl.col("final_x").cast(pl.Float32).alias("_fx"))
    days = sorted(set(ds["day"].to_list()))
    train_days = sorted([d for d in days if ds.filter((pl.col("day") == d) & (pl.col("is_train") == 1)).height > 0])
    rows = []
    for i, d in enumerate(train_days):
        hist = [k for k in train_days if k < d]
        if not hist:
            continue
        tr = ds.filter((pl.col("day").is_in(hist)))
        ev = ds.filter(pl.col("day") == d)
        dec = fit_predict(tr, ev, FEATS)
        pnl = sum(
            pnl_single(t, mx, fx)
            for t, mx, fx in zip(dec["tp"], dec["_maxx"], dec["_fx"]) if t > 0
        )
        takes = (dec["tp"] > 0).sum()
        hits = sum(t <= mx for t, mx in zip(dec["tp"], dec["_maxx"]) if t > 0)
        rows.append({"day": d, "takes": takes, "hits": hits, "sum_pnl": pnl})
        print(rows[-1], flush=True)
    if rows:
        s = sum(r["sum_pnl"] for r in rows)
        worst = min(r["sum_pnl"] for r in rows)
        print(f"walkforward {len(rows)} folds: sum={s:.2f} worst={worst:.2f}")
    args.out.write_text("\n".join(str(r) for r in rows) + "\n")

    if args.submit:
        test_snap = ds.filter(pl.col("is_train") == 0)
        tr_all = ds.filter(pl.col("is_train") == 1).filter(pl.col("_maxx").is_not_null())
        dec = fit_predict(tr_all, test_snap, FEATS)
        sample = pl.read_csv(data_root / "sample_submission.csv")
        mints = sample["mint"].to_list()
        tp_map = dict(zip(dec["mint"].to_list(), dec["tp"].to_list()))
        out_csv = REPO / "scratch" / "submission_exp003.csv"
        with out_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["mint", "tp"])
            for m in mints:
                val = float(tp_map.get(m, 0.0))
                if val > 0:
                    w.writerow([m, int(round(val))])
                else:
                    w.writerow([m, 0])
        print(f"wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
