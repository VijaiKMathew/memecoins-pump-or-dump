"""Fast walk-forward runner (same decisions as exp004, far less overhead).

Optimisations vs tools/eval/experiments/exp004_rep.py:
  1. features built in parallel processes (`--rebuild-features -w 4`)
  2. the joined design matrix is built ONCE and cached with a mtime hash
  3. folds are integer index slices over a precomputed float32 matrix
     (no Polars filtering per fold, no per-fold reputation join rebuild reuse)
  4. one seed per level by default + fixed rounds (early-stopping optional)
  5. optional GPU backends (xgboost cuda / catboost GPU) for large data

Usage:
  uv run python tools/eval/wf_fast.py --days 14 --rebuild-features -w 4
  uv run python tools/eval/wf_fast.py --days 14 --backend xgb-gpu
"""

from __future__ import annotations

import argparse
import hashlib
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
sys.path.insert(0, str(REPO / "tools" / "eval" / "experiments"))

from qaggle.metric import pnl_vectorized  # noqa: E402
from qaggle.repo import data_root  # noqa: E402

LEVELS = (3.0, 5.0, 8.0)
HOLD = 3


def proc_dir() -> Path:
    return REPO / "data" / "processed"


# ---------------------------------------------------------------- features
def _build_one_day(d: str) -> tuple[str, bool]:
    import exp004_rep as E

    root = data_root()
    out = proc_dir() / f"exp004_base_{d}.parquet"
    if out.is_file():
        return d, False
    labels = E.load_labels().filter(pl.col("day") == d).select(["mint", "mt", "max_x", "final_x"])
    test = E.day_of_mt(pl.read_csv(root / "test.csv")).filter(pl.col("day") == d).select(["mint", "mt"])
    mt_rows = pl.concat([
        labels.select(["mint", "mt"]).with_columns(pl.lit(0).alias("is_test")),
        test.select(["mint", "mt"]).with_columns(pl.lit(1).alias("is_test")),
    ])
    if mt_rows.height == 0:
        return d, False
    from qaggle.features import build_day

    snap = build_day(
        mt_rows.select(["mint", "mt"]),
        root / f"day_{d}_pumpfun_all_swaps.parquet",
        root / f"day_{d}_pumpswap_all_swaps.parquet",
        root / "pumpfun_token_creation.csv",
    )
    snap = (
        snap.join(mt_rows, on=["mint", "mt"], how="left")
        .join(labels, on=["mint", "mt"], how="left")
        .with_columns(pl.lit(d).alias("day"))
    )
    proc_dir().mkdir(parents=True, exist_ok=True)
    snap.write_parquet(out)
    return d, True


def rebuild_features(workers: int) -> None:
    import exp004_rep as E

    days = E.tape_days()
    todo = [d for d in days if not (proc_dir() / f"exp004_base_{d}.parquet").is_file()]
    if not todo:
        print(f"features: all {len(days)} days cached")
        return
    t0 = time.time()
    built = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for d, did in ex.map(_build_one_day, todo):
            built += int(did)
    print(f"features: built {built} days in {time.time()-t0:.1f}s with {workers} workers")


# ---------------------------------------------------------------- dataset
def cache_key() -> str:
    h = hashlib.sha256()
    for f in sorted(proc_dir().glob("exp004_base_*.parquet")):
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def load_dataset(use_cache: bool = True) -> pl.DataFrame:
    key = cache_key()
    cache = proc_dir() / f"fast_dataset_{key}.parquet"
    if use_cache and cache.is_file():
        t0 = time.time()
        df = pl.read_parquet(cache)
        print(f"dataset: cache hit {cache.name} ({df.height} rows) in {time.time()-t0:.2f}s")
        return df
    import exp004_rep as E

    t0 = time.time()
    files = sorted(proc_dir().glob("exp004_base_*.parquet"))
    base = pl.concat([pl.read_parquet(f) for f in files])
    labels = E.load_labels()
    days = sorted(set(base["day"].to_list()))
    roster = E.build_roster(days)
    rep = pl.concat([E.reputation_for_day(roster, labels, d) for d in days])
    df = base.join(rep, on=["mint", "day"], how="left")
    before = df.height
    df = df.unique(subset=["mint", "mt"], keep="first", maintain_order=True)
    print(f"dataset: deduped {before} -> {df.height} rows", flush=True)
    df.write_parquet(cache)
    print(f"dataset: built {df.shape} in {time.time()-t0:.1f}s -> {cache.name}")
    return df


NON_FEATURES = {"mint", "mt", "max_x", "final_x", "day", "is_test", "_maxx", "_fx"}


def design_matrix(df: pl.DataFrame):
    feats = [c for c in df.columns if c not in NON_FEATURES]
    X = df.select(feats).to_numpy().astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = df["max_x"].cast(pl.Float32).to_numpy()
    final = df["final_x"].cast(pl.Float32).to_numpy()
    day_codes = df["day"].cast(pl.Categorical).to_physical().to_numpy()
    is_test = df["is_test"].cast(pl.Int8).to_numpy().astype(bool)
    return feats, X, y, final, day_codes, is_test


# ---------------------------------------------------------------- models
THREADS = 4


def cuda_available() -> bool:
    try:
        import xgboost as xgb

        return bool(xgb.build_info().get("USE_CUDA"))
    except Exception:
        return False


def resolve_backend(backend: str) -> str:
    if backend == "xgb-gpu" and not cuda_available():
        print("backend: no CUDA XGBoost found -> falling back to lgbm (CPU)")
        return "lgbm"
    return backend


def make_models(backend: str):
    if backend in ("xgb-gpu", "xgb-cpu"):
        from xgboost import XGBClassifier, XGBRegressor

        device = "cuda" if backend == "xgb-gpu" else "cpu"
        cls = lambda: XGBClassifier(  # noqa: E731
            n_estimators=200, learning_rate=0.05, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=6.0, tree_method="hist",
            device=device, n_jobs=THREADS, eval_metric="logloss",
        )
        reg = lambda: XGBRegressor(  # noqa: E731
            n_estimators=150, learning_rate=0.05, max_depth=4, subsample=0.8,
            reg_lambda=10.0, tree_method="hist", device=device, n_jobs=THREADS,
        )
        return cls, reg
    from lightgbm import LGBMClassifier, LGBMRegressor

    cls = lambda: LGBMClassifier(  # noqa: E731
        n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=60,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=6.0,
        n_jobs=THREADS, verbose=-1, force_row_wise=True,
    )
    reg = lambda: LGBMRegressor(  # noqa: E731
        n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=120,
        reg_lambda=10.0, n_jobs=THREADS, verbose=-1,
    )
    return cls, reg


def fit_predict(cls, reg, X: np.ndarray, y: np.ndarray, final: np.ndarray,
                Xp: np.ndarray, margin: float, quantile: float | None) -> np.ndarray:
    miss_all = np.maximum(final - 1.3, -1.0)
    ev_cols = []
    for L in LEVELS:
        c = cls()
        c.fit(X, (y >= L).astype(int))
        p = c.predict_proba(Xp)[:, 1]
        mask = y < L
        r = reg()
        r.fit(X[mask], miss_all[mask])
        mp = np.clip(r.predict(Xp), -1.0, L - 1.3)
        ev_cols.append(p * (L - 1.3) + (1 - p) * mp)
    ev = np.stack(ev_cols)
    j = ev.argmax(axis=0)
    best = ev.max(axis=0)
    if quantile:
        raise ValueError(
            "quantile thresholds are illegal here: a quantile of the evaluation day's own "
            "scores makes one token's tp depend on which other tokens are in the day "
            "(failure atlas F-01/F-08). Use an absolute margin, or tools/eval/wf_rep.py, "
            "which takes the threshold from a trailing calibration slice."
        )
    return np.where(best > margin, np.array(LEVELS)[j], 0.0)


def _fold_task(args_tuple):
    """Worker: load the cached dataset, fit one fold, return its metrics."""
    cache_path, day_code, margin, quantile, backend, threads = args_tuple
    global THREADS
    THREADS = threads
    backend = resolve_backend(backend)
    df = pl.read_parquet(cache_path)
    feats, X, y, final, day_codes, is_test = design_matrix(df)
    train_mask_all = (~is_test) & np.isfinite(y)
    tr = train_mask_all & (day_codes < day_code)
    ev = day_codes == day_code
    backend = resolve_backend(backend)
    cls, reg = make_models(backend)
    t0 = time.time()
    tp = fit_predict(cls, reg, X[tr], y[tr], final[tr], X[ev], margin, quantile)
    pnl = pnl_vectorized(tp, y[ev], final[ev])
    return {"day": int(day_code), "takes": int((tp > 0).sum()),
            "sum_pnl": float(pnl.sum()), "fit_s": round(time.time() - t0, 2)}


def walk_forward(backend: str, days: int, margin: float, quantile: float | None,
                 workers: int = 1) -> list[dict]:
    df = load_dataset()
    feats, X, y, final, day_codes, is_test = design_matrix(df)
    print(f"matrix: {X.shape} float32 = {X.nbytes/1e6:.1f}MB, {len(feats)} features")
    train_mask_all = (~is_test) & np.isfinite(y)
    uniq = np.unique(day_codes[train_mask_all])
    eval_days = uniq[-days:]
    cache_path = max(proc_dir().glob("fast_dataset_*.parquet"), key=lambda p: p.stat().st_mtime)
    todo = [d for d in eval_days if len(uniq[uniq < d]) >= 5]
    if workers <= 1:
        backend = resolve_backend(backend)
        cls, reg = make_models(backend)
        rows = []
        for d in todo:
            tr = train_mask_all & (day_codes < d)
            ev = day_codes == d
            t0 = time.time()
            tp = fit_predict(cls, reg, X[tr], y[tr], final[tr], X[ev], margin, quantile)
            pnl = pnl_vectorized(tp, y[ev], final[ev])
            rows.append({"day": int(d), "takes": int((tp > 0).sum()),
                         "sum_pnl": float(pnl.sum()), "fit_s": round(time.time() - t0, 2)})
        return rows
    threads = max(1, (os.cpu_count() or 4) // workers)
    tasks = [(str(cache_path), int(d), margin, quantile, backend, threads) for d in todo]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_fold_task, tasks))
    return sorted(rows, key=lambda r: r["day"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--quantile", type=float, default=None)
    ap.add_argument("--backend", choices=("lgbm", "xgb-cpu", "xgb-gpu"), default="lgbm")
    ap.add_argument("--rebuild-features", action="store_true")
    ap.add_argument("-w", "--workers", type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.rebuild_features:
        rebuild_features(args.workers)
    if args.no_cache:
        for f in proc_dir().glob("fast_dataset_*.parquet"):
            f.unlink()
    rows = walk_forward(args.backend, args.days, args.margin, args.quantile, args.workers)
    total = sum(r["sum_pnl"] for r in rows)
    for r in rows:
        print(r)
    print(f"TOTAL {total:+.2f} over {len(rows)} folds | backend={args.backend} "
          f"| wall={time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
