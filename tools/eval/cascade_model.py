"""5-Seed Two-Stage LightGBM Cascade Model with Out-of-Time Threshold Calibration.

Rules enforced:
- NO scale_pos_weight!
- 5-seed ensemble averaging to suppress seed variance.
- Stage-1 (alive: max_x >= 1.5) fitted once and reusable across target levels K.
- Threshold tau selected strictly on trailing resolved validation fold.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightgbm as lgb
import numpy as np
import polars as pl

from qaggle.metric import pnl_vectorized
from qaggle.repo import repo_root

SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
KILL_BARRIER: float = 1.5
HOLD_CAL_DAYS: int = 5
MAX_TRAIN_ROWS: int = 10_000

LGB_STAGE1_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "n_estimators": 350,
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
    "verbose": -1,
    "n_jobs": 4,
}

LGB_STAGE2_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "n_estimators": 300,
    "learning_rate": 0.035,
    "num_leaves": 15,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 8.0,
    "verbose": -1,
    "n_jobs": 4,
}

NON_FEATURES = {"mint", "mt", "max_x", "final_x", "day", "is_test", "_maxx", "_fx"}


def fit_stage1(X_train: np.ndarray, max_x_train: np.ndarray, seeds: tuple[int, ...] = SEEDS) -> list[lgb.LGBMClassifier]:
    y_alive = (np.asarray(max_x_train) >= KILL_BARRIER).astype(np.int32)
    models = []
    for s in seeds:
        m = lgb.LGBMClassifier(random_state=s, **LGB_STAGE1_PARAMS)
        m.fit(X_train, y_alive)
        models.append(m)
    return models


def fit_stage2(
    X_train: np.ndarray,
    max_x_train: np.ndarray,
    target_tp: float = 5.0,
    seeds: tuple[int, ...] = SEEDS,
) -> list[lgb.LGBMClassifier]:
    mx = np.asarray(max_x_train)
    alive_mask = mx >= KILL_BARRIER
    if alive_mask.sum() < 100:
        alive_mask = np.ones(len(mx), dtype=bool)
    X_sub = X_train[alive_mask]
    y_hit = (mx[alive_mask] >= target_tp).astype(np.int32)
    models = []
    for s in seeds:
        m = lgb.LGBMClassifier(random_state=s, **LGB_STAGE2_PARAMS)
        m.fit(X_sub, y_hit)
        models.append(m)
    return models


def _seed_probs(models: list[lgb.LGBMClassifier], X: np.ndarray) -> np.ndarray:
    return np.stack([m.predict_proba(X)[:, 1] for m in models], axis=0)


def _cascade_stats(p1_seeds: np.ndarray, p2_seeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    per_seed = p1_seeds * p2_seeds
    return per_seed.mean(axis=0), per_seed.std(axis=0)


def predict_cascade_scores(
    stage1_models: list[lgb.LGBMClassifier],
    stage2_models: list[lgb.LGBMClassifier],
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_score, std_score_across_seeds) for epistemic uncertainty gating."""
    per_seed = []
    for m1, m2 in zip(stage1_models, stage2_models):
        p1 = m1.predict_proba(X)[:, 1]
        p2 = m2.predict_proba(X)[:, 1]
        per_seed.append(p1 * p2)
    arr = np.stack(per_seed, axis=0)
    return arr.mean(axis=0), arr.std(axis=0)


def calibrate_hurdle(
    lcb_val: np.ndarray,
    max_x_val: np.ndarray,
    final_x_val: np.ndarray,
    target_tp: float = 5.0,
) -> tuple[float, float]:
    """Pick the hurdle that maximises validation PnL on already-scored trailing days."""
    q_thrs = [float(np.quantile(lcb_val, 1.0 - q / 100.0)) for q in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)]
    grid_thrs = np.linspace(0.12, 0.45, 34).tolist()
    candidates = sorted(set(q_thrs + grid_thrs))

    best_thr = float(np.quantile(lcb_val, 0.99))
    best_pnl = -1e9
    for thr in candidates:
        takes = lcb_val >= thr
        n_takes = int(takes.sum())
        if n_takes < 3:
            continue
        tp_vec = np.where(takes, target_tp, 0.0)
        pnl_val = float(pnl_vectorized(tp_vec, max_x_val, final_x_val).sum())
        if pnl_val > best_pnl:
            best_pnl = pnl_val
            best_thr = float(thr)

    return best_thr, best_pnl


def train_and_calibrate_cascade(
    X_train: np.ndarray,
    max_x_train: np.ndarray,
    final_x_train: np.ndarray,
    X_val: np.ndarray,
    max_x_val: np.ndarray,
    final_x_val: np.ndarray,
    target_tp: float = 5.0,
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[list[lgb.LGBMClassifier], list[lgb.LGBMClassifier], float, float]:
    """Fit 5-seed cascade on train and calibrate scalar threshold on val fold."""
    m1_list = fit_stage1(X_train, max_x_train, seeds=seeds)
    m2_list = fit_stage2(X_train, max_x_train, target_tp=target_tp, seeds=seeds)

    score_val, std_val = predict_cascade_scores(m1_list, m2_list, X_val)
    lcb_val = score_val - 0.25 * std_val
    best_thr, best_pnl = calibrate_hurdle(lcb_val, max_x_val, final_x_val, target_tp)

    return m1_list, m2_list, best_thr, best_pnl


def processed_root() -> Path:
    override = os.environ.get("QAGGLE_DATA_ROOT")
    if override:
        return Path(override).expanduser().resolve() / "processed"
    return repo_root() / "data" / "processed"


def load_cached_labels(root: Path | None = None) -> pl.DataFrame:
    """Load resolved rows from the cached per-day EXP-004 snapshot feature files."""
    root = processed_root() if root is None else root
    paths = sorted(root.glob("exp004_base_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no exp004_base_*.parquet under {root}")
    df = pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed")
    df = df.filter(
        (pl.col("is_test") == 0)
        & pl.col("max_x").is_not_null()
        & pl.col("final_x").is_not_null()
    )
    return df.with_columns(pl.col("day").cast(pl.Utf8)).sort(["day", "mt"])


def feature_names(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURES]


def _matrix(df: pl.DataFrame, feats: list[str]) -> np.ndarray:
    X = df.select([pl.col(c).cast(pl.Float64) for c in feats]).to_numpy()
    return np.asarray(X, dtype=np.float32)


def walk_forward_cascade(
    n_days: int = 7,
    target_tps: tuple[float, ...] = (5.0,),
    seeds: tuple[int, ...] = SEEDS,
    hold_cal_days: int = HOLD_CAL_DAYS,
    max_train_rows: int = MAX_TRAIN_ROWS,
    min_train_rows: int = 500,
    root: Path | None = None,
) -> list[dict]:
    """Embargoed daily walk-forward: labels strictly before each eval day.

    Stage-1 calibration and eval predictions are computed once per fold and reused
    for every target tp, so a multi-K sweep does not refit the survival model.
    """
    ds = load_cached_labels(root)
    feats = feature_names(ds)
    days = sorted(ds["day"].unique().to_list())
    eval_days = days[-n_days:]
    results: list[dict] = []

    for day in eval_days:
        train_all = ds.filter(pl.col("day") < day)
        if train_all.height < min_train_rows:
            continue
        assert train_all["day"].max() < day, "eval-day label leaked into training frame"

        train_days = sorted(train_all["day"].unique().to_list())
        if len(train_days) <= hold_cal_days + 2:
            continue
        cal_days = train_days[-hold_cal_days:]
        fit_days = train_days[:-hold_cal_days]

        fit = train_all.filter(pl.col("day").is_in(fit_days)).tail(max_train_rows)
        cal = train_all.filter(pl.col("day").is_in(cal_days))
        ev = ds.filter(pl.col("day") == day)
        if fit.height < min_train_rows or cal.height < 3 or ev.height == 0:
            continue
        assert fit["day"].max() < day and cal["day"].max() < day, "calibration label leak"

        X_fit = _matrix(fit, feats)
        X_cal = _matrix(cal, feats)
        X_ev = _matrix(ev, feats)
        mx_fit = fit["max_x"].to_numpy()
        mx_cal = cal["max_x"].to_numpy()
        fx_cal = cal["final_x"].to_numpy()
        mx_ev = ev["max_x"].to_numpy()
        fx_ev = ev["final_x"].to_numpy()

        train = train_all.tail(max_train_rows)
        X_train = _matrix(train, feats)
        mx_train = train["max_x"].to_numpy()

        m1_cal = fit_stage1(X_fit, mx_fit, seeds=seeds)
        m1_final = fit_stage1(X_train, mx_train, seeds=seeds)
        p1_cal_seeds = _seed_probs(m1_cal, X_cal)
        p1_ev_seeds = _seed_probs(m1_final, X_ev)

        for target_tp in target_tps:
            m2_cal = fit_stage2(X_fit, mx_fit, target_tp=target_tp, seeds=seeds)
            p2_cal_seeds = _seed_probs(m2_cal, X_cal)
            score_cal, std_cal = _cascade_stats(p1_cal_seeds, p2_cal_seeds)
            thr, cal_pnl = calibrate_hurdle(
                score_cal - 0.25 * std_cal, mx_cal, fx_cal, target_tp
            )

            m2_final = fit_stage2(X_train, mx_train, target_tp=target_tp, seeds=seeds)
            p2_ev_seeds = _seed_probs(m2_final, X_ev)
            score_ev, std_ev = _cascade_stats(p1_ev_seeds, p2_ev_seeds)
            take = (score_ev - 0.25 * std_ev) >= thr
            tp = np.where(take, target_tp, 0.0)
            pnl = pnl_vectorized(tp, mx_ev, fx_ev)

            takes = int(take.sum())
            hits = int((mx_ev[take] >= target_tp).sum())
            results.append({
                "day": day,
                "tp": float(target_tp),
                "train_rows": int(train.height),
                "fit_rows": int(fit.height),
                "cal_rows": int(cal.height),
                "takes": takes,
                "hits": hits,
                "precision": hits / takes if takes else 0.0,
                "threshold": float(thr),
                "cal_pnl": float(cal_pnl),
                "sum_pnl": float(pnl.sum()),
            })

    return results


def _parse_tps(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(",") if x.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=7, help="number of trailing resolved days to evaluate")
    ap.add_argument("--tps", type=str, default="5", help="comma-separated target tp levels")
    ap.add_argument("--seeds", type=str, default=",".join(map(str, SEEDS)))
    ap.add_argument("--hold-cal-days", type=int, default=HOLD_CAL_DAYS)
    ap.add_argument("--max-train-rows", type=int, default=MAX_TRAIN_ROWS)
    args = ap.parse_args(argv)

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    rows = walk_forward_cascade(
        n_days=args.days,
        target_tps=_parse_tps(args.tps),
        seeds=seeds,
        hold_cal_days=args.hold_cal_days,
        max_train_rows=args.max_train_rows,
    )
    if not rows:
        print("no eligible folds")
        return 1

    for tp in sorted({r["tp"] for r in rows}):
        print(f"\n=== cascade tp={tp:g} ===")
        print(f"{'day':<12} {'takes':>5} {'hits':>5} {'prec':>7} {'thr':>8} {'pnl':>9} {'train':>6} {'fit':>5} {'cal':>4}")
        for r in [x for x in rows if x["tp"] == tp]:
            print(
                f"{r['day']:<12} {r['takes']:>5d} {r['hits']:>5d} {100*r['precision']:>6.1f}% "
                f"{r['threshold']:>8.4f} {r['sum_pnl']:>+9.2f} {r['train_rows']:>6d} "
                f"{r['fit_rows']:>5d} {r['cal_rows']:>4d}"
            )
        subset = [x for x in rows if x["tp"] == tp]
        total = sum(x["sum_pnl"] for x in subset)
        print(f"{'TOTAL':<12} {sum(x['takes'] for x in subset):>5d} "
              f"{sum(x['hits'] for x in subset):>5d} "
              f"{100*sum(x['hits'] for x in subset)/max(sum(x['takes'] for x in subset), 1):>6.1f}% "
              f"{'':>8} {total:>+9.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
