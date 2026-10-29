"""Full pipeline: base features + full-breadth reputation + creator career,
evaluated with the calibrated multi-level engine and the validation protocol.

Stage 1 (`--build-rosters`, then `--build`) writes one cached parquet per tape day
with every feature.  Rosters are built per day and then passed **cumulatively**
(all days up to and including the target day, filtered to labels + target mints):
passing only the target day's roster makes ``rep_known_share`` identically zero
and kills the whole reputation block.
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


def build_roster_day(d: str) -> tuple[str, bool]:
    from qaggle.reputation import full_breadth_participants

    out = processed() / f"roster_{d}.parquet"
    if out.is_file():
        return d, False
    r = data_root()
    ps = pl.read_parquet(r / f"day_{d}_pumpswap_all_swaps.parquet",
                         columns=["mint", "ts_rel", "sol", "signing_wallet", "direction", "base_token"])
    pf = pl.read_parquet(r / f"day_{d}_pumpfun_all_swaps.parquet",
                         columns=["mint", "ts_rel", "sol", "wallet", "direction", "failed"])
    full_breadth_participants(ps, pf).write_parquet(out)
    return d, True


def build_rosters(workers: int) -> None:
    todo = [d for d in tape_days() if not (processed() / f"roster_{d}.parquet").is_file()]
    print(f"rosters: {len(todo)} of {len(tape_days())} days missing")
    if not todo:
        return

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        done = sum(int(ok) for _, ok in ex.map(build_roster_day, todo))
    print(f"rosters: {done} days in {time.time()-t0:.1f}s")


ROSTER_WINDOW_DAYS = 30


def cumulative_roster(d: str, keep_mints: set[str]) -> pl.DataFrame:
    """Roster of all buyers in the trailing window ending at ``d``.

    A single day's roster cannot contain any wallet with resolved history, so
    ``rep_known_share`` would be identically zero; the window is what makes the
    reputation block live.  Filter per file (not after concat) to bound memory.
    """
    all_days = sorted(f.stem.removeprefix("roster_") for f in processed().glob("roster_*.parquet"))
    window = [x for x in all_days if x <= d][-ROSTER_WINDOW_DAYS:]
    if not window:
        return pl.DataFrame({"mint": [], "wallet": [], "sol": []})
    keep = list(keep_mints)
    parts = [
        pl.read_parquet(processed() / f"roster_{x}.parquet")
        .filter(pl.col("mint").is_in(keep))
        for x in window
    ]
    return pl.concat(parts).unique(subset=["mint", "wallet"])


def _build_task(arg: tuple[str, bool]) -> tuple[str, bool]:
    return build_day_full(arg[0], arg[1])


def build_day_full(d: str, rebuild: bool = False) -> tuple[str, bool]:
    from qaggle.features import build_day
    from qaggle.reputation import (
        breadth_reputation_features,
        creator_career_features,
        full_breadth_participants,
    )

    out = processed() / f"full_dataset_{d}.parquet"
    if out.is_file() and not rebuild:
        return d, False
    r = data_root()
    labels = load_labels()
    day_labels = labels.filter(pl.col("day") == d).select(["mint", "mt", "max_x", "final_x"])
    test = pl.read_csv(r / "test.csv", schema_overrides={"mt": pl.Int64}).with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.date().dt.to_string("%Y-%m-%d").alias("day")
    ).filter(pl.col("day") == d).select(["mint", "mt"])
    mt_rows = pl.concat([
        day_labels.select(["mint", "mt"]).with_columns(pl.lit(0).alias("is_test")),
        test.select(["mint", "mt"]).with_columns(pl.lit(1).alias("is_test")),
    ]).unique(subset=["mint", "mt"], keep="first", maintain_order=True)
    if mt_rows.height == 0:
        return d, False

    rows = mt_rows.select(["mint", "mt"])
    snap = build_day(
        rows,
        r / f"day_{d}_pumpfun_all_swaps.parquet",
        r / f"day_{d}_pumpswap_all_swaps.parquet",
        r / "pumpfun_token_creation.csv",
    )
    keep = set(rows["mint"].to_list()) | set(labels["mint"].to_list())
    roster = cumulative_roster(d, keep)
    breadth = breadth_reputation_features(roster, labels.select(["mint", "mt", "max_x"]), cutoff_mt=dict(
        zip(rows["mint"].to_list(), rows["mt"].to_list())
    ))
    cr = creation_frame()
    tok = rows.join(cr, on="mint", how="left").with_columns(pl.col("creator").fill_null(""))
    lab_creator = labels.join(cr, on="mint", how="left").with_columns(pl.col("creator").fill_null(""))
    career = creator_career_features(tok, lab_creator.select(["mint", "creator", "mt", "max_x"]))

    full = (
        snap.join(mt_rows, on=["mint", "mt"], how="left")
        .join(breadth, on="mint", how="left")
        .join(career, on="mint", how="left")
        .join(day_labels, on=["mint", "mt"], how="left")
        .with_columns(pl.lit(d).alias("day"))
    )
    full.write_parquet(out)
    return d, True


def build_all(workers: int, rebuild: bool = False) -> None:
    days = tape_days()
    todo = [d for d in days if rebuild or not (processed() / f"full_dataset_{d}.parquet").is_file()]
    print(f"build: {len(todo)} of {len(days)} days missing")
    if not todo:
        return
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        args = [(d, rebuild) for d in todo]
        done = sum(int(ok) for _, ok in ex.map(_build_task, args))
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


def decide_gain(ev: pl.DataFrame, engine, margin: float) -> np.ndarray:
    """EV with the contractual worst-case miss (-1) instead of the regressor.

    gain_L = p_L*(L-1.3) - (1-p_L)*1.0 ; argmax, take iff max gain > margin.
    This is the level-specific break-even rule and lets high-tp levels win
    when their calibrated probability is strong (their p-signal is the best).
    """
    from qaggle.model_engine import predict

    pred = predict(engine, ev)
    levels = [float(l) for l in engine.levels]
    gains = np.column_stack([
        pred[f"p_{int(L)}"].to_numpy() * (L - 1.3) - (1.0 - pred[f"p_{int(L)}"].to_numpy()) * 1.0
        for L in levels
    ])
    j = gains.argmax(axis=1)
    best = gains[np.arange(len(j)), j]
    return np.where(best > margin, np.array(levels)[j], 0.0).astype(np.int64)


def decide_budget(ev: pl.DataFrame, engine, budget: int, level: float,
                  allow_illegal: bool = False) -> np.ndarray:
    """ILLEGAL per-day take budget: top-``budget`` tokens of that day by ``p_<level>``.

    The competition's Rules section 4 ("one token, one decision") forbids exactly
    this: "Buy the best N of the day, a quantile or a rank of the test scores, a cap on
    buys per day" all use tokens that migrated later in the day, so a token's ``tp``
    would change when those tokens are removed from the file. The count being fixed in
    advance does not make the *selection* legal - the ranking is still taken over the
    evaluation day's own scores.

    Kept only so the violation can be measured (EXP-012). It refuses to run unless the
    caller passes ``allow_illegal=True``; nothing may be submitted from it.
    """
    if not allow_illegal:
        raise ValueError(
            "decide_budget violates the competition's one-token-one-decision rule "
            "(Rules section 4: 'buy the best N of the day' / 'a cap on buys per day' are "
            "forbidden because the selection ranks the evaluation day's own scores). "
            "Use a per-token threshold instead. Pass allow_illegal=True only to measure "
            "the violation, never to produce a submission."
        )
    from qaggle.model_engine import predict

    pred = predict(engine, ev)
    score = pred[f"p_{int(level)}"].to_numpy()
    idx = np.argsort(-score)[:budget]
    tp = np.zeros(ev.height, dtype=np.int64)
    tp[idx] = int(level)
    return tp


def evaluate(days: int, seeds: int, margin: float, out: Path, policy: str = "regressor",
             budget: int = 1, level: float = 5.0,
             allow_illegal_budget: bool = False) -> dict:
    from qaggle.model_engine import calibration_report, decide, fit_engine

    df = load_full()
    feats = feature_cols(df)
    print(f"dataset: {df.shape}, {len(feats)} features, {df['day'].n_unique()} days")
    labelled = df.filter(pl.col("max_x").is_not_null())
    uniq = sorted(labelled["day"].unique().to_list())
    eval_days = uniq[-days:]
    per_seed: dict[int, list[dict]] = {}
    calib = {}
    for seed in range(seeds):
        rows = []
        for d in eval_days:
            hist = [k for k in uniq if k < d]
            if len(hist) < 5:
                continue
            train = labelled.filter(pl.col("day").is_in(hist))
            ev = df.filter(pl.col("day") == d)
            engine = fit_engine(train, feats, levels=LEVELS, seed=seed)
            if policy == "gain":
                tp = decide_gain(ev, engine, margin)
            elif policy == "budget":
                tp = decide_budget(ev, engine, budget, level,
                                   allow_illegal=allow_illegal_budget)
            else:
                tp = decide(ev, engine, margin)
            mx = ev["max_x"].fill_null(0.0).to_numpy()
            fx = ev["final_x"].fill_null(0.0).to_numpy()
            pnl = pnl_vectorized(tp.astype(float), mx, fx)
            takes = int((tp > 0).sum())
            hits = int((tp <= mx).sum() - (tp == 0).sum())
            rows.append({"day": d, "takes": takes, "hits": hits,
                         "pnl": float(pnl.sum())})
            if seed == 0:
                calib[d] = calibration_report(engine, ev)
        per_seed[seed] = rows
    totals = {s: sum(r["pnl"] for r in rs) for s, rs in per_seed.items()}
    daily = np.array([r["pnl"] for r in per_seed[0]])
    takes = sum(r["takes"] for r in per_seed[0])
    hits = sum(r["hits"] for r in per_seed[0])
    res = {
        "days": eval_days, "seeds": seeds, "margin": margin, "policy": policy,
        "total_by_seed": totals,
        "seed_mean": float(np.mean(list(totals.values()))),
        "seed_sd": float(np.std(list(totals.values()))),
        "takes": takes, "hits": hits,
        "precision": hits / takes if takes else 0.0,
        "daily": daily.tolist(),
        "calibration_day0": {str(k): v for k, v in calib.items()},
        "features": len(feats),
        "budget": budget, "level": level,
    }
    try:
        from validation import deflated_check, pbo_cscv, stationary_bootstrap_sum

        d0 = np.asarray(daily, dtype=float)
        matrix = np.asarray([[r["pnl"] for r in rs] for rs in per_seed.values()], dtype=float)
        res["bootstrap"] = stationary_bootstrap_sum(d0)
        res["pbo"] = pbo_cscv(matrix)
        res["deflated"] = deflated_check(matrix)
    except Exception as exc:  # validation helpers are optional at runtime
        res["validation_error"] = f"{type(exc).__name__}: {exc}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"policy={policy} seeds={seeds} mean={res['seed_mean']:+.2f} sd={res['seed_sd']:.2f} "
          f"takes={takes} precision={res['precision']:.1%}")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-rosters", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("-w", "--workers", type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--policy", choices=("regressor", "gain", "budget"), default="regressor")
    ap.add_argument("--i-know-budget-is-illegal", action="store_true",
                    help="required to run --policy budget: it breaks the one-token-one-decision rule")
    ap.add_argument("--budget", type=int, default=1)
    ap.add_argument("--level", type=float, default=5.0)
    ap.add_argument("--out", type=Path, default=REPO / "scratch" / "full_pipeline_result.json")
    args = ap.parse_args(argv)
    if args.build_rosters:
        build_rosters(args.workers)
    if args.build:
        build_all(args.workers, args.rebuild)
    evaluate(args.days, args.seeds, args.margin, args.out, args.policy, args.budget, args.level,
             allow_illegal_budget=args.i_know_budget_is_illegal)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
