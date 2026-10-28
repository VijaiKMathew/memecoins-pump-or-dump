"""Self-contained Kaggle championship pipeline for memecoins-pump-or-dump.

Complies with the binding competition rules:
- Trains from scratch inside the run (no pre-trained weights or external data).
- CPU only (4 threads by default), small daily runtime and modest RAM.
- Enforces a 1h outcome resolution window + 2h day-boundary embargo.
- Enforces one-token-one-decision: decisions are per-token model outputs; the
  only global rule is a fixed absolute take cap, never a test rank/quantile.
- Always leaves an atomic ``submission.csv`` behind, matching
  ``sample_submission.csv`` exactly; any failure degrades to all ``tp = 0``.

Data location resolution order:
1. ``$QAGGLE_DATA_ROOT`` (the directory itself or its ``competition/`` child)
2. ``/kaggle/input/competitions/memecoins-pump-or-dump``
3. ``/kaggle/input/memecoins-pump-or-dump``
4. ``<repo>/data/competition`` and ``./data/competition``
5. a recursive search under ``/kaggle/input``

Tape layout is discovered dynamically: flat
``day_YYYY-MM-DD_<kind>_all_swaps.parquet`` and partitioned
``trades/day=YYYY-MM-DD/<kind>_all_swaps.parquet`` are both supported.

Run locally (shared read-only data):

    QAGGLE_DATA_ROOT=/path/to/data \\
      PYTHONPATH=src python notebooks/pipelines/submission_pipeline.py \\
      --dry-run --max-days 2 --out scratch/submission_pipeline_dry.csv

Policy: the engine is fitted once with ``qaggle.model_engine.fit_engine``. Two
fixed policies are evaluated on the test rows:

* ``regressor`` -- arg-max EV using the conditional miss-recovery regressor
  (``qaggle.model_engine.decide``, fixed margin);
* ``gain`` -- arg-max gross gain ``p_L * (L - 1 - FEE)``, taken only when the
  reach probability clears the cold-day break-even ``p > 1 / (L - FEE)``.

The policy with strictly fewer takes wins (ties favour ``gain``, the more
conservative one). If that policy still takes more than
``--max-takes-per-day`` tokens per test day, the submission is all-zero. The cap
is an absolute count fixed before test scoring, not a rank or quantile of the
test set, so it does not violate one-token-one-decision.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import importlib
import os
import re
import sys
import time
import traceback
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_env_var, "4")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"

WSOL = "So11111111111111111111111111111111111111112"
FEE = 0.3
LOSS_FLOOR = -1.0
WIN_LAG_S = 3600
DAY_EMBARGO_S = 7200
DAY_S = 86400
TARGET_TP = 5.0
DEFAULT_MAX_DAYS = 30
DEFAULT_MAX_TAKES_PER_DAY = 10
EV_MARGIN = 0.0
DRY_RUN_DAYS = 2
LEVELS = (3.0, 5.0, 8.0, 10.0)
META_COLUMNS = {"mint", "mt", "max_x", "final_x", "day"}
CREATION_FILES = ("pumpfun_token_creation.csv", "03_sample_pumpfun_token_creation.csv")


# ---------------------------------------------------------------------------
# Optional qaggle imports (installed package or repo-local src/)
# ---------------------------------------------------------------------------
def _ensure_qaggle() -> tuple:
    """Import the shared feature/model code, preferring this repo's ``src/``."""
    try:
        import qaggle  # noqa: F401
    except ModuleNotFoundError:
        if SRC_DIR.is_dir():
            sys.path.insert(0, str(SRC_DIR))
        import qaggle  # noqa: F401

    features = importlib.import_module("qaggle.features")
    engine = importlib.import_module("qaggle.model_engine")
    return features.build_day, engine.fit_engine, engine.predict, engine.decide


# ---------------------------------------------------------------------------
# Path resolution and submission writing
# ---------------------------------------------------------------------------
def _is_data_dir(path: Path) -> bool:
    return all((path / name).is_file() for name in ("train.csv", "test.csv", "sample_submission.csv"))


def resolve_data_dir() -> Path:
    """Locate the competition directory without assuming a fixed mount layout."""
    override = os.environ.get("QAGGLE_DATA_ROOT")
    if override:
        base = Path(override).expanduser()
        for candidate in (base, base / "competition"):
            if _is_data_dir(candidate):
                return candidate.resolve()
        raise FileNotFoundError(
            f"QAGGLE_DATA_ROOT={base} does not contain train.csv, test.csv and "
            f"sample_submission.csv (looked in {base} and {base / 'competition'})."
        )

    candidates = [
        Path("/kaggle/input/competitions/memecoins-pump-or-dump"),
        Path("/kaggle/input/memecoins-pump-or-dump"),
        REPO_ROOT / "data" / "competition",
        Path("data/competition"),
        Path("../data/competition"),
    ]
    for path in candidates:
        if _is_data_dir(path):
            return path.resolve()

    if Path("/kaggle/input").is_dir():
        for hit in sorted(Path("/kaggle/input").rglob("train.csv")):
            if _is_data_dir(hit.parent):
                return hit.parent.resolve()

    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not locate the competition data directory. "
        f"Searched: {searched} and recursively under /kaggle/input. "
        "Set QAGGLE_DATA_ROOT to the directory holding train.csv/test.csv."
    )


def resolve_output_path() -> Path:
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/submission.csv")
    return Path("scratch") / "submission.csv"


def read_sample_mints(sample_path: Path) -> list[str]:
    with sample_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["mint", "tp"]:
            raise ValueError(f"Unexpected sample_submission header: {reader.fieldnames}")
        return [row["mint"] for row in reader]


def _format_tp(value: float) -> str:
    if value == 0.0:
        return "0"
    return f"{value:g}"


def assert_mint_set(test_mints: list[str], sample_mints: list[str]) -> None:
    """Raise when the test token set and ``sample_submission`` disagree."""
    test_set = {str(mint) for mint in test_mints}
    sample_set = {str(mint) for mint in sample_mints}
    if test_set == sample_set:
        return
    missing = sorted(sample_set - test_set)
    extra = sorted(test_set - sample_set)
    raise ValueError(
        "mint set mismatch against sample_submission.csv: "
        f"missing={len(missing)} {missing[:3]}, extra={len(extra)} {extra[:3]}"
    )


def write_atomic_submission(sample_mints: list[str], tp_map: dict[str, float], out_path: Path) -> int:
    """Write ``mint,tp`` atomically in sample order, sanitising every value."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["mint,tp"]
    non_zero = 0
    for mint in sample_mints:
        value = float(tp_map.get(mint, 0.0))
        if not np.isfinite(value) or value < 3.0 or value > 100.0:
            value = 0.0
        non_zero += int(value != 0.0)
        lines.append(f"{mint},{_format_tp(value)}")
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return non_zero


# ---------------------------------------------------------------------------
# Data discovery and loading
# ---------------------------------------------------------------------------
def _parquet_rows(path: Path) -> int:
    try:
        import pyarrow.parquet as pq

        return pq.ParquetFile(path).metadata.num_rows
    except Exception:
        return 0


def discover_tape_days(data_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return sorted ``(day, curve_path, amm_path)`` triples for usable tape days."""
    curve_map: dict[str, Path] = {}
    amm_map: dict[str, Path] = {}
    day_re = re.compile(r"day[=_-](\d{4}-\d{2}-\d{2})")
    for path in data_dir.rglob("*.parquet"):
        match = day_re.search(str(path))
        if not match:
            continue
        day = match.group(1)
        name = path.name.lower()
        if "pumpswap" in name:
            amm_map[day] = path
        elif "pumpfun" in name:
            curve_map[day] = path
    days = sorted(set(curve_map) & set(amm_map))
    usable = []
    for day in days:
        curve_path, amm_path = curve_map[day], amm_map[day]
        if _parquet_rows(curve_path) > 0 and _parquet_rows(amm_path) > 0:
            usable.append((day, curve_path, amm_path))
    return usable


def load_labels(data_dir: Path) -> pd.DataFrame:
    frames = []
    for name in ("train_archive.csv", "train.csv"):
        path = data_dir / name
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        frame = frame.rename(columns={"finalx": "final_x"})
        keep = [c for c in ("mint", "mt", "max_x", "final_x") if c in frame.columns]
        if not {"mint", "mt", "max_x", "final_x"}.issubset(keep):
            continue
        frames.append(frame[keep])
    if not frames:
        raise FileNotFoundError("Neither train_archive.csv nor train.csv is usable.")
    labels = pd.concat(frames, ignore_index=True)
    labels["mint"] = labels["mint"].astype(str)
    labels = labels.drop_duplicates("mint", keep="last")
    labels["mt"] = pd.to_numeric(labels["mt"], errors="coerce")
    labels = labels.dropna(subset=["mt"])
    labels["mt"] = labels["mt"].astype("int64")
    return labels.sort_values("mt", kind="stable").reset_index(drop=True)


def load_test(data_dir: Path) -> pd.DataFrame:
    test = pd.read_csv(data_dir / "test.csv")
    test["mint"] = test["mint"].astype(str)
    test["mt"] = pd.to_numeric(test["mt"], errors="coerce").astype("int64")
    return test.sort_values("mt", kind="stable").reset_index(drop=True)


def find_creation_csv(data_dir: Path) -> Path:
    for name in CREATION_FILES:
        path = data_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No launch metadata CSV found in {data_dir} (looked for {', '.join(CREATION_FILES)})."
    )


def _day_start(day: str) -> int:
    return int(dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp())


def _days_from_mt(mts: pd.Series) -> pd.Series:
    return pd.to_datetime(mts, unit="s", utc=True).dt.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Day feature assembly via qaggle.features.build_day
# ---------------------------------------------------------------------------
def _tape_map(tape_days: list[tuple[str, Path, Path]]) -> dict[str, tuple[Path, Path]]:
    return {day: (curve, amm) for day, curve, amm in tape_days}


def build_training_frame(
    labels: pd.DataFrame,
    tape_days: list[tuple[str, Path, Path]],
    creation_csv: Path,
    cutoff: int,
    max_days: int,
    build_day,
):
    """Build per-day features for the last ``max_days`` resolved training days."""
    import polars as pl

    resolved = labels[labels["mt"] <= cutoff].copy()
    if resolved.empty:
        raise RuntimeError("No resolved training rows before the test-day embargo.")
    resolved["day"] = _days_from_mt(resolved["mt"])

    tape = _tape_map(tape_days)
    available = [day for day in sorted(resolved["day"].unique()) if day in tape]
    if not available:
        raise RuntimeError(
            "No resolved training day has a complete tape pair "
            f"({len(tape)} tape days discovered)."
        )
    chosen = available[-max_days:]

    frames = []
    for day in chosen:
        start = _day_start(day)
        day_labels = resolved[(resolved["mt"] >= start) & (resolved["mt"] < start + DAY_S)]
        if day_labels.empty:
            continue
        curve_path, amm_path = tape[day]
        mint_mt = pl.from_pandas(day_labels[["mint", "mt"]])
        snap = build_day(mint_mt, curve_path, amm_path, creation_csv)
        snap = snap.join(
            pl.from_pandas(day_labels[["mint", "mt", "max_x", "final_x"]]),
            on=["mint", "mt"],
            how="left",
        ).with_columns(pl.lit(day).alias("day"))
        frames.append(snap)

    if not frames:
        raise RuntimeError("Day feature build produced no training rows.")
    train = pl.concat(frames, how="vertical_relaxed").sort(["mt", "mint"])
    print(
        f"  training features: {train.height:,} rows on {len(frames)} day(s) "
        f"({chosen[0]} .. {chosen[-1]})",
        flush=True,
    )
    return train, chosen


def build_test_frame(
    test: pd.DataFrame,
    tape_days: list[tuple[str, Path, Path]],
    creation_csv: Path,
    build_day,
):
    """Build the same day features for every test token."""
    import polars as pl

    tape = _tape_map(tape_days)
    test = test.copy()
    test["day"] = _days_from_mt(test["mt"])
    frames = []
    for day in sorted(test["day"].unique()):
        if day not in tape:
            raise RuntimeError(f"Test day {day} has no tape pair in the attached data.")
        day_test = test[test["day"] == day]
        curve_path, amm_path = tape[day]
        mint_mt = pl.from_pandas(day_test[["mint", "mt"]])
        snap = build_day(mint_mt, curve_path, amm_path, creation_csv)
        snap = snap.with_columns(pl.lit(day).alias("day"))
        frames.append(snap)

    test_frame = pl.concat(frames, how="vertical_relaxed").sort(["mt", "mint"])
    print(f"  test features: {test_frame.height:,} rows on {test['day'].nunique()} day(s)", flush=True)
    return test_frame


def feature_columns(frame) -> list[str]:
    columns = [name for name in frame.columns if name not in META_COLUMNS]
    if not columns:
        raise RuntimeError("No feature columns were produced by build_day.")
    return columns


# ---------------------------------------------------------------------------
# Decision policies
# ---------------------------------------------------------------------------
def gain_decision(pred, levels) -> np.ndarray:
    """Gross-gain policy with the cold-day break-even bar.

    ``g_L = p_L * (L - 1 - FEE)``; take the arg-max level when
    ``p_L > 1 / (L - FEE)`` (i.e. expected hit payoff beats a full -1 miss).
    """
    levels_arr = np.asarray(levels, dtype="float64")
    probs = np.column_stack(
        [np.asarray(pred[f"p_{float(level):g}"].to_numpy(), dtype="float64") for level in levels_arr]
    )
    gross = probs * (levels_arr - 1.0 - FEE)
    best_idx = np.argmax(gross, axis=1)
    rows = np.arange(probs.shape[0])
    best_p = probs[rows, best_idx]
    best_level = levels_arr[best_idx]
    breakeven = 1.0 / np.maximum(best_level - FEE, 1e-9)
    take = best_p > breakeven
    return np.where(take, best_level, 0.0).astype(np.int64)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_pipeline(data_dir: Path, sample_mints: list[str], args) -> tuple[dict[str, float], dict]:
    started = time.perf_counter()
    build_day, fit_engine, predict, decide = _ensure_qaggle()
    import polars as pl

    tape_days = discover_tape_days(data_dir)
    if not tape_days:
        raise RuntimeError("No usable day parquet pairs found next to the competition CSVs.")
    print(
        f"  tape days discovered: {len(tape_days)} ({tape_days[0][0]} .. {tape_days[-1][0]})",
        flush=True,
    )

    labels = load_labels(data_dir)
    test = load_test(data_dir)
    if test.empty:
        raise RuntimeError("test.csv has no rows.")
    print(f"  labels {len(labels):,} rows, test {len(test):,} rows", flush=True)

    creation_csv = find_creation_csv(data_dir)
    test_days = sorted(_days_from_mt(test["mt"]).unique())
    min_test_start = min(_day_start(day) for day in test_days)
    cutoff = min_test_start - DAY_EMBARGO_S

    max_days = args.max_days if args.max_days and args.max_days > 0 else DEFAULT_MAX_DAYS
    max_days = min(max_days, DEFAULT_MAX_DAYS)
    train_frame, used_days = build_training_frame(
        labels, tape_days, creation_csv, cutoff, max_days, build_day
    )
    test_frame = build_test_frame(test, tape_days, creation_csv, build_day)

    features = feature_columns(train_frame)
    missing = [column for column in features if column not in test_frame.columns]
    if missing:
        raise RuntimeError(f"Test frame is missing {len(missing)} training features: {missing[:5]}")

    informed = test_frame.select(
        pl.any_horizontal([pl.col(c).is_not_null() for c in features]).alias("ok")
    )["ok"].to_numpy()
    coverage = float(np.mean(informed)) if informed.size else 0.0
    print(f"  features: {len(features)} | test coverage {coverage:.3f}", flush=True)

    feature_seconds = time.perf_counter() - started

    seed = int(os.environ.get("PIPELINE_SEED", "0"))
    fit_started = time.perf_counter()
    engine = fit_engine(train_frame, features, levels=LEVELS, seed=seed)
    fit_seconds = time.perf_counter() - fit_started

    decide_started = time.perf_counter()
    tp_regressor = decide(test_frame, engine, EV_MARGIN)
    pred = predict(engine, test_frame)
    tp_gain = gain_decision(pred, engine.levels)
    decide_seconds = time.perf_counter() - decide_started

    takes_regressor = int((tp_regressor > 0).sum())
    takes_gain = int((tp_gain > 0).sum())
    if takes_regressor < takes_gain:
        chosen, policy = tp_regressor, "regressor"
    else:
        chosen, policy = tp_gain, "gain"

    cap = int(args.max_takes_per_day) * max(1, len(test_days))
    chosen_takes = int((chosen > 0).sum())
    capped = chosen_takes > cap
    if capped:
        print(
            f"  take cap exceeded: {chosen_takes} > {cap} ({policy}); emitting all-zero by fixed cap policy",
            flush=True,
        )
        chosen = np.zeros_like(chosen)

    test_mints = [str(mint) for mint in test_frame["mint"].to_list()]
    assert_mint_set(test_mints, sample_mints)
    tp_map = {
        mint: float(tp)
        for mint, tp in zip(test_mints, chosen)
        if int(tp) > 0
    }

    stats = {
        "policy": policy,
        "seed": seed,
        "takes_regressor": takes_regressor,
        "takes_gain": takes_gain,
        "takes": int((chosen > 0).sum()),
        "cap": cap,
        "capped": capped,
        "coverage": coverage,
        "test_days": test_days,
        "train_days": used_days,
        "feature_seconds": feature_seconds,
        "fit_seconds": fit_seconds,
        "decide_seconds": decide_seconds,
        "total_seconds": time.perf_counter() - started,
    }
    del train_frame, test_frame, pred
    gc.collect()
    return tp_map, stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="submission path (default: /kaggle/working or scratch/)")
    parser.add_argument(
        "--max-days",
        type=int,
        default=None,
        help=f"use only the most recent N training tape days (default {DEFAULT_MAX_DAYS}; dry-run default {DRY_RUN_DAYS})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=f"smoke test: build at most {DRY_RUN_DAYS} training days",
    )
    parser.add_argument(
        "--max-takes-per-day",
        type=int,
        default=DEFAULT_MAX_TAKES_PER_DAY,
        help=f"safety cap on takes per test day (default {DEFAULT_MAX_TAKES_PER_DAY}); exceeding it emits all-zero",
    )
    parser.add_argument("--force-failure", action="store_true", help="inject a fault to exercise the fallback path")
    args = parser.parse_args(argv)
    if args.max_days is None:
        args.max_days = DRY_RUN_DAYS if args.dry_run else DEFAULT_MAX_DAYS
    if args.max_takes_per_day < 1:
        parser.error("--max-takes-per-day must be >= 1")
    return args


def _force_failure(args) -> bool:
    env = os.environ.get("QAGGLE_FORCE_FAILURE", "").strip().lower()
    return bool(args.force_failure or env in {"1", "true", "yes", "on"})


def _print_timing(stats: dict) -> None:
    print(
        "timing: features={feature_seconds:.1f}s fit={fit_seconds:.1f}s "
        "decide={decide_seconds:.1f}s total={total_seconds:.1f}s".format(**stats),
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    out_path = args.out if args.out is not None else resolve_output_path()

    try:
        data_dir = resolve_data_dir()
        sample_mints = read_sample_mints(data_dir / "sample_submission.csv")
    except Exception:
        traceback.print_exc()
        print("FATAL: cannot locate competition CSVs; no submission can be written.", flush=True)
        return 1

    # Safety net first: the bot must always find a valid file, even on crash.
    write_atomic_submission(sample_mints, {}, out_path)
    print(f"fallback written: {out_path} ({len(sample_mints)} rows, all tp=0)", flush=True)

    try:
        if _force_failure(args):
            raise RuntimeError("Injected failure (--force-failure / QAGGLE_FORCE_FAILURE).")
        tp_map, stats = run_pipeline(data_dir, sample_mints, args)
        if not set(tp_map).issubset(set(sample_mints)):
            raise ValueError("pipeline emitted mints outside sample_submission.csv")
        non_zero = write_atomic_submission(sample_mints, tp_map, out_path)
        print(
            f"submission written: {out_path} | rows={len(sample_mints)} non_zero={non_zero} "
            f"| policy={stats['policy']} takes=reg:{stats['takes_regressor']}/gain:{stats['takes_gain']} "
            f"cap={stats['cap']} capped={stats['capped']} coverage={stats['coverage']:.3f}",
            flush=True,
        )
        _print_timing(stats)
    except Exception:
        traceback.print_exc()
        write_atomic_submission(sample_mints, {}, out_path)
        print(f"FALLBACK: pipeline failed; kept all-zero submission at {out_path}", flush=True)
        print(f"total wall time: {time.perf_counter() - started:.1f}s", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
