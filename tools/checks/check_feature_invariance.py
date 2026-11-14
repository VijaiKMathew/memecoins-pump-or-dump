"""Feature integrity gate: future-deletion invariance, target exclusion,
failed-trade filtering, and cache-manifest tamper detection.

Run standalone::

    PYTHONPATH=src python tools/checks/check_feature_invariance.py \
        --day 2026-10-26 --tokens 200

Each check can be selected on its own (``--future-deletion``, ``--target-exclusion``,
``--failed-trades``, ``--manifest``); with no selection all four run.
"""

from __future__ import annotations

import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


import argparse
import datetime as dt
import os
import shutil
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import polars as pl

from qaggle.cache import input_fingerprint, verify_manifest, write_manifest
from qaggle.features import build_day, curve_feats
from qaggle.repo import data_root

LABEL_COLUMNS = {"max_x", "final_x", "tp", "payoff", "_maxx", "_fx"}
DAY_SECONDS = 86_400


class IntegrityError(RuntimeError):
    pass


def _day_paths(day: str) -> tuple[Path, Path, Path]:
    root = data_root()
    curve = root / f"day_{day}_pumpfun_all_swaps.parquet"
    swap = root / f"day_{day}_pumpswap_all_swaps.parquet"
    creation = root / "pumpfun_token_creation.csv"
    for path in (curve, swap, creation):
        if not path.is_file():
            raise IntegrityError(f"missing source file: {path}")
    return curve, swap, creation


def _day_bounds(day: str) -> tuple[int, int]:
    start = int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC).timestamp())
    return start, start + DAY_SECONDS


def _day_tokens(day: str, n_tokens: int, seed: int) -> pl.DataFrame:
    start, end = _day_bounds(day)
    root = data_root()
    frames = []
    train = root / "train.csv"
    if train.is_file():
        frames.append(pl.read_csv(train, columns=["mint", "mt"]))
    migrations = root / "pfamm_migrations.csv"
    if migrations.is_file():
        frames.append(pl.read_csv(migrations, columns=["mint", "mt"]))
    if not frames:
        raise IntegrityError("neither train.csv nor pfamm_migrations.csv is available to sample tokens")
    tokens = (
        pl.concat(frames)
        .filter((pl.col("mt") >= start) & (pl.col("mt") < end))
        .unique(subset=["mint"])
        .sort(["mt", "mint"])
    )
    if tokens.height == 0:
        raise IntegrityError(f"no tokens found for day {day}")
    n = min(int(n_tokens), tokens.height)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(tokens.height, size=n, replace=False))
    return tokens[idx].sort(["mt", "mint"])


def _read_curve(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def _read_swap(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def _build(mint_mt: pl.DataFrame, curve: Path, swap: Path, creation: Path) -> pl.DataFrame:
    frame = build_day(mint_mt, curve, swap, creation)
    if frame.height != mint_mt.height:
        raise IntegrityError(f"build_day returned {frame.height} rows for {mint_mt.height} tokens")
    return frame


def _assert_frames_equal(left: pl.DataFrame, right: pl.DataFrame, rtol: float = 1e-6) -> None:
    if left["mint"].to_list() != right["mint"].to_list():
        raise IntegrityError("surviving token sets differ between builds")
    cols = [c for c in left.columns if c != "mint"]
    mismatches = []
    for col in cols:
        a = left[col].to_numpy().astype(np.float64)
        b = right[col].to_numpy().astype(np.float64)
        if not np.allclose(a, b, rtol=rtol, atol=0.0, equal_nan=True):
            mismatches.append(col)
    if mismatches:
        raise IntegrityError(f"features changed after future-row deletion: {mismatches}")


def check_future_deletion(day: str, tokens: pl.DataFrame, sources: tuple[Path, Path, Path]) -> str:
    curve, swap, creation = sources
    full = _build(tokens, curve, swap, creation)
    median_mt = float(tokens["mt"].median())
    survivors = tokens.filter(pl.col("mt") <= median_mt)
    keep = survivors["mint"].to_list()
    with tempfile.TemporaryDirectory(prefix="qaggle-future-") as tmp:
        tmp_dir = Path(tmp)
        curve_sub = tmp_dir / curve.name
        swap_sub = tmp_dir / swap.name
        _read_curve(curve).filter(pl.col("mint").is_in(keep)).write_parquet(curve_sub)
        _read_swap(swap).filter(pl.col("mint").is_in(keep)).write_parquet(swap_sub)
        rebuilt = _build(survivors, curve_sub, swap_sub, creation)
    left = full.filter(pl.col("mint").is_in(keep)).sort("mint")
    right = rebuilt.sort("mint")
    _assert_frames_equal(left, right)
    return f"future-deletion: {survivors.height} tokens unchanged after dropping {tokens.height - survivors.height} later rows"


def check_target_exclusion(frame: pl.DataFrame) -> str:
    produced = {column.lower() for column in frame.columns}
    leaked = sorted(LABEL_COLUMNS & produced)
    if leaked:
        raise IntegrityError(f"label columns leaked into the feature frame: {leaked}")
    return f"target-exclusion: {frame.width} columns, no label columns"


def _failed_token(tokens: pl.DataFrame, curve: Path) -> str:
    pf = pl.read_parquet(curve, columns=["mint", "ts_rel", "failed"])
    counts = (
        pf.filter(pl.col("ts_rel") < 0)
        .group_by("mint")
        .agg(
            (pl.col("failed") == 0).sum().alias("ok"),
            (pl.col("failed") != 0).sum().alias("bad"),
        )
        .filter((pl.col("ok") > 0) & (pl.col("bad") > 0))
    )
    candidates = set(counts["mint"].to_list())
    for mint in tokens["mint"].to_list():
        if mint in candidates:
            return mint
    if counts.height:
        return min(candidates)
    raise IntegrityError("no token has both reverted and successful curve trades")


def check_failed_trades(tokens: pl.DataFrame, sources: tuple[Path, Path, Path], full: pl.DataFrame) -> str:
    curve, _, _ = sources
    mint = _failed_token(tokens, curve)
    token_pf = pl.read_parquet(
        curve,
        columns=["mint", "ts_rel", "direction", "sol", "tok", "failed", "wallet", "new_price"],
    ).filter(pl.col("mint") == mint)
    expected = curve_feats(token_pf)
    unfiltered = curve_feats(token_pf.with_columns(pl.lit(0, dtype=pl.Int64).alias("failed")))
    physically_filtered = curve_feats(token_pf.filter(pl.col("failed") == 0))
    common = [c for c in expected.columns if c != "mint" and c in unfiltered.columns]
    differs = False
    for col in common:
        a = unfiltered[col].to_numpy().astype(np.float64)
        b = expected[col].to_numpy().astype(np.float64)
        if not np.allclose(a, b, rtol=1e-12, atol=1e-9, equal_nan=True):
            differs = True
            break
    if not differs:
        raise IntegrityError(f"curve aggregates for {mint} are identical with and without reverted rows")

    shipped = full.filter(pl.col("mint") == mint)
    if shipped.height != 1:
        raise IntegrityError(f"shipped build has no unique row for {mint}")
    row = shipped.row(0, named=True)
    for col in common:
        if col == "c_failed_share":
            reference = expected[col]
        else:
            reference = physically_filtered[col]
        wanted = reference.to_numpy().astype(np.float64)[0]
        if not np.allclose([float(row[col])], [wanted], rtol=1e-5, atol=1e-6, equal_nan=True):
            raise IntegrityError(f"shipped builder column {col} for {mint} does not match failed==0 recompute")
    return f"failed-trades: {mint} aggregates differ unfiltered vs failed==0; shipped build matches filtered"


def check_manifest(full: pl.DataFrame, sources: tuple[Path, Path, Path]) -> str:
    with tempfile.TemporaryDirectory(prefix="qaggle-manifest-") as tmp:
        tmp_dir = Path(tmp)
        cache = tmp_dir / "day_features.parquet"
        cols = [c for c in full.columns if c != "mint"]
        full.select(cols).write_parquet(cache)
        copied = []
        for source in sources:
            target = tmp_dir / source.name
            shutil.copy2(source, target)
            copied.append(target)
        write_manifest(cache, copied, full.columns, full.height)
        if not verify_manifest(cache):
            raise IntegrityError("freshly written manifest does not verify")
        original = input_fingerprint(copied)
        tampered = copied[0]
        stat = tampered.stat()
        os.utime(tampered, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        if verify_manifest(cache):
            raise IntegrityError("manifest still verifies after a source mtime change")
        if input_fingerprint(copied) == original:
            raise IntegrityError("fingerprint did not change when the source mtime changed")
        os.utime(tampered, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    return "manifest: fresh manifest verifies; source mtime tamper is rejected"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", default=None, help="test day (default: latest train day with a tape)")
    parser.add_argument("--tokens", type=int, default=200, help="number of tokens to sample (default 200)")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed (default 0)")
    parser.add_argument("--future-deletion", action="store_true")
    parser.add_argument("--target-exclusion", action="store_true")
    parser.add_argument("--failed-trades", action="store_true")
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args(argv)

    selected = [args.future_deletion, args.target_exclusion, args.failed_trades, args.manifest]
    if not any(selected):
        selected = [True, True, True, True]

    try:
        day = args.day
        if day is None:
            root = data_root()
            days = sorted(p.name[4:14] for p in root.glob("day_*_pumpfun_all_swaps.parquet"))
            if not days:
                raise IntegrityError(f"no day tapes under {root}")
            day = days[-1]
        sources = _day_paths(day)
        tokens = _day_tokens(day, args.tokens, args.seed)
        full = _build(tokens, *sources)
        print(f"day {day}: {tokens.height} sampled tokens, {full.width} feature columns")

        results = []
        if selected[0]:
            results.append(check_future_deletion(day, tokens, sources))
        if selected[1]:
            results.append(check_target_exclusion(full))
        if selected[2]:
            results.append(check_failed_trades(tokens, sources, full))
        if selected[3]:
            results.append(check_manifest(full, sources))
    except IntegrityError as exc:
        print(f"INTEGRITY FAILED: {exc}")
        return 1

    for line in results:
        print(f"PASS {line}")
    print("INTEGRITY OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
