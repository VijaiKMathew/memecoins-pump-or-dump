"""Integrity gates: future deletion, target exclusion, failed trades, cache manifests."""

from __future__ import annotations

import datetime as dt
import importlib.util
import os
from pathlib import Path

import polars as pl
import pytest

from qaggle.cache import (
    input_fingerprint,
    manifest_path,
    verify_manifest,
    write_manifest,
)
from qaggle.features import LAUNCH_FEATS

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tools" / "checks" / "check_feature_invariance.py"
DAY = "2026-10-26"


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_feature_invariance", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_sources(root: Path) -> tuple[Path, Path, Path, pl.DataFrame]:
    start = int(dt.datetime.fromisoformat(DAY).replace(tzinfo=dt.UTC).timestamp())
    mints = [f"mint{i:02d}" for i in range(8)]
    mt = [start + i * 1000 for i in range(len(mints))]
    creation_dir = root / "competition"
    creation_dir.mkdir(parents=True, exist_ok=True)

    curve_rows = []
    swap_rows = []
    for i, mint in enumerate(mints):
        for j, (ts_rel, direction, sol, price) in enumerate(
            [(-900, "buy", 1.0, 1.0), (-800, "sell", -0.5, 1.1),
             (-700, "buy", 2.0, 1.2), (-600, "sell", -1.0, 1.05)]
        ):
            curve_rows.append({
                "mint": mint, "ts_rel": ts_rel, "ts": mt[i] + ts_rel,
                "direction": direction, "sol": sol, "tok": 1000.0,
                "failed": 0, "wallet": f"w{i}_{j}", "new_price": price,
            })
        if i == 0:
            curve_rows.append({
                "mint": mint, "ts_rel": -500, "ts": mt[i] - 500,
                "direction": "buy", "sol": 40.0, "tok": 1000.0,
                "failed": 1, "wallet": f"w{i}_failed", "new_price": 9.0,
            })
        for j, (ts_rel, direction, sol, price) in enumerate(
            [(0, "B", 2.0, 1.0), (20, "S", -1.0, 1.05), (40, "B", 1.0, 1.1), (60, "B", 1.0, 1.2)]
        ):
            swap_rows.append({
                "mint": mint, "ts_rel": ts_rel, "direction": direction,
                "base_token": mint, "sol": sol, "tok": 1000.0,
                "signing_wallet": f"a{i}_{j}", "new_price": price,
                "pool_quote_token_reserves_after": 100_000_000_000 + j,
                "pool_quote_token_reserves_before": 100_000_000_000 + j - 1,
                "user_quote_token_reserves": 1_000_000_000,
                "pool_base_token_reserves_after": 1_000_000_000 + j,
            })

    curve = creation_dir / f"day_{DAY}_pumpfun_all_swaps.parquet"
    swap = creation_dir / f"day_{DAY}_pumpswap_all_swaps.parquet"
    creation = creation_dir / "pumpfun_token_creation.csv"
    pl.DataFrame(curve_rows).write_parquet(curve)
    pl.DataFrame(swap_rows).write_parquet(swap)
    pl.DataFrame({
        "mint": mints,
        "created_ts": [m - 3600 for m in mt],
        **{feature: [float(i) for i in range(len(mints))] for feature in LAUNCH_FEATS},
    }).write_csv(creation)
    pl.DataFrame({"mint": mints, "mt": mt, "max_x": [2.0] * len(mints), "final_x": [1.0] * len(mints)}).write_csv(
        creation_dir / "train.csv"
    )
    return curve, swap, creation, pl.DataFrame({"mint": mints, "mt": mt})


def test_input_fingerprint_deterministic_and_mtime_sensitive(tmp_path: Path) -> None:
    first = tmp_path / "a.parquet"
    second = tmp_path / "b.parquet"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    original = input_fingerprint([first, second])
    assert input_fingerprint([second, first]) == original
    assert input_fingerprint([first, second]) == original
    stat = first.stat()
    os.utime(first, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert input_fingerprint([first, second]) != original


def test_manifest_verifies_and_detects_source_and_cache_tamper(tmp_path: Path) -> None:
    cache = tmp_path / "features.parquet"
    cache.write_bytes(b"cache-bytes")
    sources = [tmp_path / "day.parquet", tmp_path / "creation.csv"]
    for source in sources:
        source.write_bytes(source.name.encode())
    write_manifest(cache, sources, ["mint", "c_n"], 3)
    assert manifest_path(cache).is_file()
    assert verify_manifest(cache)
    stat = sources[0].stat()
    os.utime(sources[0], ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert not verify_manifest(cache)
    os.utime(sources[0], ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert verify_manifest(cache)
    cache.write_bytes(b"tampered-cache")
    assert not verify_manifest(cache)


def test_integrity_gate_synthetic_end_to_end(tmp_path: Path, monkeypatch, capsys) -> None:
    _synthetic_sources(tmp_path)
    monkeypatch.setenv("QAGGLE_DATA_ROOT", str(tmp_path))
    checker = _load_checker()
    assert checker.main(["--day", DAY, "--tokens", "8"]) == 0
    out = capsys.readouterr().out
    assert "INTEGRITY OK" in out
    assert "future-deletion" in out
    assert "target-exclusion" in out
    assert "failed-trades" in out
    assert "manifest" in out


def test_target_exclusion_rejects_label_column() -> None:
    checker = _load_checker()
    frame = pl.DataFrame({"mint": ["a"], "c_n": [1.0]})
    assert "target-exclusion" in checker.check_target_exclusion(frame)
    with pytest.raises(checker.IntegrityError):
        checker.check_target_exclusion(pl.DataFrame({"mint": ["a"], "max_x": [2.0]}))


REAL_DATA = Path(
    os.environ.get(
        "QAGGLE_DATA_ROOT",
        "/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/data",
    )
)
_TAPE = REAL_DATA / "competition" / f"day_{DAY}_pumpfun_all_swaps.parquet"


@pytest.mark.skipif(not _TAPE.is_file(), reason=f"day tape for {DAY} not available under {REAL_DATA}")
def test_integrity_gate_tape_backed_smoke(monkeypatch, capsys) -> None:
    monkeypatch.setenv("QAGGLE_DATA_ROOT", str(REAL_DATA))
    checker = _load_checker()
    assert checker.main(["--day", DAY, "--tokens", "10"]) == 0
    assert "INTEGRITY OK" in capsys.readouterr().out
