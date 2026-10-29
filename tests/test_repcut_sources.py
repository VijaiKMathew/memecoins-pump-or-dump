"""F-27: `wf_repcut --source fresh30` must read the 30-day-history frame, not the cache."""

from pathlib import Path

import polars as pl
import pytest

from tools.eval import wf_repcut


def _write_frame(tmp: Path, name: str, value: int) -> None:
    processed = tmp / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"sentinel": [value]}).write_parquet(processed / name)


def test_load_source_frame_routes_each_source(tmp_path, monkeypatch):
    _write_frame(tmp_path, "rep_clean.parquet", 1)
    _write_frame(tmp_path, "rep_clean_30dhist.parquet", 2)

    calls = {"n": 0}

    def fake_load_dataset(*args, **kwargs):
        calls["n"] += 1
        return pl.DataFrame({"sentinel": [99]})

    monkeypatch.setattr(wf_repcut, "load_dataset", fake_load_dataset)

    fresh = wf_repcut.load_source_frame("fresh", root=tmp_path)
    fresh30 = wf_repcut.load_source_frame("fresh30", root=tmp_path)
    cache = wf_repcut.load_source_frame("cache", root=tmp_path)

    assert fresh["sentinel"].to_list() == [1]
    assert fresh30["sentinel"].to_list() == [2]
    assert cache["sentinel"].to_list() == [99]
    assert calls["n"] == 1


def test_attach_bundle_column_none_does_not_resolve(monkeypatch):
    df = pl.DataFrame({"mint": ["a"]})

    def boom():
        raise AssertionError("data_root must not be resolved when max is None")

    monkeypatch.setattr(wf_repcut, "data_root", boom)

    out = wf_repcut.attach_bundle_column(df, None)

    assert out is df


def test_attach_bundle_column_missing_creation_raises(tmp_path):
    df = pl.DataFrame({"mint": ["a"]})
    missing = tmp_path / "data" / "competition"

    with pytest.raises(FileNotFoundError) as excinfo:
        wf_repcut.attach_bundle_column(df, 2, data_dir=missing)

    assert "pumpfun_token_creation.csv" in str(excinfo.value)


def test_attach_bundle_column_existing_column_passes_through(tmp_path, monkeypatch):
    df = pl.DataFrame({"mint": ["a"], "bundled_buys_count": [1]})

    def boom():
        raise AssertionError("data_root must not be resolved when the column exists")

    monkeypatch.setattr(wf_repcut, "data_root", boom)

    out = wf_repcut.attach_bundle_column(df, 2, data_dir=tmp_path)

    assert out is df
    assert out["bundled_buys_count"].to_list() == [1]


def test_attach_bundle_column_joins_from_data_dir(tmp_path):
    creation = tmp_path / "data" / "competition"
    creation.mkdir(parents=True)
    pl.DataFrame(
        {"mint": ["a", "b"], "bundled_buys_count": [1, 4]}
    ).write_csv(creation / "pumpfun_token_creation.csv")
    df = pl.DataFrame({"mint": ["a", "b", "c"]})

    out = wf_repcut.attach_bundle_column(df, 2, data_dir=creation)

    assert out["bundled_buys_count"].to_list() == [1, 4, None]


def test_attach_bundle_column_honors_qaggle_data_root(tmp_path, monkeypatch):
    creation = tmp_path / "competition"
    creation.mkdir(parents=True)
    pl.DataFrame(
        {"mint": ["a"], "bundled_buys_count": [7]}
    ).write_csv(creation / "pumpfun_token_creation.csv")
    monkeypatch.setenv("QAGGLE_DATA_ROOT", str(tmp_path))
    df = pl.DataFrame({"mint": ["a"]})

    out = wf_repcut.attach_bundle_column(df, 2)

    assert out["bundled_buys_count"].to_list() == [7]
