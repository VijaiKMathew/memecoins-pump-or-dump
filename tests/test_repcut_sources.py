"""F-27: `wf_repcut --source fresh30` must read the 30-day-history frame, not the cache."""

from pathlib import Path

import polars as pl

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
