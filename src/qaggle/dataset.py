"""Shared access to the cached walk-forward dataset.

The per-day feature cache can contain one token twice (the curve/AMM feature builders emit a row
per tape appearance). Both copies carry the same labels and, with one exception
(`curve_whale3_exit_share`, ~0.5% of tokens), the same feature values - but duplicated rows
inflate every per-day token count and every PnL total by ~2x, and let a model pick the luckier
copy of a token. Everything downstream must therefore load through `load_dataset`.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from qaggle.repo import processed_root

NON_FEATURES = {"mint", "mt", "max_x", "final_x", "day", "is_test", "_maxx", "_fx"}


def cache_files() -> list[Path]:
    return sorted(processed_root().glob("fast_dataset_*.parquet"), key=lambda p: p.stat().st_mtime)


def load_dataset(dedupe: bool = True) -> pl.DataFrame:
    """Latest cached dataset, deduplicated to one row per (mint, mt)."""
    cands = cache_files()
    if not cands:
        raise FileNotFoundError(
            "no cached dataset; run `uv run python tools/eval/wf_fast.py --rebuild-features`"
        )
    df = pl.read_parquet(cands[-1])
    if dedupe:
        before = df.height
        df = df.unique(subset=["mint", "mt"], keep="first", maintain_order=True)
        if df.height != before:
            print(f"dataset: deduped {before} -> {df.height} rows "
                  f"(one row per token; see qaggle.dataset docstring)", flush=True)
    return df


def feature_columns(df: pl.DataFrame, drop: set[str] | None = None) -> list[str]:
    drop = drop or set()
    return [c for c in df.columns if c not in NON_FEATURES and c not in drop]
