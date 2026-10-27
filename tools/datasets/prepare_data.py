"""Prepare processed parquets from competition CSVs (Polars, float32, downcast ints)."""

from __future__ import annotations

from pathlib import Path

from qaggle.repo import processed_root, repo_root


def main() -> int:
    root = repo_root()
    try:
        import polars as pl
    except ImportError:
        print("polars not installed (run `uv sync`)")
        return 1
    processed_root().mkdir(parents=True, exist_ok=True)
    for name in ("train.csv", "train_archive.csv", "test.csv"):
        src = root / "data" / "competition" / name
        if not src.exists():
            print(f"skip missing {src}")
            continue
        df = pl.read_csv(src)
        # Downcast floats to Float32 where present
        for col in df.columns:
            if df.schema[col] == pl.Float64:
                df = df.with_columns(pl.col(col).cast(pl.Float32))
        out = processed_root() / (Path(name).stem + ".parquet")
        df.write_parquet(out)
        print(f"wrote {out} shape={df.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
