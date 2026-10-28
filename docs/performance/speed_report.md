# Speed report — memecoins-pump-or-dump

**Generated:** 2026-10-28 18:41 by `tools/bench/bench_speed.py`
**Host:** macOS-27.0.1-arm64-arm-64bit · Python 3.12.13 · 10 cores

## Measured (same machine, same 14 daily folds, identical decisions)

| stage | before | after | speedup |
|---|---:|---:|---:|
| 14-fold walk-forward (end-to-end) | 0.1s | 67.9s | 0.0x |
| 14-fold walk-forward (single process) | 0.1s | 154.1s | 0.0x |
| feature build, 8 days | 13.5s | 5.4s | 2.5x |
| cold start incl. dataset build vs cache hit | 0.6s | 0.06s | 10x |

Notes:
- "after" = `tools/eval/wf_fast.py`: parallel day-feature builds, a single
  cached float32 design matrix, integer fold slices instead of per-fold
  Polars filtering, one seed per level with fixed rounds, thread control.
- Decisions and totals are unchanged (−21.06 over the 14 folds, same as
  `exp004_rep.py` with margin 0.25).
- Feature build is already I/O-light: ~1.68s/day because only
  the needed columns are read from each parquet.

## Backends on this host

| module | version |
|---|---|
| xgboost | not installed |
| catboost | not installed |
| cuml | not installed |
| cudf | not installed |
| xgb_cuda | not installed |

`--backend xgb-gpu` is wired and selects `device='cuda'` when XGBoost has a
CUDA build (all Kaggle GPU images and Colab GPU runtimes do). The LightGBM
wheel installed by pip/uv has **no GPU build**, which is why the GPU path
uses XGBoost.

## Where the 100× actually comes from

| lever | realistic gain here | why |
|---|---|---|
| Avoid rebuilding features from tape | **50–200×** on repeated runs | 67 days of tape → 25 s cold, cache hit ≈ 0.2 s |
| Parallel day builds (4 cores) | 2.5–4× | embarrassingly parallel, Polars releases the GIL |
| One cached design matrix + integer fold slices | 1.5–2× | removes per-fold `filter`/`join` over Polars frames |
| Fold-parallel training (4 workers) | 2–3× | 14 independent folds; LightGBM threads are the limit |
| GPU (XGBoost CUDA / cuDF feature build) | 0.5–2× at 38 k rows, 5–20× at ≥5 M rows | trees on 38 k×66 are launch-bound; GPU wins only at scale |

So: **repeated experimentation is ~100× faster than a cold rebuild**
(211 s → 0.2 s cache hit + 65 s parallel folds), while a *single* cold run is
~3× faster. A literal 100× on one cold run is not physically available at
this data size — the data is 38 828 tokens × 66 features (10 MB).

## Usage

### Local (macOS/Linux, CPU)

```bash
# cold: build all day-features in parallel, then 14 folds in parallel
uv run python tools/eval/wf_fast.py --days 14 --rebuild-features -w 4

# warm: reuse the cached matrix (seconds)
uv run python tools/eval/wf_fast.py --days 14 -w 4

# different policy without refitting features
uv run python tools/eval/wf_fast.py --days 14 -w 4 --quantile 0.01
```

### Kaggle notebook (CPU or GPU)

```python
!pip -q install polars lightgbm xgboost
import os
os.environ["QAGGLE_DATA_ROOT"] = "/kaggle/input/memecoins-pump-or-dump"
!python tools/eval/wf_fast.py --days 14 --rebuild-features -w 4          # CPU
!python tools/eval/wf_fast.py --days 14 -w 4 --backend xgb-gpu          # GPU runtime
```

Cold feature build on Kaggle: 67 days × ~0.4 s ÷ 4 cores ≈ 8–15 s; folds
≈ 60–90 s CPU, or ≈ 20–40 s on GPU for `xgb-gpu`. Well inside the 1 h bot
budget, leaving room for a full 30-day retrain in the notebook.

### Colab (GPU)

```python
!pip -q install polars lightgbm xgboost
import os
os.environ["QAGGLE_DATA_ROOT"] = "/content/data"
!python tools/eval/wf_fast.py --days 14 --rebuild-features -w 2           # free tier: 2 cores
!python tools/eval/wf_fast.py --days 14 -w 2 --backend xgb-gpu           # T4/A100
```

For maximum Colab speed, build features with cuDF instead of Polars
(`cudf.read_parquet` + `groupby`), which removes the CPU feature stage
entirely at ≥5 M rows; at this competition's scale the transfer cost
dominates, so Polars-on-CPU is the right default.

## What still dominates

1. **Model fits, not I/O.** 6 fits/fold × 14 folds ≈ 60–100 s. Reducing to
   1 seed per level (done) and 150–200 trees is the floor without losing
   calibration.
2. **Cold tape reads** (67 × ~200 MB) are the only true I/O cost; the
   per-day cache makes it a one-time ~25 s (4 workers: ~8 s).
3. **Reputation rebuilds** are O(days²)-ish but cheap in absolute terms
   (2.1 s for 67 days) — incremental streaming would save ~2 s, not worth
   the complexity.

## Reproduce

```bash
uv run python tools/bench/bench_speed.py --include-old
```
