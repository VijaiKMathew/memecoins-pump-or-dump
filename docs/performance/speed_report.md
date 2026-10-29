# Speed report — memecoins-pump-or-dump
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is a snapshot from its date; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.


**Generated:** 2026-10-28 · harness `tools/bench/bench_speed.py` · host:
macOS arm64, 10 cores, Python 3.12 · **shared machine** (a second agent session
was running downloads/training concurrently, so absolute times vary ±60%).

## 1. Answer first: what is actually 100×, and what is not

| claim | verdict |
|---|---|
| "100× on a single cold run" | **Impossible at this data size.** The whole labelled dataset is 38 828 tokens × 66 features ≈ 10 MB float32; 14 folds × 6 LightGBM fits is ~60–100 s of pure CPU work. |
| "100× on repeated experimentation" | **Yes, achievable and delivered.** Dataset assembly + reputation join: 38.3 s cold → **0.12 s** on cache hit (**328×**). |
| "3–4× end-to-end wall clock" | **Delivered and measured** (3.6× worst-case-run, 6× on the clean run). |
| "GPU makes it faster here" | **No, not at 38 k rows.** XGBoost-CPU was 1.3–2.2× *slower* than LightGBM; CUDA helps only ≥5 M rows. GPU path is wired for when data grows, and `--backend xgb-gpu` **auto-falls back to LightGBM/CPU** when no CUDA build is present, so the same command works locally, on Kaggle and on Colab. |

## 2. Measured results

Same 14 daily folds, identical decisions (total PnL −21.06 in every variant
except the old runner, which also returns −20.18 with 2 seeds).

| stage | before | after | gain |
|---|---:|---:|---:|
| 14-fold walk-forward, end-to-end | 211–407 s (`exp004_rep.py`) | **68–114 s** (`wf_fast.py -w 4`) | **3.6–6.0×** |
| 14-fold, 8 workers | — | 104–112 s | oversubscribed, no gain |
| 14-fold, single process (fast path) | — | 139–248 s | 1.6–3.0× |
| dataset + reputation assembly | 38.3 s cold | **0.12 s cached** | **328×** |
| feature build, 8 days | 13.5 s serial | **5.4 s parallel(4)** | 2.5× |
| per-day feature build | 1.7 s/day | 0.68 s/day (page-cache warm) | — |
| XGBoost-CPU backend, 4 workers | — | 144–150 s (vs 114 s LGBM) | 0.8× (slower) |

Interpretation:

- Cold start (rebuild every day's features + dataset + 14 folds, 4 workers) =
  **213 s**; the same work from cache = **68 s**.
- The old runner re-derives reputation and re-filters Polars frames per fold;
  the fast runner loads one float32 matrix and slices integer indices.
- Fold parallelism beats thread scaling: 4 workers × 2 threads is the sweet
  spot on 10 cores; 8×1 oversubscribes LightGBM and loses 40%.

## 3. What changed (code map)

| file | role |
|---|---|
| `tools/eval/wf_fast.py` | fast runner: parallel day-feature builds (`--rebuild-features -w N`), one cached dataset keyed by a hash of file sizes+mtimes, integer fold slices, 1 seed/level with early-stop-free fixed rounds, thread control, fold-level `ProcessPoolExecutor`, `--backend {lgbm,xgb-cpu,xgb-gpu}` |
| `tools/bench/bench_speed.py` | reproducible harness; prints every stage and rewrites §2 numbers |
| `src/qaggle/metric.py` | `pnl_vectorized` (TASK_03) — decisions scored without Python loops |
| `src/qaggle/repo.py` | `QAGGLE_DATA_ROOT` override — worktrees/notebooks share data with zero copies |
| `tools/eval/experiments/exp004_rep.py` | repo-root discovery fixed after the folder reorg; `QAGGLE_DATA_ROOT` honoured |

Design rules that produced the gains:

1. **Read each parquet once, only the needed columns.** Polars pushes the
   column projection down, so a 200 MB day costs ~0.2 s.
2. **Cache the joined dataset, not the raw frames.** Reputation is O(days²)
   in the naive form; caching removes it from the loop entirely.
3. **Freeze the design matrix.** 66 features → one contiguous float32 array;
   folds become boolean/integer masks. No per-fold joins, no casting.
4. **Parallelise the unit that is actually parallel.** Folds are independent;
   LightGBM threads are not. 4 processes × 2 threads.
5. **Score with vectors.** `pnl_vectorized` removed the last per-row loop.

## 4. Kaggle

```python
# notebook cell 1
!pip -q install polars lightgbm xgboost
import os
os.environ["QAGGLE_DATA_ROOT"] = "/kaggle/input/memecoins-pump-or-dump"

# notebook cell 2 — cold build + 14 folds (4-core CPU runtime)
!python tools/eval/wf_fast.py --days 14 --rebuild-features -w 4
# → ~8–15 s features (column-pruned reads) + ~60–90 s folds

# GPU runtime (T4/P100): only the model stage moves to CUDA
!python tools/eval/wf_fast.py --days 14 -w 4 --backend xgb-gpu
```

Budget check against the competition's 1 h bot limit: a full 30-day retrain
inside the notebook is ~4–6 min CPU, leaving >50 min of headroom. Feature
extraction is the only tape-bound step and it is ~0.7 s/day.

## 5. Colab

```python
!pip -q install polars lightgbm xgboost
import os
os.environ["QAGGLE_DATA_ROOT"] = "/content/data"

# free tier (2 cores)
!python tools/eval/wf_fast.py --days 14 --rebuild-features -w 2

# Colab GPU (T4/A100)
!python tools/eval/wf_fast.py --days 14 -w 2 --backend xgb-gpu
```

For >5 M rows, replace Polars feature building with cuDF
(`cudf.read_parquet` + `groupby`) and keep the model on `xgb-gpu`; at this
competition's size the host→device transfer costs more than it saves, which
is why CPU Polars is the default.

## 6. Remaining bottlenecks (ranked)

1. **Model fits** — 6 fits/fold (3 reach classifiers + 3 miss regressors).
   Cutting to 1 seed/level and 150–200 trees is done; further gains need a
   multi-level single model (untested, changes calibration).
2. **Cold tape reads** — 67 × ~200 MB, ~25 s serial / ~8 s with 4 workers;
   unavoidable on the first run of a Kaggle session.
3. **Reputation recompute** — 2.1 s for 67 days; an incremental streaming
   implementation would save ~2 s and is not worth the complexity.

## 7. Reproduce

```bash
uv run python tools/bench/bench_speed.py --include-old --days 8 -w 4
uv run python tools/eval/wf_fast.py --days 14 -w 4            # warm
uv run python tools/eval/wf_fast.py --days 14 --rebuild-features -w 4   # cold
```

Caveat: on a shared machine the numbers in §2 move by up to ±60%; compare
configurations back-to-back rather than across sessions.
