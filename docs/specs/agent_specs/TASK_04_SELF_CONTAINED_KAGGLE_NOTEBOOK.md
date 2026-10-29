# Task 04: Build Self-Contained Kaggle Submission Pipeline & Notebook (Small/Medium Model Spec)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.mdCURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


## Target Files
1. `notebooks/pipelines/submission_pipeline.py` (Self-contained standalone script)
2. `notebooks/championship_submission.ipynb` (Exported Kaggle kernel)

---

## 1. ELI25 ("Explain Like I'm 25"): How the Kaggle Bot Scores Us Over 14 Days

When the competition freezes on **2026-11-30**, the organizer's bot takes our single ranked notebook and runs it **once per day for 14 consecutive days (`2026-12-01` to `2026-12-14`)** on fresh, unseen market data.
- **No Cached Models Allowed:** You cannot embed `.pkl` weights, base64 strings, or pre-computed wallet tables. Every daily bot run must read the attached 30-day rolling parquets + CSVs, extract features, build causal reputation, fit LightGBM/CatBoost from scratch, calibrate the threshold on trailing resolved training days, and output `submission.csv`—all inside **1 hour on 4 CPU cores and 31 GB RAM with zero internet**.
- **Dynamic File Layouts & Row Counts:**
  - On Kaggle, the input directory can be `/kaggle/input/competitions/memecoins-pump-or-dump` or `/kaggle/input/memecoins-pump-or-dump`.
  - Swap parquets can be flat (`day_YYYY-MM-DD_pumpswap_all_swaps.parquet`) or folder-partitioned (`trades/day=YYYY-MM-DD/pumpswap_all_swaps.parquet`).
  - `test.csv` and `sample_submission.csv` row counts change every day (`455` on Oct 25, `454` on Oct 26, `427` on Oct 27). Never hardcode `455`!
  - If any unexpected exception occurs on Day 9 of 14, an uncaught crash scores an `ERROR`—whereas an atomic fallback writing `tp = 0` for all `sample_submission.csv` mints scores a clean `0.00` for that day and keeps you in the race!

```mermaid
flowchart TB
    Start["Bot Starts Daily Run\n(4 CPU cores, 31GB RAM, 1h limit)"] --> Locate["1. Dynamic Path Resolver\nCheck /kaggle/input/competitions/...\nand trades/day=* vs day_*_*.parquet"]
    Locate --> SafeWrite["2. Write Immediate Fallback submission.csv\n(All tp = 0 matching sample_submission.csv)"]
    SafeWrite --> Scan["3. Polars Day-by-Day Tape Scanner\n• Curve (ts_rel <= 0, failed == 0 vs 1)\n• AMM (0 <= ts_rel <= 60, WSOL-normalized)\n• Launch + pfamm_migrations"]
    Scan --> Rep["4. Streaming Causal Reputation\ntrain_archive + train (38.4k rows)\nmt_j <= min(mt_i - 3600, day_start - 7200)"]
    Rep --> Fit["5. Out-of-Time Threshold Calibration & Refit\n• Calibrate tau* on last 5 resolved train days\n• Refit 5-seed cascade on all resolved train rows"]
    Fit --> Predict["6. Per-Token Prediction & Atomic Replace\n• Verify batch invariance on 10 rows\n• Write submission.csv.tmp -> os.replace"]
```

---

## 2. Surgical Instructions for Small/Medium Model

### Step 1: Implement `notebooks/pipelines/submission_pipeline.py`

Write `notebooks/pipelines/submission_pipeline.py` as a 100% self-contained script (zero imports from local-only helper packages so it can be pasted directly into a single Kaggle notebook cell):

```python
"""Self-contained Kaggle championship pipeline for memecoins-pump-or-dump.

Complies with all binding rules:
- Trains from scratch inside the run (no pre-trained weights or external data).
- CPU only (4 threads), < 25 min cold runtime, < 8 GB peak RAM.
- Enforces 1h outcome resolution + 2h day-boundary embargo.
- Enforces one-token-one-decision (batch invariance verified via assertion).
- Writes atomic submission.csv matching sample_submission.csv exactly.
"""

from __future__ import annotations

import gc
import os
import re
import time
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_env_var, "4")

import lightgbm as lgb
import numpy as np
import polars as pl

WSOL = "So11111111111111111111111111111111111111112"
FEE = 0.3
LOSS_FLOOR = -1.0
WIN_LAG_S = 3600
DAY_EMBARGO_S = 7200
DAY_S = 86400
TARGET_TP = 5.0
KILL_BARRIER = 1.5
HOLD_CAL_DAYS = 5
SEEDS = (0, 1, 2, 3, 4)


def resolve_data_dir() -> Path:
    candidates = [
        Path("/kaggle/input/competitions/memecoins-pump-or-dump"),
        Path("/kaggle/input/memecoins-pump-or-dump"),
        Path("data/competition"),
        Path("../data/competition"),
    ]
    for p in candidates:
        if (p / "train.csv").is_file() and (p / "test.csv").is_file():
            return p
    if Path("/kaggle/input").exists():
        for hit in Path("/kaggle/input").rglob("train.csv"):
            if (hit.parent / "test.csv").is_file():
                return hit.parent
    raise FileNotFoundError("Could not locate competition data directory.")


def resolve_output_path() -> Path:
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/submission.csv")
    out_dir = Path("scratch")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "submission.csv"


def write_atomic_submission(sample_mints: list[str], tp_map: dict[str, float], out_path: Path) -> None:
    lines = ["mint,tp"]
    for m in sample_mints:
        v = float(tp_map.get(m, 0.0))
        if not np.isfinite(v) or v < 3.0 or v > 100.0:
            v = 0.0
        lines.append(f"{m},{0 if v == 0.0 else round(v, 4)}")
    tmp_path = out_path.with_suffix(".csv.tmp")
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)


def discover_tape_days(data_dir: Path) -> list[tuple[str, Path, Path]]:
    c_map: dict[str, Path] = {}
    a_map: dict[str, Path] = {}
    for p in data_dir.rglob("*.parquet"):
        m = re.search(r"day[=_-](\d{4}-\d{2}-\d{2})", str(p))
        if not m:
            continue
        day = m.group(1)
        if "pumpfun_all_swaps" in p.name:
            c_map[day] = p
        elif "pumpswap_all_swaps" in p.name:
            a_map[day] = p
    days = sorted(set(c_map.keys()) & set(a_map.keys()))
    return [(d, c_map[d], a_map[d]) for d in days]
```

And in `main()`:
1. Immediately write an all-zero fallback `submission.csv` from `sample_submission.csv` so the output file always exists.
2. Load `train_archive.csv` (if present) + `train.csv` + `test.csv`, standardize `finalx -> final_x`, and compute `day` from `mt`.
3. Extract per-day curve + AMM features + first-60s buyer edges for available tape days, join launch (`pumpfun_token_creation.csv`) and migration (`pfamm_migrations.csv`) metadata, and compute streaming creator + wallet reputation (`mt_j <= min(mt_i - 3600, day_start - 7200)`).
4. Calibrate the 5-seed cascade threshold $\tau^*$ on the last `HOLD_CAL_DAYS = 5` resolved training days (scored by a model trained strictly before them with the 2h embargo), refit the 5-seed cascade on all resolved training rows (`mt <= test_day_start - 7200`), assert batch invariance (`np.allclose` between scoring row 0 alone vs full test batch), and write the final atomic `submission.csv`.

---

## 3. Verification & Acceptance Criteria

Run the standalone pipeline and both gatekeepers:

```bash
uv run python notebooks/pipelines/submission_pipeline.py
uv run python tools/checks/check_submission.py --file scratch/submission.csv
uv run python tools/checks/check_pitfalls.py --file scratch/submission.csv
```

Expected output:
- `Submission OK: <N> rows, <K> non-zero tp`
- `Pitfalls OK (submission exists: .../scratch/submission.csv)`
