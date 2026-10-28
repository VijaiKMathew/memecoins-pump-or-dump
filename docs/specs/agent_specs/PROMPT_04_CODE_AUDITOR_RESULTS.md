# Master Prompt 4 Execution: Zero-Tolerance Code Reviewer & DQ Gatekeeper

**Source Prompt:** [`agent_specs/FRONTIER_AGENT_PLAYBOOK.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md) — *Master Prompt 4*  
**Role:** Principal Security & Quantitative Code Auditor (`memecoins-pump-or-dump`)  
**Audited Scope:** Working-tree `git diff` + Untracked Evaluation Scripts (`tools/eval/lift_analysis.py`, `tools/eval/honest_tp_sweep.py`) + Active Feature/Model Modules (`src/qaggle/features.py`, `tools/eval/experiments/exp004_rep.py`, `tools/eval/starter2_features.py`, `tools/eval/starter2_model.py`, `notebooks/kernels/starter2_kernel.py`) against [`AGENTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/AGENTS.md)

---

## Overall Audit Verdict

**`VERDICT: FAIL`** (Conditional on fixing 7 concrete defects identified below before final league submission)

While the modified 1-line path fallback in [`notebooks/kernels/starter2_kernel.py`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/starter2_kernel.py) (`DATA = os.environ.get("COMP_DATA") or find_data()`) is clean and legal, a full zero-tolerance audit of the active repository modules and untracked scripts against the 4 binding checklists in [`AGENTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/AGENTS.md) exposes **7 critical defects** across leakage, microstructure sign inversion, missing archive history, and day-boundary embargo rules.

---

## 1. Checklist-by-Checklist Audit Matrix

| Audit Gate (`AGENTS.md`) | Status | Audited Files & Findings Summary |
|---|---|---|
| **1. Future / Label Leakage Check** | **FAIL** | • [`src/qaggle/features.py:42`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/src/qaggle/features.py) emits raw Unix timestamp `_curve_last_ts` (`pl.col("ts").max()`), which is not dropped in `curve_feats()` or `build_day()`.<br>• [`notebooks/kernels/starter2_kernel.py:149`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/starter2_kernel.py) and [`tools/eval/starter2_features.py:167`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/starter2_features.py) advance wallet reputation pointer using only `mts[j] <= mts[i] - WIN` (`3600s`), omitting the mandatory **2-hour pre-day training embargo** (`mts[j] <= day_start(mts[i]) - 7200`, Failure Atlas `F-06`). |
| **2. One-Token-One-Decision & Batch-Invariance Check** | **PASS (Prod) / WARN (Scratch)** | • Production inference in [`notebooks/kernels/starter2_kernel.py:203-209`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/starter2_kernel.py) and [`tools/eval/starter2_model.py:88-90`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/starter2_model.py) computes `thr` strictly on `p_cal` (`old -> cal`) and applies `p_te >= thr` token-by-token (batch-invariant to `atol = 1e-12`).<br>• **Warning:** Untracked [`tools/eval/lift_analysis.py:73`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/lift_analysis.py) computes `thr = float(O.p.quantile(cut))` on pooled out-of-fold predictions (`F-02` / `F-08` if ever copied into a submission script). |
| **3. Domain & Microstructure Correctness Check** | **FAIL** | • **Unsigned `sol` Bug:** [`src/qaggle/features.py:31-32,74`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/src/qaggle/features.py) uses `pl.col("sol") > 0` for buys and `pl.col("sol") < 0` for sells, and [`tools/eval/experiments/exp004_rep.py:73,83`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/experiments/exp004_rep.py) uses `sol > 0` to identify buyers. Since `sol >= 0` always, every sell is misclassified as a buy.<br>• **Missing WSOL Base-Token Inversion:** [`notebooks/kernels/starter2_kernel.py:59,131`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/starter2_kernel.py) and [`tools/eval/starter2_features.py:41,149`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/starter2_features.py) check `direction.str.startswith("B")` without reading `base_token` or inverting when `base_token == WSOL`.<br>• **Reverted Curve Swaps (`failed == 1`):** [`src/qaggle/features.py:28-43`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/src/qaggle/features.py) and [`tools/eval/experiments/exp004_rep.py:80-83`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/experiments/exp004_rep.py) include `failed == 1` curve swaps inside `c_n`, `c_sol_vol`, `c_p_last`, and curve wallet rosters.<br>• **Missing `train_archive.csv` Join:** [`notebooks/kernels/starter2_kernel.py:182`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/starter2_kernel.py) and [`tools/eval/starter2_features.py:194`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/starter2_features.py) load only `train.csv` (17.9k rows), ignoring `train_archive.csv` (20.5k rows) for wallet reputation history. |
| **4. Kaggle Bot Sandbox Check** | **WARN** | • [`notebooks/kernels/starter2_kernel.py:210`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/notebooks/kernels/starter2_kernel.py) writes `TE.mint` from `test.csv` directly without re-indexing against `sample_submission.csv` or wrapping in an atomic temp-file rename.<br>• [`tools/eval/experiments/exp004_rep.py:185`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/experiments/exp004_rep.py) hardcodes `pl.lit(0).alias("is_test")` on both train and test rows, causing `test_snap = ds.filter(pl.col("is_test") == 1)` at line 277 to be empty (`0` rows) when `--submit` is run. |

---

## 2. Line-by-Line Findings & Exact Replacement Code

### Defect 1: `src/qaggle/features.py` (Lines 27–115) — Unsigned `sol` Bug, Reverted Curve Trades Included in Volume/Price, Missing WSOL Inversion, and Leaked `_curve_last_ts`

- **Exact Lines:**
  - Lines 28–42 (`curve_feats`): Filters `cur = pumpfun.filter(pl.col("ts_rel") < 0)` without `.filter(pl.col("failed") == 0)`, counts buys via `(pl.col("sol") > 0).sum().alias("c_n_buy")` and sells via `(pl.col("sol") < 0).sum().alias("c_n_sell")`, and creates `pl.col("ts").max().alias("_curve_last_ts")` which is never dropped in `.drop(["c_n_buy", "c_failed", "c_p_max", "c_first", "c_p_first"])` on line 61.
  - Lines 74–82 (`amm_feats`): Counts buys via `(pl.col("sol") > 0).sum().alias("a_n_buy")` without checking `direction` or inverting `base_token == WSOL`.
  - Lines 104–108 (`build_day`): Does not read `"direction"` or `"base_token"` from the parquet files.
- **Exact Replacement Code for `src/qaggle/features.py`:**

```python
WSOL = "So11111111111111111111111111111111111111112"


def curve_feats(pumpfun: pl.DataFrame) -> pl.DataFrame:
    cur_all = pumpfun.filter(pl.col("ts_rel") < 0)
    is_buy_expr = (
        pl.col("direction").cast(pl.String).fill_null("").str.to_lowercase().str.starts_with("b")
        if "direction" in cur_all.columns
        else (pl.col("sol") > 0)
    )
    cur_all = cur_all.with_columns(is_buy_expr.alias("is_buy"))
    cur = cur_all.filter(pl.col("failed") == 0)

    failed_agg = cur_all.group_by("mint").agg((pl.col("failed") != 0).sum().alias("c_failed"))

    g = cur.group_by("mint").agg(
        pl.len().alias("c_n"),
        pl.col("sol").sum().alias("c_sol_vol"),
        pl.col("is_buy").sum().alias("c_n_buy"),
        (~pl.col("is_buy")).sum().alias("c_n_sell"),
        pl.col("sol").abs().median().alias("c_med_sol"),
        (pl.col("sol").abs() >= 5).sum().alias("c_whales"),
        pl.col("wallet").n_unique().alias("c_wallets"),
        pl.col("ts_rel").min().alias("c_first"),
        pl.col("ts_rel").max().alias("c_last"),
        pl.col("new_price").drop_nulls().first().alias("c_p_first"),
        pl.col("new_price").drop_nulls().last().alias("c_p_last"),
        pl.col("new_price").drop_nulls().max().alias("c_p_max"),
    )
    top1 = (
        cur.with_columns(pl.col("sol").abs().alias("v"))
        .group_by(["mint", "wallet"], maintain_order=False).agg(pl.col("v").sum().alias("wv"))
        .group_by("mint").agg((pl.col("wv").max() / (pl.col("wv").sum() + 1e-9)).alias("c_top1_share"))
    )
    v_share_recent = (
        cur.with_columns(pl.col("sol").abs().alias("v"), (pl.col("ts_rel") >= -600).alias("recent"))
        .group_by("mint").agg(
            (pl.when(pl.col("recent")).then(pl.col("v")).otherwise(0.0).sum() / (pl.col("v").sum() + 1e-9)).alias("c_recent600_share")
        )
    )
    g = g.join(failed_agg, on="mint", how="left").join(top1, on="mint", how="left").join(v_share_recent, on="mint", how="left")
    return g.with_columns(
        pl.col("c_failed").fill_null(0),
        (pl.col("c_n_buy") / (pl.col("c_n") + 1e-9)).alias("c_buy_share"),
        (pl.col("c_failed") / (pl.col("c_n") + pl.col("c_failed") + 1e-9)).alias("c_failed_share"),
        (pl.col("c_p_last") / (pl.col("c_p_first") + 1e-12)).alias("c_ret"),
        (pl.col("c_p_last") / (pl.col("c_p_max") + 1e-12)).alias("c_dd"),
        (pl.col("c_last") - pl.col("c_first")).alias("c_duration"),
        (pl.col("c_whales") / (pl.col("c_n") + 1e-9)).alias("c_whale_share"),
    ).drop(["c_n_buy", "c_failed", "c_p_max", "c_first", "c_p_first"]).drop_nulls(subset=["c_p_last"])
```

---

### Defect 2: `notebooks/kernels/starter2_kernel.py` (Lines 27–28, 58–60, 127–133) & `tools/eval/starter2_features.py` (Lines 30, 40–42, 146–151) — Missing `base_token == WSOL` Inversion in AMM Swaps

- **Exact Lines:**
  - `AMM_COLS = ["mint", "ts_rel", "tx_idx", "direction", "sol", "new_price", "signing_wallet"]` omits `"base_token"`.
  - `df["is_buy"] = df.direction.astype(str).str.upper().str.startswith("B").astype(np.int8)` in `tape_features()` and `a.direction.astype(str).str.upper().str.startswith("B")` in `build_reputation()` treat `"B"` as buying the memecoin even when `base_token == WSOL` (which is actually selling the memecoin for WSOL).
- **Exact Replacement Code for `notebooks/kernels/starter2_kernel.py` and `tools/eval/starter2_features.py`:**

```python
WSOL = "So11111111111111111111111111111111111111112"
CURVE_COLS = ["failed", "mint", "ts_rel", "tx_idx", "direction", "sol", "new_price", "wallet"]
AMM_COLS = ["mint", "ts_rel", "tx_idx", "direction", "base_token", "sol", "new_price", "signing_wallet"]


def _amm_is_buy(a: pd.DataFrame) -> pd.Series:
    raw_b = a["direction"].astype(str).str.upper().str.startswith("B")
    if "base_token" in a.columns:
        sol_base = a["base_token"].astype(str).str.strip("\x00").eq(WSOL)
        return np.where(sol_base, ~raw_b, raw_b).astype(np.int8)
    return raw_b.astype(np.int8)
```
And inside `tape_features(c, a)`:
```python
    c["is_buy"] = c.direction.astype(str).str.upper().str.startswith("B").astype(np.int8)
    a["is_buy"] = _amm_is_buy(a)
```
And inside `build_reputation(days, train, test)`:
```python
    AMM_MIN = ["mint", "ts_rel", "direction", "base_token", "sol", "signing_wallet"]
    edges = []
    for _, _, ap in days:
        a = pd.read_parquet(ap, columns=AMM_MIN).rename(columns={"signing_wallet": "wallet"})
        is_buy = _amm_is_buy(a) == 1
        a = a[is_buy & (a.ts_rel >= 0) & (a.ts_rel <= 60)]
        edges.append(a.groupby(["mint", "wallet"], as_index=False).sol.sum())
```

---

### Defect 3: `notebooks/kernels/starter2_kernel.py` (Lines 148–156) & `tools/eval/starter2_features.py` (Lines 166–174) — Missing 2-Hour Day-Boundary Embargo in Reputation Two-Pointer Loop (`F-06`)

- **Exact Lines:**
  - `while j < len(tok) and mts[j] <= mts[i] - WIN:` only enforces the 1-hour resolution lag (`WIN = 3600`), allowing outcomes from `[day_start - 7200, day_start)` or earlier on the same UTC day to enter wallet reputation on test/eval days, violating the competition's 2-hour pre-day training cutoff (`day_start - 7200`, Failure Atlas `F-06`).
- **Exact Replacement Code:**

```python
    mts, mxs, mints = tok.mt.values, tok.max_x.values, tok.mint.values
    # Compute UTC day_start (00:00:00 UTC) for each token and enforce BOTH 1h lag AND 2h day-boundary embargo
    day_starts = (mts // 86400) * 86400
    cutoff_ts = np.minimum(mts - WIN, day_starts - 7200)
    out = np.full((len(tok), len(REPF)), np.nan)
    j = 0
    for i in range(len(tok)):
        while j < len(tok) and mts[j] <= cutoff_ts[i]:
            if not np.isnan(mxs[j]):
                w = by_mint.get(mints[j])
                if w is not None:
                    np.add.at(appear, w[0], 1)
                    if mxs[j] >= K:
                        np.add.at(hit, w[0], 1)
            j += 1
```

---

### Defect 4: `notebooks/kernels/starter2_kernel.py` (Line 182) & `tools/eval/starter2_features.py` (Line 194) — Missing `train_archive.csv` Join & Deduplication

- **Exact Lines:**
  - `train = pd.read_csv(f"{DATA}/train.csv")` ignores `train_archive.csv` (20,537 historical tokens), cutting wallet and creator reputation coverage by more than half.
- **Exact Replacement Code:**

```python
def load_full_train(data_dir: str) -> pd.DataFrame:
    parts = []
    for fname in ("train_archive.csv", "train.csv"):
        fpath = os.path.join(data_dir, fname)
        if os.path.exists(fpath):
            df = pd.read_csv(fpath)
            if "finalx" in df.columns:
                df = df.rename(columns={"finalx": "final_x"})
            parts.append(df)
    full = pd.concat(parts, ignore_index=True)
    return full.drop_duplicates(subset=["mint"], keep="last").sort_values("mt", kind="stable").reset_index(drop=True)
```

---

### Defect 5: `tools/eval/experiments/exp004_rep.py` (Lines 70–88 & 183–187) — Broken `is_test = 0` Flag on Test Rows & Unsigned `sol > 0` Buyer Filter

- **Exact Lines:**
  - Lines 70–88 (`build_roster`): Filters `pl.col("sol") > 0` on both AMM and curve swaps without checking `direction`, `base_token`, or `failed == 0`.
  - Lines 183–186 (`build_base`):
    ```python
    mt_rows = pl.concat([tr.select(["mint", "mt"]), te]).with_columns(
        pl.lit(0).alias("is_test")
    )
    ```
    sets `is_test = 0` for all rows including `te`, so `test_snap = ds.filter(pl.col("is_test") == 1)` at line 277 produces an empty DataFrame and writes an all-zero submission when `--submit` is passed!
- **Exact Replacement Code for `tools/eval/experiments/exp004_rep.py` (Lines 183–187):**

```python
        tr = labels.filter(pl.col("day") == d).select(["mint", "mt", "max_x", "final_x"])
        te = test.filter(pl.col("day") == d).select(["mint", "mt"])
        mt_rows = pl.concat([
            tr.select(["mint", "mt"]).with_columns(pl.lit(0).alias("is_test")),
            te.select(["mint", "mt"]).with_columns(pl.lit(1).alias("is_test")),
        ])
```

---

### Defect 6: `notebooks/kernels/starter2_kernel.py` (Line 210) — Align `submission.csv` Dynamically to `sample_submission.csv` Mints

- **Exact Line:**
  - `pd.DataFrame({"mint": TE.mint, "tp": tp}).to_csv("submission.csv", index=False)` writes in `TE` (`mt`-sorted) order rather than preserving the exact `sample_submission.csv` row order and schema guard.
- **Exact Replacement Code:**

```python
    sub_path = os.path.join(DATA, "sample_submission.csv")
    sample = pd.read_csv(sub_path) if os.path.exists(sub_path) else TE[["mint"]].copy()
    tp_map = dict(zip(TE["mint"].values, tp))
    sample["tp"] = [float(tp_map.get(m, 0.0)) for m in sample["mint"].values]
    sample["tp"] = np.where((sample["tp"] >= 3.0) & (sample["tp"] <= 100.0), np.round(sample["tp"], 4), 0.0)
    tmp_path = "submission.csv.tmp"
    sample[["mint", "tp"]].to_csv(tmp_path, index=False)
    os.replace(tmp_path, "submission.csv")
```
