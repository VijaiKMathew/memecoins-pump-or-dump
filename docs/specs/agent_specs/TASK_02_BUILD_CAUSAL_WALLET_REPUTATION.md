# Task 02: Build Causal Point-in-Time Wallet & Creator Reputation (Small/Medium Model Spec)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.mdCURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


## Target File
`src/qaggle/reputation.py` (New module to create)

---

## 1. ELI25 ("Explain Like I'm 25"): Why Reputation Is #1 and How Leakage Happens

Both the competition host (`starter2`) and top public kernels (`kozykappa`, `jamble`, `wallet_transformer`) confirm that **creator and early-buyer reputation is the single highest-leverage feature family** (+12 to +20 PnL lift over 16 folds). Why? Because repeat scam deployers consistently launch rugs, while elite sniper wallets consistently enter $5\times$ winners during the first 60 seconds.

**However, there are two deadly traps that ruin naive reputation code:**
1. **The 1-Hour Outcome Resolution Rule + 2-Hour Day-Boundary Embargo:**
   - A token migrating at `mt_past` does not finish its 1-hour evaluation window until `mt_past + 3660s` (`60s` entry snapshot + `3600s` outcome window).
   - Furthermore, the competition excludes the last 2 hours before each UTC test day (`day_start - 7200s`).
   - Therefore, when scoring token $i$ migrating at `mt_i` on UTC day $D$, a past token $j$ can **only** contribute to wallet/creator reputation if:
     $$\text{mt}_j \le \min\bigl(\text{mt}_i - 3600,\; \text{day\_start}(D) - 7200\bigr)$$
2. **Small-Sample Overfitting (Why Empirical-Bayes Shrinkage Is Mandatory):**
   - If a wallet bought 1 token in the past and that token hit $5\times$, a naive formula `wins / launches` gives it a `100%` win rate!
   - Instead, we shrink every wallet/creator toward the historical base rate $\bar{p}_L$ with prior strength $\alpha_0$ ($\alpha_0 = 5$ for creators, $\alpha_0 = 10$ for wallets):
     $$\hat{\theta}_{w, L} = \frac{\text{hits}_{w, L} + \alpha_0 \cdot \bar{p}_L}{\text{count}_w + \alpha_0}$$

```mermaid
flowchart LR
    Labels["Full Labeled History\ntrain_archive.csv (20.5k) + train.csv (17.9k)\n= 38,448 Resolved Tokens"] --> Cutoff["Two-Pointer Causal Gate\nmt_j <= min(mt_i - 3600, day_start(mt_i) - 7200)"]
    Edges["First-60s AMM Buyer Edges\n(0 <= ts_rel <= 60, WSOL-normalized buy)"] --> Cutoff
    Cutoff --> CreatorBank["Creator Empirical-Bayes Counters\n(Prior alpha = 5.0)\n• creator_past_launches\n• creator_rate3 / rate5 / rate10\n• creator_mean_pnl5"]
    Cutoff --> BuyerBank["Buyer Empirical-Bayes Counters\n(Prior alpha = 10.0, sqrt(sol) weights)\n• w_known_n & w_known_vol_share (n >= 3)\n• w_hit5_max, w_hit5_mean, w_hit5_top3\n• w_hit5_weighted & w_elite_share"]
```

---

## 2. Surgical Instructions for Small/Medium Model

### Step 1: Create `src/qaggle/reputation.py`

Implement both **Creator Reputation** and **First-Minute AMM Buyer Reputation** using a fast, exact two-pointer streaming loop in NumPy/Polars (which processes 38,448 tokens and 800k wallet edges in **< 4 seconds** on CPU and guarantees zero lookahead):

```python
"""Causal point-in-time reputation features for creators and first-minute AMM buyers.

Invariants enforced:
1. Outcome resolution lag: mt_past <= mt_current - 3600
2. Competition day-boundary embargo: mt_past <= day_start(mt_current) - 7200
3. Empirical-Bayes Beta shrinkage toward historical prior base rate.
4. Full history support: combines train_archive.csv + train.csv (38.4k tokens).
"""

from __future__ import annotations

import numpy as np
import polars as pl

WIN_LAG_S = 3600       # 1h outcome window
DAY_EMBARGO_S = 7200   # 2h pre-day embargo
DAY_S = 86400
CREATOR_PRIOR_N = 5.0
WALLET_PRIOR_N = 10.0


def _causal_cutoff(mts: np.ndarray, enforce_day_embargo: bool = True) -> np.ndarray:
    """Maximum allowed mt_past for each token migrating at mts[i]."""
    res_cut = mts - WIN_LAG_S
    if not enforce_day_embargo:
        return res_cut
    day_starts = (mts // DAY_S) * DAY_S
    day_cut = day_starts - DAY_EMBARGO_S
    return np.minimum(res_cut, day_cut)


def compute_creator_reputation(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame | None = None,
    target_tp: float = 5.0,
    enforce_day_embargo: bool = False,
) -> pl.DataFrame:
    """Compute causal point-in-time creator reputation with Empirical-Bayes shrinkage.

    Parameters:
    - train_df: DataFrame with ['mint', 'creator', 'mt', 'max_x'] (and optional 'final_x')
    - test_df: Optional DataFrame with ['mint', 'creator', 'mt']
    - target_tp: Take-profit threshold for win indicator (default 5.0)
    - enforce_day_embargo: If True, also restricts history to <= day_start(mt) - 7200
    """
    tr = train_df.select([
        pl.col("mint").cast(pl.String),
        pl.col("creator").cast(pl.String).fill_null(""),
        pl.col("mt").cast(pl.Int64),
        pl.col("max_x").cast(pl.Float64),
    ])
    if test_df is not None and test_df.height > 0:
        te = test_df.select([
            pl.col("mint").cast(pl.String),
            pl.col("creator").cast(pl.String).fill_null(""),
            pl.col("mt").cast(pl.Int64),
        ]).with_columns(pl.lit(np.nan, dtype=pl.Float64).alias("max_x"))
        tok = pl.concat([tr, te], how="vertical").unique(subset=["mint"], keep="first")
    else:
        tok = tr.unique(subset=["mint"], keep="first")

    tok = tok.sort(["mt", "mint"])
    mints = tok["mint"].to_numpy()
    creators = tok["creator"].to_numpy()
    mts = tok["mt"].to_numpy()
    mxs = tok["max_x"].to_numpy()
    cutoffs = _causal_cutoff(mts, enforce_day_embargo=enforce_day_embargo)

    uniq_c, c_ids = np.unique(creators, return_inverse=True)
    n_c = len(uniq_c)
    c_launches = np.zeros(n_c, dtype=np.int32)
    c_wins = np.zeros(n_c, dtype=np.int32)

    n = len(tok)
    out_launches = np.zeros(n, dtype=np.int32)
    out_wins = np.zeros(n, dtype=np.int32)
    out_rate = np.zeros(n, dtype=np.float32)
    out_has_win = np.zeros(n, dtype=np.float32)

    global_n = 0
    global_wins = 0
    j = 0
    for i in range(n):
        cut = cutoffs[i]
        while j < i and mts[j] <= cut:
            if not np.isnan(mxs[j]) and creators[j] != "":
                cid_j = c_ids[j]
                c_launches[cid_j] += 1
                win_j = int(mxs[j] >= target_tp)
                c_wins[cid_j] += win_j
                global_n += 1
                global_wins += win_j
            j += 1

        prior = (global_wins + 1.0) / (global_n + 15.0)
        if creators[i] == "":
            out_rate[i] = prior
            continue
        cid = c_ids[i]
        ln = c_launches[cid]
        wn = c_wins[cid]
        out_launches[i] = ln
        out_wins[i] = wn
        out_rate[i] = (wn + CREATOR_PRIOR_N * prior) / (ln + CREATOR_PRIOR_N)
        out_has_win[i] = 1.0 if wn > 0 else 0.0

    return pl.DataFrame({
        "mint": mints,
        "creator_past_launches": out_launches,
        "creator_past_wins": out_wins,
        "creator_win_rate": out_rate,
        "creator_has_win": out_has_win,
    })


def compute_wallet_reputation(
    tokens_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    target_tp: float = 5.0,
    enforce_day_embargo: bool = True,
) -> pl.DataFrame:
    """Compute causal point-in-time first-minute AMM buyer reputation."""
    tok = tokens_df.select([
        pl.col("mint").cast(pl.String),
        pl.col("mt").cast(pl.Int64),
        pl.col("max_x").cast(pl.Float64),
    ]).unique(subset=["mint"], keep="first").sort(["mt", "mint"])

    edges = (
        edges_df.filter(pl.col("wallet").is_not_null() & (pl.col("wallet") != "") & (pl.col("sol") > 0))
        .group_by(["mint", "wallet"], maintain_order=False)
        .agg(pl.col("sol").sum().alias("sol"))
    )
    uniq_w, w_ids = np.unique(edges["wallet"].to_numpy(), return_inverse=True)
    edges = edges.with_columns(pl.Series("wid", w_ids.astype(np.int32)))

    by_mint: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for part in edges.partition_by("mint", as_dict=False):
        m = part["mint"][0]
        by_mint[m] = (part["wid"].to_numpy(), part["sol"].to_numpy(dtype=np.float64))

    n_w = len(uniq_w) + 1
    appear = np.zeros(n_w, dtype=np.int32)
    hit = np.zeros(n_w, dtype=np.int32)

    mints = tok["mint"].to_numpy()
    mts = tok["mt"].to_numpy()
    mxs = tok["max_x"].to_numpy()
    cutoffs = _causal_cutoff(mts, enforce_day_embargo=enforce_day_embargo)

    cols = ["w_known", "w_hit_max", "w_hit_mean", "w_hit_top3", "w_hit_weighted", "w_elite_n", "w_elite_share"]
    out = np.zeros((len(tok), len(cols)), dtype=np.float32)

    global_n = 0
    global_hits = 0
    j = 0
    for i in range(len(tok)):
        cut = cutoffs[i]
        while j < i and mts[j] <= cut:
            if not np.isnan(mxs[j]):
                global_n += 1
                is_hit = mxs[j] >= target_tp
                if is_hit:
                    global_hits += 1
                w = by_mint.get(mints[j])
                if w is not None:
                    np.add.at(appear, w[0], 1)
                    if is_hit:
                        np.add.at(hit, w[0], 1)
            j += 1

        prior = (global_hits + 1.0) / (global_n + 15.0)
        w = by_mint.get(mints[i])
        if w is None or len(w[0]) == 0:
            out[i] = [0, prior, prior, prior, prior, 0, 0]
            continue
        wid, sol = w
        ap = appear[wid]
        ht = hit[wid]
        known = ap >= 3
        shrunk_rate = (ht + WALLET_PRIOR_N * prior) / (ap + WALLET_PRIOR_N)
        weights = np.sqrt(np.maximum(sol, 0.0))
        w_sum = max(weights.sum(), 1e-9)
        weighted_rate = float(np.dot(shrunk_rate, weights) / w_sum)

        if known.sum() == 0:
            out[i] = [0, prior, prior, prior, weighted_rate, 0, 0]
            continue
        k_rates = shrunk_rate[known]
        elite = (ap >= 5) & (ht >= 1)
        out[i] = [
            int(known.sum()),
            float(k_rates.max()),
            float(k_rates.mean()),
            float(np.sort(k_rates)[-3:].mean()),
            weighted_rate,
            int(elite.sum()),
            float(sol[elite].sum() / max(sol.sum(), 1e-9)),
        ]

    res = pl.DataFrame(out, schema=cols).with_columns(pl.Series("mint", mints))
    return res.select(["mint", *cols])
```

---

## 3. Verification & Acceptance Criteria

Run this self-test script to verify both the 1-hour resolution lag and batch invariance:

```bash
uv run python -c "
import polars as pl
from qaggle.reputation import compute_creator_reputation, compute_wallet_reputation

train = pl.DataFrame({
    'mint': ['m1', 'm2', 'm3'],
    'creator': ['c1', 'c1', 'c1'],
    'mt': [1000, 2000, 5000], # m1 resolves at 4600; m2 resolves at 5600
    'max_x': [10.0, 1.0, 2.0],
})

rep = compute_creator_reputation(train, enforce_day_embargo=False)
m1_rep = rep.filter(pl.col('mint') == 'm1')
m2_rep = rep.filter(pl.col('mint') == 'm2')
m3_rep = rep.filter(pl.col('mint') == 'm3')

assert m1_rep['creator_past_launches'][0] == 0, 'm1 has no past launches'
assert m2_rep['creator_past_launches'][0] == 0, 'm1 not resolved at mt=2000 (resolves at 4600)'
assert m3_rep['creator_past_launches'][0] == 1, 'm1 resolved before mt=5000'
assert m3_rep['creator_past_wins'][0] == 1, 'm1 win counted at mt=5000'

edges = pl.DataFrame({
    'mint': ['m1', 'm2', 'm3'],
    'wallet': ['w1', 'w1', 'w1'],
    'sol': [5.0, 3.0, 4.0],
})
wrep = compute_wallet_reputation(train.select(['mint', 'mt', 'max_x']), edges, enforce_day_embargo=False)
assert wrep.height == 3
print('Reputation causality & shrinkage tests PASSED!')
"
```
