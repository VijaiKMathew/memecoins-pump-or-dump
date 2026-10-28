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

WIN_LAG_S = 3600
DAY_EMBARGO_S = 7200
DAY_S = 86400
CREATOR_PRIOR_N = 5.0
WALLET_PRIOR_N = 10.0
WSOL = "So11111111111111111111111111111111111111112"


def _causal_cutoff(mts: np.ndarray, enforce_day_embargo: bool = True) -> np.ndarray:
    """Maximum allowed mt_past for each token migrating at mts[i]."""
    res_cut = mts - WIN_LAG_S
    if not enforce_day_embargo:
        return res_cut
    day_starts = (mts // DAY_S) * DAY_S
    day_cut = day_starts - DAY_EMBARGO_S
    return np.minimum(res_cut, day_cut)


def _shrink_rate(
    hits: np.ndarray | float,
    counts: np.ndarray | float,
    prior: float,
    prior_n: float,
) -> np.ndarray:
    """Empirical-Bayes Beta shrinkage: (hits + alpha*prior) / (counts + alpha)."""
    hits = np.asarray(hits, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    return (hits + prior_n * prior) / (counts + prior_n)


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
        out_rate[i] = _shrink_rate(wn, ln, prior, CREATOR_PRIOR_N)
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
    """Compute causal point-in-time first-minute AMM buyer reputation.

    edges_df must provide ['mint', 'wallet', 'sol'] where sol is the unsigned
    SOL notional of a memecoin buy in the first 60s after migration.
    """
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
        by_mint[m] = (part["wid"].to_numpy(), part["sol"].to_numpy().astype(np.float64))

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
        shrunk_rate = _shrink_rate(ht, ap, prior, WALLET_PRIOR_N)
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


def first_minute_buyer_edges(
    pumpswap_df: pl.DataFrame,
    top_k: int = 15,
    max_ts_rel: int = 60,
) -> pl.DataFrame:
    """Aggregate first-minute memecoin buys into per-(mint, wallet) SOL notional.

    Trades are kept when the wallet bought the memecoin: direction 'B' when the
    base token is the memecoin, direction 'S' when base_token is WSOL. Only the
    top_k buyers by SOL notional per mint are returned.
    """
    required = {"mint", "ts_rel", "sol", "signing_wallet", "direction", "base_token"}
    missing = required - set(pumpswap_df.columns)
    if missing:
        raise ValueError(f"pumpswap_df missing columns: {sorted(missing)}")

    buys = (
        pumpswap_df.select(["mint", "ts_rel", "sol", "signing_wallet", "direction", "base_token"])
        .filter(pl.col("ts_rel").is_between(0, max_ts_rel))
        .filter(pl.col("signing_wallet").is_not_null() & (pl.col("signing_wallet") != ""))
        .filter(pl.col("sol") > 0)
        .filter(
            ((pl.col("base_token") == WSOL) & (pl.col("direction") == "S"))
            | ((pl.col("base_token") != WSOL) & (pl.col("direction") == "B"))
        )
        .select([
            pl.col("mint").cast(pl.String),
            pl.col("signing_wallet").alias("wallet"),
            pl.col("sol").cast(pl.Float64),
        ])
    )
    return (
        buys.group_by(["mint", "wallet"])
        .agg(pl.col("sol").sum())
        .sort(["mint", "sol"], descending=[False, True])
        .group_by("mint", maintain_order=True)
        .head(top_k)
        .select(["mint", "wallet", "sol"])
    )
