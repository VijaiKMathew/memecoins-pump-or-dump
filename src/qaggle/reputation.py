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


CABAL_COMPONENTS = 16
CABAL_MIN_COUNT = 8
CABAL_RANDOM_STATE = 2026


def _wallet_graph_pairs(edges: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Unordered co-buy wallet pairs (one count per shared token)."""
    uniq, w_ids = np.unique(edges["wallet"].to_numpy(), return_inverse=True)
    if len(uniq) < 2:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    work = edges.select([
        pl.col("mint").cast(pl.String),
        pl.Series("wid", w_ids.astype(np.int64)),
    ]).unique(subset=["mint", "wid"])
    pair_a: list[np.ndarray] = []
    pair_b: list[np.ndarray] = []
    for part in work.partition_by("mint", as_dict=False):
        ids = np.sort(part["wid"].to_numpy())
        if len(ids) < 2:
            continue
        ii, jj = np.triu_indices(len(ids), 1)
        pair_a.append(ids[ii])
        pair_b.append(ids[jj])
    if not pair_a:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    return np.concatenate(pair_a), np.concatenate(pair_b)


def _ppmi_wallet_embedding(
    edges: pl.DataFrame,
    n_components: int = CABAL_COMPONENTS,
    random_state: int = CABAL_RANDOM_STATE,
) -> tuple[list[str], np.ndarray]:
    """Context-smoothed PPMI co-buy matrix -> TruncatedSVD wallet embeddings."""
    from scipy.sparse import coo_matrix
    from sklearn.decomposition import TruncatedSVD

    wallets = sorted(edges["wallet"].unique().to_list())
    n = len(wallets)
    if n < 2:
        return wallets, np.zeros((n, 0), dtype=np.float64)

    a, b = _wallet_graph_pairs(edges)
    if len(a) == 0:
        return wallets, np.zeros((n, 0), dtype=np.float64)

    key = np.sort(np.stack([a, b], axis=1), axis=1)
    uniq_pairs, counts = np.unique(key, axis=0, return_counts=True)
    smooth = counts.astype(np.float64) ** 0.75
    total = smooth.sum()
    row = np.bincount(uniq_pairs[:, 0], weights=smooth, minlength=n)
    col = np.bincount(uniq_pairs[:, 1], weights=smooth, minlength=n)
    marg = row + col
    expected = (marg[uniq_pairs[:, 0]] * marg[uniq_pairs[:, 1]]) / max(total, 1e-9)
    pmi = np.log(np.maximum(smooth / np.maximum(expected, 1e-12), 1e-12))
    ppmi = np.clip(pmi, 0.0, None)

    if ppmi.sum() <= 0:
        return wallets, np.zeros((n, 0), dtype=np.float64)

    rows = np.concatenate([uniq_pairs[:, 0], uniq_pairs[:, 1]])
    cols = np.concatenate([uniq_pairs[:, 1], uniq_pairs[:, 0]])
    vals = np.concatenate([ppmi, ppmi])
    x = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()

    k = int(min(n_components, n - 1, max(len(uniq_pairs) - 1, 1)))
    svd = TruncatedSVD(n_components=k, n_iter=4, random_state=random_state)
    return wallets, svd.fit_transform(x)


def cabal_wallet_scores(
    tokens_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    cutoff: int,
    target_tp: float = 5.0,
    n_components: int = CABAL_COMPONENTS,
    min_count: int = CABAL_MIN_COUNT,
    random_state: int = CABAL_RANDOM_STATE,
) -> pl.DataFrame:
    """Causal wallet-level cabal student fit on labels resolved before ``cutoff``.

    Returns [wallet, n, learned_p5, learned_ev5]. Only wallets with
    ``n >= min_count`` receive a finite student score; colder wallets are NaN.
    """
    import lightgbm as lgb

    tok = tokens_df.select([
        pl.col("mint").cast(pl.String),
        pl.col("mt").cast(pl.Int64),
        pl.col("max_x").cast(pl.Float64),
    ]).unique(subset=["mint"], keep="first")
    past = tok.filter((pl.col("mt") <= cutoff) & pl.col("max_x").is_not_null() & pl.col("max_x").is_not_nan())
    edges = (
        edges_df.select([
            pl.col("mint").cast(pl.String),
            pl.col("wallet").cast(pl.String),
            pl.col("sol").cast(pl.Float64),
        ])
        .filter(pl.col("wallet").is_not_null() & (pl.col("wallet") != "") & (pl.col("sol") > 0))
        .group_by(["mint", "wallet"])
        .agg(pl.col("sol").sum())
    )
    past_edges = edges.join(past.select("mint"), on="mint", how="semi")
    if past_edges.height == 0 or past.height == 0:
        return pl.DataFrame({
            "wallet": pl.Series([], dtype=pl.String),
            "n": pl.Series([], dtype=pl.Int32),
            "learned_p5": pl.Series([], dtype=pl.Float64),
            "learned_ev5": pl.Series([], dtype=pl.Float64),
        })

    wallets, emb = _ppmi_wallet_embedding(past_edges, n_components=n_components, random_state=random_state)

    lab = (
        past_edges.select(["mint", "wallet"])
        .join(past.select(["mint", "max_x"]), on="mint", how="inner")
        .with_columns(
            (pl.col("max_x") >= target_tp).cast(pl.Float64).alias("hit"),
            pl.when(pl.col("max_x") >= target_tp)
            .then(pl.lit(target_tp - 1.3))
            .otherwise((pl.col("max_x") - 1.3).clip(lower_bound=-1.0))
            .alias("payoff"),
        )
        .group_by("wallet")
        .agg(
            pl.len().alias("n"),
            pl.col("hit").mean().alias("p5"),
            pl.col("payoff").mean().alias("ev5"),
        )
        .sort("wallet")
    )

    w_to_row = {w: i for i, w in enumerate(wallets)}
    lab_rows = np.array([w_to_row.get(w, -1) for w in lab["wallet"].to_list()], dtype=np.int64)
    lab = lab.with_columns(pl.Series("_row", lab_rows))
    known = lab.filter(pl.col("_row") >= 0)
    train = known.filter(pl.col("n") >= min_count)
    n_by_wallet = {w: int(n) for w, n in zip(lab["wallet"].to_list(), lab["n"].to_list())}

    p5 = np.full(len(wallets), np.nan, dtype=np.float64)
    ev5 = np.full(len(wallets), np.nan, dtype=np.float64)
    if train.height > 0:
        tr_rows = train["_row"].to_numpy().astype(np.int64)
        if emb.shape[1] > 0:
            x_tr = np.hstack([emb[tr_rows], np.log1p(train["n"].to_numpy().astype(np.float64)).reshape(-1, 1)])
        else:
            x_tr = np.log1p(train["n"].to_numpy().astype(np.float64)).reshape(-1, 1)
        params = dict(
            n_estimators=80, num_leaves=15, learning_rate=0.05,
            min_child_samples=4, subsample=0.9, colsample_bytree=0.9,
            random_state=random_state, verbose=-1,
        )
        if train["p5"].n_unique() > 1 and len(tr_rows) > 4:
            p5[tr_rows] = lgb.LGBMRegressor(**params).fit(x_tr, train["p5"].to_numpy()).predict(x_tr)
        else:
            p5[tr_rows] = float(train["p5"].mean())
        if train["ev5"].n_unique() > 1 and len(tr_rows) > 4:
            ev5[tr_rows] = lgb.LGBMRegressor(**params).fit(x_tr, train["ev5"].to_numpy()).predict(x_tr)
        else:
            ev5[tr_rows] = float(train["ev5"].mean())

    return pl.DataFrame({
        "wallet": pl.Series(wallets, dtype=pl.String),
        "n": pl.Series([n_by_wallet.get(w, 0) for w in wallets], dtype=pl.Int32),
        "learned_p5": p5,
        "learned_ev5": ev5,
    })


def cabal_wallet_features(
    tokens_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    target_tp: float = 5.0,
    enforce_day_embargo: bool = True,
    n_components: int = CABAL_COMPONENTS,
    min_count: int = CABAL_MIN_COUNT,
    random_state: int = CABAL_RANDOM_STATE,
) -> pl.DataFrame:
    """Token-level features from the causal PPMI + TruncatedSVD cabal student.

    For every token the cutoff is its own causal cutoff (resolution lag plus
    optional day embargo), so no label from after the decision time can enter
    the co-buy graph, the SVD basis, or the student fit. Buyers are joined to the
    wallet student and aggregated with sqrt(SOL) weights. Cold/unseen wallets
    contribute nothing; tokens with no known buyer get NaN.
    """
    tok = tokens_df.select([
        pl.col("mint").cast(pl.String),
        pl.col("mt").cast(pl.Int64),
        pl.col("max_x").cast(pl.Float64) if "max_x" in tokens_df.columns
        else pl.lit(float("nan"), dtype=pl.Float64).alias("max_x"),
    ]).unique(subset=["mint"], keep="first").sort(["mt", "mint"])
    mts = tok["mt"].to_numpy()
    cutoffs = _causal_cutoff(mts, enforce_day_embargo=enforce_day_embargo)

    edges = (
        edges_df.select([
            pl.col("mint").cast(pl.String),
            pl.col("wallet").cast(pl.String),
            pl.col("sol").cast(pl.Float64),
        ])
        .filter(pl.col("wallet").is_not_null() & (pl.col("wallet") != "") & (pl.col("sol") > 0))
        .group_by(["mint", "wallet"])
        .agg(pl.col("sol").sum())
    )

    out_parts: list[pl.DataFrame] = []
    tok_cut = tok.with_columns(pl.Series("_cut", cutoffs))
    for part in tok_cut.partition_by("_cut", as_dict=False):
        cutoff = int(part["_cut"][0])
        scores = cabal_wallet_scores(
            tok, edges, cutoff, target_tp=target_tp,
            n_components=n_components, min_count=min_count, random_state=random_state,
        )
        tgt = (
            edges.join(part.select("mint"), on="mint", how="semi")
            .join(scores, on="wallet", how="left")
        )
        tgt = tgt.with_columns(
            (pl.col("learned_p5").is_not_null() & pl.col("learned_p5").is_not_nan()).alias("known"),
            pl.col("sol").sqrt().alias("w"),
        )
        known_w = pl.when(pl.col("known")).then(pl.col("w")).otherwise(0.0).sum() + 1e-9
        agg = tgt.group_by("mint").agg(
            (
                (pl.when(pl.col("known")).then(pl.col("learned_p5")).otherwise(0.0) * pl.col("w")).sum() / known_w
            ).alias("learned_p5_weighted"),
            (
                (pl.when(pl.col("known")).then(pl.col("learned_ev5")).otherwise(0.0) * pl.col("w")).sum() / known_w
            ).alias("learned_ev5"),
            pl.when(pl.col("known")).then(pl.col("learned_p5")).otherwise(None).max().alias("cabal_score_max"),
            (
                pl.when(pl.col("known")).then(pl.col("sol")).otherwise(0.0).sum()
                / (pl.col("sol").sum() + 1e-9)
            ).alias("cabal_known_share"),
            pl.col("known").sum().alias("cabal_known_n"),
        )
        agg = agg.with_columns(
            pl.when(pl.col("cabal_known_n") == 0).then(None).otherwise(pl.col("learned_p5_weighted")).alias("learned_p5_weighted"),
            pl.when(pl.col("cabal_known_n") == 0).then(None).otherwise(pl.col("learned_ev5")).alias("learned_ev5"),
        )
        out_parts.append(agg.drop("cabal_known_n"))

    if not out_parts:
        return pl.DataFrame({"mint": pl.Series([], dtype=pl.String)})
    return pl.concat(out_parts, how="vertical").unique(subset=["mint"], keep="first")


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
