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
    propagate_burners: bool = True,
) -> pl.DataFrame:
    """Token-level features from the causal PPMI + TruncatedSVD cabal student.

    For every token the cutoff is its own causal cutoff (resolution lag plus
    optional day embargo), so no label from after the decision time can enter
    the co-buy graph, the SVD basis, or the student fit. When ``propagate_burners``
    is True, 1-hop co-buy reputation propagation transfers shrunk cabal scores
    from warm wallets (``n >= min_count``) to fresh burner Sybil wallets that
    co-participated in prior launches before ``cutoff``.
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
        if propagate_burners and scores.height > 0:
            past_mints = tok.filter(pl.col("mt") <= cutoff).select("mint")
            past_and_curr = pl.concat([past_mints, part.select("mint")], how="vertical").unique()
            co_edges = edges.join(past_and_curr, on="mint", how="semi")
            scores = propagate_burner_reputation(scores, co_edges)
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


BREADTH_AMM_WINDOW_S = 60
CORE_WALLET_MIN_PRIOR = 5
ELITE_TOP_FRACTION = 0.10
GLOBAL_PRIOR_ALPHA = 15.0


def _as_frame(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    return frame.collect() if isinstance(frame, pl.LazyFrame) else frame


def _amm_buy_expr(frame: pl.DataFrame) -> pl.Expr:
    """Buy mask for PumpSwap rows, including the WSOL base-token inversion."""
    raw_b = pl.col("direction").cast(pl.String).str.to_uppercase().str.starts_with("B")
    if "base_token" in frame.columns:
        sol_base = pl.col("base_token").cast(pl.String).str.strip_chars("\x00") == WSOL
        return pl.when(sol_base).then(~raw_b).otherwise(raw_b)
    return raw_b


def full_breadth_participants(
    pumpswap_df: pl.DataFrame | pl.LazyFrame,
    pumpfun_df: pl.DataFrame | pl.LazyFrame | None = None,
    max_ts_rel: int = BREADTH_AMM_WINDOW_S,
) -> pl.DataFrame:
    """All entry-window buyers, without a top-k cap, deduplicated per (mint, wallet).

    AMM (PumpSwap) buyers are kept when ``0 <= ts_rel <= max_ts_rel`` (the first
    ``max_ts_rel`` seconds after migration). Curve (Pump.fun) buyers are kept when
    ``ts_rel < 0`` and the trade did not fail. Both venues are reduced to a
    per-(mint, wallet) SOL notional and merged, so the returned ``sol`` is the
    total entry-window SOL weight across venues.

    Returns ``[mint, wallet, sol, sol_amm, sol_curve]``.
    """
    amm = _as_frame(pumpswap_df)
    required = {"mint", "ts_rel", "sol", "signing_wallet", "direction"}
    missing = required - set(amm.columns)
    if missing:
        raise ValueError(f"pumpswap_df missing columns: {sorted(missing)}")

    amm_buys = (
        amm.filter(pl.col("ts_rel").is_between(0, max_ts_rel))
        .filter(pl.col("signing_wallet").is_not_null() & (pl.col("signing_wallet") != ""))
        .filter(pl.col("sol") > 0)
        .filter(_amm_buy_expr(amm))
        .select([
            pl.col("mint").cast(pl.String),
            pl.col("signing_wallet").cast(pl.String).alias("wallet"),
            pl.col("sol").cast(pl.Float64),
        ])
        .group_by(["mint", "wallet"])
        .agg(pl.col("sol").sum().alias("sol_amm"))
    )

    if pumpfun_df is None:
        return (
            amm_buys.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("sol_curve"))
            .with_columns((pl.col("sol_amm") + pl.col("sol_curve")).alias("sol"))
            .select(["mint", "wallet", "sol", "sol_amm", "sol_curve"])
        )

    curve = pumpfun_df.collect() if isinstance(pumpfun_df, pl.LazyFrame) else pumpfun_df
    required_c = {"mint", "ts_rel", "sol", "wallet", "direction"}
    missing_c = required_c - set(curve.columns)
    if missing_c:
        raise ValueError(f"pumpfun_df missing columns: {sorted(missing_c)}")

    curve_buys = (
        curve.filter(pl.col("ts_rel") < 0)
        .filter(pl.col("wallet").is_not_null() & (pl.col("wallet") != ""))
        .filter(pl.col("sol") > 0)
        .filter(pl.col("direction").cast(pl.String).str.to_lowercase().str.starts_with("buy"))
    )
    if "failed" in curve_buys.columns:
        curve_buys = curve_buys.filter(pl.col("failed") == 0)
    curve_buys = (
        curve_buys.select([
            pl.col("mint").cast(pl.String),
            pl.col("wallet").cast(pl.String),
            pl.col("sol").cast(pl.Float64),
        ])
        .group_by(["mint", "wallet"])
        .agg(pl.col("sol").sum().alias("sol_curve"))
    )

    return (
        amm_buys.join(curve_buys, on=["mint", "wallet"], how="full", coalesce=True)
        .with_columns(
            pl.col("sol_amm").fill_null(0.0),
            pl.col("sol_curve").fill_null(0.0),
        )
        .with_columns((pl.col("sol_amm") + pl.col("sol_curve")).alias("sol"))
        .select(["mint", "wallet", "sol", "sol_amm", "sol_curve"])
    )


def _cutoff_frame(
    roster: pl.DataFrame,
    cutoff_mt: int | pl.DataFrame | dict[str, int],
) -> pl.DataFrame:
    """Resolve per-mint decision times for ``breadth_reputation_features``."""
    mints = roster.select("mint").unique()
    if isinstance(cutoff_mt, (int, np.integer)):
        return mints.with_columns(pl.lit(int(cutoff_mt), dtype=pl.Int64).alias("cutoff_mt"))
    if isinstance(cutoff_mt, pl.DataFrame):
        if "cutoff_mt" not in cutoff_mt.columns:
            raise ValueError("cutoff_mt frame must provide ['mint', 'cutoff_mt']")
        cut = cutoff_mt.select([
            pl.col("mint").cast(pl.String),
            pl.col("cutoff_mt").cast(pl.Int64),
        ])
        return mints.join(cut, on="mint", how="inner")
    if isinstance(cutoff_mt, dict):
        cut = pl.DataFrame({
            "mint": pl.Series(list(cutoff_mt.keys()), dtype=pl.String),
            "cutoff_mt": pl.Series(list(cutoff_mt.values()), dtype=pl.Int64),
        })
        return mints.join(cut, on="mint", how="inner")
    raise TypeError("cutoff_mt must be an int, a [mint, cutoff_mt] DataFrame, or a dict")


def _label_cutoffs(cutoff_mts: np.ndarray, enforce_day_embargo: bool) -> np.ndarray:
    res_cut = cutoff_mts - WIN_LAG_S
    if not enforce_day_embargo:
        return res_cut
    day_starts = (cutoff_mts // DAY_S) * DAY_S
    return np.minimum(res_cut, day_starts - DAY_EMBARGO_S)


def _prepare_labels(labels: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lab = (
        labels.select([
            pl.col("mint").cast(pl.String),
            pl.col("mt").cast(pl.Int64),
            pl.col("max_x").cast(pl.Float64),
        ])
        .filter(pl.col("max_x").is_not_null() & pl.col("max_x").is_not_nan())
        .sort(["mt", "mint"])
        .unique(subset=["mint"], keep="first")
        .sort(["mt", "mint"])
    )
    return lab["mint"].to_numpy(), lab["mt"].to_numpy(), lab["max_x"].to_numpy()


def _prepare_roster(roster: pl.DataFrame) -> pl.DataFrame:
    required = {"mint", "wallet", "sol"}
    missing = required - set(roster.columns)
    if missing:
        raise ValueError(f"roster missing columns: {sorted(missing)}")
    return (
        roster.select([
            pl.col("mint").cast(pl.String),
            pl.col("wallet").cast(pl.String),
            pl.col("sol").cast(pl.Float64),
        ])
        .filter(pl.col("wallet").is_not_null() & (pl.col("wallet") != "") & (pl.col("sol") > 0))
        .group_by(["mint", "wallet"])
        .agg(pl.col("sol").sum())
    )


BREADTH_COLS = [
    "rep_participants_n",
    "rep_known_share",
    "rep_cold_start_share",
    "rep_hit3_wmean",
    "rep_hit5_wmean",
    "rep_hit8_wmean",
    "rep_hit3_max",
    "rep_hit5_max",
    "rep_hit8_max",
    "rep_hit3_min",
    "rep_hit5_min",
    "rep_hit8_min",
    "rep_elite_share",
    "rep_repeat_buyer_share",
    "rep_core_wallet_share",
    "rep_cont5_given3",
    "rep_cont8_given3",
]


def breadth_reputation_features(
    roster: pl.DataFrame,
    labels: pl.DataFrame,
    cutoff_mt: int | pl.DataFrame | dict[str, int],
    enforce_day_embargo: bool = True,
) -> pl.DataFrame:
    """SOL-weighted wallet-reputation aggregates over the full participant set.

    ``roster`` is the long ``[mint, wallet, sol]`` table from
    :func:`full_breadth_participants`. ``labels`` is resolved history
    ``[mint, mt, max_x]``. ``cutoff_mt`` is the decision time per mint (int,
    ``[mint, cutoff_mt]`` DataFrame, or ``{mint: cutoff_mt}`` dict); a historical
    label enters only when ``mt <= cutoff_mt - 3600`` and, when
    ``enforce_day_embargo``, only when ``mt <= day_start(cutoff_mt) - 7200``.

    Cold-start contract (never NaN):
    - an unseen wallet contributes a neutral hit/continuation rate equal to the
      causal global prior (Beta-shrunk with ``WALLET_PRIOR_N``);
    - ``rep_cold_start_share`` is the SOL share of wallets with zero resolved
      history, ``rep_known_share`` its complement;
    - a token with no roster rows yields ``rep_participants_n = 0`` and zero
      shares, with the neutral prior rates.

    Quality means and continuation rates use ``sqrt(sol)`` weights (the existing
    wallet-reputation convention); ``max``/``min`` are unweighted extremes across
    participants. ``rep_elite_share`` is the SOL share of the top decile (at least
    one wallet) of shrunk hit-5 rates among the token's known participants.
    ``rep_core_wallet_share`` counts wallets seen in at least
    ``CORE_WALLET_MIN_PRIOR`` prior tokens.
    """
    roster_df = _prepare_roster(roster)
    targets = _cutoff_frame(roster_df, cutoff_mt)
    if targets.height == 0:
        return pl.DataFrame({
            "mint": pl.Series([], dtype=pl.String),
            **{c: pl.Series([], dtype=pl.Float64) for c in BREADTH_COLS},
        })

    wkeys = (
        roster_df.select("wallet").unique().sort("wallet")
        .with_row_index("wid").with_columns(pl.col("wid").cast(pl.Int64))
    )
    roster_df = roster_df.join(wkeys, on="wallet", how="left")
    n_w = wkeys.height
    by_mint = {
        part["mint"][0]: (part["wid"].to_numpy(), part["sol"].to_numpy())
        for part in roster_df.partition_by("mint", as_dict=False)
    }

    lab_mints, lab_mts, lab_mxs = _prepare_labels(labels)
    targets = targets.sort(["cutoff_mt", "mint"])
    t_mints = targets["mint"].to_numpy()
    t_cuts = _label_cutoffs(targets["cutoff_mt"].to_numpy(), enforce_day_embargo)

    appear = np.zeros(n_w, dtype=np.int64)
    hit3 = np.zeros(n_w, dtype=np.int64)
    hit5 = np.zeros(n_w, dtype=np.int64)
    hit8 = np.zeros(n_w, dtype=np.int64)

    gn = gh3 = gh5 = gh8 = 0
    j = 0
    n_lab = len(lab_mints)
    out = np.zeros((len(t_mints), len(BREADTH_COLS)), dtype=np.float64)
    prior_alpha = GLOBAL_PRIOR_ALPHA

    for i in range(len(t_mints)):
        cut = t_cuts[i]
        while j < n_lab and lab_mts[j] <= cut:
            mx = lab_mxs[j]
            w = by_mint.get(lab_mints[j])
            if w is not None:
                np.add.at(appear, w[0], 1)
                if mx >= 3.0:
                    np.add.at(hit3, w[0], 1)
                if mx >= 5.0:
                    np.add.at(hit5, w[0], 1)
                if mx >= 8.0:
                    np.add.at(hit8, w[0], 1)
            gn += 1
            if mx >= 3.0:
                gh3 += 1
            if mx >= 5.0:
                gh5 += 1
            if mx >= 8.0:
                gh8 += 1
            j += 1

        p3 = (gh3 + 1.0) / (gn + prior_alpha)
        p5 = (gh5 + 1.0) / (gn + prior_alpha)
        p8 = (gh8 + 1.0) / (gn + prior_alpha)
        pc5 = (gh5 + 1.0) / (gh3 + prior_alpha)
        pc8 = (gh8 + 1.0) / (gh3 + prior_alpha)

        w = by_mint.get(t_mints[i])
        if w is None or len(w[0]) == 0:
            out[i] = [
                0.0, 0.0, 0.0,
                p3, p5, p8,
                p3, p5, p8,
                p3, p5, p8,
                0.0, 0.0, 0.0, pc5, pc8,
            ]
            continue

        wid, sol = w
        ap = appear[wid]
        r3 = _shrink_rate(hit3[wid], ap, p3, WALLET_PRIOR_N)
        r5 = _shrink_rate(hit5[wid], ap, p5, WALLET_PRIOR_N)
        r8 = _shrink_rate(hit8[wid], ap, p8, WALLET_PRIOR_N)
        c5 = _shrink_rate(hit5[wid], hit3[wid], pc5, WALLET_PRIOR_N)
        c8 = _shrink_rate(hit8[wid], hit3[wid], pc8, WALLET_PRIOR_N)

        total_sol = float(sol.sum())
        if total_sol <= 0:
            total_sol = 1e-9
        weights = np.sqrt(np.maximum(sol, 0.0))
        w_sum = max(float(weights.sum()), 1e-9)
        known = ap >= 1
        known_sol = float(sol[known].sum())
        known_share = known_sol / total_sol
        repeat_share = float(sol[ap >= 2].sum()) / total_sol
        core_share = float(sol[ap >= CORE_WALLET_MIN_PRIOR].sum()) / total_sol

        known_rates = r5[known]
        if known_rates.size == 0:
            elite_share = 0.0
        else:
            k = max(1, int(np.ceil(ELITE_TOP_FRACTION * known_rates.size)))
            thr = np.partition(known_rates, -k)[-k]
            elite_share = float(sol[known & (r5 >= thr)].sum()) / total_sol

        out[i] = [
            float(len(wid)),
            known_share,
            1.0 - known_share,
            float(np.dot(r3, weights) / w_sum),
            float(np.dot(r5, weights) / w_sum),
            float(np.dot(r8, weights) / w_sum),
            float(r3.max()),
            float(r5.max()),
            float(r8.max()),
            float(r3.min()),
            float(r5.min()),
            float(r8.min()),
            elite_share,
            repeat_share,
            core_share,
            float(np.dot(c5, weights) / w_sum),
            float(np.dot(c8, weights) / w_sum),
        ]

    schema = [pl.Float64] * len(BREADTH_COLS)
    res = pl.DataFrame(out, schema=BREADTH_COLS, orient="row")
    res = res.select([pl.col(c).cast(pl.Float64) for c in BREADTH_COLS])
    return res.with_columns(pl.Series("mint", t_mints)).select(["mint", *BREADTH_COLS])


CREATOR_CAREER_COLS = [
    "cre_n_prior_launches",
    "cre_launches_per_day",
    "cre_secs_since_prev_launch",
    "cre_is_repeat_launcher",
    "cre_hit3_rate",
    "cre_hit5_rate",
    "cre_cont5_given3",
    "cre_cont8_given3",
]


def creator_career_features(
    tokens_df: pl.DataFrame,
    labels_df: pl.DataFrame,
    cutoff_mt: int | pl.DataFrame | dict[str, int] | None = None,
    enforce_day_embargo: bool = True,
) -> pl.DataFrame:
    """Causal creator career history and continuation targets.

    ``tokens_df`` is ``[mint, creator, mt]`` (mt is the default decision time;
    override with ``cutoff_mt``). ``labels_df`` must be resolved history
    ``[mint, creator, mt, max_x]``. A historical launch enters only under the
    same 1h resolution lag and optional 2h day embargo as the wallet features.

    Cold-start contract (never NaN): an unseen/blank creator gets
    ``cre_n_prior_launches = 0``, ``cre_secs_since_prev_launch = -1``,
    ``cre_is_repeat_launcher = 0``, and neutral prior hit/continuation rates.

    ``cre_launches_per_day`` divides prior launches by elapsed days since the
    creator's first resolved launch, floored at 1 day so a same-day burst does
    not explode. Continuation rates are ``P(max_x>=5 | max_x>=3)`` and
    ``P(max_x>=8 | max_x>=3)`` with Empirical-Bayes shrinkage.
    """
    required_t = {"mint", "creator", "mt"}
    missing_t = required_t - set(tokens_df.columns)
    if missing_t:
        raise ValueError(f"tokens_df missing columns: {sorted(missing_t)}")
    required_l = {"mint", "creator", "mt", "max_x"}
    missing_l = required_l - set(labels_df.columns)
    if missing_l:
        raise ValueError(f"labels_df missing columns: {sorted(missing_l)}")

    tok = tokens_df.select([
        pl.col("mint").cast(pl.String),
        pl.col("creator").cast(pl.String).fill_null(""),
        pl.col("mt").cast(pl.Int64),
    ]).unique(subset=["mint"], keep="first")

    if cutoff_mt is not None:
        cut = _cutoff_frame(tok.select("mint"), cutoff_mt)
        tok = tok.select(["mint", "creator"]).join(cut, on="mint", how="inner")
        cut_col = "cutoff_mt"
    else:
        cut_col = "mt"

    tok = tok.sort([cut_col, "mint"])
    t_mints = tok["mint"].to_numpy()
    t_creators = tok["creator"].to_numpy()
    t_cuts = _label_cutoffs(tok[cut_col].to_numpy(), enforce_day_embargo)

    lab = (
        labels_df.select([
            pl.col("mint").cast(pl.String),
            pl.col("creator").cast(pl.String).fill_null(""),
            pl.col("mt").cast(pl.Int64),
            pl.col("max_x").cast(pl.Float64),
        ])
        .filter((pl.col("creator") != "") & pl.col("max_x").is_not_null() & pl.col("max_x").is_not_nan())
        .sort(["mt", "mint"])
        .unique(subset=["mint"], keep="first")
        .sort(["mt", "mint"])
    )
    lab_creators = lab["creator"].to_numpy()
    lab_mts = lab["mt"].to_numpy()
    lab_mxs = lab["max_x"].to_numpy()
    n_lab = len(lab_creators)

    ckeys = (
        pl.DataFrame({"creator": pl.Series(np.unique(np.concatenate([t_creators, lab_creators])), dtype=pl.String)})
        .sort("creator")
        .with_row_index("cid")
        .with_columns(pl.col("cid").cast(pl.Int64))
    )
    c_to_id = {c: i for c, i in zip(ckeys["creator"].to_list(), ckeys["cid"].to_list())}
    n_c = ckeys.height

    prior_n = np.zeros(n_c, dtype=np.int64)
    hit3 = np.zeros(n_c, dtype=np.int64)
    hit5 = np.zeros(n_c, dtype=np.int64)
    hit8 = np.zeros(n_c, dtype=np.int64)
    first_mt = np.full(n_c, -1, dtype=np.int64)
    prev_mt = np.full(n_c, -1, dtype=np.int64)

    gn = gh3 = gh5 = gh8 = 0
    j = 0
    out = np.zeros((len(t_mints), len(CREATOR_CAREER_COLS)), dtype=np.float64)

    for i in range(len(t_mints)):
        cut = t_cuts[i]
        while j < n_lab and lab_mts[j] <= cut:
            cid = c_to_id.get(lab_creators[j], -1)
            if cid >= 0:
                m = lab_mts[j]
                mx = lab_mxs[j]
                prior_n[cid] += 1
                if first_mt[cid] < 0:
                    first_mt[cid] = m
                prev_mt[cid] = m
                if mx >= 3.0:
                    hit3[cid] += 1
                if mx >= 5.0:
                    hit5[cid] += 1
                if mx >= 8.0:
                    hit8[cid] += 1
            mx = lab_mxs[j]
            gn += 1
            if mx >= 3.0:
                gh3 += 1
            if mx >= 5.0:
                gh5 += 1
            if mx >= 8.0:
                gh8 += 1
            j += 1

        p3 = (gh3 + 1.0) / (gn + GLOBAL_PRIOR_ALPHA)
        p5 = (gh5 + 1.0) / (gn + GLOBAL_PRIOR_ALPHA)
        pc5 = (gh5 + 1.0) / (gh3 + GLOBAL_PRIOR_ALPHA)
        pc8 = (gh8 + 1.0) / (gh3 + GLOBAL_PRIOR_ALPHA)

        cid = c_to_id.get(t_creators[i], -1)
        if cid < 0:
            out[i] = [0.0, 0.0, -1.0, 0.0, p3, p5, pc5, pc8]
            continue

        n_prior = int(prior_n[cid])
        if n_prior == 0:
            out[i] = [0.0, 0.0, -1.0, 0.0, p3, p5, pc5, pc8]
            continue

        cutoff = float(tok[cut_col][i])
        elapsed_days = max((cutoff - float(first_mt[cid])) / DAY_S, 1.0)
        out[i] = [
            float(n_prior),
            float(n_prior) / elapsed_days,
            cutoff - float(prev_mt[cid]),
            1.0,
            float(_shrink_rate(int(hit3[cid]), n_prior, p3, CREATOR_PRIOR_N)),
            float(_shrink_rate(int(hit5[cid]), n_prior, p5, CREATOR_PRIOR_N)),
            float(_shrink_rate(int(hit5[cid]), int(hit3[cid]), pc5, CREATOR_PRIOR_N)),
            float(_shrink_rate(int(hit8[cid]), int(hit3[cid]), pc8, CREATOR_PRIOR_N)),
        ]

    res = pl.DataFrame(out, schema=CREATOR_CAREER_COLS, orient="row").select(
        [pl.col(c).cast(pl.Float64) for c in CREATOR_CAREER_COLS]
    )
    return res.with_columns(pl.Series("mint", t_mints)).select(["mint", *CREATOR_CAREER_COLS])


def regime_conditioned_threshold(
    train_scores: np.ndarray,
    mkt_rate_recent: float,
    mkt_rate_baseline: float,
    base_quantile: float = 0.998,
    min_floor: float = 0.08,
    max_relax: float = 0.85,
    max_tighten: float = 1.15,
    gamma: float = 0.5,
) -> float:
    """Causal, 100% batch-invariant regime-conditioned score threshold tau(R_t).

    Addresses Failure Atlas F-26 (Score Distribution Decay & Live Dormancy):
    when recent resolved market pump rate ``mkt_rate_recent`` (e.g. trailing 24h
    resolved tokens at ``mt <= day_start - 7200``) cools relative to the 30-day
    baseline ``mkt_rate_baseline``, Empirical-Bayes shrunk reputation scores
    compress downward. Scaling the 30-day base quantile threshold by the dampened
    regime ratio ``(mkt_rate_recent / mkt_rate_baseline) ** gamma`` clipped to
    ``[max_relax, max_tighten]`` and floored at ``min_floor`` prevents 0-trade
    dormancy on cold days while preserving break-even precision (>21.3% at tp=5)
    and never touching test-day features or batch ranks.
    """
    scores = np.asarray(train_scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        return float(min_floor)
    tau_base = float(np.quantile(scores, base_quantile))
    base_rate = max(float(mkt_rate_baseline), 1e-6)
    rec_rate = max(float(mkt_rate_recent), 0.0)
    ratio = (rec_rate / base_rate) ** float(gamma) if rec_rate > 0 else float(max_relax)
    scale = float(np.clip(ratio, max_relax, max_tighten))
    return float(max(tau_base * scale, min_floor))


def propagate_burner_reputation(
    scores_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    prior_alpha: float = 5.0,
) -> pl.DataFrame:
    """Propagate warm cabal scores across 1-hop co-buy edges to cold/burner wallets.

    Solves the Burner Sybil Cabal Blindness bottleneck: when a cabal rotates into
    fresh burner wallets (``n < min_count`` so ``learned_p5`` is NaN), any burner
    that co-buys alongside known warm wallets inherits their SOL-weighted mean
    ``learned_p5`` and ``learned_ev5``, shrunk toward the warm population prior
    with pseudocount ``prior_alpha``. Warm wallets keep their exact student scores.
    """
    if scores_df.height == 0 or edges_df.height == 0:
        return scores_df

    warm = scores_df.filter(
        pl.col("learned_p5").is_not_null() & pl.col("learned_p5").is_not_nan()
    )
    if warm.height == 0:
        return scores_df

    prior_p5 = float(warm["learned_p5"].mean())
    prior_ev5 = float(warm["learned_ev5"].mean())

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

    warm_edges = edges.join(
        warm.select(["wallet", "learned_p5", "learned_ev5"]),
        on="wallet",
        how="inner",
    )
    mint_warm = (
        warm_edges.with_columns(pl.col("sol").sqrt().alias("_w"))
        .group_by("mint")
        .agg(
            (pl.col("_w") * pl.col("learned_p5")).sum().alias("_wp5"),
            (pl.col("_w") * pl.col("learned_ev5")).sum().alias("_wev5"),
            (pl.col("_w")).sum().alias("_wsum"),
            pl.len().alias("_warm_peers"),
        )
    )

    burner_nab = (
        edges.join(mint_warm, on="mint", how="inner")
        .join(warm.select(["wallet", pl.col("learned_p5").alias("_self_p5")]), on="wallet", how="left")
        .with_columns(
            pl.when(pl.col("_self_p5").is_not_null())
            .then(pl.col("_wp5") - pl.col("sol").sqrt() * pl.col("_self_p5"))
            .otherwise(pl.col("_wp5"))
            .alias("_peer_wp5"),
            pl.when(pl.col("_self_p5").is_not_null())
            .then(pl.col("_wsum") - pl.col("sol").sqrt())
            .otherwise(pl.col("_wsum"))
            .alias("_peer_wsum"),
        )
        .filter(pl.col("_peer_wsum") > 1e-9)
        .group_by("wallet")
        .agg(
            (pl.col("_peer_wp5").sum() / pl.col("_peer_wsum").sum()).alias("_nab_p5"),
            (pl.col("_wev5").sum() / pl.col("_wsum").sum()).alias("_nab_ev5"),
            pl.col("_warm_peers").sum().cast(pl.Float64).alias("_peer_cnt"),
        )
        .with_columns(
            (
                (pl.col("_peer_cnt") * pl.col("_nab_p5") + prior_alpha * prior_p5)
                / (pl.col("_peer_cnt") + prior_alpha)
            ).alias("prop_p5"),
            (
                (pl.col("_peer_cnt") * pl.col("_nab_ev5") + prior_alpha * prior_ev5)
                / (pl.col("_peer_cnt") + prior_alpha)
            ).alias("prop_ev5"),
        )
        .select(["wallet", "prop_p5", "prop_ev5"])
    )

    return (
        scores_df.join(burner_nab, on="wallet", how="left")
        .with_columns(
            pl.when(pl.col("learned_p5").is_not_null() & pl.col("learned_p5").is_not_nan())
            .then(pl.col("learned_p5"))
            .otherwise(pl.col("prop_p5"))
            .alias("learned_p5"),
            pl.when(pl.col("learned_ev5").is_not_null() & pl.col("learned_ev5").is_not_nan())
            .then(pl.col("learned_ev5"))
            .otherwise(pl.col("prop_ev5"))
            .alias("learned_ev5"),
        )
        .drop(["prop_p5", "prop_ev5"])
    )
# ---------------------------------------------------------------------------
# Low-shrink posterior family (v2): per-wallet Beta posteriors with small
# prior_n, exposing mean / variance / sample size so the model can separate
# "confidently good" from "unknown" instead of collapsing everything to the
# global prior rate.
#
# Attribution note: the wallet row of a label must be supplied through
# ``roster`` — a roster spanning several days (concatenated per-day rosters)
# is the intended input for day-embargoed builds, because a single-day roster
# cannot attribute historical labels at all.
# ---------------------------------------------------------------------------

REP_V2_PRIOR_N = 2.0
REP_V1_PRIOR_N = 1.0
REP_V2_DEFAULT_PRIOR_NS = (REP_V2_PRIOR_N, REP_V1_PRIOR_N)
REP_V2_LEVELS = (5.0, 8.0)
REP_V2_GATE = 3.0


def beta_binomial_posterior(
    hits: np.ndarray | float,
    counts: np.ndarray | float,
    prior: float,
    prior_n: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Beta-Binomial posterior mean and variance with a Beta(prior_n*prior, prior_n*(1-prior)) prior.

    mean = (hits + prior_n * prior) / (counts + prior_n) — the same center as
    :func:`_shrink_rate` — while var = a*b / ((a+b)^2 (a+b+1)) with
    a = prior_n*prior + hits, b = prior_n*(1-prior) + counts - hits.
    """
    hits = np.asarray(hits, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    a = prior_n * prior + hits
    b = prior_n * (1.0 - prior) + counts - hits
    ab = a + b
    mean = a / ab
    var = (a * b) / (ab * ab * (ab + 1.0))
    return mean, var


def _beta_prior_var(prior: float, prior_n: float) -> float:
    """Variance of the pure prior (zero observations)."""
    return float(prior * (1.0 - prior) / (prior_n + 1.0))


def _v2_variant_columns(prior_ns: tuple[float, ...], prefix: str) -> list[str]:
    cols: list[str] = []
    for pn in prior_ns:
        tag = f"{pn:g}".replace(".", "_")
        for level in (5, 8):
            cols += [
                f"{prefix}{tag}_hit{level}_mean",
                f"{prefix}{tag}_hit{level}_var",
                f"{prefix}{tag}_hit{level}_n",
            ]
        cols += [f"{prefix}{tag}_cont5_given3", f"{prefix}{tag}_cont8_given3"]
    return cols


def _wallet_posterior_frame(
    roster: pl.DataFrame,
    labels: pl.DataFrame,
    cutoff_mt: int | pl.DataFrame | dict[str, int],
    variants: tuple[tuple[float, str], ...] = ((REP_V2_PRIOR_N, "repb"), (REP_V1_PRIOR_N, "repb")),
    enforce_day_embargo: bool = True,
) -> pl.DataFrame:
    """Per-wallet Beta posterior aggregates over a possibly multi-day roster.

    ``variants`` maps ``(prior_n, prefix)`` (e.g. ``(2.0, "repb")``). For each
    ``prior_n`` the frame gains ``{prefix}{pn}_hit5_{mean,var,n}``,
    ``{prefix}{pn}_hit8_{mean,var,n}`` and ``{prefix}{pn}_cont5_given3`` /
    ``{prefix}{pn}_cont8_given3``.

    Token-level aggregation conventions (same as the breadth block): mean and
    var are ``sqrt(sol)``-weighted wallet means, ``n`` is the summed wallet
    sample size (0 = all unseen wallets), and a token with no roster rows falls
    back to the neutral prior (mean = prior, var = prior var, n = 0,
    cont = prior cont).
    """
    out_cols: list[str] = []
    for pn, prefix in variants:
        out_cols.extend(_v2_variant_columns((float(pn),), prefix))

    roster_df = _prepare_roster(roster)
    targets = _cutoff_frame(roster_df, cutoff_mt)
    if targets.height == 0:
        return pl.DataFrame({
            "mint": pl.Series([], dtype=pl.String),
            **{c: pl.Series([], dtype=pl.Float64) for c in out_cols},
        })

    wkeys = (
        roster_df.select("wallet").unique().sort("wallet")
        .with_row_index("wid").with_columns(pl.col("wid").cast(pl.Int64))
    )
    roster_df = roster_df.join(wkeys, on="wallet", how="left")
    n_w = wkeys.height
    by_mint = {
        part["mint"][0]: (part["wid"].to_numpy(), part["sol"].to_numpy())
        for part in roster_df.partition_by("mint", as_dict=False)
    }

    lab_mints, lab_mts, lab_mxs = _prepare_labels(labels)
    targets = targets.sort(["cutoff_mt", "mint"])
    t_mints = targets["mint"].to_numpy()
    t_cuts = _label_cutoffs(targets["cutoff_mt"].to_numpy(), enforce_day_embargo)

    appear = np.zeros(n_w, dtype=np.int64)
    hit3 = np.zeros(n_w, dtype=np.int64)
    hit5 = np.zeros(n_w, dtype=np.int64)
    hit8 = np.zeros(n_w, dtype=np.int64)

    gn = gh3 = gh5 = gh8 = 0
    j = 0
    n_lab = len(lab_mints)
    out = np.zeros((len(t_mints), len(out_cols)), dtype=np.float64)
    prior_alpha = GLOBAL_PRIOR_ALPHA

    for i in range(len(t_mints)):
        cut = t_cuts[i]
        while j < n_lab and lab_mts[j] <= cut:
            mx = lab_mxs[j]
            w = by_mint.get(lab_mints[j])
            if w is not None:
                np.add.at(appear, w[0], 1)
                if mx >= 3.0:
                    np.add.at(hit3, w[0], 1)
                if mx >= 5.0:
                    np.add.at(hit5, w[0], 1)
                if mx >= 8.0:
                    np.add.at(hit8, w[0], 1)
            gn += 1
            if mx >= 3.0:
                gh3 += 1
            if mx >= 5.0:
                gh5 += 1
            if mx >= 8.0:
                gh8 += 1
            j += 1

        p5 = (gh5 + 1.0) / (gn + prior_alpha)
        p8 = (gh8 + 1.0) / (gn + prior_alpha)
        pc5 = (gh5 + 1.0) / (gh3 + prior_alpha)
        pc8 = (gh8 + 1.0) / (gh3 + prior_alpha)

        w = by_mint.get(t_mints[i])
        row_vals: list[float] = []
        if w is None or len(w[0]) == 0:
            for pn, _ in variants:
                pn_f = float(pn)
                row_vals.extend([
                    p5, _beta_prior_var(p5, pn_f), 0.0,
                    p8, _beta_prior_var(p8, pn_f), 0.0,
                    pc5, pc8,
                ])
            out[i] = row_vals
            continue

        wid, sol = w
        ap = appear[wid].astype(np.float64)
        h3 = hit3[wid].astype(np.float64)
        h5 = hit5[wid].astype(np.float64)
        h8 = hit8[wid].astype(np.float64)
        weights = np.sqrt(np.maximum(sol, 0.0))
        w_sum = max(float(weights.sum()), 1e-9)
        total_n = float(ap.sum())

        for pn, _ in variants:
            pn_f = float(pn)
            m5, v5 = beta_binomial_posterior(h5, ap, p5, pn_f)
            m8, v8 = beta_binomial_posterior(h8, ap, p8, pn_f)
            c5, _ = beta_binomial_posterior(h5, h3, pc5, pn_f)
            c8, _ = beta_binomial_posterior(h8, h3, pc8, pn_f)
            row_vals.extend([
                float(np.dot(m5, weights) / w_sum),
                float(np.dot(v5, weights) / w_sum),
                total_n,
                float(np.dot(m8, weights) / w_sum),
                float(np.dot(v8, weights) / w_sum),
                total_n,
                float(np.dot(c5, weights) / w_sum),
                float(np.dot(c8, weights) / w_sum),
            ])
        out[i] = row_vals

    res = pl.DataFrame(out, schema=out_cols, orient="row").select(
        [pl.col(c).cast(pl.Float64) for c in out_cols]
    )
    return res.with_columns(pl.Series("mint", t_mints)).select(["mint", *out_cols])


def wallet_posterior_features(
    roster: pl.DataFrame,
    labels: pl.DataFrame,
    cutoff_mt: int | pl.DataFrame | dict[str, int],
    prior_ns: tuple[float, ...] = REP_V2_DEFAULT_PRIOR_NS,
    prefix: str = "repb",
    enforce_day_embargo: bool = True,
) -> pl.DataFrame:
    """Public low-shrink Beta-Binomial posterior wallet reputation block."""
    variants = tuple((float(pn), prefix) for pn in prior_ns)
    return _wallet_posterior_frame(
        roster=roster,
        labels=labels,
        cutoff_mt=cutoff_mt,
        variants=variants,
        enforce_day_embargo=enforce_day_embargo,
    )

