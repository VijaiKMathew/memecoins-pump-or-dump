"""Starter-2 port: tape features + launch features + wallet & creator reputation + cascade.

Ported from parrotexplorator/pump-or-dump-2-full-feature-model, adapted to repo paths and
cached to data/processed/ so the walk-forward and submission runs do not re-read 18GB.

Legal invariants enforced:
- identity/`new_price` comes from pool reserves, never from a trade's own amounts
- WSOL base_token orientation inversion (`base_token == WSOL` -> `'B'` is selling the memecoin)
- Full 38,828-token history (`train_archive.csv + train.csv`) deduplicated on `mint`
- Wallet & creator reputation commits a token's outcome only once BOTH `mt_j <= mt_i - 3600` (1h lag)
  AND `mt_j <= day_start(mt_i) - 7200` (2h day-boundary embargo, Failure Atlas F-06)
- per-token decision against a threshold fixed from training days only
"""

from __future__ import annotations

import gc
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from qaggle.repo import data_root, processed_root, repo_root

COST, WIN, EMBARGO, K = 0.3, 3600, 3600, 5
DATA = data_root()
WSOL = "So11111111111111111111111111111111111111112"

CURVE_COLS = ["failed", "mint", "ts_rel", "tx_idx", "direction", "sol", "new_price", "wallet"]
AMM_COLS = ["mint", "ts_rel", "tx_idx", "direction", "base_token", "sol", "new_price", "signing_wallet"]


def pnl(tp, max_x, final_x, cost=COST):
    tp = np.asarray(tp, float)
    hit = (np.asarray(max_x) >= tp) & (tp > 0)
    held = np.maximum(np.asarray(final_x) - 1 - cost, -1.0)
    return np.where(tp <= 0, 0.0, np.where(hit, tp - 1 - cost, held))


def _amm_is_buy(a: pd.DataFrame) -> pd.Series:
    raw_b = a["direction"].astype(str).str.upper().str.startswith("B")
    if "base_token" in a.columns:
        sol_base = a["base_token"].astype(str).str.strip("\x00").eq(WSOL)
        return pd.Series(np.where(sol_base, ~raw_b, raw_b).astype(np.int8), index=a.index)
    return raw_b.astype(np.int8)


def tape_features(c: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    c["is_buy"] = c.direction.astype(str).str.upper().str.startswith("B").astype(np.int8)
    c["price"] = c.new_price
    a["is_buy"] = _amm_is_buy(a)
    a["price"] = a.new_price
    a = a.sort_values("mint", kind="stable")
    g = a.groupby("mint")
    F = pd.DataFrame(index=g.size().index)
    F["amm_n"] = g.size()
    F["amm_sol"] = g.sol.sum()
    F["amm_uw"] = g.wallet.nunique()
    F["trades_per_wallet"] = F.amm_n / F.amm_uw.replace(0, np.nan)
    ws = a.groupby(["mint", "wallet"]).sol.sum()
    F["amm_top1"] = ws.groupby("mint").max() / ws.groupby("mint").sum().replace(0, np.nan)
    late, early = a[a.ts_rel >= 45], a[a.ts_rel < 15]
    F["late_sol"] = late.groupby("mint").sol.sum()
    F["late_over_early"] = F.late_sol / early.groupby("mint").sol.sum().replace(0, np.nan)
    F["late_buyshare"] = late[late.is_buy == 1].groupby("mint").sol.sum() / F.late_sol.replace(0, np.nan)
    tail = a[a.ts_rel > 30]
    F["tail_buyshare"] = tail[tail.is_buy == 1].groupby("mint").sol.sum() / tail.groupby("mint").sol.sum().replace(0, np.nan)
    seen = early.groupby("mint").wallet.apply(set)
    lateW = late.groupby("mint").wallet.apply(set)
    F["fresh_wallets"] = pd.Series({m: len(s - seen.get(m, set())) for m, s in lateW.items()})
    buyers = a[(a.ts_rel <= 15) & (a.is_buy == 1)].groupby("mint").wallet.apply(set)
    sellers = a[a.is_buy == 0].groupby("mint").wallet.apply(set)
    F["flip_rate"] = pd.Series({m: len(s & sellers.get(m, set())) / max(len(s), 1) for m, s in buyers.items()})
    buys = a[a.is_buy == 1]
    F["buy_max"] = buys.groupby("mint").sol.max()
    F["whale_buys"] = buys[buys.sol >= 5].groupby("mint").size().reindex(F.index).fillna(0)
    F["p_first"] = g.price.first()
    F["p_last"] = g.price.last()
    F["p_max"] = g.price.max()
    F["ret60"] = F.p_last / F.p_first.replace(0, np.nan)
    F["runup"] = F.p_max / F.p_first.replace(0, np.nan)
    F["at_high"] = F.p_last / F.p_max.replace(0, np.nan)
    F["vol"] = a.assign(lp=np.log(a.price.replace(0, np.nan))).groupby("mint").lp.std()
    aa = a[a.price > 0].copy()
    aa["dlp"] = aa.groupby("mint").price.transform(lambda s: np.log(s).diff())
    aa["signed"] = np.where(aa.is_buy == 1, aa.sol, -aa.sol)
    aa = aa.dropna(subset=["dlp"])
    F["impact_per_sol"] = ((aa.signed * aa.dlp).groupby(aa.mint).sum()
                           / (aa.signed ** 2).groupby(aa.mint).sum().replace(0, np.nan))
    ok = c[c.failed == 0]
    F["curve_sol"] = ok.groupby("mint").sol.sum()
    F["curve_uw"] = ok.groupby("mint").wallet.nunique()
    F["curve_dur"] = -ok.groupby("mint").ts_rel.first()
    F["curve_failed"] = c[c.failed != 0].groupby("mint").size().reindex(F.index).fillna(0)
    F["migration_pop"] = F.p_first / ok.groupby("mint").price.last().replace(0, np.nan)
    return F.drop(columns=["p_first", "p_last", "p_max"])


def day_list() -> list[tuple[str, Path, Path]]:
    import pyarrow.parquet as pq

    def ok(p: Path) -> bool:
        try:
            return pq.ParquetFile(p).metadata.num_rows > 0
        except Exception:
            return False

    days = []
    for p in sorted(DATA.glob("day_*_pumpfun_all_swaps.parquet")):
        day = p.name[4:14]
        ap = p.with_name(p.name.replace("pumpfun_all_swaps", "pumpswap_all_swaps"))
        if ap.exists() and ok(p) and ok(ap):
            days.append((day, p, ap))
    return days


def _cache_key(days: list[tuple[str, Path, Path]]) -> str:
    return "v2_wsol_embargo:" + ",".join(d for d, _, _ in days)


def _cache_valid(cache: Path, key: str) -> bool:
    side = cache.with_suffix(".days.txt")
    return cache.exists() and side.exists() and side.read_text().strip() == key


def _write_cache(frame: pd.DataFrame, cache: Path, key: str) -> None:
    processed_root().mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache, index=False)
    cache.with_suffix(".days.txt").write_text(key)


def build_tape(days: list[tuple[str, Path, Path]]) -> pd.DataFrame:
    cache = processed_root() / "starter2_tape.parquet"
    key = _cache_key(days)
    if _cache_valid(cache, key):
        print(f"tape cache hit: {cache} ({len(days)} days)", flush=True)
        return pd.read_parquet(cache)
    t0 = time.time()
    frames = []
    for i, (day, cp, ap) in enumerate(days, 1):
        c = pd.read_parquet(cp, columns=CURVE_COLS)
        a = pd.read_parquet(ap, columns=AMM_COLS).rename(columns={"signing_wallet": "wallet"})
        frames.append(tape_features(c, a).reset_index().rename(columns={"index": "mint"}))
        del c, a
        gc.collect()
        if i % 5 == 0 or i == len(days):
            print(f"  tape {i}/{len(days)} ({time.time()-t0:.0f}s)", flush=True)
    TAPE = pd.concat(frames, ignore_index=True)
    _write_cache(TAPE, cache, key)
    print(f"tape built {TAPE.shape} -> {cache}", flush=True)
    return TAPE


def launch_features() -> pd.DataFrame:
    cre = pd.read_csv(DATA / "pumpfun_token_creation.csv").drop_duplicates("mint")
    name = cre.name.fillna("").astype(str)
    sym = cre.symbol.fillna("").astype(str)
    bs = cre.bundle_structure.fillna("").astype(str)
    M = pd.DataFrame({"mint": cre.mint})
    M["name_len"] = name.str.len()
    M["symbol_len"] = sym.str.len()
    M["name_upper"] = name.apply(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1))
    M["name_eq_symbol"] = (name.str.lower().str[:4] == sym.str.lower().str[:4]).astype(int)
    M["bs_ops"] = bs.str.split().str.len()
    M["bs_len"] = bs.str.len()
    M["bs_buys"] = bs.apply(lambda s: len(re.findall(r"\dB\d", s)))
    amt = bs.apply(lambda s: [int(x) for x in re.findall(r":(\d{6,})", s)])
    M["bs_amt_sum"] = amt.apply(lambda v: float(np.sum(v)) if v else 0.0)
    M["bs_amt_max"] = amt.apply(lambda v: float(np.max(v)) if v else 0.0)
    for c_ in ["gas_used", "amount_of_instructions", "amount_of_lookup_reads", "amount_of_lookup_writes",
               "creation_ix_index", "pf_program_index", "direct_pf_invocation", "is_cashback_enabled",
               "bundle_size", "bundled_buys", "bundled_buys_count", "dev_balance"]:
        if c_ in cre.columns:
            M[c_] = pd.to_numeric(cre[c_], errors="coerce").values
    M["token2022"] = (~cre.token_program.fillna("").astype(str).str.startswith("Tokenkeg")).astype(int)
    M["created_ts"] = cre.created_ts.values
    return M


REPF = ["w_known", "w_hit_max", "w_hit_mean", "w_hit_top3", "w_elite_n", "w_elite_share"]


def build_reputation(days: list[tuple[str, Path, Path]], train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    cache = processed_root() / "starter2_rep.parquet"
    key = _cache_key(days)
    if _cache_valid(cache, key):
        print(f"rep cache hit: {cache} ({len(days)} days)", flush=True)
        return pd.read_parquet(cache)
    AMM_MIN = ["mint", "ts_rel", "direction", "base_token", "sol", "signing_wallet"]
    t0 = time.time()
    edges = []
    for _, _, ap in days:
        a = pd.read_parquet(ap, columns=AMM_MIN).rename(columns={"signing_wallet": "wallet"})
        is_buy = _amm_is_buy(a) == 1
        a = a[is_buy & (a.ts_rel >= 0) & (a.ts_rel <= 60)]
        edges.append(a.groupby(["mint", "wallet"], as_index=False).sol.sum())
        del a
        gc.collect()
    E = pd.concat(edges, ignore_index=True)
    print(f"{len(E):,} (token,wallet) edges, {E.wallet.nunique():,} wallets ({time.time()-t0:.0f}s)", flush=True)
    tok = pd.concat([train[["mint", "mt", "max_x"]],
                     test[["mint", "mt"]].assign(max_x=np.nan)], ignore_index=True
                    ).sort_values("mt", kind="stable").reset_index(drop=True)
    E["wid"] = E.wallet.astype("category").cat.codes.astype(np.int64)
    by_mint = {m: (g.wid.values, g.sol.values)
               for m, g in E.sort_values("mint", kind="stable").groupby("mint", sort=False)}
    nW = int(E.wid.max()) + 1
    appear = np.zeros(nW, np.int32)
    hit = np.zeros(nW, np.int32)
    mts, mxs, mints = tok.mt.values, tok.max_x.values, tok.mint.values
    # Enforce BOTH 1h outcome lag (mts - WIN) AND 2h pre-day embargo (day_starts - 7200)
    day_starts = (mts // 86400) * 86400
    cutoff_ts = np.minimum(mts - WIN, day_starts - 7200)
    out = np.full((len(tok), len(REPF)), np.nan)
    global_n, global_hits = 0, 0
    j = 0
    for i in range(len(tok)):
        while j < len(tok) and mts[j] <= cutoff_ts[i]:
            if not np.isnan(mxs[j]):
                global_n += 1
                is_hit = mxs[j] >= K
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
        if w is None:
            continue
        wid, sol = w
        ap = appear[wid]
        known = ap >= 3
        if known.sum() == 0:
            out[i] = [0, prior, prior, prior, 0, 0]
            continue
        rate = (hit[wid][known] + 10.0 * prior) / (ap[known] + 10.0)
        elite = (ap >= 5) & (hit[wid] >= 1)
        out[i] = [int(known.sum()), float(rate.max()), float(rate.mean()),
                  float(np.sort(rate)[-3:].mean()), int(elite.sum()),
                  float(sol[elite].sum() / max(sol.sum(), 1e-9))]
    REP = pd.DataFrame(out, columns=REPF)
    REP["mint"] = mints
    _write_cache(REP, cache, key)
    print(f"reputation built {REP.shape} -> {cache}", flush=True)
    return REP


def _load_full_train() -> pd.DataFrame:
    parts = []
    for fname in ("train_archive.csv", "train.csv"):
        fpath = DATA / fname
        if fpath.exists():
            df = pd.read_csv(fpath)
            if "finalx" in df.columns:
                df = df.rename(columns={"finalx": "final_x"})
            parts.append(df)
    full = pd.concat(parts, ignore_index=True)
    return full.drop_duplicates(subset=["mint"], keep="last").sort_values("mt", kind="stable").reset_index(drop=True)


def build_frames(days: list[tuple[str, Path, Path]], tape: pd.DataFrame | None = None):
    train = _load_full_train()
    test = pd.read_csv(DATA / "test.csv")
    for d in (train, test):
        d["day"] = pd.to_datetime(d.mt, unit="s").dt.strftime("%Y-%m-%d")
    TAPE = tape if tape is not None else build_tape(days)
    M = launch_features()
    REP = build_reputation(days, train, test)

    def prep(df):
        d = df.merge(TAPE, on="mint", how="left").merge(M, on="mint", how="left")
        d["age_s"] = d.mt - d.created_ts
        return d.sort_values("mt", kind="stable").reset_index(drop=True)

    TR, TE = prep(train), prep(test)
    FE = [c for c in list(TAPE.columns) + list(M.columns) if c not in ("mint", "created_ts")] + ["age_s"]
    FE = [c for c in FE if c not in REPF]
    TR = TR.merge(REP, on="mint", how="left")
    TE = TE.merge(REP, on="mint", how="left")
    return TR, TE, FE, FE + REPF


if __name__ == "__main__":
    days = day_list()
    print(f"{len(days)} days available", flush=True)
    TR, TE, FE, ALL = build_frames(days)
    print(f"train {TR.shape} test {TE.shape} | {len(FE)} base feats + {len(REPF)} rep feats", flush=True)
    print(f"test tape coverage: {TE['amm_n'].notna().mean():.3f}, rep coverage: {TE['w_known'].notna().mean():.3f}")
