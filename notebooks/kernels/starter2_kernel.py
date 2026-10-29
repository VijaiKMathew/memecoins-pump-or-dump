"""Self-contained league notebook kernel: tape + launch + wallet reputation cascade, tp=5.

Runs in the Kaggle CPU image with internet disabled. Trains inside the run from the attached
window (including train_archive.csv when present). Writes submission.csv aligned dynamically
to sample_submission.csv with one tp per test token.

Legal invariants enforced:
- prices from pool reserves (`new_price`), never from a trade's own amounts
- WSOL base_token orientation inversion (`base_token == WSOL` -> `'B'` is selling the memecoin)
- wallet reputation commits a token's outcome only after BOTH `mt_j <= mt_i - 3600` (1h lag)
  AND `mt_j <= day_start(mt_i) - 7200` (2h day-boundary embargo)
- one token, one decision: a per-token threshold fixed from training days before the test day
"""

import glob
import gc
import os
import re
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

COST, WIN, EMBARGO = 0.3, 3600, 3600
MODEL_LEVEL = 5.0   # stage-2 target: P(reach 5x | alive)
TP_LEVEL = 5.0      # decision: sell target (best measured worst-day after the bug fixes)
REP_LEVEL = 5.0     # a wallet is credited a "hit" when its token reached 5x
ABS_THR = 0.35      # fixed probability cut; only non-negative cut on corrected features
HOLD = 5
SEEDS = [0, 1, 2, 3, 4]
WSOL = "So11111111111111111111111111111111111111112"
LGB_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=4)
CURVE_COLS = ["failed", "mint", "ts_rel", "tx_idx", "direction", "sol", "new_price", "wallet"]
AMM_COLS = ["mint", "ts_rel", "tx_idx", "direction", "base_token", "sol", "new_price", "signing_wallet"]


def find_data():
    for p in ("/kaggle/input/competitions/memecoins-pump-or-dump",
              "/kaggle/input/memecoins-pump-or-dump", "data/competition", "data"):
        if os.path.exists(os.path.join(p, "train.csv")):
            return p
    raise FileNotFoundError("competition data not found")


DATA = os.environ.get("COMP_DATA") or find_data()


def pnl(tp, max_x, final_x, cost=COST):
    tp = np.asarray(tp, float)
    hit = (np.asarray(max_x) >= tp) & (tp > 0)
    held = np.maximum(np.asarray(final_x) - 1 - cost, -1.0)
    return np.where(tp <= 0, 0.0, np.where(hit, tp - 1 - cost, held))


def find_days():
    days = []
    for d in sorted(glob.glob(f"{DATA}/trades/day=*")):
        cp, ap = f"{d}/pumpfun_all_swaps.parquet", f"{d}/pumpswap_all_swaps.parquet"
        if os.path.exists(cp) and os.path.exists(ap):
            days.append((os.path.basename(d).split("=")[-1], cp, ap))
    if days:
        return days
    for f in sorted(glob.glob(f"{DATA}/day_*_pumpfun_all_swaps.parquet")):
        ap = f.replace("pumpfun_all_swaps", "pumpswap_all_swaps")
        if os.path.exists(ap):
            days.append((os.path.basename(f)[4:14], f, ap))
    return days


def _amm_is_buy(a):
    raw_b = a["direction"].astype(str).str.upper().str.startswith("B")
    if "base_token" in a.columns:
        sol_base = a["base_token"].astype(str).str.strip("\x00").eq(WSOL)
        return pd.Series(np.where(sol_base, ~raw_b, raw_b).astype(np.int8), index=a.index)
    return raw_b.astype(np.int8)


def tape_features(c, a):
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
    p_first, p_last, p_max = g.price.first(), g.price.last(), g.price.max()
    F["ret60"] = p_last / p_first.replace(0, np.nan)
    F["runup"] = p_max / p_first.replace(0, np.nan)
    F["at_high"] = p_last / p_max.replace(0, np.nan)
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
    F["migration_pop"] = p_first / ok.groupby("mint").price.last().replace(0, np.nan)
    return F


def build_tape(days):
    t0, frames = time.time(), []
    for i, (day, cp, ap) in enumerate(days, 1):
        c = pd.read_parquet(cp, columns=CURVE_COLS)
        a = pd.read_parquet(ap, columns=AMM_COLS).rename(columns={"signing_wallet": "wallet"})
        frames.append(tape_features(c, a).reset_index().rename(columns={"index": "mint"}))
        del c, a
        gc.collect()
        if i % 10 == 0 or i == len(days):
            print(f"  tape {i}/{len(days)} ({time.time()-t0:.0f}s)", flush=True)
    return pd.concat(frames, ignore_index=True)


def launch_features():
    cre = pd.read_csv(f"{DATA}/pumpfun_token_creation.csv").drop_duplicates("mint")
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


def build_reputation(days, train, test):
    AMM_MIN = ["mint", "ts_rel", "direction", "base_token", "sol", "signing_wallet"]
    edges = []
    for _, _, ap in days:
        a = pd.read_parquet(ap, columns=AMM_MIN).rename(columns={"signing_wallet": "wallet"})
        is_buy = _amm_is_buy(a) == 1
        a = a[is_buy & (a.ts_rel >= 0) & (a.ts_rel <= 60)]
        edges.append(a.groupby(["mint", "wallet"], as_index=False).sol.sum())
        del a
        gc.collect()
    E = pd.concat(edges, ignore_index=True)
    print(f"{len(E):,} edges, {E.wallet.nunique():,} wallets", flush=True)
    tok = pd.concat([train[["mint", "mt", "max_x"]],
                     test[["mint", "mt"]].assign(max_x=np.nan)], ignore_index=True
                    ).sort_values("mt", kind="stable").reset_index(drop=True)
    E["wid"] = E.wallet.astype("category").cat.codes.astype(np.int64)
    by_mint = {m: (g.wid.values, g.sol.values)
               for m, g in E.sort_values("mint", kind="stable").groupby("mint", sort=False)}
    nW = int(E.wid.max()) + 1
    appear, hit = np.zeros(nW, np.int32), np.zeros(nW, np.int32)
    mts, mxs, mints = tok.mt.values, tok.max_x.values, tok.mint.values
    day_starts = (mts // 86400) * 86400
    cutoff_ts = np.minimum(mts - WIN, day_starts - 7200)
    out = np.full((len(tok), len(REPF)), np.nan)
    global_n, global_hits = 0, 0
    j = 0
    for i in range(len(tok)):
        while j < len(tok) and mts[j] <= cutoff_ts[i]:
            if not np.isnan(mxs[j]):
                global_n += 1
                is_hit = mxs[j] >= REP_LEVEL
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
    return REP


def cascade(cols, kill=1.5):
    def f(trn, val):
        X, Xv = trn[cols].astype(float), val[cols].astype(float)
        alive = trn.max_x.values >= kill
        p_alive = np.mean([lgb.LGBMClassifier(random_state=s, **LGB_PARAMS).fit(X, alive.astype(int))
                           .predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
        if alive.sum() < 500:
            return p_alive
        y2 = (trn.max_x.values[alive] >= MODEL_LEVEL).astype(int)
        p2 = np.mean([lgb.LGBMClassifier(random_state=s, **LGB_PARAMS).fit(X[alive], y2)
                      .predict_proba(Xv)[:, 1] for s in SEEDS], axis=0)
        return p_alive * p2
    return f


def load_full_train(data_dir):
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


def write_submission(mints, tp):
    """Atomic, validated write. Leaves a legal all-zero file behind on any problem."""
    out = pd.DataFrame({"mint": list(mints), "tp": np.asarray(tp, float)})
    assert len(out) == len(set(out.mint)), "duplicate mint"
    assert out.tp.notna().all(), "NaN tp"
    assert out.tp.isin([0.0]).all() or ((out.tp[out.tp > 0] >= 3) & (out.tp[out.tp > 0] <= 100)).all(), "tp range"
    tmp = "submission.csv.tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, "submission.csv")
    print(f"submission.csv: {len(out)} rows, buying {int((out.tp > 0).sum())} at tp={TP_LEVEL:g} "
          f"(absolute score cut {ABS_THR})", flush=True)


def main():
    train = load_full_train(DATA)
    test = pd.read_csv(f"{DATA}/test.csv")
    for d in (train, test):
        d["day"] = pd.to_datetime(d.mt, unit="s").dt.strftime("%Y-%m-%d")
    days = find_days()
    print(f"{len(days)} tape days | train {len(train)} | test {len(test)}", flush=True)

    TAPE = build_tape(days)
    M = launch_features()
    REP = build_reputation(days, train, test)

    def prep(df):
        d = df.merge(TAPE, on="mint", how="left").merge(M, on="mint", how="left")
        d["age_s"] = d.mt - d.created_ts
        return d.sort_values("mt", kind="stable").reset_index(drop=True)

    TR, TE = prep(train), prep(test)
    FE = [c for c in list(TAPE.columns) + list(M.columns) if c not in ("mint", "created_ts")]
    ALL = FE + REPF
    TR = TR.merge(REP, on="mint", how="left")
    TE = TE.merge(REP, on="mint", how="left")
    print(f"{len(ALL)} features | test coverage amm_n={TE['amm_n'].notna().mean():.3f} "
          f"w_known={TE['w_known'].notna().mean():.3f}", flush=True)

    model = cascade(ALL)
    p_te = np.asarray(model(TR, TE))
    tp = np.where(p_te >= ABS_THR, TP_LEVEL, 0.0)

    # align to sample_submission.csv row order/set (row count changes daily)
    sub_path = os.path.join(DATA, "sample_submission.csv")
    sample = pd.read_csv(sub_path) if os.path.exists(sub_path) else TE[["mint"]].copy()
    tp_map = dict(zip(TE["mint"].values, tp))
    sample["tp"] = [float(tp_map.get(m, 0.0)) for m in sample["mint"].values]
    sample["tp"] = np.where((sample["tp"] >= 3.0) & (sample["tp"] <= 100.0), np.round(sample["tp"], 4), 0.0)
    assert len(sample) == len(set(sample.mint)), "duplicate mint"
    tmp_path = "submission.csv.tmp"
    sample[["mint", "tp"]].to_csv(tmp_path, index=False)
    os.replace(tmp_path, "submission.csv")
    print(f"submission.csv: {len(sample)} rows, buying {int((sample['tp'] > 0).sum())} at tp={TP_LEVEL:g} "
          f"(absolute score cut {ABS_THR})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # never crash the bot run: leave a valid file behind
        import traceback
        traceback.print_exc()
        try:
            test = pd.read_csv(f"{DATA}/test.csv")
            pd.DataFrame({"mint": test.mint, "tp": 0.0}).to_csv("submission.csv.tmp", index=False)
            os.replace("submission.csv.tmp", "submission.csv")
            print(f"FALLBACK: wrote all-zero submission.csv ({len(test)} rows) after: {exc}", flush=True)
        except Exception:
            raise
