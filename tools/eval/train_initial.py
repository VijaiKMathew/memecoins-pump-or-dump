"""Initial submission: P(max_x>=5) from creation+migration only, tp=5 selective.

Legal by construction:
- features from creation/migration rows (known at snapshot, mint-joined)
- threshold fixed from training time-split, applied unchanged to test
- one token one decision, no ranking / top-N
"""

from __future__ import annotations

import csv
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from qaggle.metric import pnl_sum
from qaggle.repo import repo_root

TP = 5.0
TARGET = 5.0

FEATURES = [
    "curve_age", "log_curve_age",
    "bundled_buys", "bundled_buys_count", "bundle_size",
    "dev_balance", "log_dev",
    "gas_used", "amount_of_instructions",
    "direct_pf_invocation", "is_cashback_enabled",
    "sol_amount",
]


def build_frame(labels: pl.DataFrame | None, mints: pl.DataFrame | None = None) -> pl.DataFrame:
    root = repo_root()
    cre = pl.read_csv(
        root / "data/competition/pumpfun_token_creation.csv",
        columns=["mint", "created_ts", "bundled_buys", "bundled_buys_count",
                 "bundle_size", "dev_balance", "gas_used", "amount_of_instructions",
                 "direct_pf_invocation", "is_cashback_enabled"],
    )
    mig = pl.read_csv(
        root / "data/competition/pfamm_migrations.csv",
        columns=["mint", "sol_amount"],
    ).unique(subset=["mint"], keep="first")
    base = labels if labels is not None else mints
    df = base.join(cre, on="mint", how="left").join(mig, on="mint", how="left")
    df = df.with_columns(
        (pl.col("mt") - pl.col("created_ts")).clip(0, 10_000_000).alias("curve_age"),
    ).with_columns(
        (pl.col("curve_age") + 1).log1p().alias("log_curve_age"),
        (pl.col("dev_balance") + 1).log1p().alias("log_dev"),
    )
    return df


def main() -> int:
    root = repo_root()
    train = pl.read_csv(root / "data/competition/train.csv")
    arch = pl.read_csv(root / "data/competition/train_archive.csv")
    test_mints = pl.read_csv(root / "data/competition/test.csv")
    full = pl.concat([arch, train], how="vertical")
    full = build_frame(full).with_columns(((pl.col("max_x") >= TARGET).cast(pl.Int8)).alias("y"))
    # time split: last 20% by mt as valid (embargoed, thresholds from train part)
    cutoff = full["mt"].quantile(0.8)
    tr = full.filter(pl.col("mt") <= cutoff)
    va = full.filter(pl.col("mt") > cutoff)
    Xtr, ytr = tr.select(FEATURES).to_numpy(), tr["y"].to_numpy()
    Xva, yva = va.select(FEATURES).to_numpy(), va["y"].to_numpy()
    mx_va, fx_va = va["max_x"].to_numpy(), va["final_x"].to_numpy()

    ds_tr = lgb.Dataset(Xtr, label=ytr)
    ds_va = lgb.Dataset(Xva, label=yva, reference=ds_tr)
    params = {"objective": "binary", "metric": "auc", "verbosity": -1,
              "num_leaves": 31, "min_data_in_leaf": 200, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 42}
    model = lgb.train(params, ds_tr, num_boost_round=500,
                      valid_sets=[ds_va], callbacks=[lgb.early_stopping(50, verbose=False)])
    pva = model.predict(Xva)

    # threshold sweep on valid: maximize sum PnL at tp=5 (threshold fixed here, before test)
    best_thr, best_pnl = 0.5, -1e18
    for thr in np.arange(0.02, 0.5, 0.01):
        tps = np.where(pva >= thr, TP, 0.0)
        pnl = pnl_sum(tps.tolist(), mx_va.tolist(), fx_va.tolist())
        if pnl > best_pnl:
            best_pnl, best_thr = pnl, float(thr)
    n_take = int((pva >= best_thr).sum())
    prec = float(yva[pva >= best_thr].mean()) if n_take else 0.0
    print(f"valid n={len(va)} cutoff={cutoff:.0f} best_thr={best_thr:.2f} "
          f"takes={n_take} prec={prec:.3f} sumPnL={best_pnl:.2f} (breakeven 0.177)")

    # refit on all labeled data with fixed rounds, then predict test
    ds_all = lgb.Dataset(full.select(FEATURES).to_numpy(), label=full["y"].to_numpy())
    final_rounds = int(model.best_iteration or 100)
    final_model = lgb.train(params, ds_all, num_boost_round=final_rounds)
    te = build_frame(None, test_mints)
    pte = final_model.predict(te.select(FEATURES).to_numpy())
    tps = np.where(pte >= best_thr, TP, 0.0)
    print(f"test takes={(tps>0).sum()}/{len(tps)} ({(tps>0).mean()*100:.1f}%) thr={best_thr:.2f}")

    out = root / "scratch" / "submission_initial.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mint", "tp"])
        for m, tp in zip(test_mints["mint"].to_list(), tps.tolist()):
            w.writerow([m, int(tp) if tp == 0 else float(tp)])
    print(f"wrote {out}")
    # save threshold/model info for notebook reproducibility
    (root / "scratch" / "initial_threshold.txt").write_text(f"thr={best_thr} tp={TP} rounds={final_rounds} valid_pnl={best_pnl:.2f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
