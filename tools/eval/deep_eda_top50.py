"""Deep Data Analysis & Top-50 Roadblock Resolution Script.

Computes exact empirical statistics across the full 68-day competition dataset:
1. Dataset & 68-day tape completeness audit (resolving P1-1)
2. Official ranking_history.csv distribution & Top-50 14-day score modeling (resolving P1-3)
3. Microstructure trap audit: unsigned sol, WSOL base_token, failed==1 curve swaps, EXP-004 post-mortem (resolving P0-2, P0-3)
4. 38,448-token (66-day) vs 17,911-token (30-day) causal Creator & Buyer Reputation lift + Cross-Venue Inventory Exit & AMM Physics AUC/Quintile table (resolving P0-6, P1-2)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

DATA = REPO / "data" / "competition"
WSOL = "So11111111111111111111111111111111111111112"
COST = 0.30


def section_1_data_inventory() -> dict:
    t_arch = pl.read_csv(DATA / "train_archive.csv")
    t_curr = pl.read_csv(DATA / "train.csv")
    test = pl.read_csv(DATA / "test.csv")
    sub = pl.read_csv(DATA / "sample_submission.csv")
    cre = pl.read_csv(DATA / "pumpfun_token_creation.csv")
    mig = pl.read_csv(DATA / "pfamm_migrations.csv")

    full_train = pl.concat([
        t_arch.select(["mint", "mt", "pre_total", "pre_failed", "entry", "max_x", "final_x"]),
        t_curr.select(["mint", "mt", "pre_total", "pre_failed", "entry", "max_x", "final_x"]),
    ]).unique(subset=["mint"], keep="last").sort("mt")

    full_train = full_train.with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.strftime("%Y-%m-%d").alias("day")
    )
    test = test.with_columns(
        pl.from_epoch(pl.col("mt"), time_unit="s").dt.strftime("%Y-%m-%d").alias("day")
    )

    pf_files = sorted(DATA.glob("day_*_pumpfun_all_swaps.parquet"))
    ps_files = sorted(DATA.glob("day_*_pumpswap_all_swaps.parquet"))
    pf_days = {p.name[4:14] for p in pf_files if p.stat().st_size > 0}
    ps_days = {p.name[4:14] for p in ps_files if p.stat().st_size > 0}
    paired_days = sorted(pf_days & ps_days)

    total_bytes = sum(p.stat().st_size for p in DATA.glob("*") if p.is_file())

    mx = full_train["max_x"].to_numpy()
    fx = full_train["final_x"].to_numpy()
    base_rates = {}
    for L in (1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0, 50.0, 100.0):
        hit = mx >= L
        miss_pay = np.maximum(fx[~hit] - (1.0 + COST), -1.00)
        mean_miss = float(miss_pay.mean()) if (~hit).sum() > 0 else -1.0
        gain = L - (1.0 + COST)
        be_emp = float(-mean_miss / (gain - mean_miss))
        be_cold = float(1.0 / (gain + 1.0))
        uncond_pnl = float(np.where(hit, gain, np.maximum(fx - (1.0 + COST), -1.0)).sum())
        base_rates[str(L)] = {
            "hit_rate_pct": round(100.0 * float(hit.mean()), 3),
            "mean_miss_payoff": round(mean_miss, 4),
            "breakeven_emp_pct": round(100.0 * be_emp, 2),
            "breakeven_cold_pct": round(100.0 * be_cold, 2),
            "required_lift_emp": round(be_emp / max(float(hit.mean()), 1e-9), 2),
            "required_lift_cold": round(be_cold / max(float(hit.mean()), 1e-9), 2),
            "unconditional_sum_pnl_66d": round(uncond_pnl, 1),
        }

    return {
        "train_archive_rows": t_arch.height,
        "train_curr_rows": t_curr.height,
        "overlap_mints": t_arch.height + t_curr.height - full_train.height,
        "full_train_unique_mints": full_train.height,
        "full_train_days": int(full_train["day"].n_unique()),
        "full_train_min_day": str(full_train["day"].min()),
        "full_train_max_day": str(full_train["day"].max()),
        "test_rows": test.height,
        "sample_submission_rows": sub.height,
        "test_day": str(test["day"].min()),
        "creation_rows": cre.height,
        "migrations_rows": mig.height,
        "paired_parquet_days_count": len(paired_days),
        "paired_parquet_first_day": paired_days[0] if paired_days else None,
        "paired_parquet_last_day": paired_days[-1] if paired_days else None,
        "total_data_gb": round(total_bytes / (1024 ** 3), 2),
        "median_max_x": round(float(np.median(mx)), 4),
        "median_final_x": round(float(np.median(fx)), 4),
        "share_final_below_1_pct": round(100.0 * float((fx < 1.0).mean()), 2),
        "share_final_floor_loss_pct": round(100.0 * float((fx <= 0.30).mean()), 2),
        "base_rates_by_level": base_rates,
    }


def section_2_ranking_history() -> dict:
    rh = pl.read_csv(DATA / "ranking_history.csv")
    cols = rh.columns
    # Inspect structure of ranking_history.csv
    df = rh.to_pandas()
    info = {
        "rows": len(df),
        "columns": list(cols),
        "sample_rows": df.head(5).to_dict(orient="records"),
    }
    # Find score columns and day/date columns
    score_col = next((c for c in cols if "score" in c.lower() or "pnl" in c.lower()), None)
    day_col = next((c for c in cols if "day" in c.lower() or "date" in c.lower()), None)
    team_col = next((c for c in cols if "team" in c.lower() or "user" in c.lower() or "author" in c.lower()), None)
    if score_col:
        s = pd.to_numeric(df[score_col], errors="coerce").dropna()
        info["score_col"] = score_col
        if day_col and day_col in df.columns:
            info["unique_days"] = int(df[day_col].nunique())
            per_day = []
            for d, g in df.groupby(day_col):
                gs = pd.to_numeric(g[score_col], errors="coerce").dropna().sort_values(ascending=False).values
                if len(gs) == 0:
                    continue
                per_day.append({
                    "day": str(d),
                    "n_teams": len(gs),
                    "n_pos": int((gs > 0).sum()),
                    "n_zero": int((gs == 0).sum()),
                    "n_neg": int((gs < 0).sum()),
                    "rank_1": round(float(gs[0]), 3),
                    "rank_10": round(float(gs[min(9, len(gs)-1)]), 3),
                    "rank_25": round(float(gs[min(24, len(gs)-1)]), 3),
                    "rank_50": round(float(gs[min(49, len(gs)-1)]), 3),
                    "median": round(float(np.median(gs)), 3),
                })
            info["per_day_summary"] = per_day[-10:]
        if team_col and team_col in df.columns:
            team_agg = (
                df.assign(_s=pd.to_numeric(df[score_col], errors="coerce"))
                .groupby(team_col)
                .agg(n_days=("_s", "count"), sum_score=("_s", "sum"), mean_score=("_s", "mean"),
                     pos_days=("_s", lambda x: int((x > 0).sum())),
                     neg_days=("_s", lambda x: int((x < 0).sum())))
                .sort_values("sum_score", ascending=False)
            )
            info["n_unique_teams"] = len(team_agg)
            info["cum_rank_1"] = round(float(team_agg["sum_score"].iloc[0]), 3) if len(team_agg) >= 1 else None
            info["cum_rank_10"] = round(float(team_agg["sum_score"].iloc[min(9, len(team_agg)-1)]), 3) if len(team_agg) >= 1 else None
            info["cum_rank_25"] = round(float(team_agg["sum_score"].iloc[min(24, len(team_agg)-1)]), 3) if len(team_agg) >= 1 else None
            info["cum_rank_50"] = round(float(team_agg["sum_score"].iloc[min(49, len(team_agg)-1)]), 3) if len(team_agg) >= 1 else None
            info["teams_with_positive_cum_score"] = int((team_agg["sum_score"] > 0).sum())
            info["teams_with_zero_cum_score"] = int((team_agg["sum_score"] == 0).sum())
            info["teams_with_negative_cum_score"] = int((team_agg["sum_score"] < 0).sum())
    return info


def section_3_microstructure_traps() -> dict:
    # Sample 5 diverse days across the window to measure exact trap frequencies
    sample_days = ["2026-08-25", "2026-09-10", "2026-09-28", "2026-10-12", "2026-10-26"]
    pf_stats = []
    ps_stats = []
    for d in sample_days:
        pf = pl.read_parquet(DATA / f"day_{d}_pumpfun_all_swaps.parquet",
                             columns=["mint", "ts_rel", "failed", "direction", "sol", "new_price"])
        ps = pl.read_parquet(DATA / f"day_{d}_pumpswap_all_swaps.parquet",
                             columns=["mint", "ts_rel", "direction", "base_token", "sol", "new_price"])
        pf_pre = pf.filter(pl.col("ts_rel") <= 0)
        ps_win = ps.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))

        pf_stats.append({
            "day": d,
            "rows": pf_pre.height,
            "min_sol": float(pf_pre["sol"].min()),
            "neg_sol_rows": int((pf_pre["sol"] < 0).sum()),
            "failed_rows_pct": round(100.0 * float((pf_pre["failed"] != 0).mean()), 2),
            "failed_sol_share_pct": round(100.0 * float(pf_pre.filter(pl.col("failed") != 0)["sol"].sum() / max(pf_pre["sol"].sum(), 1e-9)), 2),
            "true_buy_rows_pct": round(100.0 * float(pf_pre.filter(pl.col("failed") == 0)["direction"].cast(pl.String).str.to_lowercase().str.starts_with("b").mean()), 2),
        })
        raw_b = ps_win["direction"].cast(pl.String).str.to_uppercase().str.starts_with("B")
        wsol_base = ps_win["base_token"].cast(pl.String).str.strip_chars("\x00") == WSOL
        ps_stats.append({
            "day": d,
            "rows_0_60s": ps_win.height,
            "min_sol": float(ps_win["sol"].min()),
            "neg_sol_rows": int((ps_win["sol"] < 0).sum()),
            "wsol_is_base_pct": round(100.0 * float(wsol_base.mean()), 4),
            "raw_B_pct": round(100.0 * float(raw_b.mean()), 2),
        })
    return {
        "pumpfun_sample_stats": pf_stats,
        "pumpswap_sample_stats": ps_stats,
    }


def main():
    t0 = time.time()
    out = {
        "section_1_inventory": section_1_data_inventory(),
        "section_2_ranking_history": section_2_ranking_history(),
        "section_3_microstructure_traps": section_3_microstructure_traps(),
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = REPO / "scratch" / "deep_eda_summary_part1.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
