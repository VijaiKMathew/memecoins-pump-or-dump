"""Multi-barrier step-up evaluator (R2 research).

Evaluates whether stepping up to tp=7 on extreme-conviction tokens (high score + high AMM depth)
improves sum PnL without harming precision or disjoint-window stability.
"""
import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import pandas as pd
from qaggle.windows import labeled_days, primary_and_disjoint_days
from qaggle.dataset import load_dataset
from qaggle.metric import pnl_vectorized

def run_evaluation():
    df = load_dataset()
    days = labeled_days(df)
    curr, disj = primary_and_disjoint_days(days)

    cols = [
        'mint', 'mt', 'day', 'max_x', 'final_x',
        'rep_buyer_rate5', 'rep_best_buyer_rate5', 'bundled_buys_count', 'a_sol'
    ]
    pdf = df.select([c for c in cols if c in df.columns]).to_pandas()
    pdf['score'] = pdf['rep_buyer_rate5'] + 0.22 * pdf['rep_best_buyer_rate5']

    print("=== Multi-Barrier Step-Up Evaluation ===")
    for step_pct in [None, 0.9995, 0.9997]:
        for amm_thr in [150.0, 200.0] if step_pct else [0.0]:
            label = f"stepup pct={step_pct}, a_sol>={amm_thr}" if step_pct else "baseline tp=5"
            print(f"\nConfiguration: {label}")
            for win_name, win in [('Current 37 Window', curr), ('Disjoint 21 Window', disj)]:
                pnl_list, takes, hits5, hits7 = [], 0, 0, 0
                for day in win:
                    day_ts = int(pd.to_datetime(day).timestamp())
                    day_start = (day_ts // 86400) * 86400
                    win_start = day_start - 30 * 86400
                    train = pdf[(pdf['day'] < day) & (pdf['mt'] <= day_start - 7200) & (pdf['mt'] >= win_start)]
                    ev = pdf[pdf['day'] == day]
                    if len(train) < 500 or len(ev) < 20: continue
                    tr_s = train['score'].dropna().values
                    thr5 = float(np.quantile(tr_s, 0.998))
                    
                    train_24h = train[train['mt'] >= (day_start - 7200 - 86400)]
                    mkt_rate_24h = float((train_24h['max_x'] >= 5.0).mean()) if len(train_24h) >= 20 else 0.05
                    
                    if mkt_rate_24h < 0.04:
                        sel5 = np.zeros(len(ev), dtype=bool)
                        sel7 = np.zeros(len(ev), dtype=bool)
                    else:
                        base_sel = (ev['score'].values >= thr5) & (ev['bundled_buys_count'].fillna(0).values <= 2.0)
                        if step_pct:
                            thr7 = float(np.quantile(tr_s, step_pct))
                            step_sel = base_sel & (ev['score'].values >= thr7) & (ev['a_sol'].fillna(0).values >= amm_thr)
                            sel7 = step_sel
                            sel5 = base_sel & (~step_sel)
                        else:
                            sel5 = base_sel
                            sel7 = np.zeros(len(ev), dtype=bool)
                        
                    tpv = np.zeros(len(ev), dtype=float)
                    tpv[sel5] = 5.0
                    tpv[sel7] = 7.0
                    
                    pnl = float(pnl_vectorized(tpv, ev['max_x'].values, ev['final_x'].values).sum())
                    pnl_list.append(pnl)
                    takes += int(sel5.sum() + sel7.sum())
                    hits5 += int((ev['max_x'].values[sel5] >= 5.0).sum())
                    hits7 += int((ev['max_x'].values[sel7] >= 7.0).sum())
                    
                tot = sum(pnl_list)
                prec = 100 * (hits5 + hits7) / max(takes, 1)
                worst = min(pnl_list) if pnl_list else 0
                ex1 = tot - max(pnl_list) if pnl_list else 0
                print(f"  {win_name:20s}: PnL: {tot:+6.2f}, takes: {takes:2d}, hits: {hits5+hits7:2d}, prec: {prec:4.1f}%, ex_best1: {ex1:+6.2f}, worst: {worst:+5.2f}")

if __name__ == '__main__':
    run_evaluation()
