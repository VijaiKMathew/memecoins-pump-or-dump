#!/usr/bin/env python3
"""Interactive 14-Day PnL, TP Barrier & Multiplier Simulator.

Allows exploring scenario walk-forwards across arbitrary 14-day evaluation windows,
tuning multi-barrier targets (base_tp, hawkes_breakout_tp, super_goldilocks_tp),
and inspecting daily trade logs and precision metrics.

Usage:
    uv run python tools/eval/simulator_14d_interactive.py --help
    uv run python tools/eval/simulator_14d_interactive.py --track private --window-days 14
    uv run python tools/eval/simulator_14d_interactive.py --base-tp 5.0 --goldilocks-tp 25.0 --output-json scratch/sim_14d.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.loop.dual_leaderboard_loop import (
    _load_production_frame,
    _simulate_walk_forward,
    _summarize_window,
)


def run_simulation(
    df: pd.DataFrame,
    track: str = "private",
    window_days: int = 14,
    base_tp: float = 4.8,
    goldilocks_tp: float = 25.0,
    super_goldilocks_tp: float = 31.0,
    hawkes_breakout_tp: float = 18.0,
    regime_gate: float = 0.04,
) -> dict:
    is_public = (track == "public")
    cfg = dict(
        score_col="score_blend",
        core_quantile=0.9975,
        precision_cut_target=0.15,
        tier2_enabled=True,
        track_c_enabled=is_public,
        sleeve_enabled=True,
        min_a_dd=0.85,
        max_a_top1=0.80,
        min_late_buy_share=0.45,
        exit_absorption_enabled=True,
        regime_min_mkt_hit5_24h=regime_gate,
        adaptive_regime_enabled=True,
        base_tp=base_tp,
        compressed_base_tp=base_tp,
        goldilocks_tp_high_obi=goldilocks_tp,
        super_goldilocks_tp=super_goldilocks_tp,
        hawkes_breakout_tp=hawkes_breakout_tp,
        net_inflow_sleeve_enabled=True,
        l2b_tp=4.8 if is_public else 4.5,
        compressed_reserve_pocket=True,
        comp_tp=5.4 if is_public else 5.0,
        mega_pool_catch=True,
    )

    res = _simulate_walk_forward(df, cfg)
    all_summary = _summarize_window(res)
    w_res = res.tail(window_days).copy()
    window_summary = _summarize_window(w_res)

    daily_records = []
    for row in w_res.itertuples():
        daily_records.append({
            "day": row.day,
            "takes": int(row.takes),
            "hits": int(row.hits),
            "pos": int(row.pos),
            "pnl": round(float(row.pnl), 4),
            "rec_r": round(float(row.rec_r), 4) if np.isfinite(row.rec_r) else None,
        })

    return {
        "track": track,
        "window_days": window_days,
        "parameters": {
            "base_tp": base_tp,
            "goldilocks_tp": goldilocks_tp,
            "super_goldilocks_tp": super_goldilocks_tp,
            "hawkes_breakout_tp": hawkes_breakout_tp,
            "regime_gate": regime_gate,
        },
        "window_summary": window_summary,
        "all_folds_summary": all_summary,
        "daily_breakdown": daily_records,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", choices=["private", "public"], default="private", help="Evaluation policy track")
    ap.add_argument("--window-days", type=int, default=14, help="Trailing evaluation window in days")
    ap.add_argument("--base-tp", type=float, default=4.8, help="Base take profit barrier")
    ap.add_argument("--goldilocks-tp", type=float, default=25.0, help="Goldilocks high-OBI barrier")
    ap.add_argument("--super-goldilocks-tp", type=float, default=31.0, help="Super-Goldilocks barrier")
    ap.add_argument("--hawkes-tp", type=float, default=18.0, help="Hawkes breakout barrier")
    ap.add_argument("--regime-gate", type=float, default=0.04, help="24h market activity floor")
    ap.add_argument("--output-json", type=str, default="", help="Optional path to save JSON results")
    args = ap.parse_args()

    df = _load_production_frame(ROOT)
    print(f"Loaded production frame: {len(df)} tokens across {len(df['day'].unique())} days.")

    sim = run_simulation(
        df=df,
        track=args.track,
        window_days=args.window_days,
        base_tp=args.base_tp,
        goldilocks_tp=args.goldilocks_tp,
        super_goldilocks_tp=args.super_goldilocks_tp,
        hawkes_breakout_tp=args.hawkes_tp,
        regime_gate=args.regime_gate,
    )

    ws = sim["window_summary"]
    print("\n" + "=" * 60)
    print(f"14-DAY SIMULATION RESULTS (Track: {args.track.upper()})")
    print("=" * 60)
    print(f"Window Days:        {ws['days']} days ({sim['daily_breakdown'][0]['day']} to {sim['daily_breakdown'][-1]['day']})")
    print(f"Total Window PnL:   {ws['total_pnl']:+.2f} SOL")
    print(f"Ex-Best-1 Day PnL:  {ws['ex_best1_pnl']:+.2f} SOL")
    print(f"Worst Day Drawdown: {ws['worst_day_pnl']:+.2f} SOL")
    print(f"Takes / Hits:       {ws['takes']} takes / {ws['hits']} hits ({ws['precision_pct']:.1f}% precision)")
    print(f"Active Trading Days:{ws['active_days']}/{ws['days']} ({ws['active_day_pct']:.1f}%)")
    print("-" * 60)
    print("Daily Breakdown (Latest Days):")
    for d in sim["daily_breakdown"]:
        print(f"  {d['day']}: {d['takes']:2d} takes | {d['hits']:2d} hits | PnL: {d['pnl']:+6.2f} SOL | rec_r: {d['rec_r']}")
    print("=" * 60)

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(sim, indent=2), encoding="utf-8")
        print(f"Saved simulation summary to {out_p}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
