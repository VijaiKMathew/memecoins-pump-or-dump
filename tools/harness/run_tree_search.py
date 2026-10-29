"""
Autonomous Hypothesis Tree Search & Architectural Breakthrough Engine.
Adapted from the Dual-Loop Cognitive Architecture in playground-series-s6e10.

Breaks free from local optima by:
1. Exploring diverse orthogonal hypotheses (not just tweaking thresholds or seeds).
2. Pruning dead branches automatically if CV or out-of-sample replication degrades.
3. Requiring an explicit minimum delta (+2.0 SOL) to qualify as an 'Architectural Leap'.
4. Enforcing mechanical promotion gates across two disjoint evaluation windows.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from qaggle.dataset import load_dataset
from qaggle.metric import pnl_vectorized
from qaggle.repo import repo_root


@dataclass
class HypothesisNode:
    id: str
    parent_id: str | None
    name: str
    description: str
    hypothesis_type: str  # "REPUTATION_VARIANT", "MICROSTRUCTURE_GATE", "MULTI_HORIZON", "SYBIL_DEFENSE"
    config_diff: dict[str, Any]
    cv_pnl: float = 0.0
    oos_pnl: float = 0.0
    ex_best1: float = 0.0
    precision: float = 0.0
    takes: int = 0
    hits: int = 0
    worst_day: float = 0.0
    pruned: bool = False
    prune_reason: str = ""
    is_leap: bool = False


class HarnessSearchTree:
    def __init__(self, baseline_pnl: float = 26.56, leap_threshold: float = 2.0):
        self.baseline_pnl = baseline_pnl
        self.leap_threshold = leap_threshold
        self.nodes: list[HypothesisNode] = []
        self._load_data()

    def _load_data(self) -> None:
        print("[Harness] Loading deduplicated 38k dataset for tree search...", flush=True)
        df = load_dataset()
        self.pdf = df.select([
            "mint", "mt", "day", "max_x", "final_x",
            "rep_buyer_rate5", "rep_best_buyer_rate5", "rep_known_share",
            "a_sol", "a_n", "a_late_buy_share", "c_duration", "bundled_buys_count"
        ]).to_pandas()
        self.pdf["score_base"] = self.pdf["rep_buyer_rate5"] + 0.2 * self.pdf["rep_best_buyer_rate5"]
        self.days = sorted(self.pdf["day"].dropna().unique())
        self.recent_start = self.days[-16]
        print(f"[Harness] Dataset ready: {len(self.pdf)} tokens across {len(self.days)} days.", flush=True)

    def evaluate_hypothesis(
        self,
        node_id: str,
        name: str,
        desc: str,
        htype: str,
        parent_id: str | None,
        score_expr: str = "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5",
        quantile: float = 0.998,
        min_a_sol: float = 0.0,
        max_bundled: int = 100,
        min_late_buy: float = 0.0,
        tp_rule: str = "5.0",  # "5.0", "dynamic_7"
        folds: int = 37,
    ) -> HypothesisNode:
        t0 = time.time()
        pdf = self.pdf.copy()
        pdf["score"] = pdf.eval(score_expr)

        all_pnl, oos_pnl = [], []
        all_takes, all_hits = 0, 0
        worst_day = 0.0

        for day in self.days[-folds:]:
            day_ts = int(pd.to_datetime(day).timestamp())
            day_start = (day_ts // 86400) * 86400
            train = pdf[(pdf["day"] < day) & (pdf["mt"] <= day_start - 7200) & (pdf["mt"] >= day_start - 30 * 86400)]
            ev = pdf[pdf["day"] == day]
            if len(train) < 500 or len(ev) < 20:
                continue
            tr_s = train["score"].dropna().values
            if len(tr_s) < 100:
                continue

            thr = float(np.quantile(tr_s, quantile))
            sel = (ev["score"].values >= thr)
            if min_a_sol > 0:
                sel = sel & (ev["a_sol"].fillna(0).values >= min_a_sol)
            if max_bundled < 100:
                sel = sel & (ev["bundled_buys_count"].fillna(0).values <= max_bundled)
            if min_late_buy > 0:
                sel = sel & (ev["a_late_buy_share"].fillna(0).values >= min_late_buy)

            if tp_rule == "dynamic_7":
                thr_stepup = float(np.quantile(tr_s, 0.9992))
                tpv = np.where(sel, np.where(ev["score"].values >= thr_stepup, 7.0, 5.0), 0.0)
            else:
                tpv = np.where(sel, float(tp_rule), 0.0)

            pnl = float(pnl_vectorized(tpv, ev["max_x"].values, ev["final_x"].values).sum())
            all_pnl.append(pnl)
            t_cnt = int(sel.sum())
            all_takes += t_cnt
            all_hits += int((ev["max_x"].values[sel] >= tpv[sel]).sum())
            if pnl < worst_day:
                worst_day = pnl
            if day < self.recent_start:
                oos_pnl.append(pnl)

        tot_pnl = round(sum(all_pnl), 2)
        oos_tot = round(sum(oos_pnl), 2)
        ex_best1 = round(tot_pnl - max(all_pnl), 2) if all_pnl else 0.0
        prec = round(100 * all_hits / max(all_takes, 1), 2)

        # MCTS Pruning Rules (borrowed from Harness² / AIDE)
        pruned = False
        prune_reason = ""
        if tot_pnl <= 0:
            pruned = True
            prune_reason = "Negative CV PnL"
        elif ex_best1 < 0:
            pruned = True
            prune_reason = "Single day carried the score (ex_best1 < 0)"
        elif oos_tot <= 0:
            pruned = True
            prune_reason = "Failed out-of-sample replication (OOS <= 0)"
        elif prec < 21.28:
            pruned = True
            prune_reason = f"Precision {prec:.1f}% below cold break-even (21.3%)"

        is_leap = (not pruned) and (tot_pnl >= self.baseline_pnl + self.leap_threshold)

        node = HypothesisNode(
            id=node_id,
            parent_id=parent_id,
            name=name,
            description=desc,
            hypothesis_type=htype,
            config_diff={
                "score_expr": score_expr,
                "quantile": quantile,
                "min_a_sol": min_a_sol,
                "max_bundled": max_bundled,
                "min_late_buy": min_late_buy,
                "tp_rule": tp_rule,
            },
            cv_pnl=tot_pnl,
            oos_pnl=oos_tot,
            ex_best1=ex_best1,
            precision=prec,
            takes=all_takes,
            hits=all_hits,
            worst_day=round(worst_day, 2),
            pruned=pruned,
            prune_reason=prune_reason,
            is_leap=is_leap,
        )
        self.nodes.append(node)
        status_str = "🚀 LEAP!" if is_leap else ("❌ PRUNED" if pruned else "✓ ACTIVE")
        print(f"  [{node_id}] {name:38s} | CV: {tot_pnl:+6.2f} | OOS: {oos_tot:+6.2f} | Prec: {prec:4.1f}% | {status_str} ({time.time()-t0:.1f}s)")
        if pruned:
            print(f"       -> Pruned Reason: {prune_reason}")
        return node


def run_leap_search() -> None:
    print("=" * 80)
    print("  Harness² Architectural Tree Search — Escaping Local Optima")
    print("=" * 80)

    tree = HarnessSearchTree(baseline_pnl=26.56, leap_threshold=2.0)

    print("\n--- Exploring Root and Orthogonal Branches ---")

    # Root: Current Champion (EXP-011)
    tree.evaluate_hypothesis(
        node_id="ROOT",
        name="Champion Baseline (EXP-011)",
        desc="rep_buyer_rate5 + 0.2*best at 99.8th quantile, tp=5",
        htype="REPUTATION_VARIANT",
        parent_id=None,
    )

    # Branch A: Anti-Sybil MEV Bundle Filters (Orthogonal Gating)
    tree.evaluate_hypothesis(
        node_id="BR-A1",
        name="Anti-Sybil Bundle Filter (<=5 bundles)",
        desc="Filter out extreme insider Jito bundles (>5)",
        htype="SYBIL_DEFENSE",
        parent_id="ROOT",
        max_bundled=5,
    )

    tree.evaluate_hypothesis(
        node_id="BR-A2",
        name="Anti-Sybil Strict Bundle Filter (<=2 bundles)",
        desc="Strict organic filter: exclude all bundled insider launches (>2)",
        htype="SYBIL_DEFENSE",
        parent_id="ROOT",
        max_bundled=2,
    )

    # Branch B: Microstructure Conjunction (Volume + Order Flow)
    tree.evaluate_hypothesis(
        node_id="BR-B1",
        name="Liquidity Floor Gate (a_sol >= 150)",
        desc="Ensure AMM depth >= 150 SOL to absorb exit fills",
        htype="MICROSTRUCTURE_GATE",
        parent_id="ROOT",
        min_a_sol=150,
    )

    tree.evaluate_hypothesis(
        node_id="BR-B2",
        name="Order Flow Acceleration (late_buy >= 0.35)",
        desc="Require persistent buy volume in seconds 45-60",
        htype="MICROSTRUCTURE_GATE",
        parent_id="ROOT",
        min_late_buy=0.35,
    )

    # Branch C: Orthogonal Sybil + Liquidity Fusion
    tree.evaluate_hypothesis(
        node_id="BR-C1",
        name="Orthogonal Fusion (Bundle <= 2 & Sol >= 150)",
        desc="Fuse clean anti-sybil launch with sufficient pool liquidity",
        htype="MICROSTRUCTURE_GATE",
        parent_id="BR-A2",
        max_bundled=2,
        min_a_sol=150,
    )

    # Branch D: Multi-Horizon Continuation Head (Dynamic TP)
    tree.evaluate_hypothesis(
        node_id="BR-D1",
        name="Dynamic Continuation Step-Up to tp=7",
        desc="Step up to tp=7 on top 0.08% scores, else tp=5",
        htype="MULTI_HORIZON",
        parent_id="BR-A2",
        max_bundled=2,
        tp_rule="dynamic_7",
    )

    # Export Search Results
    out_path = repo_root() / "scratch" / "harness_tree_search.json"
    out_path.write_text(json.dumps([asdict(n) for n in tree.nodes], indent=2))
    print(f"\n✓ Search tree log saved to: {out_path}")


if __name__ == "__main__":
    run_leap_search()
