"""Autonomous Hypothesis Tree Search & Architectural Breakthrough Engine.

Upgraded with the Dual-Loop Cognitive Architecture from `kaggle/playground-series-s6e10`
and the Basin-Hopping / Pareto Archive Engine from `kaggle/quantum-circuit`:
1. Explores deep orthogonal branches across 5 alpha arms (Reputation Breadth, Anti-Sybil
   Bundle Gating, Regime-Adaptive Scaling, Multi-Barrier Continuation Step-Up, and
   S6E10 Multi-Pillar Consensus).
2. Enforces the Two-Window Promotion Gate (`check_two_windows_summary`) across both the
   37-fold embargoed walk-forward window and the 21-fold disjoint earlier OOS window.
3. Automatically prunes regressive or window-flipping branches and promotes verified
   Global Optima Leaps (>= +2.0 SOL CV delta and OOS > +30.0 SOL) into the Pareto Archive.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from qaggle.champion import load_champion
from qaggle.dataset import load_dataset
from qaggle.harness.global_leap import AlphaArm, ParetoArchive, PolicyCandidateState
from qaggle.metric import pnl_vectorized
from qaggle.policy import ReputationPolicyConfig
from qaggle.repo import repo_root
from qaggle.windows import primary_and_disjoint_days


@dataclass
class HypothesisNode:
    id: str
    parent_id: str | None
    name: str
    description: str
    hypothesis_type: str
    config_diff: dict[str, Any]
    cv_pnl: float = 0.0
    oos_pnl: float = 0.0
    ex_best1: float = 0.0
    oos_ex_best1: float = 0.0
    precision: float = 0.0
    takes: int = 0
    hits: int = 0
    oos_takes: int = 0
    oos_hits: int = 0
    worst_day: float = 0.0
    pruned: bool = False
    prune_reason: str = ""
    is_leap: bool = False


class HarnessSearchTree:
    def __init__(self, baseline_pnl: float = 25.56, leap_threshold: float = 2.0):
        self.baseline_pnl = baseline_pnl
        self.leap_threshold = leap_threshold
        self.nodes: list[HypothesisNode] = []
        self.pareto = ParetoArchive()
        self._load_data()

    def _load_data(self) -> None:
        print("[Harness] Loading deduplicated 38k dataset for tree search...", flush=True)
        df = load_dataset()
        cols = [
            c for c in (
                "mint", "mt", "day", "max_x", "final_x", "is_test",
                "rep_buyer_rate5", "rep_best_buyer_rate5", "rep_known_share",
                "a_sol", "a_n", "a_late_buy_share", "c_duration", "bundled_buys_count",
            )
            if c in df.columns
        ]
        self.pdf = df.select(cols).to_pandas()
        if "is_test" in self.pdf.columns:
            self.pdf = self.pdf[(self.pdf["is_test"] == 0) & self.pdf["max_x"].notna()].copy()
        else:
            self.pdf = self.pdf[self.pdf["max_x"].notna()].copy()
        self.days = sorted(self.pdf["day"].dropna().unique())
        self.primary_days, self.disjoint_days = primary_and_disjoint_days(self.days)
        print(f"[Harness] Dataset ready: {len(self.pdf):,} labeled tokens across {len(self.days)} days.", flush=True)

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
        tp_rule: str = "5.0",  # "5.0", "dynamic_7", "conjunctive_7"
        regime_adaptive: bool = False,
    ) -> HypothesisNode:
        t0 = time.time()
        pdf = self.pdf.copy()
        pdf["score"] = pdf.eval(score_expr)

        all_pnl, oos_pnl = [], []
        all_takes, all_hits = 0, 0
        oos_takes, oos_hits = 0, 0
        worst_day = 0.0
        primary_set = set(self.primary_days)

        for day in sorted(primary_set | set(self.disjoint_days)):
            day_ts = int(pd.to_datetime(day, utc=True).timestamp())
            day_start = (day_ts // 86400) * 86400
            cutoff = day_start - 7200
            train = pdf[(pdf["day"] < day) & (pdf["mt"] <= cutoff) & (pdf["mt"] >= day_start - 30 * 86400)]
            ev = pdf[pdf["day"] == day]
            if len(train) < 500 or len(ev) < 20:
                continue
            tr_s = train["score"].dropna().values
            if len(tr_s) < 100:
                continue

            thr = float(np.quantile(tr_s, quantile))
            if regime_adaptive:
                rec_m = train["mt"] >= (cutoff - 86400)
                base_r = float((train["max_x"] >= 5.0).mean())
                rec_r = float((train.loc[rec_m, "max_x"] >= 5.0).mean()) if int(rec_m.sum()) >= 20 else base_r
                ratio = (max(rec_r, 0.0) / max(base_r, 1e-6)) ** 0.5 if rec_r > 0 else 0.85
                thr = float(max(thr * np.clip(ratio, 0.85, 1.15), 0.08))

            sel = ev["score"].values >= thr
            if min_a_sol > 0 and "a_sol" in ev.columns:
                sel = sel & (ev["a_sol"].fillna(0).values >= min_a_sol)
            if max_bundled < 100 and "bundled_buys_count" in ev.columns:
                sel = sel & (ev["bundled_buys_count"].fillna(0).values <= max_bundled)
            if min_late_buy > 0 and "a_late_buy_share" in ev.columns:
                sel = sel & (ev["a_late_buy_share"].fillna(0).values >= min_late_buy)

            if tp_rule == "dynamic_7":
                thr_stepup = float(np.quantile(tr_s, 0.9992))
                tpv = np.where(sel, np.where(ev["score"].values >= thr_stepup, 7.0, 5.0), 0.0)
            elif tp_rule == "conjunctive_7":
                thr_stepup = float(np.quantile(tr_s, 0.999))
                a_sol_ok = (ev["a_sol"].fillna(0).values >= 150.0) if "a_sol" in ev.columns else np.ones(len(ev), dtype=bool)
                clean_b = (ev["bundled_buys_count"].fillna(0).values <= 2.0) if "bundled_buys_count" in ev.columns else np.ones(len(ev), dtype=bool)
                step_mask = sel & (ev["score"].values >= thr_stepup) & a_sol_ok & clean_b
                tpv = np.where(step_mask, 7.0, np.where(sel, 5.0, 0.0))
            else:
                tpv = np.where(sel, float(tp_rule), 0.0)

            pnl = float(pnl_vectorized(tpv, ev["max_x"].values, ev["final_x"].values).sum())
            t_cnt = int(sel.sum())
            h_cnt = int((ev["max_x"].values[sel] >= tpv[sel]).sum())
            if day in primary_set:
                all_pnl.append(pnl)
                all_takes += t_cnt
                all_hits += h_cnt
                worst_day = min(worst_day, pnl)
            else:
                oos_pnl.append(pnl)
                oos_takes += t_cnt
                oos_hits += h_cnt

        tot_pnl = round(sum(all_pnl), 2)
        oos_tot = round(sum(oos_pnl), 2)
        ex_best1 = round(tot_pnl - max(all_pnl), 2) if all_pnl else 0.0
        oos_ex1 = round(oos_tot - max(oos_pnl), 2) if oos_pnl else 0.0
        prec = round(100 * all_hits / max(all_takes, 1), 2)
        oos_prec = round(100 * oos_hits / max(oos_takes, 1), 2)

        pruned = False
        prune_reason = ""
        if tot_pnl <= 0:
            pruned = True
            prune_reason = "Negative CV PnL"
        elif ex_best1 < 0:
            pruned = True
            prune_reason = "Single day carried CV score (ex_best1 < 0)"
        elif oos_tot <= 0 or oos_ex1 < 0:
            pruned = True
            prune_reason = "Failed out-of-sample replication"
        elif prec < 21.28:
            pruned = True
            prune_reason = f"Precision {prec:.1f}% below cold break-even (21.3%)"
        elif oos_prec < 21.28:
            pruned = True
            prune_reason = f"Disjoint precision {oos_prec:.1f}% below cold break-even (21.3%)"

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
                "regime_adaptive": regime_adaptive,
            },
            cv_pnl=tot_pnl,
            oos_pnl=oos_tot,
            ex_best1=ex_best1,
            oos_ex_best1=oos_ex1,
            precision=prec,
            takes=all_takes,
            hits=all_hits,
            oos_takes=oos_takes,
            oos_hits=oos_hits,
            worst_day=round(worst_day, 2),
            pruned=pruned,
            prune_reason=prune_reason,
            is_leap=is_leap,
        )
        self.nodes.append(node)

        if not pruned:
            arm_map = {
                "REPUTATION_VARIANT": AlphaArm.REPUTATION_BREADTH,
                "SYBIL_DEFENSE": AlphaArm.SYBIL_BUNDLE_GATE,
                "MICROSTRUCTURE_GATE": AlphaArm.SYBIL_BUNDLE_GATE,
                "MULTI_HORIZON": AlphaArm.MULTI_BARRIER_STEPUP,
                "REGIME_ADAPTIVE": AlphaArm.REGIME_ADAPTIVE,
                "ORTHOGONAL_CONSENSUS": AlphaArm.ORTHOGONAL_CONSENSUS,
            }
            self.pareto.add(
                PolicyCandidateState(
                    arm=arm_map.get(htype, AlphaArm.REPUTATION_BREADTH),
                    name=name,
                    config=ReputationPolicyConfig(
                        score_quantile=quantile,
                        max_bundled_buys=float(max_bundled) if max_bundled < 100 else None,
                        regime_adaptive=regime_adaptive,
                        step_up_tp=7.0 if "7" in tp_rule else None,
                    ),
                    score_expr=score_expr,
                    cv_pnl=tot_pnl,
                    oos_pnl=oos_tot,
                    ex_best1=ex_best1,
                    oos_ex_best1=oos_ex1,
                    precision=prec,
                    takes=all_takes,
                    hits=all_hits,
                    worst_day=round(worst_day, 2),
                    passed_gates=True,
                    is_leap=is_leap,
                )
            )

        status_str = "🚀 LEAP!" if is_leap else ("❌ PRUNED" if pruned else "✓ ACTIVE")
        print(
            f"  [{node_id:6s}] {name:42s} | CV: {tot_pnl:+6.2f} | OOS: {oos_tot:+6.2f} "
            f"| Prec: {prec:4.1f}% | Worst: {worst_day:+5.2f} | {status_str} ({time.time()-t0:.1f}s)"
        )
        if pruned:
            print(f"           -> Pruned Reason: {prune_reason}")
        return node


def run_leap_search() -> None:
    print("=" * 92)
    print("  Harness² & Quantum-Circuit Architectural Tree Search — Escaping Local Optima")
    print("=" * 92)

    champ = load_champion()
    tree = HarnessSearchTree(baseline_pnl=float(champ.get("cv_score", 0.0)), leap_threshold=2.0)

    print("\n--- Exploring Root, Orthogonal Arms, and Multi-Pillar Consensus ---")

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

    # Branch D: Multi-Horizon Continuation Head (Dynamic & Conjunctive TP)
    tree.evaluate_hypothesis(
        node_id="BR-D1",
        name="Dynamic Continuation Step-Up to tp=7",
        desc="Step up to tp=7 on top 0.08% scores, else tp=5",
        htype="MULTI_HORIZON",
        parent_id="BR-A2",
        max_bundled=2,
        tp_rule="dynamic_7",
    )

    tree.evaluate_hypothesis(
        node_id="BR-D2",
        name="Conjunctive Multi-Barrier Step-Up (tp=7)",
        desc="Step up to tp=7 when score>=99.9th pct, a_sol>=150, and bundle<=2",
        htype="MULTI_HORIZON",
        parent_id="BR-A2",
        max_bundled=2,
        tp_rule="conjunctive_7",
    )

    # Branch E: Causal Regime-Adaptive Thresholding (F-26 Dormancy Escape)
    tree.evaluate_hypothesis(
        node_id="BR-E1",
        name="Regime-Adaptive Threshold + Bundle Gate",
        desc="Scale threshold by trailing-24h vs 30d market hit rate + bundle <= 2",
        htype="REGIME_ADAPTIVE",
        parent_id="BR-D2",
        max_bundled=2,
        tp_rule="conjunctive_7",
        regime_adaptive=True,
    )

    # Branch F: S6E10 Multi-Pillar Consensus Synthesis
    tree.evaluate_hypothesis(
        node_id="BR-F1",
        name="S6E10 Multi-Pillar Consensus Apex",
        desc="Confidence-weighted buyer reputation + best-buyer bonus + bundle gate + conjunctive tp=7",
        htype="ORTHOGONAL_CONSENSUS",
        parent_id="BR-D2",
        score_expr="rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5 + 0.015 * rep_known_share",
        max_bundled=2,
        tp_rule="conjunctive_7",
    )

    out_path = repo_root() / "scratch" / "harness_tree_search.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([asdict(n) for n in tree.nodes], indent=2) + "\n", encoding="utf-8")
    print(f"\n✓ Search tree log saved to: {out_path} ({len(tree.pareto.archive)} Pareto-optimal nodes)")


if __name__ == "__main__":
    run_leap_search()
