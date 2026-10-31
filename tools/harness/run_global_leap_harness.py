"""Autonomous Global Leap & Basin Hopping Harness for Memecoins Pump or Dump.

Synthesizes the global optimization architectures from `kaggle/playground-series-s6e10`
and `kaggle/quantum-circuit`:
- Evaluates real causal policies across the 38,828-token deduplicated dataset (`qaggle.dataset`).
- Prioritizes the 5 orthogonal alpha arms via UCB1 Marginal PnL Headroom Elasticity Bandit.
- Detects local optima plateaus and live dormancy (R1), triggering non-local, non-collapsing
  Structural Kicks (`F-29` fix: each arm explores an orthogonal basin anchored on the EXP-018
  causal 24h regime + anti-Sybil bundle gate floor).
- Enforces the Two-Window Promotion Gate (37-fold embargoed CV + 21-fold disjoint OOS) and
  Cold-Day Breakeven Precision bars.
- Maintains a 5-Objective Pareto Archive and synthesizes S6E10-style Multi-Pillar Consensus scores.

Usage:
    uv run python tools/harness/run_global_leap_harness.py --cycles 6
    uv run python tools/harness/run_global_leap_harness.py --force-arm sybil_bundle_gate --kick
    uv run python tools/harness/run_global_leap_harness.py --dry-run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import numpy as np
    import polars as pl

    from qaggle.dataset import load_dataset
    from qaggle.policy import walk_forward_reputation_policy
    from tools.checks.two_window_gate import check_two_windows_summary
    _POLARS_AVAILABLE = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    pl = None  # type: ignore[assignment]
    _POLARS_AVAILABLE = False

from qaggle.champion import load_champion
from qaggle.harness.global_leap import (
    AlphaArm,
    GlobalLeapOptimizer,
    PolicyCandidateState,
)
from qaggle.policy import ReputationPolicyConfig
from qaggle.repo import repo_root
from qaggle.runlog import append_event
from qaggle.windows import primary_and_disjoint_days


def dedupe_candidates(states: list[PolicyCandidateState]) -> list[PolicyCandidateState]:
    """Keep one candidate per ``(config, score_expr)`` pair.

    Structural kicks mutate the incumbent in place, so different arms can otherwise
    converge to the same policy. Reporting duplicates as separate "top" candidates
    inflates the multiple-comparison count and mislabels one policy as two.
    """
    best: dict[tuple, PolicyCandidateState] = {}
    for state in states:
        key = (state.config, state.score_expr)
        if key not in best or state.composite_utility > best[key].composite_utility:
            best[key] = state
    return list(best.values())


def evaluate_candidate_on_data(
    df,
    state: PolicyCandidateState,
    primary_days: list[str],
    oos_days: list[str],
    baseline_pnl: float = 26.06,
    leap_delta: float = 2.0,
) -> PolicyCandidateState:
    """Evaluate `state` across both the 37-fold primary window and 21-fold disjoint OOS window."""
    if df is None or not _POLARS_AVAILABLE:
        return dataclasses.replace(
            state,
            passed_gates=False,
            is_leap=False,
            gate_reasons=["data unavailable: candidate not certified"],
        )

    res_cv, sum_cv = walk_forward_reputation_policy(
        df, cfg=state.config, fold_days=primary_days, score_expr=state.score_expr
    )
    _, sum_oos = walk_forward_reputation_policy(
        df, cfg=state.config, fold_days=oos_days, score_expr=state.score_expr
    )

    recent12_takes = int(res_cv.tail(12)["takes"].sum()) if not res_cv.empty else 0

    rec_check = {**sum_cv, "tp": float(state.config.base_tp)}
    ear_check = {**sum_oos, "tp": float(state.config.base_tp)}
    reasons = check_two_windows_summary(rec_check, ear_check)
    if sum_cv["takes"] < 30:
        reasons.append(f"insufficient takes ({sum_cv['takes']} < 30)")
    if sum_cv["hits"] < 5:
        reasons.append(f"insufficient hits ({sum_cv['hits']} < 5)")

    passed = len(reasons) == 0
    cv_pnl = float(sum_cv["total"])
    oos_pnl = float(sum_oos["total"])
    is_leap = passed and (cv_pnl >= baseline_pnl + leap_delta)

    return dataclasses.replace(
        state,
        cv_pnl=cv_pnl,
        oos_pnl=oos_pnl,
        ex_best1=float(sum_cv["ex_best1"]),
        oos_ex_best1=float(sum_oos["ex_best1"]),
        precision=float(sum_cv["prec"]),
        takes=int(sum_cv["takes"]),
        hits=int(sum_cv["hits"]),
        worst_day=float(sum_cv["worst"]),
        active_recent12=recent12_takes,
        passed_gates=passed,
        is_leap=is_leap,
        gate_reasons=reasons,
    )


def build_arm_candidate(
    arm: AlphaArm,
    current_best: PolicyCandidateState,
    optimizer: GlobalLeapOptimizer,
    kick: bool = False,
) -> PolicyCandidateState:
    """Construct the next orthogonal hypothesis state for `arm` (F-29 non-collapsing basins)."""
    if kick:
        return optimizer.apply_structural_kick(current_best, target_arm=arm)

    cfg = current_best.config

    if arm == AlphaArm.SYBIL_BUNDLE_GATE:
        return PolicyCandidateState(
            arm=arm,
            name="sybil_bundle_and_inventory_gate",
            config=dataclasses.replace(
                cfg,
                best_buyer_weight=0.22,
                max_bundled_buys=2.0,
                min_mkt_hit5_24h=0.04,
                max_curve_exit_share=0.25,
                step_up_tp=None,
            ),
            score_expr="rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5",
            metadata={"mechanism": "Basin 1: Exclude insider Jito launches (bundle <= 2) + curve exit dumps (<= 0.25)"},
        )
    if arm == AlphaArm.MULTI_BARRIER_STEPUP:
        return PolicyCandidateState(
            arm=arm,
            name="multi_barrier_tp7_regime_gated",
            config=dataclasses.replace(
                cfg,
                best_buyer_weight=0.22,
                max_bundled_buys=2.0,
                min_mkt_hit5_24h=0.04,
                step_up_tp=7.0,
                step_up_quantile=0.9992,
                min_step_up_sol=180.0,
            ),
            score_expr="rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5",
            metadata={"mechanism": "Basin 2: Step up to tp=7 when score >= 99.92th pct, a_sol >= 180, bundle <= 2, rec_r >= 0.04"},
        )
    if arm == AlphaArm.REGIME_ADAPTIVE:
        return PolicyCandidateState(
            arm=arm,
            name="causal_regime_24h_plus_late_flow",
            config=dataclasses.replace(
                cfg,
                best_buyer_weight=0.22,
                max_bundled_buys=2.0,
                min_mkt_hit5_24h=0.04,
                min_late_buy_share=0.35,
                regime_adaptive=False,
                step_up_tp=None,
            ),
            score_expr="rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5",
            metadata={"mechanism": "Basin 3: Discrete causal 24h market gate (rec_r >= 0.04) + late-minute buy flow (>= 0.35)"},
        )
    if arm == AlphaArm.REPUTATION_BREADTH:
        return PolicyCandidateState(
            arm=arm,
            name="rep_breadth_confidence_tiebreaker",
            config=dataclasses.replace(
                cfg,
                best_buyer_weight=0.25,
                max_bundled_buys=2.0,
                min_mkt_hit5_24h=0.04,
                step_up_tp=None,
            ),
            score_expr="rep_buyer_rate5 + 0.25 * rep_best_buyer_rate5 + 0.015 * rep_known_share",
            metadata={"mechanism": "Basin 4: Reputation breadth confidence bonus + 0.25 best-buyer tie-breaker + 24h regime gate"},
        )

    consensus_expr = optimizer.pareto.synthesize_consensus_expression(top_k=3)
    if consensus_expr in (
        "rep_buyer_rate5 + 0.2 * rep_best_buyer_rate5",
        "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5",
    ):
        consensus_expr = (
            "0.75 * (rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5) "
            "+ 0.25 * (rep_buyer_rate5 + 0.25 * rep_best_buyer_rate5 + 0.015 * rep_known_share)"
        )
    return PolicyCandidateState(
        arm=arm,
        name="s6e10_orthogonal_consensus_apex",
        config=dataclasses.replace(
            cfg,
            best_buyer_weight=0.22,
            max_bundled_buys=2.0,
            min_mkt_hit5_24h=0.04,
            step_up_tp=7.0,
            step_up_quantile=0.9992,
            min_step_up_sol=180.0,
        ),
        score_expr=consensus_expr,
        metadata={"mechanism": "Basin 5: S6E10 multi-pillar consensus across Pareto-optimal score expressions"},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=6, help="Number of global leap exploration cycles")
    parser.add_argument(
        "--force-arm",
        choices=[a.value for a in AlphaArm],
        default=None,
        help="Force exploration of a specific alpha arm",
    )
    parser.add_argument("--kick", action="store_true", help="Force non-local structural kick operator")
    parser.add_argument("--target-pnl", type=float, default=35.0, help="Target Gold-Medal 37-fold walk-forward PnL")
    parser.add_argument("--dry-run", action="store_true", help="Do not write JSON artifacts to scratch/")
    args = parser.parse_args(argv)

    print("=" * 88)
    print("  AUTONOMOUS GLOBAL LEAP HARNESS: ESCAPING LOCAL OPTIMA TO GLOBAL OPTIMA")
    print("  (Synthesized from kaggle/playground-series-s6e10 & kaggle/quantum-circuit)")
    print("=" * 88)

    t0 = time.time()
    champ = load_champion()
    baseline_cv = float(champ.get("cv_score", 26.06))
    baseline_oos = float(champ.get("disjoint_earlier_score", champ.get("oos_score", 2.40)))

    df = None
    primary_days: list[str] = []
    oos_days: list[str] = []
    if _POLARS_AVAILABLE:
        try:
            df = load_dataset()
            is_test = (
                df["is_test"].cast(pl.Int8).to_numpy()
                if "is_test" in df.columns
                else np.zeros(df.height, dtype=np.int8)
            )
            mx = df["max_x"].cast(pl.Float64).to_numpy()
            labeled = (is_test == 0) & np.isfinite(mx)
            all_days = sorted({d for d, ok in zip(df["day"].to_list(), labeled.tolist()) if ok and d is not None})
            primary_days, oos_days = primary_and_disjoint_days(all_days)
            print(f"  Deduplicated Dataset  : {df.height:,} tokens across {len(all_days)} days")
        except Exception:  # noqa: BLE001 - fall back to the data-unavailable path
            df = None

    print(f"  Active Champion       : {champ.get('label', 'rep_buyer_regime_bundle_gated_tp5')}")
    print(f"  Champion file (fresh30): CV {baseline_cv:+.2f} SOL | disjoint {baseline_oos:+.2f} SOL")
    print(f"  Target Global Optima  : {args.target_pnl:+.2f} SOL (Gold Medal Top-10 Cutoff > +31.38 SOL)")
    print("-" * 88)

    optimizer = GlobalLeapOptimizer(baseline_pnl=baseline_cv, leap_delta=2.0)

    root_state = PolicyCandidateState(
        arm=AlphaArm.SYBIL_BUNDLE_GATE,
        name="exp018_champion_baseline",
        config=ReputationPolicyConfig(
            base_tp=5.0,
            score_quantile=0.998,
            best_buyer_weight=0.22,
            max_bundled_buys=2.0,
            min_mkt_hit5_24h=0.04,
        ),
        score_expr="rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5",
        metadata={"mechanism": "EXP-018 Champion Baseline (rep + 0.22*best, q=0.998, tp=5, rec_r>=0.04, bundle<=2)"},
    )
    root_state = evaluate_candidate_on_data(df, root_state, primary_days, oos_days, baseline_pnl=baseline_cv)
    if df is not None and _POLARS_AVAILABLE:
        baseline_cv = float(root_state.cv_pnl)
        baseline_oos = float(root_state.oos_pnl)
        optimizer.baseline_pnl = baseline_cv
    optimizer.pareto.add(root_state)

    best_state = root_state
    breakthroughs_found = 0
    evaluated_states: list[PolicyCandidateState] = [root_state]

    print(
        f"  [ROOT] {root_state.name:34s} | CV: {root_state.cv_pnl:+6.2f} | OOS: {root_state.oos_pnl:+6.2f} "
        f"| Ex1: {root_state.ex_best1:+6.2f} | Prec: {root_state.precision:4.1f}% | Worst: {root_state.worst_day:+5.2f}"
    )

    for cycle in range(1, args.cycles + 1):
        arm = AlphaArm(args.force_arm) if args.force_arm else optimizer.bandit.select_arm(total_rounds=cycle)
        elasticity = optimizer.bandit.compute_elasticity(arm)
        is_plateaued = optimizer.plateau_detector.is_plateaued(arm) or args.kick

        print(f"\n[CYCLE {cycle}/{args.cycles}] (Temp: {optimizer.temp:.3f} | Arm: {arm.value.upper()} | Elasticity: {elasticity*100:.1f}%)")
        if is_plateaued:
            print("  Basin Status      : ⚠️ LOCAL OPTIMA PLATEAU DETECTED -> APPLYING STRUCTURAL KICK")

        cand = build_arm_candidate(arm, best_state, optimizer, kick=is_plateaued)
        cand = evaluate_candidate_on_data(df, cand, primary_days, oos_days, baseline_pnl=baseline_cv)
        evaluated_states.append(cand)

        delta_cv = cand.cv_pnl - best_state.cv_pnl
        delta_vs_base = cand.cv_pnl - baseline_cv

        print(f"  Candidate Policy  : {cand.name}")
        print(f"  Mechanism         : {cand.metadata.get('mechanism', '')}")
        print(
            f"  Walk-Forward Eval : CV={cand.cv_pnl:+.2f} SOL (Ex1={cand.ex_best1:+.2f}) | "
            f"OOS={cand.oos_pnl:+.2f} SOL (Ex1={cand.oos_ex_best1:+.2f}) | "
            f"Prec={cand.precision:.1f}% ({cand.hits}/{cand.takes}) | Worst={cand.worst_day:+.2f}"
        )

        accepted = optimizer.metropolis_accept(best_state.cv_pnl, cand.cv_pnl) and cand.passed_gates
        if cand.is_leap and cand.composite_utility >= best_state.composite_utility:
            print(
                f"  >>> 🚀 GLOBAL LEAP BREAKTHROUGH: +{delta_vs_base:.2f} SOL over baseline "
                f"(CV {cand.cv_pnl:+.2f}, OOS {cand.oos_pnl:+.2f}, Worst {cand.worst_day:+.2f}) <<<"
            )
            best_state = cand
            breakthroughs_found += 1
            optimizer.bandit.update(arm, reward=max(1.0, delta_vs_base), current_pnl=cand.cv_pnl)
            optimizer.plateau_detector.reset_arm(arm)
            optimizer.pareto.add(cand)
        elif accepted:
            print("  [Accepted] Added to Pareto frontier / thermal exploration state.")
            if cand.composite_utility > best_state.composite_utility:
                best_state = cand
            optimizer.bandit.update(arm, reward=max(0.5, delta_cv), current_pnl=cand.cv_pnl)
            optimizer.pareto.add(cand)
            optimizer.plateau_detector.record_score(arm, cand.cv_pnl, cand.active_recent12)
        else:
            reason_str = "; ".join(cand.gate_reasons) if cand.gate_reasons else "Did not improve utility"
            print(f"  [Pruned / Rejected] {reason_str}")
            optimizer.plateau_detector.record_score(arm, cand.cv_pnl, cand.active_recent12)
            optimizer.bandit.update(arm, reward=0.0)

        optimizer.cool_down()

    elapsed = time.time() - t0
    print("\n" + "=" * 88)
    print("  GLOBAL LEAP SEARCH SUMMARY & PARETO FRONTIER")
    print("=" * 88)
    print(f"  Initial Champion Score : CV {baseline_cv:+.2f} SOL | OOS {baseline_oos:+.2f} SOL")
    print(
        f"  Best Discovered Policy : {best_state.name} -> CV {best_state.cv_pnl:+.2f} SOL "
        f"({best_state.cv_pnl - baseline_cv:+.2f} delta) | OOS {best_state.oos_pnl:+.2f} SOL "
        f"| Worst Day {best_state.worst_day:+.2f} SOL"
    )
    print(f"  Architectural Leaps    : {breakthroughs_found}")
    print(f"  Pareto Archive Size    : {len(optimizer.pareto.archive)} non-dominated policies ({elapsed:.1f}s)")
    print("=" * 88)

    if not args.dry_run:
        out_path = repo_root() / "scratch" / "global_leap_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "baseline_cv": baseline_cv,
            "baseline_oos": baseline_oos,
            "best_candidate": best_state.to_dict(),
            "pareto_archive": [c.to_dict() for c in dedupe_candidates(optimizer.pareto.archive)],
            "all_evaluated": [c.to_dict() for c in dedupe_candidates(evaluated_states)],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        append_event(
            "global_leap_run",
            best_name=best_state.name,
            best_cv=best_state.cv_pnl,
            best_oos=best_state.oos_pnl,
            leaps=breakthroughs_found,
        )
        print(f"✓ Saved Global Leap report to: {out_path.relative_to(repo_root())}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
