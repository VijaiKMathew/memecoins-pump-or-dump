"""Santa / Quantum-Circuit Metaheuristic Neighborhood Search CLI for Memecoins Policy.

Ported from `tools/loop/neighborhood_search.py` in `kaggle/quantum-circuit`:
Implements the `Seed -> Neighborhood -> Structural Kick -> Two-Window Verification` loop:
1. Seed: Starts from the active champion (`EXP-018`: `q=0.998, w=0.22, tp=5, max_bundled_buys=2.0, min_mkt_hit5_24h=0.04`).
2. Neighborhood: Screens causal hyperparameter perturbations (`score_quantile`,
   `best_buyer_weight`, `max_bundled_buys`, `min_mkt_hit5_24h`, `step_up_tp`) around the seed.
3. Structural Kick: Applies non-local jumps (`bundled_buys_count <= 2`, conjunctive
   `tp=7` step-up, and `min_mkt_hit5_24h=0.04` regime gating) to escape local optima.
4. Two-Window Gate: Evaluates every candidate on BOTH the 37-fold primary window
   and the 21-fold disjoint earlier out-of-sample window.

Usage:
    uv run python tools/loop/neighborhood_search.py --max-evals 18
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import polars as pl

from qaggle.dataset import load_dataset
from qaggle.harness.global_leap import (
    AlphaArm,
    ParetoArchive,
    PolicyCandidateState,
    generate_policy_neighborhood,
)
from qaggle.policy import ReputationPolicyConfig, walk_forward_reputation_policy
from qaggle.progress import ProgressBar
from qaggle.repo import repo_root
from qaggle.windows import primary_and_disjoint_days
from tools.checks.two_window_gate import check_two_windows_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-evals", type=int, default=18, help="Maximum candidate configurations to screen")
    parser.add_argument("--radius", type=int, default=1, choices=(1, 2), help="Neighborhood search radius")
    parser.add_argument("--no-kick", action="store_true", help="Disable non-local structural kicks")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    print("=" * 90)
    print("  QUANTUM-CIRCUIT / SANTA METAHEURISTIC NEIGHBORHOOD SEARCH: MEMECOINS POLICY")
    print("=" * 90)

    df = load_dataset()
    is_test = df["is_test"].cast(pl.Int8).to_numpy() if "is_test" in df.columns else np.zeros(df.height, dtype=np.int8)
    mx = df["max_x"].cast(pl.Float64).to_numpy()
    labeled = (is_test == 0) & np.isfinite(mx)
    all_days = sorted({d for d, ok in zip(df["day"].to_list(), labeled.tolist()) if ok and d is not None})
    primary_days, oos_days = primary_and_disjoint_days(all_days)

    seed = ReputationPolicyConfig(
        base_tp=5.0,
        score_quantile=0.998,
        best_buyer_weight=0.22,
        max_bundled_buys=2.0,
        min_mkt_hit5_24h=0.04,
    )
    candidates = generate_policy_neighborhood(seed, radius=args.radius)
    if not args.no_kick:
        kicked_seed = ReputationPolicyConfig(
            base_tp=5.0,
            score_quantile=0.998,
            best_buyer_weight=0.22,
            max_bundled_buys=2.0,
            min_mkt_hit5_24h=0.04,
            step_up_tp=7.0,
            step_up_quantile=0.9992,
            min_step_up_sol=180.0,
        )
        for kc in generate_policy_neighborhood(kicked_seed, radius=1):
            if kc not in candidates:
                candidates.append(kc)

    eval_list = candidates[: args.max_evals]
    print(
        f"  Seed Config   : q={seed.score_quantile}, best_w={seed.best_buyer_weight}, "
        f"tp={seed.base_tp}, bundle<={seed.max_bundled_buys}, mkt24h>={seed.min_mkt_hit5_24h}"
    )
    print(f"  Candidates    : {len(eval_list)} configurations (Neighborhood + Structural Kicks)")
    print(f"  Two-Window CV : 37 primary folds ({primary_days[0]}..{primary_days[-1]}) + 21 disjoint OOS folds")
    print("-" * 90)

    pareto = ParetoArchive()
    passing_states: list[PolicyCandidateState] = []

    bar = ProgressBar(total=len(eval_list), desc="Screening policy neighborhood", phase="Neighborhood", unit="cfg")
    try:
        for _idx, cfg in enumerate(eval_list, start=1):
            _, sum_cv = walk_forward_reputation_policy(df, cfg=cfg, fold_days=primary_days)
            _, sum_oos = walk_forward_reputation_policy(df, cfg=cfg, fold_days=oos_days)

            reasons = check_two_windows_summary(
                {**sum_cv, "tp": float(cfg.base_tp)},
                {**sum_oos, "tp": float(cfg.base_tp)},
            )
            passed = (len(reasons) == 0) and (sum_cv["takes"] >= 30) and (sum_cv["hits"] >= 5)

            name = (
                f"q{cfg.score_quantile:.4f}_w{cfg.best_buyer_weight:.2f}"
                f"_b{cfg.max_bundled_buys if cfg.max_bundled_buys is not None else 'all'}"
                f"_m{cfg.min_mkt_hit5_24h if cfg.min_mkt_hit5_24h is not None else 'none'}"
                f"_stp{cfg.step_up_tp if cfg.step_up_tp is not None else 'none'}"
            )
            state = PolicyCandidateState(
                arm=AlphaArm.MULTI_BARRIER_STEPUP if cfg.step_up_tp else (
                    AlphaArm.SYBIL_BUNDLE_GATE if cfg.max_bundled_buys is not None else AlphaArm.REPUTATION_BREADTH
                ),
                name=name,
                score_expr=f"rep_buyer_rate5 + {cfg.best_buyer_weight} * rep_best_buyer_rate5",
                config=cfg,
                cv_pnl=float(sum_cv["total"]),
                oos_pnl=float(sum_oos["total"]),
                ex_best1=float(sum_cv["ex_best1"]),
                oos_ex_best1=float(sum_oos["ex_best1"]),
                precision=float(sum_cv["prec"]),
                takes=int(sum_cv["takes"]),
                hits=int(sum_cv["hits"]),
                worst_day=float(sum_cv["worst"]),
                passed_gates=passed,
                is_leap=passed and float(sum_cv["total"]) >= 28.06,
                gate_reasons=reasons,
            )
            if passed:
                passing_states.append(state)
                pareto.add(state)
            bar.update(1, best_cv=f"{max((s.cv_pnl for s in passing_states), default=0.0):+.2f}")
    finally:
        bar.close()

    passing_states.sort(key=lambda s: s.composite_utility, reverse=True)
    dt = time.perf_counter() - t0

    print("-" * 90)
    print(f"  Screened {len(eval_list)} configurations in {dt:.2f}s ({len(passing_states)} pass Two-Window Gate)")
    print("-" * 90)
    print(f"  {'Rank':<4} | {'Configuration Name':<38} | {'37f CV':<8} | {'21f OOS':<8} | {'Ex-Best1':<8} | {'Prec':<6} | {'Worst':<6}")
    print("-" * 90)
    for rank, st in enumerate(passing_states[:10], start=1):
        print(
            f"  {rank:<4} | {st.name:<38} | {st.cv_pnl:+8.2f} | {st.oos_pnl:+8.2f} "
            f"| {st.ex_best1:+8.2f} | {st.precision:5.1f}% | {st.worst_day:+6.2f}"
        )
    print("=" * 90)

    if not passing_states:
        print("  No passing configuration found.")
        return 1

    best = passing_states[0]
    out_path = repo_root() / "scratch" / "neighborhood_best.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "best": best.to_dict(),
                "pareto_frontier": [c.to_dict() for c in pareto.archive],
                "top_passing": [c.to_dict() for c in passing_states[:10]],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"  Discovered Best Policy: {best.name} (CV {best.cv_pnl:+.2f} SOL, OOS {best.oos_pnl:+.2f} SOL)")
    print(f"  Saved receipt to      : {out_path.relative_to(repo_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
