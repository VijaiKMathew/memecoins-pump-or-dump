"""Fast structural candidate generator.

The search space is deliberately SMALL and STRUCTURAL. The repo's failure log
contains 33 repeats of "tuned on the 37-fold CV, failed the disjoint window",
and the champion's own +289 SOL CV number is an in-sample artefact of a
60-constant hand-tuned policy. Searching 60 knobs here would reproduce that
failure with a bigger number attached.

Instead the search explores the *shape* of the policy:
  * which score expression (diluted / scale-invariant / blend),
  * how the cut is derived (percentile or empirical precision curve),
  * whether a diversified sleeve runs, and how wide,
  * which safety gates bind, and how hard,
  * the regime dial.

Every trial is written to the append-only registry so the multiple-testing
budget is auditable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import optuna

from qaggle.frame_builder import load_frame
from qaggle.policy_core import compute_scores
from qaggle.simulator import PolicyParams, labeled_days, summarize, walk_forward
from tools.optuna.trial_registry import record_trial

optuna.logging.set_verbosity(optuna.logging.WARNING)

OBJECTIVE_DIRECTIONS = {"direction": "maximize"}

# --- promotion constraints (see docs/superpowers/specs/2026-11-14-...-design.md) ---
MAX_WORST_DAY = -5.0
MIN_ACTIVE_FRACTION = 0.35
MIN_TAKES_PER_ACTIVE_DAY = 1.0
MAX_TAKES_PER_ACTIVE_DAY = 14.0
MIN_PRECISION = 0.15
BREAKEVEN_PRECISION = 0.2128
LOSS_PENALTY = 2.0


def build_space() -> dict:
    """The searchable dimensions. Kept small on purpose."""
    return {
        "score_col": ["score", "score_known", "score_blend"],
        "core_quantile": [0.995, 0.9975, 0.999, 0.9995],
        "precision_cut_target": [None, 0.15, 0.18, 0.21, 0.24],
        "step_up_enabled": [True, False],
        "sleeve_enabled": [False, True],
        "sleeve_target_takes": [3, 4, 6, 8, 10, 12],
        "sleeve_tp": [5.0, 6.0],
        "sleeve_relaxed_a_sol": [0.0, 30.0, 60.0],
        "sleeve_relaxed_dd": [0.0, 0.05, 0.10],
        "max_bundled_buys": [2.0, 3.0, 5.0],
        "max_curve_exit_share": [0.05, 0.10, 0.25],
        "min_late_buy_share": [0.30, 0.35, 0.45],
        "min_a_sol": [60.0, 85.0, 120.0],
        "max_a_top1": [0.90, 0.95, 0.98],
        "min_a_dd": [0.70, 0.75, 0.85],
        "regime_min_mkt_hit5_24h": [0.0, 0.02, 0.03, 0.04],
        "window_days": [21, 30],
    }


def suggest_params(trial: optuna.Trial) -> dict:
    """Draw one candidate from the structural space."""
    space = build_space()
    out = {}
    for name, choices in space.items():
        if name == "sleeve_enabled":
            out[name] = trial.suggest_categorical(name, choices)
            continue
        if name == "sleeve_target_takes" and not out.get("sleeve_enabled", True):
            continue
        if name in {"sleeve_tp", "sleeve_relaxed_a_sol", "sleeve_relaxed_dd"} \
                and not out.get("sleeve_enabled", True):
            continue
        out[name] = trial.suggest_categorical(name, choices)
    return out


def params_to_policy(params: dict) -> PolicyParams:
    """Map a candidate dict onto `PolicyParams`."""
    sleeve = bool(params.get("sleeve_enabled", False))
    return PolicyParams(
        score_col=params.get("score_col", "score"),
        core_quantile=float(params.get("core_quantile", 0.9975)),
        precision_cut_target=params.get("precision_cut_target", None),
        step_up_enabled=bool(params.get("step_up_enabled", True)),
        sleeve_enabled=sleeve,
        sleeve_target_takes=int(params.get("sleeve_target_takes", 6)),
        sleeve_tp=float(params.get("sleeve_tp", 5.0)),
        sleeve_relaxed_a_sol=float(params.get("sleeve_relaxed_a_sol", 0.0)),
        sleeve_relaxed_dd=float(params.get("sleeve_relaxed_dd", 0.0)),
        max_bundled_buys=float(params.get("max_bundled_buys", 2.0)),
        max_curve_exit_share=float(params.get("max_curve_exit_share", 0.25)),
        min_late_buy_share=float(params.get("min_late_buy_share", 0.35)),
        min_a_sol=float(params.get("min_a_sol", 85.0)),
        max_a_top1=float(params.get("max_a_top1", 0.98)),
        min_a_dd=float(params.get("min_a_dd", 0.75)),
        regime_min_mkt_hit5_24h=float(params.get("regime_min_mkt_hit5_24h", 0.04)),
        window_days=int(params.get("window_days", 30)),
    )


def evaluate(frame, days: list[str], params: dict) -> dict:
    """Simulate a candidate and return its per-day rows plus the summary."""
    rows = walk_forward(frame, days, params_to_policy(params))
    return {"rows": rows, "summary": summarize(rows)}


def passes_constraints(summary: dict) -> bool:
    """The promotion constraints, applied as hard filters for REPORTING only.

    They are deliberately NOT used to reject a trial inside the objective: a hard
    `-1e9` gives the TPE sampler no gradient, and the search then reports
    "nothing feasible" without saying which direction was promising. The
    objective applies them as graded penalties instead.
    """
    return (
        summary["worst_day"] >= MAX_WORST_DAY
        and summary["active_day_fraction"] >= MIN_ACTIVE_FRACTION
        and MIN_TAKES_PER_ACTIVE_DAY <= summary["takes_per_active_day"] <= MAX_TAKES_PER_ACTIVE_DAY
        and summary["precision"] >= MIN_PRECISION
        and summary["total"] > 0
        and summary["ex_best1"] >= 0
    )


def loss_total(rows) -> float:
    """Sum of the negative parts of the daily PnL."""
    pnl = rows["pnl"].to_numpy()
    return float(-np.minimum(pnl, 0.0).sum())


def robustness_score(rows, summary: dict) -> float:
    """Expected daily PnL, discounted by the downside.

    The score of record is the SUM over 14 unseen daily windows, so the
    expected score is `14 * mean(daily PnL)`. A policy that never trades has a
    mean of 0, and one that trades once and wins big has a high mean with a
    huge variance, so the mean is discounted by the total of the losing days.

    `total/N` is used rather than the raw total on purpose: the raw total
    rewards a single lucky day (the champion's is 80% one day).
    """
    n = max(int(summary["days"]), 1)
    mean_pnl = float(summary["total"]) / n
    downside = loss_total(rows) / n
    return mean_pnl - LOSS_PENALTY * downside


def constraint_penalty(rows, summary: dict) -> float:
    """Graded penalty for violating a promotion constraint."""
    penalty = 0.0
    if summary["worst_day"] < MAX_WORST_DAY:
        penalty += 10.0 * (MAX_WORST_DAY - summary["worst_day"])
    if summary["active_day_fraction"] < MIN_ACTIVE_FRACTION:
        penalty += 20.0 * (MIN_ACTIVE_FRACTION - summary["active_day_fraction"])
    if summary["ex_best1"] < 0:
        penalty += 0.5 * abs(summary["ex_best1"]) / max(int(summary["days"]), 1)
    if summary["total"] <= 0:
        penalty += 1.0
    if summary["takes_per_active_day"] > MAX_TAKES_PER_ACTIVE_DAY:
        penalty += 0.5 * (summary["takes_per_active_day"] - MAX_TAKES_PER_ACTIVE_DAY)
    if summary["takes_per_active_day"] < MIN_TAKES_PER_ACTIVE_DAY:
        penalty += 0.5 * (MIN_TAKES_PER_ACTIVE_DAY - summary["takes_per_active_day"])
    return penalty


def make_objective(frame, days: list[str]):
    """Build the Optuna objective for one window."""

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        result = evaluate(frame, days, params)
        summary = result["summary"]
        record_trial(
            params,
            {
                "total": summary["total"],
                "ex_best1": summary["ex_best1"],
                "worst_day": summary["worst_day"],
                "active_day_fraction": summary["active_day_fraction"],
                "precision": summary["precision"],
                "takes": summary["takes"],
                "hits": summary["hits"],
                "mean_daily": summary["total"] / max(int(summary["days"]), 1),
                "passes": passes_constraints(summary),
            },
        )
        return robustness_score(result["rows"], summary) - constraint_penalty(
            result["rows"], summary
        )

    return objective


def run(n_trials: int, seed: int, days: list[str] | None = None) -> optuna.Study:
    """Run the fast search on the given window."""
    frame = compute_scores(load_frame())
    all_days = labeled_days(frame)
    days = days if days is not None else all_days
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(make_objective(frame, days), n_trials=n_trials, show_progress_bar=False)
    return study


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", default=None, help="first day of the window (inclusive)")
    ap.add_argument("--end", default=None, help="last day of the window (inclusive)")
    args = ap.parse_args(argv)

    frame = compute_scores(load_frame())
    all_days = labeled_days(frame)
    if args.start:
        all_days = [d for d in all_days if d >= args.start]
    if args.end:
        all_days = [d for d in all_days if d <= args.end]
    print(f"window {all_days[0]}..{all_days[-1]} ({len(all_days)} folds)", flush=True)

    sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(make_objective(frame, all_days), n_trials=args.trials, show_progress_bar=False)

    print(f"\nbest value: {study.best_value:.4f}")
    print("best params:")
    for k, v in sorted(study.best_params.items()):
        print(f"  {k}: {v}")

    frame_out = []
    for trial in study.trials:
        if trial.value is None:
            continue
        params = {k: trial.params[k] for k in trial.params}
        result = evaluate(frame, all_days, params)
        s = result["summary"]
        frame_out.append({
            "value": trial.value,
            "total": s["total"], "ex_best1": s["ex_best1"],
            "worst_day": s["worst_day"], "active_fraction": s["active_day_fraction"],
            "precision": s["precision"], "takes": s["takes"],
            "hits": s["hits"],
            "passes": passes_constraints(s),
            **{k: str(v) for k, v in params.items()},
        })
    out = Path("scratch")
    out.mkdir(exist_ok=True)
    import pandas as pd
    table = pd.DataFrame(frame_out)
    if not table.empty:
        table = table.sort_values("value", ascending=False)
    table.to_csv(out / "optuna_candidates.csv", index=False)
    print(f"\nwrote {out / 'optuna_candidates.csv'} ({len(table)} candidates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
