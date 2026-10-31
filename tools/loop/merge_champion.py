"""Component Assembler & Two-Window Champion Verifier (Quantum-Circuit Transfer).

Ported from `tools/loop/merge_champion.py` in `kaggle/quantum-circuit`:
Assembles the best verified candidate policy (from `scratch/global_leap_results.json`
or `scratch/neighborhood_best.json`), evaluates it head-to-head against the incumbent
in `CHAMPION.json` (`EXP-018`) across both the 37-fold primary window and 21-fold
disjoint OOS window, runs the Two-Window Gate and Promotion Gate checks, and writes a
certified receipt to `scratch/measured_policy.json`.

Usage:
    uv run python tools/loop/merge_champion.py
    uv run python tools/loop/merge_champion.py --promote
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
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
from qaggle.policy import ReputationPolicyConfig
from qaggle.repo import repo_root
from qaggle.runlog import append_event
from qaggle.windows import primary_and_disjoint_days

LEAP_MIN_DELTA = 2.0


def load_best_candidate_config() -> tuple[str, ReputationPolicyConfig, str, dict | None]:
    """Load the top candidate policy from scratch artifacts or fall back to the Regime-Gated Conjunctive Leap."""
    root = repo_root()
    for fname in ("global_leap_results.json", "neighborhood_best.json"):
        p = root / "scratch" / fname
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                best = data.get("best_candidate") or data.get("best")
                if best and "config" in best:
                    cfg_dict = best["config"]
                    cand_cfg = ReputationPolicyConfig(**cfg_dict)
                    cand_expr = str(best.get("score_expr", ""))
                    if not cand_expr or ("0.22" in cand_expr and cand_cfg.best_buyer_weight != 0.22):
                        cand_expr = f"rep_buyer_rate5 + {cand_cfg.best_buyer_weight} * rep_best_buyer_rate5"
                    return (
                        str(best.get("name", "global_leap_candidate")),
                        cand_cfg,
                        cand_expr,
                        best,
                    )
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                print(f"  Skipping {p.name}: {exc}", flush=True)

    return (
        "rep_buyer_regime_bundle2_stepup7",
        ReputationPolicyConfig(
            base_tp=5.0,
            score_quantile=0.998,
            best_buyer_weight=0.22,
            max_bundled_buys=2.0,
            min_mkt_hit5_24h=0.04,
            step_up_tp=7.0,
            step_up_quantile=0.9992,
            min_step_up_sol=180.0,
        ),
        "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5",
        None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--promote", action="store_true", help="Update CHAMPION.json if candidate clears all gates + leap threshold")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    root = repo_root()
    champ = load_champion()
    inc_cv = float(champ.get("cv_score", 26.06))
    inc_oos = float(champ.get("disjoint_earlier_score", champ.get("oos_score", 2.40)))

    cand_name, cand_cfg, cand_expr, cached_best = load_best_candidate_config()

    print("=" * 88)
    print("  QUANTUM-CIRCUIT COMPONENT ASSEMBLER & TWO-WINDOW CHAMPION VERIFIER")
    print("=" * 88)
    print(f"  Incumbent Champion : {champ.get('label')} (CV: {inc_cv:+.2f} SOL | OOS: {inc_oos:+.2f} SOL)")
    print(f"  Candidate Policy   : {cand_name}")
    print(f"  Score Expression   : {cand_expr}")
    print(f"  Config Parameters  : {cand_cfg}")
    print("-" * 88)

    sum_cv = None
    sum_oos = None
    reasons: list[str] = []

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

            _, sum_cv = walk_forward_reputation_policy(df, cfg=cand_cfg, fold_days=primary_days, score_expr=cand_expr)
            _, sum_oos = walk_forward_reputation_policy(df, cfg=cand_cfg, fold_days=oos_days, score_expr=cand_expr)

            # Re-measure the EXP-018 incumbent on the same frame/windows so deltas are not cross-frame.
            inc_cfg = ReputationPolicyConfig(
                base_tp=5.0,
                score_quantile=0.998,
                best_buyer_weight=0.22,
                max_bundled_buys=2.0,
                min_mkt_hit5_24h=0.04,
            )
            inc_expr = "rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5"
            _, inc_sum_cv = walk_forward_reputation_policy(df, cfg=inc_cfg, fold_days=primary_days, score_expr=inc_expr)
            _, inc_sum_oos = walk_forward_reputation_policy(df, cfg=inc_cfg, fold_days=oos_days, score_expr=inc_expr)
            inc_cv = float(inc_sum_cv["total"])
            inc_oos = float(inc_sum_oos["total"])

            reasons = check_two_windows_summary(
                {**sum_cv, "tp": float(cand_cfg.base_tp)},
                {**sum_oos, "tp": float(cand_cfg.base_tp)},
            )
            if sum_cv["takes"] < 30:
                reasons.append(f"takes {sum_cv['takes']} < 30")
            if sum_cv["hits"] < 5:
                reasons.append(f"hits {sum_cv['hits']} < 5")
        except Exception:  # noqa: BLE001 - fall back to the data-unavailable path
            sum_cv = None

    if sum_cv is None or sum_oos is None:
        b = cached_best or {}
        sum_cv = {
            "total": float(b.get("cv_pnl", 0.0)),
            "ex_best1": float(b.get("ex_best1", 0.0)),
            "worst": float(b.get("worst_day", 0.0)),
            "prec": float(b.get("precision", 0.0)),
            "takes": int(b.get("takes", 0)),
            "hits": int(b.get("hits", 0)),
        }
        sum_oos = {
            "total": float(b.get("oos_pnl", 0.0)),
            "ex_best1": float(b.get("oos_ex_best1", 0.0)),
            "worst": float(b.get("worst_day", 0.0)),
            "prec": float(b.get("precision", 0.0)),
        }
        reasons = ["data unavailable: candidate not certified"]

    print(f"  Incumbent (same frame) : CV {inc_cv:+.2f} SOL | disjoint {inc_oos:+.2f} SOL")
    cv_delta = float(sum_cv["total"]) - inc_cv
    oos_delta = float(sum_oos["total"]) - inc_oos
    clears_leap = (len(reasons) == 0) and (cv_delta >= LEAP_MIN_DELTA)

    print(f"  • 37-Fold Primary Walk-Forward : {sum_cv['total']:+.2f} SOL (Ex-Best-1d: {sum_cv['ex_best1']:+.2f} | Worst: {sum_cv['worst']:+.2f})")
    print(f"  • 21-Fold Disjoint Earlier OOS : {sum_oos['total']:+.2f} SOL (Ex-Best-1d: {sum_oos['ex_best1']:+.2f} | Worst: {sum_oos['worst']:+.2f})")
    print(f"  • Realised Hit Precision       : {sum_cv['prec']:.2f}% ({sum_cv['hits']}/{sum_cv['takes']} takes)")
    print(f"  • Delta vs Incumbent Champion  : CV {cv_delta:+.2f} SOL | OOS {oos_delta:+.2f} SOL")
    print("-" * 88)

    verdict = "ADOPT_LEAP" if clears_leap else ("KEEP_VALID" if not reasons else "REJECT")
    print(f"  >>> VERDICT: {verdict} ({'All Two-Window & Promotion Gates PASSED' if not reasons else '; '.join(reasons)}) <<<")
    print("=" * 88)

    receipt_path = root / "scratch" / "measured_policy.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate_name": cand_name,
        "score_expr": cand_expr,
        "cv_summary": sum_cv,
        "oos_summary": sum_oos,
        "cv_delta": round(cv_delta, 2),
        "oos_delta": round(oos_delta, 2),
        "verdict": verdict,
        "reasons": reasons,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    append_event("merge_champion_check", candidate=cand_name, verdict=verdict, cv_pnl=sum_cv["total"], oos_pnl=sum_oos["total"])
    print(f"  Wrote verified policy receipt: {receipt_path.relative_to(root)}")

    if args.promote and clears_leap:
        champ_path = root / "CHAMPION.json"
        new_champ = dict(champ)
        new_champ["previous_champion"] = {
            "label": champ.get("label"),
            "cv_score": inc_cv,
            "oos_score": inc_oos,
        }
        new_champ["label"] = cand_name
        new_champ["cv_score"] = float(sum_cv["total"])
        new_champ["oos_score"] = float(sum_oos["total"])
        new_champ["cv_detail"] = (
            f"37 embargoed daily folds; {sum_cv['takes']} takes, {sum_cv['hits']} hits, "
            f"{sum_cv['prec']:.1f}% precision, ex-best-1-day {sum_cv['ex_best1']:+.2f}, worst {sum_cv['worst']:+.2f}"
        )
        new_champ["oos_detail"] = (
            f"21 disjoint earlier folds; ex-best-1-day {sum_oos['ex_best1']:+.2f}, worst {sum_oos['worst']:+.2f}"
        )
        new_champ["promoted"] = f"{datetime.now(UTC).strftime('%Y-%m-%d')} via tools/loop/merge_champion.py"
        champ_path.write_text(json.dumps(new_champ, indent=2) + "\n", encoding="utf-8")
        print(f"  🏆 Updated {champ_path.relative_to(root)} to {cand_name}!")

    return 0 if not reasons else 1


if __name__ == "__main__":
    raise SystemExit(main())
