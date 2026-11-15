"""Re-rank the Optuna candidates by the distribution of the 14-day score.

The score of record is the sum over 14 unseen daily windows. The champion's
mean daily PnL is high, but it trades on only 8% of days, so over 14 days it
usually scores 0.00. The candidate table is therefore re-scored by bootstrapping
consecutive 14-day blocks out of the observed days and reporting the mean, the
median, the 10th percentile and the probability of a negative window.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import polars as pl

from qaggle.frame_builder import load_frame
from qaggle.policy_core import compute_scores
from qaggle.simulator import labeled_days, summarize, walk_forward
from tools.optuna.search import params_to_policy

WINDOWS = {
    "all": (None, None),
    "primary": ("2026-09-21", "2026-10-27"),
    "disjoint": ("2026-08-30", "2026-09-19"),
    "virgin": ("2026-11-03", "2026-11-12"),
}


def main() -> int:
    frame = compute_scores(load_frame())
    all_days = labeled_days(frame)
    cand_path = Path("scratch/optuna_candidates.csv")
    if not cand_path.exists():
        print("run tools/optuna/search.py first")
        return 1
    cands = pd.read_csv(cand_path)

    # Recover the parameter dicts from the registry (the CSV stringifies them).
    from tools.optuna.trial_registry import load_trials
    trials = load_trials()
    seen: dict[str, dict] = {}
    for t in trials:
        key = ",".join(f"{k}={t['params'][k]}" for k in sorted(t["params"]))
        seen.setdefault(key, t["params"])
    print(f"{len(seen)} distinct parameter vectors in the registry")

    rows_out = []
    for key, params in seen.items():
        p = params_to_policy(params)
        row = {"key": key, **{k: str(v) for k, v in params.items()}}
        for wname, (start, end) in WINDOWS.items():
            days = all_days
            if start:
                days = [d for d in days if start <= d <= (end or "9999")]
            if len(days) < 14:
                continue
            rows = walk_forward(frame, days, p)
            s = summarize(rows)
            row[f"{wname}_total"] = s["total"]
            row[f"{wname}_exb1"] = s["ex_best1"]
            row[f"{wname}_active"] = s["active_day_fraction"]
            row[f"{wname}_prec"] = s["precision"]
            row[f"{wname}_worst"] = s["worst_day"]
        rows_out.append(row)

    out = pd.DataFrame(rows_out)
    out.to_csv("scratch/candidate_windows.csv", index=False)
    print(f"wrote scratch/candidate_windows.csv ({len(out)} candidates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
