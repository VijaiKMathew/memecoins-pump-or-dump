"""2h autoresearch loop: hypothesis -> mutate config -> frozen wf eval -> gate. Logs to scratch/loop_ledger.jsonl."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from qaggle.repo import repo_root
from tools.eval.wf_evaluator import evaluate
from tools.loop.mutable_model import DEFAULT_CONFIG, fit_predict


def hypotheses() -> list[tuple[str, dict]]:
    Hs: list[tuple[str, dict]] = []
    Hs.append(("H00-champion-replica", {}))
    Hs.append(("H01-ratios-feats", {"features": "ratios"}))
    Hs.append(("H02-full-feats", {"features": "full"}))
    Hs.append(("H03-target-P3", {"features": "full", "target_level": 3.0, "tp_levels": [3.0]}))
    Hs.append(("H04-target-P10", {"features": "full", "target_level": 10.0, "tp_levels": [10.0]}))
    Hs.append(("H05-ev-3-5-7", {"features": "full", "target_level": 5.0, "tp_levels": [3.0, 5.0, 7.0]}))
    Hs.append(("H06-ev-3-5-7-10", {"features": "full", "target_level": 5.0, "tp_levels": [3.0, 5.0, 7.0, 10.0]}))
    Hs.append(("H07-leaves63", {"features": "full", "tp_levels": [3.0, 5.0, 7.0], "num_leaves": 63}))
    Hs.append(("H08-leaves15-min500", {"features": "full", "tp_levels": [3.0, 5.0, 7.0], "num_leaves": 15, "min_data_in_leaf": 500}))
    Hs.append(("H09-spw-auto", {"features": "full", "tp_levels": [3.0, 5.0, 7.0], "num_leaves": 63, "scale_pos_weight": "auto"}))
    Hs.append(("H10-ff06", {"features": "full", "tp_levels": [3.0, 5.0, 7.0], "num_leaves": 63, "scale_pos_weight": "auto", "feature_fraction": 0.6}))
    Hs.append(("H11-eloss-05", {"features": "full", "tp_levels": [3.0, 5.0, 7.0, 10.0], "num_leaves": 63, "scale_pos_weight": "auto", "e_loss": -0.5}))
    Hs.append(("H12-ev-5-7-10-15", {"features": "full", "target_level": 5.0, "tp_levels": [5.0, 7.0, 10.0, 15.0], "num_leaves": 63, "scale_pos_weight": "auto"}))
    Hs.append(("H13-P3-ev-3-5-7", {"features": "full", "target_level": 3.0, "tp_levels": [3.0, 5.0, 7.0], "num_leaves": 63, "scale_pos_weight": "auto"}))
    Hs.append(("H14-P3-ev-35710", {"features": "full", "target_level": 3.0, "tp_levels": [3.0, 5.0, 7.0, 10.0], "num_leaves": 63, "scale_pos_weight": "auto"}))
    Hs.append(("H15-leaves127", {"features": "full", "target_level": 3.0, "tp_levels": [3.0, 5.0, 7.0, 10.0], "num_leaves": 127, "min_data_in_leaf": 100, "scale_pos_weight": "auto"}))
    return Hs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-sec", type=int, default=6900)
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()
    root = repo_root()
    ledger = root / "scratch" / "loop_ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    t_end = time.time() + args.budget_sec
    best: dict | None = None
    for rnd in range(args.rounds):
        for name, delta in hypotheses():
            if time.time() > t_end:
                print("BUDGET EXHAUSTED")
                return 0
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg.update(delta)
            t0 = time.time()
            try:
                res = evaluate(lambda pf, pc, te, c=cfg: fit_predict(pf, pc, te, c))
            except Exception as e:  # noqa: BLE001 - one bad config must not abort the sweep
                print(f"{name}: ERROR {e}", flush=True)
                continue
            dt = time.time() - t0
            rec = {"hyp": name, "round": rnd, "cfg": cfg, "res": res, "sec": round(dt, 1)}
            with ledger.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            improved = best is None or res["sum_pnl"] > best["res"]["sum_pnl"]
            flag = "PROMOTE" if improved else "revert"
            if improved:
                best = rec
                (root / "scratch" / "loop_best.json").write_text(json.dumps(rec, indent=2))
            print(f"[{flag}] {name} sumPnL={res['sum_pnl']} takes={res['takes']} "
                  f"prec={res['precision']} {dt:.0f}s cfg_tp={cfg['tp_levels']} leaves={cfg['num_leaves']}", flush=True)
    print(f"BEST: {best['hyp']} {best['res']['sum_pnl']}" if best else "NO RESULT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
