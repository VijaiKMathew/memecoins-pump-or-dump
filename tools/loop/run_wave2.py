"""Wave 2: surgical micro-mutations of H00 winner. Reuses frozen evaluator + mutable model."""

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


def wave2() -> list[tuple[str, dict]]:
    Hs: list[tuple[str, dict]] = []
    Hs.append(("W00-H00-replica", {}))
    Hs.append(("W01-thr-high", {"thr_grid": [0.15, 0.18, 0.22, 0.28, 0.35, 0.45]}))
    Hs.append(("W02-thr-low", {"thr_grid": [0.03, 0.05, 0.08, 0.10, 0.12, 0.15]}))
    Hs.append(("W03-min500", {"min_data_in_leaf": 500}))
    Hs.append(("W04-min100", {"min_data_in_leaf": 100}))
    Hs.append(("W05-leaves15", {"num_leaves": 15}))
    Hs.append(("W06-ff06", {"feature_fraction": 0.6}))
    Hs.append(("W07-rounds100", {"num_boost_round": 100}))
    Hs.append(("W08-rounds400", {"num_boost_round": 400}))
    Hs.append(("W09-seed7", {"seed": 7}))
    Hs.append(("W10-seed123", {"seed": 123}))
    Hs.append(("W11-tp7", {"tp_levels": [7.0]}))
    Hs.append(("W12-tp3", {"tp_levels": [3.0]}))
    Hs.append(("W13-drop-dev", {"drop_features": ["dev_balance", "log_dev"]}))
    Hs.append(("W14-drop-gas", {"drop_features": ["gas_used", "amount_of_instructions"]}))
    Hs.append(("W15-drop-sol", {"drop_features": ["sol_amount"]}))
    return Hs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-sec", type=int, default=5400)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    root = repo_root()
    ledger = root / "scratch" / "loop_ledger.jsonl"
    t_end = time.time() + args.budget_sec
    best: dict | None = None
    # seed best from wave-1 ledger
    try:
        for line in (root / "scratch" / "loop_ledger.jsonl").read_text().splitlines():
            r = json.loads(line)
            if best is None or r["res"]["sum_pnl"] > best["res"]["sum_pnl"]:
                best = r
    except FileNotFoundError:
        pass
    print(f"Wave2 starts, incumbent={best['hyp']} {best['res']['sum_pnl']}" if best else "no incumbent", flush=True)
    for rnd in range(args.rounds):
        for name, delta in wave2():
            if time.time() > t_end:
                print("BUDGET EXHAUSTED", flush=True)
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
            rec = {"hyp": name, "round": f"w2r{rnd}", "cfg": cfg, "res": res, "sec": round(dt, 1)}
            with ledger.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            improved = res["sum_pnl"] > (best["res"]["sum_pnl"] if best else -1e18)
            if improved:
                best = rec
                (root / "scratch" / "loop_best.json").write_text(json.dumps(rec, indent=2))
            print(f"[{'PROMOTE' if improved else 'revert'}] {name} sumPnL={res['sum_pnl']} "
                  f"takes={res['takes']} prec={res['precision']} {dt:.0f}s", flush=True)
    print(f"WAVE2 BEST: {best['hyp']} {best['res']['sum_pnl']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
