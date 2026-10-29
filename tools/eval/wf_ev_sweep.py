"""Grid sweep over the EV policy's decision knobs on the legal walk-forward.

Screens tau_star, the dual-critic gate, the recency half-life, and the research-derived
exclusion filters. Results are appended to scratch/wf_ev_sweep.csv.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from tools.eval.wf_ev import DEFAULT, evaluate, load_dataset


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds", type=int, default=8)
    ap.add_argument("--stage", default="tau")
    args = ap.parse_args(argv)

    df = load_dataset()
    grid: list[tuple[str, dict]] = []
    if args.stage == "tau":
        for scrci in (True, False):
            for tau in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8):
                cfg = copy.deepcopy(DEFAULT)
                cfg.update({"scrci": scrci, "tau_star": tau, "n_folds": args.folds})
                grid.append((f"scrci={int(scrci)},tau={tau}", cfg))
    elif args.stage == "excl":
        for age_q, dev_q, fail_q in itertools.product((0.0, 0.2, 0.4), (0.0, 0.25), (0.0, 0.25)):
            cfg = copy.deepcopy(DEFAULT)
            cfg.update({"scrci": True, "tau_star": 0.2, "excl_age_q": age_q,
                        "excl_dev_q": dev_q, "excl_failed_q": fail_q, "n_folds": args.folds})
            grid.append((f"age{age_q},dev{dev_q},fail{fail_q}", cfg))
    elif args.stage == "levels":
        for levels in ((3.0, 5.0), (4.0, 5.0), (3.0, 4.0, 5.0), (5.0, 7.0), (4.0, 5.0, 7.0),
                       (3.0, 5.0, 8.0), (3.0, 4.0, 5.0, 7.0), (3.0, 5.0, 7.0, 10.0)):
            cfg = copy.deepcopy(DEFAULT)
            cfg.update({"scrci": True, "tau_star": 0.2, "levels": levels, "n_folds": args.folds})
            grid.append((f"levels={'-'.join(str(int(x)) for x in levels)}", cfg))
    elif args.stage == "hl":
        for hl in (0.0, 3.0, 7.0, 10.0, 14.0, 21.0):
            cfg = copy.deepcopy(DEFAULT)
            cfg.update({"scrci": True, "tau_star": 0.2, "halflife_days": hl, "n_folds": args.folds})
            grid.append((f"hl={hl}", cfg))
    else:
        raise SystemExit(f"unknown stage {args.stage}")

    out = []
    for name, cfg in grid:
        t0 = time.time()
        res = evaluate(cfg, df=df)
        out.append({"tag": name, "total": res["total"], "folds": res["folds"], "takes": res["takes"],
                    "takes_day": res["takes_day"], "hits": res["hits"], "prec": res["prec"],
                    "green": res["green"], "worst": res["worst"], "best": res["best"],
                    "sec": round(time.time() - t0, 1),
                    "cfg": str({k: v for k, v in cfg.items() if k != "n_folds"})})
        print(f"{name:34s} total={res['total']:+8.2f} takes/d={res['takes_day']:5.2f} "
              f"prec={res['prec']:.3f} green={res['green']}/{res['folds']} worst={res['worst']:+7.2f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    R = pd.DataFrame(out).sort_values("total", ascending=False)
    path = Path("scratch/wf_ev_sweep.csv")
    R.drop(columns=["cfg"]).to_csv(path, index=False)
    print("\n=== ranked ===")
    print(R.drop(columns=["cfg"]).to_string(index=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
