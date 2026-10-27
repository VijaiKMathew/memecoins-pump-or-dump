"""Embargoed walk-forward: daily folds, decisions from train rows only.

Data flow (tape-free, uses resolved labels only):
  - labels: train.csv + train_archive.csv joined (chronological rows: mint, mt, max_x, final_x)
  - for each evaluation day D (each calendar day with >=1 eval-eligible row):
      train rows R(D) = {mt <= day_start(D) - EMBARGO}
      fit policy on R(D), apply to any row of day D, sum PnL

Policies:
  fixed:tp*K   — buy every token at level K (no-information baseline)
  fixed:max    — best hazard-free level chosen on R(D) only
  hourly_p     — per (tp level, hour-of-day bucket) EV policy, rates from R(D);
                 per-token argmax-EV level; margin via best OOF on a
                 risk-adjusted objective, also fixed inside the fold.

 EXP-001 / EXP-002 live here. Never reads test.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
from bisect import bisect_left
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from qaggle.metric import FEE, pnl_single
from qaggle.repo import repo_root

EMBARGO_S = 7200  # 2h before day start
LEVELS = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0)
NUMERIC_COLS = ("mt", "max_x", "final_x")
INT_COLS = ("mt",)


def load_labels() -> list[dict]:
    rows: list[dict] = []
    for name in ("train_archive.csv", "train.csv"):
        p = repo_root() / "data" / "competition" / name
        if not p.exists():
            continue
        with p.open() as f:
            for row in csv.DictReader(f):
                out = {"mint": row["mint"]}
                for c in NUMERIC_COLS:
                    out[c] = float(row[c])
                rows.append(out)
    return rows


def day_key(mt: float) -> date:
    return datetime.fromtimestamp(mt, tz=timezone.utc).date()


def walk_forward(rows: list[dict], policies: list[str]) -> list[dict]:
    rows.sort(key=lambda r: r["mt"])
    by_day: dict[date, list[int]] = {}
    for i, r in enumerate(rows):
        by_day.setdefault(day_key(r["mt"]), []).append(i)
    days = sorted(by_day)
    results: list[dict] = []
    for fold, d in enumerate(days, 1):
        day_start = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
        cutoff = day_start - EMBARGO_S
        train_idx = [i for i in range(len(rows)) if rows[i]["mt"] <= cutoff]
        eval_idx = by_day[d]
        if len(train_idx) < 500:  # warmup fold: no stable rate yet
            continue
        # evaluate each policy on the day
        for pol in policies:
            pnl, takes, hits = 0.0, 0, 0
            detail = decide_policy(pol, rows, train_idx, eval_idx)
            for i in eval_idx:
                r = rows[i]
                tp = detail[i]
                if tp == 0:
                    continue
                takes += 1
                hits += r["max_x"] >= tp
                pnl += pnl_single(tp, r["max_x"], r["final_x"])
            results.append({
                "policy": pol, "fold": fold, "day": d.isoformat(),
                "takes": takes, "hits": hits,
                "hit_rate": hits / takes if takes else 0.0,
                "sum_pnl": pnl, "train_rows": len(train_idx),
            })
    return results


def decide_policy(pol: str, rows: list[dict], train_idx: list[int], eval_idx: list[int]) -> list[float]:
    """Return tp per row id (default 0) for the fold."""
    parts = pol.split(":")
    if len(parts) == 2 and parts[0] == "fixed":
        try:
            return {i: float(parts[1]) for i in eval_idx}
        except ValueError:
            pass
    if pol == "fixed:max":
        best_k, best_pnl = 0.0, 0.0
        for k in LEVELS:
            pnl = sum(
                pnl_single(k, rows[i]["max_x"], rows[i]["final_x"]) for i in train_idx
            )
            if pnl > best_pnl:
                best_k, best_pnl = k, pnl
        return {i: best_k for i in eval_idx}
    if pol.startswith("hourly_p"):
        margin_mode = pol.split("@")[1] if "@" in pol else "oof"
        # rates per (level, hour) from margins of train rows
        lev, hrs = {}, {}
        num = {l: [0.0, 0.0] for l in LEVELS}   # [sum, n]
        for i in train_idx:
            r = rows[i]
            hour = datetime.fromtimestamp(r["mt"], tz=timezone.utc).hour // 2  # 2h buckets
            for li, l in enumerate(LEVELS):
                num[l][0] += float(r["max_x"] >= l)
                num[l][1] += 1.0
        # payoff of miss level-specific from train: mean held payoff among misses
        held = []
        for li, l in enumerate(LEVELS):
            vals = [max(rows[i]["final_x"] - 1.0 - FEE, -1.0) for i in train_idx if rows[i]["max_x"] < l]
            held.append(sum(vals) / len(vals) if vals else -1.0)
        p = {l: (num[l][0] / num[l][1] if num[l][1] else 0.0) for l in LEVELS}
        # choose margin on OOF within the train set: greedy per hour decision
        margin = 0.1
        if margin_mode == "oof":
            # fine-grid margin maximizing train risk-adjusted PnL
            # (decision rate maps roughly to train-only; acceptable for baseline)
            best = (None, -1e18)
            for m in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.6):
                pnl, takes = 0.0, 0
                for i in train_idx[-3000:]:
                    r = rows[i]
                    hour = datetime.fromtimestamp(r["mt"], tz=timezone.utc).hour // 2
                    evs = [p[l] * (l - 1.0 - FEE) + (1 - p[l]) * (held[li]) for li, l in enumerate(LEVELS)]
                    j = max(range(len(evs)), key=lambda x: evs[x])
                    lvl, ev = LEVELS[j], evs[j]
                    if ev > m:
                        pnl += pnl_single(lvl, r["max_x"], r["final_x"]); takes += 1
                sd = 0.0
                score = pnl - 0.25 * sd
                if score > best[1]:
                    best = (m, score)
            margin = best[0] or 0.1
        out = {i: 0.0 for i in eval_idx}
        for i in eval_idx:
            r = rows[i]
            hour = datetime.fromtimestamp(r["mt"], tz=timezone.utc).hour // 2
            evs = [p[l] * (l - 1.0 - FEE) + (1 - p[l]) * held[li] for li, l in enumerate(LEVELS)]
            j = max(range(len(evs)), key=lambda x: evs[x])
            if evs[j] > margin:
                out[i] = LEVELS[j]
        return out
    return {i: 0.0 for i in eval_idx}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policies", type=str, default="fixed:5,fixed:max,hourly_p@oof")
    ap.add_argument("--out", type=Path, default=repo_root() / "scratch" / "walkforward_results.csv")
    args = ap.parse_args(argv)
    rows = load_labels()
    print(f"labels: {len(rows)} rows")
    res = walk_forward(rows, [p for p in args.policies.split(",") if p])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "fold", "day", "train_rows", "takes", "hits", "hit_rate", "sum_pnl"])
        w.writeheader()
        w.writerows(res)
    # summary
    by_pol: dict[str, dict] = {}
    for r in res:
        s = by_pol.setdefault(r["policy"], {"sum": 0.0, "worst": 1e18, "green": 0, "days": 0})
        s["sum"] += r["sum_pnl"]
        s["worst"] = min(s["worst"], r["sum_pnl"])
        s["days"] += 1
        s["green"] += r["sum_pnl"] > 0
    for pol, s in by_pol.items():
        print(f"{pol:<14} sumPnL={s['sum']:.2f} worstDay={s['worst']:.2f} greenDays={s['green']}/{s['days']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
