"""Adversarial leaderboard-gap audit.

Separates a *multi-day walk-forward sum* from a *single-day leaderboard score*
and measures policy dormancy. It exists because a +129 SOL 37-fold CV total was
being read as if a one-day Kaggle leaderboard should jump by the same amount.

Usage:
    uv run python tools/eval/leaderboard_gap_audit.py \
        --wf-rows scratch/wf_repcut_rows.csv --q 0.002 --tp 5 \
        --ranking-history data/competition/ranking_history.csv \
        --participant vijaikm --out scratch/leaderboard_gap_audit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


def _as_frame(rows: Iterable[dict] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(rows, pd.DataFrame):
        return rows.copy()
    return pd.DataFrame(list(rows))


def best_day_share(pnls: Iterable[float]) -> float | None:
    """Best single day as a percentage of the total PnL (None if total <= 0)."""
    values = [float(x) for x in pnls]
    if not values:
        return None
    total = sum(values)
    if total <= 0:
        return None
    return max(values) / total * 100.0


def ex_best_one(pnls: Iterable[float]) -> float:
    """Total PnL with the single best day removed (the honest robustness cut)."""
    values = [float(x) for x in pnls]
    if not values:
        return 0.0
    return sum(values) - max(values)


def active_day_fraction(takes: Iterable[float]) -> float:
    """Share of days on which at least one token is taken."""
    values = [float(x) for x in takes]
    if not values:
        return 0.0
    return sum(1 for x in values if x > 0) / len(values)


def project_days(total: float, n_days: int, horizon: int = 14) -> float:
    """Linear per-day expectation scaled to the scored horizon."""
    if n_days <= 0:
        return 0.0
    return float(total) / n_days * horizon


def summarize_daily_pnl(rows: Iterable[dict] | pd.DataFrame) -> dict:
    """Summarise a per-day walk-forward frame (columns: day,takes,hits,pnl)."""
    df = _as_frame(rows)
    for col in ("takes", "hits", "pnl"):
        if col not in df.columns:
            raise ValueError(f"missing required column: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    n_days = int(len(df))
    if n_days == 0:
        return {
            "n_days": 0,
            "total_pnl": 0.0,
            "takes": 0,
            "hits": 0,
            "precision": 0.0,
            "active_days": 0,
            "zero_take_days": 0,
            "active_day_fraction": 0.0,
            "best_day": 0.0,
            "worst_day": 0.0,
            "median_day": 0.0,
            "p90_day": 0.0,
            "best_day_share": None,
            "ex_best1": 0.0,
            "avg_takes_per_day": 0.0,
            "avg_takes_per_active_day": 0.0,
            "expected_14d": 0.0,
        }

    pnls = df["pnl"].tolist()
    takes = int(df["takes"].sum())
    hits = int(df["hits"].sum())
    active_days = int((df["takes"] > 0).sum())
    total = float(df["pnl"].sum())

    return {
        "n_days": n_days,
        "total_pnl": total,
        "takes": takes,
        "hits": hits,
        "precision": (hits / takes) if takes else 0.0,
        "active_days": active_days,
        "zero_take_days": int((df["takes"] == 0).sum()),
        "active_day_fraction": active_days / n_days,
        "best_day": float(df["pnl"].max()),
        "worst_day": float(df["pnl"].min()),
        "median_day": float(df["pnl"].median()),
        "p90_day": float(df["pnl"].quantile(0.90)),
        "best_day_share": best_day_share(pnls),
        "ex_best1": ex_best_one(pnls),
        "avg_takes_per_day": takes / n_days,
        "avg_takes_per_active_day": (takes / active_days) if active_days else 0.0,
        "expected_14d": project_days(total, n_days, horizon=14),
    }


def dormancy_verdict(
    summary: dict,
    min_active_fraction: float = 0.20,
    min_takes_per_active_day: float = 1.0,
) -> tuple[bool, list[str]]:
    """Reject promotion evidence that is mostly inactivity, not alpha.

    A policy can report a 0.00 worst day and a positive total while taking only a
    handful of trades. That is capital preservation, not a leaderboard strategy.
    """
    reasons: list[str] = []
    frac = float(summary.get("active_day_fraction", 0.0))
    if frac < min_active_fraction:
        reasons.append(
            f"active-day fraction {frac:.2%} < required {min_active_fraction:.2%}"
        )
    per_active = float(summary.get("avg_takes_per_active_day", 0.0))
    if per_active < min_takes_per_active_day:
        reasons.append(
            f"takes per active day {per_active:.2f} < required {min_takes_per_active_day:.2f}"
        )
    return (not reasons, reasons)


def load_wf_rows(path: str | Path, q: float | None = None, tp: float | None = None) -> pd.DataFrame:
    """Load a per-day walk-forward CSV, optionally filtered to one quantile/barrier."""
    df = pd.read_csv(path)
    if "day" not in df.columns:
        raise ValueError(f"{path} is not a per-day walk-forward frame (no 'day' column)")
    if q is not None and "q" in df.columns:
        df = df[df["q"].astype(float).round(6) == round(float(q), 6)]
    if tp is not None and "tp" in df.columns:
        df = df[df["tp"].astype(float) == float(tp)]
    return df.sort_values("day").reset_index(drop=True)


def ranking_participant_summary(df: pd.DataFrame, participant: str) -> dict:
    """Summarise one participant from ranking_history.csv (live bot league)."""
    frame = df[df["participant"].astype(str) == str(participant)].copy()
    if "status" in frame.columns:
        frame = frame[frame["status"] == "ok"]
    if "test_day" in frame.columns:
        frame = frame.drop_duplicates(subset=["test_day", "participant"])
    takes = float(frame["takes"].sum()) if "takes" in frame.columns else 0.0
    pnl = float(frame["pnl_day"].sum()) if "pnl_day" in frame.columns else 0.0
    days = int(len(frame))
    active = int((frame["takes"] > 0).sum()) if "takes" in frame.columns else 0
    return {
        "participant": participant,
        "days_evaluated": days,
        "active_days": active,
        "zero_take_days": days - active,
        "active_day_fraction": (active / days) if days else 0.0,
        "takes": int(takes),
        "cum_pnl": pnl,
        "avg_takes_per_day": (takes / days) if days else 0.0,
    }


def render_markdown(
    wf_summary: dict | None,
    live_summary: dict | None,
    verdict: tuple[bool, list[str]] | None,
) -> str:
    lines = ["# Leaderboard gap audit", ""]
    if wf_summary:
        lines += [
            "## Walk-forward day distribution",
            "",
            "| metric | value |",
            "|---|---:|",
            f"| days | {wf_summary['n_days']} |",
            f"| total PnL | {wf_summary['total_pnl']:+.2f} |",
            f"| takes / hits | {wf_summary['takes']} / {wf_summary['hits']} |",
            f"| precision | {wf_summary['precision']:.2%} |",
            f"| active days | {wf_summary['active_days']} / {wf_summary['n_days']} ({wf_summary['active_day_fraction']:.1%}) |",
            f"| zero-take days | {wf_summary['zero_take_days']} |",
            f"| best day | {wf_summary['best_day']:+.2f} |",
            f"| best-day share of total | {wf_summary['best_day_share']:.1f}% |" if wf_summary["best_day_share"] is not None else "| best-day share of total | n/a (non-positive total) |",
            f"| ex-best-1-day | {wf_summary['ex_best1']:+.2f} |",
            f"| worst / median / p90 day | {wf_summary['worst_day']:+.2f} / {wf_summary['median_day']:+.2f} / {wf_summary['p90_day']:+.2f} |",
            f"| linear 14-day expectation | {wf_summary['expected_14d']:+.2f} |",
            "",
        ]
    if live_summary:
        lines += [
            "## Live bot-league dormancy",
            "",
            "| metric | value |",
            "|---|---:|",
            f"| participant | {live_summary['participant']} |",
            f"| days evaluated | {live_summary['days_evaluated']} |",
            f"| active days | {live_summary['active_days']} ({live_summary['active_day_fraction']:.1%}) |",
            f"| takes | {live_summary['takes']} |",
            f"| cumulative PnL | {live_summary['cum_pnl']:+.2f} |",
            "",
        ]
    if verdict is not None:
        ok, reasons = verdict
        lines += ["## Dormancy gate", "", f"**{'PASS' if ok else 'FAIL'}**", ""]
        lines += [f"- {r}" for r in reasons] or ["- within floors"]
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wf-rows", type=Path, help="per-day walk-forward CSV (day,takes,hits,pnl)")
    parser.add_argument("--q", type=float, default=None, help="quantile filter for --wf-rows")
    parser.add_argument("--tp", type=float, default=None, help="take-profit filter for --wf-rows")
    parser.add_argument("--ranking-history", type=Path, default=None, help="ranking_history.csv")
    parser.add_argument("--participant", type=str, default=None, help="participant for live dormancy")
    parser.add_argument("--min-active-fraction", type=float, default=0.20)
    parser.add_argument("--min-takes-per-active-day", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=None, help="write JSON report here")
    args = parser.parse_args(argv)

    result: dict = {}
    wf_summary = None
    if args.wf_rows:
        rows = load_wf_rows(args.wf_rows, q=args.q, tp=args.tp)
        wf_summary = summarize_daily_pnl(rows)
        result["walk_forward"] = wf_summary

    live_summary = None
    if args.ranking_history and args.participant:
        history = pd.read_csv(args.ranking_history)
        live_summary = ranking_participant_summary(history, args.participant)
        result["live"] = live_summary

    verdict = None
    if wf_summary is not None:
        verdict = dormancy_verdict(
            wf_summary,
            min_active_fraction=args.min_active_fraction,
            min_takes_per_active_day=args.min_takes_per_active_day,
        )
        result["dormancy_gate"] = {"passed": verdict[0], "reasons": verdict[1]}

    text = render_markdown(wf_summary, live_summary, verdict)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0 if (verdict is None or verdict[0]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
