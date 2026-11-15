"""Append-only trial log plus the overfitting corrections.

The repo has already run ~34 logged experiments (EXP-000..EXP-029) on the same
37-fold window. Any new search must count those trials too, otherwise the
deflated Sharpe overstates the evidence.

The registry is append-only so the number of independent trials never shrinks,
which is what makes the correction meaningful.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np


def default_registry_path() -> Path:
    return Path(__file__).resolve().parents[2] / "docs" / "status" / "trials.jsonl"


def record_trial(params: dict, outer: dict, path: Path | None = None) -> int:
    """Append one trial to the registry; return its index."""
    path = Path(path) if path is not None else default_registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    trials = load_trials(path)
    index = len(trials)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"index": index, "params": params, "outer": outer},
                       sort_keys=True, default=float) + "\n"
        )
    return index


def load_trials(path: Path | None = None) -> list[dict]:
    """Every logged trial."""
    path = Path(path) if path is not None else default_registry_path()
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def count_prior_trials(path: Path | None = None) -> int:
    """Trials already on record, i.e. the multiple-testing budget spent so far."""
    return len(load_trials(path))


def pbo(outer_pnls: list[list[float]], n_splits: int = 8) -> float:
    """Combinatorially symmetric CV probability of backtest overfitting.

    ``outer_pnls[s]`` is the per-fold PnL of strategy ``s``. Each CSCV split
    picks the best in-sample strategy and measures how often it is the worst
    out-of-sample. A PBO near 0.5 means the selection carries no information; a
    PBO near 0 means the selection generalises.
    """
    n_strategies = len(outer_pnls)
    if n_strategies < 2:
        return 0.5
    n_blocks = len(outer_pnls[0])
    if n_blocks < 4:
        return 0.5
    block = n_blocks // n_splits
    if block < 1:
        return 0.5
    logits = []
    for combo in combinations(range(n_splits), n_splits // 2):
        in_blocks = list(combo)
        out_blocks = [b for b in range(n_splits) if b not in in_blocks]
        is_totals, oos_totals = [], []
        for s in range(n_strategies):
            arr = np.asarray(outer_pnls[s], dtype=float)
            is_totals.append(arr[: block * len(in_blocks)].sum())
            oos_totals.append(arr[block * len(in_blocks):].sum())
        best = int(np.argmax(is_totals))
        worst = int(np.argmin(oos_totals))
        if oos_totals[best] > 0 and oos_totals[worst] > 0:
            logits.append(np.log(oos_totals[best]) - np.log(oos_totals[worst]))
        else:
            logits.append(0.0)
    return float(np.mean(np.asarray(logits) < 0))


def deflated_sharpe(pnl_per_fold: list[float], n_trials: int) -> float:
    """Sharpe of a fold-PnL series, penalised for ``n_trials`` independent trials."""
    x = np.asarray(pnl_per_fold, dtype=float)
    if x.size < 2:
        return float("nan")
    sd = float(x.std(ddof=1))
    sr = float(x.mean() / (sd or 1e-12) * np.sqrt(x.size))
    if n_trials <= 1:
        return sr
    from scipy.stats import norm

    euler = 0.5772156649015329
    expected_max = float(norm.ppf(1.0 - 1.0 / n_trials) * (1.0 - euler))
    return sr - expected_max
