"""Pre-registered validation protocol: seeds, block bootstrap, PBO, deflated check.

Answers P0-1/P0-4 in ``docs/status/TOP_50_ROADBLOCKS.md``: the 14-fold walk-forward
total alone is upward-biased because it is the best of many attempts.  This runner
adds the evidence a promotion decision actually needs:

  * N seeds (model randomness only, identical data/folds) and paired deltas;
  * a stationary block bootstrap of the 14-day sum (median + 5% lower bound);
  * PBO via combinatorially symmetric cross-validation (CSCV, S=8 blocks);
  * a deflated check: observed total vs the expected maximum of N random trials;
  * an optional one-shot confirmation block trained strictly before the block.

It reuses the cached float32 matrix from ``tools/eval/wf_fast.py`` (same folds,
same feature set, same hyper-parameters) and never writes to the data tree.

    PYTHONPATH=src QAGGLE_DATA_ROOT=/path/to/data \
      python tools/eval/validation.py --days 14 --seeds 2 --margin 0.25

Outputs ``docs/status/VALIDATION_<UTC>.md`` (human table) and ``.json`` (numbers).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "eval"))

import wf_fast as W  # noqa: E402
from qaggle.metric import pnl_vectorized  # noqa: E402

LEVELS = (3.0, 5.0, 8.0)
BOOTSTRAP_SEED = 12345


# --------------------------------------------------------------- dataset paths
def _processed_dir() -> Path:
    """Resolve the processed-feature dir.

    ``wf_fast.proc_dir`` is rooted at the worktree, which usually has no ``data/``.
    The real cache lives in the main checkout, so fall back to
    ``$QAGGLE_DATA_ROOT/processed`` (the worktree rule: never symlink data).
    """
    own = W.proc_dir()
    if own.is_dir():
        return own
    env = os.environ.get("QAGGLE_DATA_ROOT")
    if env:
        alt = Path(env).expanduser().resolve() / "processed"
        if alt.is_dir():
            return alt
    return own


PROC_DIR = _processed_dir()


def _ensure_wf_paths() -> None:
    """Make ``wf_fast``'s module-level cache helpers point at PROC_DIR (parent + workers)."""
    global PROC_DIR
    PROC_DIR = _processed_dir()
    W.proc_dir = lambda: PROC_DIR  # type: ignore[assignment]


_ensure_wf_paths()


def _quiet_load_dataset() -> pl.DataFrame:
    _ensure_wf_paths()
    with contextlib.redirect_stdout(io.StringIO()):
        return W.load_dataset()


def _ordered_day_codes(df: pl.DataFrame) -> np.ndarray:
    """Chronological integer day codes from sorted ISO day strings.

    Deriving them explicitly keeps ``day_codes < d`` a real time split and avoids
    depending on Polars categorical physical-code assignment order.
    """
    days = df["day"].cast(pl.Utf8).to_numpy()
    _, inverse = np.unique(days, return_inverse=True)
    return inverse.astype(np.int64)


def _dataset_cache_path() -> Path:
    _ensure_wf_paths()
    files = list(PROC_DIR.glob("fast_dataset_*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no fast_dataset_*.parquet under {PROC_DIR}; run tools/eval/wf_fast.py first"
        )
    return max(files, key=lambda p: p.stat().st_mtime)


# --------------------------------------------------------------- models
def make_models(seed: int, threads: int):
    from lightgbm import LGBMClassifier, LGBMRegressor

    def cls():
        return LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=60,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=6.0,
            n_jobs=threads, verbose=-1, force_row_wise=True,
            random_state=seed, deterministic=True,
        )

    def reg():
        return LGBMRegressor(
            n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=120,
            reg_lambda=10.0, n_jobs=threads, verbose=-1, force_row_wise=True,
            random_state=seed, deterministic=True,
        )

    return cls, reg


def fit_predict(cls, reg, X: np.ndarray, y: np.ndarray, final: np.ndarray,
                Xp: np.ndarray, margin: float, quantile: float | None) -> np.ndarray:
    """Same cascade as ``wf_fast.fit_predict`` but with legal threshold handling.

    ``quantile`` (when set) takes the cut from the model's own TRAINING scores, never
    from the evaluation day, per the no-test-quantile rule.
    """
    miss_all = np.maximum(final - 1.3, -1.0)
    ev_cols: list[np.ndarray] = []
    train_cols: list[np.ndarray] = []
    want_train = quantile is not None
    for level in LEVELS:
        c = cls()
        c.fit(X, (y >= level).astype(int))
        p = c.predict_proba(Xp)[:, 1]
        mask = y < level
        r = reg()
        r.fit(X[mask], miss_all[mask])
        mp = np.clip(r.predict(Xp), -1.0, level - 1.3)
        ev_cols.append(p * (level - 1.3) + (1 - p) * mp)
        if want_train:
            pt = c.predict_proba(X)[:, 1]
            mpt = np.clip(r.predict(X), -1.0, level - 1.3)
            train_cols.append(pt * (level - 1.3) + (1 - pt) * mpt)
    ev = np.stack(ev_cols)
    best = ev.max(axis=0)
    pick = ev.argmax(axis=0)
    if want_train:
        train_best = np.stack(train_cols).max(axis=0)
        threshold = float(np.quantile(train_best, 1.0 - float(quantile)))
    else:
        threshold = float(margin)
    return np.where(best > threshold, np.array(LEVELS)[pick], 0.0)


# --------------------------------------------------------------- fold workers
def _fold_task(task):
    cache_path, day_code, margin, quantile, seed, threads = task
    df = pl.read_parquet(cache_path)
    _, X, y, final, _, is_test = W.design_matrix(df)
    day_codes = _ordered_day_codes(df)
    train_all = (~is_test) & np.isfinite(y)
    tr = train_all & (day_codes < day_code)
    ev = day_codes == day_code
    cls, reg = make_models(seed, threads)
    t0 = time.time()
    tp = fit_predict(cls, reg, X[tr], y[tr], final[tr], X[ev], margin, quantile)
    pnl = pnl_vectorized(tp, y[ev], final[ev])
    return {
        "seed": int(seed),
        "day_code": int(day_code),
        "takes": int((tp > 0).sum()),
        "sum_pnl": float(pnl.sum()),
        "fit_s": round(time.time() - t0, 2),
    }


def _confirm_task(task):
    """One fit on days before the block, scored on every block day."""
    cache_path, first_day, margin, quantile, seed, threads = task
    df = pl.read_parquet(cache_path)
    _, X, y, final, _, is_test = W.design_matrix(df)
    day_codes = _ordered_day_codes(df)
    train_all = (~is_test) & np.isfinite(y)
    tr = train_all & (day_codes < first_day)
    ev = day_codes >= first_day
    cls, reg = make_models(seed, threads)
    t0 = time.time()
    tp = fit_predict(cls, reg, X[tr], y[tr], final[tr], X[ev], margin, quantile)
    pnl = pnl_vectorized(tp, y[ev], final[ev])
    days = day_codes[ev]
    rows = {
        int(d): {"sum_pnl": float(pnl[days == d].sum()),
                 "takes": int((tp[days == d] > 0).sum())}
        for d in np.unique(days)
    }
    return {"seed": int(seed), "days": rows, "fit_s": round(time.time() - t0, 2)}


# --------------------------------------------------------------- statistics
def stationary_bootstrap_sum(daily, block: int = 1, n_resamples: int = 2000,
                             seed: int = BOOTSTRAP_SEED) -> dict:
    """Stationary bootstrap (Polson-Romano) of the sum of a daily PnL series.

    ``block=1`` yields i.i.d. day resampling (geometric block length with p=1).
    """
    x = np.asarray(daily, dtype=np.float64)
    t = int(x.size)
    if t == 0:
        return {"median": 0.0, "lcb": 0.0, "mean": 0.0, "sd": 0.0,
                "p_nonpositive": 1.0, "n_resamples": int(n_resamples), "block": int(block)}
    rng = np.random.default_rng(seed)
    p_new = 1.0 / max(1, int(block))
    sums = np.empty(int(n_resamples), dtype=np.float64)
    for r in range(int(n_resamples)):
        idx = int(rng.integers(0, t))
        total = 0.0
        for step in range(t):
            if step > 0:
                if rng.random() < p_new:
                    idx = int(rng.integers(0, t))
                else:
                    idx = (idx + 1) % t
            total += x[idx]
        sums[r] = total
    return {
        "median": float(np.median(sums)),
        "lcb": float(np.quantile(sums, 0.05)),
        "mean": float(sums.mean()),
        "sd": float(sums.std(ddof=1)) if t > 1 else 0.0,
        "p_nonpositive": float((sums <= 0).mean()),
        "n_resamples": int(n_resamples),
        "block": int(block),
    }


def pbo_cscv(perf, s_blocks: int = 8) -> dict:
    """Probability of backtest overfitting via CSCV (Bailey et al.).

    ``perf`` is (trials x days) PnL.  Days are split into ``s_blocks`` contiguous
    blocks; every combination of half the blocks is in-sample, the rest out-of-sample.
    The IS winner's OOS rank gives the logit; PBO = P(logit <= 0).
    """
    perf = np.asarray(perf, dtype=np.float64)
    n_trials, n_days = perf.shape
    if n_trials < 2 or n_days < 2:
        return {"pbo": None, "n_trials": int(n_trials), "n_days": int(n_days),
                "s_blocks": 0, "n_combinations": 0, "median_logit": None}
    s = min(int(s_blocks), n_days)
    if s % 2:
        s -= 1
    if s < 2:
        return {"pbo": None, "n_trials": int(n_trials), "n_days": int(n_days),
                "s_blocks": s, "n_combinations": 0, "median_logit": None}
    blocks = list(np.array_split(np.arange(n_days), s))
    combos = list(itertools.combinations(range(s), s // 2))
    logits = np.empty(len(combos), dtype=np.float64)
    for k, combo in enumerate(combos):
        oos = [i for i in range(s) if i not in combo]
        is_cols = np.concatenate([blocks[i] for i in combo])
        oos_cols = np.concatenate([blocks[i] for i in oos])
        is_perf = perf[:, is_cols].mean(axis=1)
        oos_perf = perf[:, oos_cols].mean(axis=1)
        winner = int(np.argmax(is_perf))
        rank = int((oos_perf < oos_perf[winner]).sum()) + 1  # 1 = worst, n = best
        omega = rank / (n_trials + 1)
        logits[k] = math.log(omega / (1.0 - omega))
    return {
        "pbo": float((logits <= 0).mean()),
        "n_trials": int(n_trials),
        "n_days": int(n_days),
        "s_blocks": int(s),
        "n_combinations": int(len(combos)),
        "median_logit": float(np.median(logits)),
    }


def deflated_check(daily, seed: int = BOOTSTRAP_SEED, n_sims: int = 20000) -> dict:
    """Observed seed-mean total vs the expected maximum of N zero-mean trials.

    Null: daily PnL is drawn from the observed centered day distribution.  The
    expected maximum over ``n_trials`` independent trials is estimated by a fixed-seed
    simulation, so the verdict is deterministic.
    """
    x = np.asarray(daily, dtype=np.float64)
    n_trials, n_days = x.shape
    totals = x.sum(axis=1)
    observed = float(totals.mean())
    grand = float(x.mean())
    centered = x - grand
    sd_day = float(centered.std(ddof=0))
    sd_total = sd_day * math.sqrt(n_days)
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal((int(n_sims), int(n_trials)))
    expected_max_z = float(draws.max(axis=1).mean())
    expected_max_total = sd_total * expected_max_z
    z_observed = observed / sd_total if sd_total > 0 else 0.0
    return {
        "observed_total": observed,
        "expected_max_total": expected_max_total,
        "expected_max_z": expected_max_z,
        "z_observed": z_observed,
        "sd_daily": sd_day,
        "n_trials": int(n_trials),
        "deflated_ok": bool(n_trials >= 2 and observed > expected_max_total),
    }


def paired_deltas(daily) -> list[dict]:
    """Paired per-fold deltas of each seed against seed 0 (same fold, same data)."""
    x = np.asarray(daily, dtype=np.float64)
    if x.shape[0] < 2:
        return []
    ref = x[0]
    out = []
    for i in range(1, x.shape[0]):
        d = x[i] - ref
        sd = float(d.std(ddof=1)) if d.size > 1 else 0.0
        mean = float(d.mean())
        t_stat = mean / (sd / math.sqrt(d.size)) if sd > 0 else 0.0
        out.append({
            "seed": i,
            "mean_delta": mean,
            "std_delta": sd,
            "t_stat": float(t_stat),
            "folds_won": int((d > 0).sum()),
            "folds": int(d.size),
            "per_fold": [float(v) for v in d],
        })
    return out


def seed_summary(daily) -> dict:
    x = np.asarray(daily, dtype=np.float64)
    totals = x.sum(axis=1)
    return {
        "per_seed_total": [float(v) for v in totals],
        "total_mean": float(totals.mean()),
        "total_std": float(totals.std(ddof=1)) if totals.size > 1 else 0.0,
        "min_total": float(totals.min()),
        "max_total": float(totals.max()),
        "positive_seeds": int((totals > 0).sum()),
        "n_seeds": int(totals.size),
    }


# --------------------------------------------------------------- orchestration
def run_walk_forward(cache_path: Path, eval_days: list[int], seeds: list[int],
                     margin: float, quantile: float | None, workers: int) -> list[dict]:
    threads = max(1, (os.cpu_count() or 4) // max(1, workers))
    tasks = [
        (str(cache_path), int(day), margin, quantile, int(seed), threads)
        for seed in seeds
        for day in eval_days
    ]
    if workers <= 1:
        return [_fold_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_fold_task, tasks))


def run_confirmation(cache_path: Path, confirm_days: list[int], seeds: list[int],
                     margin: float, quantile: float | None, workers: int) -> list[dict]:
    threads = max(1, (os.cpu_count() or 4) // max(1, workers))
    first = int(min(confirm_days))
    tasks = [(str(cache_path), first, margin, quantile, int(seed), threads) for seed in seeds]
    if workers <= 1:
        return [_confirm_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_confirm_task, tasks))


def _fmt(value, nd: int = 2) -> str:
    return "n/a" if value is None else f"{value:+.{nd}f}"


def write_report(path_md: Path, path_json: Path, payload: dict) -> None:
    cfg = payload["config"]
    seed = payload["seed_summary"]
    boot = payload["bootstrap"]
    pbo = payload["pbo"]
    dfl = payload["deflated"]
    confirm = payload.get("confirmation")

    lines = [
        f"# Validation report — {payload['generated_at']}",
        "",
        "Pre-registered protocol from `docs/status/TOP_50_ROADBLOCKS.md` P0-1/P0-4. "
        "Same folds and features as `tools/eval/wf_fast.py`; model seeds are the only "
        "source of variation.",
        "",
        "## Configuration",
        "",
        f"- folds (days): **{cfg['days']}**",
        f"- seeds: {cfg['seeds']} `{payload['seeds']}`",
        f"- margin: {cfg['margin']} | quantile: {cfg['quantile']} "
        f"({payload['threshold_source']})",
        f"- confirm-days: {cfg['confirm_days']}",
        f"- dataset: {payload['dataset']['rows']} rows, "
        f"{payload['dataset']['features']} features, cache `{payload['dataset']['cache']}`",
        f"- wall time: {payload['wall_s']:.1f}s (workers={cfg['workers']})",
        "",
        "## Per-seed totals",
        "",
        "| seed | total PnL | takes |",
        "|---:|---:|---:|",
    ]
    for i, s in enumerate(payload["seeds"]):
        lines.append(f"| {s} | {seed['per_seed_total'][i]:+.2f} | "
                     f"{payload['per_seed_takes'][i]} |")

    lines += [
        "",
        "## Seed spread",
        "",
        f"- mean: **{seed['total_mean']:+.2f}**",
        f"- std (ddof=1): {seed['total_std']:.2f}",
        f"- min / max: {seed['min_total']:+.2f} / {seed['max_total']:+.2f}",
        f"- positive seeds: **{seed['positive_seeds']}/{seed['n_seeds']}**",
        "",
        "## Paired per-fold deltas (each seed vs seed 0)",
        "",
    ]
    if payload["paired"]:
        lines += ["| seed | mean delta | std delta | t | folds won |",
                  "|---:|---:|---:|---:|---:|"]
        for row in payload["paired"]:
            lines.append(
                f"| {row['seed']} | {row['mean_delta']:+.3f} | {row['std_delta']:.3f} | "
                f"{row['t_stat']:+.2f} | {row['folds_won']}/{row['folds']} |"
            )
    else:
        lines.append("Single seed — no paired comparison.")

    lines += [
        "",
        "## Per-fold PnL",
        "",
        "| day | " + " | ".join(f"seed {s}" for s in payload["seeds"]) + " | mean |",
        "|---|" + "---:|" * len(payload["seeds"]) + "---:|",
    ]
    for k, day in enumerate(payload["folds"]["days"]):
        vals = [payload["daily"][i][k] for i in range(len(payload["seeds"]))]
        lines.append(f"| {day} | " + " | ".join(f"{v:+.2f}" for v in vals) +
                     f" | {sum(vals) / len(vals):+.2f} |")
    lines.append(f"| **total** | " +
                 " | ".join(f"**{v:+.2f}**" for v in seed["per_seed_total"]) +
                 f" | **{seed['total_mean']:+.2f}** |")

    lines += [
        "",
        f"## Stationary block bootstrap (block={boot['block']} day, "
        f"{boot['n_resamples']} resamples)",
        "",
        f"- median 14-day sum: **{boot['median']:+.2f}**",
        f"- 5% lower confidence bound: **{boot['lcb']:+.2f}**",
        f"- mean / sd: {boot['mean']:+.2f} / {boot['sd']:.2f}",
        f"- P(sum <= 0): {boot['p_nonpositive']:.3f}",
        f"- source series: seed-mean daily PnL, fixed RNG seed {BOOTSTRAP_SEED}",
        "",
        "## PBO (CSCV)",
        "",
    ]
    if pbo["pbo"] is None:
        lines.append("PBO undefined: need at least 2 trials/seeds and 2 days.")
    else:
        lines += [
            f"- **PBO = {pbo['pbo']:.3f}** (promotion gate: < 0.20)",
            f"- trials (seeds): {pbo['n_trials']} | days: {pbo['n_days']} | "
            f"S = {pbo['s_blocks']} blocks | combinations: {pbo['n_combinations']}",
            f"- median logit: {pbo['median_logit']:+.3f}",
        ]

    lines += [
        "",
        "## Deflated check",
        "",
        f"- observed seed-mean total: **{dfl['observed_total']:+.2f}**",
        f"- expected max of N={dfl['n_trials']} zero-mean trials: "
        f"**{dfl['expected_max_total']:+.2f}** "
        f"(E[max z]={dfl['expected_max_z']:.3f}, sd_daily={dfl['sd_daily']:.2f})",
        f"- observed z: {dfl['z_observed']:+.2f}",
        f"- **deflated_ok: {'true' if dfl['deflated_ok'] else 'false'}**",
        "",
    ]

    if confirm:
        lines += [
            f"## Confirmation block (last {len(confirm['days'])} days)",
            "",
            f"Trained on days < {confirm['first_day']} only, then scored once on "
            f"{confirm['days'][0]} … {confirm['days'][-1]}. Not a new selection fold.",
            "",
            "| seed | total | " + " | ".join(confirm["days"]) + " |",
            "|---:|---:|" + "---:|" * len(confirm["days"]),
        ]
        for row in confirm["per_seed"]:
            cells = " | ".join(f"{row['daily'][d]:+.2f}" for d in confirm["days"])
            lines.append(f"| {row['seed']} | {row['total']:+.2f} | {cells} |")
        lines += [
            "",
            f"- seed mean: **{confirm['total_mean']:+.2f}** "
            f"(std {confirm['total_std']:.2f})",
            f"- positive seeds: {confirm['positive_seeds']}/{len(confirm['per_seed'])}",
            "",
        ]

    pbo_value = "n/a" if pbo["pbo"] is None else f"{pbo['pbo']:.3f}"
    pbo_pass = "n/a" if pbo["pbo"] is None else ("yes" if pbo["pbo"] < 0.20 else "no")
    lines += [
        "## Verdict inputs (not a promotion)",
        "",
        "| gate | value | pass |",
        "|---|---|---|",
        f"| out-of-fold total positive | {seed['total_mean']:+.2f} | "
        f"{'yes' if seed['total_mean'] > 0 else 'no'} |",
        f"| bootstrap median positive | {boot['median']:+.2f} | "
        f"{'yes' if boot['median'] > 0 else 'no'} |",
        f"| bootstrap LCB positive | {boot['lcb']:+.2f} | "
        f"{'yes' if boot['lcb'] > 0 else 'no'} |",
        f"| seeds positive >= 8 of 10 (scaled) | {seed['positive_seeds']}/{seed['n_seeds']} | "
        f"{'yes' if seed['positive_seeds'] * 10 >= 8 * seed['n_seeds'] else 'no'} |",
        f"| PBO < 0.20 | {pbo_value} | {pbo_pass} |",
        f"| deflated check | {'true' if dfl['deflated_ok'] else 'false'} | "
        f"{'yes' if dfl['deflated_ok'] else 'no'} |",
        "",
        "A pass here is necessary, not sufficient: leakage audit, calibration, "
        "clean-room notebook and the frozen submission gates are still required.",
        "",
    ]

    path_md.write_text("\n".join(lines), encoding="utf-8")
    path_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def build_payload(days: int, seeds_n: int, margin: float, quantile: float | None,
                  confirm_days: int, workers: int, no_confirm: bool) -> dict:
    t0 = time.time()
    df = _quiet_load_dataset()
    feats, X, y, final, _, is_test = W.design_matrix(df)
    unique_days, day_codes = np.unique(df["day"].cast(pl.Utf8).to_numpy(), return_inverse=True)
    day_codes = day_codes.astype(np.int64)
    day_of = {int(i): str(d) for i, d in enumerate(unique_days)}

    train_all = (~is_test) & np.isfinite(y)
    uniq = np.unique(day_codes[train_all])
    eval_days = [int(d) for d in uniq[-days:] if int((uniq < d).sum()) >= 5]
    if not eval_days:
        raise SystemExit("no eval days with at least 5 prior training days")

    cache_path = _dataset_cache_path()
    seeds = list(range(int(seeds_n)))
    rows = run_walk_forward(cache_path, eval_days, seeds, margin, quantile, workers)

    n_days = len(eval_days)
    daily = np.zeros((len(seeds), n_days), dtype=np.float64)
    takes = np.zeros((len(seeds), n_days), dtype=np.int64)
    fit_s = np.zeros((len(seeds), n_days), dtype=np.float64)
    day_index = {d: k for k, d in enumerate(eval_days)}
    for row in rows:
        i = seeds.index(int(row["seed"]))
        k = day_index[int(row["day_code"])]
        daily[i, k] = row["sum_pnl"]
        takes[i, k] = row["takes"]
        fit_s[i, k] = row["fit_s"]

    mean_daily = daily.mean(axis=0)
    summary = seed_summary(daily)
    boot = stationary_bootstrap_sum(mean_daily, block=1, n_resamples=2000)
    pbo = pbo_cscv(daily, s_blocks=8)
    dfl = deflated_check(daily)

    confirm_payload = None
    if confirm_days and confirm_days > 0 and not no_confirm:
        block = eval_days[-min(int(confirm_days), len(eval_days)):]
        cres = run_confirmation(cache_path, block, seeds, margin, quantile, workers)
        block_days = [day_of.get(d, str(d)) for d in block]
        per_seed = []
        for row in sorted(cres, key=lambda r: r["seed"]):
            dl = {day_of.get(int(d), str(d)): row["days"][int(d)]["sum_pnl"]
                  for d in block if int(d) in row["days"]}
            per_seed.append({
                "seed": int(row["seed"]),
                "total": float(sum(dl.values())),
                "daily": {k: float(v) for k, v in dl.items()},
                "fit_s": row["fit_s"],
            })
        ct = np.array([r["total"] for r in per_seed], dtype=np.float64)
        confirm_payload = {
            "first_day": day_of.get(int(min(block)), str(min(block))),
            "days": block_days,
            "per_seed": per_seed,
            "total_mean": float(ct.mean()),
            "total_std": float(ct.std(ddof=1)) if ct.size > 1 else 0.0,
            "positive_seeds": int((ct > 0).sum()),
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "days": int(days), "seeds": int(seeds_n), "margin": float(margin),
            "quantile": quantile, "confirm_days": int(confirm_days),
            "workers": int(workers),
        },
        "folds": {
            "days": [day_of.get(d, str(d)) for d in eval_days],
            "day_codes": eval_days,
        },
        "dataset": {
            "rows": int(df.height),
            "features": int(len(feats)),
            "cache": cache_path.name,
        },
        "threshold_source": ("train_in_sample_quantile" if quantile is not None
                             else "absolute_margin"),
        "seeds": seeds,
        "daily": [[float(v) for v in row] for row in daily],
        "takes": [[int(v) for v in row] for row in takes],
        "per_seed_takes": [int(v) for v in takes.sum(axis=1)],
        "fit_seconds": [[float(v) for v in row] for row in fit_s],
        "seed_summary": summary,
        "paired": paired_deltas(daily),
        "bootstrap": boot,
        "pbo": pbo,
        "deflated": dfl,
        "confirmation": confirm_payload,
        "wall_s": round(time.time() - t0, 1),
    }
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--quantile", type=float, default=None,
                    help="training-score quantile cut (None = use --margin)")
    ap.add_argument("--confirm-days", type=int, default=5)
    ap.add_argument("--no-confirm", action="store_true")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument("--out-dir", type=Path, default=REPO / "docs" / "status")
    args = ap.parse_args(argv)

    if args.seeds < 1:
        raise SystemExit("--seeds must be >= 1")
    if args.quantile is not None and not (0 < args.quantile < 1):
        raise SystemExit("--quantile must be in (0, 1)")

    payload = build_payload(args.days, args.seeds, args.margin, args.quantile,
                            args.confirm_days, args.workers, args.no_confirm)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    md = out_dir / f"VALIDATION_{stamp}.md"
    js = out_dir / f"VALIDATION_{stamp}.json"
    write_report(md, js, payload)

    s = payload["seed_summary"]
    b = payload["bootstrap"]
    p = payload["pbo"]
    d = payload["deflated"]
    print(f"VALIDATION days={args.days} seeds={args.seeds} margin={args.margin} "
          f"quantile={args.quantile}")
    print(f"TOTAL mean {s['total_mean']:+.2f} sd {s['total_std']:.2f} | "
          f"positive seeds {s['positive_seeds']}/{s['n_seeds']} | "
          f"min/max {s['min_total']:+.2f}/{s['max_total']:+.2f}")
    print(f"BOOTSTRAP median {b['median']:+.2f} | LCB5 {b['lcb']:+.2f} | "
          f"P(sum<=0) {b['p_nonpositive']:.3f}")
    pbo_txt = "n/a" if p["pbo"] is None else f"{p['pbo']:.3f}"
    print(f"PBO {pbo_txt} | trials {p['n_trials']} S={p['s_blocks']}")
    print(f"DEFLATED observed {d['observed_total']:+.2f} vs expected_max "
          f"{d['expected_max_total']:+.2f} -> ok={d['deflated_ok']}")
    if payload["confirmation"]:
        c = payload["confirmation"]
        print(f"CONFIRM {len(c['days'])}d mean {c['total_mean']:+.2f} "
              f"sd {c['total_std']:.2f} | positive seeds "
              f"{c['positive_seeds']}/{len(c['per_seed'])}")
    print(f"WROTE {md}")
    print(f"WROTE {js}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
