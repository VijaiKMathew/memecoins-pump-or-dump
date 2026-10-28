"""Self-contained Kaggle championship pipeline for memecoins-pump-or-dump.

Complies with the binding competition rules:
- Trains from scratch inside the run (no pre-trained weights or external data).
- CPU only (4 threads by default), small daily runtime and modest RAM.
- Enforces a 1h outcome resolution window + 2h day-boundary embargo.
- Enforces one-token-one-decision (batch invariance is asserted before writing).
- Always leaves an atomic ``submission.csv`` behind, matching
  ``sample_submission.csv`` exactly; any failure degrades to all ``tp = 0``.

The script is deliberately standalone (only numpy/pandas/lightgbm/pyarrow) so
it can be pasted into a single Kaggle notebook cell or run locally:

    python notebooks/pipelines/submission_pipeline.py --dry-run --max-days 2 --out scratch/submission_pipeline_dry.csv

Data location resolution order (first directory containing train.csv,
test.csv and sample_submission.csv wins):
1. ``$QAGGLE_DATA_ROOT`` (the directory itself or its ``competition/`` child)
2. ``/kaggle/input/competitions/memecoins-pump-or-dump``
3. ``/kaggle/input/memecoins-pump-or-dump``
4. ``<repo>/data/competition`` and ``./data/competition``
5. a recursive search under ``/kaggle/input``

Tape layout is discovered dynamically: flat
``day_YYYY-MM-DD_<kind>_all_swaps.parquet`` and partitioned
``trades/day=YYYY-MM-DD/<kind>_all_swaps.parquet`` are both supported.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import re
import sys
import time
import traceback
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_env_var, "4")

import numpy as np
import pandas as pd

WSOL = "So11111111111111111111111111111111111111112"
FEE = 0.3
LOSS_FLOOR = -1.0
WIN_LAG_S = 3600
DAY_EMBARGO_S = 7200
DAY_S = 86400
TARGET_TP = 5.0
KILL_BARRIER = 1.5
HOLD_CAL_DAYS = 5
SEEDS = (0, 1, 2, 3, 4)

LGB_BASE = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    verbose=-1,
    n_jobs=4,
)
LGB_DRY = dict(LGB_BASE, n_estimators=120, num_leaves=15, min_child_samples=20)

REP_FEATURES = ["w_known", "w_hit_max", "w_hit_mean", "w_hit_top3", "w_elite_n", "w_elite_share"]
LABEL_COLUMNS = {"mint", "mt", "max_x", "final_x", "finalx", "day"}
NON_FEATURE_COLUMNS = LABEL_COLUMNS | {"created_ts", "migration_mt"}

CURVE_COLS = ["failed", "mint", "ts_rel", "direction", "sol", "new_price", "wallet", "signing_wallet"]
AMM_COLS = ["mint", "ts_rel", "direction", "sol", "new_price", "signing_wallet", "wallet"]


# ---------------------------------------------------------------------------
# Path resolution and submission writing
# ---------------------------------------------------------------------------
def _is_data_dir(path: Path) -> bool:
    return all((path / name).is_file() for name in ("train.csv", "test.csv", "sample_submission.csv"))


def resolve_data_dir() -> Path:
    """Locate the competition directory without assuming a fixed mount layout."""
    override = os.environ.get("QAGGLE_DATA_ROOT")
    if override:
        base = Path(override).expanduser()
        for candidate in (base, base / "competition"):
            if _is_data_dir(candidate):
                return candidate.resolve()

    candidates = [
        Path("/kaggle/input/competitions/memecoins-pump-or-dump"),
        Path("/kaggle/input/memecoins-pump-or-dump"),
        Path(__file__).resolve().parents[1] / "data" / "competition",
        Path("data/competition"),
        Path("../data/competition"),
    ]
    for path in candidates:
        if _is_data_dir(path):
            return path.resolve()

    if Path("/kaggle/input").exists():
        for hit in Path("/kaggle/input").rglob("train.csv"):
            if _is_data_dir(hit.parent):
                return hit.parent.resolve()
    raise FileNotFoundError("Could not locate the competition data directory.")


def resolve_output_path() -> Path:
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/submission.csv")
    return Path("scratch") / "submission.csv"


def read_sample_mints(sample_path: Path) -> list[str]:
    with sample_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["mint", "tp"]:
            raise ValueError(f"Unexpected sample_submission header: {reader.fieldnames}")
        return [row["mint"] for row in reader]


def _format_tp(value: float) -> str:
    if value == 0.0:
        return "0"
    return f"{value:g}"


def write_atomic_submission(sample_mints: list[str], tp_map: dict[str, float], out_path: Path) -> int:
    """Write ``mint,tp`` atomically in sample order, sanitising every value."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["mint,tp"]
    non_zero = 0
    for mint in sample_mints:
        value = float(tp_map.get(mint, 0.0))
        if not np.isfinite(value) or value < 3.0 or value > 100.0:
            value = 0.0
        non_zero += int(value != 0.0)
        lines.append(f"{mint},{_format_tp(value)}")
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return non_zero


# ---------------------------------------------------------------------------
# Data discovery and loading
# ---------------------------------------------------------------------------
def _parquet_rows(path: Path) -> int:
    try:
        import pyarrow.parquet as pq

        return pq.ParquetFile(path).metadata.num_rows
    except Exception:
        return 0


def discover_tape_days(data_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return sorted ``(day, curve_path, amm_path)`` triples for usable tape days."""
    curve_map: dict[str, Path] = {}
    amm_map: dict[str, Path] = {}
    day_re = re.compile(r"day[=_-](\d{4}-\d{2}-\d{2})")
    for path in data_dir.rglob("*.parquet"):
        match = day_re.search(str(path))
        if not match:
            continue
        day = match.group(1)
        name = path.name.lower()
        if "pumpswap" in name:
            amm_map[day] = path
        elif "pumpfun" in name:
            curve_map[day] = path
    days = sorted(set(curve_map) & set(amm_map))
    usable = []
    for day in days:
        curve_path, amm_path = curve_map[day], amm_map[day]
        if _parquet_rows(curve_path) > 0 and _parquet_rows(amm_path) > 0:
            usable.append((day, curve_path, amm_path))
    return usable


def _read_tape(path: Path, wanted: list[str]) -> pd.DataFrame:
    import pyarrow.parquet as pq

    available = set(pq.ParquetFile(path).schema_arrow.names)
    columns = [c for c in wanted if c in available]
    if "mint" not in columns:
        raise ValueError(f"Tape file has no mint column: {path}")
    frame = pd.read_parquet(path, columns=columns)
    if "wallet" not in frame.columns and "signing_wallet" in frame.columns:
        frame = frame.rename(columns={"signing_wallet": "wallet"})
    return frame


def load_labels(data_dir: Path) -> pd.DataFrame:
    frames = []
    for name in ("train_archive.csv", "train.csv"):
        path = data_dir / name
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        frame = frame.rename(columns={"finalx": "final_x"})
        keep = [c for c in ("mint", "mt", "max_x", "final_x") if c in frame.columns]
        if not {"mint", "mt", "max_x", "final_x"}.issubset(keep):
            continue
        frames.append(frame[keep])
    if not frames:
        raise FileNotFoundError("Neither train_archive.csv nor train.csv is usable.")
    labels = pd.concat(frames, ignore_index=True)
    labels["mint"] = labels["mint"].astype(str)
    labels = labels.drop_duplicates("mint", keep="last")
    labels["mt"] = pd.to_numeric(labels["mt"], errors="coerce")
    labels = labels.dropna(subset=["mt"])
    labels["mt"] = labels["mt"].astype("int64")
    return labels.sort_values("mt", kind="stable").reset_index(drop=True)


def load_test(data_dir: Path) -> pd.DataFrame:
    test = pd.read_csv(data_dir / "test.csv")
    test["mint"] = test["mint"].astype(str)
    test["mt"] = pd.to_numeric(test["mt"], errors="coerce").astype("int64")
    return test.sort_values("mt", kind="stable").reset_index(drop=True)


def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    if column in frame.columns:
        return pd.to_numeric(frame[column], errors="coerce").astype("float64")
    return pd.Series(np.nan, index=frame.index, dtype="float64")


def _is_buy(frame: pd.DataFrame) -> pd.Series:
    if "direction" not in frame.columns:
        return pd.Series(False, index=frame.index)
    return frame["direction"].astype(str).str.upper().str.startswith("B")


def tape_features(curve: pd.DataFrame, amm: pd.DataFrame) -> pd.DataFrame:
    """First-60s curve + AMM features for every mint seen on one tape day."""
    index = pd.Index(sorted(set(curve["mint"].unique()) | set(amm["mint"].unique())), dtype=object)
    features = pd.DataFrame(index=index)
    if len(index) == 0:
        return features.reset_index().rename(columns={"index": "mint"})

    for frame in (curve, amm):
        frame["_buy"] = _is_buy(frame)
        frame["_sol"] = _num(frame, "sol")
        frame["_price"] = _num(frame, "new_price")
        frame["_ts_rel"] = _num(frame, "ts_rel")

    if len(amm):
        grouped = amm.groupby("mint", sort=False)
        features["amm_n"] = grouped.size()
        features["amm_sol"] = grouped["_sol"].sum()
        features["amm_uw"] = grouped["wallet"].nunique() if "wallet" in amm.columns else np.nan
        features["trades_per_wallet"] = features["amm_n"] / features["amm_uw"].replace(0, np.nan)
        if "wallet" in amm.columns:
            wallet_sol = amm.groupby(["mint", "wallet"], sort=False)["_sol"].sum()
            features["amm_top1"] = wallet_sol.groupby("mint").max() / wallet_sol.groupby("mint").sum().replace(0, np.nan)
        late = amm[amm["_ts_rel"] >= 45]
        early = amm[amm["_ts_rel"] < 15]
        features["late_sol"] = late.groupby("mint")["_sol"].sum()
        features["late_over_early"] = features["late_sol"] / early.groupby("mint")["_sol"].sum().replace(0, np.nan)
        late_sol = features["late_sol"].replace(0, np.nan)
        features["late_buyshare"] = late[late["_buy"]].groupby("mint")["_sol"].sum() / late_sol
        tail = amm[amm["_ts_rel"] > 30]
        features["tail_buyshare"] = tail[tail["_buy"]].groupby("mint")["_sol"].sum() / tail.groupby("mint")["_sol"].sum().replace(0, np.nan)
        if "wallet" in amm.columns:
            seen = early.groupby("mint")["wallet"].apply(set)
            late_wallets = late.groupby("mint")["wallet"].apply(set)
            features["fresh_wallets"] = pd.Series(
                {mint: len(wallets - seen.get(mint, set())) for mint, wallets in late_wallets.items()}
            )
            buyers = amm[(amm["_ts_rel"] <= 15) & amm["_buy"]].groupby("mint")["wallet"].apply(set)
            sellers = amm[~amm["_buy"]].groupby("mint")["wallet"].apply(set)
            features["flip_rate"] = pd.Series(
                {mint: len(w - sellers.get(mint, set())) / max(len(w), 1) for mint, w in buyers.items()}
            )
        buys = amm[amm["_buy"]]
        features["buy_max"] = buys.groupby("mint")["_sol"].max()
        features["whale_buys"] = buys[buys["_sol"] >= 5].groupby("mint").size()
        features["p_first"] = grouped["_price"].first()
        features["p_last"] = grouped["_price"].last()
        features["p_max"] = grouped["_price"].max()
        features["ret60"] = features["p_last"] / features["p_first"].replace(0, np.nan)
        features["runup"] = features["p_max"] / features["p_first"].replace(0, np.nan)
        features["at_high"] = features["p_last"] / features["p_max"].replace(0, np.nan)
        features["vol"] = amm.assign(lp=np.log(amm["_price"].replace(0, np.nan))).groupby("mint")["lp"].std()
        priced = amm[amm["_price"] > 0].copy()
        priced["dlp"] = priced.groupby("mint")["_price"].transform(lambda s: np.log(s).diff())
        priced["signed"] = np.where(priced["_buy"], priced["_sol"], -priced["_sol"])
        priced = priced.dropna(subset=["dlp"])
        signed_sum = (priced["signed"] * priced["dlp"]).groupby(priced["mint"]).sum()
        signed_sq = (priced["signed"] ** 2).groupby(priced["mint"]).sum().replace(0, np.nan)
        features["impact_per_sol"] = signed_sum / signed_sq

    if len(curve):
        failed = _num(curve, "failed").fillna(0)
        ok = curve[failed == 0]
        features["curve_n"] = curve.groupby("mint").size()
        features["curve_sol"] = ok.groupby("mint")["_sol"].sum()
        features["curve_uw"] = ok.groupby("mint")["wallet"].nunique() if "wallet" in curve.columns else np.nan
        features["curve_dur"] = -ok.groupby("mint")["_ts_rel"].first()
        features["curve_failed"] = curve[failed != 0].groupby("mint").size()
        if "p_first" in features.columns:
            features["migration_pop"] = features["p_first"] / ok.groupby("mint")["_price"].last().replace(0, np.nan)

    for column in ("curve_failed", "curve_n", "whale_buys"):
        if column in features.columns:
            features[column] = features[column].fillna(0)
    return features.reset_index().rename(columns={"index": "mint"})


def build_tape(tape_days: list[tuple[str, Path, Path]], keep_mints: set[str]):
    """Scan tape day by day, returning feature rows and first-60s wallet edges."""
    feature_frames: list[pd.DataFrame] = []
    edge_frames: list[pd.DataFrame] = []
    started = time.time()
    for position, (day, curve_path, amm_path) in enumerate(tape_days, 1):
        curve = _read_tape(curve_path, CURVE_COLS)
        amm = _read_tape(amm_path, AMM_COLS)
        curve = curve[curve["mint"].astype(str).isin(keep_mints)].copy()
        amm = amm[amm["mint"].astype(str).isin(keep_mints)].copy()
        curve["mint"] = curve["mint"].astype(str)
        amm["mint"] = amm["mint"].astype(str)

        if len(amm):
            amm["_buy"] = _is_buy(amm)
            amm["_ts_rel"] = _num(amm, "ts_rel")
            amm["_sol"] = _num(amm, "sol")
            if "wallet" not in amm.columns:
                amm["wallet"] = ""
            buys = amm[amm["_buy"] & (amm["_ts_rel"] <= 60)]
            edge_frames.append(
                buys.groupby(["mint", "wallet"], as_index=False)["_sol"].sum().rename(columns={"_sol": "sol"})
            )
        if len(curve) or len(amm):
            frame = tape_features(curve, amm)
            frame["tape_day"] = day
            feature_frames.append(frame)

        del curve, amm
        gc.collect()
        if position % 5 == 0 or position == len(tape_days):
            print(f"  tape {position}/{len(tape_days)} days ({time.time() - started:.0f}s)", flush=True)

    if not feature_frames:
        raise RuntimeError("No tape feature rows were built.")
    tape = pd.concat(feature_frames, ignore_index=True)
    tape = tape.drop_duplicates("mint", keep="first").drop(columns=["tape_day"])
    if edge_frames:
        edges = pd.concat(edge_frames, ignore_index=True)
        edges = edges.groupby(["mint", "wallet"], as_index=False)["sol"].sum()
    else:
        edges = pd.DataFrame({"mint": pd.Series(dtype=str), "wallet": pd.Series(dtype=str), "sol": pd.Series(dtype="float64")})
    print(f"  tape features: {len(tape):,} mints, {len(edges):,} wallet edges", flush=True)
    return tape, edges


def build_launch_features(data_dir: Path) -> pd.DataFrame:
    path = data_dir / "pumpfun_token_creation.csv"
    if not path.is_file():
        return pd.DataFrame({"mint": pd.Series(dtype=str), "created_ts": pd.Series(dtype="float64")})
    creation = pd.read_csv(path).drop_duplicates("mint")
    name = creation["name"].fillna("").astype(str) if "name" in creation.columns else pd.Series("", index=creation.index)
    symbol = creation["symbol"].fillna("").astype(str) if "symbol" in creation.columns else pd.Series("", index=creation.index)
    bundle = creation["bundle_structure"].fillna("").astype(str) if "bundle_structure" in creation.columns else pd.Series("", index=creation.index)

    features = pd.DataFrame({"mint": creation["mint"].astype(str)})
    features["name_len"] = name.str.len().values
    features["symbol_len"] = symbol.str.len().values
    features["name_upper"] = [sum(ch.isupper() for ch in text) / max(len(text), 1) for text in name]
    features["name_eq_symbol"] = (name.str.lower().str[:4] == symbol.str.lower().str[:4]).astype(np.int8).values
    features["bs_ops"] = bundle.str.split().str.len().fillna(0).values
    features["bs_len"] = bundle.str.len().values
    features["bs_buys"] = [len(re.findall(r"\dB\d", text)) for text in bundle]
    amounts = [[int(x) for x in re.findall(r":(\d{6,})", text)] for text in bundle]
    features["bs_amt_sum"] = [float(np.sum(vals)) if vals else 0.0 for vals in amounts]
    features["bs_amt_max"] = [float(np.max(vals)) if vals else 0.0 for vals in amounts]

    numeric_columns = [
        "gas_used", "amount_of_instructions", "amount_of_lookup_reads", "amount_of_lookup_writes",
        "creation_ix_index", "pf_program_index", "direct_pf_invocation", "is_cashback_enabled",
        "bundle_size", "bundled_buys", "bundled_buys_count", "dev_balance",
    ]
    for column in numeric_columns:
        if column in creation.columns:
            features[column] = pd.to_numeric(creation[column], errors="coerce").values
    if "token_program" in creation.columns:
        features["token2022"] = (
            ~creation["token_program"].fillna("").astype(str).str.startswith("Tokenkeg")
        ).astype(np.int8).values
    if "created_ts" in creation.columns:
        features["created_ts"] = pd.to_numeric(creation["created_ts"], errors="coerce").values
    else:
        features["created_ts"] = np.nan
    return features


def build_migration_features(data_dir: Path) -> pd.DataFrame:
    path = data_dir / "pfamm_migrations.csv"
    if not path.is_file():
        return pd.DataFrame({"mint": pd.Series(dtype=str), "migration_mt": pd.Series(dtype="float64")})
    migrations = pd.read_csv(path, usecols=lambda c: c in ("mint", "mt"))
    if "mint" not in migrations.columns or "mt" not in migrations.columns:
        return pd.DataFrame({"mint": pd.Series(dtype=str), "migration_mt": pd.Series(dtype="float64")})
    migrations = migrations.drop_duplicates("mint")
    return pd.DataFrame(
        {
            "mint": migrations["mint"].astype(str),
            "migration_mt": pd.to_numeric(migrations["mt"], errors="coerce"),
        }
    )


# ---------------------------------------------------------------------------
# Streaming causal reputation
# ---------------------------------------------------------------------------
def build_reputation(labels: pd.DataFrame, test: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Wallet reputation using only tokens resolved before a token's own cutoff.

    A token contributes its outcome only once ``mt_j <= min(mt_i - 1h,
    day_start_i - 2h)``, which enforces both the 1h resolution window and the
    2h day-boundary embargo.
    """
    tokens = pd.concat(
        [
            labels[["mint", "mt", "max_x"]],
            test[["mint", "mt"]].assign(max_x=np.nan),
        ],
        ignore_index=True,
    )
    tokens["mt"] = tokens["mt"].astype("int64")
    tokens["day_start"] = (tokens["mt"] // DAY_S) * DAY_S
    tokens = tokens.sort_values("mt", kind="stable").reset_index(drop=True)

    if len(edges) == 0:
        rep = pd.DataFrame(np.nan, index=range(len(tokens)), columns=REP_FEATURES)
        rep["mint"] = tokens["mint"].values
        return rep

    edges = edges.copy()
    edges["wallet"] = edges["wallet"].astype(str)
    edges["wid"] = edges["wallet"].astype("category").cat.codes.astype(np.int64)
    wallet_count = int(edges["wid"].max()) + 1
    by_mint = {
        mint: (group["wid"].to_numpy(), group["sol"].to_numpy())
        for mint, group in edges.sort_values("mint", kind="stable").groupby("mint", sort=False)
    }

    appear = np.zeros(wallet_count, dtype=np.int32)
    hit = np.zeros(wallet_count, dtype=np.int32)
    mints = tokens["mint"].to_numpy()
    mts = tokens["mt"].to_numpy()
    max_xs = tokens["max_x"].to_numpy(dtype="float64")
    cutoffs = np.minimum(mts - WIN_LAG_S, tokens["day_start"].to_numpy() - DAY_EMBARGO_S)
    out = np.zeros((len(tokens), len(REP_FEATURES)), dtype="float64")
    pointer = 0
    for i in range(len(tokens)):
        while pointer < len(tokens) and mts[pointer] <= cutoffs[i]:
            source = by_mint.get(mints[pointer])
            if source is not None and np.isfinite(max_xs[pointer]):
                wallets, _ = source
                np.add.at(appear, wallets, 1)
                if max_xs[pointer] >= KILL_BARRIER:
                    np.add.at(hit, wallets, 1)
            pointer += 1
        source = by_mint.get(mints[i])
        if source is None:
            continue
        wallets, sol = source
        seen = appear[wallets]
        known = seen >= 3
        if not known.any():
            continue
        rate = hit[wallets][known] / seen[known]
        elite = (seen >= 5) & (hit[wallets] >= 1)
        out[i] = [
            int(known.sum()),
            float(rate.max()),
            float(rate.mean()),
            float(np.sort(rate)[-3:].mean()),
            int(elite.sum()),
            float(sol[elite].sum() / max(sol.sum(), 1e-9)),
        ]

    rep = pd.DataFrame(out, columns=REP_FEATURES)
    rep["mint"] = mints
    return rep


# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------
def _pnl(tp, max_x, final_x):
    tp = np.asarray(tp, dtype="float64")
    max_x = np.asarray(max_x, dtype="float64")
    final_x = np.asarray(final_x, dtype="float64")
    hit = (max_x >= tp) & (tp > 0)
    held = np.maximum(final_x - 1.0 - FEE, LOSS_FLOOR)
    return np.where(tp <= 0, 0.0, np.where(hit, tp - 1.0 - FEE, held))


def _fit_cascade(train, columns, params, seeds, target_tp, kill):
    import lightgbm as lgb

    x = train[columns].astype("float64")
    alive = (train["max_x"].to_numpy() >= kill).astype(int)
    if len(np.unique(alive)) < 2:
        return None
    stage1 = [
        lgb.LGBMClassifier(random_state=seed, **params).fit(x, alive)
        for seed in seeds
    ]
    stage2 = None
    if alive.sum() >= 500:
        hit = (train["max_x"].to_numpy()[alive == 1] >= target_tp).astype(int)
        if len(np.unique(hit)) >= 2:
            x_alive = x[alive == 1]
            stage2 = [
                lgb.LGBMClassifier(random_state=seed, **params).fit(x_alive, hit)
                for seed in seeds
            ]

    def predict(frame) -> np.ndarray:
        features = frame[columns].astype("float64")
        prob = np.mean([model.predict_proba(features)[:, 1] for model in stage1], axis=0)
        if stage2 is not None:
            prob = prob * np.mean([model.predict_proba(features)[:, 1] for model in stage2], axis=0)
        return np.asarray(prob, dtype="float64")

    return predict


def _choose_threshold(p_cal: np.ndarray, cal: pd.DataFrame, target_tp: float) -> float:
    """Pick an absolute probability cut from calibration-day outcomes only."""
    if len(p_cal) == 0 or len(np.unique(p_cal)) < 2:
        return float("inf")
    candidates = np.unique(np.quantile(p_cal, np.linspace(0.50, 0.999, 60)))
    min_takes = max(5, int(np.ceil(0.005 * len(cal))))
    max_x = cal["max_x"].to_numpy()
    final_x = cal["final_x"].to_numpy()
    best_threshold, best_score = float("inf"), 0.0
    for threshold in candidates:
        buy = p_cal >= threshold
        takes = int(buy.sum())
        if takes < min_takes:
            continue
        score = float(_pnl(np.where(buy, target_tp, 0.0), max_x, final_x).sum())
        if score > best_score:
            best_threshold, best_score = float(threshold), score
    return best_threshold


def fit_and_predict(labels, test, features, target_tp, seeds, params):
    """Calibrate tau* on the last resolved days, refit on all resolved rows."""
    test_day_start = int(test["mt"].min() // DAY_S * DAY_S)
    cutoff = test_day_start - DAY_EMBARGO_S
    resolved = labels[labels["mt"] <= cutoff].copy()
    if len(resolved) < 200:
        raise RuntimeError(f"Only {len(resolved)} resolved training rows; refusing to fit.")

    has_any = resolved[features].notna().any(axis=1)
    eligible = resolved[has_any]
    if len(eligible) >= 50:
        eligible_days = sorted(eligible["day"].unique())
        cal_days = set(eligible_days[-HOLD_CAL_DAYS:])
        cal = eligible[eligible["day"].isin(cal_days)].reset_index(drop=True)
    else:
        cal = resolved.reset_index(drop=True)

    old = resolved[resolved["mt"] <= cal["mt"].min() - WIN_LAG_S - DAY_EMBARGO_S]
    if len(old) < 200:
        raise RuntimeError(f"Only {len(old)} calibration-fit rows; refusing to fit.")

    print(
        f"  calibration: fit {len(old):,} rows <= {int(old['mt'].max())}, "
        f"score {len(cal):,} rows on {cal['day'].nunique()} day(s)",
        flush=True,
    )
    cal_model = _fit_cascade(old, features, params, seeds, target_tp, KILL_BARRIER)
    if cal_model is None:
        raise RuntimeError("Calibration cascade has a single-class target.")
    p_cal = cal_model(cal)
    threshold = _choose_threshold(p_cal, cal, target_tp)
    print(f"  chosen tau*={threshold:.4f}", flush=True)

    final_model = _fit_cascade(resolved, features, params, seeds, target_tp, KILL_BARRIER)
    if final_model is None:
        raise RuntimeError("Final cascade has a single-class target.")

    p_test = final_model(test)
    if len(test) > 1:
        single = final_model(test.iloc[[0]])
        if not np.allclose(single, p_test[:1], rtol=0, atol=1e-9):
            raise AssertionError("Batch invariance failed: row 0 changes with batch composition.")
        print("  batch invariance: OK", flush=True)
    return p_test, threshold, test_day_start


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_pipeline(data_dir: Path, sample_mints: list[str], args) -> tuple[dict[str, float], dict]:
    tape_days = discover_tape_days(data_dir)
    if not tape_days:
        raise RuntimeError("No usable day parquet pairs found next to the competition CSVs.")
    if args.max_days and args.max_days > 0:
        tape_days = tape_days[-args.max_days:]
    print(f"  tape days: {len(tape_days)} ({tape_days[0][0]} .. {tape_days[-1][0]})", flush=True)

    labels = load_labels(data_dir)
    test = load_test(data_dir)
    print(f"  labels {len(labels):,} rows, test {len(test):,} rows", flush=True)

    keep = set(labels["mint"]) | set(test["mint"]) | set(sample_mints)
    tape, edges = build_tape(tape_days, keep)
    launch = build_launch_features(data_dir)
    migration = build_migration_features(data_dir)
    reputation = build_reputation(labels, test, edges)

    def prepare(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.merge(tape, on="mint", how="left").merge(launch, on="mint", how="left")
        out = out.merge(migration, on="mint", how="left")
        out["age_s"] = out["mt"] - out.get("created_ts", np.nan)
        out["mig_age_s"] = out["mt"] - out.get("migration_mt", np.nan)
        out["has_migration"] = out["migration_mt"].notna().astype(np.int8) if "migration_mt" in out else 0
        out["day"] = pd.to_datetime(out["mt"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
        out = out.merge(reputation, on="mint", how="left")
        return out.sort_values("mt", kind="stable").reset_index(drop=True)

    train_frame = prepare(labels)
    test_frame = prepare(test)

    features: list[str] = []
    for column in list(tape.columns) + list(launch.columns) + ["age_s", "mig_age_s", "has_migration"] + REP_FEATURES:
        if column in NON_FEATURE_COLUMNS or column in features:
            continue
        features.append(column)
    features = [c for c in features if c in train_frame.columns and c in test_frame.columns]
    if not features:
        raise RuntimeError("No feature columns remained after the join.")

    for frame in (train_frame, test_frame):
        frame[features] = frame[features].replace([np.inf, -np.inf], np.nan).astype("float64")

    coverage = float(test_frame[features].notna().any(axis=1).mean()) if len(test_frame) else 0.0
    train_coverage = float(train_frame[features].notna().any(axis=1).mean()) if len(train_frame) else 0.0
    print(f"  features {len(features)} | train coverage {train_coverage:.3f} | test coverage {coverage:.3f}", flush=True)

    target_tp = float(args.tp)
    if target_tp != 0.0 and not (3.0 <= target_tp <= 100.0):
        raise ValueError(f"tp must be 0 or in [3, 100], got {target_tp}")

    params = LGB_DRY if args.dry_run else LGB_BASE
    seeds = (SEEDS[0],) if args.dry_run else SEEDS
    p_test, threshold, test_day_start = fit_and_predict(
        train_frame, test_frame, features, target_tp, seeds, params
    )

    informed = test_frame[features].notna().any(axis=1).to_numpy()
    buy = (p_test >= threshold) & informed if np.isfinite(threshold) else np.zeros(len(test_frame), dtype=bool)
    tp_map = {mint: target_tp for mint, take in zip(test_frame["mint"], buy) if take}
    stats = {
        "tau": threshold,
        "test_day_start": test_day_start,
        "coverage": coverage,
        "takes": int(buy.sum()),
        "future_skipped": int((~informed).sum()),
    }
    return tp_map, stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="submission path (default: /kaggle/working or scratch/)")
    parser.add_argument("--max-days", type=int, default=None, help="use only the most recent N tape days (smoke tests)")
    parser.add_argument("--dry-run", action="store_true", help="light params, recent 2 tape days by default")
    parser.add_argument("--tp", type=float, default=TARGET_TP, help="take-profit level, 0 or [3, 100]")
    parser.add_argument("--force-failure", action="store_true", help="inject a fault to exercise the fallback path")
    return parser.parse_args(argv)


def _force_failure(args) -> bool:
    env = os.environ.get("QAGGLE_FORCE_FAILURE", "").strip().lower()
    return bool(args.force_failure or env in {"1", "true", "yes", "on"})


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()
    out_path = args.out if args.out is not None else resolve_output_path()

    try:
        data_dir = resolve_data_dir()
        sample_mints = read_sample_mints(data_dir / "sample_submission.csv")
    except Exception:
        traceback.print_exc()
        print("FATAL: cannot locate competition CSVs; no submission can be written.", flush=True)
        return 1

    # Safety net first: the bot must always find a valid file, even on crash.
    write_atomic_submission(sample_mints, {}, out_path)
    print(f"fallback written: {out_path} ({len(sample_mints)} rows, all tp=0)", flush=True)

    try:
        if _force_failure(args):
            raise RuntimeError("Injected failure (--force-failure / QAGGLE_FORCE_FAILURE).")
        tp_map, stats = run_pipeline(data_dir, sample_mints, args)
        non_zero = write_atomic_submission(sample_mints, tp_map, out_path)
        print(
            f"submission written: {out_path} | rows={len(sample_mints)} non_zero={non_zero} "
            f"| tau={stats['tau']:.4f} coverage={stats['coverage']:.3f} "
            f"uninformed_skipped={stats['future_skipped']}",
            flush=True,
        )
    except Exception:
        traceback.print_exc()
        write_atomic_submission(sample_mints, {}, out_path)
        print(f"FALLBACK: pipeline failed; kept all-zero submission at {out_path}", flush=True)

    print(f"done in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
