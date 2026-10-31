# Task 06: Gold Medal Upgrade — Regime-Adaptive Thresholding, Burner Sybil Propagation & EVT Multi-Barrier Engine (Flash / Worker Model Spec)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


## Target Files
1. `src/qaggle/reputation.py`
2. `src/qaggle/ev_engine.py`
3. `tools/eval/wf_repcut.py`
4. `notebooks/kernels/reputation_policy.py`
5. `tests/test_alpha_modules.py`

---

## 0. Copy-Paste System Prompt for Flash / Fast Coding Models

```markdown
You are a fast, surgical Python / Polars / NumPy implementation agent executing **TASK_06** in the `memecoins-pump-or-dump` repository.
Follow these strict rules:
1. Only edit the listed Target Files (`src/qaggle/reputation.py`, `src/qaggle/ev_engine.py`, `tools/eval/wf_repcut.py`, `notebooks/kernels/reputation_policy.py`, `tests/test_alpha_modules.py`).
2. Do NOT introduce any test-batch rankings (`rank`), test quantiles (`np.quantile(p_test)`), `nlargest`, or future label leakage (`mt_past` must satisfy `mt_past <= day_start - 7200`).
3. Apply the exact drop-in functions below and run the verification command block at the end of this spec.
```

---

## 1. ELI25 ("Explain Like I'm 25"): What This Task Solves

Our certified champion (`EXP-018`, `score = rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`, `tp = 5`, gated by discrete causal 24h market activity `rec_r >= 0.04` and `bundled_buys_count <= 2.0`) achieves **+26.06 SOL** over 37 walk-forward folds and **+2.40 SOL** on the 21 disjoint earlier folds (`2026-08-30 → 09-19`). To break out of this single-feature/single-barrier local optimum and cross the **Top-10 Gold Medal cutoff (+31.38 SOL Kaggle / +11.44 SOL 14d Bot League)**, this task provides three mathematical upgrades (paired with `TASK_08` for non-collapsing 5-basin search):

1. **Cold-Regime Dormancy & Regime Gating (`F-26` & `F-28`):** While continuous threshold scaling `regime_conditioned_threshold()` is retained as an optional utility, empirical two-window audits (`EXP-017`/`EXP-018`) proved that **discrete causal 24h market activity gating (`rec_r >= 0.04`, `min_mkt_hit5_24h=0.04`)** strictly dominates continuous scaling (`+2.40 SOL` vs `−7.35 SOL` on the disjoint window).
2. **Burner Sybil Cabal Blindness (`Basin 4`):** Coordinated cabals rotate into fresh burner wallets (`n < 8`), which receive `NaN` in `cabal_wallet_scores()`. `propagate_burner_reputation()` transfers warm cabal scores across 1-hop co-buy edges with Empirical-Bayes shrinkage ($\alpha_0 = 5.0$).
3. **Single-Barrier Ceiling (`Basin 2`, `tp = 5` caps hits at `+3.70`):** `fit_evt_gpd_tail()`, `gpd_tail_survival()`, `competing_risks_step_up_tp()`, `fit_platt_monotonic()`, `scrc_i_seed_gate()`, `calibrate_scrc_i_pac_threshold()`, and `estimate_competing_risks_hazards()` scale targets to $tp \in \{5, 7, 10, 15\}$ when tail continuation clears the exact marginal EV hurdle and early rug hazard is low.

```mermaid
flowchart LR
    subgraph Rep["src/qaggle/reputation.py"]
        R1["regime_conditioned_threshold()\nCausal (R_24h / R_30d)^gamma scaling"]
        R2["propagate_burner_reputation()\n1-Hop Co-Buy Warm -> Burner EB Transfer"]
    end

    subgraph EV["src/qaggle/ev_engine.py"]
        E1["fit_platt_monotonic() & apply_platt_monotonic()\nShared-Slope Logit Calibration + CumMin"]
        E2["fit_evt_gpd_tail() & gpd_tail_survival()\nPeaks-Over-Threshold Pareto Survival"]
        E3["estimate_competing_risks_hazards()\n& competing_risks_step_up_tp()"]
        E4["scrc_i_seed_gate() &\ncalibrate_scrc_i_pac_threshold()"]
    end

    Rep -->|"Feeds Threshold & Cabal Features"| EV
```

---

## 2. Surgical Step-by-Step Implementation for Flash Models

### Step 1: Add `regime_conditioned_threshold` and `propagate_burner_reputation` to `src/qaggle/reputation.py`

In `src/qaggle/reputation.py`:
1. Update `cabal_wallet_features(..., propagate_burners: bool = True)` so that after computing `scores = cabal_wallet_scores(...)`, if `propagate_burners and scores.height > 0`, it calls `scores = propagate_burner_reputation(scores, co_edges)`:
   ```python
   if propagate_burners and scores.height > 0:
       past_mints = tok.filter(pl.col("mt") <= cutoff).select("mint")
       past_and_curr = pl.concat([past_mints, part.select("mint")], how="vertical").unique()
       co_edges = edges.join(past_and_curr, on="mint", how="semi")
       scores = propagate_burner_reputation(scores, co_edges)
   ```
2. Ensure `regime_conditioned_threshold` and `propagate_burner_reputation` are present at the bottom of `src/qaggle/reputation.py`:

```python
def regime_conditioned_threshold(
    train_scores: np.ndarray,
    mkt_rate_recent: float,
    mkt_rate_baseline: float,
    base_quantile: float = 0.998,
    min_floor: float = 0.08,
    max_relax: float = 0.85,
    max_tighten: float = 1.15,
    gamma: float = 0.5,
) -> float:
    """Causal, 100% batch-invariant regime-conditioned score threshold tau(R_t)."""
    scores = np.asarray(train_scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        return float(min_floor)
    tau_base = float(np.quantile(scores, base_quantile))
    base_rate = max(float(mkt_rate_baseline), 1e-6)
    rec_rate = max(float(mkt_rate_recent), 0.0)
    ratio = (rec_rate / base_rate) ** float(gamma) if rec_rate > 0 else float(max_relax)
    scale = float(np.clip(ratio, max_relax, max_tighten))
    return float(max(tau_base * scale, min_floor))


def propagate_burner_reputation(
    scores_df: pl.DataFrame,
    edges_df: pl.DataFrame,
    prior_alpha: float = 5.0,
) -> pl.DataFrame:
    """Propagate warm cabal scores across 1-hop co-buy edges to cold/burner wallets."""
    if scores_df.height == 0 or edges_df.height == 0:
        return scores_df

    warm = scores_df.filter(
        pl.col("learned_p5").is_not_null() & pl.col("learned_p5").is_not_nan()
    )
    if warm.height == 0:
        return scores_df

    prior_p5 = float(warm["learned_p5"].mean())
    prior_ev5 = float(warm["learned_ev5"].mean())

    edges = (
        edges_df.select([
            pl.col("mint").cast(pl.String),
            pl.col("wallet").cast(pl.String),
            pl.col("sol").cast(pl.Float64),
        ])
        .filter(pl.col("wallet").is_not_null() & (pl.col("wallet") != "") & (pl.col("sol") > 0))
        .group_by(["mint", "wallet"])
        .agg(pl.col("sol").sum())
    )

    warm_edges = edges.join(
        warm.select(["wallet", "learned_p5", "learned_ev5"]),
        on="wallet",
        how="inner",
    )
    mint_warm = (
        warm_edges.with_columns(pl.col("sol").sqrt().alias("_w"))
        .group_by("mint")
        .agg(
            (pl.col("_w") * pl.col("learned_p5")).sum().alias("_wp5"),
            (pl.col("_w") * pl.col("learned_ev5")).sum().alias("_wev5"),
            (pl.col("_w")).sum().alias("_wsum"),
            pl.len().alias("_warm_peers"),
        )
    )

    burner_nab = (
        edges.join(mint_warm, on="mint", how="inner")
        .join(warm.select(["wallet", pl.col("learned_p5").alias("_self_p5")]), on="wallet", how="left")
        .with_columns(
            pl.when(pl.col("_self_p5").is_not_null())
            .then(pl.col("_wp5") - pl.col("sol").sqrt() * pl.col("_self_p5"))
            .otherwise(pl.col("_wp5"))
            .alias("_peer_wp5"),
            pl.when(pl.col("_self_p5").is_not_null())
            .then(pl.col("_wsum") - pl.col("sol").sqrt())
            .otherwise(pl.col("_wsum"))
            .alias("_peer_wsum"),
        )
        .filter(pl.col("_peer_wsum") > 1e-9)
        .group_by("wallet")
        .agg(
            (pl.col("_peer_wp5").sum() / pl.col("_peer_wsum").sum()).alias("_nab_p5"),
            (pl.col("_wev5").sum() / pl.col("_wsum").sum()).alias("_nab_ev5"),
            pl.col("_warm_peers").sum().cast(pl.Float64).alias("_peer_cnt"),
        )
        .with_columns(
            (
                (pl.col("_peer_cnt") * pl.col("_nab_p5") + prior_alpha * prior_p5)
                / (pl.col("_peer_cnt") + prior_alpha)
            ).alias("prop_p5"),
            (
                (pl.col("_peer_cnt") * pl.col("_nab_ev5") + prior_alpha * prior_ev5)
                / (pl.col("_peer_cnt") + prior_alpha)
            ).alias("prop_ev5"),
        )
        .select(["wallet", "prop_p5", "prop_ev5"])
    )

    return (
        scores_df.join(burner_nab, on="wallet", how="left")
        .with_columns(
            pl.when(pl.col("learned_p5").is_not_null() & pl.col("learned_p5").is_not_nan())
            .then(pl.col("learned_p5"))
            .otherwise(pl.col("prop_p5"))
            .alias("learned_p5"),
            pl.when(pl.col("learned_ev5").is_not_null() & pl.col("learned_ev5").is_not_nan())
            .then(pl.col("learned_ev5"))
            .otherwise(pl.col("prop_ev5"))
            .alias("learned_ev5"),
        )
        .drop(["prop_p5", "prop_ev5"])
    )
```

---

### Step 2: Add EVT GPD Tail, Competing-Risks Step-Up, Joint Monotonic Platt & SCRC-I Functions to `src/qaggle/ev_engine.py`

Ensure the following functions are implemented in `src/qaggle/ev_engine.py`:
- `fit_evt_gpd_tail(max_x, threshold_u=2.0) -> tuple[float, float, float]`
- `gpd_tail_survival(levels, threshold_u, xi, sigma, p_exceed_u) -> np.ndarray`
- `competing_risks_step_up_tp(p_levels, levels=(5.0, 7.0, 10.0, 15.0), miss_payoff=-0.80, safety_margin=0.03, p_early_rug=0.0) -> np.ndarray`
- `fit_platt_monotonic(raw_probs_cal, max_x_cal, levels=(3.0, 5.0, 7.0, 10.0), lam_a=40.0, lam_b=20.0) -> tuple[float, np.ndarray]`
- `apply_platt_monotonic(raw_probs, a, b) -> np.ndarray`
- `scrc_i_seed_gate(ev_seeds, analogue_count, lam_seed=0.50, min_analogues=15, tau_star=0.0) -> tuple[bool, float]`
- `calibrate_scrc_i_pac_threshold(scores_cal, max_x_cal, tp_level=5.0, max_false_positive_rate=1.0 - (1.0 / 4.70), delta=0.10, min_analogues=15) -> float`
- `estimate_competing_risks_hazards(features_df) -> tuple[np.ndarray, np.ndarray]`

---

### Step 3: Wire `--regime-adaptive` into `tools/eval/wf_repcut.py` and `notebooks/kernels/reputation_policy.py`

1. In `tools/eval/wf_repcut.py`:
   - Import `regime_conditioned_threshold` from `qaggle.reputation`.
   - Add `--regime-adaptive` CLI flag (`action="store_true"`).
   - Compute `rec_24h_m = train_m & (mt >= cutoff - DAY)`, `mkt_base = float((mx[train_m] >= 5.0).mean())`, and `mkt_rec = float((mx[rec_24h_m] >= 5.0).mean()) if rec_24h_m.sum() >= 20 else mkt_base`.
   - When `args.regime_adaptive` is set, compute `thr = regime_conditioned_threshold(tr_scores, mkt_rate_recent=mkt_rec, mkt_rate_baseline=mkt_base, base_quantile=1.0 - q)`.
2. In `notebooks/kernels/reputation_policy.py`:
   - Support `os.environ.get("REGIME_ADAPTIVE", "0") == "1"` using the trailing 24h resolved slice `train_lab.filter(pl.col("mt") >= (day_start - DAY_EMBARGO_S - 86400))` to compute `thr` with zero test-batch dependence.

---

## 3. Verification Commands for Flash Models

Run both command blocks to verify syntax, unit tests, and pitfall compliance:

```bash
# Preferred (when uv is on PATH):
uv run pytest tests/test_alpha_modules.py -q
uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
uv run python main.py
```

```bash
# Fallback (in sandboxes without uv on PATH):
PYTHONPATH=src python3 -m py_compile src/qaggle/reputation.py src/qaggle/ev_engine.py tools/eval/wf_repcut.py notebooks/kernels/reputation_policy.py tests/test_alpha_modules.py
PYTHONPATH=src python3 tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
PYTHONPATH=src python3 main.py
```
