# Task 05: Frontier Research Alpha Modules — Cross-Venue Inventory, AMM Physics, Hawkes & PPMI Graph (Small/Medium Model Spec)
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.mdCURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


## Target Files
1. `src/qaggle/features.py` (Add Cross-Venue Inventory Exit, Constant-Product AMM Physics, and $O(N)$ Bivariate Hawkes Order-Flow features)
2. `src/qaggle/reputation.py` (Add Sparse PPMI + `TruncatedSVD` Cabal `wallet_student`)
3. `src/qaggle/ev_engine.py` (New module: Dual-Estimator Multi-Level Competing-Risks EV + `SCRC-I` Cohort Guard)

---

## 1. ELI25 ("Explain Like I'm 25"): The 5 Research-Paper-Backed Upgrades

Once Tasks 01–04 are running cleanly, every standard competitor has basic volume, launch metadata, and raw wallet hit rates. Task 05 adds the **five out-of-the-box research signals** documented in [`ARCHITECTURE_AND_SOLUTION_GUIDE.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/guides/ARCHITECTURE_AND_SOLUTION_GUIDE.md) and [`SIMILAR_PROBLEMS_AND_RESEARCH_SOLUTIONS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/research/SIMILAR_PROBLEMS_AND_RESEARCH_SOLUTIONS.md):

1. **Cross-Venue Curve-to-AMM Inventory Exit ([Li et al., 2026, arXiv:2608.20271](https://arxiv.org/abs/2608.20271)):** Measures what fraction of tokens accumulated on the bonding curve (`ts_rel <= 0`) are dumped on the AMM during the first 60 seconds (`curve_inventory_exit_share`, `curve_whale3_exit_share`).
2. **Constant-Product AMM Physics ([Marino et al., 2026, arXiv:2602.14860](https://arxiv.org/abs/2602.14860)):** Uses $x \cdot y = k$ conservation to compute the exact net SOL inflow needed to push the pool to $5\times$ (`pool_sol_needed_5x = pool_effective_sol * (sqrt(5) - 1)`) and the ballistic time-to-target (`ballistic_eta_5x`).
3. **$O(N)$ Bivariate Hawkes Order-Flow Potentials ([arXiv:2503.14814](https://arxiv.org/pdf/2503.14814), [arXiv:2502.04027](https://arxiv.org/html/2502.04027v1)):** Uses exponentially decaying running potentials ($\beta \in \{0.5, 0.15, 0.05\}\text{ s}^{-1}$) to separate organic self-exciting buy cascades from bot wash-trading and insider sell walls.
4. **Causal Co-Buy PPMI + `TruncatedSVD` Cabal Graph ([Losavio et al., 2026, arXiv:2604.24590](https://arxiv.org/abs/2604.24590)):** Factorizes the co-buy matrix of sequential first-minute buyers into 16 spectral dimensions and trains a fast `LGBMRegressor` student model to score low-count burner wallets by cabal association.
5. **Dual-Estimator Consensus + Inductive Selective Conformal Risk Control (`SCRC-I`, [Xu et al., 2025, arXiv:2512.12844](https://arxiv.org/abs/2512.12844)):** Requires both a Platt-calibrated Structural EV model and a Direct Huber/L2 Action-Reward Critic to agree, backed by a $\ge 20$-analogue calibration profitability guard.

```mermaid
flowchart TB
    subgraph F1["1. Cross-Venue & AMM Physics (features.py)"]
        P1["curve_inventory_exit_share\ncurve_whale3_exit_share"]
        P2["pool_sol_needed_5x\nballistic_eta_5x\ntrend_efficiency"]
        P3["Hawkes Buy/Sell Potentials\nhawkes_obi_60s, burstiness_B"]
    end

    subgraph F2["2. Spectral Cabal Student (reputation.py)"]
        G1["Sequential Co-Buy Matrix\n-> Context-Smoothed PPMI\n-> 16-Dim TruncatedSVD"]
        G2["LGBM Wallet Student (n >= 8)\n-> learned_p5_weighted & learned_ev5"]
        G1 --> G2
    end

    subgraph F3["3. Dual-Critic SCRC-I Engine (ev_engine.py)"]
        E1["Estimator 1: Competing-Risks Hazard Cascade\n+ Conditional Miss Regressor + Platt Calibration"]
        E2["Estimator 2: Direct Action-Reward Critic\n(Recency-Weighted LGBM + CatBoost)"]
        E3["SCRC-I Gate: Both Estimators > tau*\nAND Seed LCB > 0 AND >= 20 Profitable Analogues"]
        E1 & E2 --> E3
    end

    F1 & F2 --> F3
```

---

## 2. Surgical Instructions for Small/Medium Model

### Step 1: Add Cross-Venue Inventory & AMM Physics to `src/qaggle/features.py`

Add `position_and_physics_feats(pumpfun: pl.DataFrame, pumpswap: pl.DataFrame) -> pl.DataFrame` to `src/qaggle/features.py` and join it inside `build_day(...)`:

```python
def position_and_physics_feats(pumpfun: pl.DataFrame, pumpswap: pl.DataFrame) -> pl.DataFrame:
    """Cross-venue curve->AMM inventory exit and constant-product reserve physics."""
    cur = pumpfun.filter((pl.col("ts_rel") < 0) & (pl.col("failed") == 0))
    if "tok" not in cur.columns or "tok" not in pumpswap.columns:
        return pl.DataFrame({"mint": pl.Series([], dtype=pl.String)})

    c_is_buy = pl.col("direction").cast(pl.String).fill_null("").str.to_lowercase().str.starts_with("b")
    c_wal = (
        cur.with_columns(
            pl.when(c_is_buy).then(pl.col("tok")).otherwise(-pl.col("tok")).alias("signed_tok"),
            pl.when(c_is_buy).then(pl.col("sol")).otherwise(0.0).alias("buy_sol"),
        )
        .group_by(["mint", "wallet"])
        .agg(
            pl.col("signed_tok").sum().clip(lower_bound=0.0).alias("curve_held_tok"),
            pl.col("buy_sol").sum().alias("curve_buy_sol"),
        )
        .filter(pl.col("curve_held_tok") > 0)
    )

    amm = pumpswap.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
    raw_b = pl.col("direction").cast(pl.String).fill_null("").str.to_uppercase().str.starts_with("B")
    if "base_token" in amm.columns:
        sol_base = pl.col("base_token").cast(pl.String).fill_null("").str.strip_chars("\x00").eq(WSOL)
        a_is_buy = pl.when(sol_base).then(~raw_b).otherwise(raw_b)
    else:
        a_is_buy = raw_b

    a_wal = (
        amm.with_columns(a_is_buy.alias("is_buy"))
        .group_by(["mint", pl.col("signing_wallet").alias("wallet")])
        .agg(
            pl.when(~pl.col("is_buy")).then(pl.col("tok")).otherwise(0.0).sum().alias("amm_sell_tok"),
            pl.when(pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("amm_buy_sol"),
        )
    )

    merged = c_wal.join(a_wal, on=["mint", "wallet"], how="left").with_columns(
        pl.col("amm_sell_tok").fill_null(0.0),
        pl.min_horizontal("curve_held_tok", pl.col("amm_sell_tok").fill_null(0.0)).alias("exited_tok"),
        pl.col("curve_buy_sol").rank("ordinal", descending=True).over("mint").alias("whale_rk"),
    )

    inv = merged.group_by("mint").agg(
        (pl.col("exited_tok").sum() / (pl.col("curve_held_tok").sum() + 1e-9)).alias("curve_inventory_exit_share"),
        (
            pl.when(pl.col("whale_rk") <= 3).then(pl.col("exited_tok")).otherwise(0.0).sum()
            / (pl.when(pl.col("whale_rk") <= 3).then(pl.col("curve_held_tok")).otherwise(0.0).sum() + 1e-9)
        ).alias("curve_whale3_exit_share"),
    )
    return inv
```

### Step 2: Add PPMI Spectral Cabal Embeddings (`cabal_wallet_scores`) & 1-Hop Burner Propagation (`propagate_burner_reputation`) to `src/qaggle/reputation.py`

In `src/qaggle/reputation.py`:
1. Implement `cabal_wallet_scores(tokens_df, edges_df, cutoff, ...)` using `scipy.sparse.coo_matrix` and `sklearn.decomposition.TruncatedSVD(n_components=16, n_iter=4, random_state=2026)` over resolved tokens (`mt_j <= cutoff`), fitting an `LGBMRegressor` on warm wallets (`n >= 8`) to predict `learned_p5` and `learned_ev5`.
2. Implement `propagate_burner_reputation(scores_df, edges_df, prior_alpha=5.0)` to propagate warm cabal scores across 1-hop co-buy edges to cold/burner Sybil wallets (`n < 8`), and wire it into `cabal_wallet_features(..., propagate_burners=True)`.
3. Implement `regime_conditioned_threshold(train_scores, mkt_rate_recent, mkt_rate_baseline, ...)` to scale the 30-day base quantile threshold by the causal regime ratio $(R_{24h}/R_{30d})^\gamma \in [0.85, 1.15]$ floored at `0.08` (`F-26` fix).

### Step 3: Create `src/qaggle/ev_engine.py` (Dual-Estimator SCRC-I + EVT GPD Tail + Competing-Risks Step-Up)

Implement the Dual-Estimator Multi-Level EV engine over `LEVELS = (3.0, 4.0, 5.0, 7.0, 10.0)` with:
1. Out-of-time regularized Platt calibration (`fit_platt` and joint `fit_platt_monotonic` / `apply_platt_monotonic` using `scipy.optimize.minimize(..., method="L-BFGS-B")` with penalty $40(a - 1)^2 + 20\sum b_L^2$, fixing `F-23`).
2. Cumulative minimum monotonicity projection `np.minimum.accumulate(p, axis=1)`.
3. Conditional miss-recovery regressor clipped to `[-1.0, -0.50]`.
4. Direct payoff regressor critic (`EV_direct`).
5. `SCRC-I` cohort admission guard (`scrci_gate`, `scrc_i_seed_gate`, `calibrate_scrc_i_pac_threshold`) requiring $\ge 15\text{--}20$ resolved calibration analogues, positive 5-seed epistemic LCB ($\text{EV}_{\text{mean}} - \lambda \sigma_{\text{seed}} > \tau^*$), and finite-sample PAC false-positive control before emitting `tp > 0`.
6. Extreme Value Theory (EVT) Peaks-Over-Threshold Generalized Pareto (`GPD`) tail survival (`fit_evt_gpd_tail`, `gpd_tail_survival`) and Competing-Risks Multi-Barrier Step-Up (`estimate_competing_risks_hazards`, `competing_risks_step_up_tp`) for $tp \in \{5, 7, 10, 15\}$.

---

## 3. Verification & Acceptance Criteria

Run the self-test and pitfall checks:

```bash
uv run python -c "
import polars as pl
from qaggle.features import position_and_physics_feats

pf = pl.DataFrame({
    'mint': ['m1', 'm1'],
    'ts_rel': [-20, -10],
    'failed': [0, 0],
    'direction': ['buy', 'buy'],
    'wallet': ['w_whale', 'w_hodl'],
    'sol': [10.0, 2.0],
    'tok': [1000.0, 200.0],
})
ps = pl.DataFrame({
    'mint': ['m1', 'm1'],
    'ts_rel': [5, 10],
    'direction': ['S', 'B'],
    'base_token': ['m1', 'm1'],
    'signing_wallet': ['w_whale', 'w_new'],
    'sol': [12.0, 3.0],
    'tok': [600.0, 150.0],
})
inv = position_and_physics_feats(pf, ps)
assert abs(inv['curve_inventory_exit_share'][0] - 0.5) < 1e-5
assert abs(inv['curve_whale3_exit_share'][0] - 0.5) < 1e-5
assert abs(inv['amm_fresh_capital_ratio'][0] - 1.0) < 1e-5
print('Cross-venue inventory exit & fresh capital test PASSED!')
"
```

```bash
uv run pytest
uv run python tools/checks/check_pitfalls.py --file scratch/submission_baseline.csv
```
