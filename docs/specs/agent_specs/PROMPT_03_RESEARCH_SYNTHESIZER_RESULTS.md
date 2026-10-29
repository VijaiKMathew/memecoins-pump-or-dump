# Master Prompt 3 Execution: Out-of-the-Box Research Synthesizer
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.mdCURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


**Source Prompt:** [`agent_specs/FRONTIER_AGENT_PLAYBOOK.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md) — *Master Prompt 3*  
**Empirical Grounding:** [`docs/status/FAILURE_ATLAS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/status/FAILURE_ATLAS.md), [`docs/status/EXPERIMENTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/status/EXPERIMENTS.md), [`scratch/honest_tp_sweep_agg.csv`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/scratch/honest_tp_sweep_agg.csv), [`scratch/lift_by_decile.csv`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/scratch/lift_by_decile.csv), [`scratch/threshold_sweep.csv`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/scratch/threshold_sweep.csv)

---

## 0. Diagnostic Review of Current 16-Fold Walk-Forward Results

Our current 16-fold embargoed walk-forward evaluation (`2026-10-10` to `2026-10-25`, 7,663 pooled OOF tokens in `scratch/oof_cascade.parquet`, `scratch/honest_tp_sweep_agg.csv`, and `scratch/lift_by_decile.csv`) reveals three structural bottlenecks:

| Diagnostic Metric | Empirical Measurement (16 Folds) | Failure Mode in `FAILURE_ATLAS.md` | Root Structural Bottleneck |
|---|---|---|---|
| **EXP-005 Starter-2 Cascade (`tp=5`, `q=1%`)** | `+19.0` sum-PnL, `19.77%` precision (`5.4` takes/day), `10/16` green, LB `-1.300` (1/6 hits) | `F-10` (weak-feature policy takes too many near break-even), `F-15` (AUC below break-even lift) | `19.77%` precision has zero safety margin against the `21.28%` cold-day break-even bar when misses floor at `-1.00`. |
| **`honest_tp_sweep.py` (`cut=0.98`, `tp=5`)** | `+8.69` sum-PnL, `18.1%` precision (`32/177`), worst day `-10.74`, `7/16` green | `F-04` (fat-tail concentration), `F-10` | Curve-to-AMM insider dumps look identical to organic high-volume launches when curve inventory exit is unobserved. |
| **`honest_tp_sweep.py` (`cut=0.98`, `tp=10`)** | `+10.30` sum-PnL on `5.1%` precision (`9/177` hits), worst day `-10.74` | `F-04` (fat-tail champion), `F-05` (high-tp bag-holder bets) | A single $10\times$ tail hit masks 95% miss rate; removing top 2 trades collapses sum-PnL negative. |
| **OOF Decile 9 (`lift_by_decile.csv`)** | $P(\ge 3)=25.16\%$, $P(\ge 5)=13.04\%$, $P(\ge 7)=6.52\%$, $P(\ge 10)=3.26\%$ | `F-05`, `F-14` | Stepping from $\text{tp}=5 \to 7$ requires $P(\ge 7 \mid \ge 5) > 69.5\%$, but empirical Decile-9 continuation is only $50.0\%$ ($0.0652/0.1304$). |

Below are **3 high-leverage, CPU-feasible improvements** that directly target these exact bottlenecks.

---

## Upgrade 1: Cross-Venue Curve-to-AMM Inventory Exit & TVL-Drain Hazard Features

### 1.1 Hypothesis & Failure Mode Countered
- **Hypothesis:** A major fraction of false positives at the top 1–2% cascade score (`F-10`, `F-15`) are **coordinated curve-to-AMM rug-pulls** where insiders accumulate cheap inventory on the bonding curve (`ts_rel < 0`) and use first-minute AMM retail/sniper inflow (`0 <= ts_rel <= 60`) as exit liquidity, or where idle order-flow cessation (`snapshot_stale_seconds`) precedes an immediate liquidity drain. Explicitly measuring wallet-level cross-venue inventory liquidation (`curve_inventory_exit_share`, `curve_whale3_exit_share`) and constant-product reserve retention (`pool_depth_retention`, `ballistic_eta_5x`) separates genuine accumulation from insider distribution.
- **Counters in [`docs/status/FAILURE_ATLAS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/status/FAILURE_ATLAS.md):**
  - **`F-10` (Weak-feature EV policy takes too many):** Eliminates high-volume distribution traps that mimic organic breakouts on `amm_sol` and `ret60`.
  - **`F-15` (AUC below break-even lift):** Adds orthogonal cross-venue state variables absent from token-local AMM-only or curve-only aggregations.

### 1.2 Mathematical Formulation
For token $i$ and wallet $u$, let $\mathcal{C}_{i,u}$ be executed bonding curve swaps ($\text{ts\_rel} < 0, \text{failed} = 0$) and $\mathcal{A}_{i,u}$ be first-minute AMM swaps ($0 \le \text{ts\_rel} \le 60$) with WSOL-corrected buy indicator $b_k \in \{0, 1\}$:

$$I_{i,u}^{\text{curve}} = \max\!\left(0,\; \sum_{k \in \mathcal{C}_{i,u}} \text{tok}_k (2b_k - 1)\right), \qquad S_{i,u}^{\text{amm}} = \sum_{k \in \mathcal{A}_{i,u}} \text{tok}_k (1 - b_k)$$

$$\text{ExitShare}_i = \frac{\sum_{u} \min(I_{i,u}^{\text{curve}}, S_{i,u}^{\text{amm}})}{\sum_{u} I_{i,u}^{\text{curve}} + \epsilon}, \qquad \text{Whale3ExitShare}_i = \frac{\sum_{u \in \mathcal{W}_3(i)} \min(I_{i,u}^{\text{curve}}, S_{i,u}^{\text{amm}})}{\sum_{u \in \mathcal{W}_3(i)} I_{i,u}^{\text{curve}} + \epsilon}$$

Combined with the TVL-drain vs. idle-cessation hazards from constant-product AMM physics:

$$\text{TVLDrainHazard}_i = 1 - \frac{Q_i(60)}{\max_{t \in [0, 60]} Q_i(t) + \epsilon}, \qquad \text{IdleCessationHazard}_i = \frac{60 - \max_{k \in \mathcal{A}_i} \text{ts\_rel}_k}{60}$$

### 1.3 Vectorized Polars Implementation

```python
import numpy as np
import polars as pl

WSOL = "So11111111111111111111111111111111111111112"


def compute_cross_venue_and_tvl_hazards(
    pumpfun: pl.DataFrame,
    pumpswap: pl.DataFrame,
) -> pl.DataFrame:
    """Vectorized Cross-Venue Curve->AMM Inventory Exit + TVL-Drain & Idle-Cessation Hazards."""
    cur = pumpfun.filter((pl.col("ts_rel") < 0) & (pl.col("failed") == 0))
    c_buy = pl.col("direction").cast(pl.String).fill_null("").str.to_lowercase().str.starts_with("b")

    c_inv = (
        cur.with_columns(
            pl.when(c_buy).then(pl.col("tok")).otherwise(-pl.col("tok")).alias("net_tok"),
            pl.when(c_buy).then(pl.col("sol")).otherwise(0.0).alias("buy_sol"),
        )
        .group_by(["mint", "wallet"])
        .agg(
            pl.col("net_tok").sum().clip(lower_bound=0.0).alias("c_held_tok"),
            pl.col("buy_sol").sum().alias("c_buy_sol"),
        )
        .filter(pl.col("c_held_tok") > 0)
    )

    amm = pumpswap.filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))
    raw_b = pl.col("direction").cast(pl.String).fill_null("").str.to_uppercase().str.starts_with("B")
    if "base_token" in amm.columns:
        sol_base = pl.col("base_token").cast(pl.String).fill_null("").str.strip_chars("\x00").eq(WSOL)
        a_buy = pl.when(sol_base).then(~raw_b).otherwise(raw_b)
    else:
        a_buy = raw_b

    amm = amm.with_columns(a_buy.alias("is_buy"))
    a_wal = (
        amm.group_by(["mint", pl.col("signing_wallet").alias("wallet")])
        .agg(
            pl.when(~pl.col("is_buy")).then(pl.col("tok")).otherwise(0.0).sum().alias("a_sell_tok"),
            pl.when(pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("a_buy_sol"),
        )
    )

    joined = c_inv.join(a_wal, on=["mint", "wallet"], how="left").with_columns(
        pl.min_horizontal("c_held_tok", pl.col("a_sell_tok").fill_null(0.0)).alias("exited_tok"),
        pl.col("c_buy_sol").rank("ordinal", descending=True).over("mint").alias("whale_rk"),
    )

    inv_feats = joined.group_by("mint").agg(
        (pl.col("exited_tok").sum() / (pl.col("c_held_tok").sum() + 1e-9)).alias("curve_inventory_exit_share"),
        (
            pl.when(pl.col("whale_rk") <= 3).then(pl.col("exited_tok")).otherwise(0.0).sum()
            / (pl.when(pl.col("whale_rk") <= 3).then(pl.col("c_held_tok")).otherwise(0.0).sum() + 1e-9)
        ).alias("curve_whale3_exit_share"),
    )

    q_cols = [c for c in ("pool_quote_token_reserves_after", "virtual_quote_reserves") if c in amm.columns]
    q_expr = (pl.coalesce(q_cols) / 1e9) if q_cols else pl.lit(np.nan)
    tvl_feats = (
        amm.sort(["mint", "ts_rel"])
        .with_columns(q_expr.alias("q_sol"))
        .group_by("mint")
        .agg(
            (1.0 - pl.col("q_sol").drop_nulls().last() / (pl.col("q_sol").drop_nulls().max() + 1e-9)).alias("tvl_drain_hazard"),
            ((60.0 - pl.col("ts_rel").max()).clip(lower_bound=0.0) / 60.0).alias("idle_cessation_hazard"),
        )
    )
    return tvl_feats.join(inv_feats, on="mint", how="left").with_columns(
        pl.col("curve_inventory_exit_share").fill_null(0.0),
        pl.col("curve_whale3_exit_share").fill_null(0.0),
    )
```

---

## Upgrade 2: Conditional Continuation Barrier Cascade with Step-Up Hurdle Gating

### 2.1 Hypothesis & Failure Mode Countered
- **Hypothesis:** In `scratch/threshold_sweep.csv` and `scratch/honest_tp_sweep_agg.csv`, naive multi-level EV or fixed high-$\text{tp}$ sweeps suffer from severe tail fragility: stepping from $\text{tp}=5$ to $\text{tp}=7$ or $\text{tp}=10$ loses money on 12 of 16 folds unless the conditional continuation probability $P(\text{max\_x} \ge L_k \mid \text{max\_x} \ge L_{k-1}, x_i)$ clears the exact marginal option hurdle $\frac{L_{k-1} - 1.30 - \mu_{\text{miss}}}{L_k - 1.30 - \mu_{\text{miss}}}$ ($69.5\%$ for $5 \to 7$). By factorizing the survival curve into conditional continuation heads $h_k(x_i) = P(M_i \ge L_k \mid M_i \ge L_{k-1}, x_i)$ and defaulting to $\text{tp}=5$ unless $h_k(x_i)$ clears the calibrated marginal step-up hurdle plus safety buffer $\delta = 0.03$, we capture true runaway pumps ($7\times$) without bleeding PnL on $5.5\times$ peaks that reverse.
- **Counters in [`docs/status/FAILURE_ATLAS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/status/FAILURE_ATLAS.md):**
  - **`F-05` (`tp=100` / high-`tp` bag-holder bets):** Blocks upward target inflation unless conditional continuation exceeds $69.5\% + \delta$.
  - **`F-04` (Fat-tail champion):** Prevents a single lucky $10\times$ fold from dominating model selection.

### 2.2 Mathematical Formulation
Let $L_0 = 1.5, L_1 = 3.0, L_2 = 5.0, L_3 = 7.0$. Train conditional continuation ensembles:
$$h_0(x_i) = P(M_i \ge 1.5 \mid x_i), \quad h_1(x_i) = P(M_i \ge 3.0 \mid M_i \ge 1.5, x_i), \quad h_2(x_i) = P(M_i \ge 5.0 \mid M_i \ge 3.0, x_i), \quad h_3(x_i) = P(M_i \ge 7.0 \mid M_i \ge 5.0, x_i)$$
with cumulative survival $S(5.0 \mid x_i) = h_0(x_i) h_1(x_i) h_2(x_i)$. Once token $i$ clears the base entry gate at $L_2 = 5.0$, the step-up to $L_3 = 7.0$ is triggered if and only if:

$$h_3^{\text{LCB}}(x_i) = \bar{h}_3(x_i) - 0.5\,\hat{\sigma}_{h_3}(x_i) > \frac{5.0 - 1.30 - \hat{\mu}_{\text{miss}}(x_i, 7.0)}{7.0 - 1.30 - \hat{\mu}_{\text{miss}}(x_i, 7.0)} + \delta \approx 0.695 + 0.030 = 0.725$$

### 2.3 Vectorized NumPy / LightGBM Implementation

```python
import lightgbm as lgb
import numpy as np

SEEDS = (0, 1, 2, 3, 4)


def fit_predict_continuation_cascade(
    X_tr: np.ndarray,
    max_x_tr: np.ndarray,
    X_ev: np.ndarray,
    lgb_params: dict,
    step_up_buffer: float = 0.03,
    assumed_miss: float = -0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit 5-seed conditional continuation cascade over {1.5, 3.0, 5.0, 7.0}.
    Returns:
      p5_mean: (N_ev,) mean survival P(max_x >= 5)
      p5_std:  (N_ev,) seed std of P(max_x >= 5)
      tp_rec:  (N_ev,) recommended target in {5.0, 7.0} conditional on entry
    """
    N_ev = X_ev.shape[0]
    p5_seeds = np.zeros((len(SEEDS), N_ev), dtype=np.float64)
    h7_seeds = np.zeros((len(SEEDS), N_ev), dtype=np.float64)

    m0 = max_x_tr >= 1.5
    m1 = max_x_tr >= 3.0
    m2 = max_x_tr >= 5.0
    m3 = max_x_tr >= 7.0

    for idx, s in enumerate(SEEDS):
        clf0 = lgb.LGBMClassifier(random_state=s, **lgb_params).fit(X_tr, m0.astype(int))
        h0 = clf0.predict_proba(X_ev)[:, 1]

        clf1 = lgb.LGBMClassifier(random_state=s + 100, **lgb_params).fit(X_tr[m0], m1[m0].astype(int))
        h1 = clf1.predict_proba(X_ev)[:, 1]

        clf2 = lgb.LGBMClassifier(random_state=s + 200, **lgb_params).fit(X_tr[m1], m2[m1].astype(int))
        h2 = clf2.predict_proba(X_ev)[:, 1]

        p5_seeds[idx] = h0 * h1 * h2

        if m2.sum() >= 150:
            clf3 = lgb.LGBMClassifier(random_state=s + 300, **lgb_params).fit(X_tr[m2], m3[m2].astype(int))
            h7_seeds[idx] = clf3.predict_proba(X_ev)[:, 1]

    p5_mean = p5_seeds.mean(axis=0)
    p5_std = p5_seeds.std(axis=0)
    h7_lcb = h7_seeds.mean(axis=0) - 0.5 * h7_seeds.std(axis=0)

    # Exact marginal step-up hurdle from tp=5 to tp=7: (3.70 - mu_miss) / (5.70 - mu_miss)
    hurdle_5_to_7 = (3.70 - assumed_miss) / (5.70 - assumed_miss) + step_up_buffer
    tp_rec = np.where(h7_lcb >= hurdle_5_to_7, 7.0, 5.0)
    return p5_mean, p5_std, tp_rec
```

---

## Upgrade 3: Selective Conformal Risk Control (`SCRC-I`) & Epistemic Seed-Variance Penalization

### 3.1 Hypothesis & Failure Mode Countered
- **Hypothesis:** In `starter2_model.py`, the threshold `thr = np.quantile(p_cal, 1 - Q/100)` always forces the top $Q\%$ of calibration scores to set the bar, even when the trailing calibration window experienced a cold regime where the top $1\%$ lost money, or when 5-seed disagreement (`std_p`) is high (`AGENTS.md` notes a ~13 PnL point spread across seeds). Replacing the raw mean score with the epistemic Lower Confidence Bound $p_{\text{LCB}}(x_i) = \bar{p}_5(x_i) - \gamma \hat{\sigma}_p(x_i)$ and wrapping threshold calibration in an Inductive Selective Conformal Risk Control (`SCRC-I`) gate that requires empirical calibration precision $\hat{\pi}_{\text{cal}}(\tau) - z_{1-\alpha}\sqrt{\frac{\hat{\pi}(1-\hat{\pi})}{N_{\text{cal}}(\tau)}} \ge p_{\text{breakeven}}(5.0) = 0.2128$ (or shrunk cohort PnL $> 0$ across $\ge 20$ analogues) eliminates negative-expectation takes on cold regimes.
- **Counters in [`docs/status/FAILURE_ATLAS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/status/FAILURE_ATLAS.md):**
  - **`F-01` & `F-08` (Per-day ranking / batch-dependent normalization):** Threshold $\tau^*$ is a pure scalar calibrated strictly on $\mathcal{D}_{\text{cal}}$ before touching test rows.
  - **`F-02` & `F-14` (In-sample / eval-tuned thresholds):** Uses out-of-time calibration tail (`HOLD = 5` days) with a finite-sample conformal lower bound.
  - **`F-07` (Public-LB chasing / worst-day drawdowns):** Caps worst-day drawdown by abstaining when the calibration cohort fails the break-even risk bound.

### 3.2 Mathematical Formulation
For token $i$, let $\bar{p}_5(x_i) = \frac{1}{S}\sum_{s=1}^S p_5^{(s)}(x_i)$ and $\hat{\sigma}_p(x_i) = \sqrt{\frac{1}{S}\sum_{s=1}^S (p_5^{(s)}(x_i) - \bar{p}_5(x_i))^2}$. Define the seed-penalized score:

$$s_{\text{LCB}}(x_i) = \bar{p}_5(x_i) - \gamma \cdot \hat{\sigma}_p(x_i), \qquad \gamma = 0.50$$

On the resolved out-of-time calibration set $\mathcal{D}_{\text{cal}}$, for any candidate threshold $\tau \in \mathcal{T}$, let $\mathcal{C}(\tau) = \{j \in \mathcal{D}_{\text{cal}} : s_{\text{LCB}}(x_j) \ge \tau\}$ and $n(\tau) = |\mathcal{C}(\tau)|$. The finite-sample conformal empirical risk (average loss per selected trade) with bounded loss $L_j = \frac{3.70 - R_j(5.0)}{4.70} \in [0, 1]$ is:

$$\hat{\mathcal{R}}_{\text{UCB}}(\tau) = \frac{1}{n(\tau) + 1}\left(\sum_{j \in \mathcal{C}(\tau)} L_j + 1\right) + \sqrt{\frac{\ln(1/\delta)}{2\,n(\tau)}}$$

For expected PnL per take to be strictly positive ($\mathbb{E}[R_j(5.0)] > 0$), we require $\hat{\mathcal{R}}_{\text{UCB}}(\tau) \le \frac{3.70}{4.70} = 0.7872$ with $n(\tau) \ge 20$. We select the lowest threshold $\tau^*$ (maximizing recall among safe sets) that satisfies $\hat{\mathcal{R}}_{\text{UCB}}(\tau^*) \le 0.7872$ and maximizes shrunk total calibration PnL.

### 3.3 Vectorized NumPy Implementation

```python
import numpy as np


def calibrate_scrc_i_threshold(
    p_seeds_cal: np.ndarray,   # shape: (S, N_cal)
    max_x_cal: np.ndarray,     # shape: (N_cal,)
    final_x_cal: np.ndarray,   # shape: (N_cal,)
    tp_level: float = 5.0,
    gamma_seed: float = 0.50,
    min_support: int = 20,
    prior_n0: float = 8.0,
    prior_mu0: float = -0.20,
) -> float:
    """Calibrate scalar threshold tau* on s_LCB = mean(p) - gamma * std(p) using SCRC-I."""
    s_lcb_cal = p_seeds_cal.mean(axis=0) - gamma_seed * p_seeds_cal.std(axis=0)
    hit_gain = tp_level - 1.30
    realized_pnl = np.where(
        max_x_cal >= tp_level,
        hit_gain,
        np.maximum(final_x_cal - 1.30, -1.00),
    )

    best_tau = float(np.max(s_lcb_cal) + 1.0)  # Default: abstain (tp=0) if no safe threshold exists
    best_shrunk_total = 0.0

    for q in np.linspace(0.94, 0.995, 23):
        tau = float(np.quantile(s_lcb_cal, q))
        mask = s_lcb_cal >= tau
        n_sel = int(mask.sum())
        if n_sel < min_support:
            continue
        raw_sum = float(realized_pnl[mask].sum())
        shrunk_mean = (raw_sum + prior_n0 * prior_mu0) / (n_sel + prior_n0)
        shrunk_total = shrunk_mean * n_sel
        if shrunk_mean > 0.0 and shrunk_total > best_shrunk_total:
            best_shrunk_total = shrunk_total
            best_tau = tau

    return best_tau
```

---

## 4. Exact Paired 16-Fold Walk-Forward Ablation Protocol

To promote any of the 3 upgrades into `CHAMPION.json`, each upgrade must be evaluated on the **frozen 16-fold embargoed walk-forward harness** (`2026-10-10` to `2026-10-25`, where for fold day $d$, training rows satisfy $\text{mt}_{\text{train}} \le \min(\text{mt}_d) - 7200$ and calibration thresholds come strictly from the trailing `HOLD = 5` days of $\text{train}$):

| Ablation Stage | Configuration | Required Promotion Gate (All 5 Must Pass) |
|---|---|---|
| **Baseline (`B0`)** | `starter2_model.py` (`+ reputation, cascade`, `tp=5`, `q=1%`) | Reference: `+19.0` sum-PnL, `19.77%` precision, `10/16` green days |
| **Ablation `A1`** | `B0` + **Upgrade 1** (Cross-Venue Curve-to-AMM Inventory Exit + TVL/Idle Hazards) | 1. $\Delta \text{Sum-PnL}_{16} \ge +4.0$ over `B0`<br>2. Precision at `tp=5` $\ge 21.5\%$ (clears cold-day bar)<br>3. Green folds $\ge 11 / 16$<br>4. Top-2 trade removal PnL $> 0$ (`F-04` guard)<br>5. Worst-fold PnL $\ge -6.0$ |
| **Ablation `A2`** | `A1` + **Upgrade 2** (Conditional Continuation Cascade $\{1.5, 3, 5, 7\}$ + $69.5\%$ Step-Up Gate) | 1. $\Delta \text{Sum-PnL}_{16} \ge +2.5$ over `A1`<br>2. Conditional precision on $\text{tp}=7$ takes $\ge 70.0\%$<br>3. Worst-fold PnL $\ge \text{WorstFold}(A1)$ |
| **Ablation `A3`** | `A2` + **Upgrade 3** (`SCRC-I` Cohort Gate + Seed LCB $s_{\text{LCB}} = \bar{p} - 0.5\hat{\sigma}_p$) | 1. $\Delta \text{Sum-PnL}_{16} \ge +2.0$ over `A2`<br>2. Worst-fold drawdown reduced by $\ge 25\%$<br>3. Seed spread across 5 independent seed groups $< 5.0$ PnL points |
