# Master Prompt 1 Execution: Quantitative Strategist & Asymmetric Payoff Modeler
> **Current state:** [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.mdCURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. Where this document disagrees with it, CURRENT_STATE wins.


**Source Prompt:** [`agent_specs/FRONTIER_AGENT_PLAYBOOK.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/specs/agent_specs/FRONTIER_AGENT_PLAYBOOK.md) — *Master Prompt 1*  
**Role:** Chief Quantitative Strategist (`memecoins-pump-or-dump`)  
**Empirical Grounding:** [`docs/status/EXPERIMENTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/status/EXPERIMENTS.md), [`scratch/lift_by_decile.csv`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/scratch/lift_by_decile.csv), [`scratch/threshold_sweep.csv`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/scratch/threshold_sweep.csv), [`scratch/honest_tp_sweep_agg.csv`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/scratch/honest_tp_sweep_agg.csv)

---

## 1. Competing-Risks Survival Cascade & Conditional Miss-Recovery Regressor

### 1.1 Exact Payoff Decomposition Across Barrier Grid $\mathcal{L}$

At decision timestamp $t_i = \text{mt}_i + 60\text{s}$, the trading policy selects action $a_i = \text{tp}_i \in \{0\} \cup [3, 100]$. Let $M_i = \text{max\_x}_i$ denote the sustained post-entry maximum multiple in $(\text{mt}_i + 60, \text{mt}_i + 3660]$ (after trimming the top $\max(1\%, 1)$ trades) and $F_i = \text{final\_x}_i$ denote the terminal 60-minute multiple.

For any non-zero target level $L \in \mathcal{L}_{\text{trade}} = \{3.0, 4.0, 5.0, 7.0, 10.0\}$ and round-trip friction $c = 0.30$ (so $1 + c = 1.30$), the realized payoff is:

$$R_i(L) = (L - 1.30)\,\mathbb{I}(M_i \ge L) + \max(F_i - 1.30, -1.00)\,\mathbb{I}(M_i < L)$$

Define the conditional miss-recovery variable $Y_i^{\text{miss}} = \max(F_i - 1.30, -1.00) \in [-1.00, L - 1.30)$. Taking the conditional expectation given the information filtration $\mathcal{F}_{t_i}$ observable at $\text{mt}_i + 60\text{s}$:

$$\text{EV}_{\text{struct}}(x_i, L) = \underbrace{P(M_i \ge L \mid x_i)}_{\text{Survival Probability } S(L \mid x_i)} \cdot (L - 1.30) + \underbrace{\big(1 - P(M_i \ge L \mid x_i)\big)}_{\text{Miss Probability}} \cdot \underbrace{\mathbb{E}\big[\max(F_i - 1.30, -1.00) \mid M_i < L, x_i\big]}_{\mu_{\text{miss}}(x_i, L)}$$

### 1.2 Competing-Risks Discrete Hazard Factorization Over $L \in \{1.5, 3.0, 4.0, 5.0, 7.0, 10.0\}$

Fitting independent binary classifiers $P(M_i \ge L \mid x_i)$ fails for two reasons documented in [`AGENTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/AGENTS.md) and [`docs/status/EXPERIMENTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/status/EXPERIMENTS.md):
1. **Unconditional class imbalance & early-death contamination:** ~65% of migrated tokens die immediately below $1.5\times$ via instant dev/sniper liquidity drains (`alive = False`), which dominates tree splits if not separated first.
2. **Non-monotonic tail crossings:** Independent classifiers frequently output $P(M_i \ge 10) > P(M_i \ge 5)$ in sparse high-score leaves, causing upward-biased `argmax` selection of $\text{tp}=10$ where actual precision is $3.7\%–5.2\%$ (`scratch/threshold_sweep.csv`).

Let the ordered barrier sequence be $L_0 = 1.5 < L_1 = 3.0 < L_2 = 4.0 < L_3 = 5.0 < L_4 = 7.0 < L_5 = 10.0$. By the law of total probability over nested survival events $\{M_i \ge L_k\} \subset \{M_i \ge L_{k-1}\}$:

$$S(L_k \mid x_i) = P(M_i \ge L_0 \mid x_i) \prod_{m=1}^{k} P(M_i \ge L_m \mid M_i \ge L_{m-1}, x_i) = h_0(x_i) \prod_{m=1}^{k} h_m(x_i)$$

where:
- **Stage 0 (`alive` Gate, $L_0 = 1.5$):** $h_0(x_i) = P(M_i \ge 1.5 \mid x_i)$ is trained on all resolved training tokens $\mathcal{D}_{\text{train}}$, separating organic order-flow continuation from instant post-migration rug-pulls.
- **Stage $m \in \{1, \dots, 5\}$ (Conditional Continuation Hazards):** $h_m(x_i) = P(M_i \ge L_m \mid M_i \ge L_{m-1}, x_i)$ (or conditioned on the `alive` cohort $M_i \ge 1.5$ when sample size $N_{k-1} < 500$, with product chain enforcement) is trained on the surviving cohort without `scale_pos_weight = auto`.

### 1.3 Step-Up Marginal EV Hurdle Condition ($L_{k-1} \to L_k$)

Suppose a token already clears the entry hurdle at $L_{k-1}$. Stepping up the target from $L_{k-1}$ to $L_k$ forfeits the guaranteed hit gain $(L_{k-1} - 1.30)$ on paths where $L_{k-1} \le M_i < L_k$, exchanging it for the miss recovery $\mu_{\text{miss}}(x_i, L_k) \approx -0.75$, while gaining $(L_k - L_{k-1})$ on paths where $M_i \ge L_k$:

$$\text{EV}(x_i, L_k) > \text{EV}(x_i, L_{k-1}) \iff h_k(x_i) = P(M_i \ge L_k \mid M_i \ge L_{k-1}, x_i) > \frac{L_{k-1} - 1.30 - \mu_{\text{miss}}(x_i, L_k)}{L_k - 1.30 - \mu_{\text{miss}}(x_i, L_k)}$$

| Step-Up Transition | Hit Gain at $L_{k-1}$ | Hit Gain at $L_k$ | Required Conditional Continuation $h_k(x_i)$ ($\mu_{\text{miss}} = -0.75$) | Required Conditional Continuation $h_k(x_i)$ (Cold Day $\mu_{\text{miss}} = -1.00$) | Empirical Top-Decile OOF $h_k$ (`lift_by_decile.csv`) |
|---|---|---|---|---|---|
| $3.0 \to 4.0$ | $+1.70$ | $+2.70$ | $2.45 / 3.45 = \mathbf{71.01\%}$ | $2.70 / 3.70 = \mathbf{72.97\%}$ | $0.1930 / 0.2516 = 76.71\%$ |
| $4.0 \to 5.0$ | $+2.70$ | $+3.70$ | $3.45 / 4.45 = \mathbf{77.53\%}$ | $3.70 / 4.70 = \mathbf{78.72\%}$ | $0.1304 / 0.1930 = 67.56\%$ |
| $5.0 \to 7.0$ | $+3.70$ | $+5.70$ | $4.45 / 6.45 = \mathbf{68.99\%}$ | $4.70 / 6.70 = \mathbf{70.15\%}$ | $0.0652 / 0.1304 = 50.00\%$ |
| $7.0 \to 10.0$ | $+5.70$ | $+8.70$ | $6.45 / 9.45 = \mathbf{68.25\%}$ | $6.70 / 9.70 = \mathbf{69.07\%}$ | $0.0326 / 0.0652 = 50.00\%$ |

**Diagnostic Proof from `scratch/lift_by_decile.csv`:** Even in Decile 9 (top 10% of cascade scores), the empirical conditional continuation from $5\times \to 7\times$ is exactly $0.0652 / 0.1304 = 50.0\%$—well below the $69.0\%–70.2\%$ step-up hurdle. Thus, $\text{tp} = 5$ dominates $\text{tp} \in \{7, 10\}$ on expected value unless the conditional continuation probability specifically exceeds $69.5\%$.

### 1.4 Conditional Miss-Recovery Regressor $\mu_{\text{miss}}(x_i, L)$

For each tradeable barrier $L \in \{3.0, 4.0, 5.0, 7.0, 10.0\}$, we fit a heavily regularized Huber/L2 regressor on the historical miss subset $\mathcal{D}_{\text{miss}}(L) = \{j \in \mathcal{D}_{\text{train}} : M_j < L\}$:
- **Target:** $y_j^{\text{miss}} = \max(\text{final\_x}_j - 1.30, -1.00)$
- **Clipping Guard:** Predictions are hard-clipped to $[-1.00, -0.50]$:
  $$\hat{\mu}_{\text{miss}}(x_i, L) = \text{clip}\big(f_{\text{miss}, L}(x_i),\, -1.00,\, -0.50\big)$$
  Clipping the upper bound at $-0.50$ prevents an optimistic miss regressor from convincing the policy that a failed trade is "nearly free," enforcing a minimum downside penalty of $-0.50$ SOL on every missed target.

---

## 2. Regularized Out-of-Time Platt Calibration & Strict Monotonicity Projection

### 2.1 Shared-Slope + Shrunk-Intercept Out-of-Time Logit Objective

Tree ensemble probabilities on non-stationary memecoin regimes suffer from both **overconfidence in the tails** ($a < 1$) and **base-rate drift** ($b_L \ne 0$) over the trailing days. Let $\mathcal{D}_{\text{cal}}$ be the held-out trailing resolved calibration window (e.g., last $H = 5$ training days where $\text{mt}_{\text{old}} \le \min(\text{mt}_{\text{cal}}) - 3600 - 3600$).

For raw uncalibrated survival probabilities $\tilde{p}_{i, L} \in [\epsilon, 1-\epsilon]$ ($\epsilon = 10^{-6}$) on $i \in \mathcal{D}_{\text{cal}}$, define the logit $z_{i, L} = \log\frac{\tilde{p}_{i, L}}{1 - \tilde{p}_{i, L}}$. We parameterize the calibrated probability across all levels $L \in \mathcal{L}_{\text{trade}}$ with a **shared slope $a > 0$** and **per-level intercepts $\{b_L\}_{L \in \mathcal{L}_{\text{trade}}}$**:

$$\hat{p}_{i, L}(a, b_L) = \sigma(a \cdot z_{i, L} + b_L) = \frac{1}{1 + \exp(-(a \cdot z_{i, L} + b_L))}$$

We minimize the L2-regularized cross-entropy objective on $\mathcal{D}_{\text{cal}}$:

$$\mathcal{J}(a, \mathbf{b}) = -\sum_{L \in \mathcal{L}_{\text{trade}}} \sum_{i \in \mathcal{D}_{\text{cal}}} \Big[ y_{i, L}\log \hat{p}_{i, L} + (1 - y_{i, L})\log(1 - \hat{p}_{i, L}) \Big] + \lambda_a (a - 1)^2 + \lambda_b \sum_{L \in \mathcal{L}_{\text{trade}}} b_L^2$$

with $\lambda_a = 40.0$, $\lambda_b = 20.0$, and box bounds $a \in [0.25, 2.50]$, $b_L \in [-2.50, 2.50]$.

### 2.2 Why Shared Slope + Isotonic/Cumulative-Minimum Projection Guarantees Monotonicity

1. **Order-Preserving Logit Rescaling:** Because the cascade product $\tilde{p}_{i, L_1} \ge \tilde{p}_{i, L_2} \ge \dots \ge \tilde{p}_{i, L_5}$ is non-increasing in $L$, its logits satisfy $z_{i, L_1} \ge z_{i, L_2} \ge \dots \ge z_{i, L_5}$. Multiplying by a single shared $a > 0$ preserves logit ordering across levels.
2. **Exact Post-Intercept Monotonicity Projection:** Because per-level intercepts $b_L$ can slightly perturb ordering when sample counts at $L=10$ are small, we apply the $L_\infty$-optimal cumulative minimum projection across the ordered levels:

$$\hat{p}_{i, L_k}^{\text{mono}} = \min_{1 \le m \le k} \sigma(a^* z_{i, L_m} + b_{L_m}^*) \quad \forall k \in \{1, \dots, 5\}$$

This guarantees $\hat{p}_{i, 3}^{\text{mono}} \ge \hat{p}_{i, 4}^{\text{mono}} \ge \hat{p}_{i, 5}^{\text{mono}} \ge \hat{p}_{i, 7}^{\text{mono}} \ge \hat{p}_{i, 10}^{\text{mono}}$ for every token $i$ with zero test-batch dependence.

---

## 3. Dual-Estimator Consensus & Selective Conformal Risk Control (`SCRC-I`) Gate

### 3.1 Estimator 2: Direct Action-Reward Critic ($\text{EV}_{\text{direct}}(x_i, L)$)

Structural decomposition ($\hat{p}_{i, L} \cdot (L - 1.3) + (1 - \hat{p}_{i, L})\hat{\mu}_{\text{miss}}$) can suffer from error amplification when $\hat{p}_{i, L}$ and $\hat{\mu}_{\text{miss}}(x_i, L)$ have correlated estimation errors. To counter this, we train a second, structurally independent **Direct Action-Reward Critic** $g_L^{(s)}(x_i)$ across seeds $s \in \{0, 1, 2, 3, 4\}$ directly on the realized per-token payoff $R_{j}(L) \in [-1.00, L - 1.30]$ using a Huber loss ($\alpha_{\text{huber}} = 1.35$) and exponential recency sample weights $w_j = \exp(-\ln(2)\,\Delta t_j / (10\text{ days}))$:

$$\widehat{\text{EV}}_{\text{direct}}^{(s)}(x_i, L) = g_L^{(s)}(x_i), \qquad \widehat{\text{EV}}_{\text{struct}}^{(s)}(x_i, L) = \hat{p}_{i, L}^{\text{mono},(s)}(L - 1.30) + \big(1 - \hat{p}_{i, L}^{\text{mono},(s)}\big)\hat{\mu}_{\text{miss}}^{(s)}(x_i, L)$$

### 3.2 Epistemic Seed-Variance Lower Confidence Bound (LCB)

For each candidate level $L \in \mathcal{L}_{\text{trade}}$ and seed $s \in \{1, \dots, S\}$ ($S=5$), define the blended seed EV:

$$E_{i, L}^{(s)} = \frac{1}{2}\widehat{\text{EV}}_{\text{struct}}^{(s)}(x_i, L) + \frac{1}{2}\widehat{\text{EV}}_{\text{direct}}^{(s)}(x_i, L)$$

Let $\bar{E}_{i, L} = \frac{1}{S}\sum_{s=1}^S E_{i, L}^{(s)}$ and $\hat{\sigma}_{i, L} = \sqrt{\frac{1}{S}\sum_{s=1}^S (E_{i, L}^{(s)} - \bar{E}_{i, L})^2}$ be the epistemic seed mean and standard deviation. Following the competition rule in [`AGENTS.md`](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/AGENTS.md) (*"When seed spread exceeds gaps between configs, do not promote"*), we penalize token-level epistemic disagreement via the Lower Confidence Bound:

$$\text{LCB}(x_i, L) = \bar{E}_{i, L} - \gamma_{\text{seed}} \cdot \hat{\sigma}_{i, L}, \qquad \gamma_{\text{seed}} = 0.50$$

### 3.3 Per-Token Inductive Selective Conformal Risk Control (`SCRC-I`) Gate

On the resolved out-of-time calibration set $\mathcal{D}_{\text{cal}}$, we calibrate scalar thresholds $(\tau_{\text{struct}}^*(L), \tau_{\text{direct}}^*(L), \tau_{\text{lcb}}^*(L))$ so that the selected calibration cohort $\mathcal{C}_L(\tau) \subset \mathcal{D}_{\text{cal}}$ satisfies three strict risk-control conditions:

1. **Dual-Critic Scalar Hurdle Agreement:**
   $$\overline{\text{EV}}_{\text{struct}}(x_i, L) \ge \tau_{\text{struct}}^*(L) \quad \text{AND} \quad \overline{\text{EV}}_{\text{direct}}(x_i, L) \ge \tau_{\text{direct}}^*(L)$$
2. **Epistemic Seed LCB Margin:**
   $$\text{LCB}(x_i, L) = \bar{E}_{i, L} - 0.50 \cdot \hat{\sigma}_{i, L} \ge \tau_{\text{lcb}}^*(L) > 0$$
3. **Minimum Analogue Support & Shrunk Calibration Cohort Profitability (`SCRC-I` Abstention Guard):**
   For any candidate threshold tuple $\boldsymbol{\tau}_L$, define the calibration analogue set:
   $$\mathcal{A}_{\text{cal}}(x_i, L) = \big\{ j \in \mathcal{D}_{\text{cal}} : \overline{\text{EV}}_{\text{struct}}(x_j, L) \ge \tau_{\text{struct}}^*(L) \;\wedge\; \overline{\text{EV}}_{\text{direct}}(x_j, L) \ge \tau_{\text{direct}}^*(L) \;\wedge\; \text{LCB}(x_j, L) \ge \text{LCB}(x_i, L) \big\}$$
   Let $N_{\text{cal}}(x_i, L) = |\mathcal{A}_{\text{cal}}(x_i, L)|$ (or at the calibrated threshold level, $N_{\text{cal}}(\boldsymbol{\tau}_L) = |\mathcal{C}_L(\boldsymbol{\tau}_L)|$). Define the Empirical-Bayes shrunk cohort PnL with conservative prior $\mu_0 = -0.25$ and pseudocount $n_0 = 10$:
   $$\widehat{\text{PnL}}_{\text{shrunk}}(\boldsymbol{\tau}_L) = \frac{\sum_{j \in \mathcal{C}_L(\boldsymbol{\tau}_L)} R_j(L) + n_0 \cdot \mu_0}{N_{\text{cal}}(\boldsymbol{\tau}_L) + n_0}$$
   **Hard Abstention Rule:** If $N_{\text{cal}}(\boldsymbol{\tau}_L) < 20$ OR $\widehat{\text{PnL}}_{\text{shrunk}}(\boldsymbol{\tau}_L) \le 0$, then level $L$ is **inadmissible** ($\mathcal{I}_L = 0$), and if all levels $L \in \mathcal{L}_{\text{trade}}$ are inadmissible (or fail the per-token gates), the policy **abstains with $\text{tp}_i = 0$**.

When one or more levels $L \in \mathcal{L}_{\text{trade}}$ pass all three gates for token $i$, the optimal batch-invariant action is:

$$\text{tp}_i^* = \begin{cases} \arg\max_{L \in \mathcal{L}_{\text{pass}}(x_i)} \text{LCB}(x_i, L) & \text{if } \mathcal{L}_{\text{pass}}(x_i) \ne \emptyset \\ 0 & \text{otherwise} \end{cases}$$

---

## 4. Reference Production Implementation (`Python / NumPy / SciPy / LightGBM`)

```python
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

BARRIER_GRID = (1.5, 3.0, 4.0, 5.0, 7.0, 10.0)
TRADE_LEVELS = (3.0, 4.0, 5.0, 7.0, 10.0)
SEEDS = (0, 1, 2, 3, 4)
COST = 0.30


def fit_platt_monotonic(
    raw_probs_cal: np.ndarray,
    max_x_cal: np.ndarray,
    levels: tuple[float, ...] = TRADE_LEVELS,
    lam_a: float = 40.0,
    lam_b: float = 20.0,
) -> tuple[float, np.ndarray]:
    """Fit shared-slope + L2-shrunk per-level intercept Platt calibration on OOF/cal rows."""
    eps = 1e-6
    Z = logit(np.clip(raw_probs_cal, eps, 1.0 - eps))  # shape: (N_cal, K)
    Y = np.column_stack([(max_x_cal >= L).astype(np.float64) for L in levels])
    K = len(levels)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a = params[0]
        b = params[1:]
        logits = a * Z + b[None, :]
        P = expit(logits)
        # Binary cross-entropy + L2 shrinkage around (a=1, b=0)
        nll = -np.sum(Y * np.log(np.clip(P, eps, 1.0)) + (1.0 - Y) * np.log(np.clip(1.0 - P, eps, 1.0)))
        reg = lam_a * ((a - 1.0) ** 2) + lam_b * float(np.sum(b ** 2))
        diff = P - Y
        grad_a = float(np.sum(diff * Z)) + 2.0 * lam_a * (a - 1.0)
        grad_b = np.sum(diff, axis=0) + 2.0 * lam_b * b
        return float(nll + reg), np.concatenate([[grad_a], grad_b])

    x0 = np.concatenate([[1.0], np.zeros(K)])
    bounds = [(0.25, 2.50)] + [(-2.50, 2.50)] * K
    res = minimize(loss_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds)
    return float(res.x[0]), res.x[1:].astype(np.float64)


def apply_platt_monotonic(
    raw_probs: np.ndarray,
    a: float,
    b: np.ndarray,
) -> np.ndarray:
    """Apply shared-slope Platt calibration and enforce strict survival monotonicity."""
    eps = 1e-6
    Z = logit(np.clip(raw_probs, eps, 1.0 - eps))
    P_cal = expit(a * Z + b[None, :])
    return np.minimum.accumulate(P_cal, axis=1)


def scrc_i_calibrate_and_decide(
    ev_struct_cal: np.ndarray,   # (N_cal, S, K)
    ev_direct_cal: np.ndarray,   # (N_cal, S, K)
    max_x_cal: np.ndarray,       # (N_cal,)
    final_x_cal: np.ndarray,     # (N_cal,)
    ev_struct_test: np.ndarray,  # (N_test, S, K)
    ev_direct_test: np.ndarray,  # (N_test, S, K)
    levels: tuple[float, ...] = TRADE_LEVELS,
    gamma_seed: float = 0.50,
    min_analogues: int = 20,
    prior_n0: float = 10.0,
    prior_mu0: float = -0.25,
) -> np.ndarray:
    """Per-token SCRC-I decision gate with strict batch invariance."""
    K = len(levels)
    N_test = ev_struct_test.shape[0]

    # Blend across structural and direct critics per seed
    blend_cal = 0.5 * ev_struct_cal + 0.5 * ev_direct_cal
    lcb_cal = blend_cal.mean(axis=1) - gamma_seed * blend_cal.std(axis=1)
    s_mean_cal = ev_struct_cal.mean(axis=1)
    d_mean_cal = ev_direct_cal.mean(axis=1)

    blend_test = 0.5 * ev_struct_test + 0.5 * ev_direct_test
    lcb_test = blend_test.mean(axis=1) - gamma_seed * blend_test.std(axis=1)
    s_mean_test = ev_struct_test.mean(axis=1)
    d_mean_test = ev_direct_test.mean(axis=1)

    admissible_lcb = np.full((N_test, K), -np.inf, dtype=np.float64)

    for k, L in enumerate(levels):
        # Realized payoff on calibration set for level L
        hit_cal = max_x_cal >= L
        miss_pay_cal = np.maximum(final_x_cal - (1.0 + COST), -1.0)
        realized_cal = np.where(hit_cal, L - (1.0 + COST), miss_pay_cal)

        # Candidate quantile grid on calibration set only
        best_shrunk = -np.inf
        best_thr = None
        for q in (0.95, 0.96, 0.97, 0.98, 0.985, 0.99):
            t_s = max(0.05, float(np.quantile(s_mean_cal[:, k], q)))
            t_d = max(0.05, float(np.quantile(d_mean_cal[:, k], q)))
            t_l = max(0.10, float(np.quantile(lcb_cal[:, k], q)))
            mask = (s_mean_cal[:, k] >= t_s) & (d_mean_cal[:, k] >= t_d) & (lcb_cal[:, k] >= t_l)
            n_coh = int(mask.sum())
            if n_coh < min_analogues:
                continue
            shrunk_pnl = ( float(realized_cal[mask].sum()) + prior_n0 * prior_mu0 ) / (n_coh + prior_n0)
            if shrunk_pnl > 0.0 and shrunk_pnl > best_shrunk:
                best_shrunk = shrunk_pnl
                best_thr = (t_s, t_d, t_l)

        if best_thr is not None:
            t_s, t_d, t_l = best_thr
            pass_k = (s_mean_test[:, k] >= t_s) & (d_mean_test[:, k] >= t_d) & (lcb_test[:, k] >= t_l)
            admissible_lcb[pass_k, k] = lcb_test[pass_k, k]

    best_k = np.argmax(admissible_lcb, axis=1)
    best_val = np.max(admissible_lcb, axis=1)
    tp_out = np.where(best_val > 0.0, np.asarray(levels)[best_k], 0.0)
    return tp_out
```
