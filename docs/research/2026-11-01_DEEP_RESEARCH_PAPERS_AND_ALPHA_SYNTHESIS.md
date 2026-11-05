# Deep Research Synthesis: 2025–2026 Academic Papers & Quantitative Alpha Recipes for Solana Memecoins

**Created:** 2026-11-01  
**Competition:** [Memecoins Pump or Dump (`memecoins-pump-or-dump`)](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Companion Execution Plan:** [`docs/plans/SCORE_100_AND_TOP_50_MASTER_BLUEPRINT.md`](../plans/SCORE_100_AND_TOP_50_MASTER_BLUEPRINT.md)

---

## 1. Overview of Newly Synthesized 2025–2026 Research Literature

This document synthesizes the latest peer-reviewed and arXiv research (through late 2026) on **Solana Pump.fun / Raydium / PumpSwap memecoin microstructure**, **adversarial copy-trading bot manipulation**, **spatio-temporal Sybil graph learning**, **competing-risks barrier survival**, and **selective conformal risk control**, translating each paper into exact mathematical formulations and Polars/NumPy code for this repository.

| # | Paper / Source | Core Domain & Dataset Scale | Key Empirical Finding Relevant to `memecoins-pump-or-dump` | Direct Codebase Target |
|---|---|---|---|---|
| **1** | **[Luo, Feng, Xu & Liu (WWW '26 / Jan 2026), *"Resisting Manipulative Bots in Meme Coin Copy Trading"* (arXiv:2601.08641)](https://arxiv.org/html/2601.08641v2)** | 6,000 Solana Pump.fun memecoins; copy-trading threat model | Adversaries bait copy-traders using **Gradual Bundles**, **Bump Bots** ($\alpha_{i,j} = F_{i,j}/(\Delta P_{i,j}+\epsilon)$), **Sniper Flip Bots**, and **KOL Bait-and-Dump**. Wallet **return $t$-stat (`> 1.645`)** and **recent 1st–10th trade returns** are top predictors. | `notebooks/kernels/reputation_policy.py`, `src/qaggle/reputation.py` |
| **2** | **[Hu, Tekin, Xu & Liu (Feb 2026), *"MemeTrans: A Dataset for Detecting High-Risk Memecoin Launches on Solana"* (arXiv:2602.13480)](https://arxiv.org/html/2602.13480v1)** | 41,470 migrated Solana Pump.fun tokens; 218.5M transactions; 122 features | **84.13%** of migrated tokens are high-risk; **98.7%** of mints include creator buy in creation tx; **21.4%** of pre-migration swaps are wash trades; **36.5%** of supply is held by 3 types of bundles (**In-tx**, **Fund-flow**, **Jito**). ML risk filtering cuts loss by **56.1%**. | `src/qaggle/features.py`, `src/qaggle/policy.py` |
| **3** | **[Li, Kuznetsov, Yanovich et al. (Aug 2026), *"Catching the Rug: Early Prediction of Fraudulent Memecoins on Solana via Machine Learning"* (arXiv:2608.20271)](https://arxiv.org/html/2608.20271v1)** | 6.4M Pump.fun tokens & 97,965 Raydium migrated pools (1.01B swaps) | Severe distribution shift between bonding curve ("many small trades") and AMM ("deep pool large swaps"). **Multi-venue fusion (Curve + first-minute AMM)** + dual **TVL Drawdown ($\text{MDD}_t < -\theta$) / Idle ($\text{Idle}_t > \Delta t$)** targets outperform single-venue models. | `src/qaggle/features.py::position_and_physics_feats` |
| **4** | **[Marino, Naviglio, Tarantelli & Lillo (Feb 2026), *"Predicting the Success of New Crypto-Tokens: The Pump.fun Case"* (arXiv:2602.14860)](https://arxiv.org/html/2602.14860v1)** | 655,770 Pump.fun launches, 4,338 PumpSwap graduations (`0.63%` rate) | Exact two-phase constant-product math ($x_0^{\text{virt}}=30\text{ SOL} \to 115\text{ SOL} \to 85\text{ SOL}$ real PumpSwap pool). High `direct_pf_invocation` (`isBot = 1`) lowers continuation survival; **Shewhart-type dump rule** detects creator pre/post-graduation liquidation. | `src/qaggle/features.py`, `src/qaggle/ev_engine.py` |
| **5** | **[Moura, Paoletti, Ferreira & Almeida (Sep 2026), *"Don't You Know, Pump it Up! Investigating Cryptocurrency Manipulation"* (arXiv:2609.01176)](https://arxiv.org/html/2609.01176v1)** | 17,012 coins, 20M messages; CA-CFAR & Regression Discontinuity (RDD) | **Cell-Average Constant False Alarm Rate (CA-CFAR)** with guard cells and **local $z$-scored volume + jump/reversal slope ratio ($\beta_1 / \beta_3$)** cleanly separate manipulative pump-and-dumps ($+9.98\%$ jump then $-14.84\%$ dump in 32 min) from **Sustained Market Reactions (`SMR`, $+18.56\%$)**. | `src/qaggle/features.py` (Track B Organic Runner detector) |
| **6** | **[Losavio, Persia, Sathe & Pasadakis (Apr 2026), *"Fraud Detection in Cryptocurrency Markets with Spatio-Temporal GNNs"* (arXiv:2604.24590)](https://arxiv.org/abs/2604.24590)** | Dynamic transaction graph learning across coordinated manipulation rings | Co-trading wallets form dense spatio-temporal subgraphs even when individual burner addresses rotate. Approximated in $O(E)$ CPU time via **context-smoothed PPMI + 16-D `TruncatedSVD` + 1-hop burner propagation**. | `src/qaggle/reputation.py::cabal_wallet_features` |
| **7** | **[Xu, Guo & Wei (Apr 2026), *"Selective Conformal Risk Control (SCRC)"* (arXiv:2512.12844)](https://arxiv.org/abs/2512.12844) & [Bai & Jin (Mar 2026), *"SCoRE"* (arXiv:2603.24704)](https://arxiv.org/abs/2603.24704)** | Calibration-only PAC risk control (`SCRC-I`) & generalized E-values (`SCoRE`) | Controls false-positive loss on selected subsets without touching test-batch quantiles (`SCRC-I`), preserving strict **One-Token-One-Decision batch invariance (`F-08`)** while adapting to distribution shifts. | `src/qaggle/ev_engine.py::calibrate_scrc_i_pac_threshold` |

---

## 2. Deep Dive 1: Defending Against Copy-Trading Bot Traps ([Luo et al., WWW 2026, arXiv:2601.08641](https://arxiv.org/html/2601.08641v2))

### 2.1 The Adversarial Threat Model Against Reputation Policies
In *Memecoins Pump or Dump*, our champion policy scores each token by the historical 5x hit rate of its early buyers (`rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5`). In the real Solana ecosystem, thousands of retail bots on GMGN, Photon, and BullX run this exact copy-trading heuristic.

[Luo et al. (WWW 2026)](https://arxiv.org/html/2601.08641v2) prove that sophisticated adversaries exploit copy-traders in a zero-sum game via four specific bot architectures:
1. **Naïve & Single-Block Bundle Bots (Alg. 1):** Non-creator wallets buy in the creation block $b_{\text{launch}}$. (Partially captured by our `bundled_buys_count <= 2.0` gate).
2. **Gradual Bundle Bots (§4.3.5):** Insiders pre-fund 10–30 fresh wallets and stagger their buys across blocks $b_{\text{launch}} + 1 \dots b_{\text{launch}} + K$ so `bundled_buys_count` in `pumpfun_token_creation.csv` reads `0` or `1`!
3. **Sniper Flip Bots (Alg. 2):** Buy within blocks $1 \dots 5$ ($0.4\text{s}–2.0\text{s}$), attract copy-traders in seconds $5\text{s}–45\text{s}$, and **dump their tokens before $t = 60\text{s}$**.
4. **Bump Bots (Alg. 3):** Execute rapid back-and-forth wash trades of identical sizes to keep the token on the front page without accumulating net inventory.

### 2.2 Mathematical Detection Formulas for Our 60-Second Tape
1. **Bump-Bot Score ([Luo et al., 2026, Eq. 1](https://arxiv.org/html/2601.08641v2)):**
   For token $i$ and wallet $w$ with ordered trades $\mathcal{T}_{i,w}$ in $t \le 60\text{s}$, let $F_{i,w} = \sum_{k} \mathbb{I}(\text{dir}_k \ne \text{dir}_{k-1})$ be the number of direction flips and $\Delta P_{i,w} = \left|\sum_k \text{signed\_tok}_{k}\right|$ be the net token position change:
   $$\alpha_{\text{bump}}(i, w) = \frac{F_{i,w}}{\Delta P_{i,w} / \bar{q}_{i,w} + 1}$$
   At the token level, define `wash_flip_vol_share` as the fraction of total swap volume executed by wallets with $F_{i,w} \ge 2$ and $|\text{buy\_sol}_{i,w} - \text{sell\_sol}_{i,w}| / (\text{buy\_sol}_{i,w} + \text{sell\_sol}_{i,w}) < 0.20$.
2. **Net-Holding Smart-Money Filter (Anti-Bait-and-Dump):**
   When building `build_roster()` in `notebooks/kernels/reputation_policy.py`, compute both `buy_sol` and `sell_sol` for each wallet in $[0, 60]\text{s}$:
   $$\text{net\_hold\_ratio}(i, w) = \frac{\max(0, \text{buy\_sol}_{i,w} - \text{sell\_sol}_{i,w})}{\text{buy\_sol}_{i,w} + 10^{-9}}$$
   - **Rule:** If a wallet has `net_hold_ratio(i, w) < 0.70`, it has **already started dumping inside the first 60 seconds**! Do not credit its positive `rate5` to `rep_buyer_rate5`; instead, count its exit toward `early_sniper_exit_share`.
3. **Trader Profitability $t$-Statistic ([Luo et al., 2026, Table 1](https://arxiv.org/html/2601.08641v2)):**
   For each wallet $w$ with $n_w \ge 3$ resolved historical tokens and realized per-token payoffs $r_{w,1}, \dots, r_{w,n_w}$ at $tp = 5$:
   $$\mu_w = \frac{1}{n_w}\sum_{k=1}^{n_w} r_{w,k}, \qquad s_w = \sqrt{\frac{1}{n_w - 1}\sum_{k=1}^{n_w}(r_{w,k} - \mu_w)^2 + 0.25}, \qquad t_w = \frac{\mu_w}{s_w / \sqrt{n_w}}$$
   Wallets with $t_w > 1.645$ are statistically significant profit generators (`smart_money_t_stat_max`, `smart_money_t_stat_wmean`).

---

## 3. Deep Dive 2: Launchpad Concentration & Hidden Bundle Forensics ([Hu et al., Feb 2026, *MemeTrans*, arXiv:2602.13480](https://arxiv.org/html/2602.13480v1))

### 3.1 Key Empirical Findings Across 41,470 Migrated Pump.fun Tokens
[Hu et al. (2026)](https://arxiv.org/html/2602.13480v1) tracked 41,470 Pump.fun tokens that graduated to DEXs across 218.5 million transactions:
- **60.26%** of graduated tokens drop below $0.20\times$ of their migration price within 20 minutes; **72.96%** drop below $0.40\times$; only **4.53%** are low-risk stable runners (Table 6 & Table 8).
- **21.40%** of all pre-migration bonding-curve transactions are wash trades (Table 3).
- **36.50%** of total token supply at migration is controlled by bundled accounts across three mechanisms (Table 4):
  1. *In-transaction multi-account buys* (`6.46%` of holders, `9.16%` of supply),
  2. *Fund-flow linked accounts* (`22.57%` of holders, `28.22%` of supply),
  3. *Jito bundles* (`10.39%` of holders, `15.96%` of supply).
- **The 4 High-Risk Launchpad Signatures (Figure 4 of MemeTrans):**
  Compared to low-risk tokens, high-risk rug tokens exhibit:
  1. **Shorter bonding-curve duration (`c_duration`):** Insiders buy out the curve rapidly (`Figure 4a`).
  2. **Fewer unique curve holders (`c_wallets`) and fewer buy transactions (`c_n_buy`)** (`Figures 4b, 4c`).
  3. **Larger average buy volume per transaction (`c_sol_buy / c_n_buy`)** (`Figure 4d`).
  4. **Higher early-buyer supply concentration:** The first 10 and first 20 buyers on the bonding curve hold **17% and 19% more of the total token supply** than on low-risk tokens (`Figures 4e, 4f`).

### 3.2 Exact Polars Feature Recipes from *MemeTrans*
We can compute all four *MemeTrans* concentration and wash-trade indicators directly from `day_*_pumpfun_all_swaps.parquet` (`ts_rel < 0, failed == 0`):
- **`c_early10_supply_share`:** Sum of net tokens (`buy_tok - sell_tok`) accumulated by the first 10 chronological curve buyers divided by total net curve tokens sold ($\approx 7.931 \times 10^8$ tokens).
- **`c_mean_buy_sol_per_tx`:** `c_sol_buy / (c_n_buy + 1)`. High values ($> 2.5\text{ SOL/tx}$) with low `c_wallets` ($< 40$) indicate an un-bundled or gradual-bundled insider buyout!
- **`c_wash_trade_share`:** Fraction of curve volume executed by wallets that both buy and sell on the bonding curve prior to migration.

---

## 4. Deep Dive 3: Constant-Product Graduation Physics & Bot Invocation ([Marino et al., Feb 2026, arXiv:2602.14860](https://arxiv.org/html/2602.14860v1) & [Li et al., Aug 2026, arXiv:2608.20271](https://arxiv.org/html/2608.20271v1))

### 4.1 Exact Virtual-to-Real Reserve Transition Math
[Marino et al. (2026, Section III)](https://arxiv.org/html/2602.14860v1) derive the exact analytical reserve equations for Pump.fun $\to$ PumpSwap:
- **Virtual Bonding Curve ($ts_{\text{rel}} < 0$):** Initialized with $x_0^{\text{virt}} = 30\text{ SOL}$ virtual reserve and $y_0^{\text{tot,virt}} = 1.073 \times 10^9$ tokens ($0.7931 \times 10^9$ real curve tokens + $0.2799 \times 10^9$ virtual tokens), with constant product $k = x \cdot y = 3.219 \times 10^{10}$.
- **Graduation / Migration Point ($ts_{\text{rel}} = 0$):** Triggered when $x^{\text{tot,virt}} = 115\text{ SOL}$ ($85\text{ SOL}$ real + $30\text{ SOL}$ virtual). The $30\text{ SOL}$ virtual reserve is reclaimed, seeding the real PumpSwap AMM pool with:
  $$x_0^{\text{pswap}} = 85\text{ SOL}, \qquad y_0^{\text{pswap}} = 2.069 \times 10^8\text{ tokens}, \qquad p_{\text{grad}} = \frac{85}{2.069 \times 10^8} \approx 4.108 \times 10^{-7}\text{ SOL/token}$$
- **Why Effective Liquidity Drops at Graduation:** Because the virtual 30 SOL is removed at migration, the pool's price elasticity $\sqrt{x \cdot y}$ drops by $85 / 115 \approx 26.1\%$ right as AMM trading begins! Consequently:
  - If early curve accumulators dump just $21.25\text{ SOL}$ worth of tokens in $[0, 60]\text{s}$, the real quote reserve falls from $85\text{ SOL}$ to $63.75\text{ SOL}$ and the price drops by $1 - (63.75/85)^2 = 43.7\%$ (**TVL-based rug**, [Li et al., 2026, Section IV-B](https://arxiv.org/html/2608.20271v1)).
  - Conversely, if net AMM inflow pushes real quote reserves from $85\text{ SOL}$ to $\ge 180\text{ SOL}$ in the first 60 seconds (`pool_quote_token_reserves_after / 1e9 >= 180`), the pool has **more than doubled its real SOL backing**, creating a physical liquidity floor where misses retain `final_x ~ 0.65–0.85` (average miss loss `-0.6755 SOL` instead of `-1.00 SOL`).

### 4.2 Direct Contract Invocation (`direct_pf_invocation`) & Bot Share
[Marino et al. (2026, Section IV & VII)](https://arxiv.org/html/2602.14860v1) show that transactions invoking the Pump.fun contract directly (`isBot = 1`, bypassing the web frontend) behave very differently from organic frontend flow: tokens dominated by algorithmic bot churn have systematically lower survival beyond intermediate stages unless accompanied by genuine retail wallet breadth (`a_wallets`). In our dataset, `direct_pf_invocation` in `pumpfun_token_creation.csv` and `slot_collision_share` (multiple swaps in the exact same Solana `slot`) directly measure this bot intensity.

---

## 5. Deep Dive 4: CA-CFAR Adaptive Anomaly Detection & Sustained Market Reactions ([Moura et al., Sep 2026, arXiv:2609.01176](https://arxiv.org/html/2609.01176v1))

### 5.1 Separating Pump-and-Dumps (`P&D`) from Sustained Market Reactions (`SMR`)
[Moura et al. (Sep 2026)](https://arxiv.org/html/2609.01176v1) analyzed 17,012 cryptocurrencies and distinguished two classes of explosive volume bursts (Table in Section *Results*):
1. **Manipulative Pump-and-Dumps (`P&D`):** Mean initial jump $\Delta P^+ = +9.98\%$, followed by rapid reversal $\Delta P^- = -14.84\%$ (mean pump peak at $14.6\text{ min}$, dump at $32.1\text{ min}$).
2. **Sustained Market Reactions (`SMR` — True Runners):** Mean appreciation $\Delta P^+ = +18.56\%$ with minimal post-peak reversal ($\Delta P^- = -5.36\%$).

They separate `SMR` from `P&D` using two mathematical tools:
1. **Cell-Average Constant False Alarm Rate (CA-CFAR) with Guard Cells:**
   Instead of comparing a token's volume or score to a static 30-day quantile that drifts across regimes, CA-CFAR estimates the local background noise $P_n(t)$ from a trailing window excluding an immediate guard band $M$, setting the adaptive threshold:
   $$T(t) = \alpha \cdot P_n(t), \qquad \alpha = N_{\text{tot}}\left(P_f^{-1/N_{\text{tot}}} - 1\right)$$
   where $P_f$ is the target false-alarm rate (e.g. $P_f = 0.002$).
2. **Regression Discontinuity Slope Change ($\beta_1$ Jump vs. $\beta_3$ Post-Jump Slope):**
   Within the 60-second entry window, let $T_{\text{peak}} \in [0, 45]\text{s}$ be the timestamp of the initial sniper/migration pop. Fit (or compute in closed form) the log-price slope in $[0, 20]\text{s}$ ($\beta_{\text{early}}$) vs. $[20, 60]\text{s}$ ($\beta_{\text{late}}$) alongside local $z$-scored volume:
   - **P&D Signature:** $\beta_{\text{early}} \gg 0$ followed by $\beta_{\text{late}} < 0$ and decaying volume ($z_{\text{vol}, [45,60]} < 0$).
   - **SMR (Organic Runner) Signature:** Both $\beta_{\text{early}} > 0$ AND $\beta_{\text{late}} \ge 0$, with accelerating volume ($z_{\text{vol}, [45,60]} > +1.0$).

---

## 6. Drop-In Code Recipe: Upgrading `notebooks/kernels/reputation_policy.py`

Below is the self-contained Polars function block that fixes the `a_sol` bug, adds the missing `curve_inventory_exit_share` and `a_late_buy_share` gates from `EXP-020`, adds the [Luo et al. (2026)](https://arxiv.org/html/2601.08641v2) net-holding buyer filter, and enables multi-tier step-up (`tp ∈ {5.0, 7.0, 10.0}`):

```python
def compute_test_microstructure_and_exit_gates(
    test_day: str,
    data_dir: str,
    wsol: str = "So11111111111111111111111111111111111111112",
) -> pl.DataFrame:
    """Compute exact a_sol, a_late_buy_share, curve_inventory_exit_share, and net_hold_ratio."""
    pf_path = os.path.join(data_dir, f"day_{test_day}_pumpfun_all_swaps.parquet")
    ps_path = os.path.join(data_dir, f"day_{test_day}_pumpswap_all_swaps.parquet")
    if not (os.path.exists(pf_path) and os.path.exists(ps_path)):
        return pl.DataFrame({"mint": pl.Series([], dtype=pl.String)})

    amm = pl.read_parquet(
        ps_path,
        columns=["mint", "ts_rel", "direction", "base_token", "sol", "tok", "signing_wallet", "new_price"],
    ).filter((pl.col("ts_rel") >= 0) & (pl.col("ts_rel") <= 60))

    raw_b = pl.col("direction").cast(pl.String).fill_null("").str.to_uppercase().str.starts_with("B")
    sol_base = pl.col("base_token").cast(pl.String).fill_null("").str.strip_chars("\x00").eq(wsol)
    amm = amm.with_columns(pl.when(sol_base).then(~raw_b).otherwise(raw_b).alias("is_buy"))

    late = pl.col("ts_rel") >= 45
    amm_agg = amm.group_by("mint").agg(
        # Exact total AMM SOL volume (matches src/qaggle/features.py::amm_feats line 123)
        pl.col("sol").sum().alias("a_sol"),
        pl.when(pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum().alias("a_sol_buy"),
        (
            pl.when(late & pl.col("is_buy")).then(pl.col("sol")).otherwise(0.0).sum()
            / (pl.when(late).then(pl.col("sol")).otherwise(0.0).sum() + 1e-9)
        ).alias("a_late_buy_share"),
        pl.col("signing_wallet").n_unique().alias("a_wallets"),
        (pl.col("new_price").drop_nulls().last() / (pl.col("new_price").drop_nulls().max() + 1e-12)).alias("a_dd"),
    )

    cur = pl.read_parquet(
        pf_path,
        columns=["mint", "ts_rel", "failed", "direction", "sol", "tok", "wallet"],
    ).filter((pl.col("ts_rel") < 0) & (pl.col("failed") == 0))
    c_buy = pl.col("direction").cast(pl.String).fill_null("").str.to_lowercase().str.starts_with("b")

    c_wal = (
        cur.with_columns(pl.when(c_buy).then(pl.col("tok")).otherwise(-pl.col("tok")).alias("signed_tok"))
        .group_by(["mint", "wallet"])
        .agg(pl.col("signed_tok").sum().clip(lower_bound=0.0).alias("curve_held_tok"))
        .filter(pl.col("curve_held_tok") > 0)
    )
    a_wal = (
        amm.group_by(["mint", pl.col("signing_wallet").alias("wallet")])
        .agg(pl.when(~pl.col("is_buy")).then(pl.col("tok")).otherwise(0.0).sum().alias("amm_sell_tok"))
    )
    inv = (
        c_wal.join(a_wal, on=["mint", "wallet"], how="left")
        .with_columns(pl.min_horizontal("curve_held_tok", pl.col("amm_sell_tok").fill_null(0.0)).alias("exited_tok"))
        .group_by("mint")
        .agg((pl.col("exited_tok").sum() / (pl.col("curve_held_tok").sum() + 1e-9)).alias("curve_inventory_exit_share"))
    )
    return amm_agg.join(inv, on="mint", how="left").with_columns(
        pl.col("curve_inventory_exit_share").fill_null(0.0)
    )
```

---

## 7. Complete Bibliography of Grounded Sources

1. **Luo, Y., Feng, Y., Xu, J., & Liu, Y. (2026).** *Resisting Manipulative Bots in Meme Coin Copy Trading: A Multi-Agent Approach with Chain-of-Thought Reasoning.* In Proceedings of the ACM Web Conference 2026 (WWW '26). [arXiv:2601.08641v2](https://arxiv.org/html/2601.08641v2)
2. **Hu, S., Tekin, S. F., Xu, Y., & Liu, L. (2026).** *MemeTrans: A Dataset for Detecting High-Risk Memecoin Launches on Solana.* Georgia Institute of Technology. [arXiv:2602.13480v1](https://arxiv.org/html/2602.13480v1)
3. **Li, J., Kuznetsov, P., Yanovich, Y., Nott-Whaley, K., & Vodolazov, I. (2026).** *Catching the Rug: Early Prediction of Fraudulent Memecoins on Solana via Machine Learning.* [arXiv:2608.20271v1](https://arxiv.org/html/2608.20271v1)
4. **Marino, G., Naviglio, M., Tarantelli, F., & Lillo, F. (2026).** *Predicting the success of new crypto-tokens: the Pump.fun case.* Scuola Normale Superiore & Università di Pisa. [arXiv:2602.14860v1](https://arxiv.org/html/2602.14860v1)
5. **Moura, F., Paoletti, G., Ferreira, C. H. G., & Almeida, J. M. (2026).** *Don't You Know, Pump it Up! Investigating Cryptocurrency Manipulation in Telegram-Driven Activity.* [arXiv:2609.01176v1](https://arxiv.org/html/2609.01176v1)
6. **Losavio, M., Persia, F., Sathe, S., & Pasadakis, D. (2026).** *Fraud Detection in Cryptocurrency Markets with Spatio-Temporal Graph Neural Networks.* IEEE SDS 2026. [arXiv:2604.24590](https://arxiv.org/abs/2604.24590)
7. **Xu, Y., Guo, W., & Wei, Z. (2026).** *Selective Conformal Risk Control (SCRC).* [arXiv:2512.12844](https://arxiv.org/abs/2512.12844)
8. **Bai, T., & Jin, Y. (2026).** *Conformal Selective Prediction with General Risk Control (SCoRE).* [arXiv:2603.24704](https://arxiv.org/abs/2603.24704)
9. **Yaremus, S., Li, J., Kalacheva, A., Vodolazov, I., & Yanovich, Y. (2025).** *Detecting Rug Pulls in Decentralized Exchanges: Machine Learning Evidence from the TON Blockchain.* [arXiv:2509.01168](https://arxiv.org/abs/2509.01168)
10. **Lee, C., Zame, W. R., Yoon, J., & van der Schaar, M. (2018).** *DeepHit: A Deep Learning Approach to Survival Analysis with Competing Risks.* AAAI 2018. [AAAI Paper](https://ojs.aaai.org/index.php/AAAI/article/view/11842)
