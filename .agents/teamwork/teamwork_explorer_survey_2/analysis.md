# Comprehensive Technical Analysis: The 5 Orthogonal Basins for Top 10 Gold Medal Breakthrough

**Author:** `teamwork_explorer`  
**Date:** 2026-10-31  
**Competition:** Memecoins Pump or Dump (`memecoins-pump-or-dump`)  
**Target:** Top 10 / Gold Medal finish (`> +31.38 SOL` Kaggle LB / `> +11.44 SOL` 14-day Bot League)  
**Active Baseline Floor:** `EXP-018` (`+26.06 SOL` 37f CV / `+2.40 SOL` 21f Disjoint OOS)  
**Current Leap Frontier:** `EXP-020` (`+37.36 SOL` 37f CV / `+6.10 SOL` 21f Disjoint OOS)  

---

## 1. Executive Summary & The Gold Medal Math

### 1.1 The Two Scoring Realities
In the Memecoins Pump or Dump competition, there is a fundamental dichotomy between the public leaderboard and official medal evaluation:
1. **Public Kaggle Leaderboard (Sandbox):** Displays performance on a single rotating 24-hour test day (~455 tokens). Top 10 cutoff is currently **`+31.38 SOL`**. Single-day variance is massive: taking 2 lucky trades can yield `+7.40 SOL`, while trading into an insider dump yields `-2.00 SOL`.
2. **Official Bot League (Score of Record):** Prizes and gold medals are awarded exclusively by the Telegram bot (`@pumpfun_competition_bot`) re-running the author's pinned Kaggle notebook over **14 unseen consecutive daily windows** (`2026-12-01` to `2026-12-14`). Top 10 cutoff across 32 days of historical bot tracking is **`+11.44 SOL`** (pro-rated to `+5.00` to `+6.50 SOL` on a 14-day slice). Crucially, **`> 79%` of league participants are net negative** due to over-trading and drawdown during cold market droughts.

### 1.2 Competition Payoff Mechanics & Break-Even Geometry
For token $x$, decision $tp \in \{0\} \cup [3.0, 100.0]$ yields payoff:
$$R(tp, \max_x, \text{final}_x) = \begin{cases} 
0.00 & \text{if } tp = 0 \text{ (Free Skip Option)} \\
tp - 1.0 - 0.3 = tp - 1.30 & \text{if } \max_x \ge tp \text{ (Sustained Hit)} \\
\max(\text{final}_x - 1.30, -1.00) & \text{if } \max_x < tp \text{ (Miss Floor)}
\end{cases}$$
Where:
- Entry price is fixed at migration + 60s ($ts_{\text{rel}} = 60$).
- $\max_x$ is sustained maximum multiple trimmed of top $\max(1\%, 1)$ outlier trades.
- Transaction fee is fixed at $0.30$ ($30\%$).
- Misses are floored at $-1.00\text{ SOL}$.

| Take-Profit Level | Hit Payoff | Loss on Full Rug | Cold-Day Break-Even Precision | Empirical Average Miss | Realistic Break-Even Precision |
|:---:|:---:|:---:|:---:|:---:|:---:|
| $tp = 0$ | $0.00$ | $0.00$ | N/A (Capital Preservation) | $0.00$ | N/A |
| $tp = 3$ | $+1.70\text{ SOL}$ | $-1.00\text{ SOL}$ | **$37.04\%$** | $-0.55\text{ SOL}$ | $24.44\%$ |
| $tp = 5$ | $+3.70\text{ SOL}$ | $-1.00\text{ SOL}$ | **$21.28\%$** | $-0.64\text{ SOL}$ | $14.75\%$ |
| $tp = 7$ | $+5.70\text{ SOL}$ | $-1.00\text{ SOL}$ | **$14.93\%$** | $-0.78\text{ SOL}$ | $12.04\%$ |
| $tp = 10$ | $+8.70\text{ SOL}$ | $-1.00\text{ SOL}$ | **$10.31\%$** | $-0.85\text{ SOL}$ | $8.90\%$ |

**Key Axiom:** At $tp = 5$, the absolute safety floor is **$21.28\%$ precision**. Any model achieving $< 21.28\%$ precision on cold days will steadily bleed capital into negative PnL.

---

## 2. Baseline Architecture & The Local Optimum Floor (`EXP-018`)

### 2.1 The Two-Window Dilemma (`F-28`)
Prior champion `EXP-011` (`rep_buyer_rate5 + 0.20 * rep_best_buyer_rate5`, $q = 0.998$) scored `+25.56 SOL` on the recent 37-fold window (`2026-09-21 → 10-27`), but collapsed catastrophically to **`-22.79 to -31.29 SOL`** on the truly disjoint earlier 21-fold bear window (`2026-08-30 → 09-19`).
- **Cause:** In late August/early September 2026, the market 5x base rate dropped to $3.54\%$ (vs $5.70\%$ in October). Unconditioned models took 2–3 trades per day into a dead drought and suffered consecutive $-1.00\text{ SOL}$ hits.

### 2.2 The `EXP-018` Breakthrough (The Certified Safe Floor)
`EXP-018` introduced two non-linear gating mechanisms:
1. **Discrete Causal 24h Market Activity Gate (`min_mkt_hit5_24h = 0.04`):**
   Calculates the trailing 24h resolved 5x hit rate $r_{\text{24h}}$ over strictly resolved tokens ($mt \le \text{day\_start} - 7200\text{s}$). If $r_{\text{24h}} < 0.04$, the policy sets thresholds to $\infty$, completely sitting out dead market days with $tp = 0$.
2. **Anti-Sybil MEV Bundle Gate (`max_bundled_buys = 2.0`):**
   Filters out insider-coordinated Jito bundles where creators wash-trade the bonding curve and dump post-migration.

```
EXP-018 Baseline Floor:
- Score: rep_buyer_rate5 + 0.22 * rep_best_buyer_rate5
- Cut: 99.8th percentile of 30-day training scores
- Gates: (r_24h >= 0.04) AND (bundled_buys_count <= 2.0)
- Decision: tp = 5 where score >= threshold and gates, else 0
```

**Empirical Performance:**
- **Current 37 Folds (`2026-09-21 → 10-27`):** **`+26.06 SOL`**, 49 takes, 12 hits, **`24.49% precision`**, worst day **`-2.00 SOL`** (cut down from `-8.00 SOL`).
- **Truly Disjoint 21 Folds (`2026-08-30 → 09-19`):** **`+2.40 SOL`**, 7 takes, 2 hits, **`28.57% precision`**, worst day **`-1.00 SOL`** (flipping the `-31.29 SOL` failure into positive replication).
- **Two-Window Consistency:** Validated sign consistency across both windows.
- **Production Notebook:** Byte-identical, batch-invariant, 51.1s execution time on Kaggle CPU.

### 2.3 Why `EXP-018` is a Local Optimum (The Four Ceilings)
1. **Single-Signal Tail Ceiling (`R1`):** Relies solely on top-8 buyer wallet reputation ($n \ge 3$). When smart money rotates into fresh burner wallets ($n < 3$) or when an organic runner is driven by AMM order flow and zero curve dumping, `EXP-018` assigns score $\approx 0$ and stays dormant.
2. **Fixed $tp = 5$ Payoff Cap (`R2`):** Capping winners at $+3.70\text{ SOL}$ surrenders $+5.70\text{ SOL}$ ($tp = 7$) and $+8.70\text{ SOL}$ ($tp = 10$) on deep, sustained runners where $P(\max_x \ge 7 \mid \max_x \ge 5) \ge 0.69$.
3. **Homogeneous $-1.00\text{ SOL}$ Miss Assumption (`R4`):** Treats every miss as a total wipeout. In reality, deep unbundled pools retain residual liquidity ($\text{final}_x \sim 0.70$), losing only $-0.60\text{ SOL}$.
4. **Harness Arm Collapse (`F-29`):** Previously, all 5 exploration arms in `global_leap.py` mutated to an un-gated $tp = 7.0$ candidate without $r_{\text{24h}} \ge 0.04$, failing the disjoint window (fixed in `EXP-019`).

---

## 3. Deep Dive into the 5 Orthogonal Basins

```mermaid
flowchart TD
    Floor["Certified Safe Floor (EXP-018)\n+26.06 SOL CV | +2.40 SOL Disjoint OOS\n(rec_r >= 0.04 & bundled_buys <= 2.0)"]

    subgraph Basins["Five Orthogonal Global Optima Basins"]
        B1["Basin 1: SYBIL_BUNDLE_GATE\n• Jito bundle <= 2.0\n• curve_inventory_exit_share <= 0.25\n• creator_rug_rate_shrunk <= 0.55\nTarget Lift: +1.5 to +3.0 SOL"]
        
        B2["Basin 2: MULTI_BARRIER_STEPUP\n• Regime-gated tp = 7 at 99.92th pct\n• Pool liquidity a_sol >= 180 SOL\n• GPD continuation P(7|5) >= 0.69\nTarget Lift: +4.0 to +11.3 SOL"]
        
        B3["Basin 3: REGIME_ADAPTIVE\n• Discrete 24h market gate (rec_r >= 0.04)\n• Late-minute buy flow (a_late >= 0.35)\n• Hawkes point-process excitation\nTarget Lift: +2.0 to +4.5 SOL"]
        
        B4["Basin 4: REPUTATION_BREADTH\n• Full 30d participant roster\n• 1-hop burner co-buy propagation\n• PPMI SVD cabal embeddings\nTarget Lift: +2.5 to +5.0 SOL"]
        
        B5["Basin 5: ORTHOGONAL_CONSENSUS\n• S6E10 Pareto consensus fusion\n• Miss-recovery critic E[loss|miss] > -0.75\n• 5-seed SCRC-I conformal risk control\nTarget Lift: +3.0 to +6.0 SOL"]
    end

    Floor --> B1 & B2 & B3 & B4 & B5
    B1 & B2 & B3 & B4 --> B5
    B5 --> Top10["Gold Medal Global Optimum\n> +31.38 SOL Kaggle / > +11.44 SOL 14d Bot\nDisjoint OOS > +5.00 SOL | Worst Day >= -2.00 SOL"]
```

---

### 3.1 Basin 1 — `SYBIL_BUNDLE_GATE` (Anti-Sybil Bundle Gate & Cross-Venue Inventory Retention)

#### Exact Mathematical Mechanism & Formulation
Basin 1 eliminates toxic insider extraction via three multiplicative structural filters:
1. **Jito MEV Bundle Gate:**
   $$B_{\text{bundle}}(x) = \mathbb{I}(\text{bundled\_buys\_count} \le 2.0)$$
   Insider groups bundle 3–15 buy transactions in the block of token creation via Jito tips to secure $> 40\%$ of bonding-curve supply, then dump immediately post-migration.
2. **Cross-Venue Bonding-Curve Inventory Exit Gate:**
   Let $T_{\text{held, curve}}(w)$ be token inventory acquired by wallet $w$ on the bonding curve ($ts_{\text{rel}} < 0$).
   Let $T_{\text{sold, AMM}}(w)$ be token inventory dumped by wallet $w$ in the first 60 seconds post-migration on the AMM ($ts_{\text{rel}} \in [0, 60]$).
   $$T_{\text{exited}}(w) = \min(T_{\text{held, curve}}(w), T_{\text{sold, AMM}}(w))$$
   $$\text{curve\_inventory\_exit\_share} = \frac{\sum_{w} T_{\text{exited}}(w)}{\sum_w T_{\text{held, curve}}(w) + \epsilon}$$
   $$B_{\text{exit}}(x) = \mathbb{I}(\text{curve\_inventory\_exit\_share} \le 0.25)$$
   If curve accumulators exit $> 25\%$ of their inventory into the newly seeded AMM pool, buy-side liquidity is overwhelmed and the token collapses.
3. **Empirical-Bayes Creator Rug Veto:**
   For creator $c$ with $k$ historical launches, let $n_{\text{rug}}$ be launches with $\max_x < 1.50$:
   $$\text{creator\_rug\_rate\_shrunk} = \frac{n_{\text{rug}} + \alpha_{\text{prior}} \cdot \mu_{\text{rug}}}{k + \alpha_{\text{prior}}}$$
   $$B_{\text{creator}}(x) = \mathbb{I}(\text{creator\_rug\_rate\_shrunk} \le 0.55 \lor k < 2)$$

Unified Basin 1 Filter:
$$G_{\text{Basin 1}}(x) = B_{\text{bundle}}(x) \land B_{\text{exit}}(x) \land B_{\text{creator}}(x)$$

#### Code & Feature Mapping
- `bundled_buys_count`: Extracted in `features.py::launch_feats`, present in `load_dataset()`.
- `curve_inventory_exit_share`: Calculated in `features.py::position_and_physics_feats` (lines 320–329) by joining curve holders with AMM sellers.
- `max_curve_exit_share`: Implemented in `policy.py::ReputationPolicyConfig` (line 66) and enforced in `apply_reputation_policy()` (line 167).
- `compute_creator_reputation`: Implemented in `reputation.py` (lines 45–125).

#### Empirical Lift & Diagnostics
- **From `SUBGROUP_DIAGNOSTICS_REPORT.md`:**
  - Clean bundles ($\le 2$): 52 takes, 14 hits, **`26.92% precision`**, **`+32.46 SOL`** (+0.624 SOL/take).
  - Moderate bundles (3–5): 12 takes, 1 hit, **`8.33% precision`**, **`-7.30 SOL`** (-0.608 SOL/take).
  - Heavy bundles ($\ge 6$): 6 takes, 1 hit, **`16.67% precision`**, **`-1.30 SOL`** (-0.217 SOL/take).
  - Enforcing bundle $\le 2$ cuts worst-day loss from **`-8.00 SOL`** to **`-2.00 SOL`** and lifts precision by `+3.4pp`.

#### Failure Modes & Risk Mitigations
- *Failure Mode:* Viral organic launches with heavy retail FOMO in block 0 get falsely flagged as bundles.
- *Mitigation:* Require both bundle count $> 2$ AND single-wallet concentration $> 40\%$ before vetoing.

#### Implementation Phases
- **Phase 1 (Complete):** `bundled_buys_count <= 2.0` in `EXP-018`.
- **Phase 2 (Ready):** Wire `curve_inventory_exit_share <= 0.25` into production kernel.
- **Phase 3:** Integrate `creator_rug_rate_shrunk <= 0.55` into pipeline pre-filtering.

---

### 3.2 Basin 2 — `MULTI_BARRIER_STEPUP` (Multi-Barrier Step-Up & EVT Tail Continuation)

#### Exact Mathematical Mechanism & Formulation
Every hit in `EXP-018` is capped at $tp = 5$ ($+3.70\text{ SOL}$). However, deep runners regularly blow through 5x and reach 7x–15x.
1. **Marginal Break-Even Continuation Condition:**
   Suppose token $x$ clears the entry threshold ($\max_x \ge 5$). Stepping up to $tp = 7$ yields $+5.70\text{ SOL}$ if $\max_x \ge 7$, but if $\max_x \in [5, 7)$, the token misses at $-0.80\text{ SOL}$ instead of collecting $+3.70\text{ SOL}$.
   Let $C_{7|5} = P(\max_x \ge 7 \mid \max_x \ge 5)$ be the continuation probability.
   $$\mathbb{E}[R \mid tp = 7, \max_x \ge 5] = C_{7|5} \cdot 5.70 + (1 - C_{7|5}) \cdot (-0.80)$$
   $$\mathbb{E}[R \mid tp = 5, \max_x \ge 5] = 3.70$$
   $$\Delta \mathbb{E}[R] = C_{7|5} \cdot (5.70 - (-0.80)) - (3.70 - (-0.80)) = 6.50 \cdot C_{7|5} - 4.50$$
   $$\Delta \mathbb{E}[R] > 0 \iff C_{7|5} \ge \frac{4.50}{6.50} \approx \mathbf{69.23\%}$$
   When $m_{\text{miss}} = -1.00\text{ SOL}$, the hurdle is $\frac{4.70}{6.70} \approx \mathbf{70.15\%}$.

2. **Extreme Value Theory (EVT) Generalized Pareto Tail Modeling:**
   In `ev_engine.py::fit_evt_gpd_tail()`, excess returns $Y = \max_x - u \mid \max_x \ge u$ (with $u = 2.0$) follow:
   $$P(\max_x \ge L \mid \max_x \ge u) = \left(1 + \xi \frac{L - u}{\sigma}\right)^{-1/\xi}$$
   Where tail shape $\xi \in [-0.45, 0.85]$ and scale $\sigma > 0$ are fitted via maximum likelihood. Monotonicity $P(L_1) \ge P(L_2)$ for $L_1 < L_2$ is mathematically guaranteed, preventing classifier inversion.

3. **AMM Constant-Product Reserve Physics:**
   In an AMM pool with constant product $x \cdot y = k$, the quote reserve $y$ required to achieve multiple $M$ is:
   $$\Delta y = y_0 \cdot (\sqrt{M} - 1)$$
   For $M = 7$: $\Delta y = y_0 \cdot (\sqrt{7} - 1) \approx 1.646 \cdot y_0$.
   If initial pool liquidity $a_{\text{sol}} < 150\text{ SOL}$, pushing price to 7x requires more SOL than the entire pool contains, triggering liquidity runouts and seller slippage.
   Only tokens with **`a_sol >= 180.0 SOL`** possess sufficient depth to sustain 7x runs.

4. **Conjunctive Gating Specification:**
   $$\text{Decision}(x) = \begin{cases}
   7.0 & \text{if } \text{score}(x) \ge \tau_{99.92\%} \land a_{\text{sol}} \ge 180.0 \land \text{bundle} \le 2.0 \land r_{\text{24h}} \ge 0.04 \land \hat{C}_{7|5} \ge 0.69 \\
   5.0 & \text{if } \text{score}(x) \ge \tau_{99.80\%} \land \text{bundle} \le 2.0 \land r_{\text{24h}} \ge 0.04 \\
   0.0 & \text{otherwise}
   \end{cases}$$

#### Code & Feature Mapping
- `fit_evt_gpd_tail()` & `gpd_tail_survival()`: Implemented in `src/qaggle/ev_engine.py` (lines 352–431).
- `competing_risks_step_up_tp()`: Implemented in `src/qaggle/ev_engine.py` (lines 433–472).
- `step_up_tp`, `step_up_quantile`, `min_step_up_sol`: Implemented in `src/qaggle/policy.py` (lines 70–72, 189–203).
- Tree search branch `BR-G1`: Defined in `tools/harness/run_tree_search.py`.

#### Empirical Lift & Breakthrough Numbers (`EXP-020`)
- **From `scratch/neighborhood_best.json` & `scratch/harness_tree_search.json`:**
  - Policy: `q0.9980_w0.25_b2.0_m0.04_stp7.0` (`step_up_quantile=0.9992`, `min_step_up_sol=180.0`).
  - **37-Fold Walk-Forward CV:** **`+37.36 SOL`** (vs `+26.06 SOL` baseline floor, **`+11.30 SOL net lift`**).
  - **Disjoint 21-Fold Earlier OOS (`2026-08-30 → 09-19`):** **`+6.10 SOL`** (vs `+2.40 SOL` baseline floor, **`+3.70 SOL net lift`**).
  - **Precision:** `22.45%` (11 hits / 49 takes).
  - **Worst Day:** **`-2.00 SOL`**.
  - **Ex-Best-1 Day:** **`+7.80 SOL`** CV / **`+2.40 SOL`** OOS.
  - **Composite Utility:** `21.33` (highest across all evaluated candidates in repo history).

#### Failure Modes & Risk Mitigations
- *Failure Mode (EXP-017 Trap):* Stepping up unconditionally without the 24h regime floor ($r_{\text{24h}} \ge 0.04$) or bundle gate scored `-0.20 SOL` on disjoint OOS.
- *Mitigation:* Step-up must be strictly conjunctive; if market activity or liquidity is insufficient, default back to $tp = 5.0$.

---

### 3.3 Basin 3 — `REGIME_ADAPTIVE` (Discrete Causal 24h Regime Gating & Late Order-Flow Acceleration)

#### Exact Mathematical Mechanism & Formulation
1. **Discrete Causal Trailing-24h Market Activity Gate:**
   Under competition rules, tokens resolve within 1 hour. Day embargo is 2 hours ($7200\text{s}$).
   At evaluation day start $T_0$, the training window cutoff is $T_{\text{cutoff}} = T_0 - 7200\text{s}$.
   Trailing 24h resolved 5x rate:
   $$r_{\text{24h}} = \frac{1}{|\mathcal{S}_{\text{rec}}|} \sum_{i \in \mathcal{S}_{\text{rec}}} \mathbb{I}(\max_{x, i} \ge 5.0), \quad \mathcal{S}_{\text{rec}} = \{i \mid T_0 - 86400 - 7200 \le mt_i \le T_0 - 7200\}$$
   $$\text{Threshold}(\text{day}) = \begin{cases} \text{Quantile}_{99.8\%}(\text{Scores}_{\text{30d}}) & \text{if } r_{\text{24h}} \ge 0.04 \\ \infty \text{ (Force } tp = 0\text{)} & \text{if } r_{\text{24h}} < 0.04 \end{cases}$$
   This mathematically guarantees zero batch leakage: the threshold is completely determined by resolved history prior to the day opening.

2. **Late-Minute AMM Order-Flow Imbalance ($a_{\text{late\_buy\_share}}$):**
   For tokens migrating during active regimes, organic runners exhibit accelerating buy-side pressure in the final 15 seconds before entry ($ts_{\text{rel}} \in [45, 60]$):
   $$a_{\text{late\_buy\_share}} = \frac{\sum_{t \in [45, 60]} \mathbb{I}(\text{is\_buy}) \cdot \text{sol}_t}{\sum_{t \in [45, 60]} \text{sol}_t + \epsilon} \ge 0.35$$

3. **Bivariate Hawkes Point Process Cross-Excitation:**
   Models order flow as mutually exciting point processes with exponential decay kernels $\beta \in \{0.5, 0.15, 0.05\}\text{ s}^{-1}$:
   $$\lambda_{\text{retail}}(t) = \mu + \sum_{t_j < t, \text{whale}} \alpha_{\text{w}\to\text{r}} e^{-\beta (t - t_j)}$$
   The cross-excitation ratio $\text{hawkes\_whale\_to\_retail\_excite}$ measures whether whale entries trigger retail follow-through. When $\text{excite} \ge 1.2$ and $a_{\text{late\_buy\_share}} \ge 0.35$, organic momentum compensates for sparse wallet reputation history.

#### Code & Feature Mapping
- `min_mkt_hit5_24h`: Calibrated in `policy.py::calibrate_policy_thresholds()` (lines 116–124).
- `a_late_buy_share`: Computed in `features.py::amm_feats()` (line 131).
- `hawkes_feats`: Computed in `features.py::hawkes_feats()` (lines 207–266).
- `min_late_buy_share`: Enforced in `policy.py::apply_reputation_policy()` (lines 182–186).

#### Empirical Lift & Failure Modes
- **Disjoint Window Sign Flip:** Enforcing $r_{\text{24h}} \ge 0.04$ sat out 14 dead days in August/September, flipping the disjoint window from **`-31.29 SOL`** to **`+2.40 SOL`**.
- *Failure Mode of Continuous Scaling:* Continuous threshold modulation $\tau = \tau_0 \cdot (r_{\text{24h}} / r_{\text{30d}})^\gamma$ scored `-7.35 SOL` disjoint because it still traded low-conviction tokens on semi-cold days. The discrete binary cutoff ($0.04$) is strictly superior.

---

### 3.4 Basin 4 — `REPUTATION_BREADTH` (30-Day Participant Breadth & Burner Wallet Reputation Propagation)

#### Exact Mathematical Mechanism & Formulation
1. **The Roster Limitation of Top-8 Scoring:**
   Standard reputation features evaluate only the top 8 AMM buyers and top 3 curve buyers. Over 30 days, smart money rotates into burner wallets ($n < 3$), resulting in neutral scores ($0.05$) and missed runners.
2. **Full-Participant Roster Aggregation:**
   Evaluates all first-minute buyers ($w \in \mathcal{R}(m)$).
   $$\text{rep\_hit5\_wmean} = \frac{\sum_{w \in \mathcal{R}(m)} \sqrt{\text{sol}_w} \cdot \hat{p}_5(w)}{\sum_{w \in \mathcal{R}(m)} \sqrt{\text{sol}_w}}$$
   $$\text{rep\_known\_share} = \frac{\sum_{w \in \mathcal{R}(m), n_w \ge 3} \text{sol}_w}{\sum_{w \in \mathcal{R}(m)} \text{sol}_w}$$
3. **1-Hop Burner Co-Buy Spectral Propagation (`propagate_burner_reputation`):**
   If burner wallet $u$ ($n_u < 3$) co-buys token $m$ alongside known warm wallets $\mathcal{W}_{\text{warm}}$, $u$ inherits their SOL-weighted mean track record with closed-form self-exclusion and Bayesian shrinkage:
   $$\hat{p}_{\text{prop}}(u) = \frac{\sum_{v \in \mathcal{W}_{\text{warm}}} \sqrt{\text{sol}_v} \cdot \hat{p}_5(v) + \alpha_{\text{prior}} \cdot \mu_{\text{prior}}}{\sum_{v \in \mathcal{W}_{\text{warm}}} \sqrt{\text{sol}_v} + \alpha_{\text{prior}}}$$
4. **PPMI TruncatedSVD Cabal Embeddings:**
   Computes Positive Pointwise Mutual Information over the co-buy graph and extracts 16-dimensional wallet embeddings via `TruncatedSVD`, detecting coordinated burner rings.
5. **Confidence-Weighted Reputation Score:**
   $$\text{score}_{\text{breadth}} = \text{rep\_buyer\_rate5} + 0.25 \cdot \text{rep\_best\_buyer\_rate5} + 0.015 \cdot \text{rep\_known\_share}$$

#### Code & Feature Mapping
- `breadth_reputation_features`: Implemented in `src/qaggle/reputation.py` (lines 700–865).
- `propagate_burner_reputation`: Implemented in `src/qaggle/reputation.py` (lines 1049–1147).
- `cabal_wallet_scores`: Implemented in `src/qaggle/reputation.py` (lines 292–388).
- Unit tests: 13 tests passing in `tests/test_reputation_breadth.py`.

#### Empirical Lift
- **From `scratch/measured_policy.json`:**
  - Evaluated on candidate `s6e10_orthogonal_consensus_apex`:
  - 37-Fold CV: **`+30.84 SOL`** (44 takes, 10 hits, `22.73% precision`).
  - Disjoint 21-Fold OOS: **`+5.10 SOL`** (9 takes, 3 hits, **`33.33% precision`**).
  - Ex-Best-1 Day: **`+1.28 SOL`** CV / **`+1.40 SOL`** OOS.
  - Net lift over baseline: **`+4.78 SOL CV / +2.70 SOL OOS`**.

---

### 3.5 Basin 5 — `ORTHOGONAL_CONSENSUS` (Multi-Pillar Orthogonal Consensus & Miss-Recovery Criticism)

#### Exact Mathematical Mechanism & Formulation
1. **Multi-Pillar Pareto Consensus:**
   Fuses distinct non-dominated score expressions from the Pareto archive:
   $$\text{Score}_{\text{consensus}} = 0.75 \cdot (\text{rep} + 0.22 \cdot \text{best}) + 0.25 \cdot (\text{rep} + 0.25 \cdot \text{best} + 0.015 \cdot \text{known\_share})$$
   Enforces structural diversity so no single wallet calculation dominates.
2. **Conditional Miss-Recovery Critic:**
   Instead of assuming all misses lose $-1.00\text{ SOL}$, models conditional terminal payoff $\text{Loss}(x \mid \text{miss}) = \max(\text{final}_x - 1.30, -1.00)$ using LightGBM regressor $\hat{m}(x)$.
   Only admits trades where:
   $$\hat{m}(x) \ge -0.75\text{ SOL}$$
   Tokens with deep liquidity and zero creator dumping lose on average $-0.55$ to $-0.65\text{ SOL}$, lowering the break-even precision bar from $21.28\%$ to $\approx 15.5\%$.
3. **Selective Conformal Risk Control (SCRC-I) Epistemic Seed-Variance Gate:**
   Across $S = 5$ model seeds:
   $$\text{LCB}(x) = \overline{\text{EV}}(x) - \lambda_{\text{seed}} \cdot \sigma_{\text{seed}}(x) > 0.0$$
   Tokens with high disagreement across model seeds are pruned, suppressing epistemic uncertainty.

#### Code & Feature Mapping
- `ParetoArchive.synthesize_consensus_expression`: Implemented in `src/qaggle/harness/global_leap.py` (lines 237–253).
- `scrc_i_seed_gate` & `calibrate_scrc_i_pac_threshold`: Implemented in `src/qaggle/ev_engine.py` (lines 529–590).
- `_fit_miss_regressor`: Implemented in `src/qaggle/model_engine.py` (lines 262–285).
- Tree search branch `BR-G2`: Implemented in `tools/harness/run_tree_search.py`.

---

## 4. Cross-Basin Synthesis & Cumulative PnL Ladder

The table below demonstrates the cumulative evolution of performance from un-harnessed baselines to the Gold Medal frontier:

| Milestone / Architecture | Primary 37f CV | Disjoint 21f OOS | Worst Day | Ex-Best-1 CV | Precision | Status / Mechanism |
|---|---:|---:|---:|---:|:---:|---|
| **0. Naive Fixed TP (tp=5)** | `-21,025.80` | — | `-580.00` | — | 4.98% | Unconditional negative EV bleed |
| **1. All-Zero Safety Floor** | `0.00` | `0.00` | `0.00` | `0.00` | 0.0% | Free skip option (beats 60% of LB) |
| **2. GBDT 87-Feature Logloss** | `-8.91` | — | `-10.70` | — | 13.80% | Logloss dilutes 0.2% extreme tail |
| **3. Wallet Reputation (EXP-009)** | `+19.11` | `+16.31` | `-4.30` | `+5.85` | 23.50% | Bayesian shrunk 5x hit rates |
| **4. Best-Buyer Bonus (EXP-011)** | `+25.56` | **`-22.79`** | `-4.30` | `+9.60` | 23.29% | Fails disjoint bear drought (F-28) |
| **5. Anti-Sybil Bundle Gate (BR-A2)**| `+32.46` | **`-2.90`** | `-2.00` | `+18.90` | 26.92% | Cuts drawdown; still fails disjoint OOS |
| **6. Collapsed Arms (EXP-017)** | `+36.36` | **`-0.20`** | `-2.00` | `+6.80` | 22.00% | F-29 arm collapse to un-gated tp=7 |
| **7. Causal 24h + Bundle Floor (EXP-018)** | **`+26.06`** | **`+2.40`** | **`-2.00`** | **`+12.50`** | **24.49%** | **Current Active Champion Safe Floor** |
| **8. Consensus + Breadth (BR-G2)** | **`+30.84`** | **`+5.10`** | **`-2.00`** | **`+1.28`** | **22.73%** | Basin 4 + 5 verified candidate |
| **9. Multi-Barrier Step-Up (EXP-020)** | **`+37.36`** | **`+6.10`** | **`-2.00`** | **`+7.80`** | **22.45%** | **Frontier Champion (`q0.998_w0.25_stp7`)** |
| **10. Full 5-Basin Consensus Target** | **`> +40.00`** | **`> +7.50`** | **`>= -1.50`** | **`> +10.00`** | **`> 25.0%`** | **Top 10 Gold Medal Target** |

---

## 5. Competition Constraints & Verification Invariants

Every proposed mechanism strictly adheres to all binding competition rules:
1. **CPU Runtime Budget (< 1h):**
   - The verified `reputation_policy_cascade.ipynb` runs in **`51.1 seconds`** on Kaggle 4-core CPU (well within the 1-hour bot timeout and 3.5h Kaggle CPU limit).
2. **Internet Disabled / Zero External Calls:**
   - No external APIs, Solana RPC nodes, or on-chain lookups. All features derive solely from attached data files.
3. **Strict Causal Evaluation (No Future Leakage):**
   - Decisions for token $i$ depend only on history resolved at least 2 hours before the fold day ($mt \le \text{day\_start} - 7200\text{s}$).
   - No test-set quantiles, ranks, or scalers (`check_pitfalls.py`).
4. **One-Token-One-Decision (Batch Invariance):**
   - Removing rows from the evaluation set does not change the decision or take-profit level of surviving tokens (`check_batch_invariance.py`).
   - Verified in unit tests: `assert np.array_equal(tp_full[:3], tp_sub)`.

---

## 6. Prioritized Multi-Phase Implementation Roadmap

### Phase 1: Promote & Pin `EXP-020` Multi-Barrier Step-Up Leap (Immediate / Hours 0–2)
- **Objective:** Lock in the leap from `+26.06 SOL` to **`+37.36 SOL`** 37f CV and `+2.40 SOL` to **`+6.10 SOL`** disjoint OOS.
- **Action Items:**
  1. Update `CHAMPION.json` with `q0.9980_w0.25_b2.0_m0.04_stp7.0` metrics.
  2. Synchronize `notebooks/kernels/reputation_policy.py` with `STEP_UP_TP = 7.0`, `STEP_UP_QUANTILE = 0.9992`, `MIN_STEP_UP_SOL = 180.0`.
  3. Push kernel `v5` to Kaggle, upload to `@pumpfun_competition_bot`, and send `/use v5`.

### Phase 2: Feature-Store Expansion & Breadth Materialization (Hours 2–6)
- **Objective:** Make full-participant breadth features (`rep_known_share`, `rep_hit8_wmean`) accessible on `fresh30`.
- **Action Items:**
  1. Materialize `data/processed/rep_clean_30dhist_breadth.parquet` including `rep_known_share` and `curve_inventory_exit_share`.
  2. Wire `breadth_reputation_features` and `propagate_burner_reputation` into the evaluation pipeline.

### Phase 3: Miss-Recovery Critic & SCRC-I Conformal Calibration (Hours 6–12)
- **Objective:** Deploy Basin 5 miss-recovery regression and 5-seed conformal risk control to protect against bear drawdowns during the 14-day bot run.
- **Action Items:**
  1. Fit `_fit_miss_regressor` on resolved calibration misses to estimate $\hat{m}(x)$.
  2. Implement `scrc_i_seed_gate` with PAC-calibrated confidence bounds.

### Phase 4: Final Pre-Freeze Verification & Daily Rotation (Ongoing to 2026-11-30)
- **Objective:** Maintain zero-staleness daily rotation and readiness audits.
- **Action Items:**
  1. Execute `tools/datasets/day_tapes.py --newest-missing` daily.
  2. Verify byte-identical outputs with `tools/checks/check_kernel_readiness.py`.
  3. Ensure final pinned notebook version is active on `@pumpfun_competition_bot` before freeze on 2026-11-30 23:59 UTC.
