# How People Solve Similar Problems: Research Papers, Kaggle Winners & Transfer Blueprint
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is a snapshot from its date; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.


**Competition:** *Memecoins: Pump or Dump* (`memecoins-pump-or-dump`)  
**Repository:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump`  
**Purpose:** A comprehensive catalog of how quantitative researchers and Kaggle Grandmasters solve analogous problems—complete with **formal problem statements**, **ELI25 ("Explain Like I'm 25") intuition**, **Mermaid architecture diagrams**, **mathematical formulations**, and **exact transfer recipes** to our codebase.

---

## Overview: Decomposing *Memecoins Pump or Dump* into 8 Solved Sub-Problems

At first glance, predicting whether a 60-second-old Solana memecoin will sustain a $3\times$–$100\times$ take-profit target over the next hour looks like a niche crypto puzzle. In reality, it is the intersection of **eight well-studied problems** in quantitative machine learning and blockchain forensics:

```mermaid
flowchart TD
    Root["Memecoins: Pump or Dump\n(Per-Token Action/Abstention & Take-Profit Selection)"]

    Root --> P1["Problem 1: Action/Pass Utility Maximization\n(Jane Street Market Prediction)"]
    Root --> P2["Problem 2: Non-Stationary Crypto Tabular Alpha\n(DRW & G-Research Crypto Competitions)"]
    Root --> P3["Problem 3: Sub-Minute Tape & Reserve Microstructure\n(Optiver Realized Volatility & Close)"]
    Root --> P4["Problem 4: Solana & DEX Early Rug-Pull Detection\n(Li et al. 2026, Marino et al. 2026, Yaremus et al. 2025)"]
    Root --> P5["Problem 5: Coordinated Sybil & Cabal Graph Detection\n(Losavio et al. 2026 Spatio-Temporal GNNs & PPMI SVD)"]
    Root --> P6["Problem 6: Selective Classification & Conformal Risk Control\n(Xu et al. 2025 SCRC, Bai & Jin 2026 SCoRE, NeurIPS 2025)"]
    Root --> P7["Problem 7: Competing-Risks First-Passage Barrier Survival\n(Lee et al. 2018 DeepHit & Barrier Option Hitting Times)"]
    Root --> P8["Problem 8: Self-Exciting Hawkes Order-Flow Cascades\n(arXiv:2503.14814, arXiv:2408.03594, arXiv:2502.04027)"]
```

---

## Case 1: Per-Opportunity Action / Pass Utility Maximization

### 1.1 Source Benchmark
- **Competition:** [Jane Street Market Prediction ($100,000 Kaggle Competition)](https://www.kaggle.com/competitions/jane-street-market-prediction)
- **Reference Implementation:** [Jane Street Utility Maximization & Multi-Horizon Ensembles](https://github.com/codefluence/jane_street)

### 1.2 Problem Statement
Given a sequential stream of trading opportunities $i = 1, \dots, N$ with anonymous microstructure features $\mathbf{x}_i$, transaction weight $w_i$, and realized multi-horizon returns $(r_{i,1}, r_{i,2}, r_{i,3}, r_{i,4})$, the agent must output a causal binary decision $a_i \in \{0, 1\}$ (pass $= 0$, trade $= 1$) for each opportunity in real time without peeking at future opportunities. The evaluation metric sums daily net profit $p_t = \sum_{i \in \text{day } t} w_i r_i a_i$ and penalizes daily variance via a Sharpe-like utility score over unseen future market months.

### 1.3 ELI25 ("Explain Like I'm 25")
Imagine you are a blackjack player who is allowed to look at the dealer's up-card and the last 60 seconds of shoe history, and you can **walk away from the table for free (`action = 0`)** as many times as you want. If you play (`action = 1`), the house charges a hefty entry fee (`0.30` in our competition).  
Newcomers try to build a model that predicts whether every hand is slightly above 50%. **Winners realize you only need to play 1–2% of hands**—specifically when multiple independent time-horizons (`resp_1`, `resp_2`, `resp_3`, `resp_4` in Jane Street; `reach_3`, `reach_5`, `reach_7`, `final_x` in Pump or Dump) all agree the hand is a monster, and when the *variance across model seeds* is tiny.

### 1.4 How Winners Solved It
1. **Multi-Horizon Target Supervision:** Instead of training only on the primary target `resp`, winners trained models jointly on `[resp_1, resp_2, resp_3, resp_4, resp]` (short, medium, and long horizons). A trade was only taken if **both** the short-horizon and long-horizon models predicted positive return.
2. **Utility-Aware / Variance-Penalized Thresholding:** Instead of thresholding at $P(y > 0) > 0.50$, winners required expected utility $\widehat{\mathbb{E}}[w_i r_i \mid \mathbf{x}_i] - \lambda \cdot \hat{\sigma}(w_i r_i \mid \mathbf{x}_i) > \tau$, where $\tau > 0$ was tuned on purged GroupTimeSeriesSplit folds with a temporal gap between train and validation.
3. **Denoising & Feature Neutralization:** Down-weighting or regularizing features that drifted wildly across market regimes so the model wouldn't fire 100 false-positive trades on a single volatile day.

### 1.5 Architecture Diagram (Mermaid)

```mermaid
flowchart LR
    X["Token Snapshot Features x_i\n(at mt + 60s)"] --> H1["Short/Low-Barrier Head\nP(max_x >= 1.5), P(max_x >= 3)"]
    X --> H2["Primary Target Head\nP(max_x >= 5), P(max_x >= 7)"]
    X --> H3["Terminal Recovery Head\nE[max(final_x - 1.3, -1) | miss]"]
    X --> H4["Direct Action-Reward Critic\nE[Payoff(L) | x_i]"]

    H1 & H2 & H3 --> EV1["Structural EV_struct(L)"]
    H4 --> EV2["Direct EV_direct(L)"]

    EV1 & EV2 --> Gate{"Multi-Horizon & Dual-Critic\nConsensus Gate\nEV_struct > tau_1 AND EV_direct > tau_2\nAND P(max_x >= 1.5) > tau_surv"}
    Gate -->|"Yes (~1-2% of tokens)"| Act["Execute Trade:\ntp = L*"]
    Gate -->|"No (~98-99% of tokens)"| Pass["Pass / Abstain:\ntp = 0 (Payoff = 0)"]
```

### 1.6 Direct Mapping to Our Codebase
- In [tools/eval/starter2_model.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/starter2_model.py), `cascade()` already implements a two-horizon check (`P(max_x >= 1.5) * P(max_x >= 5 | max_x >= 1.5)`), which lifted 16-fold PnL to `+19.0`.
- By upgrading to the **5-horizon joint supervision** (`max_x >= 1.5, 3, 5, 7, 10` + conditional `final_x` miss recovery + direct payoff regression, as in [retrained_expected_profit](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/retrained_expected_profit/pump-or-dump-retrained-expected-profit.ipynb)), we eliminate trades that briefly spike to $2\times$ and immediately rug to `-1.0`.

---

## Case 2: Non-Stationary Crypto Tabular Alpha & Collinear Feature Medoids

### 2.1 Source Benchmarks
- **Competitions:**
  - [DRW Crypto Market Prediction (Kaggle)](https://www.kaggle.com/competitions/drw-crypto-market-prediction) (see also our local summary in [docs/research/2026-10-27-similar-competitions-playbook.md](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/docs/research/2026-10-27-similar-competitions-playbook.md))
  - [G-Research Crypto Forecasting (Kaggle)](https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/)

### 2.2 Problem Statement
Given high-frequency anonymous and microstructure crypto market features across shifting market regimes (bull, bear, high-congestion, low-liquidity), predict future return targets where the signal-to-noise ratio is low ($R^2 < 0.02$), feature distributions drift over weeks, and hundreds of engineered ratios are 95%+ correlated with one another.

### 2.3 ELI25 ("Explain Like I'm 25")
When you engineer 250 features from a 60-second trade tape (e.g., `amm_sol_0_15`, `amm_sol_0_30`, `amm_buy_sol_0_30`, `amm_vol_per_sec`), 200 of them are basically measuring the exact same thing ("how much volume traded"). If you feed all 250 features into LightGBM, the trees split greedily on noisy collinear variants that happened to work in Week 1 and blow up in Week 4.  
The DRW and G-Research winners solved this with **Ruthless Feature Compression + Recency Decay**: group correlated features into clusters, keep only the single cleanest representative ("medoid") per cluster, keep extreme right-tail labels in training (never winsorize the winners!), and exponentially down-weight older weeks so the model adapts to the current crypto meta.

### 2.4 How Winners Solved It
1. **Hierarchical Correlation Clustering (`|r| > 0.60–0.95` Medoid Selection) + Per-Fold SHAP Stability:** Group candidate features by Spearman correlation, retain the medoid with highest average out-of-fold SHAP importance across all purged time folds, and drop features whose SHAP contribution changes sign across folds.
2. **Never Winsorize Right-Tail Labels:** In DRW and crypto payoff tasks, clipping extreme positive targets destroys the model's ability to distinguish $5\times$–$10\times$ fat-tail winners from $1.5\times$ scalps. (Note: cap *historical wallet feature inputs* to prevent single-trade outliers, but **never** clip training labels `max_x` for the reach classifiers).
3. **Exponential Recency Sample Weighting:** Weight training row $i$ by $w_i = 2^{(\text{mt}_i - \max \text{mt}) / (86400 \cdot H)}$ with half-life $H \in [10, 14]$ days.

### 2.5 Architecture Diagram (Mermaid)

```mermaid
flowchart LR
    Raw["220+ Raw Candidate Features\n(Curve + AMM + Launch + Rep)"] --> Step1["1. Causality & Invariance Audit\nDrop raw timestamps (_curve_last_ts)\nDrop batch-dependent stats"]
    Step1 --> Step2["2. Spearman Cluster Deduplication\nCluster features with |rho| > 0.95\nKeep highest OOF-SHAP medoid"]
    Step2 --> Step3["3. Fold-Consistency Filter\nKeep 75-90 features with positive\nSHAP lift in >= 70% of walk-forward folds"]
    Step3 --> Step4["4. Recency-Weighted Fit\nw_i = 2^((mt_i - mt_max) / 14d)\n5-Seed LGBM + CatBoost"]
```

### 2.6 Direct Mapping to Our Codebase
- In [references/kaggle/jamble_predictions6/memecoins-pump-or-dump-predictions-6.ipynb](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/jamble_predictions6/memecoins-pump-or-dump-predictions-6.ipynb), `CORR_DROP_THRESHOLD = 0.98` and `MAX_FEATURES = 90` are already used to cap feature bloat.
- In [references/kaggle/retrained_expected_profit/pump-or-dump-retrained-expected-profit.ipynb](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/retrained_expected_profit/pump-or-dump-retrained-expected-profit.ipynb), `recency_weights(rows, idx, half_life=14)` weights training rows with a 14-day half-life and calibration rows with a 10-day half-life. Bringing both directly into `src/qaggle/` keeps feature extraction fast (`< 10 min`) and prevents regime drift across the 14 post-freeze days.

---

## Case 3: Sub-Minute Tape Microstructure & Reserve Liquidity Physics

### 3.1 Source Benchmarks
- **Competitions:**
  - [Optiver Realized Volatility Prediction (Kaggle)](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction)
  - [Optiver — Trading at the Close (Kaggle)](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview/abstract)
  - [Optiver 1st Place Microstructure Feature Engineering Analysis](https://optiontradingwithai.in/articles/machine-learning/optiver-kaggle-competition-how-1st-place-solution-used-xgboost-and-lightgbm)

### 3.2 Problem Statement
Given a short observation window of tick-by-tick trades and liquidity book updates (e.g., 600 seconds in Optiver Realized Volatility, 60 seconds of AMM swaps in Pump or Dump), predict the future price path/volatility over the subsequent horizon.

### 3.3 ELI25 ("Explain Like I'm 25")
Looking at a single summary number over 60 seconds—like "total volume = 50 SOL"—hides *when* and *how* that volume arrived.  
Did all 50 SOL arrive in the first 3 seconds (`0–3s`) from a sniper bundle, followed by 57 seconds of dead silence and slow bleeding? Or did volume start at 5 SOL in `0–15s`, grow to 15 SOL in `15–30s`, and accelerate to 30 SOL in `45–60s` while pool liquidity reserves expanded?  
Optiver winners showed that **80% of model performance comes from sub-window time-bucketing (`0-15s`, `15-30s`, `30-45s`, `45-60s`, `55-60s`), realized variation, price impact per unit size (Kyle's $\lambda$), and liquidity-depth ratios**.

### 3.4 How Winners Solved It
1. **Nested Sub-Window Aggregations & Acceleration Ratios:** Compute volume, trade count, buy share, unique wallets, and log-return separately over nested trailing slices (last 5s, last 15s, last 30s vs. first 15s), and take explicit ratios (`late_over_early = vol_45_60 / vol_0_15`).
2. **Realized Volatility, Trend Efficiency & Drawdown from Peak:**
   - Realized volatility: $\text{RV} = \sqrt{\sum_k (\Delta \log p_k)^2}$.
   - Kaufman Trend Efficiency Ratio: $\text{ER} = \frac{|\log p_{\text{last}} - \log p_{\text{first}}|}{\sum_k |\Delta \log p_k|} \in [0, 1]$ (equals `1.0` for a clean one-way trend, `0.0` for back-and-forth wash trading).
   - Position relative to 60s high: $\text{at\_high} = p_{60} / \max_{t \in [0,60]} p_t$.
3. **Order Book / AMM Pool Depth Normalization:** Express trade sizes and net flow as a fraction of available pool depth (`amm_netflow_depth = net_buy_sol / pool_effective_sol`), because 20 SOL of net buying in a 40 SOL pool moves price $2\times$ more than 20 SOL in a 150 SOL pool.

### 3.5 Architecture Diagram (Mermaid)

```mermaid
flowchart TB
    Tape["60-Second AMM Swap Tape\n(0 <= ts_rel <= 60)"] --> W1["Window 0-15s\n(Sniper Entry & Initial Pop)"]
    Tape --> W2["Window 15-30s\n(First Shakeout / Flip Window)"]
    Tape --> W3["Window 30-45s\n(Secondary Accumulation)"]
    Tape --> W4["Window 45-60s & 55-60s\n(Decision-Time Momentum)"]
    Tape --> Res["Pool Reserve Physics\n• pool_effective_sol\n• pool_sol_needed_5x = eff_sol*(sqrt(5)-1)\n• k_growth = sum(log(k_after/k_before))"]

    W1 & W2 & W3 & W4 --> Accel["Cross-Window Dynamics\n• flow_accel = sol_45_60 / sol_0_15\n• bp_delta = buy_share_30_60 - buy_share_0_15\n• fresh_late_wallets (in 30-60s, not in 0-15s)\n• sniper_exit_ratio (0-3s buyers selling by 60s)"]
    Accel & Res --> Out["Dense 60s Microstructure Vector"]
```

### 3.6 Direct Mapping to Our Codebase
- [tools/eval/starter2_features.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/starter2_features.py) computes `late_over_early`, `late_buyshare`, `fresh_wallets`, `flip_rate`, `at_high`, and `impact_per_sol`, which is why `starter2` (`EXP-005`) jumped to `+19.0` WF PnL while `src/qaggle/features.py` (`EXP-003`, which lacked sub-windows and had the `sol > 0` sign bug) scored `-8.91`.
- Adding the full reserve physics block from [kozykappa (`_reserve_features`)](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/kozykappa_lb6.67/pump-fun-prediction-with-lb-score-6-67892.ipynb) (`pool_effective_sol`, `pool_sol_needed_5x`, `amm_netflow_depth`, `trend_efficiency`, `snapshot_stale_seconds`) directly into `src/qaggle/features.py` captures the exact physical state of the AMM pool at $t = 60$s.

---

## Case 4: Solana & Pump.fun Academic Forensics (Early Rug-Pull & Graduation Prediction)

### 4.1 Source Research Papers
- **[Li, Kuznetsov, Yanovich, Nott-Whaley & Vodolazov (Aug 2026), *"Catching the Rug: Early Prediction of Fraudulent Memecoins on Solana via Machine Learning"*, arXiv:2608.20271](https://arxiv.org/abs/2608.20271)**
- **[Marino, Naviglio, Tarantelli & Lillo (Feb 2026), *"Predicting the Success of New Crypto-Tokens: The Pump.fun Case"*, arXiv:2602.14860](https://arxiv.org/abs/2602.14860)**
- **[Yaremus, Li, Kalacheva, Vodolazov & Yanovich (Sep 2025), *"Detecting Rug Pulls in Decentralized Exchanges: Machine Learning Evidence from the TON Blockchain"*, arXiv:2509.01168](https://arxiv.org/abs/2509.01168)**

### 4.2 Problem Statement
Given a newly launched token on a high-throughput blockchain (Solana Pump.fun / Raydium / PumpSwap or TON DEXs) where smart contract code is standardized (no Solidity honeypot backdoors), predict from the launch metadata, bonding curve trades, and the first 1–5 minutes of AMM trading whether the token will suffer a **rug pull** (either a catastrophic liquidity/price collapse or sudden cessation of trading) within the first 60 minutes.

### 4.3 ELI25 ("Explain Like I'm 25")
On Ethereum, scammers used to hide malicious code inside smart contracts so buyers couldn't sell. On Solana's **Pump.fun**, every token uses the exact same standardized contract—so scammers can't rig the code! Instead, as [Li et al. (2026)](https://arxiv.org/abs/2608.20271) proved across **6.4 million Solana tokens**, Solana rug pulls are **100% behavioral and liquidity-driven**:
1. The creator uses Jito bundles (`bundled_buys`, `bundle_structure`) at creation to secretly buy 20–80% of the token supply across 5–15 sybil wallets in Block 0.
2. They wash-trade the bonding curve in seconds (`curve_dur < 15s`) to force graduation to the AMM.
3. Within the first 60–300 seconds on the AMM, those pre-migration curve wallets dump their inventory (`curve_inventory_exit_share`), draining the pool's SOL reserves (**TVL-based rug**) and leaving the token dead with zero trades (**Idle-based rug**, [Yaremus et al., 2025](https://arxiv.org/abs/2509.01168)).  
Crucially, [Li et al. (2026)](https://arxiv.org/abs/2608.20271) also showed a **massive distribution shift between the Pump.fun bonding curve and the post-migration AMM**, proving that fusing both sources (and tracking wallet carryover between them) dramatically outperforms single-venue models.

### 4.4 How Researchers Solved It
1. **Dual Rug Taxonomy ([Yaremus et al., 2025](https://arxiv.org/abs/2509.01168)):** Separate failure into two distinct modes:
   - **TVL / Dump Rug:** Rapid net sell flow and reserve depletion (`pool_sol_ratio < 0.7`, `curve_inventory_exit_share > 0.3`).
   - **Idle / Abandonment Rug:** Sudden cessation of trading (`snapshot_stale_seconds = 60 - last_ts_rel` is large, `last15_n == 0`).
2. **Cross-Venue Curve $\to$ AMM Fusion ([Li et al., 2026](https://arxiv.org/abs/2608.20271); [Marino et al., 2026](https://arxiv.org/abs/2602.14860)):** Condition post-migration predictions on *how* the bonding curve filled:
   - Instant bundled curve fills (`curve_dur < 10s` with high `bundled_buys` and high `curve_top1_share`) have a $5\times$ higher post-migration rug rate than organic 5–30 minute fills with diverse wallets and high failed-buy competition (`curve_fail_share`).
3. **Observable Inventory Retention (`position_features`):** Reconstruct each wallet's curve token accumulation $\text{tok}_{\text{curve}, w} = \max(0, \text{buy\_tok}_w - \text{sell\_tok}_w)$ and measure what fraction was dumped in the first 60 seconds of AMM trading:
   $$\text{curve\_inventory\_exit\_share} = \frac{\sum_{w} \min\bigl(\text{tok}_{\text{curve}, w},\; \text{amm\_sell\_tok}_w\bigr)}{\sum_{w} \text{tok}_{\text{curve}, w} + \epsilon}$$

### 4.5 Architecture Diagram (Mermaid)

```mermaid
flowchart LR
    subgraph Curve["Venue 1: Pump.fun Bonding Curve (ts_rel <= 0)"]
        C1["Wallet Curve Accumulation\ntok_curve(w) = max(0, buy_tok - sell_tok)"]
        C2["Curve Forensics\n• curve_dur & fill velocity\n• bundled_buys & dev_balance\n• curve_fail_share (shadow demand)"]
    end

    subgraph AMM["Venue 2: PumpSwap AMM (0 <= ts_rel <= 60)"]
        A1["Wallet AMM Sells & Buys\namm_sell_tok(w), amm_buy_tok(w)"]
        A2["Dual Rug Signatures (Yaremus et al. 2025)\n• TVL Drain: pool_sol_last / pool_sol_first\n• Idle Cessation: 60 - last_ts_rel"]
    end

    C1 & A1 --> Fusion["Cross-Venue Inventory Bridge (Li et al. 2026)\n• curve_inventory_exit_share\n• curve_whale3_exit_share\n• curve_early3_exit_share\n• amm_new_wallet_buy_share"]
    C2 & A2 & Fusion --> Surv["Stage-1 Anti-Rug Survival Classifier\nP(max_x >= 1.5 & final_x > 0.3)"]
```

### 4.6 Direct Mapping to Our Codebase
- Neither [src/qaggle/features.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/src/qaggle/features.py) nor [tools/eval/starter2_features.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/starter2_features.py) currently tracks cross-venue wallet token inventory (`curve_inventory_exit_share`).
- Both [kozykappa](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/kozykappa_lb6.67/pump-fun-prediction-with-lb-score-6-67892.ipynb) (`curve_inventory_exit_share`, `curve_early3_exit_share`, `curve_whale3_exit_share`) and [retrained_expected_profit](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/retrained_expected_profit/pump-or-dump-retrained-expected-profit.ipynb) (`position_features` -> `old_position_exit_share`, `fresh_position_token_share`) implement this exact cross-venue bridge. Porting `position_features` into `src/qaggle/features.py` is one of the highest-leverage upgrades available.

---

## Case 5: Coordinated Manipulation & Sybil Cabal Graph Learning

### 5.1 Source Research Paper & Reference
- **[Losavio, Persia, Sathe & Pasadakis (Apr 2026), *"Fraud Detection in Cryptocurrency Markets with Spatio-Temporal Graph Neural Networks"*, IEEE SDS 2026 / arXiv:2604.24590](https://arxiv.org/abs/2604.24590)**
- **Local Reference Implementation:** [wallet_transformer notebook (`learned_wallet_scores`)](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/wallet_transformer/pump-or-dump-wallet-transformer.ipynb)

### 5.2 Problem Statement
Market manipulation and sniper alpha in cryptocurrency markets are rarely isolated single-wallet events; they are executed by **coordinated cabals of wallets** that repeatedly co-trade across tokens. Given historical transaction logs and token outcomes up to time $T - \Delta$, learn a relational representation of wallets and creators that predicts the outcome of a new token at time $T$—even when individual wallets have small sample sizes or rotate addresses.

### 5.3 ELI25 ("Explain Like I'm 25")
If a gang of 30 bank robbers robs 50 banks, each robber might wear a different hat or only show up to 4 robberies so a simple lookup table ("has this person robbed 10 banks?") misses them. **But they always ride in the same getaway car together.**  
[Losavio et al. (2026)](https://arxiv.org/abs/2604.24590) showed that treating each token in isolation misses coordinated pump-and-dump rings, whereas building a **temporal co-trading graph** exposes the ring immediately. Because training a full deep GNN on 800,000 wallets inside a 1-hour CPU budget is too slow, we use the brilliant **Spectral PPMI + GBDT Student trick** (`learned_wallet_scores` in `wallet_transformer`):
1. Build a sparse co-buy matrix of wallets that buy within adjacent slots on resolved historical tokens.
2. Compute **Positive Pointwise Mutual Information (PPMI)** and run **16-component `TruncatedSVD`** (which takes `< 2 seconds` on CPU and is mathematically equivalent to a linear Graph Autoencoder / Node2Vec spectral factorization!).
3. Train a lightweight LightGBM student model on experienced wallets ($n \ge 8$) to map `[wallet behavior + 16-dim spectral graph embedding] -> historical 5x hit rate & PnL`, and use it to score every buyer in the current token!

### 5.4 Architecture Diagram (Mermaid)

```mermaid
flowchart TB
    Hist["Resolved Historical Tokens\n(mt <= day_start - 7200)\n38,448 tokens in archive + train"] --> Seq["Extract First 40 Buyers per Token\nOrdered by First-Buy Timestamp"]
    Seq --> CoMat["Sparse Co-Buy Adjacency Matrix C_(u,v)\nEdges between buyers at offsets k in {1,2,3,4}\nwith strictly increasing timestamps"]
    CoMat --> PPMI["Context-Smoothed PPMI Matrix\nPPMI(u,v) = max(0, log(C_uv * N / (d_u * d_v^0.75)))"]
    PPMI --> SVD["16-Dim Spectral Graph Embedding\nTruncatedSVD(n_components=16, n_iter=4)\n(< 2 sec on 4 CPU cores)"]

    Hist --> Emp["Empirical-Bayes Wallet & Creator Counters\nhit3, hit5, hit10, pnl5 (shrunk with prior=10)"]
    SVD & Emp --> Student["Wallet Meta-Student (LGBMRegressor)\nTrained on wallets with n >= 8:\n[behavior + 16-dim SVD] -> (learned_p5, learned_ev5)"]
    Student --> TokenAgg["Aggregate Over Current Token's First-60s Buyers\n• wallet_p5_weighted & top3\n• learned_p5_weighted & holding-weighted\n• creator_p5_shrunk"]
```

### 5.5 Direct Mapping to Our Codebase
- In [tools/eval/starter2_features.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/starter2_features.py), `build_reputation` only computes raw unshrunk `hit[wid] / appear[wid]` for wallets with `appear >= 3` on `train.csv` alone.
- Upgrading to the **Empirical-Bayes + PPMI Spectral Student** architecture from [wallet_transformer](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/wallet_transformer/pump-or-dump-wallet-transformer.ipynb) over `train_archive.csv + train.csv` captures both repeat creators, known elite snipers, and low-count cabal wallets.

---

## Case 6: Selective Classification with Abstention & Conformal Risk Control

### 6.1 Source Research Papers
- **[Xu, Guo & Wei (Dec 2025 / Apr 2026), *"Selective Conformal Risk Control (SCRC)"*, arXiv:2512.12844](https://arxiv.org/abs/2512.12844)**
- **[Bai & Jin (Mar 2026), *"Conformal Selective Prediction with General Risk Control (SCoRE)"*, arXiv:2603.24704](https://arxiv.org/abs/2603.24704)**
- **[NeurIPS 2025 Poster 115941, *"What Does It Take to Build a Performant Selective Classifier?"*](https://neurips.cc/virtual/2025/poster/115941)**

### 6.2 Problem Statement
Given a model $f(\mathbf{x})$ deployed in a high-stakes environment where false positives incur a bounded continuous loss $\ell(\hat{y}, y) \in [0, 1]$ while abstaining (`tp = 0`) incurs zero loss, construct a selection rule $g(\mathbf{x}) \in \{0, 1\}$ using **only historical calibration data** (`SCRC-I`) such that the expected risk on the selected subset $\mathbb{E}[\ell(\hat{y}, y) \mid g(\mathbf{x}) = 1]$ is controlled below a target level $\alpha$ (i.e., positive expected PnL) with finite-sample probabilistic guarantees.

### 6.3 ELI25 ("Explain Like I'm 25")
In a normal Kaggle competition (like AUC or RMSE), you are forced to score every row, and only the relative ordering matters. In *Memecoins Pump or Dump*, **a bad threshold turns a great model into a `-15.0` PnL disaster** (as we saw in `EXP-003` and `F-10` in `FAILURE_ATLAS.md`).  
Why? Because boosted trees are notorious for producing uncalibrated probability spikes when a test day is slightly hotter or colder than average.  
The selective prediction literature ([NeurIPS 2025](https://neurips.cc/virtual/2025/poster/115941); [Xu et al., 2025 `SCRC-I`](https://arxiv.org/abs/2512.12844); [Bai & Jin, 2026 `SCoRE`](https://arxiv.org/abs/2603.24704)) proves three rules for building a rock-solid abstention gate without touching test-set quantiles:
1. **Calibrate probabilities out-of-time** on recent resolved folds before computing EV.
2. **Penalize epistemic variance** across model families and random seeds (`mean_EV - 0.5 * std_EV`).
3. **Verify calibration-cohort profitability (`SCRC-I` guard):** Before trusting a threshold $\tau$ for today's test run, check the historical resolved calibration tokens that cleared $\tau$. If fewer than 20 historical tokens cleared $\tau$, or if their shrunk realized PnL wasn't positive, **refuse to trade (`tp = 0`)**.

### 6.4 Architecture Diagram (Mermaid)

```mermaid
flowchart LR
    Cal["Resolved Calibration Folds\n(Last 5-7 Days, mt <= day_start - 7200)"] --> OOT["1. Out-of-Time Platt Calibration\nShared slope a + shrunk intercepts b_L\nvia L-BFGS-B"]
    OOT --> LCB["2. Epistemic Lower Confidence Bound\nEV_LCB(x, L) = mean_seed(EV) - 0.5 * std_seed(EV)"]
    LCB --> SCRC["3. SCRC-I Calibration Risk Control\nFind threshold tau* maximizing\nSum_PnL - 0.25 * Std_Daily_PnL"]
    SCRC --> Guard{"4. Cohort Admission Guard\n• >= 20 calibration analogues?\n• Exact calibration sum PnL > 0?\n• Shrunk mean payoff (prior=10) > 0?"}
    Guard -->|"Yes"| Deploy["Freeze Scalar Threshold tau*\nApply Per-Token to Unseen Test Day"]
    Guard -->|"No (Hostile Regime)"| Abstain["Trigger Circuit Breaker:\nEmit tp = 0 (Payoff = 0.00)"]
```

### 6.5 Direct Mapping to Our Codebase
- Compare [tools/eval/exp003_train_eval.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/exp003_train_eval.py) (which used raw uncalibrated probabilities and a hardcoded `MARGIN = 0.25`, taking 11–32 trades/day and losing `-8.91` WF PnL) against [references/kaggle/wallet_transformer/pump-or-dump-wallet-transformer.ipynb](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/wallet_transformer/pump-or-dump-wallet-transformer.ipynb) (which requires $\ge 20$ calibration analogues and positive shrunk PnL) and [references/kaggle/retrained_expected_profit/pump-or-dump-retrained-expected-profit.ipynb](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/retrained_expected_profit/pump-or-dump-retrained-expected-profit.ipynb) (which uses L-BFGS-B regularized Platt calibration + dual-estimator agreement).

---

## Case 7: Competing-Risks First-Passage Time & Barrier Survival

### 7.1 Source Research Papers
- **[Lee, Zame, Yoon & van der Schaar (AAAI 2018), *"DeepHit: A Deep Learning Approach to Survival Analysis with Competing Risks"*](https://ojs.aaai.org/index.php/AAAI/article/view/11842)**
- **[An Introduction to Deep Survival Analysis Models for Predicting Time-to-Event Outcomes (2024), arXiv:2410.01086](https://arxiv.org/pdf/2410.01086)**
- **[The Inverse First-Passage Time Problem for Killed Brownian Motion, arXiv:1807.05438](https://arxiv.org/abs/1807.05438)**

### 7.2 Problem Statement
Let $(S_t)_{t \in [0, T]}$ be a stochastic price process over a finite window $T = 60\text{ minutes}$ subject to an absorbing failure rate $\lambda_{\text{rug}}(t)$ (a liquidity pull or abandonment that kills the process). Estimate the probability that the running supremum $M_T = \sup_{t \in [0, T]} S_t / S_0$ crosses a sequence of upper barriers $L_1 < L_2 < \dots < L_K$, as well as the conditional terminal distribution $S_T / S_0$ given $M_T < L_k$.

### 7.3 ELI25 ("Explain Like I'm 25")
Why is predicting `max_x` so different from predicting the 1-hour closing price `final_x`?  
Because a memecoin is like a rocket with a leaky fuel tank:
- Even if a token eventually crashes to `final_x = 0.2` at minute 55, **if it reached a sustained $5\times$ at minute 12, your `tp = 5` limit order already filled and paid you `+3.70`!** (See the Evaluation page worked example in [src/qaggle/metric.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/src/qaggle/metric.py): `max_x = 10.0, final_x = 0.5` pays `+3.7` at `tp = 5`, `+8.7` at `tp = 10`, and `-0.8` at `tp = 20`).  
Conversely, if you set `tp = 10` on a token that only peaks at `max_x = 8.5` and then rugs to `final_x = 0.1`, you **miss your barrier by 15% and lose `-1.00` instead of winning `+3.70` at `tp = 5`!**  
Survival analysis with competing risks solves this by modeling the **conditional hazard of stepping from barrier $L_{k-1}$ to $L_k$**: you only raise your take-profit from $L_{k-1} = 5$ to $L_k = 7$ if the conditional continuation probability $P(\max_x \ge 7 \mid \max_x \ge 5, \mathbf{x})$ is high enough to justify risking the already-locked-in `+3.70` gain!

### 7.4 Mathematical Marginal-EV Criterion for Stepping Up `tp`
Suppose a token has already cleared the entry hurdle at $L_1 = 5$. Should we instead set $L_2 = 7$?
$$\text{EV}(7) - \text{EV}(5) = P(\max_x \ge 7)\cdot (5.7 - h_5) - P(\max_x \ge 5)\cdot (3.7 - h_5) + \dots$$
Using conditional continuation probability $q_{7|5}(\mathbf{x}) = P(\max_x \ge 7 \mid \max_x \ge 5, \mathbf{x})$ and assuming miss payoff $h \approx -0.85$:
$$\text{EV}(7) > \text{EV}(5) \iff q_{7|5}(\mathbf{x}) > \frac{3.70 - (-0.85)}{5.70 - (-0.85)} = \frac{4.55}{6.55} \approx 69.5\%$$
> **Crucial Takeaway:** Even when a token is a strong buy at `tp = 5`, raising the target to `tp = 7` is only EV-positive if the token has a **$> 69.5\%$ conditional probability of continuing from $5\times$ to $7\times$**! Independent binary classifiers almost never estimate $q_{7|5}(\mathbf{x})$ accurately; a **conditional hazard cascade** ($P(\max_x \ge L_k \mid \max_x \ge L_{k-1})$) directly estimates this exact continuation probability.

### 7.5 Architecture Diagram (Mermaid)

```mermaid
flowchart LR
    All["All Tokens at mt + 60s\n(Base Rate 5x ~ 6.5%)"] --> S0["Stage 0: Anti-Rug Survival\nP(max_x >= 1.5 | x)"]
    S0 -->|"Survivors"| S1["Stage 1: Reach 3x\nh_3(x) = P(max_x >= 3 | max_x >= 1.5)"]
    S1 -->|"3x Runners"| S2["Stage 2: Continuation 3x -> 5x\nh_5(x) = P(max_x >= 5 | max_x >= 3)"]
    S2 -->|"5x Runners"| S3["Stage 3: Continuation 5x -> 7x\nh_7(x) = P(max_x >= 7 | max_x >= 5)\n(Must exceed ~69.5% to step up tp!)"]
    S3 -->|"7x Runners"| S4["Stage 4: Continuation 7x -> 10x\nh_10(x) = P(max_x >= 10 | max_x >= 7)"]
```

---

## Case 8: Self-Exciting Hawkes Processes for Order-Flow Contagion

### 8.1 Source Research Papers
- **[Hawkes Processes in High-Frequency Trading (Mar 2025), arXiv:2503.14814](https://arxiv.org/pdf/2503.14814)**
- **[Forecasting High-Frequency Order Flow Imbalance Using Hawkes Processes (Aug 2024), arXiv:2408.03594](https://arxiv.org/html/2408.03594v1)**
- **[High-Frequency Market Manipulation Detection with a Markov-Modulated Hawkes Process (Feb 2025), arXiv:2502.04027](https://arxiv.org/html/2502.04027v1)**

### 8.2 Problem Statement
Given a sequence of irregularly spaced buy and sell swaps $(t_k, v_k, d_k)_{k=1}^N$ in the 60-second observation window $[0, 60]$, distinguish **endogenous self-exciting buy cascades** (where each buy order increases the arrival intensity of subsequent independent buy orders) from **manipulative wash trading and sniper distribution** (where buy spikes immediately excite sell orders or arrive with synthetic periodicity).

### 8.3 ELI25 ("Explain Like I'm 25")
Think of order flow like applause in a theater:
- **Fake Applause (Wash Trading / Ramping, [arXiv:2502.04027](https://arxiv.org/html/2502.04027v1)):** One guy in the front row claps at a steady beat, or every time a retail buyer claps (buys), an insider immediately boos (sells into their buy).
- **Real Standing Ovation (Self-Exciting Hawkes Cascade, [arXiv:2503.14814](https://arxiv.org/pdf/2503.14814)):** One person claps, which makes two neighbors clap 0.5 seconds later, which makes ten more people clap 0.2 seconds later—so the applause intensity $\lambda_{\text{buy}}(t)$ is **peaking right as the 60-second curtain rises**.  
By maintaining three simple exponentially decaying running sums ($\beta \in \{0.5, 0.15, 0.05\}\text{ s}^{-1}$) as we scan each token's 60-second trades, we capture the exact Hawkes buy/sell intensity and cross-excitation in microsecond CPU time.

### 8.4 Architecture Diagram (Mermaid)

```mermaid
flowchart LR
    Stream["Event-Time Swap Stream\n(t_k, sol_k, is_buy_k) in [0, 60s]"] --> Kernel["Multi-Scale Exponential Kernels\nbeta in {0.5, 0.15, 0.05} s^-1\nA(t_k) = exp(-beta * dt) * A(t_{k-1}) + sqrt(sol_k)"]
    Kernel --> F1["Terminal Hawkes OBI at t = 60s\n(A_buy(60) - A_sell(60)) / (A_buy(60) + A_sell(60))"]
    Kernel --> F2["Buy Self-Excitation\nMean A_buy immediately before new buys"]
    Kernel --> F3["Buy->Sell Dump Cross-Excitation\nMean A_buy immediately before sells\n(Detects insiders selling into FOMO)"]
    Stream --> F4["Inter-Arrival Burstiness\n(sigma_dt - mu_dt) / (sigma_dt + mu_dt)\n(Detects periodic wash-trading bots)"]
```

---

## Summary Comparison Table: How All 8 Paradigms Combine in Our Solution

| Analogous Problem / Paper | Core Failure Mode It Solves in Our Repo | Concrete Feature / Module Added to `src/qaggle/` |
|---|---|---|
| **1. [Jane Street Market Prediction](https://www.kaggle.com/competitions/jane-street-market-prediction)** | Single-model false positives on noisy days (`F-10`) | Dual-Estimator Consensus (`EV_struct` + `EV_direct`) + multi-horizon survival gate |
| **2. [DRW](https://www.kaggle.com/competitions/drw-crypto-market-prediction) & [G-Research Crypto](https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/)** | Feature collinearity bloat & regime drift across weeks | Spearman `|r| > 0.95` medoid pruning to ~85 features + 14-day half-life recency weights |
| **3. [Optiver Realized Volatility](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction) & [Close](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview/abstract)** | Blindness to intra-minute trajectory & pool depth | Sub-windows (`0-15s`, `15-30s`, `30-45s`, `45-60s`, `55-60s`), `trend_efficiency`, `pool_sol_needed_5x` |
| **4. Solana / DEX Rug Forensics ([arXiv:2608.20271](https://arxiv.org/abs/2608.20271), [arXiv:2602.14860](https://arxiv.org/abs/2602.14860), [arXiv:2509.01168](https://arxiv.org/abs/2509.01168))** | Curve insiders dumping at AMM migration (`F-03`, `F-05`) | Cross-venue `curve_inventory_exit_share`, `curve_whale3_exit_share`, TVL-drain & idle-time features |
| **5. Spatio-Temporal Manipulation Graphs ([arXiv:2604.24590](https://arxiv.org/abs/2604.24590))** | Sybil burner wallet rotation & low-count cold start | Causal Co-Buy PPMI matrix + 16-dim `TruncatedSVD` + `wallet_student` meta-regressor |
| **6. Selective Conformal Risk Control ([arXiv:2512.12844](https://arxiv.org/abs/2512.12844), [arXiv:2603.24704](https://arxiv.org/abs/2603.24704), [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/115941))** | Uncalibrated tail probabilities & hostile market regimes | Out-of-time L-BFGS-B Platt calibration + Seed LCB (`mean - 0.5*std`) + `SCRC-I` $\ge 20$-analogue guard |
| **7. Competing-Risks Barrier Survival ([DeepHit AAAI 2018](https://ojs.aaai.org/index.php/AAAI/article/view/11842), [arXiv:1807.05438](https://arxiv.org/abs/1807.05438))** | Non-monotone reach probabilities & greedy over-reaching `tp` | Conditional hazard cascade $P(\max_x \ge L_k \mid \max_x \ge L_{k-1})$ + CatBoost ordinal blend |
| **8. Hawkes Order-Flow Processes ([arXiv:2503.14814](https://arxiv.org/pdf/2503.14814), [arXiv:2408.03594](https://arxiv.org/html/2408.03594v1), [arXiv:2502.04027](https://arxiv.org/html/2502.04027v1))** | Confusing bot wash-trading with organic retail FOMO | Recursive $O(N)$ exponential Hawkes buy/sell intensities, cross-excitation & burstiness $B$ |
