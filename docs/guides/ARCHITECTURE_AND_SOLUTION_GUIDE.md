# Project Architecture & Complete Solution Guide: *Memecoins Pump or Dump*
> **Current state:** see [`docs/status/CURRENT_STATE.md`](../status/CURRENT_STATE.md) — champion, evidence, ranked roadblocks, next steps. This document is a snapshot from its date; where it disagrees with CURRENT_STATE, CURRENT_STATE wins.


**Competition:** `memecoins-pump-or-dump`  
**Repository:** `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump`  
**Objective:** Maximize 14-day cumulative simulated trading PnL ($\sum \text{PnL}$) under a strict 1-hour, 4-core CPU, zero-internet, one-token-one-decision sandbox.

---

## 1. Project Explained: The ELI25 Method & Formal Mechanics

### 1.1 ELI25 ("Explain Like I'm 25"): What Are We Actually Building?

Imagine a high-speed digital casino on the Solana blockchain called **Pump.fun**, where anyone can mint a brand-new meme token for a couple of dollars in seconds.

1. **Stage 1 — The Incubation Tank (The Bonding Curve, `ts_rel < 0`):**  
   When a token is born (`created_ts`), it doesn't trade on a normal exchange yet. It trades inside a mathematical "bonding curve" (`day_*_pumpfun_all_swaps.parquet`). As people buy in, the price automatically rises along a deterministic formula. Once enough SOL (~85 SOL) flows into the curve, the token "graduates" (migrates) to a real Automated Market Maker (AMM) liquidity pool called **PumpSwap** at timestamp `mt`.
2. **Stage 2 — The 60-Second Observation Window (`0 <= ts_rel <= 60`):**  
   The moment the token migrates to PumpSwap (`mt`), a 60-second stopwatch starts. During these 60 seconds (`day_*_pumpswap_all_swaps.parquet`), early curve insiders might dump their bags, sniper bots jump in, or genuine retail buyers flood the pool. At **exactly `mt + 60` seconds**, time freezes for your model. You see the entry price (`entry`) and every trade up to `mt + 60s`.
3. **Stage 3 — Your Single Decision (`tp`):**  
   For each token, you must make **one independent decision**:
   - **Pass (`tp = 0`):** You don't touch the token. Your payoff is **`0.0`**.
   - **Buy with a Take-Profit Target (`tp` $\in [3, 100]$):** You invest 1 unit of capital and place a limit sell order at `tp` times your entry price (for example, `tp = 5` means selling at $5\times$). Entering costs a **`0.30` fee** (slippage + fees) on top of your `1.00` principal.
4. **Stage 4 — The 1-Hour Outcome Window (`mt + 60s` to `mt + 3660s`):**  
   Over the next 60 minutes, two things can happen:
   - **You Hit Your Target (`sustained max_x >= tp`):** To prevent a single fake self-trade from triggering your take-profit, the competition trims the top $\max(1\%, 1)$ highest-priced trades in the hour. If the remaining "sustained peak" (`max_x`) reaches `tp`, you cash out for a net profit of **`tp - 1.30`** (e.g., at `tp = 5`, you make **`+3.70`**).
   - **You Miss Your Target (`sustained max_x < tp`):** You are forced to hold until the end of the hour (`final_x`) and sell at the 60-minute closing price, receiving **`max(final_x - 1.30, -1.00)`**. Since ~85–90% of memecoins crash toward zero within an hour ([Li et al., 2026](https://arxiv.org/abs/2608.20271)), missing your target usually loses **`-0.80` to `-1.00`**.

> **The ELI25 Core Insight:**  
> Most new tokens are automated rug-pulls where the creator uses a cluster of burner wallets ("bundled buys") to fill the bonding curve in seconds and dump on the AMM during the first minute. If you buy randomly at `tp = 5`, you win `6.6%` of the time (`+3.70`) and lose `93.4%` of the time (`~ -0.90`), losing **`-0.60` per token** (`-21,025.8` PnL across the dataset in `EXP-001`).  
> Therefore, **this is not a standard classification problem—it is an asymmetric barrier-option and selective-abstention problem**. Your #1 job is to **say `tp = 0` (skip) on 98–99% of tokens**, and only pull the trigger on the 1–2% of tokens where (a) the creator and early buyers have a proven track record of past $5\times$ runners, (b) curve holders are *not* dumping in the first 60 seconds, and (c) pool liquidity and order flow can physically support the move to `tp`.

---

### 1.2 Token Lifecycle & Causal Timeline (Mermaid Diagram)

```mermaid
flowchart LR
    subgraph S1["1. Launch & Creation (created_ts)"]
        A1["pumpfun_token_creation.csv\n• creator (deployer wallet)\n• dev_balance & bundle_size\n• bundled_buys & bundle_structure\n• gas_used & instructions"]
    end

    subgraph S2["2. Bonding Curve (ts_rel <= 0)"]
        A2["day_*_pumpfun_all_swaps.parquet\n• Executed swaps (failed == 0)\n• Reverted swaps (failed == 1: shadow demand)\n• Curve duration (mt - created_ts)\n• Curve whale accumulation"]
    end

    subgraph S3["3. AMM Migration & 60s Window (0 <= ts_rel <= 60)"]
        A3["pfamm_migrations.csv +\nday_*_pumpswap_all_swaps.parquet\n• 0-15s / 15-30s / 30-60s / 45-60s flow\n• Effective SOL & token reserves\n• Curve-to-AMM inventory exits\n• Snapshot entry price at mt + 60s"]
    end

    subgraph S4["4. Model Decision (at mt + 60s)"]
        A4{"Per-Token Policy\nOne Token, One Decision"}
        A4 -->|"EV <= Margin"| Skip["tp = 0\nPayoff = 0.00"]
        A4 -->|"EV > Margin"| Buy["tp in [3, 100]\nStake = 1.0, Fee = 0.3"]
    end

    subgraph S5["5. Outcome & Causal Resolution (mt + 60s to mt + 3660s)"]
        A5["60-Minute AMM Trading\n• Trim top max(1%, 1) trades -> max_x\n• Terminal 60m price -> final_x"]
        A5 -->|"max_x >= tp"| Hit["Hit Payoff:\ntp - 1.30"]
        A5 -->|"max_x < tp"| Miss["Miss Payoff:\nmax(final_x - 1.30, -1.00)"]
        A5 -.->|"Resolves at mt + 3660s\n(+ 2h day-boundary embargo)"| Rep["Updates Streaming Wallet\n& Creator Reputation Bank"]
    end

    S1 --> S2 --> S3 --> S4
    Buy --> S5
    Rep -.->|"Causal As-Of Lookup"| S4
```

---

## 2. Current Codebase Architecture & Diagnostic Map

### 2.1 How the Existing Repository Is Structured

The repository at `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump` separates shared library primitives (`src/qaggle/`), evaluation/experiment scripts (`tools/eval/`), hyperparameter/feature loops (`tools/loop/`), rule enforcement gates (`tools/checks/`), and competitive reference implementations (`references/kaggle/`):

```mermaid
graph TD
    subgraph RawData["data/competition/ (18.53 GB, Read-Only)"]
        D1["train.csv (17.9k) + train_archive.csv (20.5k)"]
        D2["test.csv + sample_submission.csv (~454-455 rows)"]
        D3["pumpfun_token_creation.csv + pfamm_migrations.csv"]
        D4["day_*_pumpfun_all_swaps.parquet (Curve)"]
        D5["day_*_pumpswap_all_swaps.parquet (AMM 0-60s)"]
    end

    subgraph CoreLib["src/qaggle/ (Core Library)"]
        L1["metric.py\npnl_single / pnl_sum"]
        L2["features.py\nPolars snapshot builder (HAS BUGS)"]
        L3["champion.py + repo.py\nManifest & path resolution"]
    end

    subgraph EvalPipelines["tools/eval/ (Modeling & Walk-Forward)"]
        E1["train_initial.py\nCreation-only LGBM (Champion: LB +2.70)"]
        E2["exp003_train_eval.py\n8-day tape + EV (LB -3.65)"]
        E3["exp004_rep.py\nTape + daily rep (Broken is_test & leak)"]
        E4["starter2_features.py + starter2_model.py\n42d Tape + 1h Wallet Rep + Cascade (WF +19.0)"]
        E5["wf_evaluator.py + walkforward.py\n7-fold & 65-fold embargoed harnesses"]
    end

    subgraph Gates["tools/checks/ & main.py (Integrity Gates)"]
        G1["check_submission.py\nSchema, mints, tp in {0} U [3,100]"]
        G2["check_pitfalls.py\nBans test-rank, nlargest, internet, pickles"]
        G3["main.py + CHAMPION.json\nPromotes verified submissions"]
    end

    RawData --> CoreLib
    RawData --> EvalPipelines
    CoreLib --> EvalPipelines
    EvalPipelines --> Gates
```

### 2.2 Summary of Critical Bugs in the Current Codebase

Before implementing advanced models, **five concrete bugs** discovered in our codebase audit must be repaired:

1. **Unsigned `sol` Bug in [src/qaggle/features.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/src/qaggle/features.py) (lines 34–35, 70) and [tools/eval/experiments/exp004_rep.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/experiments/exp004_rep.py) (lines 63, 72):**
   - `sol` in the swap parquets is always non-negative (`sol >= 0`). Checking `sol > 0` for buys and `sol < 0` for sells makes `c_buy_share = 1.0`, `c_n_sell = 0`, and `a_buy_share = 1.0` across all tokens, and causes `exp004_rep.py` to include AMM dumpers in `TOP_AMM_BUYERS`.
   - **Fix:** Use `direction` (`"buy"` vs `"sell"`) and flip when `base_token == "So11111111111111111111111111111111111111112"` (WSOL) on PumpSwap.
2. **Broken `is_test` Flag & Leaked `_curve_last_ts` in [tools/eval/experiments/exp004_rep.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/experiments/exp004_rep.py) (line 185) and [src/qaggle/features.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/src/qaggle/features.py) (line 48):**
   - Setting `pl.lit(0).alias("is_test")` on the concatenated `tr + te` frame leaves zero rows with `is_test == 1` when `--submit` runs, and keeping `_curve_last_ts` lets trees split on raw Unix timestamps.
3. **Missing `train_archive.csv` and Creator Reputation in [tools/eval/starter2_features.py](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/tools/eval/starter2_features.py) (line 163):**
   - Only `train.csv` (17.9k rows) is loaded, omitting `train_archive.csv` (20.5k rows) and ignoring `creator` historical hit rates.
4. **Ignored Native Columns (`pre_total`, `pre_failed`, `entry`) & `pfamm_migrations.csv`:**
   - The base tables already provide `entry` (snapshot price at `mt + 60s`), `pre_total`, and `pre_failed`. Joining `pfamm_migrations.csv` gives `entry_vs_migration = entry / (sol_amount / mint_amount)`.
5. **Uncalibrated Multi-Level Probabilities & Non-Monotone Reach Estimates:**
   - Independent tree classifiers for $L \in \{3, 5, 8\}$ produce uncalibrated tail probabilities that violate $P(\max_x \ge 3) \ge P(\max_x \ge 5) \ge P(\max_x \ge 8)$ and over-select high `tp` levels.

---

## 3. Standard Production Architecture (How to Solve Reliably)

### 3.1 ELI25: Why the Production Architecture Works

Think of evaluating a memecoin at `mt + 60s` like a venture scout deciding in 60 seconds whether to back a flash-mob pop-up store:
- **Filter 1 — Check the Founder & First Customers (Causal Reputation):** Has the store founder (`creator`) opened 12 stores in the last month that all rugged within an hour? Or are 4 of the first 15 buyers in the door known "smart money" wallets (`w_elite_share`) who consistently show up in the first minute of $5\times$ winners?
- **Filter 2 — Watch the Back Door (Cross-Venue Curve-to-AMM Inventory Exit):** Did the insiders who bought cheap inventory during the pre-launch curve (`pumpfun_all_swaps`) just dump 60% of their tokens onto the AMM during the first 60 seconds (`curve_inventory_exit_share`)? If yes, walk away immediately.
- **Filter 3 — Measure the Fuel Tank (Pool Reserve Physics):** How much real SOL is sitting in the AMM pool (`pool_effective_sol`), and how fast is net buy volume accelerating in seconds 45–60 (`late_over_early_sol`) relative to the SOL required to push the constant-product curve to $5\times$?
- **Filter 4 — Require Two Independent Judges to Agree (Dual-Estimator Consensus):** Judge A computes structural expected value from calibrated hit probabilities and conditional miss losses ($\text{EV}_{\text{struct}}$). Judge B directly predicts realized dollar payoff per action using Huber/L2 regression ($\text{EV}_{\text{direct}}$). We only buy if **both** judges independently say the expected profit clears a strict hurdle calibrated on trailing out-of-time days.

### 3.2 End-to-End Production Architecture Diagram

```mermaid
flowchart TB
    subgraph Ingest["Stage 1: Causal Per-Day Ingestion (Polars, Float32, <8 min)"]
        I1["Universe Builder\ntrain_archive.csv (20.5k) + train.csv (17.9k) + test.csv\nSorted by (mt, mint)"]
        I2["Curve Tape Scanner (ts_rel <= 0)\n• Executed swaps (failed == 0)\n• Reverted swaps (failed == 1)\n• Sub-windows: -600s, -120s, -30s"]
        I3["AMM Tape Scanner (0 <= ts_rel <= 60)\n• WSOL-normalized buy/sell direction\n• Effective reserves (quote + virtual)\n• Sub-windows: 0-15s, 15-30s, 30-45s, 45-60s, 55-60s"]
        I4["Cross-Venue Inventory Tracker\n• Wallet net tokens (curve_tok + amm_tok)\n• curve_inventory_exit_share\n• curve_whale3_exit_share & sniper_exit_ratio"]
    end

    subgraph RepEngine["Stage 2: Two-Pointer Streaming Reputation & Regime Engine"]
        R1["Strict Causal Pointer: mts[j] + 3600 <= mts[i]\nAND mts[j] <= day_start(mts[i]) - 7200"]
        R2["Creator Empirical-Bayes Bank (Prior = 5)\n• creator_resolved_n\n• creator_reach3/5/7/10_shrunk\n• creator_rug_rate & creator_pnl5"]
        R3["Buyer Empirical-Bayes Bank (Prior = 10)\n• Top-15 AMM buyers weighted by sqrt(buy_sol)\n• wallet_reach3/5/7/10_weighted & top3\n• early_wallet (<15s) & heavy_wallet (Q75) rates"]
        R4["Causal Market Regime\n• Trailing 2h/6h/24h migration velocity\n• Trailing 6h/24h/3d resolved 5x base rate"]
        R1 --> R2 & R3 & R4
    end

    subgraph Models["Stage 3: Dual-Estimator Multi-Level Engine (L in {3, 4, 5, 7, 10})"]
        M1["Estimator 1: Structural EV\n• Stage-1 Survival Gate P(max_x >= 1.5)\n• 5-Seed LGBM Binary + CatBoost Ordinal Reach P(max_x >= L)\n• Conditional Miss Regressor E[max(final_x - 1.3, -1) | max_x < L]\n• Out-of-Time L-BFGS-B Platt Calibration + Monotone Projection"]
        M2["Estimator 2: Direct Action-Reward Critic\n• Recency-weighted (14d half-life) LGBM + CatBoost Regressors\n• Trained directly on realized payoff r(L) clipped to [-1, L - 1.3]\n• Out-of-time bias-corrected expected profit EV_direct(L)"]
    end

    subgraph Decision["Stage 4: Consensus Decision & Abstention Gate (One Token, One Decision)"]
        D1["Consensus EV:\nEV_cons(L) = 0.65 * EV_struct(L) + 0.35 * EV_direct(L)\nL* = argmax_L EV_cons(L)"]
        D2{"Per-Token Entry Gate\nEV_struct(L*) >= thr_struct\nAND EV_direct(L*) >= thr_direct\nAND Seed_LCB(L*) > 0"}
        D2 -->|"Pass All Gates"| OutBuy["Emit tp = L*"]
        D2 -->|"Fail Any Gate"| OutSkip["Emit tp = 0"]
    end

    Ingest --> RepEngine
    Ingest --> Models
    RepEngine --> Models
    Models --> Decision
```

---

## 4. Out-of-the-Box & Research-Paper-Backed Solutions (The Frontier Edge)

Standard GBDT tabular features capture first-order averages (total volume, unique wallets, return over 60 seconds), which every top-20 competitor already computes. To separate from the pack on the 14 unseen days, we draw on **five research-grade techniques** from recent quantitative finance, market microstructure, survival analysis, and selective prediction literature—all engineered to run **fast on 4 CPU cores without GPUs**.

```mermaid
mindmap
  root((Out-of-the-Box\nWinning Edges))
    1. Bivariate Hawkes Order Flow
      Self-exciting buy cascades vs cross-exciting wash trades
      Recursive O(N) exponential kernels at decay beta = 0.5s, 2.0s, 10.0s
      Burstiness & branching ratio stability
    2. Causal PPMI Wallet Co-Buy Graph
      Who trades together in sequential slots?
      Sparse PPMI matrix + 16-dim TruncatedSVD spectral embedding
      Meta-student predicts quality of unseen burner wallets
    3. Competing-Risks Barrier Survival
      Upper barrier hit (pump) vs absorbing crash (TVL/idle rug)
      Chain-rule conditional hazard cascade guarantees monotonicity
      Variance-penalized survival utility
    4. Selective Conformal Risk Control (SCRC-I)
      Finite-sample risk control on selected trades
      E-value / Lower Confidence Bound (LCB) across seeds
      Cohort analogue admission guard (>=20 profitable historical analogues)
    5. AMM Constant-Product Physics
      Exact SOL needed for Lx: R_sol * (sqrt(L) - 1)
      Physical Time-to-Target ratio vs trailing 15s net inflow
      Slippage-exhaustion shadow demand from failed swaps
```

---

### 4.1 Out-of-the-Box Solution 1: Bivariate Self-Exciting Hawkes Process Fingerprinting

- **Research Grounding:**
  - [Hawkes Processes in High-Frequency Trading (arXiv:2503.14814)](https://arxiv.org/pdf/2503.14814)
  - [Forecasting High-Frequency Order Flow Imbalance Using Hawkes Processes (arXiv:2408.03594)](https://arxiv.org/html/2408.03594v1)
  - [High-Frequency Market Manipulation Detection with a Markov-Modulated Hawkes Process (arXiv:2502.04027)](https://arxiv.org/html/2502.04027v1)
- **ELI25 Intuition:**  
  Two tokens can both have 100 trades and 80 SOL of buy volume in the first 60 seconds, looking identical to standard `.sum()` and `.count()` features. However:
  - In **Token A (Bot Wash-Trading / Fake Volume)**, a market-maker bot fires a buy followed immediately by a counter-sell at regular intervals (`cross-excitation`: buys trigger sells, or trades arrive on a metronome).
  - In **Token B (Organic Viral FOMO Cascade)**, each large buy triggers a cluster of subsequent independent buys (`self-excitation`: buys trigger more buys with accelerating intensity right up to $t = 60$s).  
  A **bivariate Hawkes point process** measures this exact contagion structure. Better yet, with an exponential decay kernel $g(t) = \beta e^{-\beta t}$, the Hawkes intensity at $t = 60$s can be computed in **exact $O(N)$ linear time** without fitting an expensive maximum-likelihood optimizer per token!
- **Mathematical Formulation & CPU-Fast Implementation:**  
  For each token's AMM trade sequence $(t_k, v_k, d_k)_{k=1}^N$ in $t_k \in [0, 60]$ where $v_k = \text{sol}_k$ and $d_k \in \{\text{buy}, \text{sell}\}$, define multi-scale decay rates $\beta \in \{0.5\text{ s}^{-1}, 0.15\text{ s}^{-1}, 0.05\text{ s}^{-1}\}$ (corresponding to 2s, ~7s, and 20s memory half-lives):
  $$A_{\text{buy}}^{(\beta)}(t_k) = e^{-\beta (t_k - t_{k-1})} A_{\text{buy}}^{(\beta)}(t_{k-1}) + \mathbb{I}(d_k = \text{buy}) \cdot \sqrt{v_k}$$
  $$A_{\text{sell}}^{(\beta)}(t_k) = e^{-\beta (t_k - t_{k-1})} A_{\text{sell}}^{(\beta)}(t_{k-1}) + \mathbb{I}(d_k = \text{sell}) \cdot \sqrt{v_k}$$
  From these recursive potentials, extract 6 orthogonal features per token:
  1. **Terminal Buy vs. Sell Intensity Imbalance at $t = 60$s:**
     $$I_{\text{hawkes}}^{(\beta)}(60) = \frac{A_{\text{buy}}^{(\beta)}(60) - A_{\text{sell}}^{(\beta)}(60)}{A_{\text{buy}}^{(\beta)}(60) + A_{\text{sell}}^{(\beta)}(60) + \epsilon} \quad \text{where } A(60) = e^{-\beta(60 - t_N)} A(t_N)$$
  2. **Self-Excitation Ratio (`hawkes_buy_self_excitation`):** Mean buy potential immediately preceding a buy divided by the time-averaged buy potential (measures whether buys cluster together).
  3. **Cross-Excitation Dump Trigger (`hawkes_buy_triggers_sell`):** Mean buy potential immediately preceding a *sell* event (high values indicate sniper/insider limit walls dumping into every retail buy spike).
  4. **Goh–Barabási Inter-Arrival Burstiness ($B \in [-1, 1]$):**
     $$B = \frac{\sigma_{\Delta t} - \mu_{\Delta t}}{\sigma_{\Delta t} + \mu_{\Delta t}}$$
     Periodic bot loops have $\sigma_{\Delta t} \approx 0 \implies B \to -1$, whereas organic FOMO cascades have $B > 0.3$.

---

### 4.2 Out-of-the-Box Solution 2: Causal Co-Buy PPMI Graph & Spectral Cabal Embeddings (`wallet_student`)

- **Research Grounding:**
  - [Fraud Detection in Cryptocurrency Markets with Spatio-Temporal Graph Neural Networks (Losavio et al., 2026, arXiv:2604.24590)](https://arxiv.org/abs/2604.24590)
  - [Catching the Rug: Early Prediction of Fraudulent Memecoins on Solana via Machine Learning (Li et al., 2026, arXiv:2608.20271)](https://arxiv.org/abs/2608.20271)
  - Local Reference Implementation: [wallet_transformer notebook](file:///Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump/references/kaggle/wallet_transformer/pump-or-dump-wallet-transformer.ipynb) (`learned_wallet_scores`)
- **ELI25 Intuition:**  
  Why does simple per-wallet historical hit rate (`w_hit_mean`) miss half the scammers and half the elite snipers? Because sophisticated Solana operators **rotate burner wallets** or split orders across a **cabal of 20–50 wallets** that always enter tokens in the same 1–3 block slots. If Wallet X has only appeared 3 times before, its individual historical sample size is too noisy (`n = 3`).  
  *However*, if Wallet X consistently buys within 1 second of Wallets Y and Z, and Wallets Y and Z belong to an alpha sniper cluster (or a serial rug-pull ring), **guilt/alpha by association** tells us who Wallet X really is!
- **Mathematical Formulation & CPU-Fast Implementation:**
  1. **Causal Co-Buy Adjacency Matrix ($C_{u,v}$):**  
     Using only resolved tokens ($\text{mt}_j \le T_{\text{day}} - 7200$), take the first 40 buyers of each token ordered by first-buy timestamp $t_{\text{buy}}$. Connect buyer $u$ and buyer $v$ if they appear within offset $k \in \{1, 2, 3, 4\}$ positions with strictly increasing timestamps ($t_u < t_v$).
  2. **Positive Pointwise Mutual Information (PPMI) Matrix:**  
     Down-weight ubiquitous aggregator bots using context-smoothed PMI ($\alpha = 0.75$):
     $$\text{PPMI}(u, v) = \max\!\left(0,\; \log \frac{C_{u,v} \cdot \sum_{a,b} C_{a,b}}{\left(\sum_b C_{u,b}\right) \cdot \left(\sum_a C_{a,v}\right)^{0.75}}\right)$$
  3. **16-Dimensional Spectral Embedding (`TruncatedSVD`):**  
     Factorize the sparse $\text{PPMI}$ matrix on CPU in `< 2 seconds` via `scipy.sparse` + `TruncatedSVD(n_components=16, n_iter=4)` to obtain a 16-dim cabal embedding $\mathbf{z}_u \in \mathbb{R}^{16}$ for every active wallet.
  4. **Out-of-Fold Wallet Meta-Student (`learned_p5`, `learned_ev5`):**  
     Train a fast auxiliary `LGBMRegressor` on experienced wallets ($n_u \ge 8$ resolved tokens) to predict their shrunk historical $5\times$ hit rate and PnL from their **behavioral fingerprint + 16-dim cabal embedding**:
     $$\mathbf{x}_u = \bigl[\log(1+n_u),\; \overline{\text{buy\_sol}}_u,\; \sigma(\text{buy\_sol})_u,\; \text{hold\_rate}_u,\; \text{flip\_rate}_u,\; \overline{\text{entry\_sec}}_u,\; \mathbf{z}_u\bigr]$$
     Then apply this trained student model to score **all** wallets ($n_u \ge 1$) appearing in the current token's first 60 seconds! This generalizes wallet reputation to low-count wallets that share behavioral and co-buy graph structure with known cabals.

---

### 4.3 Out-of-the-Box Solution 3: Competing-Risks First-Passage Survival Cascade

- **Research Grounding:**
  - [DeepHit: A Deep Learning Approach to Survival Analysis with Competing Risks (Lee et al., AAAI 2018)](https://ojs.aaai.org/index.php/AAAI/article/view/11842)
  - [Detecting Rug Pulls in Decentralized Exchanges: TVL-Based vs. Idle-Based Definitions (Yaremus et al., 2025, arXiv:2509.01168)](https://arxiv.org/abs/2509.01168)
  - [The Inverse First-Passage Time Problem for Killed Brownian Motion (arXiv:1807.05438)](https://arxiv.org/abs/1807.05438)
- **ELI25 Intuition:**  
  Why do independent binary classifiers for `max_x >= 3`, `max_x >= 5`, and `max_x >= 10` contradict each other? Because reaching $10\times$ is a **sequential barrier passage** in the presence of a **competing absorbing death state** ("killed Brownian motion" where liquidity is pulled or trading dies). To reach $10\times$, a token must:
  1. Not die immediately after migration ($\max_x \ge 1.5$ and $\text{final}_x > 0.25$),
  2. Given it survived $1.5\times$, reach $3.0\times$,
  3. Given it reached $3.0\times$, reach $5.0\times$,
  4. Given it reached $5.0\times$, reach $7.0\times$, and so on.
- **Mathematical Formulation & CPU-Fast Implementation:**  
  Define ordered barrier levels $L_0 = 1.5 < L_1 = 3.0 < L_2 = 4.0 < L_3 = 5.0 < L_4 = 7.0 < L_5 = 10.0$.
  Instead of fitting independent classifiers on the full noisy dataset, fit **conditional discrete-hazard classifiers** $h_k(x) = P(\max_x \ge L_k \mid \max_x \ge L_{k-1}, x)$ trained on the subset of tokens that reached $L_{k-1}$ (blended 50/50 with a global ordinal `CatBoostClassifier` over the 7 disjoint outcome buckets $[0, 1.5), [1.5, 3), [3, 4), [4, 5), [5, 7), [7, 10), [10, \infty)$):
  $$P_{\text{chain}}(\max_x \ge L_k \mid x) = P(\max_x \ge 1.5 \mid x) \times \prod_{m=1}^{k} P(\max_x \ge L_m \mid \max_x \ge L_{m-1}, x)$$
  **Why this wins:**
  1. **Exact Monotonicity by Construction:** Since every conditional hazard $h_m(x) \in (0, 1)$, $P_{\text{chain}}(\max_x \ge L_k)$ is strictly decreasing in $L_k$ without post-hoc clipping artifacts.
  2. **Specialized Feature Splits per Stage:** The Stage-0 model ($1.5\times$) focuses entirely on **anti-rug exclusion** ([Yaremus et al., 2025](https://arxiv.org/abs/2509.01168): TVL drain & trade cessation), while higher-barrier stages ($5\times, 7\times, 10\times$) focus on **right-tail momentum and whale conviction** among legitimate survivors.

---

### 4.4 Out-of-the-Box Solution 4: Selective Conformal Risk Control (`SCRC-I`) & Guarded Cohort Admission

- **Research Grounding:**
  - [Selective Conformal Risk Control (Xu, Guo & Wei, 2025/2026, arXiv:2512.12844)](https://arxiv.org/abs/2512.12844)
  - [Conformal Selective Prediction with General Risk Control / SCoRE (Bai & Jin, 2026, arXiv:2603.24704)](https://arxiv.org/abs/2603.24704)
  - [What Does It Take to Build a Performant Selective Classifier? (NeurIPS 2025)](https://neurips.cc/virtual/2025/poster/115941)
- **ELI25 Intuition:**  
  Even after Platt calibration, point estimates of expected value $\widehat{\text{EV}}(x, L)$ have **epistemic uncertainty**: if a token has bizarre, out-of-distribution feature values, tree ensembles across different random seeds or model families will wildly disagree (e.g., Seed 1 predicts `+1.2` EV while Seed 2 predicts `-0.4` EV).  
  In [Selective Conformal Risk Control (`SCRC-I`, arXiv:2512.12844)](https://arxiv.org/abs/2512.12844), notice that the competition rules forbid `SCRC-T` (transductive thresholds computed using the test batch), **but explicitly allow `SCRC-I` (inductive, calibration-only risk control)**! Under `SCRC-I`, we use our trailing resolved OOF calibration window to find the exact selection threshold where the empirical risk (negative PnL rate) on selected calibration tokens is bounded below $\alpha$ with finite-sample PAC guarantees.
- **Mathematical Formulation & CPU-Fast Implementation:**  
  Combine three zero-leakage risk guards for each token $x$:
  1. **Epistemic Uncertainty Penalty (Lower Confidence Bound EV):**  
     Across $M = 10$ ensemble members (5 LGBM seeds + 5 CatBoost seeds), compute mean $\mu_{\text{EV}}(x, L)$ and standard deviation $\sigma_{\text{EV}}(x, L)$:
     $$\text{EV}_{\text{LCB}}(x, L) = \mu_{\text{EV}}(x, L) - \lambda_{\text{unc}} \cdot \sigma_{\text{EV}}(x, L), \quad \lambda_{\text{unc}} = 0.50$$
  2. **`SCRC-I` Calibration-Only Risk Gate ([arXiv:2512.12844](https://arxiv.org/abs/2512.12844)):**  
     On the trailing resolved calibration set $\mathcal{D}_{\text{cal}}$ ($|\mathcal{D}_{\text{cal}}| \approx 2,500$ tokens over the last 5–7 days), define bounded loss $\ell_i(L) = \frac{1.0 - \min(\text{PnL}_i(L), 1.0)}{2.0} \in [0, 1]$. Select the smallest threshold $\tau_{\text{SCRC}}$ on $\text{EV}_{\text{LCB}}$ such that the selected subset $S(\tau) = \{i \in \mathcal{D}_{\text{cal}} : \text{EV}_{\text{LCB}}(x_i, L^*_i) \ge \tau\}$ satisfies:
     - $|S(\tau)| \ge 20$ resolved calibration analogues,
     - Shrunk empirical mean PnL on $S(\tau)$ with 10 market-prior observations is strictly positive:
       $$\frac{\sum_{i \in S(\tau)} \text{PnL}_i(L^*_i) + 10 \cdot \overline{\text{PnL}}_{\text{prior}}}{|S(\tau)| + 10} \ge \text{margin}_{\min}$$
  3. **Automatic Regime Circuit Breaker:**  
     If no threshold $\tau$ on $\mathcal{D}_{\text{cal}}$ achieves $|S(\tau)| \ge 20$ with positive shrunk PnL, set $\tau = +\infty$ (skip all tokens on the test day with `tp = 0`).

---

### 4.5 Out-of-the-Box Solution 5: Constant-Product AMM Physics & Slippage-Exhaustion Demand

- **Research Grounding:**
  - [Predicting the Success of New Crypto-Tokens: The Pump.fun Case (Marino, Naviglio, Tarantelli & Lillo, 2026, arXiv:2602.14860)](https://arxiv.org/abs/2602.14860)
- **ELI25 Intuition:**  
  PumpSwap is a constant-product Automated Market Maker ($R_{\text{SOL}} \cdot R_{\text{TOK}} = k$, where $R_{\text{SOL}}$ includes virtual quote reserves). That means the price isn't moved by "vibes"—it is governed by exact conservation laws! To push the price of a token from $1\times$ at $t = 60\text{s}$ to $L\times$ ($L \in \{3, 5, 10\}$), buyers over the next 60 minutes must inject a net SOL inflow of exactly:
  $$\Delta \text{SOL}_{\text{required}}(L) = R_{\text{SOL}}^{\text{eff}}(60) \cdot \left(\sqrt{L} - 1\right)$$
  If we divide that required SOL inflow by the net SOL inflow rate observed in the last 15 seconds of the entry window ($\dot{V}_{45..60} = \frac{\text{net\_buy\_sol}_{45..60}}{15\text{s}}$), we get the **Physical Ballistic Time-to-Target ($T_{\text{ballistic}}(L)$)**!
- **Engineered Physics Features:**
  1. **`pool_sol_needed_3x`, `pool_sol_needed_5x`, `pool_sol_needed_10x`:** $R_{\text{SOL}}^{\text{eff}}(60) \cdot (\sqrt{L} - 1)$.
  2. **`ballistic_eta_5x_minutes`:** $\frac{\Delta \text{SOL}_{\text{required}}(5)}{\max(\text{net\_buy\_sol}_{30..60}, 0.1) \times 2.0}$ (how many minutes it would take at current 30–60s net inflow velocity to physically reach $5\times$).
  3. **`invariant_k_growth_60s`:** $\sum_{t \in [0, 60]} \log\left(\frac{k_{\text{after}, t}}{k_{\text{before}, t}}\right)$ (measures LP fee accumulation and liquidity depth growth inside the first minute).
  4. **`slippage_exhaustion_demand`:** On the bonding curve, failed buys (`failed == 1` with `min_amount_out > 0` and high `provided_gas_fee`) happen when a buyer's transaction reverts because *someone else bought ahead of them in the same slot* and pushed the price past their slippage tolerance. The ratio of reverted high-gas buys in the final 30 seconds before migration (`cf_last30_highgas_buy_share`) is a pure measure of **unfilled pent-up demand** entering the AMM!

---

## 5. Target File-by-File Implementation Blueprint in This Repo

To keep the repository clean, modular, and compliant with `AGENTS.md`, here is how the architecture maps to concrete files in `/Users/vijaikm/Documents/Other-AI-stuff/kaggle/memecoins-pump-or-dump`:

| File Path | Role in Winning Architecture |
|---|---|
| `src/qaggle/features.py` | **Polars Snapshot & Physics Engine:** Repairs the `direction`/`WSOL` buy-sell sign bug, removes `_curve_last_ts`, and computes the ~65 token-local features (Launch + Curve + Failed-Swap Shadow Demand + AMM Sub-Windows + Constant-Product Physics + Cross-Venue Inventory Exit + Hawkes Potentials). |
| `src/qaggle/reputation.py` *(new module)* | **Streaming Causal Reputation & PPMI Cabal Graph Engine:** Loads `train_archive.csv + train.csv` (38.4k tokens), runs the two-pointer `mts[j] + 3600 <= mts[i]` (`& <= day_start - 7200`) loop for Creator + Top-15 AMM Buyers + Curve Whales + Market Regime, and computes the 16-dim `TruncatedSVD` PPMI co-buy `wallet_student` scores. |
| `src/qaggle/ev_engine.py` *(new module)* | **Dual-Estimator Competing-Risks EV & SCRC-I Engine:** Implements Estimator 1 (Stage-1 survival + LGBM/CatBoost conditional hazard cascade + conditional miss regressor + out-of-time Platt calibration) and Estimator 2 (Direct Huber/L2 action-reward regressors), plus the `SCRC-I` / LCB consensus threshold selector. |
| `tools/eval/walkforward_full.py` *(new script)* | **16-Fold Embargoed Walk-Forward Harness & Stress Suite:** Evaluates any policy across the 16 daily folds (`2026-10-10` to `2026-10-25`), reporting total PnL, median PnL, green days, worst day, leave-best-day-out, 10-seed spread, and batch-invariance / future-truncation assertions. |
| `notebooks/championship_submission.ipynb` *(final kernel)* | **Self-Contained Kaggle Bot Notebook:** Embeds the full pipeline in a single CPU-only, zero-internet notebook that trains from scratch inside the 1-hour bot budget (`< 32 min` runtime) and writes atomic `submission.csv`. |
