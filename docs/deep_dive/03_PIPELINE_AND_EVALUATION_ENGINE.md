# Deep Dive 3: The Complete Production Pipeline & Evaluation Engine
> **Historical snapshot** (written 2026-10-28); the current picture is [`docs/status/CURRENT_STATE.md`](../../status/CURRENT_STATE.md).


**Target Competition:** [Memecoins Pump or Dump](https://www.kaggle.com/competitions/memecoins-pump-or-dump)  
**Style:** ELI25 (Software architecture, distributed workflows, quantitative evaluation)  
**Location:** `docs/deep_dive/03_PIPELINE_AND_EVALUATION_ENGINE.md`  

---

## 1. End-to-End System Architecture

The repository implements a clean separation between **Data Ingestion**, **Feature Synthesis**, **Two-Stage Cascade Modeling**, **Risk Gate Auditing**, and **Kaggle Kernel Packaging**.

```mermaid
flowchart TD
    subgraph Layer1["1. Ingestion Layer"]
        D1["kaggle download API (tools/datasets/download_all.py)"] --> D2["Raw Data Lake: data/competition/"]
        D2 --> D3["Dataset Loader & Deduplication: src/qaggle/dataset.py"]
    end

    subgraph Layer2["2. Feature & Reputation Engine"]
        D3 --> F1["Bonding Curve Aggregator (n_failed, duration, volume slope)"]
        D3 --> F2["AMM First-60s Microstructure (OFI, Kyle's lambda, late volume)"]
        D3 --> F3["Causal Wallet Reputation Engine (src/qaggle/reputation.py)"]
        F1 --> F4["Polars Feature Parquet: data/processed/fast_dataset_*.parquet"]
        F2 --> F4
        F3 --> F4
    end

    subgraph Layer3["3. Two-Stage Cascade & EV Policy"]
        F4 --> M1["Stage 1: P(survive >= 1.5x) LightGBM Classifier"]
        M1 --> M2["Stage 2: P(reach >= tp | survive) Multi-Head Classifiers"]
        M2 --> M3["Platt / Logistic Calibrator (src/qaggle/ev_engine.py)"]
        M3 --> M4["Fitted Miss-Recovery Regressor E[loss | miss]"]
        M4 --> M5["Expected Value Argmax Engine: tp* = argmax EV(tp)"]
    end

    subgraph Layer4["4. Validation & Mechanical Gates"]
        M5 --> V1["30-Day Walk-Forward Evaluator (tools/eval/wf_stage2.py)"]
        V1 --> V2["Out-of-Sample Window Replication (-32:-16 vs -16:0)"]
        V2 --> V3["Mechanical Promotion Gate (tools/checks/promotion_gate.py)"]
    end

    subgraph Layer5["5. Production Kaggle Kernel"]
        V3 -->|PASSED ALL CHECKS| K1["Self-Contained Notebook: notebooks/published/"]
        K1 --> K2["Batch Invariance Assertion (< 10^-7)"]
        K2 --> K3["Atomic Output Write (submission.csv) + All-Zero Fallback"]
    end

    style Layer1 fill:#2d3748,stroke:#cbd5e0,color:#fff
    style Layer2 fill:#1a365d,stroke:#63b3ed,color:#fff
    style Layer3 fill:#22543d,stroke:#48bb78,color:#fff
    style Layer4 fill:#744210,stroke:#ecc94b,color:#fff
    style Layer5 fill:#4a5568,stroke:#e2e8f0,color:#fff
```

---

## 2. Mathematical Design of the Two-Stage Cascade & EV Policy

Standard binary classification fails in heavy-tailed financial returns because a single positive target ($tp = 5$) treats an instant $-1.00$ rug pull identically to a token that reaches $4.8x$ before retracing.

Our system employs a **Two-Stage Survival Cascade**:

```mermaid
flowchart LR
    Token["Input Token (Snapshot at mt + 60s)"] --> Stage1{"Stage 1: Survival Filter P(max_x >= 1.5)"}
    Stage1 -->|< Threshold tau_1| Skip["tp = 0 (Skip instant bleed-outs)"]
    Stage1 -->|>= Threshold tau_1| Stage2["Stage 2: Conditional Reach Classifiers P(reach L | survive)"]
    Stage2 --> EV["EV Decision Engine"]
    EV --> Decision{"EV >= tau_margin"}
    Decision -->|Yes| Buy["Emit Optimal tp*"]
    Decision -->|No| Skip
```

### 1. Stage 1: The Anti-Bleed Gate
- Target: $\mathbb{I}(\text{sustained } \max_x \ge 1.50)$.
- Eliminates the $\sim 70\%$ of tokens that suffer instantaneous developer dumps.
- Model: LightGBM GBDT trained on binary log-loss with subsampling.

### 2. Stage 2: Conditional Reach Classifiers
- For tokens clearing Stage 1, we evaluate multi-target classifiers for $L \in \{3, 4, 5, 7, 10\}$.
- Composite Probability:
  $$P(\text{reach } L) = P(\text{survive } \ge 1.5) \times P(\text{reach } L \mid \text{survive})$$

### 3. Platt Probability Calibration (Logistic Log-Loss)
Raw GBDT outputs in the extreme tails ($P < 0.10$) are notoriously miscalibrated. We calibrate out-of-fold probabilities via univariate logistic regression:
$$P_{\text{calibrated}}(L) = \frac{1}{1 + e^{-(a \cdot \text{logit}(P_{\text{raw}}) + b)}}$$
*(Note: Never fit Platt scalers via least-squares in probability space, which collapses calibration to $\approx 0.5$ as documented in AGENTS.md).*

### 4. The Calibrated EV Equation
Rather than treating miss losses as a constant $-0.85$, we train a LightGBM regressor on the held payoff of failed tokens: $\hat{R}_{\text{miss}} = \mathbb{E}[\max(\text{final}_x - 1.30, -1.00) \mid \text{miss}]$.

The Expected Value for each level $L \in \{3, 4, 5, 7, 10\}$ is:
$$\text{EV}(L) = P_{\text{calibrated}}(L) \cdot (L - 1.30) + (1 - P_{\text{calibrated}}(L)) \cdot \hat{R}_{\text{miss}}$$

We select:
$$L^* = \arg\max_{L \in \{3, 4, 5, 7, 10\}} \text{EV}(L)$$
$$\text{tp}^* = \begin{cases} L^*, & \text{if } \text{EV}(L^*) \ge \tau_{\text{margin}} \\ 0, & \text{otherwise (skip)} \end{cases}$$
Where $\tau_{\text{margin}}$ is calibrated strictly on trailing training folds.

---

## 3. The 6-Check Mechanical Promotion Gate (`promotion_gate.py`)

No candidate configuration is promoted to `CHAMPION.json` unless it survives all 6 gates across two disjoint time windows:

```mermaid
flowchart TD
    Candidate["Candidate Policy (e.g. rep97, tp=7, q=0.002)"] --> C1{"Check 1: Total PnL > 0"}
    C1 -->|Pass| C2{"Check 2: Ex-Best-1 PnL >= 0"}
    C2 -->|Pass| C3{"Check 3: Green Folds >= 1/3"}
    C3 -->|Pass| C4{"Check 4: Worst Fold >= -1 * (1 + takes_per_day)"}
    C4 -->|Pass| C5{"Check 5: Evidence Count (takes >= 30, hits >= 5)"}
    C5 -->|Pass| C6{"Check 6: Out-of-Sample Window Replication"}
    
    C6 -->|Pass (Recent > 0 AND OOS > 0)| Promoted["PROMOTABLE -> Champion Promotion"]
    C1 -->|Fail| Rejected["REJECTED -> champion unchanged"]
    C2 -->|Fail| Rejected
    C3 -->|Fail| Rejected
    C4 -->|Fail| Rejected
    C5 -->|Fail| Rejected
    C6 -->|Fail| Rejected

    style Promoted fill:#22543d,stroke:#38a169,color:#fff
    style Rejected fill:#742a2a,stroke:#e53e3e,color:#fff
```

### Explaining the 6 Checks (ELI25):
1. **Total PnL $> 0$:** The cumulative return must be strictly positive.
2. **Ex-Best-1-Day PnL $\ge 0$ (Failure Mode F-04):** Subtract the single luckiest day from the total. If the remaining sum is negative, the entire strategy is driven by an unrepeatable outlier.
3. **Green Folds $\ge 33\%$:** The model must win on at least one out of every three trading days.
4. **Worst-Day Drawdown Limit:** A single bad day cannot lose more than its daily take budget ($|\text{worst}| \le 1 + \text{takes\_day}$).
5. **Statistical Evidence Threshold:** Must exhibit at least 30 takes and 5 verified hits to reject small-sample noise.
6. **Disjoint Out-of-Sample Replication:** The configuration chosen on the recent window (2026-10-11 to 2026-10-26) must achieve **positive total PnL and non-negative ex-best-1** on the earlier disjoint window (2026-09-25 to 2026-10-10). This prevents temporal curve-fitting.

---

## 4. Kaggle Production Kernel Guarantees

The production submission script in `notebooks/published/` enforces three vital production invariants:
1. **CPU Execution Budget:** Completes full training and inference in **251 seconds** on 4 CPU cores (limit is 3,600s).
2. **Batch-Invariance Assertion:**
   $$\| tp(\text{full test batch}) - tp(\text{sub-batch with 20 rows deleted}) \|_\infty = 0$$
   Guarantees that token $A$'s decision is mathematically invariant to whether token $B$ exists in the dataset.
3. **Atomic Write with All-Zero Fallback:** Predictions are validated against row counts, NaNs, and schema before writing to `submission.csv`. If any unexpected runtime error occurs, the script safely falls back to writing an all-zero CSV (`tp = 0`), guaranteeing a valid 0.00 score and protecting the team from submission disqualification.
