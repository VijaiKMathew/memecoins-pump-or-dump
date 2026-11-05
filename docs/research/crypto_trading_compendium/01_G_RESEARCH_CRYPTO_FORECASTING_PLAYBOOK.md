# G-Research Crypto Forecasting: Top-10 Leaderboard & Winning Strategies Playbook

**Competition:** G-Research Crypto Forecasting ($125,000 USD)  
**Task:** Forecast 15-minute future residual log-returns across 14 cryptocurrencies (BTC, ETH, SOL, ADA, BNB, etc.) from 1-minute order-flow and pricing bars.  
**Official Metric:** Weighted Pearson Correlation over a 3-month live forward streaming evaluation window.  

---

## 1. Top Leaderboard Architecture & Final Standings

| Rank | Team / Handle | Final Metric (Weighted Corr) | Primary Model Architecture | Core Feature Strategy |
|:---:|:---|:---:|:---|:---|
| **1st** | **Meme Lord Capital** (Jose & Eduardo) | **0.0326** | Dual-branch Tabular + Regime Filter | Dynamic beta residualization, multi-window returns, strict outlier cleaning |
| **2nd** | **Nathaniel Maddux** (`nathanrm`) | **0.0283** | Single **LightGBM** (No Ensemble) | High-speed Numba kernels, lag-ratio transformations, minimal tuning |
| **3rd** | **GABA** (`sugghi`) | **0.0232** | Standalone **LightGBM** | Truncated history, cross-asset difference to market average, Close-only |
| **4th** | **cmanning** | **0.0229** | Fast GBDT Ensemble | Multi-horizon rolling returns, VWAP deviations, volume-weighted momentum |
| **5th** | **Stamford009** | **0.0225** | LightGBM + Ridge Regularizer | Microstructure features, rolling beta stability, volatility scaling |
| **6th** | **yuto** | **0.0203** | LightGBM + CatBoost | Cross-asset correlation matrices, market momentum decay |
| **7th** | **Patrick Yam** (`wimwim`) | **0.0202** | **4-Model Deep Learning Ensemble** | 99% modeling / No hand-crafted indicators; 3D sequence tensors `(seq, 14, feat)` |
| **8th** | **404NOTFOUND** | **0.0201** | Multi-seed LightGBM | High-frequency bid/ask proxies, volume momentum, EMA crosses |
| **9th** | **bturan19** | **0.0194** | XGBoost / LightGBM Blend | Cross-asset lead-lag relationships (BTC/ETH leads altcoins) |
| **10th**| **mark4h** | **0.0194** | Regularized GBDT | Residual return momentum, purged rolling volatility |

---

## 2. Mathematical Definition of the Target & The Alpha Engine

### 2.1 Forward 15-Minute Log-Return
For any asset $i$ at timestamp minute $t$:
$$R_{i,t} = \log\left(\frac{P_{i, t+16}}{P_{i, t+1}}\right) \approx \frac{P_{i, t+16} - P_{i, t+1}}{P_{i, t+1}}$$
where $P$ is typically the Volume-Weighted Average Price (VWAP).

### 2.2 Market Return & Beta Neutralization (Residualization)
Cryptocurrencies exhibit intense cross-asset systemic correlation ($r > 0.75-0.90$ with Bitcoin and Ethereum). To isolate idiosyncratic asset alpha from macro market swings, G-Research defined the target as the **residual log-return**:
$$M_t = \frac{\sum_{j=1}^{14} w_j \cdot R_{j,t}}{\sum_{j=1}^{14} w_j}$$
$$\beta_i = \frac{\text{Cov}(R_{i}, M)}{\text{Var}(M)} \quad \text{over rolling window (e.g., 3,750 minutes)}$$
$$\text{Target}_{i,t} = R_{i,t} - \beta_i \cdot M_t$$

> **The Winning Discovery:**
> Top competitors (GABA, Nathaniel Maddux, Meme Lord Capital) realized that predicting raw returns caused severe overfitting to market trends. Formulating features as **relative deviations from the market index** ($X_{i,t} - \bar{X}_{M,t}$) aligned feature distributions directly with the residual target.

---

## 3. Deep Dive: Top 3 Solutions & Methodologies

### 3.1 1st Place: Meme Lord Capital (Jose & Eduardo) — Score: 0.0326
- **Overcoming Live Feed Degradation:** Many competitors suffered massive private leaderboard shakeups due to missing values, feed latency, and market regime transitions (bear market crash of early 2022). Meme Lord Capital built adaptive pipelines that imputed missing timestamps via robust forward-filling and asset-cluster median fills.
- **Dynamic Beta Recalibration:** Instead of assuming static betas, they tracked moving beta estimates between altcoins (SOL, ADA, DOGE) and BTC/ETH anchors.
- **Strict Outlier Trimming:** Filtered extreme flash-crash noise where VWAP diverged from transaction ticks, preventing gradient boosting trees from splitting on toxic noise.

### 3.2 2nd Place: Nathaniel Maddux (`nathanrm`) — Score: 0.0283
- **Philosophy:** "Feature engineering dominates model stacking; hyperparameter tuning is secondary."
- **Stack:** Pure CPython + **Numba JIT compilation** + **Single LightGBM**.
- **No Ensembling:** While peers blended dozens of models, Nathaniel used a single, hyper-optimized LightGBM model. 
- **Numba Acceleration:** By writing custom JIT-compiled C-speed kernels, he evaluated hundreds of rolling feature ideas over tens of millions of rows in minutes, while competitors waited hours.
- **Lag Ratios:** Built multi-scale log-return ratios:
  $$\text{Feat}_{\text{lag}} = \log\left(\frac{P_t}{\text{EMA}_{\tau}(P_t)}\right), \quad \tau \in \{5, 15, 30, 60, 240, 1440\}$$

### 3.3 3rd Place: GABA (`sugghi`) — Score: 0.0232
- **Close-Price Simplicity:** Discarded noisy columns (Open, High, Low, Trades) and demonstrated that >90% of predictive signal lives strictly in the **`Close`** price sequence.
- **Market Deviation Feature:**
  $$\Delta_{i, \tau} = \log\left(\frac{C_{i,t}}{C_{i,t-\tau}}\right) - \frac{1}{K}\sum_{k=1}^K \log\left(\frac{C_{k,t}}{C_{k,t-\tau}}\right)$$
  This single family of features gave massive correlation lift because it mathematically mimicked the target's residualization.
- **Historical Data Truncation:** Purged early sparse data years (2018–2019) where coin coverage was incomplete, training only on the dense, synchronized regime.

### 3.4 7th Place: Patrick Yam (`wimwim`) — Score: 0.0202 (Deep Learning Breakout)
- **The "No Feature Engineering" Paradigm:** Built an end-to-end Deep Neural Network with only **1 feature added** (`time_of_day` cyclical encoding).
- **Architecture:** 3D Tensor input `(Batch, Sequence_Length, 14_Assets, Raw_Features)`.
- **Cross-Asset Sequence Attention:** Used multi-head spatial-temporal layers that simultaneously learned:
  1. Time dependency along the minute dimension.
  2. Cross-asset lead-lag relationships along the asset dimension (e.g., BTC order flow leading SOL/ETH price adjustments).
- **Multi-Horizon Ensemble:** 4 deep learning models trained on 4 different lookback sequence lengths, smoothing high-frequency noise.

---

## 4. Feature Engineering Playbook for Crypto Forecasting

1. **Cross-Asset Relative Momentum:**
   - Always subtract the BTC/ETH volume-weighted return from altcoins (SOL, ADA, BNB).
2. **Order Flow Imbalance Proxies:**
   $$\text{OF} = \frac{\text{Volume} \cdot (P_{\text{close}} - P_{\text{open}})}{P_{\text{high}} - P_{\text{low}} + \epsilon}$$
3. **Volatility-Adjusted Momentum (Sharpe/Z-score):**
   $$\text{Z}_{\text{ret}} = \frac{R_{t, \tau}}{\sigma_{t, \tau} + \epsilon}$$
4. **Intraday Cyclical Encodings:**
   $$\sin\left(\frac{2\pi \cdot \text{minute}}{1440}\right), \quad \cos\left(\frac{2\pi \cdot \text{minute}}{1440}\right)$$
   Crypto trades 24/7, but liquidity clusters heavily around London open (08:00 UTC), NY open (13:30 UTC), and Asia funding windows (00:00, 08:00, 16:00 UTC).

---

## 5. Validation Architecture: Embargoed Purged Time-Series CV

```mermaid
flowchart LR
    A["Fold 1 Train (Month 1-6)"] --> B["Embargo Gap (3-5 days)"] --> C["Val (Month 7)"]
    D["Fold 2 Train (Month 2-7)"] --> E["Embargo Gap (3-5 days)"] --> F["Val (Month 8)"]
    G["Fold 3 Train (Month 3-8)"] --> H["Embargo Gap (3-5 days)"] --> I["Val (Month 9)"]
```

- **Strict Temporal Ordering:** Never use standard random K-Fold; it leaks future volatility and cross-asset beta.
- **Embargo Gap:** Because the target looks forward 15 minutes and rolling features look back up to 24 hours, enforce an embargo of at least 24 hours (preferably 3 days) between training and validation slices to avoid serial autocorrelation leakage.
